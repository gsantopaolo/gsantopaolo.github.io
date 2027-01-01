"""Two agent tools and the dispatcher that guards them. Standard library only.

The shop, its orders and the payment provider are in-memory fakes. The patterns are
the point: task-shaped tools, strict inputs, errors the model can act on,
idempotent writes, and approval enforced in code.
"""

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field

log = logging.getLogger("agent.tools")

APPROVAL_LIMIT_CENTS = 10_000
REFUNDABLE_STATUSES = {"paid", "shipped", "delivered"}

TOOLS = {
    "orders_search": {
        "description": (
            "Find a customer's orders by email address, newest first. Returns order_id, "
            "status, total_cents and item names for each order. Use it to get the order_id "
            "that orders_refund needs. It does not search by product or by date. Shipping "
            "and payment fields are left out unless you pass response_format='detailed'."
        ),
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["customer_email"],
            "properties": {
                "customer_email": {
                    "type": "string",
                    "pattern": r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
                    "description": "Full email address, e.g. ada@example.com.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum orders to return. Default 5.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Orders to skip, for the next page. Default 0.",
                },
                "response_format": {
                    "type": "string",
                    "enum": ["concise", "detailed"],
                    "description": "Default concise. Use detailed for shipping or payment data.",
                },
            },
        },
    },
    "orders_refund": {
        "description": (
            "Refund part or all of one order to the original payment method. Needs an "
            "order_id from orders_search. Returns status 'refunded', or 'needs_approval' "
            "when a person has to confirm first; in that case nothing has been paid yet. "
            "Within one run, equal refunds on the same order count as one: a repeated call "
            "pays nothing and returns already_refunded true."
        ),
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["order_id", "amount_cents"],
            "properties": {
                "order_id": {
                    "type": "string",
                    "pattern": r"^ord_[0-9]{4}$",
                    "description": "Order id from orders_search, e.g. ord_1001.",
                },
                "amount_cents": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Amount to refund in cents: 1250 means 12.50.",
                },
            },
        },
    },
}


class ToolError(Exception):
    """A failure the model can act on. The hint names the next step."""

    def __init__(self, reason, message, hint):
        super().__init__(message)
        self.reason, self.message, self.hint = reason, message, hint


class FakePayments:
    """Stands in for a provider that honours idempotency keys."""

    def __init__(self):
        self.refunds = {}
        self.fail_after_paying = None

    def refund(self, order_id, amount_cents, key):
        new_refund = (f"re_{len(self.refunds) + 1}", order_id, amount_cents)
        refund_id = self.refunds.setdefault(key, new_refund)[0]
        if self.fail_after_paying:
            error, self.fail_after_paying = self.fail_after_paying, None
            raise error("the answer was lost")
        return refund_id

    def find(self, key):
        refund = self.refunds.get(key)
        return refund[0] if refund else None

    def total_refunded(self, order_id):
        return sum(amount for _, order, amount in self.refunds.values() if order == order_id)


@dataclass
class Context:
    """What the harness knows and the model never supplies."""

    run_id: str
    orders: dict
    payments: FakePayments
    approved: set = field(default_factory=set)


def action_key(ctx, name, args):
    """Same run, tool and arguments give the same key."""
    raw = json.dumps([ctx.run_id, name, args], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def orders_search(ctx, customer_email, limit=5, offset=0, response_format="concise"):
    email = customer_email.casefold()
    matches = [o for o in ctx.orders.values() if o["customer_email"].casefold() == email]
    matches.sort(key=lambda o: o["created_at"], reverse=True)
    page = matches[offset:offset + limit]
    if response_format == "concise":
        keep = ("order_id", "status", "total_cents", "items")
        page = [{k: o[k] for k in keep} for o in page]
    return {"orders": page, "total_matches": len(matches), "response_format": response_format}


def orders_refund(ctx, order_id, amount_cents):
    order = ctx.orders.get(order_id)
    if order is None:
        raise ToolError(
            "order_not_found",
            f"No order {order_id}.",
            "Call orders_search with the customer's email and use an order_id it returns.",
        )
    key = action_key(ctx, "orders_refund", {"order_id": order_id, "amount_cents": amount_cents})
    # A replay comes first: no later check may claim that a paid refund was not paid.
    done = ctx.payments.find(key)
    if done:
        return refunded(done, amount_cents, already_refunded=True)
    if order["status"] not in REFUNDABLE_STATUSES:
        raise ToolError(
            "not_refundable",
            f"Order {order_id} has status {order['status']}.",
            "Do not retry. Tell the user that this order cannot be refunded.",
        )
    earlier = ctx.payments.total_refunded(order_id)
    refundable = order["total_cents"] - earlier
    if amount_cents > refundable:
        raise ToolError(
            "amount_too_high",
            f"Order {order_id} has {refundable} cents left to refund.",
            "Tell the user how much is left, and ask before refunding a different amount.",
        )
    # Count earlier refunds too, so that splitting a large refund does not avoid approval.
    if earlier + amount_cents > APPROVAL_LIMIT_CENTS and key not in ctx.approved:
        return {"status": "needs_approval", "approval_id": key, "paid": False}
    try:
        refund_id = ctx.payments.refund(order_id, amount_cents, key)
    except (TimeoutError, ConnectionError):
        raise ToolError(
            "outcome_unknown",
            "The payment provider did not answer. The refund may or may not have gone through.",
            "Call orders_refund again with the same arguments. It will not pay twice.",
        ) from None
    return refunded(refund_id, amount_cents, already_refunded=False)


def refunded(refund_id, amount_cents, already_refunded):
    return {
        "status": "refunded",
        "refund_id": refund_id,
        "amount_cents": amount_cents,
        "already_refunded": already_refunded,
    }


HANDLERS = {"orders_search": orders_search, "orders_refund": orders_refund}


def validate(schema, args):
    """Check args against the JSON Schema keywords used above."""
    props = schema["properties"]
    if not isinstance(args, dict):
        raise ToolError(
            "invalid_arguments",
            "Arguments must be a JSON object.",
            f"Allowed arguments are {sorted(props)}.",
        )
    unknown = sorted(set(args) - set(props))
    missing = [name for name in schema["required"] if name not in args]
    if unknown or missing:
        raise ToolError(
            "invalid_arguments",
            f"Unknown arguments: {unknown}. Missing arguments: {missing}.",
            f"Allowed arguments are {sorted(props)}.",
        )
    for name, value in args.items():
        rule = props[name]
        expected = {"string": str, "integer": int}[rule["type"]]
        ok = isinstance(value, expected) and not isinstance(value, bool)
        ok = ok and ("enum" not in rule or value in rule["enum"])
        ok = ok and ("pattern" not in rule or re.fullmatch(rule["pattern"], value))
        ok = ok and ("minimum" not in rule or value >= rule["minimum"])
        ok = ok and ("maximum" not in rule or value <= rule["maximum"])
        if not ok:
            raise ToolError("invalid_arguments", f"Bad value for {name}.", f"Use: {json.dumps(rule)}")


def dispatch(ctx, name, args):
    """Run one tool call. Always returns a result the model can read."""
    started = time.monotonic()
    outcome = "ok"
    try:
        if name not in HANDLERS:
            raise ToolError("unknown_tool", f"No tool {name}.", f"Use one of {sorted(HANDLERS)}.")
        validate(TOOLS[name]["input_schema"], args)
        result = {"is_error": False, "content": HANDLERS[name](ctx, **args)}
        size = len(json.dumps(result))
    except ToolError as err:
        outcome = err.reason
        content = {"reason": err.reason, "message": err.message, "hint": err.hint}
        result = {"is_error": True, "content": content}
        size = len(json.dumps(result))
    except Exception:
        outcome = "internal_error"
        log.exception("tool crashed tool=%s run_id=%s", name, ctx.run_id)
        content = {
            "reason": "internal_error",
            "message": "The tool failed and the outcome is unknown.",
            "hint": "Do not retry. Tell the user that a person has to check what happened.",
        }
        result = {"is_error": True, "content": content}
        size = len(json.dumps(result))
    log.info(
        "tool=%s run_id=%s outcome=%s ms=%.1f result_bytes=%d",
        name if name in HANDLERS else "unknown", ctx.run_id, outcome,
        (time.monotonic() - started) * 1000, size,
    )
    return result
