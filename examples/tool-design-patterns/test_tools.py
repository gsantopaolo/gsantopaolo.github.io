import json

import pytest

import tools


@pytest.fixture
def ctx():
    def order(order_id, total_cents, day):
        return {
            "order_id": order_id,
            "customer_email": "ada@example.com",
            "status": "delivered",
            "total_cents": total_cents,
            "items": ["Desk lamp"],
            "created_at": f"2026-12-{day}T09:00:00Z",
            "shipping": {
                "carrier": "Example Post",
                "tracking_number": "EX000000001",
                "address": {"street": "1 Sample Street", "city": "Zurich", "postcode": "8000"},
            },
            "payment": {"method": "card", "last4": "4242", "captured_at": f"2026-12-{day}T09:01:00Z"},
        }

    orders = [order("ord_1001", 4_500, 10), order("ord_1002", 25_000, 12)]
    return tools.Context("run-1", {o["order_id"]: o for o in orders}, tools.FakePayments())


def refund(ctx, order_id="ord_1001", amount_cents=4_500):
    return tools.dispatch(ctx, "orders_refund", {"order_id": order_id, "amount_cents": amount_cents})


def search(ctx, **extra):
    return tools.dispatch(ctx, "orders_search", {"customer_email": "ada@example.com"} | extra)


def test_search_is_newest_first_and_reports_what_the_limit_cut(ctx):
    content = search(ctx, limit=1)["content"]
    assert [o["order_id"] for o in content["orders"]] == ["ord_1002"]
    assert content["total_matches"] == 2


def test_concise_drops_shipping_and_payment(ctx):
    concise, detailed = search(ctx), search(ctx, response_format="detailed")
    assert "shipping" not in concise["content"]["orders"][0]
    assert "shipping" in detailed["content"]["orders"][0]
    assert len(json.dumps(concise)) < len(json.dumps(detailed)) / 2


@pytest.mark.parametrize("args", [
    None,
    {},
    {"order_id": "1001", "amount_cents": 100},
    {"order_id": "xord_1001", "amount_cents": 100},
    {"order_id": "ord_1001\n", "amount_cents": 100},
    {"order_id": "ord_1001", "amount_cents": 0},
    {"order_id": "ord_1001", "amount_cents": True},
    {"order_id": "ord_1001", "amount_cents": "100"},
    {"order_id": "ord_1001", "amount_cents": 100, "approved": True},
])
def test_bad_refund_arguments_never_reach_the_provider(ctx, args):
    result = tools.dispatch(ctx, "orders_refund", args)
    assert result["content"]["reason"] == "invalid_arguments"
    assert ctx.payments.refunds == {}


def test_unknown_enum_value_and_limit_are_refused(ctx):
    assert search(ctx, response_format="full")["is_error"]
    assert '"maximum": 20' in search(ctx, limit=21)["content"]["hint"]


def test_offset_reaches_older_orders(ctx):
    page = search(ctx, limit=1, offset=1)["content"]["orders"]
    assert [o["order_id"] for o in page] == ["ord_1001"]


def test_email_case_does_not_hide_orders(ctx):
    assert search(ctx, customer_email="Ada@Example.com")["content"]["total_matches"] == 2


def test_cancelled_order_is_not_refunded(ctx):
    ctx.orders["ord_1001"]["status"] = "cancelled"
    assert refund(ctx)["content"]["reason"] == "not_refundable"
    assert ctx.payments.refunds == {}


def test_errors_name_the_next_step(ctx):
    assert "orders_search" in refund(ctx, order_id="ord_9999")["content"]["hint"]
    assert "4500 cents left" in refund(ctx, amount_cents=9_999)["content"]["message"]
    assert tools.dispatch(ctx, "nope", {})["content"]["reason"] == "unknown_tool"


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError])
def test_retry_after_lost_response_pays_once(ctx, error):
    ctx.payments.fail_after_paying = error
    assert refund(ctx)["content"]["reason"] == "outcome_unknown"
    assert refund(ctx)["content"]["status"] == "refunded"
    assert len(ctx.payments.refunds) == 1


def test_large_refund_waits_for_a_person(ctx):
    waiting = refund(ctx, "ord_1002", 25_000)["content"]
    assert waiting["status"] == "needs_approval"
    assert ctx.payments.refunds == {}
    ctx.approved.add(waiting["approval_id"])
    assert refund(ctx, "ord_1002", 25_000)["content"]["status"] == "refunded"


def test_split_refunds_cannot_exceed_the_order_total(ctx):
    assert refund(ctx, amount_cents=4_000)["content"]["status"] == "refunded"
    assert refund(ctx, amount_cents=501)["content"]["reason"] == "amount_too_high"
    assert refund(ctx, amount_cents=500)["content"]["status"] == "refunded"


def test_split_refunds_cannot_avoid_approval(ctx):
    assert refund(ctx, "ord_1002", 9_000)["content"]["status"] == "refunded"
    assert refund(ctx, "ord_1002", 8_000)["content"]["status"] == "needs_approval"


def test_replay_is_reported_as_paid_even_after_later_refunds(ctx):
    refund(ctx, "ord_1002", 9_000)
    ctx.approved.add(refund(ctx, "ord_1002", 8_000)["content"]["approval_id"])
    refund(ctx, "ord_1002", 8_000)
    replay = refund(ctx, "ord_1002", 9_000)["content"]
    assert (replay["status"], replay["already_refunded"]) == ("refunded", True)
    assert ctx.payments.total_refunded("ord_1002") == 17_000


def test_unserializable_result_does_not_escape_dispatch(ctx):
    ctx.orders["ord_1001"]["created_at"] = object()
    ctx.orders.pop("ord_1002")
    assert search(ctx, response_format="detailed")["content"]["reason"] == "internal_error"


def test_invented_tool_name_is_not_logged(ctx, caplog):
    caplog.set_level("INFO")
    tools.dispatch(ctx, "x\ntool=orders_refund outcome=ok", {})
    assert "tool=unknown" in caplog.text
    assert "orders_refund" not in caplog.text


def test_crash_is_logged_but_not_shown_to_the_model(ctx, caplog):
    ctx.orders = None
    result = refund(ctx)
    assert result["content"]["reason"] == "internal_error"
    assert "NoneType" not in json.dumps(result)
    assert "NoneType" in caplog.text


def test_log_line_has_no_customer_data(ctx, caplog):
    caplog.set_level("INFO")
    search(ctx)
    assert "outcome=ok" in caplog.text
    assert "ada@example.com" not in caplog.text
