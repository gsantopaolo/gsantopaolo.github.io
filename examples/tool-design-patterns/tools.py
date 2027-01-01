"""Two agent tools and the dispatcher that guards them. Standard library only.

The experiments and the GPU cluster are in-memory fakes. The patterns are the point:
task-shaped tools, strict inputs, errors the model can act on, idempotent writes,
and approval enforced in code.
"""

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field

log = logging.getLogger("agent.tools")

APPROVAL_LIMIT_GPU_HOURS = 100
QUOTA_GPU_HOURS = 500

TOOLS = {
    "experiments_search": {
        "description": (
            "Find the experiments of one project, newest first. Returns experiment_id, name, "
            "status and eval_loss for each. Use it to get the experiment_id that jobs_start "
            "needs. It does not search by metric or by date. The training config and the "
            "data paths are left out unless you pass response_format='detailed'."
        ),
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["project_name"],
            "properties": {
                "project_name": {
                    "type": "string",
                    "pattern": r"^[a-z0-9-]{1,40}$",
                    "description": "Project name in lower case, e.g. support-classifier.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum experiments to return. Default 5.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Experiments to skip, for the next page. Default 0.",
                },
                "response_format": {
                    "type": "string",
                    "enum": ["concise", "detailed"],
                    "description": "Default concise. Use detailed for the config or data paths.",
                },
            },
        },
    },
    "jobs_start": {
        "description": (
            "Start one training job for an experiment on the GPU cluster. Needs an "
            "experiment_id from experiments_search. Returns status 'started', or "
            "'needs_approval' when a person has to confirm first; in that case nothing is "
            "running yet. Within one run, calls with equal arguments count as one job: a "
            "repeated call starts nothing and returns already_started true. To train the "
            "same experiment twice, pass a different seed."
        ),
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["experiment_id", "gpu_count", "max_hours"],
            "properties": {
                "experiment_id": {
                    "type": "string",
                    "pattern": r"^exp_[0-9]{4}$",
                    "description": "Experiment id from experiments_search, e.g. exp_1001.",
                },
                "gpu_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Number of GPUs for the job.",
                },
                "max_hours": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 72,
                    "description": "The cluster stops the job after this many hours.",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Random seed. Default 0.",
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


class FakeCluster:
    """Stands in for a cluster API that honours idempotency keys."""

    def __init__(self):
        self.jobs = {}
        self.fail_after_starting = None

    def start(self, project_name, gpu_hours, key):
        new_job = (f"job_{len(self.jobs) + 1}", project_name, gpu_hours)
        job_id = self.jobs.setdefault(key, new_job)[0]
        if self.fail_after_starting:
            error, self.fail_after_starting = self.fail_after_starting, None
            raise error("the answer was lost")
        return job_id

    def find(self, key):
        job = self.jobs.get(key)
        return job[0] if job else None

    def gpu_hours_booked(self, project_name):
        return sum(hours for _, project, hours in self.jobs.values() if project == project_name)


@dataclass
class Context:
    """What the harness knows and the model never supplies."""

    run_id: str
    experiments: dict
    cluster: FakeCluster
    approved: set = field(default_factory=set)


def action_key(ctx, name, args):
    """Same run, tool and arguments give the same key."""
    raw = json.dumps([ctx.run_id, name, args], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def experiments_search(ctx, project_name, limit=5, offset=0, response_format="concise"):
    matches = [e for e in ctx.experiments.values() if e["project_name"] == project_name]
    matches.sort(key=lambda e: e["created_at"], reverse=True)
    page = matches[offset:offset + limit]
    if response_format == "concise":
        keep = ("experiment_id", "name", "status", "eval_loss")
        page = [{k: e.get(k) for k in keep} for e in page]
    return {"experiments": page, "total_matches": len(matches), "response_format": response_format}


def jobs_start(ctx, experiment_id, gpu_count, max_hours, seed=0):
    args = {
        "experiment_id": experiment_id,
        "gpu_count": gpu_count,
        "max_hours": max_hours,
        "seed": seed,
    }
    key = action_key(ctx, "jobs_start", args)
    gpu_hours = gpu_count * max_hours
    # A replay comes first: no later check may claim that a running job was not started.
    running = ctx.cluster.find(key)
    if running:
        return started(running, gpu_hours, already_started=True)
    experiment = ctx.experiments.get(experiment_id)
    if experiment is None:
        raise ToolError(
            "experiment_not_found",
            f"No experiment {experiment_id}.",
            "Call experiments_search with the project name and use an experiment_id it returns.",
        )
    if experiment["status"] == "archived":
        raise ToolError(
            "experiment_archived",
            f"Experiment {experiment_id} is archived.",
            "Do not retry. Tell the user that archived experiments cannot be trained.",
        )
    project_name = experiment["project_name"]
    booked = ctx.cluster.gpu_hours_booked(project_name)
    if booked + gpu_hours > QUOTA_GPU_HOURS:
        raise ToolError(
            "over_quota",
            f"Project {project_name} has {QUOTA_GPU_HOURS - booked} GPU-hours left.",
            "Tell the user how much is left, and ask before starting a smaller job.",
        )
    # Count earlier jobs too, so that splitting a large job does not avoid approval.
    if booked + gpu_hours > APPROVAL_LIMIT_GPU_HOURS and key not in ctx.approved:
        return {"status": "needs_approval", "approval_id": key, "started": False}
    try:
        job_id = ctx.cluster.start(project_name, gpu_hours, key)
    except (TimeoutError, ConnectionError):
        raise ToolError(
            "outcome_unknown",
            "The cluster did not answer. The job may or may not be running.",
            "Call jobs_start again with the same arguments. It will not start a second job.",
        ) from None
    return started(job_id, gpu_hours, already_started=False)


def started(job_id, gpu_hours, already_started):
    return {
        "status": "started",
        "job_id": job_id,
        "gpu_hours": gpu_hours,
        "already_started": already_started,
    }


HANDLERS = {"experiments_search": experiments_search, "jobs_start": jobs_start}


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
    known = isinstance(name, str) and name in HANDLERS
    try:
        if not known:
            raise ToolError("unknown_tool", f"No tool {name}.", f"Use one of {sorted(HANDLERS)}.")
        validate(TOOLS[name]["input_schema"], args)
        result = {"is_error": False, "content": HANDLERS[name](ctx, **args)}
        size = len(json.dumps(result, allow_nan=False))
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
        name if known else "unknown", ctx.run_id, outcome,
        (time.monotonic() - started) * 1000, size,
    )
    return result
