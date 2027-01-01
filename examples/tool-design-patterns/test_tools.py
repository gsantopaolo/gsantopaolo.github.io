import json

import pytest

import tools


@pytest.fixture
def ctx():
    def experiment(number, name, day):
        return {
            "experiment_id": f"exp_{number}",
            "project_name": "support-classifier",
            "name": name,
            "status": "ready",
            "eval_loss": 0.41,
            "created_at": f"2026-12-{day}T09:00:00Z",
            "config": {"learning_rate": 0.0002, "batch_size": 32, "epochs": 3, "lora_rank": 16},
            "data": {
                "train": "s3://example-bucket/support/train.parquet",
                "eval": "s3://example-bucket/support/eval.parquet",
            },
        }

    experiments = [experiment(1001, "baseline", 10), experiment(1002, "lora-r16", 12)]
    by_id = {e["experiment_id"]: e for e in experiments}
    return tools.Context("run-1", by_id, tools.FakeCluster())


def start(ctx, experiment_id="exp_1001", gpu_count=4, max_hours=10, **extra):
    args = {"experiment_id": experiment_id, "gpu_count": gpu_count, "max_hours": max_hours}
    return tools.dispatch(ctx, "jobs_start", args | extra)


def search(ctx, **extra):
    args = {"project_name": "support-classifier"} | extra
    return tools.dispatch(ctx, "experiments_search", args)


def test_search_is_newest_first_and_reports_what_the_limit_cut(ctx):
    content = search(ctx, limit=1)["content"]
    assert [e["experiment_id"] for e in content["experiments"]] == ["exp_1002"]
    assert content["total_matches"] == 2


def test_offset_reaches_older_experiments(ctx):
    page = search(ctx, limit=1, offset=1)["content"]["experiments"]
    assert [e["experiment_id"] for e in page] == ["exp_1001"]


def test_experiment_without_a_loss_is_still_listed(ctx):
    del ctx.experiments["exp_1002"]["eval_loss"]
    assert search(ctx)["content"]["experiments"][0]["eval_loss"] is None


def test_concise_drops_config_and_data_paths(ctx):
    concise, detailed = search(ctx), search(ctx, response_format="detailed")
    assert "config" not in concise["content"]["experiments"][0]
    assert "config" in detailed["content"]["experiments"][0]
    assert len(json.dumps(concise)) < len(json.dumps(detailed)) / 2


@pytest.mark.parametrize("args", [
    None,
    {},
    {"experiment_id": "1001", "gpu_count": 1, "max_hours": 1},
    {"experiment_id": "xexp_1001", "gpu_count": 1, "max_hours": 1},
    {"experiment_id": "exp_1001\n", "gpu_count": 1, "max_hours": 1},
    {"experiment_id": "exp_1001", "gpu_count": 0, "max_hours": 1},
    {"experiment_id": "exp_1001", "gpu_count": 9, "max_hours": 1},
    {"experiment_id": "exp_1001", "gpu_count": True, "max_hours": 1},
    {"experiment_id": "exp_1001", "gpu_count": "1", "max_hours": 1},
    {"experiment_id": "exp_1001", "gpu_count": 1, "max_hours": 1, "approved": True},
])
def test_bad_arguments_never_reach_the_cluster(ctx, args):
    result = tools.dispatch(ctx, "jobs_start", args)
    assert result["content"]["reason"] == "invalid_arguments"
    assert ctx.cluster.jobs == {}


def test_refused_values_get_a_hint_with_the_allowed_range(ctx):
    assert search(ctx, response_format="full")["is_error"]
    assert '"maximum": 20' in search(ctx, limit=21)["content"]["hint"]


def test_errors_name_the_next_step(ctx):
    assert "experiments_search" in start(ctx, "exp_9999")["content"]["hint"]
    assert tools.dispatch(ctx, "nope", {})["content"]["reason"] == "unknown_tool"
    assert tools.dispatch(ctx, ["nope"], {})["content"]["reason"] == "unknown_tool"


def test_archived_experiment_is_not_trained(ctx):
    ctx.experiments["exp_1001"]["status"] = "archived"
    assert start(ctx)["content"]["reason"] == "experiment_archived"
    assert ctx.cluster.jobs == {}


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError])
def test_retry_after_lost_answer_starts_one_job(ctx, error):
    ctx.cluster.fail_after_starting = error
    assert start(ctx)["content"]["reason"] == "outcome_unknown"
    assert start(ctx)["content"]["status"] == "started"
    assert len(ctx.cluster.jobs) == 1


def test_retry_finds_the_job_even_if_the_experiment_is_gone(ctx):
    start(ctx)
    del ctx.experiments["exp_1001"]
    assert start(ctx)["content"]["already_started"]


def test_default_seed_and_seed_zero_are_the_same_job(ctx):
    start(ctx)
    assert start(ctx, seed=0)["content"]["already_started"]


def test_another_seed_is_another_job(ctx):
    start(ctx)
    assert not start(ctx, seed=1)["content"]["already_started"]
    assert len(ctx.cluster.jobs) == 2


def test_large_job_waits_for_a_person(ctx):
    waiting = start(ctx, gpu_count=8, max_hours=24)["content"]
    assert waiting["status"] == "needs_approval"
    assert ctx.cluster.jobs == {}
    ctx.approved.add(waiting["approval_id"])
    assert start(ctx, gpu_count=8, max_hours=24)["content"]["status"] == "started"


def test_split_jobs_cannot_avoid_approval(ctx):
    assert start(ctx, gpu_count=3, max_hours=30)["content"]["status"] == "started"
    assert start(ctx, "exp_1002", 4, 20)["content"]["status"] == "needs_approval"


def test_approval_cannot_exceed_the_quota(ctx):
    result = start(ctx, gpu_count=8, max_hours=72)
    assert result["content"]["reason"] == "over_quota"
    assert "500 GPU-hours left" in result["content"]["message"]


def test_replay_is_reported_as_started_even_after_later_jobs(ctx):
    start(ctx, gpu_count=3, max_hours=30)
    ctx.approved.add(start(ctx, "exp_1002", 4, 20)["content"]["approval_id"])
    start(ctx, "exp_1002", 4, 20)
    replay = start(ctx, gpu_count=3, max_hours=30)["content"]
    assert (replay["status"], replay["already_started"]) == ("started", True)
    assert ctx.cluster.gpu_hours_booked("support-classifier") == 170


@pytest.mark.parametrize("value", [object(), float("nan")])
def test_result_that_is_not_valid_json_is_an_error(ctx, value):
    ctx.experiments["exp_1001"]["created_at"] = value
    ctx.experiments.pop("exp_1002")
    assert search(ctx, response_format="detailed")["content"]["reason"] == "internal_error"


def test_invented_tool_name_is_not_logged(ctx, caplog):
    caplog.set_level("INFO")
    tools.dispatch(ctx, "x\ntool=jobs_start outcome=ok", {})
    assert "tool=unknown" in caplog.text
    assert "jobs_start" not in caplog.text


def test_crash_is_logged_but_not_shown_to_the_model(ctx, caplog):
    ctx.experiments = None
    result = start(ctx)
    assert result["content"]["reason"] == "internal_error"
    assert "NoneType" not in json.dumps(result)
    assert "NoneType" in caplog.text


def test_log_line_has_no_arguments(ctx, caplog):
    caplog.set_level("INFO")
    search(ctx)
    assert "outcome=ok" in caplog.text
    assert "support-classifier" not in caplog.text
