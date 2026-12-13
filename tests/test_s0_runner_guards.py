"""Focused S0 guards for the live runner fairness fixes.

These tests exercise the pure planning/validation helpers only: no env server,
no LLM, no paid calls. They encode the core evaluation fairness invariants:

* one unique ordered live task list, with manifest/env/BALROG-domain checks;
* one outcome per planned id per arm (no partial, stale, or duplicate arms);
* paired stats that refuse id drift and report/exclude ``env_error`` rows;
* a frozen nested LLM-Direct cohort with provenance and hash checks;
* an LLM-Direct live budget that includes predictor calls, not just the
  controller.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from patchworld.cli import external_baselines as eb
from patchworld.cli import rq3_agent_eval as rq3
from patchworld.worldmodel_data import Trajectory, Transition


def _ep(
    task_idx: int,
    *,
    success: bool = False,
    reward: float = 0.0,
    progression: float = 0.0,
    env_error: bool = False,
    steps: int = 1,
) -> dict:
    return {
        "task_idx": task_idx,
        "success": success,
        "total_reward": reward,
        "progression": progression,
        "steps": steps,
        "env_error": env_error,
        "method": "m",
        "controller": "c",
        "world_model": "w",
    }


def _write(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Manifest task selection
# ---------------------------------------------------------------------------


def test_resolve_live_task_selection_returns_unique_ordered_prefix(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {"env": "webshop", "locked_test": {"task_idx": [5, 6, 7, 8]}},
    )
    got = rq3.resolve_live_task_selection(
        manifest, "locked_test", 2, env="webshop", task_start=1
    )
    assert got["task_indices"] == [6, 7]
    assert got["manifest_split_size"] == 4
    assert got["manifest_start"] == 1
    assert got["balrog_seed_domain_checked"] is False


def test_resolve_live_task_selection_rejects_duplicate_ids(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {"env": "webshop", "locked_test": {"task_idx": [5, 5, 6]}},
    )
    with pytest.raises(SystemExit, match=r"duplicate task ids"):
        rq3.resolve_live_task_selection(manifest, "locked_test", 2, env="webshop")


def test_resolve_live_task_selection_rejects_short_split(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {"env": "webshop", "locked_test": {"task_idx": [5, 6]}},
    )
    with pytest.raises(SystemExit, match=r"need exactly 3"):
        rq3.resolve_live_task_selection(manifest, "locked_test", 3, env="webshop")
    # require_exact=False still refuses an empty request rather than silently
    # returning fewer tasks than the caller asked for.
    got = rq3.resolve_live_task_selection(
        manifest, "locked_test", 3, env="webshop", require_exact=False
    )
    assert got["task_indices"] == [5, 6]


def test_resolve_live_task_selection_rejects_manifest_env_mismatch(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {"env": "maze", "locked_test": {"task_idx": [1]}},
    )
    with pytest.raises(SystemExit, match=r"env mismatch"):
        rq3.resolve_live_task_selection(manifest, "locked_test", 1, env="webshop")


def test_resolve_live_task_selection_rejects_ids_outside_pool(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {"env": "webshop", "locked_test": {"task_idx": [5, 6]}},
    )
    with pytest.raises(SystemExit, match=r"outside the environment pool"):
        rq3.resolve_live_task_selection(
            manifest, "locked_test", 2, env="webshop", n_available=6
        )


def test_resolve_live_task_selection_checks_balrog_seed_domain(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {
            "env": "crafter",
            "test_all": {"task_idx": [1800, 1900]},
            "test_items": [
                {"task_idx": 1800, "seed": 1800},
                {"task_idx": 1801, "seed": 1801},
            ],
        },
    )
    with pytest.raises(SystemExit, match=r"outside the release seed domain"):
        rq3.resolve_live_task_selection(manifest, "test_all", 2, env="crafter")
    # Both ids are in the release domain: selection succeeds and proves it.
    ok = _write(
        tmp_path,
        "task_manifest_ok.json",
        {
            "env": "crafter",
            "test_all": {"task_idx": [1800, 1801]},
            "test_items": [
                {"task_idx": 1800, "seed": 1800},
                {"task_idx": 1801, "seed": 1801},
            ],
        },
    )
    got = rq3.resolve_live_task_selection(ok, "test_all", 2, env="crafter")
    assert got["task_indices"] == [1800, 1801]
    assert got["balrog_seed_domain_checked"] is True


def test_resolve_live_task_selection_rejects_balrog_manifest_for_agentgym_env(
    tmp_path: Path,
) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {
            "env": "babyai",
            "seed_layout": {"test_locked": 1800},
            "test_items": [{"task_idx": 1800, "seed": 1800}],
        },
    )
    # `babyai` is both an AgentGym env and a BALROG release env: only the
    # structural seed_layout check can tell the wrong manifest was passed.
    with pytest.raises(SystemExit, match=r"BALROG release manifest"):
        rq3.resolve_live_task_selection(manifest, "test_all", 1, env="babyai")


def test_resolve_live_task_selection_rejects_balrog_manifest_without_domain(
    tmp_path: Path,
) -> None:
    manifest = _write(
        tmp_path,
        "task_manifest.json",
        {"env": "babaisai", "test_all": {"task_idx": [1800]}, "test_items": []},
    )
    with pytest.raises(SystemExit, match=r"seed domain"):
        rq3.resolve_live_task_selection(manifest, "test_all", 1, env="babaisai")


# ---------------------------------------------------------------------------
# Complete arms and paired comparisons
# ---------------------------------------------------------------------------


def test_assert_complete_arm_accepts_exactly_one_outcome_per_id() -> None:
    rq3._assert_complete_arm("wm", [_ep(1), _ep(2)], [1, 2])


@pytest.mark.parametrize(
    "episodes, needle",
    [
        ([_ep(1), _ep(1), _ep(2)], "duplicates"),
        ([_ep(1)], "missing"),
        ([_ep(1), _ep(2), _ep(3)], "extra"),
    ],
)
def test_assert_complete_arm_rejects_partial_duplicate_or_extra(
    episodes: list[dict], needle: str
) -> None:
    with pytest.raises(SystemExit, match=needle):
        rq3._assert_complete_arm("wm", episodes, [1, 2])


def test_paired_comparison_strict_refuses_duplicate_ids() -> None:
    with pytest.raises(SystemExit, match=r"duplicate world-model"):
        rq3._paired_comparison([_ep(1), _ep(1)], [_ep(1)], n_boot=10)


def test_paired_comparison_strict_refuses_id_drift() -> None:
    with pytest.raises(SystemExit, match=r"world-model missing task_idx=\[2\]"):
        rq3._paired_comparison([_ep(1)], [_ep(1), _ep(2)], n_boot=10)


def test_paired_comparison_nonstrict_reports_drift_instead_of_hiding_it() -> None:
    stats = rq3._paired_comparison(
        [_ep(1, success=True), _ep(2, success=True)],
        [_ep(1, success=False)],
        n_boot=10,
        strict=False,
    )
    assert stats["n_paired"] == 1
    meta = stats["paired_meta"]
    assert meta["strict"] is False
    assert meta["strict_passed"] is False
    assert meta["missing_in_base"] == [2]
    assert stats["wm_only_wins"] == 1


def test_paired_comparison_excludes_and_reports_env_errors() -> None:
    stats = rq3._paired_comparison(
        [_ep(1, success=True), _ep(2, success=True, env_error=True)],
        [_ep(1, success=False), _ep(2, success=True)],
        n_boot=10,
    )
    assert stats["n_paired"] == 1  # only the clean pair is scored
    meta = stats["paired_meta"]
    assert meta["n_env_errors_wm"] == 1
    assert meta["env_error_tasks_wm"] == [2]
    assert meta["n_pairs_excluded_env_error"] == 1


def test_paired_comparison_all_env_errors_returns_no_clean_pairs() -> None:
    stats = rq3._paired_comparison(
        [_ep(1, success=True, env_error=True)],
        [_ep(1, success=True, env_error=True)],
        n_boot=10,
    )
    assert stats["n_paired"] == 0
    assert "env_error" in stats["error"]


def test_summarize_surfaces_env_errors() -> None:
    summary = rq3._summarize(
        [_ep(1, success=True, env_error=True), _ep(2, success=False)]
    )
    assert summary["n_env_errors"] == 1
    assert summary["env_error_tasks"] == [1]
    assert summary["n_env_error_successes"] == 1
    assert summary["summary_valid"] is False


# ---------------------------------------------------------------------------
# LLM-Direct live budget and reference validation
# ---------------------------------------------------------------------------


def test_merge_usage_sums_predictor_and_controller() -> None:
    merged = eb._merge_usage(
        [
            {"calls": 2, "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            {"calls": 5, "prompt_tokens": 1, "total_tokens": 4},
        ]
    )
    assert merged == {
        "calls": 7,
        "prompt_tokens": 11,
        "completion_tokens": 3,
        "total_tokens": 17,
    }


def test_predict_llm_direct_live_cost_counts_predictor_calls() -> None:
    budget = eb.predict_llm_direct_live_cost(
        n_tasks=2,
        max_steps=3,
        candidate_cap=4,
        planning_horizon=5,
        controller_calls_per_step=2,
    )
    assert budget["predicted_controller_calls_upper"] == 2 * 3 * 2
    assert budget["predicted_predictor_calls_upper"] == 2 * 3 * 4 * 5
    assert budget["predicted_total_calls_upper"] == 12 + 120


def _reference_doc() -> dict:
    episodes = [{"task_idx": 1, "max_steps": 10}, {"task_idx": 2, "max_steps": 10}]
    return {
        "env": "webshop",
        "task_indices": [1, 2],
        "llm_model": "gpt-x",
        "provenance": {"manifest_sha256": "abc"},
        "planner_config": {"planning_horizon": 3, "seed": 7},
        "world_model_agent": {"episodes": episodes},
        "react_baseline": {"episodes": episodes},
        "pure_wm_control": {"episodes": episodes},
        "h1_control": {"episodes": episodes},
    }


def _validate(doc: dict) -> None:
    eb._validate_reference_report(
        doc,
        path=Path("ref.json"),
        env="webshop",
        model="gpt-x",
        task_indices=[1, 2],
        manifest_sha256="abc",
        planning_horizon=3,
        max_steps=10,
        seed=7,
    )


def test_validate_reference_report_accepts_matching_scope() -> None:
    _validate(_reference_doc())


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda d: d.__setitem__("task_indices", [1, 3]), "task_indices mismatch"),
        (lambda d: d.__setitem__("env", "maze"), "env="),
        (lambda d: d["provenance"].__setitem__("manifest_sha256", "def"), "manifest_sha256"),
        (lambda d: d["planner_config"].__setitem__("planning_horizon", 1), "planning_horizon"),
        (
            lambda d: d["world_model_agent"]["episodes"].append({"task_idx": 2, "max_steps": 10}),
            "duplicate task_idx",
        ),
        (
            lambda d: d["pure_wm_control"]["episodes"][0].__setitem__("max_steps", 50),
            "max_steps mismatch",
        ),
    ],
)
def test_validate_reference_report_rejects_stale_scope(mutate, needle: str) -> None:
    doc = _reference_doc()
    mutate(doc)
    with pytest.raises(SystemExit, match=needle):
        _validate(doc)


# ---------------------------------------------------------------------------
# Frozen nested cohort
# ---------------------------------------------------------------------------


def _traj(item_id: str, n_steps: int, *, env: str = "webshop") -> Trajectory:
    return Trajectory(
        transitions=[
            Transition(
                observation=f"obs{i}",
                action=f"act{i}",
                next_observation=f"obs{i + 1}",
                reward=0.0,
                done=False,
            )
            for i in range(n_steps)
        ],
        env=env,
        item_id=item_id,
        task_idx=int(item_id.replace("task", "")),
        rollout_index=0,
        split="test",
        success=False,
        total_reward=0.0,
    )


def _cohort_doc(
    eval_path: Path,
    primary_ids: list[str],
    llm_ids: list[str],
    *,
    primary_horizon: int = 3,
    llm_horizon: int = 2,
    source_sha: str | None = None,
) -> dict:
    sha = source_sha or hashlib.sha256(eval_path.read_bytes()).hexdigest()
    return {
        "env": "webshop",
        "source_files": [{"path": str(eval_path), "sha256": sha}],
        "cohorts": {
            "primary": {
                "cohort_id": "primary",
                "max_horizon": primary_horizon,
                "n_transitions": len(primary_ids),
                "transition_ids": primary_ids,
            },
            "llm_direct": {
                "cohort_id": "llm",
                "max_horizon": llm_horizon,
                "n_transitions": len(llm_ids),
                "transition_ids": llm_ids,
            },
        },
    }


def _cohort_inputs(tmp_path: Path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text('{"dummy": true}\n', encoding="utf-8")
    trajs = [_traj("task3", 3), _traj("task4", 3)]
    primary = [f"webshop|test|task3|r0|s{i}" for i in range(3)] + [
        f"webshop|test|task4|r0|s{i}" for i in range(3)
    ]
    llm = [f"webshop|test|task3|r0|s{i}" for i in range(2)]
    return eval_path, trajs, primary, llm


def test_load_frozen_cohort_accepts_declared_nested_pair(tmp_path: Path) -> None:
    eval_path, trajs, primary, llm = _cohort_inputs(tmp_path)
    cohort_file = _write(tmp_path, "cohort.json", _cohort_doc(eval_path, primary, llm))
    p_trajs, l_trajs, p_desc, l_desc, meta = eb._load_frozen_cohort(
        cohort_file, trajs, [eval_path], "webshop"
    )
    assert p_desc["n_transitions"] == 6
    assert l_desc["n_transitions"] == 2
    assert meta["nesting"]["llm_direct_subset_of_primary"] is True
    assert meta["source_files_verified"] is True
    assert len(p_trajs) == 2 and len(l_trajs) == 1


def test_load_frozen_cohort_rejects_non_nested_llm_subset(tmp_path: Path) -> None:
    eval_path, trajs, primary, _ = _cohort_inputs(tmp_path)
    trajs = [*trajs, _traj("task5", 3)]
    outside = ["webshop|test|task5|r0|s0", "webshop|test|task5|r0|s1"]
    cohort_file = _write(
        tmp_path, "cohort.json", _cohort_doc(eval_path, primary, outside)
    )
    with pytest.raises(SystemExit, match=r"not nested in the primary cohort"):
        eb._load_frozen_cohort(cohort_file, trajs, [eval_path], "webshop")


def test_load_frozen_cohort_rejects_ids_absent_from_eval_split(tmp_path: Path) -> None:
    eval_path, trajs, primary, _ = _cohort_inputs(tmp_path)
    missing = ["webshop|test|task99|r0|s0", "webshop|test|task99|r0|s1"]
    cohort_file = _write(
        tmp_path, "cohort.json", _cohort_doc(eval_path, primary, missing)
    )
    with pytest.raises(SystemExit, match=r"does not resolve against this eval split"):
        eb._load_frozen_cohort(cohort_file, trajs, [eval_path], "webshop")


def test_load_frozen_cohort_rejects_source_hash_drift(tmp_path: Path) -> None:
    eval_path, trajs, primary, llm = _cohort_inputs(tmp_path)
    cohort_file = _write(
        tmp_path,
        "cohort.json",
        _cohort_doc(eval_path, primary, llm, source_sha="deadbeef"),
    )
    with pytest.raises(SystemExit, match=r"source hashes do not match"):
        eb._load_frozen_cohort(cohort_file, trajs, [eval_path], "webshop")


def test_load_frozen_cohort_rejects_missing_llm_spec(tmp_path: Path) -> None:
    eval_path, trajs, primary, _ = _cohort_inputs(tmp_path)
    doc = _cohort_doc(eval_path, primary, [])
    del doc["cohorts"]["llm_direct"]
    cohort_file = _write(tmp_path, "cohort.json", doc)
    with pytest.raises(SystemExit, match=r"missing \['llm_direct'\]"):
        eb._load_frozen_cohort(cohort_file, trajs, [eval_path], "webshop")


def test_load_frozen_cohort_rejects_declared_count_or_sha_drift(tmp_path: Path) -> None:
    eval_path, trajs, primary, llm = _cohort_inputs(tmp_path)
    doc = _cohort_doc(eval_path, primary, llm)
    doc["cohorts"]["primary"]["n_transitions"] = 7
    with pytest.raises(SystemExit, match=r"n_transitions drift"):
        eb._load_frozen_cohort(
            _write(tmp_path, "c1.json", doc), trajs, [eval_path], "webshop"
        )
    doc = _cohort_doc(eval_path, primary, llm)
    doc["cohorts"]["primary"]["cohort_sha256"] = "not-the-real-sha"
    with pytest.raises(SystemExit, match=r"sha256 drift"):
        eb._load_frozen_cohort(
            _write(tmp_path, "c2.json", doc), trajs, [eval_path], "webshop"
        )


# ---------------------------------------------------------------------------
# Live evaluation wiring: predictor usage, effective horizon, env_error report
# ---------------------------------------------------------------------------


def _reusable_entry(method: str = "llm_direct", **overrides) -> dict:
    sec = {
        "planning_horizon": 3,
        "max_steps": 10,
        "episodes": [_ep(1), _ep(2)],
        "llm_usage_breakdown": {"controller": {}, "predictor": {}, "total": {}},
        "cost_prediction": {"predicted_total_calls_upper": 1},
        "env_errors": {"count": 0, "summary_valid": True},
    }
    sec.update(overrides)
    return {"rq12": {"observation_fit": {}}, "rq3": sec}


def test_rq3_entry_reusable_accepts_matching_llm_direct_block() -> None:
    ok, why = eb._rq3_entry_reusable(
        _reusable_entry(), "llm_direct", [1, 2], planning_horizon=3, max_steps=10
    )
    assert ok and why == ""


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"planning_horizon": 1}, "planning_horizon"),
        ({"max_steps": 1}, "max_steps"),
        ({"episodes": [_ep(1)]}, "missing"),
        ({"llm_usage_breakdown": None}, "breakdown"),
        ({"cost_prediction": None}, "cost_prediction"),
        ({"env_errors": None}, "env_error"),
        ({"env_errors": {"count": 1, "summary_valid": False}}, "env_error rows"),
    ],
)
def test_rq3_entry_reusable_rejects_stale_or_incomplete_blocks(
    overrides: dict, needle: str
) -> None:
    ok, why = eb._rq3_entry_reusable(
        _reusable_entry(**overrides),
        "llm_direct",
        [1, 2],
        planning_horizon=3,
        max_steps=10,
    )
    assert not ok
    assert needle in why


def test_rq3_entry_reusable_requires_breakdown_only_for_llm_direct() -> None:
    entry = _reusable_entry("pomdp_coder", llm_usage_breakdown=None, cost_prediction=None)
    entry["rq3"]["method"] = "pomdp_coder"
    ok, why = eb._rq3_entry_reusable(
        entry, "pomdp_coder", [1, 2], planning_horizon=3, max_steps=10
    )
    assert ok, why


def test_evaluate_live_rq3_aggregates_predictor_usage_and_env_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePredictorClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_usage(self) -> dict:
            return {"calls": 2, "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}

    class FakeWM:
        def __init__(self) -> None:
            self.llm = FakePredictorClient()
            self.predict_calls = 5

    class FakeAgent:
        MAX_CANDIDATES = 4

        def __init__(self, env, llm, wm, **kwargs) -> None:
            self.env = env
            self.llm = llm
            self.world_model = wm
            self.horizon = kwargs.get("planning_horizon")

        def name(self) -> str:
            return "fake_agent"

        def search_budget(self) -> dict:
            return {"candidate_cap": self.MAX_CANDIDATES, "beam_width_used_peak": 1}

    def fake_run_arm_episodes(name, task_indices, *, max_steps, workers, make_worker_bundle):
        agents = [make_worker_bundle()[2] for _ in range(workers)]
        episodes = [
            _ep(t, success=True, env_error=(t == 2)) for t in task_indices
        ]
        return episodes, {}, agents, 0.0

    monkeypatch.setattr(eb, "WorldModelAgent", FakeAgent)
    monkeypatch.setattr(
        eb, "_make_env_client", lambda *a, **k: ("fake-env", object())
    )
    monkeypatch.setattr(eb, "_run_arm_episodes", fake_run_arm_episodes)

    result = eb._evaluate_live_rq3(
        "llm_direct",
        FakeWM,
        "webshop",
        [1, 2],
        llm_model="fake",
        api_base="",
        env_server_base="",
        max_steps=4,
        planning_horizon=3,
        workers=2,
        seed=7,
    )

    # Each worker's predictor client contributed 2 calls; the controller client
    # is real but unused in this fake run.
    assert result["llm_usage_breakdown"]["predictor_clients"] == 2
    assert result["llm_usage_breakdown"]["predictor"]["calls"] == 4
    assert result["llm_usage_breakdown"]["total"]["calls"] == 4
    assert result["llm_usage"]["calls"] == 4
    assert result["cost_prediction"]["observed_predictor_calls"] == 10
    assert result["cost_prediction"]["observed_total_calls"] == 4
    assert result["cost_prediction"]["candidate_cap"] == 4
    assert result["cost_prediction"]["planning_horizon"] == 3
    assert result["env_errors"]["count"] == 1
    assert result["env_errors"]["task_indices"] == [2]
    assert result["env_errors"]["scored_despite_env_error"] == [2]
    assert result["env_errors"]["summary_valid"] is False
