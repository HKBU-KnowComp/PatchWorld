"""Unit tests for E6/P3 logged-action discrimination.

These tests use scripted, zero-LLM world models to pin down candidate
determinism, tie handling, action sensitivity, and denominator/error reporting.
The final test is a small DEV-split sanity check against a checked-in executable
maze program; it never reads the locked test split and makes no LLM calls.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from patchworld.worldmodel_data import Transition, Trajectory, load_trajectories
from patchworld.worldmodel_evaluator import (
    action_vocabulary_sha256,
    build_action_candidate_sets,
    build_train_action_vocabulary,
    compute_logged_action_discrimination,
    make_transition_id,
    normalize_action,
)
from patchworld.worldmodel_validator import load_model_from_code


class ScriptedWorldModel:
    """Minimal deterministic model whose readout is keyed by action."""

    def __init__(self, predictions, *, fail_actions=(), mutates=False):
        self.predictions = dict(predictions)
        self.fail_actions = set(fail_actions)
        self.mutates = mutates
        self.calls = []

    def init_belief(self):
        return {"step": 0}

    def correct_belief(self, belief, obs_text):
        return dict(belief)

    def predict_belief(self, belief, action):
        self.calls.append(action)
        if action in self.fail_actions:
            raise RuntimeError("scripted failure")
        if self.mutates:
            belief["last_action"] = action
        return {"last_action": action}

    def readout_observation(self, belief, action=""):
        return self.predictions.get(action, self.predictions.get("*", ""))


def _transition(observation, action, next_observation):
    return Transition(
        observation=observation,
        action=action,
        next_observation=next_observation,
        reward=0.0,
        done=False,
    )


def _trajectory(transitions, *, env="toy", item_id="item1", split="dev"):
    return Trajectory(
        transitions=transitions,
        env=env,
        item_id=item_id,
        task_idx=0,
        rollout_index=0,
        split=split,
        success=False,
        total_reward=0.0,
    )


def _train_trajectories():
    return [
        _trajectory(
            [
                _transition("train obs", "a_true", "train next"),
                _transition("train obs", "a_neg1", "train next"),
                _transition("train obs", "a_neg2", "train next"),
            ]
        )
    ]


def _one_transition(next_observation="x y z", action="a_true"):
    return [
        _trajectory(
            [_transition("eval obs at t", action, next_observation)],
            item_id="eval-item",
        )
    ]


def test_normalize_action_and_vocabulary_are_order_independent():
    assert normalize_action("  Move   UP ") == "move up"

    # The same normalized action spelled with different case/whitespace must
    # produce one canonical surface, independent of trajectory order.
    first = _trajectory([_transition("o", "Move  UP", "n")])
    second = _trajectory([_transition("o", "move up", "n")])
    vocab_a = build_train_action_vocabulary([first, second])
    vocab_b = build_train_action_vocabulary([second, first])
    assert vocab_a == vocab_b == {"move up": "Move UP"}
    assert action_vocabulary_sha256(vocab_a) == action_vocabulary_sha256(vocab_b)

    vocabulary = build_train_action_vocabulary(_train_trajectories())
    assert list(vocabulary) == sorted(vocabulary)
    assert action_vocabulary_sha256({"b": "B", "a": "A"}) == action_vocabulary_sha256(
        {"a": "A", "b": "B"}
    )

    # An explicit candidate_actions override is canonicalized the same way.
    eval_trajs = _one_transition()
    explicit_a = build_action_candidate_sets(
        eval_trajs,
        candidate_actions=["Move UP", "move up", "other"],
        candidate_k=1,
        seed=2,
        env_name="toy",
    )
    explicit_b = build_action_candidate_sets(
        eval_trajs,
        candidate_actions=["other", "move up", "Move UP"],
        candidate_k=1,
        seed=2,
        env_name="toy",
    )
    assert explicit_a["vocabulary_sha256"] == explicit_b["vocabulary_sha256"]
    assert explicit_a["candidate_sets"] == explicit_b["candidate_sets"]


def test_candidate_sets_are_deterministic_and_always_include_logged_action():
    train = _train_trajectories()
    eval_trajs = _one_transition()
    kwargs = dict(
        train_trajectories=train,
        candidate_k=2,
        seed=7,
        env_name="toy",
    )
    first = build_action_candidate_sets(eval_trajs, **kwargs)
    second = build_action_candidate_sets(eval_trajs, **kwargs)

    assert first["candidate_sets"] == second["candidate_sets"]
    assert first["vocabulary_sha256"] == second["vocabulary_sha256"]
    assert first["n_steps_scanned"] == 1
    assert first["n_candidate_set_ids"] == 1
    assert first["duplicate_candidate_set_ids"] == 0

    (candidate_set_id, candidates), = first["candidate_sets"].items()
    assert candidate_set_id.endswith("|a_true")
    assert candidates[0] == "a_true"
    assert candidates[1:] == ["a_neg1", "a_neg2"]
    assert len(candidates) == 3


def test_duplicate_candidate_set_ids_are_reported():
    traj_a = _trajectory([_transition("o", "a_true", "x y z")], item_id="same")
    traj_b = _trajectory([_transition("o", "a_true", "x y z")], item_id="same")
    report = build_action_candidate_sets(
        [traj_a, traj_b],
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )
    assert report["n_steps_scanned"] == 2
    assert report["n_candidate_set_ids"] == 1
    assert report["duplicate_candidate_set_ids"] == 1


def test_negatives_come_from_train_only_not_eval_actions():
    eval_trajs = [_trajectory([_transition("o", "eval_only", "x y z")])]
    recorder = []
    report = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "x y z"}),
        eval_trajs,
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
        decision_recorder=recorder,
    )
    candidates = recorder[0]["candidate_actions"]
    assert candidates[0] == "eval_only"
    assert set(candidates[1:]) <= {"a_true", "a_neg1", "a_neg2"}
    assert report["n_evaluated"] == 1


def test_two_models_see_the_same_candidate_sets():
    eval_trajs = [
        _trajectory(
            [
                _transition("obs 0", "a_true", "x y z"),
                _transition("obs 1", "a_neg1", "x y"),
            ],
            item_id="shared",
        )
    ]
    kwargs = dict(
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
        seed=5,
    )
    rec_a, rec_b = [], []
    report_a = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "x y z"}),
        eval_trajs,
        decision_recorder=rec_a,
        **kwargs,
    )
    report_b = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "something else entirely"}),
        eval_trajs,
        decision_recorder=rec_b,
        **kwargs,
    )
    assert [row["candidate_set_id"] for row in rec_a] == [
        row["candidate_set_id"] for row in rec_b
    ]
    assert [row["candidate_actions"] for row in rec_a] == [
        row["candidate_actions"] for row in rec_b
    ]
    assert report_a["candidate_sets_sha256"] == report_b["candidate_sets_sha256"]
    assert report_a["n_candidate_sets_hashed"] == 2


def test_top1_and_auc_count_ties_explicitly():
    model = ScriptedWorldModel(
        {"a_true": "x y z", "a_neg1": "x y z", "a_neg2": "q"}
    )
    recorder = []
    report = compute_logged_action_discrimination(
        model,
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
        decision_recorder=recorder,
    )

    assert report["available"] is True
    assert report["n_evaluated"] == 1
    assert report["n_wins"] == 1
    assert report["n_ties"] == 1
    assert report["n_losses"] == 0
    assert report["logged_action_top1_rate"] == 0.5
    assert report["logged_action_top1_not_beaten_rate"] == 1.0
    assert report["logged_action_top1_strict_rate"] == 0.0
    assert report["logged_action_top1_tied_rate"] == 1.0
    assert report["logged_action_auc"] == 0.75
    assert report["logged_action_auc_pooled"] == 0.75
    assert report["logged_action_mean_rank"] == 1.5
    assert report["logged_action_mrr"] == round(1.0 / 1.5, 4)
    assert recorder[0]["candidate_actions"][0] == "a_true"
    assert recorder[0]["ties"] == 1
    assert recorder[0]["top1_not_beaten"] is True
    assert recorder[0]["top1_tied"] is True


def test_all_tied_predictions_are_chance_level_not_perfect():
    model = ScriptedWorldModel({"*": "x y z"})
    report = compute_logged_action_discrimination(
        model,
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )

    assert report["logged_action_top1_rate"] == round(1.0 / 3.0, 4)
    assert report["logged_action_top1_not_beaten_rate"] == 1.0
    assert report["logged_action_top1_strict_rate"] == 0.0
    assert report["logged_action_top1_tied_rate"] == 1.0
    assert report["logged_action_auc"] == 0.5
    assert report["logged_action_mean_rank"] == 2.0
    assert report["logged_action_tie_rate"] == 1.0
    assert report["action_sensitivity_rate"] == 0.0
    assert report["prediction_diversity_mean"] == round(1.0 / 3.0, 4)


def test_action_sensitivity_and_errors_use_clear_denominators():
    model = ScriptedWorldModel(
        {"a_true": "x y z", "a_neg1": "x y", "a_neg2": "q"},
        fail_actions={"a_neg2"},
    )
    report = compute_logged_action_discrimination(
        model,
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )

    assert report["n_candidate_predictions"] == 3
    assert report["n_candidate_predict_errors"] == 1
    assert report["n_empty_predictions"] == 1
    assert report["n_transitions_with_prediction_error"] == 1
    assert report["n_transitions_logged_action_empty"] == 0
    assert report["action_sensitivity_rate"] == 1.0
    assert report["action_sensitivity_mean_negative_difference"] == 1.0
    # The failed negative is scored as an empty prediction (0.0), so it cannot
    # improve the model's discrimination score.
    assert report["logged_action_top1_not_beaten_rate"] == 1.0
    assert report["logged_action_top1_strict_rate"] == 1.0
    assert report["logged_action_top1_tied_rate"] == 0.0
    assert report["logged_action_auc"] == 1.0


def test_action_sensitivity_ignores_whitespace_only_differences():
    model = ScriptedWorldModel(
        {"a_true": "x y z", "a_neg1": "x  y z", "a_neg2": "x y  z"}
    )
    report = compute_logged_action_discrimination(
        model,
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )
    assert report["action_sensitivity_rate"] == 0.0
    assert report["prediction_diversity_mean"] == round(1.0 / 3.0, 4)


def test_all_empty_predictions_are_chance_and_non_degenerate_rate_is_null():
    report = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": ""}),
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )
    assert report["logged_action_top1_rate"] == round(1.0 / 3.0, 4)
    assert report["logged_action_auc"] == 0.5
    assert report["n_transitions_all_empty_predictions"] == 1
    assert report["n_evaluated_non_degenerate"] == 0
    assert report["logged_action_top1_rate_non_degenerate"] is None
    assert report["logged_action_auc_non_degenerate"] is None


def test_failed_logged_action_prediction_loses_to_a_negative():
    model = ScriptedWorldModel(
        {"a_true": "", "a_neg1": "x y", "a_neg2": "x"},
        fail_actions={"a_true"},
    )
    report = compute_logged_action_discrimination(
        model,
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )

    assert report["n_transitions_logged_action_empty"] == 1
    assert report["logged_action_auc"] == 0.0
    assert report["logged_action_top1_rate"] == 0.0
    assert report["logged_action_top1_not_beaten_rate"] == 0.0
    assert report["logged_action_top1_strict_rate"] == 0.0
    assert report["logged_action_top1_tied_rate"] == 0.0
    assert report["logged_action_mean_rank"] == 3.0


def test_llm_backed_model_is_skipped_without_calls():
    model = ScriptedWorldModel({"*": "x y z"})
    model.llm = object()
    report = compute_logged_action_discrimination(
        model,
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )

    assert report["available"] is False
    assert report["skipped"] is True
    assert report["reason"] == "llm_backed_model_would_require_paid_calls"
    assert model.calls == []


def test_missing_train_vocabulary_is_an_explicit_error():
    report = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "x y z"}),
        _one_transition(),
        train_trajectories=[],
        candidate_k=2,
        env_name="toy",
    )

    assert report["available"] is False
    assert report["skipped"] is False
    assert report["reason"] == "no_train_action_vocabulary"
    assert report["n_transitions"] == 1
    assert report["n_evaluated"] == 0
    assert report["n_skipped_no_negatives"] == 1
    assert report["n_skipped_total"] == 1
    assert report["n_transitions"] == report["n_evaluated"] + report["n_skipped_total"]


def test_degenerate_transitions_are_skipped_and_counted():
    eval_trajs = [
        _trajectory([_transition("obs 0", "a_true", "x y z")], item_id="normal"),
        _trajectory([_transition("obs 1", "a_true", "")], item_id="empty-target"),
        _trajectory([_transition("obs 2", "   ", "x y z")], item_id="empty-action"),
    ]
    report = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "x y z"}),
        eval_trajs,
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
    )

    assert report["n_transitions"] == 3
    assert report["n_evaluated"] == 1
    assert report["n_skipped_empty_target"] == 1
    assert report["n_skipped_empty_logged_action"] == 1
    assert report["n_skipped_total"] == 2
    assert report["n_transitions"] == report["n_evaluated"] + report["n_skipped_total"]
    assert report["n_candidate_predictions"] == 3


def test_cohort_filter_keeps_original_transition_ids_in_records():
    eval_trajs = [
        _trajectory(
            [
                _transition("obs 0", "a_true", "x y z"),
                _transition("obs 1", "a_neg1", "x y"),
            ],
            item_id="cohort-item",
        )
    ]
    first_id = make_transition_id(eval_trajs[0], 0, trajectory_index=0)
    recorder = []
    report = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "x y z"}),
        eval_trajs,
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
        cohort={"transition_ids": [first_id], "cohort_id": "unit"},
        decision_recorder=recorder,
    )

    assert report["cohort"]["cohort_id"] == "unit"
    assert report["n_transitions"] == 1
    assert report["n_evaluated"] == 1
    assert recorder[0]["transition_id"] == first_id


def test_report_is_deterministic_across_fresh_model_instances():
    kwargs = dict(
        train_trajectories=_train_trajectories(),
        candidate_k=2,
        env_name="toy",
        seed=3,
    )
    first = compute_logged_action_discrimination(
        ScriptedWorldModel({"a_true": "x y z", "a_neg1": "x y", "a_neg2": "q"}),
        _one_transition(),
        **kwargs,
    )
    second = compute_logged_action_discrimination(
        ScriptedWorldModel({"a_true": "x y z", "a_neg1": "x y", "a_neg2": "q"}),
        _one_transition(),
        **kwargs,
    )
    assert first == second


@pytest.mark.parametrize("candidate_k", [0, 1, 3, 10])
def test_candidate_count_is_bounded_by_train_vocabulary(candidate_k):
    report = compute_logged_action_discrimination(
        ScriptedWorldModel({"*": "x y z"}),
        _one_transition(),
        train_trajectories=_train_trajectories(),
        candidate_k=candidate_k,
        env_name="toy",
    )
    assert report["n_transitions"] == report["n_evaluated"] + report["n_skipped_total"]
    if candidate_k == 0:
        assert report["available"] is False
        assert report["reason"] == "no_evaluable_transitions"
        assert report["n_evaluated"] == 0
        assert report["n_skipped_no_negatives"] == 1
    else:
        assert report["n_evaluated"] == 1
        assert report["candidate_k_effective_max"] == min(candidate_k, 2)


def test_maze_dev_split_zero_llm_sanity():
    repo = Path(__file__).resolve().parents[1]
    train_path = repo / "artifacts/patchworld/splits_v2/maze/train.jsonl"
    dev_path = repo / "artifacts/patchworld/splits_v2/maze/val_select.jsonl"
    model_path = repo / "examples/generated_world_models/maze_benchmark_world_model.py"
    if not (train_path.exists() and dev_path.exists() and model_path.exists()):
        pytest.skip("maze DEV fixture or example model is not present")

    train_trajs = load_trajectories([train_path])
    dev_trajs = load_trajectories([dev_path])
    model, load_error = load_model_from_code(model_path.read_text(encoding="utf-8"))
    assert load_error == ""
    assert model is not None

    report = compute_logged_action_discrimination(
        model,
        dev_trajs,
        train_trajectories=train_trajs,
        candidate_k=3,
        env_name="maze",
        seed=11,
    )

    assert report["available"] is True
    assert report["n_transitions"] == sum(len(t.transitions) for t in dev_trajs)
    assert report["n_evaluated"] == report["n_transitions"]
    assert report["candidate_vocab_size"] == 4
    assert report["n_candidate_predict_errors"] == 0
    assert report["n_transitions_logged_action_empty"] == 0
    assert report["n_duplicate_candidate_set_ids"] == 0
    assert 0.0 <= report["logged_action_top1_rate"] <= 1.0
    assert 0.0 <= report["logged_action_auc"] <= 1.0
    assert 0.0 <= report["action_sensitivity_rate"] <= 1.0
    assert (
        report["logged_action_top1_not_beaten_rate"]
        >= report["logged_action_top1_strict_rate"]
    )

    # The DEV split, not the locked test split, is used here. Two fresh model
    # instances must produce byte-identical metric values.
    model_again, _ = load_model_from_code(model_path.read_text(encoding="utf-8"))
    report_again = compute_logged_action_discrimination(
        model_again,
        dev_trajs,
        train_trajectories=train_trajs,
        candidate_k=3,
        env_name="maze",
        seed=11,
    )
    assert report == report_again
