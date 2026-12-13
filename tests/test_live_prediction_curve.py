import hashlib
import json
from types import SimpleNamespace

import pytest

from patchworld.cli.external_baselines import _matched_training_indices
from patchworld.cli.rq3_agent_eval import _merge_residual_stats
from patchworld.residual_memory import EpisodicResidualWorldModel
from patchworld.world_model_agent import _instantiate_belief_actions, run_episode, WorldModelAgent
from patchworld.worldmodel_evaluator import summarize_live_prediction_curve


class _Base:
    def init_belief(self):
        return {"location": "room", "n": -1}

    def correct_belief(self, prior, obs):
        return {**prior, "n": int(obs.split()[-1])}

    def predict_belief(self, state, action):
        return {**state, "n": state["n"] + (1 if action == "advance" else -1)}

    def readout_observation(self, state, action=""):
        return f"number {state['n']}"

    def check_precondition(self, state, action):
        return action != "back" or state["n"] > 0, ""

    def predict_signals(self, state, action, next_state):
        return {"reward": float(next_state["n"] - state["n"])}


def test_text_residual_without_memory_preserves_base_planner_contract():
    wm = EpisodicResidualWorldModel(_Base(), [])
    initial = wm.init_belief_from_observation("number 0")
    predicted = wm.predict_belief(initial, "advance")
    assert not wm.check_precondition(initial, "back")[0]
    assert wm.predict_signals(initial, "advance", predicted) == {"reward": 1.0}
    assert _instantiate_belief_actions(initial, "alfworld") == ["examine room"]
    assert wm.readout_observation(predicted, "advance") == "number 1"
    assert predicted.last_obs == "number 1"


class _LiveEnv:
    def reset(self, task_idx):
        self.state = "number 0"

    def observe(self):
        return self.state

    def get_available_actions(self):
        return ["advance"]

    def step(self, action):
        assert action == "advance"
        # A deliberately unmodelled transition on step one. The model must
        # forecast from the corrected live observation on step two, not 1.
        self.state = "number 7" if self.state == "number 0" else "number 8"
        return SimpleNamespace(state=self.state, reward=0, done=False)


def test_live_forecast_precedes_feedback_and_next_step_uses_correction():
    ag = WorldModelAgent("toy", None, _Base(), selector_mode="pure_wm", track_live_fidelity=True)
    result = run_episode(ag, _LiveEnv(), task_idx=19, max_steps=2)
    curve = summarize_live_prediction_curve([result])["token_f1_by_step"]
    assert curve["1"]["mean_token_f1"] == 0.5
    assert curve["2"]["mean_token_f1"] == 1.0
    assert curve["2"]["n"] == 1
    assert result["agent_stats"]["wm_sim_steps"] == 2


def test_worker_residual_rates_use_combined_denominators():
    def worker(calls, hits, errors):
        return SimpleNamespace(residual_stats={"runtime": {
            "predict_calls": calls, "executable_patch_hits": hits,
            "patch_hit_rate": hits / calls, "per_patch_exceptions": errors,
        }})

    stats = _merge_residual_stats([worker(3, 1, {}), worker(9, 2, {"0": 1})])
    assert stats["n_workers"] == 2
    assert stats["runtime"]["patch_hit_rate"] == 0.25
    assert stats["runtime"]["per_patch_exceptions"] == {"0": 1}


def test_matched_training_indices_preserve_order_and_reject_drift():
    kwargs = dict(env="maze", train_hashes={"train": "sha"}, repair_hashes={"repair": "sha"}, train_size=3, repair_size=2)
    report = {"env": "maze", "train_size_used": 2, "val_repair_size_used": 1,
              "provenance": {"train_sha256": kwargs["train_hashes"], "val_repair_sha256": kwargs["repair_hashes"]}}
    prov = report["provenance"]
    for role, ids in (("train", [2, 0]), ("val_repair", [1])):
        prov[f"selected_{role}_indices"] = ids
        prov[f"selected_{role}_indices_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert _matched_training_indices(report, **kwargs) == ([2, 0], [1])
    prov["selected_train_indices"] = [0, 2]
    with pytest.raises(SystemExit, match="invalid or missing ordered training indices"):
        _matched_training_indices(report, **kwargs)
