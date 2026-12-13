"""Focused S0 runtime-integrity tests (no network, no live LLM calls).

Covers:
  * bounded timeouts for generated CPU guards in the main thread and worker threads
  * validator runtime-limit reporting + premature-terminal-signal detection
  * belief-residual no-op detection / empirical pruning safety (WebShop clicks, reward, done)
  * chosen-prior commit for the thin candidate pool and the evaluated path
  * PoE stale ``obs_override`` clearing and ReAct observation truncation budget
"""

from __future__ import annotations

import copy
import sys
import threading
import time

import pytest

from patchworld.belief_residual import (
    BeliefExecutableResidualWorldModel,
    BeliefSignatureBucket,
    _is_noop_observation,
    mine_belief_residuals,
)
from patchworld.cli.external_baselines import PoEWorldAdaptedModel
from patchworld.world_model_agent import (
    WorldModelAgent,
    _format_react_observation,
)
from patchworld.worldmodel_base import BaseWorldModel
from patchworld.worldmodel_data import Trajectory, Transition
from patchworld.worldmodel_validator import (
    _call_with_timeout,
    timeout_capabilities,
    validate_model,
)


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------


class _DictWM(BaseWorldModel):
    """Minimal dict-backed world model with configurable terminal predictions."""

    def __init__(self, *, pred_done: bool = False, signal_done: bool = False):
        self.pred_done = pred_done
        self.signal_done = signal_done
        self.predict_calls: list[str] = []
        self.correct_calls: list[str] = []

    def init_belief(self):
        return {"n": 0}

    def parse_observation(self, obs_text):
        return {"text": str(obs_text)}

    def extract_valid_action_forms(self):
        return {}

    def correct_belief(self, belief_prior, obs_text):
        self.correct_calls.append(obs_text)
        out = copy.deepcopy(belief_prior) if isinstance(belief_prior, dict) else {}
        out.update(self.parse_observation(obs_text))
        out.pop("done", None)
        return out

    def predict_belief(self, belief, action):
        self.predict_calls.append(action)
        out = copy.deepcopy(belief) if isinstance(belief, dict) else {}
        out["n"] = int(out.get("n", 0)) + 1
        out["last_action"] = action
        if self.pred_done:
            out["done"] = 1.0
        return out

    def readout_observation(self, belief, action=""):
        if isinstance(belief, dict) and "text" in belief:
            return str(belief["text"])
        return "obs"

    def predict_signals(self, belief, action, next_belief=None):
        return {"done": 1.0 if self.signal_done else 0.0, "reward": 0.0}


class _NoLLM:
    def generate(self, *args, **kwargs):  # pragma: no cover - must never fire
        raise AssertionError("LLM must not be called on the zero-LLM path")


def _traj(
    transitions,
    *,
    env: str = "custom",
    split: str = "train",
    success: bool = False,
) -> Trajectory:
    return Trajectory(
        transitions=list(transitions),
        env=env,
        item_id="item-0",
        task_idx=0,
        rollout_index=0,
        split=split,
        success=success,
        total_reward=float(sum(t.reward for t in transitions)),
    )


# ---------------------------------------------------------------------------
# Bounded timeout guard (main thread + worker thread)
# ---------------------------------------------------------------------------


def test_timeout_capabilities_report_mode_and_limits():
    main_caps = timeout_capabilities()
    assert main_caps["is_main_thread"] is True
    assert main_caps["mode"] in {"signal", "trace", "none"}
    assert isinstance(main_caps["notes"], str) and main_caps["notes"]
    assert main_caps["interrupts_python"] is (main_caps["mode"] != "none")

    worker_caps: dict = {}
    done = threading.Event()

    def _worker():
        worker_caps.update(timeout_capabilities())
        done.set()

    t = threading.Thread(target=_worker)
    t.start()
    assert done.wait(5.0)
    t.join(5.0)
    assert worker_caps["is_main_thread"] is False
    assert worker_caps["mode"] in {"trace", "none"}
    if worker_caps["mode"] == "trace":
        assert worker_caps["interrupts_python"] is True
        assert worker_caps["interrupts_c_extensions"] is False


def test_worker_thread_guard_is_bounded_and_raises_timeout():
    stop = threading.Event()
    outcome: dict = {}

    def _spin():
        # Bounded escape hatch: if the trace guard ever failed, the test can still stop the
        # thread instead of leaking a hot spinner for the rest of the session.
        while not stop.is_set():
            pass

    def _worker():
        t0 = time.monotonic()
        try:
            _call_with_timeout(_spin, timeout_s=0.2)
            outcome["result"] = "completed"
        except TimeoutError:
            outcome["result"] = "timeout"
        except BaseException as exc:  # pragma: no cover - diagnostics
            outcome["result"] = type(exc).__name__
        finally:
            outcome["elapsed"] = time.monotonic() - t0
            stop.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(5.0)
    assert not t.is_alive(), "worker thread hung: trace timeout guard did not fire"
    assert outcome["result"] == "timeout"
    assert outcome["elapsed"] < 2.0


def test_worker_trace_guard_restores_tracer_and_does_not_poison_thread():
    results: dict = {}
    stop = threading.Event()

    def _spin():
        while not stop.is_set():
            pass

    def _worker():
        try:
            _call_with_timeout(_spin, timeout_s=0.1)
            results["first"] = "completed"
        except TimeoutError:
            results["first"] = "timeout"
        finally:
            stop.set()
        results["trace_after"] = sys.gettrace()
        results["second"] = _call_with_timeout(lambda: 42, timeout_s=1.0)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(5.0)
    assert not t.is_alive()
    assert results["first"] == "timeout"
    assert results["trace_after"] is None
    assert results["second"] == 42


def test_worker_thread_validate_model_honours_method_timeout():
    loop_model = """
from patchworld.worldmodel_base import BaseWorldModel


class LoopWorldModel(BaseWorldModel):
    def init_belief(self):
        return {}

    def parse_observation(self, obs_text):
        for _ in range(50_000_000):
            pass
        return {}

    def extract_valid_action_forms(self):
        return {}

    def correct_belief(self, belief, obs_text):
        return dict(belief or {})

    def predict_belief(self, belief, action):
        return dict(belief or {})

    def readout_observation(self, belief, action=""):
        return "obs"
"""
    traj = _traj([Transition("a", "go", "b", reward=0.0, done=False)])
    outcome: dict = {}

    def _worker():
        t0 = time.monotonic()
        report: dict = {}
        errors = validate_model(
            loop_model,
            [traj],
            max_trajectories=1,
            method_timeout_s=0.2,
            runtime_report=report,
        )
        outcome["elapsed"] = time.monotonic() - t0
        outcome["errors"] = errors
        outcome["report"] = report

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(10.0)
    assert not t.is_alive(), "validate_model worker hung despite method timeout"
    assert outcome["elapsed"] < 5.0
    assert outcome["report"]["mode"] == "trace"
    assert outcome["report"]["interrupts_c_extensions"] is False
    assert any("timed out" in str(e.get("got", "")) for e in outcome["errors"])


def test_nested_signal_timeouts_restore_the_outer_guard():
    if timeout_capabilities()["mode"] != "signal":
        pytest.skip("SIGALRM interval timer is unavailable on this platform")

    def _inner():
        time.sleep(0.05)

    def _outer():
        _call_with_timeout(_inner, timeout_s=0.1)
        # Escape hatch so a lost outer timer cannot hang the suite; the outer guard should
        # interrupt this loop well before the 1s fallback deadline.
        fallback_deadline = time.monotonic() + 1.0
        while time.monotonic() < fallback_deadline:
            pass

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        _call_with_timeout(_outer, timeout_s=0.3)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.9


def test_main_thread_signal_guard_is_bounded():
    if timeout_capabilities()["mode"] != "signal":
        pytest.skip("SIGALRM interval timer is unavailable on this platform")

    stop = threading.Event()

    def _spin():
        while not stop.is_set():
            pass

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        _call_with_timeout(_spin, timeout_s=0.15)
    elapsed = time.monotonic() - t0
    stop.set()
    assert elapsed < 2.0


# ---------------------------------------------------------------------------
# Validator correctness + runtime-limit reporting
# ---------------------------------------------------------------------------


_TERMINAL_SIGNAL_MODEL = '''
from patchworld.worldmodel_base import BaseWorldModel


class TerminalSignalWorldModel(BaseWorldModel):
    def init_belief(self):
        return {}

    def parse_observation(self, obs_text):
        return {"text": str(obs_text)}

    def extract_valid_action_forms(self):
        return {}

    def correct_belief(self, belief, obs_text):
        out = dict(belief or {})
        out["text"] = str(obs_text)
        return out

    def predict_belief(self, belief, action):
        out = dict(belief or {})
        out["last_action"] = str(action)
        return out

    def readout_observation(self, belief, action=""):
        return str((belief or {}).get("text", "obs"))

    def predict_signals(self, belief, action, next_belief=None):
        return {"done": 1.0, "reward": 1.0}
'''


@pytest.mark.parametrize(
    "reward,done,expect_signal",
    [
        (0.0, False, True),
        (1.0, False, False),
        (0.0, True, False),
    ],
)
def test_validator_premature_terminal_signal(reward, done, expect_signal):
    traj = _traj([Transition("a", "go", "b", reward=reward, done=done)])
    errors = validate_model(_TERMINAL_SIGNAL_MODEL, [traj], max_trajectories=1)
    flagged = any(e.get("error_type") == "premature_terminal_signal" for e in errors)
    assert flagged is expect_signal


def test_validator_reports_timeout_mode_and_limit_notes():
    report: dict = {}
    traj = _traj([Transition("a", "go", "b", reward=0.0, done=False)])
    validate_model(
        _TERMINAL_SIGNAL_MODEL,
        [traj],
        max_trajectories=1,
        method_timeout_s=0.5,
        runtime_report=report,
    )
    assert report["validator"] == "validate_model"
    assert report["timeout_s"] == 0.5
    assert report["mode"] in {"signal", "trace", "none"}
    assert report["timeout_capabilities"]["mode"] == report["mode"]
    assert report["notes"]


# ---------------------------------------------------------------------------
# Belief-residual no-op detection / pruning safety
# ---------------------------------------------------------------------------


def test_noop_detection_ignores_meaningful_transitions():
    # Positive reward / terminal transitions are never no-ops, even with identical text.
    assert _is_noop_observation("s", "s", action="look", reward=1.0, done=False) is False
    assert _is_noop_observation("s", "s", action="look", reward=0.0, done=True) is False

    # WebShop product/link clicks can be meaningful even when visible text is unchanged.
    assert _is_noop_observation("s", "s", action="click[item b0abc12345]") is False
    # Navigation clicks that genuinely leave the page unchanged are still no-ops.
    assert _is_noop_observation("s", "s", action="click[next >]") is True
    assert _is_noop_observation("s", "s", action="look") is True

    # Long observation text that merely mentions "you can't" must not be treated as a no-op.
    long_obs = ("search results " * 30) + "you can't find it"
    assert _is_noop_observation("s", long_obs, action="search[x]") is False
    assert _is_noop_observation("s", "you can't do that", action="search[x]") is True


def test_mining_passes_action_reward_done_to_noop_detector():
    wm = _DictWM()
    traj = _traj(
        [
            Transition("shelf", "click[item b0abc12345]", "shelf", reward=0.0, done=False),
            Transition("shelf", "look", "shelf", reward=0.0, done=False),
        ]
    )
    _, _, global_bucket, _ = mine_belief_residuals(wm, [traj], collect_failures=False)
    assert global_bucket.count == 2
    # Only `look` is a true no-op; the WebShop click must not be counted as one.
    assert global_bucket.noop_count == 1


def _bucket(count=5, noop_count=5, pos_reward_count=0):
    return BeliefSignatureBucket(
        count=count,
        noop_count=noop_count,
        pos_reward_count=pos_reward_count,
    )


def test_empirical_noop_pruning_bypasses_clicks_and_terminal_predictions():
    belief = {"room": "hall"}
    base = _DictWM()
    model = BeliefExecutableResidualWorldModel(base)

    noop_key = model.abstract_belief_key(belief, "open door")
    model.exact_belief_stats[noop_key] = _bucket()
    ok, reason = model.check_precondition(belief, "open door")
    assert ok is False and "empirical_exact_noop_in_belief" in reason

    click_key = model.abstract_belief_key(belief, "click[item b0abc12345]")
    model.exact_belief_stats[click_key] = _bucket()
    assert model.check_precondition(belief, "click[item b0abc12345]") == (True, "")

    # Low support never prunes.
    low_key = model.abstract_belief_key(belief, "search[rare]")
    model.exact_belief_stats[low_key] = _bucket(count=4)
    assert model.check_precondition(belief, "search[rare]") == (True, "")


def test_empirical_noop_pruning_defers_to_predicted_termination():
    belief = {"room": "hall"}
    for wm in (_DictWM(pred_done=True), _DictWM(signal_done=True)):
        model = BeliefExecutableResidualWorldModel(wm)
        key = model.abstract_belief_key(belief, "open door")
        model.exact_belief_stats[key] = _bucket()
        assert model.check_precondition(belief, "open door") == (True, "")


# ---------------------------------------------------------------------------
# Chosen-prior commit (thin pool + evaluated path) and obs truncation
# ---------------------------------------------------------------------------


def test_commit_chosen_action_predicts_and_records_sim_step():
    wm = _DictWM()
    agent = object.__new__(WorldModelAgent)
    agent.world_model = wm
    agent._belief = {"n": 0}
    agent._stats = {"wm_sim_steps": 0}

    agent._commit_chosen_action("look")

    assert agent._belief["n"] == 1
    assert agent._belief["last_action"] == "look"
    assert wm.predict_calls == ["look"]
    assert agent._stats["wm_sim_steps"] == 1


def test_commit_chosen_action_reuses_evaluated_prediction():
    wm = _DictWM()
    agent = object.__new__(WorldModelAgent)
    agent.world_model = wm
    agent._belief = {"n": 0}
    agent._stats = {"wm_sim_steps": 0}

    evaluated = [{"action": "north", "_pred_belief_1": {"n": 7}}]
    agent._commit_chosen_action("north", evaluated)

    assert agent._belief == {"n": 7}
    assert wm.predict_calls == []
    assert agent._stats["wm_sim_steps"] == 0


def test_commit_chosen_action_does_not_retry_failed_prediction():
    wm = _DictWM()
    agent = object.__new__(WorldModelAgent)
    agent.world_model = wm
    agent._belief = {"n": 0}
    agent._stats = {"wm_sim_steps": 0}

    agent._commit_chosen_action("east", [{"action": "east", "_pred_belief_1": None}])

    assert agent._belief == {"n": 0}
    assert wm.predict_calls == []
    assert agent._stats["wm_sim_steps"] == 0


def test_thin_pool_path_bypasses_wm_selection_but_advances_prior():
    wm = _DictWM()
    agent = WorldModelAgent("webshop", _NoLLM(), wm, selector_mode="pure_wm")
    agent.reset("shelf")
    belief_before = copy.deepcopy(agent._belief)

    chosen = agent.act("shelf", ["look"])

    assert chosen == "look"
    stats = agent.runtime_stats()
    assert stats["wm_bypassed_thin_pool"] == 1
    assert stats["wm_bypassed_no_candidate"] == 0
    assert wm.predict_calls == ["look"]
    assert agent._belief["n"] == belief_before["n"] + 1
    assert agent._belief["last_action"] == "look"


def test_thin_pool_path_counts_no_candidate_bypass():
    wm = _DictWM()
    agent = WorldModelAgent("webshop", _NoLLM(), wm, selector_mode="pure_wm")
    agent.reset("shelf")

    chosen = agent.act("shelf", [])

    assert chosen == "look"
    stats = agent.runtime_stats()
    assert stats["wm_bypassed_thin_pool"] == 1
    assert stats["wm_bypassed_no_candidate"] == 1
    assert wm.predict_calls == ["look"]


def test_format_react_observation_reserves_action_budget():
    obs = "O" * 5000
    actions = [f"action_{i}" for i in range(30)]

    out = _format_react_observation(obs, actions)

    assert len(out) <= 1600
    assert out.startswith("O")
    assert "\nAvailable actions: action_0" in out
    for action in actions:
        assert action in out
    # The visible observation is truncated, not the available-action list.
    assert out.count("O") == 1600 - len(out[out.index("\nAvailable actions:"):])


def test_format_react_observation_without_actions_is_plain_truncation():
    assert _format_react_observation("X" * 5000, None) == "X" * 1600
    assert _format_react_observation("short", []) == "short"


# ---------------------------------------------------------------------------
# PoE stale obs_override handling
# ---------------------------------------------------------------------------


def test_poe_clears_stale_expert_obs_override_on_correction():
    def parse_fn(text):
        return {"raw_obs": text}

    def render_fn(state, action):
        return "RENDER:" + str(state.get("raw_obs", ""))

    def expert(state, action):
        return {"obs_override": "PREDICTED"}

    wm = PoEWorldAdaptedModel(parse_fn, render_fn, [expert], [1.0])
    belief = wm.correct_belief({}, "real obs")
    predicted = wm.predict_belief(belief, "go")
    assert wm.readout_observation(predicted, "go") == "PREDICTED"

    corrected = wm.correct_belief(predicted, "next real obs")
    assert "obs_override" not in corrected
    assert wm.readout_observation(corrected, "go") == "RENDER:next real obs"


def test_poe_preserves_fresh_parser_override():
    def parse_fn(text):
        if "special" in text:
            return {"obs_override": "PARSED_OVERRIDE"}
        return {"raw_obs": text}

    wm = PoEWorldAdaptedModel(parse_fn, lambda s, a: "RENDER", [lambda s, a: None], [1.0])
    corrected = wm.correct_belief({"obs_override": "STALE"}, "special observation")
    assert corrected["obs_override"] == "PARSED_OVERRIDE"
    assert wm.readout_observation(corrected, "go") == "PARSED_OVERRIDE"
