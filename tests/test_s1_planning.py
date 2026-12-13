"""Deterministic, no-paid-call tests for the S1 planner/selector fixes.

Run with:
    python -m unittest tests.test_s1_planning -v
"""
from __future__ import annotations

import unittest

from patchworld.world_model_agent import (
    WorldModelAgent,
    _branch_reliability,
    run_episode,
)


class _DummyLLM:
    def __init__(self, reply: str = "Thought: test\nAction: a") -> None:
        self.reply = reply
        self.prompts = []

    def generate(self, prompt, *, system=None, temperature=0.0, max_tokens=0, **kwargs):
        self.prompts.append(prompt)
        return self.reply


class _ToyWorldModel:
    """Tiny deterministic transition table used by the beam tests."""

    def __init__(self, edges, obs, blocked=None):
        self.edges = edges
        self.obs = obs
        self.blocked = set(blocked or ())
        self.predict_calls = []

    def check_precondition(self, belief, action):
        return (belief["state"], action) not in self.blocked, ""

    def predict_belief(self, belief, action):
        state = belief["state"]
        self.predict_calls.append((state, action))
        edges = self.edges.get((state, action))
        return {"state": edges[0] if edges else "dead"}

    def readout_observation(self, belief, action=""):
        return self.obs.get(belief["state"], "dead end observation")

    def predict_signals(self, belief, action, next_belief=None):
        edges = self.edges.get((belief["state"], action))
        return dict(edges[1]) if edges else {}


def _make_agent(world_model, horizon=1, beam_width=2):
    llm = _DummyLLM()
    agent = WorldModelAgent(
        "toy",
        llm,
        world_model,
        max_steps=5,
        planning_horizon=horizon,
        beam_width=beam_width,
    )
    agent._goal = "reach the goal"
    agent._belief = {"state": "s0"}
    return agent


class ReliabilityTest(unittest.TestCase):
    def test_step_score_has_no_additive_uncertainty_penalty(self):
        wm = _ToyWorldModel({}, {})
        agent = _make_agent(wm)
        pred = "a concrete new observation"
        base = {"reward": 0.4, "done": 0.0, "goal_progress": 0.0, "p_succ": 0.5}
        low_u = {**base, "epistemic_uncertainty": 0.0}
        high_u = {**base, "epistemic_uncertainty": 0.95}
        self.assertEqual(
            agent._step_score("old observation", pred, low_u, [], False),
            agent._step_score("old observation", pred, high_u, [], False),
        )

    def test_reliability_is_applied_once(self):
        wm = _ToyWorldModel(
            {
                ("s0", "good"): ("s1", {"reward": 0.4}),
                ("s0", "noisy"): ("s2", {"reward": 0.4, "epistemic_uncertainty": 0.5}),
            },
            {
                "s0": "root observation",
                "s1": "good observation",
                "s2": "noisy observation",
            },
        )
        agent = _make_agent(wm, horizon=1)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["good", "noisy"], None
        )
        by_action = {r["action"]: r for r in results}
        # Base score = 1.5 * 0.4 + 0.15 (non-noop) = 0.75.
        self.assertAlmostEqual(by_action["good"]["rollout_value"], 0.75, places=4)
        # reliability = 1 - uncertainty = 0.5, applied once: 0.5 * 0.75 = 0.375.
        self.assertAlmostEqual(by_action["noisy"]["rollout_value"], 0.375, places=4)

    def test_branch_reliability_does_not_square_uncertainty(self):
        self.assertAlmostEqual(
            _branch_reliability({"epistemic_uncertainty": 0.5}), 0.5, places=6
        )
        self.assertAlmostEqual(
            _branch_reliability({"p_rel": 0.5, "epistemic_uncertainty": 0.5}),
            0.5,
            places=6,
        )


class BeamTest(unittest.TestCase):
    def test_terminal_root_is_not_expanded(self):
        wm = _ToyWorldModel(
            {
                ("s0", "win"): ("terminal", {"reward": 1.0, "done": 1.0}),
                ("terminal", "after"): ("forbidden", {"reward": 999.0}),
            },
            {"s0": "root observation", "terminal": "terminal victory observation"},
        )
        agent = _make_agent(wm, horizon=3, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["win"], ["after"]
        )
        self.assertEqual(results[0]["best_chain"], ["win"])
        self.assertNotIn(("terminal", "after"), wm.predict_calls)

    def test_deep_terminal_is_kept_as_leaf_and_not_expanded(self):
        wm = _ToyWorldModel(
            {
                ("s0", "a"): ("s1", {}),
                ("s1", "win"): ("s3", {"reward": 1.0, "done": 1.0, "goal_progress": 1.0}),
                ("s1", "step"): ("s2", {"reward": 0.1}),
                ("s2", "win"): ("s5", {"reward": 0.2}),
                ("s3", "after"): ("forbidden", {"reward": 999.0}),
            },
            {
                "s0": "root observation",
                "s1": "first observation",
                "s2": "second observation",
                "s3": "terminal victory observation",
                "s5": "third observation",
            },
        )
        agent = _make_agent(wm, horizon=3, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["a"], ["win", "step", "after"]
        )
        self.assertEqual(results[0]["best_chain"], ["a", "win"])
        self.assertFalse(any(state == "s3" for state, _ in wm.predict_calls))

    def test_beam_dedup_is_per_root_not_global(self):
        wm = _ToyWorldModel(
            {
                ("s0", "a"): ("s1", {}),
                ("s0", "b"): ("s1", {}),
                ("s1", "win"): ("s3", {"reward": 1.0, "done": 1.0}),
            },
            {
                "s0": "root observation",
                "s1": "shared first observation",
                "s3": "terminal victory observation",
            },
        )
        agent = _make_agent(wm, horizon=2, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["a", "b"], ["win"]
        )
        self.assertEqual(len(results), 2)
        for entry in results:
            self.assertGreaterEqual(len(entry["best_chain"]), 2)

    def test_negative_continuation_lowers_root_value(self):
        wm = _ToyWorldModel(
            {
                ("s0", "a"): ("s1", {"reward": 0.4}),
                ("s1", "costly"): ("s2", {"reward": -2.0, "goal_progress": -1.0}),
            },
            {
                "s0": "root observation",
                "s1": "first observation",
                "s2": "bad continuation observation",
            },
        )
        agent = _make_agent(wm, horizon=2, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["a"], ["costly"]
        )
        entry = results[0]
        # One-step value is +0.75; the modelled continuation is strongly
        # negative, so the full-horizon value must be allowed to fall below it.
        self.assertLess(entry["rollout_value"], 0.0)
        self.assertEqual(entry["best_chain"], ["a", "costly"])
        self.assertEqual(entry["leaf_obs"], "bad continuation observation")

    def test_terminal_leaf_survives_later_lower_expansion(self):
        wm = _ToyWorldModel(
            {
                ("s0", "a"): ("s1", {}),
                ("s1", "win"): ("s3", {"reward": 1.0, "done": 1.0, "goal_progress": 1.0}),
                ("s1", "ok"): ("s2", {"reward": 0.05}),
                ("s2", "late"): ("s4", {"reward": -1.0}),
            },
            {
                "s0": "root observation",
                "s1": "first observation",
                "s2": "second observation",
                "s3": "terminal victory observation",
                "s4": "late bad observation",
            },
        )
        agent = _make_agent(wm, horizon=3, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["a"], ["win", "ok", "late"]
        )
        entry = results[0]
        self.assertEqual(entry["best_chain"], ["a", "win"])
        self.assertEqual(entry["leaf_obs"], "terminal victory observation")
        self.assertGreater(entry["rollout_value"], 5.0)
        self.assertFalse(any(state == "s3" for state, _ in wm.predict_calls))

    def test_no_legal_or_all_duplicate_successor_keeps_last_leaf(self):
        # `back` returns to the root observation, which is deduplicated, so the
        # depth-2 frontier is empty: keep the root's one-step leaf.
        wm = _ToyWorldModel(
            {
                ("s0", "a"): ("s1", {"reward": 0.4}),
                ("s1", "back"): ("s0", {}),
            },
            {
                "s0": "root observation",
                "s1": "first observation",
            },
        )
        agent = _make_agent(wm, horizon=3, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["a"], ["back"]
        )
        entry = results[0]
        self.assertEqual(entry["best_chain"], ["a"])
        self.assertAlmostEqual(entry["rollout_value"], 0.75, places=4)

    def test_blocked_successor_keeps_last_leaf(self):
        wm = _ToyWorldModel(
            {
                ("s0", "a"): ("s1", {"reward": 0.4}),
                ("s1", "blocked"): ("s2", {"reward": 1.0}),
            },
            {"s0": "root observation", "s1": "first observation", "s2": "new observation"},
            blocked={("s1", "blocked")},
        )
        agent = _make_agent(wm, horizon=3, beam_width=2)
        results = agent._evaluate_candidates_multistep(
            "root observation", "root observation", ["a"], ["blocked"]
        )
        entry = results[0]
        self.assertEqual(entry["best_chain"], ["a"])
        self.assertAlmostEqual(entry["rollout_value"], 0.75, places=4)


class PureWMSelectorTest(unittest.TestCase):
    def test_rollout_value_is_primary_after_precondition(self):
        agent = _make_agent(_ToyWorldModel({}, {}))

        def entry(action, value, repeated=False, noop=False):
            return {
                "action": action,
                "rollout_value": value,
                "precondition_ok": True,
                "is_noop": noop,
                "repeated_here": repeated,
                "revisits_recent": False,
                "leaf_cum_rel": 0.9,
                "p_valid": 0.8,
                "p_succ": 0.5,
            }

        evaluated = [entry("stale", 0.9, repeated=True), entry("fresh", 0.2)]
        self.assertEqual(agent._select_pure_wm(evaluated), "stale")

        evaluated = [entry("blocked", 9.0), entry("ok", 0.2)]
        evaluated[0]["precondition_ok"] = False
        self.assertEqual(agent._select_pure_wm(evaluated), "ok")


class SelectorPromptTest(unittest.TestCase):
    def test_prompt_renders_every_signal_it_describes(self):
        agent = _make_agent(_ToyWorldModel({}, {}))
        evaluated = [
            {
                "action": "a",
                "best_chain": ["a", "b"],
                "pred_obs_1": "first observation",
                "leaf_obs": "leaf observation",
                "leaf_cum_rel": 0.30,
                "rollout_value": -0.25,
                "p_rel": 0.42,
                "p_succ": 0.60,
                "p_valid": 0.80,
                "epistemic_uncertainty": 0.40,
                "precondition_ok": True,
                "precondition_reason": "",
                "is_noop": True,
                "repeated_here": True,
                "revisits_recent": False,
            }
        ]
        chosen = agent._select_with_llm("root observation", "a", evaluated)
        self.assertEqual(chosen, "a")
        prompt = agent.llm.prompts[-1]
        for token in ("VALUE=", "P_REL=0.42", "CUM_REL=0.30", "P_SUCC=0.60",
                      "P_VALID=0.80", "UNC=0.40", "FLAGS: NO-OP"):
            self.assertIn(token, prompt)
        for rule_name in ("VALUE", "P_REL", "CUM_REL", "P_SUCC", "P_VALID", "UNC", "FLAGS"):
            self.assertIn(rule_name, prompt)


class _FakeStep:
    def __init__(self, state, reward, done):
        self.state = state
        self.reward = reward
        self.done = done


class _FakeSciWorldClient:
    env_name = "sciworld"

    def __init__(self, scores, score_scale=None):
        self.scores = list(scores)
        self.score_scale = score_scale
        self.info = {"observation": "initial observation", "available_actions": []}
        self.conversation_start = [{"from": "human", "value": "Task: do science"}]
        self.cap_info = None
        self._i = 0

    def configure_max_steps(self, _n):
        pass

    def reset(self, _idx):
        self._i = 0
        self.info = {"observation": "initial observation", "available_actions": []}
        return {}

    def observe(self):
        return self.info["observation"]

    def step(self, _action):
        score = self.scores[self._i]
        self._i += 1
        done = self._i >= len(self.scores)
        obs = f"observation {self._i}"
        self.info = {"observation": obs, "available_actions": []}
        return _FakeStep(obs, score, done)


class _ScriptAgent:
    env_name = "sciworld"
    method_name = "test"

    def __init__(self):
        self.env_instruction = ""
        self._goal = ""
        self._last_action_fallback = False
        self.world_model = None

    def reset(self, _obs):
        pass

    def act(self, _obs, available_actions=None):
        self._last_action_fallback = False
        return "look"

    def name(self):
        return "script"

    def runtime_stats(self):
        return {}


class SciWorldOutcomeTest(unittest.TestCase):
    def _run(self, scores, max_steps=5, **client_kwargs):
        client = _FakeSciWorldClient(scores, **client_kwargs)
        return run_episode(_ScriptAgent(), client, task_idx=0, max_steps=max_steps)

    def test_partial_70_is_not_strict_success(self):
        result = self._run([70.0], max_steps=1)
        self.assertFalse(result["success"])
        self.assertFalse(result["strict_success"])
        self.assertTrue(result["partial_success_70"])
        self.assertTrue(result["soft_success"])
        self.assertAlmostEqual(result["progression"], 0.7, places=4)
        self.assertEqual(result["termination_reason"], "step_cap")

    def test_partial_70_at_done_is_not_success(self):
        result = self._run([70.0])
        self.assertFalse(result["success"])
        self.assertTrue(result["partial_success_70"])

    def test_full_100_is_strict_success(self):
        result = self._run([100.0])
        self.assertTrue(result["success"])
        self.assertTrue(result["strict_success"])
        self.assertTrue(result["partial_success_70"])
        self.assertEqual(result["success_threshold"], 1.0)
        self.assertEqual(result["termination_reason"], "goal_reached")

    def test_score_below_70_is_only_soft(self):
        result = self._run([40.0])
        self.assertFalse(result["success"])
        self.assertFalse(result["partial_success_70"])
        self.assertTrue(result["soft_success"])

    def test_zero_score_is_not_success_or_soft(self):
        result = self._run([0.0])
        self.assertFalse(result["success"])
        self.assertFalse(result["soft_success"])
        self.assertFalse(result["partial_success_70"])

    def test_peak_full_score_counts_even_if_final_score_drops(self):
        result = self._run([100.0, 40.0], max_steps=2)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["progression"], 1.0, places=4)
        self.assertAlmostEqual(result["total_reward"], 0.4, places=4)

    def test_normalized_client_scale(self):
        result = self._run([1.0], score_scale=1.0)
        self.assertTrue(result["success"])
        self.assertTrue(result["strict_success"])


if __name__ == "__main__":
    unittest.main()
