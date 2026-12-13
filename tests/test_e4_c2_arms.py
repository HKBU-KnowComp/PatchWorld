"""Focused, no-network tests for the E4 selector and C2 live-arm hooks.

Run with:
    python -m unittest tests.test_e4_c2_arms -v
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from patchworld.cli import rq3_agent_eval as rq3
from patchworld.world_model_agent import WorldModelAgent


class _ScriptLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.calls = 0

    def generate(self, prompt, *, system=None, temperature=0.0, max_tokens=0, **kwargs):
        self.prompts.append(prompt)
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply

    def get_usage(self):
        return {
            "calls": self.calls,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }


class _ForbiddenWorldModel:
    """Every world-model entry point asserts; control arms must never touch it."""

    def __getattr__(self, name):
        def _boom(*args, **kwargs):
            raise AssertionError(f"world model method {name!r} must not be called by an E4 control")

        return _boom


class _ToyPredictiveWorldModel:
    def init_belief(self):
        return {"s": 0}

    def correct_belief(self, belief, observation):
        return dict(belief)

    def predict_belief(self, belief, action):
        return {"s": int(belief.get("s", 0)) + 1}

    def readout_observation(self, belief, action=""):
        return f"state {belief.get('s')} after {action}"

    def predict_signals(self, belief, action, next_belief=None):
        return {"p_succ": 0.5, "p_valid": 0.9, "epistemic_uncertainty": 0.1}

    def check_precondition(self, belief, action):
        return True, ""

    def extract_valid_action_forms(self):
        return {}


def _new_agent(world_model, llm, *, env_name: str = "sciworld", **kwargs):
    return WorldModelAgent(
        env_name,
        llm,
        world_model,
        max_steps=4,
        planning_horizon=1,
        beam_width=2,
        **kwargs,
    )


class E4ControlTests(unittest.TestCase):
    def test_non_predictive_controls_never_touch_the_world_model(self):
        actions = ["look", "open door", "take key"]
        for mode in ("fixed", "random", "no_prediction"):
            with self.subTest(mode=mode):
                llm = _ScriptLLM(["Thought: test\nAction: look"])
                agent = _new_agent(_ForbiddenWorldModel(), llm, selector_mode=mode, selection_seed=7)
                agent.reset("Observation: a room. Goal: open the door.")
                agent.set_episode_context(3)
                chosen = agent.act("Observation: a room.", available_actions=actions)
                chosen = agent.act("Observation: a room, again.", available_actions=actions)
                self.assertIn(chosen, actions)
                metrics = agent.selection_metrics(success=True)
                self.assertEqual(metrics["selector_mode"], mode)
                self.assertEqual(metrics["candidate_protocol"], "shared")
                self.assertEqual(metrics["n_wm_prediction_steps"], 0)
                self.assertEqual(metrics["n_selection_steps"], 2)

    def test_fixed_selector_returns_the_proposer_default(self):
        llm = _ScriptLLM(["Thought: test\nAction: look"])
        agent = _new_agent(_ForbiddenWorldModel(), llm, selector_mode="fixed")
        agent.reset("Observation: a room. Goal: open the door.")
        chosen = agent.act("Observation: a room.", available_actions=["look", "open door"])
        self.assertEqual(chosen, "look")

    def test_no_prediction_prompt_has_candidates_but_no_wm_values(self):
        llm = _ScriptLLM(["Thought: default\nAction: look", "Thought: better\nAction: open door"])
        agent = _new_agent(_ForbiddenWorldModel(), llm, selector_mode="no_prediction")
        agent.reset("Observation: a room. Goal: open the door.")
        chosen = agent.act("Observation: a room.", available_actions=["look", "open door"])
        self.assertEqual(chosen, "open door")
        self.assertEqual(len(llm.prompts), 2)
        selector_prompt = llm.prompts[-1]
        self.assertIn("open door", selector_prompt)
        self.assertNotIn("SIM:", selector_prompt)
        self.assertNotIn("VALUE=", selector_prompt)
        self.assertNotIn("P_SUCC", selector_prompt)
        metrics = agent.selection_metrics(success=True)
        self.assertEqual(metrics["n_override_eligible_steps"], 1)
        self.assertEqual(metrics["n_override_steps"], 1)
        self.assertEqual(metrics["override_rate"], 1.0)
        self.assertTrue(metrics["override_episode_success"])
        self.assertEqual(metrics["success_rate_when_override"], 1.0)
    def test_random_control_is_seed_and_task_reproducible(self):
        actions = ["look", "open door", "take key", "wait"]
        chosen = []
        for _ in range(2):
            agent = _new_agent(
                _ForbiddenWorldModel(),
                _ScriptLLM(["Action: look"]),
                selector_mode="random",
                selection_seed=123,
            )
            agent.reset("Observation: a room. Goal: open the door.")
            agent.set_episode_context(42)
            chosen.append(agent.act("Observation: a room.", available_actions=actions))
        self.assertEqual(chosen[0], chosen[1])

    def test_alternate_requires_and_uses_a_distinct_selector_llm(self):
        with self.assertRaises(ValueError):
            _new_agent(
                _ToyPredictiveWorldModel(),
                _ScriptLLM(["Action: look"]),
                selector_mode="alternate",
            )

        proposer = _ScriptLLM(["Action: look"])
        selector = _ScriptLLM(["Action: open door"])
        agent = _new_agent(
            _ToyPredictiveWorldModel(),
            proposer,
            selector_mode="alternate",
            selector_llm=selector,
        )
        agent.reset("Observation: a room. Goal: open the door.")
        chosen = agent.act("Observation: a room.", available_actions=["look", "open door"])
        self.assertEqual(chosen, "open door")
        self.assertEqual(proposer.calls, 1)
        self.assertEqual(selector.calls, 1)
        self.assertIn("SIM:", selector.prompts[-1])
        self.assertNotIn("SIM:", proposer.prompts[-1])

    def test_selection_summary_uses_eligible_override_denominator(self):
        eps = [
            {
                "success": True,
                "selection_metrics": {
                    "selector_mode": "no_prediction",
                    "candidate_protocol": "shared",
                    "n_selection_steps": 2,
                    "n_override_eligible_steps": 1,
                    "n_override_steps": 1,
                    "n_override_episodes": 1,
                    "override_episode_success": True,
                    "n_wm_prediction_steps": 0,
                    "n_thin_pool_steps": 0,
                },
            },
            {
                "success": False,
                "selection_metrics": {
                    "selector_mode": "no_prediction",
                    "candidate_protocol": "shared",
                    "n_selection_steps": 1,
                    "n_override_eligible_steps": 0,
                    "n_override_steps": 0,
                    "n_override_episodes": 0,
                    "override_episode_success": None,
                    "n_wm_prediction_steps": 0,
                    "n_thin_pool_steps": 0,
                },
            },
        ]
        summary = rq3._summarize_selection(eps)
        self.assertEqual(summary["n_selection_steps"], 3)
        self.assertEqual(summary["n_override_eligible_steps"], 1)
        self.assertEqual(summary["override_rate"], 1.0)
        self.assertEqual(summary["n_override_episodes"], 1)
        self.assertEqual(summary["override_episode_success_rate"], 1.0)


class C2EvidenceTests(unittest.TestCase):
    @staticmethod
    def _write_traj(path: Path, task_idx: int) -> None:
        payload = {
            "metadata": {
                "env": "webshop",
                "item_id": f"item-{task_idx}",
                "task_idx": task_idx,
                "rollout_index": 0,
                "split": "train",
                "success": True,
                "total_reward": 1.0,
            },
            "transitions": [
                {
                    "observation": f"obs {task_idx}",
                    "action": "look",
                    "next_observation": f"next {task_idx}",
                    "reward": 0.0,
                    "done": False,
                }
            ],
        }
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def test_text_residual_replays_exact_selected_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "a.jsonl", root / "b.jsonl"]
            self._write_traj(paths[0], 10)
            self._write_traj(paths[1], 20)
            selected = [1]
            report = {
                "env": "webshop",
                "train_glob": str(root / "*.jsonl"),
                "train_size_used": 1,
                "provenance": {
                    "symbolic_model_sha256": "model-sha",
                    "selected_train_indices": selected,
                    "selected_train_indices_sha256": hashlib.sha256(
                        json.dumps(selected).encode()
                    ).hexdigest(),
                    "train_sha256": {
                        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
                    },
                },
                "residual_memory": {
                    "config": {"max_entries": 0, "min_count": 1, "min_confidence": 1.0}
                },
            }
            report_path = root / "induction.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")

            evidence = rq3._load_text_residual_evidence(
                report_path, env="webshop", model_sha256="model-sha"
            )
            self.assertEqual(evidence["selected_train_indices"], [1])
            self.assertEqual(len(evidence["train_trajectories"]), 1)
            self.assertEqual(evidence["train_trajectories"][0].task_idx, 20)

    def test_text_residual_fails_closed_on_train_hash_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "a.jsonl"
            self._write_traj(path, 10)
            selected = [0]
            report = {
                "env": "webshop",
                "train_glob": str(root / "*.jsonl"),
                "train_size_used": 1,
                "provenance": {
                    "symbolic_model_sha256": "model-sha",
                    "selected_train_indices": selected,
                    "selected_train_indices_sha256": hashlib.sha256(
                        json.dumps(selected).encode()
                    ).hexdigest(),
                    "train_sha256": {str(path): "0" * 64},
                },
                "residual_memory": {
                    "config": {"max_entries": 0, "min_count": 1, "min_confidence": 1.0}
                },
            }
            report_path = root / "induction.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(SystemExit):
                rq3._load_text_residual_evidence(
                    report_path, env="webshop", model_sha256="model-sha"
                )

    def test_text_residual_fails_closed_on_index_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "a.jsonl"
            self._write_traj(path, 10)
            report = {
                "env": "webshop",
                "train_glob": str(root / "*.jsonl"),
                "train_size_used": 1,
                "provenance": {
                    "symbolic_model_sha256": "model-sha",
                    "selected_train_indices": [0],
                    "selected_train_indices_sha256": "not-the-digest",
                    "train_sha256": {
                        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    },
                },
                "residual_memory": {
                    "config": {"max_entries": 0, "min_count": 1, "min_confidence": 1.0}
                },
            }
            report_path = root / "induction.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(SystemExit):
                rq3._load_text_residual_evidence(
                    report_path, env="webshop", model_sha256="model-sha"
                )


class CLIOptionTests(unittest.TestCase):
    def test_e4_and_c2_options_parse(self):
        argv = [
            "rq3",
            "--env",
            "webshop",
            "--model_path",
            "m.py",
            "--selector_mode",
            "no_prediction",
            "--candidate_protocol",
            "shared",
            "--selector_llm_model",
            "alt/model",
            "--e4_controls",
            "--c2_controls",
            "--world_model_variant",
            "text_residual",
            "--induction_report",
            "induction.json",
        ]
        with patch.object(sys, "argv", argv):
            args = rq3.parse_args()
        self.assertEqual(args.selector_mode, "no_prediction")
        self.assertEqual(args.candidate_protocol, "shared")
        self.assertEqual(args.selector_llm_model, "alt/model")
        self.assertTrue(args.e4_controls)
        self.assertTrue(args.c2_controls)
        self.assertEqual(args.world_model_variant, "text_residual")
        self.assertEqual(args.induction_report, "induction.json")


class _UsageLLM(_ScriptLLM):
    def __init__(self, *args, model=None, seed=None, **kwargs):
        super().__init__(["Thought: test\nAction: look"])


class _FakeEnvClient:
    def __init__(self):
        self.info = {
            "observation": "Observation: a room. Goal: open the door.",
            "available_actions": ["look", "open door"],
            "instruction_prompt": "Open the door.",
        }
        self.last_executed_action = None
        self._task_idx = 0

    def __len__(self):
        return 2

    def configure_max_steps(self, n):
        self.max_steps = n

    def reset(self, task_idx):
        self._task_idx = task_idx

    def observe(self):
        return self.info["observation"]

    def step(self, action):
        from types import SimpleNamespace

        self.last_executed_action = action
        return SimpleNamespace(state="Observation: done.", reward=1.0, done=True, info={})

    def success(self):
        return True

    def close(self):
        pass


class _ToyTextResidual(_ToyPredictiveWorldModel):
    built: List[Any] = []

    def __init__(self, base, trajectories, **kwargs):
        super().__init__()
        self.base = base
        self.train_trajectories = list(trajectories)
        self.residual_config = kwargs
        type(self).built.append(self)

    @property
    def residual_stats(self):
        return {"train_trajectories": len(self.train_trajectories), "fake": True}


class MainSmokeTests(unittest.TestCase):
    def test_e4_and_c2_arms_execute_against_fake_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "model.py"
            model_path.write_text("class GeneratedWorldModel: pass\n", encoding="utf-8")
            model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
            train_path = root / "train.jsonl"
            C2EvidenceTests._write_traj(train_path, 10)
            selected = [0]
            induction = {
                "env": "sciworld",
                "train_glob": str(root / "*.jsonl"),
                "train_size_used": 1,
                "provenance": {
                    "symbolic_model_sha256": model_sha,
                    "selected_train_indices": selected,
                    "selected_train_indices_sha256": hashlib.sha256(
                        json.dumps(selected).encode()
                    ).hexdigest(),
                    "train_sha256": {
                        str(train_path): hashlib.sha256(train_path.read_bytes()).hexdigest()
                    },
                },
                "residual_memory": {
                    "stats": {"train_trajectories": 1},
                    "config": {"max_entries": 0, "min_count": 1, "min_confidence": 1.0},
                },
            }
            induction_path = root / "induction.json"
            induction_path.write_text(json.dumps(induction), encoding="utf-8")
            sidecar_path = root / "model.belief_sidecar.json"
            sidecar_path.write_text("{}", encoding="utf-8")
            out_path = root / "report.json"

            argv = [
                "rq3",
                "--env",
                "sciworld",
                "--model_path",
                str(model_path),
                "--belief_sidecar",
                str(sidecar_path),
                "--selector_mode",
                "hybrid_gated",
                "--world_model_variant",
                "simple",
                "--planning_horizon",
                "1",
                "--max_steps",
                "1",
                "--num_tasks",
                "2",
                "--seed",
                "3",
                "--e4_controls",
                "--selector_llm_model",
                "alt/model",
                "--c2_controls",
                "--induction_report",
                str(induction_path),
                "--output_json",
                str(out_path),
            ]
            _ToyTextResidual.built.clear()
            with (
                patch.object(sys, "argv", argv),
                patch.object(rq3, "LLMClient", _UsageLLM),
                patch.object(
                    rq3,
                    "load_model_from_code",
                    side_effect=lambda code: (_ToyPredictiveWorldModel(), None),
                ),
                patch.object(
                    rq3,
                    "_make_env_client",
                    side_effect=lambda *a, **kw: (0, _FakeEnvClient()),
                ),
                patch.object(rq3, "EpisodicResidualWorldModel", _ToyTextResidual),
                patch.object(
                    rq3.BeliefExecutableResidualWorldModel,
                    "load_sidecar",
                    side_effect=lambda base, path: _ToyPredictiveWorldModel(),
                ),
            ):
                rq3.main()

            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["world_model_variant"], "simple")
            self.assertEqual(report["world_model_agent"]["candidate_protocol"], "shared")
            self.assertEqual(
                report["e4_no_prediction"]["selection_summary"]["n_wm_prediction_steps"], 0
            )
            self.assertEqual(
                report["e4_fixed"]["selection_summary"]["candidate_protocol"], "shared"
            )
            self.assertIn("e4_alternate", report)
            self.assertEqual(set(report["c2_live_controls"]), {"simple", "text_residual", "belief_exec"})
            self.assertEqual(
                report["c2_live_text_residual"]["training_provenance"][
                    "selected_train_indices"
                ],
                [0],
            )
            self.assertTrue(_ToyTextResidual.built)
            self.assertEqual(len(_ToyTextResidual.built[0].train_trajectories), 1)


if __name__ == "__main__":
    unittest.main()
