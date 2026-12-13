"""Offline check that the shared RQ3 planner accepts a baseline program file.

The PatchWorld RQ3 planner (:mod:`patchworld.cli.rq3_agent_eval`) runs **any**
seven-method program through ``WorldModelAgent``. This helper verifies the exact
construction path (load a program file with ``load_model_from_code`` -> build a
``WorldModelAgent`` -> ``run_episode``) without needing live AgentGym servers,
by substituting a lightweight mock env client.

Example
-------
::

    python -m patchworld.baselines.harness.rq3_reuse_check \
        --env maze \
        --model_path examples/generated_world_models/maze_world_model.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from patchworld.world_model_agent import WorldModelAgent, run_episode
from patchworld.worldmodel_validator import load_model_from_code


@dataclass
class _MockStepOutput:
    state: str
    reward: float
    done: bool
    info: Optional[Dict[str, Any]] = None


class _MockEnvClient:
    """Lightweight offline environment client for verifying RQ3 planner wiring."""

    def __init__(self, env_name: str = "maze") -> None:
        self.env_name = env_name
        self.info: Dict[str, Any] = {}
        self._step = 0
        self._obs = "You are at position (0, 0). The goal is at position (2, 0)."

    def reset(self, task_idx: int = 0) -> None:
        self._step = 0
        self._obs = "You are at position (0, 0). The goal is at position (2, 0)."

    def observe(self) -> str:
        return self._obs

    def get_available_actions(self) -> List[str]:
        return ["move right", "move left", "move up", "move down"]

    def step(self, action: str) -> _MockStepOutput:
        self._step += 1
        done = self._step >= 2
        self._obs = (
            f"You executed {action}. You are at position ({self._step}, 0). "
            f"The goal is at position (2, 0)."
        )
        return _MockStepOutput(state=self._obs, reward=1.0 if done else 0.0, done=done)


class _MockLLM:
    """Deterministic offline LLM stub returning a valid action choice."""

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        return "Action: move right"

    def complete(self, prompt: str, **kwargs: Any) -> str:
        return "Action: move right"

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        return "Action: move right"


def _load_offline_mocks():
    """Return lightweight built-in offline mocks for RQ3 planner verification."""
    return _MockEnvClient, _MockLLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline RQ3 planner reuse check.")
    parser.add_argument("--env", default="maze")
    parser.add_argument("--model_path", required=True, help="Baseline program .py file.")
    parser.add_argument("--max_steps", type=int, default=3)
    parser.add_argument(
        "--selector_mode",
        default="llm",
        help="WorldModelAgent selector mode (same values as rq3_agent_eval).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"model path not found: {model_path}")

    world_model, load_error = load_model_from_code(model_path.read_text(encoding="utf-8"))
    if load_error or world_model is None:
        raise SystemExit(f"failed to load world model: {load_error}")

    FakeEnvClient, MockLLM = _load_offline_mocks()
    agent = WorldModelAgent(
        args.env,
        MockLLM(),
        world_model,
        max_steps=args.max_steps,
        selector_mode=args.selector_mode,
    )
    episode: Dict[str, Any] = run_episode(agent, FakeEnvClient(), 0, max_steps=args.max_steps)

    summary = {
        k: episode[k]
        for k in ("task_idx", "steps", "success", "total_reward", "num_decisions")
        if k in episode
    }
    print(f"[rq3-reuse] loaded program: {model_path}")
    print(f"[rq3-reuse] world_model class: {type(world_model).__name__}")
    print(f"[rq3-reuse] selector_mode: {args.selector_mode}")
    print(f"[rq3-reuse] mock episode: {summary}")
    print("[rq3-reuse] OK: the shared RQ3 planner ran the program unchanged.")


if __name__ == "__main__":
    main()
