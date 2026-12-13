"""Single-shot LLM inductor for the GGP-CWM helper decomposition.

Clean-room text adaptation based on Lehrach et al. (2025, arXiv:2510.04542),
which refines an OpenSpiel CWM with tree search over unit tests (Appendix G).
This module reproduces its decomposition-level shape:

* one LLM call per environment;
* prompt = the paper's CWM API (``apply_action``, ``get_current_player``,
  ``get_rewards``, ``get_legal_actions``, ``get_observations``) + the inference
  function (``resample_history``) + the value function, plus our two text
  bridges, plus a handful of example transitions;
* the returned module is executed and scored by a *transition-accuracy* replay
  (the paper's unit-test score); if it fails or underperforms the threshold we
  fall back to the deterministic reference decomposition
  (:mod:`patchworld.baselines.ggp_cwm.reference`) and record that in metadata.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from patchworld.baselines.ggp_cwm.model import (
    GgpCwmHelpers,
    load_helpers_from_source,
)
from patchworld.baselines.ggp_cwm.reference import build_reference_helpers, reference_source
from patchworld.worldmodel_data import Trajectory

PROMPT_VERSION = "ggp_cwm_lite_v1"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. You translate agent-environment "
    "trajectories into an executable code world model (CWM). Output only a "
    "single ```python code block with the requested functions."
)

_API_SPEC = '''Write ONE Python module (no imports beyond `re`, `math`, `collections`) implementing this CWM API:

State = dict, Action = str, PlayerObservation = dict.
# --- paper CWM API (GGP-CWM Sec. 4.1) ---
def apply_action(state, action) -> State:
    """Transition function; also sets termination (status='success' at the goal)."""
def get_current_player(state) -> int:
    """-4 if terminal, -1 for chance, else 0."""
def get_player_name(player_id) -> str:
def get_rewards(state) -> list[float]:
    """Reward per player, e.g. [1.0] on success."""
def get_legal_actions(state) -> list[Action]:
    """Legal-action enumeration."""
def get_observations(state) -> PlayerObservation:
    """Observation function (decoder): structured observation for the player."""
# --- hidden-history inference (GGP-CWM Sec. 4.2; encoder) ---
def resample_history(obs_action_history, player_id=0) -> list[Action]:
    """Reconstruct the hidden action history from (observation, action) history."""
# --- heuristic value function (GGP-CWM Sec. 4.3) ---
def value_function(state, player_id=0) -> float:
# --- text bridges required by the text-only adaptation (NOT in the paper) ---
def parse_observation(obs_text) -> dict:
    """Observation TEXT -> canonical evidence/state fields."""
def render_observation(state) -> str:
    """State/observation -> observation TEXT (must match the environment format exactly)."""
def update_with_observation(state, evidence) -> State:
    """Merge parsed evidence into the latent state (keep hidden history)."""
def initial_state() -> State:
def action_forms() -> dict[str, list[str]]:
'''

_MAZE_HINTS = '''Domain: LMRlGym "maze". Observation text format (exact):
"The goal is at position GX, GY. Your current position is at position AX, AY."
optionally followed by " There is a wall above you." / " There are walls above you, below you."
(wall phrases: above you, below you, to your left, to your right).
Actions: "move up" (x-1), "move down" (x+1), "move left" (y-1), "move right" (y+1).
A move into a wall (a wall phrase naming that direction) leaves position unchanged.
Reaching the goal renders exactly "Success". parse_observation must return {} for the
task-instruction text (it embeds a few-shot example and must NOT be parsed as a state).
'''

_TEXTCRAFT_HINTS = '''Domain: "textcraft". Observation text is one of:
"Crafting commands:\\ncraft N item using ..." (recipe list), "Inventory: You are not carrying anything.",
"Inventory: [item] (n) [item2] (m) ", "Got N item", "Crafted N minecraft:item",
"Could not find enough items to craft item". Actions: "get N item",
"craft N item using ...", "inventory". Render outcomes exactly as the environment does
(e.g. short name "green terracotta" -> "minecraft:green_terracotta" after craft).
'''

_HINTS = {"maze": _MAZE_HINTS, "textcraft": _TEXTCRAFT_HINTS}


def _token_f1(predicted: str, actual: str) -> float:
    pred_tokens = set(str(predicted or "").lower().split())
    actual_tokens = set(str(actual or "").lower().split())
    if not pred_tokens or not actual_tokens:
        return 0.0
    common = pred_tokens & actual_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(actual_tokens)
    return 2 * precision * recall / (precision + recall)


def _few_shot_examples(
    trajectories: Iterable[Trajectory], max_trajs: int = 2, max_steps: int = 8
) -> str:
    blocks: List[str] = []
    for traj in list(trajectories)[:max_trajs]:
        lines = []
        for step in traj.transitions[:max_steps]:
            lines.append(f"  observation: {step.observation!r}")
            lines.append(f"  action:      {step.action!r}")
            lines.append(f"  next:        {step.next_observation!r}")
        blocks.append("Examples:\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def build_induction_prompt(env: str, trajectories: List[Trajectory]) -> str:
    env_l = (env or "").strip().lower()
    hints = _HINTS.get(env_l, "")
    examples = _few_shot_examples(trajectories)
    return (
        f"Environment: {env_l}\n\n"
        f"{_API_SPEC}\n"
        f"{hints}\n"
        f"{examples}\n\n"
        "Implement every function. Be exact about the observation text so that "
        "render_observation(apply_action(parse_observation(obs), action)) equals "
        "the environment's next observation whenever the transition is fully "
        "determined by (obs, action). Output only the Python module."
    )


def extract_code_block(text: str) -> str:
    raw = str(text or "")
    if "```" not in raw:
        return raw.strip()
    parts = raw.split("```")
    # Prefer a python-tagged block, else the first fenced block.
    for idx in range(1, len(parts), 2):
        block = parts[idx]
        if block.strip().lower().startswith("python"):
            return block.split("\n", 1)[1] if "\n" in block else ""
    if len(parts) >= 2:
        return parts[1]
    return raw.strip()


def _state_has_signal(state: Any, env: str) -> bool:
    if not isinstance(state, dict):
        return False
    env_l = (env or "").strip().lower()
    if env_l == "maze":
        return state.get("agent_x") is not None and state.get("agent_y") is not None
    return bool(state.get("last_action_outcome") or state.get("inventory"))


def validate_helpers(
    helpers: GgpCwmHelpers,
    trajectories: List[Trajectory],
    env: str = "",
    *,
    max_trajs: int = 20,
    max_steps: int = 20,
    pass_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Replay transitions and score the paper-style ``transition_accuracy``."""
    evaluated = passed = errors = 0
    for traj in list(trajectories)[:max_trajs]:
        state: Any = helpers.initial_state() if callable(helpers.initial_state) else {}
        for step in traj.transitions[:max_steps]:
            try:
                evidence = helpers.parse_observation(step.observation)
            except Exception:
                evidence = {}
            try:
                if callable(helpers.update_with_observation):
                    state = helpers.update_with_observation(state, evidence)
                else:
                    state = dict(state or {})
                    state.update(evidence or {})
            except Exception:
                errors += 1
                continue
            if not _state_has_signal(state, env):
                continue
            evaluated += 1
            try:
                predicted_state = helpers.apply_action(state, step.action)
                observation = helpers.get_observations(predicted_state)
                text = helpers.render_observation(observation)
            except Exception:
                errors += 1
                continue
            if text and _token_f1(text, step.next_observation) >= pass_threshold:
                passed += 1
    accuracy = passed / evaluated if evaluated > 0 else 0.0
    return {
        "transition_accuracy": round(accuracy, 4),
        "n_evaluated": evaluated,
        "n_passed": passed,
        "n_errors": errors,
    }


def induce_ggp_cwm_helpers(
    env: str,
    trajectories: List[Trajectory],
    llm: Any = None,
    *,
    threshold: float = 0.85,
    allow_llm: bool = True,
    verbose: bool = False,
) -> Tuple[GgpCwmHelpers, Dict[str, Any]]:
    """Induce a helper bundle: one LLM call, validated, else reference fallback.

    Returns ``(helpers, metadata)``.  ``metadata['source']`` is one of
    ``"llm"`` or ``"reference_fallback"`` and always reports the validation
    score so callers can report fidelity honestly.
    """
    meta: Dict[str, Any] = {
        "prompt_version": PROMPT_VERSION,
        "threshold": float(threshold),
        "source": "reference_fallback",
        "llm_called": False,
        "llm_error": "",
        "fallback_reason": "",
    }

    if allow_llm and llm is not None:
        meta["llm_called"] = True
        usage_before = llm.get_usage() if hasattr(llm, "get_usage") else {}
        code = ""
        try:
            prompt = build_induction_prompt(env, trajectories)
            code = llm.generate(prompt)
        except Exception as exc:  # noqa: BLE001 - never fail the pipeline
            meta["llm_error"] = f"{exc.__class__.__name__}: {exc}"
        if callable(getattr(llm, "get_usage", None)):
            try:
                meta["llm_usage"] = _usage_delta(usage_before, llm.get_usage())
            except Exception:
                meta["llm_usage"] = {}
        if code:
            source = extract_code_block(code)
            helpers, load_error = load_helpers_from_source(
                source, env=env, source_label="llm"
            )
            if helpers is None:
                meta["fallback_reason"] = f"load_error: {load_error}"
            else:
                validation = validate_helpers(helpers, trajectories, env)
                helpers.transition_accuracy = validation["transition_accuracy"]
                helpers.metadata.update(validation)
                meta["llm_validation"] = validation
                if validation["transition_accuracy"] >= threshold:
                    helpers.source = "llm"
                    meta["source"] = "llm"
                    meta["induced_source"] = source
                    if verbose:
                        print(
                            f"[ggp_cwm] using LLM-induced helpers "
                            f"(transition_accuracy={validation['transition_accuracy']})"
                        )
                    return helpers, meta
                meta["fallback_reason"] = (
                    "llm transition_accuracy "
                    f"{validation['transition_accuracy']} < {threshold}"
                )
        else:
            meta["fallback_reason"] = meta["fallback_reason"] or "empty LLM completion"

    helpers = build_reference_helpers(env)
    helpers.metadata.update({"fallback_reason": meta["fallback_reason"]})
    # Report the reference score too, for transparency.
    try:
        helpers.transition_accuracy = validate_helpers(
            helpers, trajectories, env
        )["transition_accuracy"]
    except Exception:
        pass
    meta["reference_transition_accuracy"] = helpers.transition_accuracy
    if verbose:
        print(
            f"[ggp_cwm] falling back to reference decomposition for env={env} "
            f"(reason={meta['fallback_reason'] or 'llm disabled'}, "
            f"ref_transition_accuracy={helpers.transition_accuracy})"
        )
    return helpers, meta


def _usage_delta(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
    keys = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")
    return {k: int(after.get(k, 0) or 0) - int(before.get(k, 0) or 0) for k in keys}


def default_reference_source(env: str) -> str:
    return reference_source(env)
