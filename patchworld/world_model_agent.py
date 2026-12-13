"""World-model-guided agent for AgentGym and BALROG environments (PatchWorld v2).

Supports:
  1. `BaseAgent` — pure ReAct baseline with exact LLM token accounting.
  2. `WorldModelAgent` — PatchWorld v2 agent supporting:
       - Multi-step zero-LLM symbolic Beam/PUCT lookahead (`planning_horizon >= 1`)
       - Precondition pruning via `check_precondition(belief, action)`
       - Selector-isolation modes (`selector_mode` in
         `{"hybrid_gated", "llm", "pure_wm", "no_prediction", "fixed", "random", "alternate"}`)
         to decouple induced world-model utility from LLM reranking (KDD PC Req #2).
"""
from __future__ import annotations

import copy
import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from patchworld.config import DEFAULT_SERVER_BASE
from patchworld.inducer_llm_client import LLMClient
from patchworld.residual_memory import unwrap_residual_belief
from patchworld.worldmodel_base import BaseWorldModel, GraphState


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_REACT = (
    "Interact with a text-based environment to solve a task. "
    "At each step, respond in this EXACT format:\n"
    "Thought: <brief reasoning>\n"
    "Action: <the exact action to take>"
)

_USER_REACT = """\
Environment: {env}
Goal: {goal}

Recent history:
{history}

Current observation:
{obs}

What is your next action?"""

_USER_WM_SELECT_V2 = """\
Environment: {env}
Goal: {goal}

Recent history:
{history}

Current observation:
{obs}

Default policy proposal: {default_action}

Simulated candidate rollouts (horizon H={horizon}):
{candidates}

Decision rules:
1. Prefer the action whose simulated rollout makes concrete progress toward the Goal and avoids no-op or repeated states.
2. Each candidate reports VALUE (accumulated rollout value), P_REL (first-step world-model reliability), CUM_REL (cumulative reliability at the best simulated leaf), P_SUCC (estimated goal-success rate), P_VALID (precondition/validity estimate), UNC (epistemic uncertainty), and FLAGS. These are diagnostics for weighing the predicted evidence, not hard gates.
3. If a candidate is marked LOW-RELIABILITY, NO-OP, ALREADY-TRIED-HERE, REVISITS-RECENT, or PRECONDITION-FAILED, choose it only when the alternatives are clearly worse or unsafe (e.g. prefer safe exploration such as opening/examining relevant receptacles).
4. Choose an exact action string that appears in the candidate list; keep `{default_action}` only if no candidate is better.

Respond in EXACT format:
Thought: <brief comparison>
Action: <exact action string from candidates>"""

_USER_NO_PRED_SELECT = """\
Environment: {env}
Goal: {goal}

Recent history:
{history}

Current observation:
{obs}

Default policy proposal: {default_action}

Candidate actions (common pool; no world-model predictions):
{candidates}

Choose one action from the candidate list. Use only the current observation,
goal, and history; no simulator prediction or validity estimate is provided.

Respond in EXACT format:
Thought: <brief reasoning>
Action: <exact action string from candidates>"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_action(text: str) -> str:
    """Pull the action string from an LLM response."""
    for line in (text or "").splitlines():
        stripped = line.strip()
        if re.match(r"(?i)^action\s*:", stripped):
            act = stripped.split(":", 1)[1].strip()
            return act.strip("`\"'")
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    return (lines[-1] if lines else (text or "").strip()).strip("`\"'")


def _extract_goal(first_obs: str) -> str:
    """Extract the task/goal description from the initial observation or instruction prompt."""
    for marker in [
        "Your goal:",
        "Your task is to",
        "Task Description:",
        "You need to",
        "Your goal is",
        "Goal:",
        "Task:",
        "Instruction:",
        "Mission:",
        "Accomplish the following",
        "Find",
    ]:
        if marker.lower() in (first_obs or "").lower():
            idx = first_obs.lower().index(marker.lower())
            snippet = first_obs[idx : idx + 380]
            return " ".join(snippet.splitlines()[:3]).strip()
    return " ".join((first_obs or "")[:320].splitlines()[:3]).strip()


def _goal_keywords(goal: str) -> List[str]:
    stop = {
        "your", "task", "is", "to", "the", "a", "an", "in", "on", "at", "of",
        "and", "or", "with", "from", "into", "put", "some", "find", "go", "then",
        "you", "need", "for", "by", "it", "that", "this",
    }
    toks = re.findall(r"[a-z0-9_]+", (goal or "").lower())
    return [t for t in toks if len(t) >= 3 and t not in stop]


def _is_uninstantiated_template(action: str) -> bool:
    s = (action or "").strip()
    if not s:
        return True
    if "<" in s and ">" in s:
        return True
    if "{" in s and "}" in s:
        return True
    return False


def _is_noop_prediction(obs: str, pred_obs: str) -> bool:
    p = " ".join((pred_obs or "").strip().lower().split())
    o = " ".join((obs or "").strip().lower().split())
    if not p or p == "(no prediction)" or p == o:
        return True
    for marker in (
        "nothing happens",
        "invalid action",
        "unknown command",
        "not posible",
        "not possible",
        "you can't",
        "cannot ",
        "can't do that",
    ):
        if marker in p:
            return True
    return False


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = float(default)
    if x != x:  # NaN
        x = float(default)
    return max(0.0, min(1.0, x))


def _branch_reliability(signals: Dict[str, Any]) -> float:
    """Return one reliability discount per simulated step.

    `p_rel` and `epistemic_uncertainty` describe the same branch quality, so a
    missing `p_rel` is derived from uncertainty instead of applying both
    factors multiplicatively. Using `min` keeps a single, monotone penalty:
    reliability never increases when either signal gets worse.
    """
    uncertainty = _clamp01(signals.get("epistemic_uncertainty", 0.0))
    if signals.get("p_rel") is None:
        return _clamp01(1.0 - uncertainty)
    return min(_clamp01(signals.get("p_rel"), 1.0), 1.0 - uncertainty)


def _signals_terminal(signals: Dict[str, Any]) -> bool:
    done = _clamp01(signals.get("done", 0.0))
    return done >= 0.5


def _safe_copy_belief(belief: Any) -> Any:
    try:
        return copy.deepcopy(belief)
    except Exception:
        if isinstance(belief, dict):
            return dict(belief)
        return belief


_INVERSE_PAIRS = {
    ("up", "down"),
    ("down", "up"),
    ("left", "right"),
    ("right", "left"),
    ("move up", "move down"),
    ("move down", "move up"),
    ("move left", "move right"),
    ("move right", "move left"),
    ("move north", "move south"),
    ("move south", "move north"),
    ("move east", "move west"),
    ("move west", "move east"),
    ("turn left", "turn right"),
    ("turn right", "turn left"),
}


def _is_inverse_action(prev_act: str, next_act: str) -> bool:
    p = " ".join((prev_act or "").strip().lower().split())
    n = " ".join((next_act or "").strip().lower().split())
    if (p, n) in _INVERSE_PAIRS:
        return True
    if p.startswith("open ") and n == "close " + p[5:]:
        return True
    if p.startswith("close ") and n == "open " + p[6:]:
        return True
    return False


def _instantiate_belief_actions(belief: Any, env_name: str) -> List[str]:
    """Generate grounded candidate actions from structured `belief` when server `available_actions` is absent."""
    env = (env_name or "").strip().lower()
    if env in {"crafter"}:
        return [
            "Move West", "Move East", "Move North", "Move South", "Do",
            "Place Crafting Table", "Make Wood Pickaxe", "Make Stone Pickaxe",
            "Make Wood Sword", "Make Stone Sword", "Sleep", "Noop",
        ]
    if env in {"babaisai"}:
        return ["up", "right", "down", "left", "idle"]
    if env in {"babaisyou", "baba_is_you", "twenty_fourty_eight", "2048"}:
        return ["up", "down", "left", "right"]
    if env in {"balrog_babyai", "babyai_text"}:
        return ["turn left", "turn right", "go forward", "pick up", "drop", "toggle"]
    if env in {"babyai"}:
        return ["turn left", "turn right", "move forward", "pickup", "drop", "toggle"]
    if env in {"maze"}:
        return ["move up", "move down", "move left", "move right"]

    belief = unwrap_residual_belief(belief)
    mapping = belief.metadata if isinstance(belief, GraphState) else belief
    if not isinstance(mapping, dict):
        return []

    actions: List[str] = []
    loc = str(mapping.get("location") or mapping.get("current_location") or "").strip()
    recs = list(mapping.get("receptacles") or [])
    rec_states = mapping.get("receptacle_states") or {}
    inv = list(mapping.get("inventory") or [])
    objs = list(mapping.get("objects") or mapping.get("visible_objects") or [])

    if env == "alfworld":
        if loc:
            if isinstance(rec_states, dict) and rec_states.get(loc) == "closed":
                actions.append(f"open {loc}")
            actions.append(f"examine {loc}")
            for item in inv[:3]:
                actions.append(f"move {item} to {loc}")
                if any(k in loc for k in ("sinkbasin",)):
                    actions.append(f"clean {item} with {loc}")
                if any(k in loc for k in ("microwave",)):
                    actions.append(f"heat {item} with {loc}")
                if any(k in loc for k in ("fridge",)):
                    actions.append(f"cool {item} with {loc}")
            for obj in objs[:6]:
                actions.append(f"take {obj} from {loc}")
                if "desklamp" in str(obj) or "lamp" in str(obj):
                    actions.append(f"use {obj}")
        for r in sorted(str(x) for x in recs)[:12]:
            if r and r != loc:
                actions.append(f"go to {r}")
    return actions


def _make_env_client(
    env_name: str,
    env_server_base: Optional[str] = None,
    data_len: int = 200,
    max_steps: Optional[int] = None,
):
    """Instantiate the agentenv *EnvClient (or BALROG adapter if `balrog:`/`crafter`/etc.)."""
    env_low = (env_name or "").strip().lower()
    if (
        env_low
        in {
            "crafter",
            "balrog_crafter",
            "babaisai",
            "babaisyou",
            "baba_is_you",
            "balrog_babaisai",
            "balrog_babyai",
            "babyai_text",
            "twenty_fourty_eight",
            "2048",
            "minihack",
        }
        or env_low.startswith("balrog:")
    ):
        from patchworld.balrog_client import make_balrog_client

        if max_steps is not None:
            return make_balrog_client(
                env_low.replace("balrog:", ""), data_len=data_len, max_steps=max_steps
            )
        return make_balrog_client(env_low.replace("balrog:", ""), data_len=data_len)

    server_base = env_server_base or DEFAULT_SERVER_BASE.get(env_low)
    if not server_base:
        raise ValueError(
            f"[world_model_agent] Unsupported env '{env_name}' or missing server_base."
        )

    try:
        from agentenv.envs import (
            AlfWorldTask, BabyAITask, MazeTask, WordleTask,
            TextCraftTask, WebshopTask, SciworldTask,
        )
        task_classes = {
            "alfworld":  AlfWorldTask,
            "babyai":    BabyAITask,
            "maze":      MazeTask,
            "wordle":    WordleTask,
            "textcraft": TextCraftTask,
            "webshop":   WebshopTask,
            "sciworld":  SciworldTask,
        }
        cls = task_classes.get(env_low)
        if cls is None:
            raise ValueError(f"[world_model_agent] Unsupported env '{env_name}'.")
        task = cls(
            client_args={"env_server_base": server_base, "data_len": max(1, int(data_len)), "timeout": 2400},
            n_clients=1,
        )
        return task, task.clients[0]
    except ImportError:
        from patchworld.agentgym_http_client import make_agentgym_http_client

        return make_agentgym_http_client(env_low, base_url=server_base, data_len=max(1, int(data_len)))


def _get_available_actions(client) -> List[str]:
    """Extract the environment's available actions list from the client, if exposed."""
    if hasattr(client, "get_available_actions"):
        try:
            avail = client.get_available_actions()
            if avail:
                return list(avail)
        except Exception:
            pass
    info = getattr(client, "info", None)
    if isinstance(info, dict):
        avail = info.get("available_actions", [])
        if avail:
            return list(avail)
    return []


def _observe(client) -> str:
    """Get the current observation text from the client."""
    try:
        return client.observe()
    except Exception:
        info = getattr(client, "info", {}) or {}
        return str(info.get("observation", ""))


def _env_instruction(client: Any) -> str:
    """Extract the official AgentGym environment instruction from `client.conversation_start`."""
    for m in getattr(client, "conversation_start", None) or ():
        if isinstance(m, dict) and m.get("from") == "human":
            return str(m.get("value", ""))
    return ""


def _extract_textcraft_actions(task_text: str) -> List[str]:
    """Extract grounded `craft ...` and `get <qty> <item>` actions from TextCraft's initial recipe list."""
    if not task_text:
        return []
    out: List[str] = []
    craft_targets: set = set()
    craft_lines: List[str] = []
    ing_pairs: List[Tuple[str, str]] = []
    for raw_ln in task_text.splitlines():
        ln = raw_ln.strip()
        m = re.match(r"^craft\s+(\d+)\s+(.+?)\s+using\s+(.+)$", ln, flags=re.IGNORECASE)
        if not m:
            continue
        craft_lines.append(ln)
        craft_targets.add(m.group(2).strip().lower())
        for part in m.group(3).split(","):
            pm = re.match(r"^\s*(\d+)\s+(.+?)\s*$", part)
            if pm:
                ing_pairs.append((pm.group(1), pm.group(2).strip()))
    # Prioritize gathering raw base ingredients (not craftable targets) and crafting recipes
    for qty, item in ing_pairs:
        if item.lower() not in craft_targets:
            out.append(f"get {qty} {item}")
            if qty != "1":
                out.append(f"get 1 {item}")
    out.extend(craft_lines)
    for qty, item in ing_pairs:
        if item.lower() in craft_targets:
            out.append(f"get {qty} {item}")
    out.append("inventory")
    return out


# ---------------------------------------------------------------------------
# BaseAgent — pure ReAct, drives the env client directly
# ---------------------------------------------------------------------------

def _format_react_observation(obs: str, available_actions: Optional[List[str]]) -> str:
    budget = 1600
    action_text = ""
    for action in (available_actions or [])[:30]:
        entry = (", " if action_text else "\nAvailable actions: ") + action
        if len(entry) <= budget - len(action_text):
            action_text += entry
    return obs[:budget - len(action_text)] + action_text


class BaseAgent:
    """ReAct agent with no world model (baseline), recording exact LLM token usage."""

    MAX_HISTORY = 5

    def __init__(
        self,
        env_name: str,
        llm: LLMClient,
        max_steps: int = 30,
    ):
        self.env_name = env_name
        self.llm = llm
        self.max_steps = max_steps
        self.env_instruction: str = ""
        self._task_text: str = ""
        self._history: List[Tuple[str, str]] = []
        self._goal: str = ""
        self._step: int = 0
        self._last_action_fallback: bool = False
        self._stats: Dict[str, int] = {
            "proposer_llm_calls": 0,
            "selector_llm_calls": 0,
            "wm_sim_steps": 0,
            "wm_bypassed_thin_pool": 0,
            "wm_bypassed_no_candidate": 0,
            "precondition_pruned": 0,
            "agent_fallbacks": 0,
            "selector_fallbacks": 0,
        }

    def _system_prompt(self, base_system: str = _SYSTEM_REACT) -> str:
        parts = [base_system]
        if self.env_instruction:
            parts.append("Environment instructions:\n" + self.env_instruction)
        if self._task_text:
            parts.append("Initial task description:\n" + self._task_text)
        return "\n\n".join(parts)

    def reset(self, first_obs: str) -> None:
        self._history = []
        self._goal = _extract_goal(first_obs)
        self._task_text = (first_obs or "")[:4000]
        self._step = 0

    def runtime_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def _chat(self, system: str, prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        raw = self.llm.generate(
            prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return raw or ""

    def act(self, obs: str, available_actions: Optional[List[str]] = None) -> str:
        self._step += 1
        self._last_action_fallback = False
        history_text = "\n".join(
            f"[{i+1}] Obs: {o[:160]}\n     Act: {a}"
            for i, (o, a) in enumerate(self._history[-self.MAX_HISTORY :])
        )
        prompt = _USER_REACT.format(
            env=self.env_name,
            goal=self._goal,
            history=history_text or "(none)",
            obs=_format_react_observation(obs, available_actions),
        )
        try:
            self._stats["proposer_llm_calls"] += 1
            response = self._chat(self._system_prompt(), prompt, temperature=0.25)
            action = _extract_action(response)
        except Exception:
            action = available_actions[0] if available_actions else "look"
            self._stats["agent_fallbacks"] += 1
            self._last_action_fallback = True

        self._history.append((obs, action))
        return action

    def name(self) -> str:
        return "react-baseline"


# ---------------------------------------------------------------------------
# WorldModelAgent v2 — Long-horizon Beam/PUCT + Calibrated Hints + Gated Harness
# ---------------------------------------------------------------------------

class WorldModelAgent(BaseAgent):
    """PatchWorld v2 agent with multi-step rollout, calibrated hints, and selector isolation."""

    MAX_CANDIDATES = 14
    MIN_WM_CANDIDATES = 2
    SELECTOR_MODES = {
        "hybrid_gated",
        "llm",
        "pure_wm",
        "no_prediction",
        "fixed",
        "random",
        "alternate",
    }
    NON_PREDICTIVE_SELECTORS = {"no_prediction", "fixed", "random"}

    def __init__(
        self,
        env_name: str,
        llm: LLMClient,
        world_model: BaseWorldModel,
        max_steps: int = 30,
        *,
        planning_horizon: int = 3,
        beam_width: int = 4,
        gamma: float = 0.92,
        selector_mode: str = "hybrid_gated",
        method_name: Optional[str] = None,
        selector_llm: Optional[LLMClient] = None,
        selection_seed: int = 0,
        candidate_protocol: str = "default",
        track_live_fidelity: bool = False,
    ):
        super().__init__(env_name, llm, max_steps)
        self.world_model = world_model
        self.method_name = (method_name or "patchworld").strip()
        self._belief: Any = None
        self.planning_horizon = max(1, int(planning_horizon))
        self.beam_width = max(1, int(beam_width))
        self.gamma = float(gamma)
        self.selector_mode = selector_mode.strip().lower()
        if self.selector_mode not in self.SELECTOR_MODES:
            raise ValueError(
                f"unknown selector_mode={selector_mode!r}; expected one of {sorted(self.SELECTOR_MODES)}"
            )
        self.candidate_protocol = (candidate_protocol or "default").strip().lower()
        if self.candidate_protocol not in {"default", "shared"}:
            raise ValueError(
                f"unknown candidate_protocol={candidate_protocol!r}; expected 'default' or 'shared'"
            )
        if self.selector_mode in self.NON_PREDICTIVE_SELECTORS:
            # The control protocol is part of the arm definition, not an option.
            self.candidate_protocol = "shared"
        # A distinct selector LM is required only for the alternate-selector arm.
        # It must never silently fall back to the proposer model: that would make
        # an "alternate" arm identical to the primary-selector arm.
        self.selector_llm = selector_llm
        self.selection_seed = int(selection_seed or 0)
        self.track_live_fidelity = track_live_fidelity
        self._chosen_prediction: Optional[str] = None
        if self.selector_mode == "alternate" and self.selector_llm is None:
            raise ValueError(
                "selector_mode='alternate' requires a distinct selector_llm; "
                "refusing to silently reuse the proposer model"
            )
        self._episode_task_idx: Optional[int] = None
        self._selection_log: List[Dict[str, Any]] = []
        self._visited_actions_at_obs: Dict[str, set] = {}
        self._max_eff_beam_used: int = 0

    def set_episode_context(self, task_idx: int) -> None:
        """Bind the task id so seeded controls are reproducible across worker slots."""
        self._episode_task_idx = int(task_idx)

    def _uses_shared_candidates(self) -> bool:
        # E4 controls must never see a world-model-derived candidate pool.
        return (
            self.candidate_protocol == "shared"
            or self.selector_mode in self.NON_PREDICTIVE_SELECTORS
        )

    def _log_selection(
        self,
        chosen: str,
        default_action: str,
        *,
        wm_predictions_used: bool,
        selection_performed: bool = True,
        thin_pool: bool = False,
    ) -> None:
        default = str(default_action or "").strip()
        chosen_s = str(chosen or "").strip()
        self._selection_log.append(
            {
                "step": int(self._step),
                "chosen": chosen_s,
                "default": default,
                "override": bool(default and chosen_s != default),
                "wm_predictions_used": bool(wm_predictions_used),
                "selection_performed": bool(selection_performed),
                "thin_pool": bool(thin_pool),
            }
        )

    def selection_metrics(self, success: Optional[bool] = None) -> Dict[str, Any]:
        """Explicit override denominators for the E4 selector-isolation arms.

        ``override_rate`` uses only steps where the proposer supplied a default
        action, so an empty default cannot inflate the denominator. Success
        conditional on override is episode-level and therefore reported with
        the number of overriding episodes as its denominator.
        """
        eligible = [e for e in self._selection_log if e.get("default")]
        overrides = [e for e in eligible if e.get("override")]
        n_override_episodes = 1 if overrides else 0
        return {
            "selector_mode": self.selector_mode,
            "candidate_protocol": self.candidate_protocol,
            "n_selection_steps": len(self._selection_log),
            "n_override_eligible_steps": len(eligible),
            "n_override_steps": len(overrides),
            "override_rate": (round(len(overrides) / float(len(eligible)), 4) if eligible else None),
            "n_wm_prediction_steps": sum(
                1 for e in self._selection_log if e.get("wm_predictions_used")
            ),
            "n_thin_pool_steps": sum(1 for e in self._selection_log if e.get("thin_pool")),
            "n_override_episodes": n_override_episodes,
            "override_episode_success": (
                None if n_override_episodes == 0 else bool(success)
            ),
            "success_rate_when_override": (
                None if n_override_episodes == 0 else (1.0 if success else 0.0)
            ),
        }

    def reset(self, first_obs: str) -> None:
        super().reset(first_obs)
        self._visited_actions_at_obs = {}
        self._selection_log = []
        if self.selector_mode in self.NON_PREDICTIVE_SELECTORS:
            # The control arm never consults the world model, not even to seed a
            # belief; candidates and selection are entirely proposal-driven.
            self._belief = None
            return
        try:
            self._belief = self.world_model.init_belief()
            self._belief = self.world_model.correct_belief(self._belief, first_obs)
        except Exception:
            try:
                self._belief = self.world_model.init_belief_from_observation(first_obs)
            except Exception:
                self._belief = None

    def name(self) -> str:
        return f"patchworld-v2-{self.selector_mode}-H{self.planning_horizon}"

    def search_budget(self) -> Dict[str, Any]:
        """Effective search knobs for this arm (recorded, never used to alter behaviour)."""
        eff_beam = max(self.beam_width, 8) if self.planning_horizon > 1 else self.beam_width
        return {
            "method": self.method_name,
            "selector_mode": self.selector_mode,
            "candidate_protocol": self.candidate_protocol,
            "planning_horizon": int(self.planning_horizon),
            "candidate_cap": int(self.MAX_CANDIDATES),
            "beam_width_nominal": int(self.beam_width),
            "beam_width_effective_max": int(eff_beam),
            "beam_width_used_peak": int(self._max_eff_beam_used),
            "alternate_selector": self.selector_llm is not None,
        }

    def act(self, obs: str, available_actions: Optional[List[str]] = None) -> str:
        self._step += 1
        self._last_action_fallback = False
        self._chosen_prediction = None
        obs_sig = " ".join((obs or "").strip().lower().split())[:240]

        if self._step > 1 and self.selector_mode not in self.NON_PREDICTIVE_SELECTORS:
            try:
                self._belief = self.world_model.correct_belief(self._belief, obs)
            except Exception:
                pass

        # Single-pass optimization ONLY for closed small discrete action spaces (BALROG, Maze):
        # never treat open-ended/search/crafting/40-word spaces (WebShop, SciWorld, TextCraft, Wordle, ALFWorld)
        # as closed single-pass spaces without goal-conditioned proposer!
        open_ended_envs = {"webshop", "sciworld", "textcraft", "wordle", "alfworld", "babyai"}
        enumerable_space = (
            (self.env_name.strip().lower() not in open_ended_envs)
            and bool(available_actions)
            and (2 <= len(available_actions) <= self.MAX_CANDIDATES + 4)
        )
        need_proposer = (self.selector_mode != "pure_wm") and not enumerable_space
        default_action = ""
        proposed_alts: List[str] = []
        if need_proposer:
            if not available_actions and self.env_name.strip().lower() in {"sciworld", "babyai", "webshop"}:
                default_action, proposed_alts = self._propose_with_alternatives(obs)
            else:
                default_action = self._react_action(obs, available_actions)

        shared_candidates = self._uses_shared_candidates()
        candidates = self._build_candidates(
            obs,
            available_actions,
            default_action=default_action,
            extra_candidates=proposed_alts,
            use_world_model=not shared_candidates,
        )
        if not candidates and self.selector_mode != "pure_wm" and not default_action:
            default_action = self._react_action(obs, available_actions)
            candidates = self._build_candidates(
                obs,
                available_actions,
                default_action=default_action,
                use_world_model=not shared_candidates,
            )

        if len(candidates) < self.MIN_WM_CANDIDATES:
            self._stats["wm_bypassed_thin_pool"] += 1
            if not candidates:
                self._stats["wm_bypassed_no_candidate"] += 1
            if not default_action and self.selector_mode != "pure_wm":
                default_action = self._react_action(obs, available_actions)
            chosen = default_action or (candidates[0] if candidates else "look")
            self._log_selection(
                chosen,
                default_action,
                wm_predictions_used=False,
                selection_performed=False,
                thin_pool=True,
            )
            self._record_step(obs, obs_sig, chosen)
            self._commit_chosen_action(
                chosen, allow_prediction=self.selector_mode not in self.NON_PREDICTIVE_SELECTORS
            )
            return chosen

        if self.selector_mode in self.NON_PREDICTIVE_SELECTORS:
            # E4 controls: identical proposer and candidate pool, but no root
            # prediction, no rollout, and no precondition/validity signal.
            if self.selector_mode == "fixed":
                chosen = default_action if default_action in candidates else candidates[0]
            elif self.selector_mode == "random":
                chosen = self._select_random(candidates)
            else:
                chosen = self._select_without_predictions(
                    obs, default_action, candidates, available_actions=available_actions
                )
            self._log_selection(chosen, default_action, wm_predictions_used=False)
            self._record_step(obs, obs_sig, chosen)
            self._commit_chosen_action(chosen, allow_prediction=False)
            return chosen

        evaluated = self._evaluate_candidates_multistep(obs, obs_sig, candidates, available_actions)

        if self.selector_mode == "pure_wm":
            chosen = self._select_pure_wm(evaluated)
        else:
            chosen = self._select_with_llm(obs, default_action, evaluated, available_actions=available_actions)

        self._log_selection(chosen, default_action, wm_predictions_used=True)
        self._record_step(obs, obs_sig, chosen)
        self._commit_chosen_action(chosen, evaluated)
        return chosen

    def _select_random(self, candidates: List[str]) -> str:
        """Seeded uniform choice over the common candidate pool.

        The seed is bound to (selection_seed, task_idx, step), so a run is
        reproducible even when its episodes are distributed across workers.
        """
        task_idx = -1 if self._episode_task_idx is None else int(self._episode_task_idx)
        rng = random.Random(f"{self.selection_seed}|{task_idx}|{self._step}")
        return candidates[rng.randrange(len(candidates))]

    def _commit_chosen_action(
        self,
        action: str,
        evaluated: Optional[List[Dict[str, Any]]] = None,
        *,
        allow_prediction: bool = True,
    ) -> None:
        """Advance the prior by one action; correct it on the next real observation."""
        predicted = None
        found = False
        track_fidelity = getattr(self, "track_live_fidelity", False)
        for entry in evaluated or []:
            if entry.get("action") == action:
                found = True
                predicted = entry.get("_pred_belief_1")
                if track_fidelity:
                    self._chosen_prediction = entry.get("pred_obs_1")
                break
        # Only simulate here when selection bypassed evaluation. A missing
        # prior on an evaluated candidate means its prediction already failed;
        # do not silently retry it (particularly a paid LLM-Direct call).
        if predicted is None and not found:
            if not allow_prediction or self._belief is None:
                return
            try:
                self._stats["wm_sim_steps"] += 1
                predicted = self.world_model.predict_belief(_safe_copy_belief(self._belief), action)
            except Exception:
                return
        if predicted is not None:
            self._belief = predicted
            if track_fidelity and not found:
                try:
                    self._chosen_prediction = str(self.world_model.readout_observation(predicted, action) or "")
                except Exception:
                    self._chosen_prediction = None

    def _record_step(self, obs: str, obs_sig: str, action: str) -> None:
        self._visited_actions_at_obs.setdefault(obs_sig, set()).add(action)
        self._history.append((obs, action))

    # ------------------------------------------------------------------
    # Grounded candidate construction + precondition filtering
    # ------------------------------------------------------------------
    def _build_candidates(
        self,
        obs: str,
        available_actions: Optional[List[str]],
        *,
        default_action: str = "",
        extra_candidates: Optional[List[str]] = None,
        use_world_model: bool = True,
    ) -> List[str]:
        raw_pool: List[str] = []
        if default_action and not _is_uninstantiated_template(default_action):
            raw_pool.append(default_action)
        if extra_candidates:
            raw_pool.extend(a for a in extra_candidates if a and not _is_uninstantiated_template(a))

        if available_actions:
            raw_pool.extend(a for a in available_actions if not _is_uninstantiated_template(a))
        else:
            if self.env_name.strip().lower() == "textcraft":
                raw_pool.extend(_extract_textcraft_actions(self._task_text))
            if use_world_model:
                raw_pool.extend(_instantiate_belief_actions(self._belief, self.env_name))
                try:
                    forms = self.world_model.extract_valid_action_forms()
                    for templates in forms.values():
                        for t in templates:
                            if not _is_uninstantiated_template(t):
                                raw_pool.append(t)
                except Exception:
                    pass

        # Deduplicate
        seen: set = set()
        deduped: List[str] = []
        for c in raw_pool:
            cs = str(c).strip()
            if cs and cs not in seen:
                seen.add(cs)
                deduped.append(cs)

        # Precondition filtering (always keep default_action so fallback is well-defined).
        # Shared/non-predictive protocols skip it entirely: precondition checks are a
        # world-model validity signal and would leak WM pruning into the control.
        filtered: List[str] = []
        for c in deduped:
            if c == default_action or not use_world_model:
                filtered.append(c)
                continue
            if hasattr(self.world_model, "check_precondition"):
                try:
                    ok, _ = self.world_model.check_precondition(self._belief, c)
                    if not ok:
                        self._stats["precondition_pruned"] += 1
                        continue
                except Exception:
                    pass
            filtered.append(c)

        if len(filtered) <= self.MAX_CANDIDATES:
            return filtered

        # Goal-aware + anti-loop prioritization when action space > MAX_CANDIDATES (e.g., ALFWorld)
        goal_kw = _goal_keywords(self._goal)
        obs_sig = " ".join((obs or "").strip().lower().split())[:240]
        tried_here = self._visited_actions_at_obs.get(obs_sig, set())
        recent_acts = {a for _, a in self._history[-4:]}

        def _priority(act: str) -> Tuple[int, int, int, int]:
            al = act.lower()
            is_def = 1 if act == default_action else 0
            not_tried = 0 if act in tried_here else 1
            kw_hits = sum(1 for kw in goal_kw if kw in al)
            manip_bonus = 1 if any(al.startswith(v) for v in ("take ", "move ", "put ", "clean ", "heat ", "cool ", "use ", "open ", "craft ", "click[")) else 0
            not_recent = 0 if act in recent_acts else 1
            return (is_def, not_tried, kw_hits + manip_bonus, not_recent)

        ranked = sorted(filtered, key=_priority, reverse=True)
        return ranked[: self.MAX_CANDIDATES]

    def _react_action(
        self,
        obs: str,
        available_actions: Optional[List[str]],
    ) -> str:
        history_text = "\n".join(
            f"[{i+1}] Obs: {o[:140]}\n     Act: {a}"
            for i, (o, a) in enumerate(self._history[-4:])
        )
        prompt = _USER_REACT.format(
            env=self.env_name,
            goal=self._goal,
            history=history_text or "(none)",
            obs=_format_react_observation(obs, available_actions),
        )
        try:
            self._stats["proposer_llm_calls"] += 1
            raw = self._chat(self._system_prompt(), prompt, temperature=0.25)
            return _extract_action(raw)
        except Exception:
            self._stats["agent_fallbacks"] += 1
            self._last_action_fallback = True
            return available_actions[0] if available_actions else "look"

    def _propose_with_alternatives(self, obs: str) -> Tuple[str, List[str]]:
        """Single-call proposer for open-ended envs without `available_actions` (`sciworld`, `babyai`, `webshop`)."""
        history_text = "\n".join(
            f"[{i+1}] Obs: {o[:140]}\n     Act: {a}"
            for i, (o, a) in enumerate(self._history[-4:])
        )
        prompt = (
            f"Environment: {self.env_name}\n"
            f"Goal: {self._goal}\n\n"
            f"Recent history:\n{history_text or '(none)'}\n\n"
            f"Current observation:\n{obs[:1600]}\n\n"
            "Propose your best next action AND 3 distinct valid alternative actions to simulate.\n"
            "Format strictly as:\n"
            "Thought: <brief reasoning>\n"
            "Action: <best next action>\n"
            "Alt1: <alternative action 1>\n"
            "Alt2: <alternative action 2>\n"
            "Alt3: <alternative action 3>"
        )
        try:
            self._stats["proposer_llm_calls"] += 1
            raw = self._chat(self._system_prompt(), prompt, temperature=0.25)
            primary = _extract_action(raw)
            alts: List[str] = []
            for m in re.finditer(r"^\s*Alt\d+\s*:\s*(.+)$", raw, flags=re.IGNORECASE | re.MULTILINE):
                cand = m.group(1).strip().strip("\"'`")
                if cand and cand.lower() != primary.lower():
                    alts.append(cand)
            return primary, alts[:4]
        except Exception:
            self._stats["agent_fallbacks"] += 1
            self._last_action_fallback = True
            return "look", []

    # ------------------------------------------------------------------
    # Multi-step zero-LLM Beam/PUCT rollout + calibrated diagnostics
    # ------------------------------------------------------------------
    def _step_score(
        self,
        prev_obs: str,
        pred_obs: str,
        signals: Dict[str, float],
        goal_kw: List[str],
        repeated_at_obs: bool,
    ) -> float:
        r = float(signals.get("reward", 0.0))
        d = float(signals.get("done", 0.0))
        g = float(signals.get("goal_progress", 0.0))
        p_succ = float(signals.get("p_succ", 0.5))
        noop = _is_noop_prediction(prev_obs, pred_obs)
        pl = (pred_obs or "").lower()
        kw_bonus = min(0.35, 0.10 * sum(1 for kw in goal_kw if kw in pl))
        win_bonus = 4.0 if (d >= 0.5 and r > 0.0) else (-1.5 if (d >= 0.5 and r < 0.0) else 0.0)
        val = (
            win_bonus
            + 1.5 * r
            + 0.75 * g
            + 0.25 * (p_succ - 0.5)
            + kw_bonus
            + (0.15 if not noop else -0.40)
            - (0.45 if repeated_at_obs else 0.0)
        )
        # Reliability is applied exactly once, as the cumulative branch
        # discount in `_evaluate_candidates_multistep`; no extra additive
        # uncertainty penalty belongs here.
        return round(val, 4)

    def _evaluate_candidates_multistep(
        self,
        obs: str,
        obs_sig: str,
        candidates: List[str],
        available_actions: Optional[List[str]],
    ) -> List[Dict[str, Any]]:
        goal_kw = _goal_keywords(self._goal)
        tried_here = self._visited_actions_at_obs.get(obs_sig, set())
        recent_obs_sigs = {
            " ".join((past_o or "").strip().lower().split())[:240]
            for past_o, _ in self._history[-5:]
        }
        results: List[Dict[str, Any]] = []

        for act in candidates:
            pre_ok = True
            pre_reason = ""
            if hasattr(self.world_model, "check_precondition"):
                try:
                    pre_ok, pre_reason = self.world_model.check_precondition(self._belief, act)
                except Exception:
                    pass

            pred_belief_1 = None
            try:
                self._stats["wm_sim_steps"] += 1
                b1 = pred_belief_1 = self.world_model.predict_belief(_safe_copy_belief(self._belief), act)
                o1 = str(self.world_model.readout_observation(b1, act) or "")
                sig1 = (
                    self.world_model.predict_signals(self._belief, act, b1)
                    if hasattr(self.world_model, "predict_signals")
                    else {}
                )
            except Exception:
                b1, o1, sig1 = self._belief, "(no prediction)", {"epistemic_uncertainty": 0.8}

            u1 = _clamp01(sig1.get("epistemic_uncertainty", 0.0))
            p_rel = _branch_reliability(sig1)
            p_succ = _clamp01(sig1.get("p_succ", 0.5), 0.5)
            p_valid = _clamp01(sig1.get("p_valid", 0.0 if not pre_ok else 0.8))

            o1_sig = " ".join((o1 or "").strip().lower().split())[:240]
            revisits_recent = bool(o1_sig) and (o1_sig in recent_obs_sigs) and not _is_noop_prediction(obs, o1)
            terminal_1 = _signals_terminal(sig1)

            # Apply the single cumulative-reliability discount to the root step
            # as well, so H=1 and H>1 candidates share one value scale. Hard
            # structural penalties stay outside the discount.
            cum_rel_1 = max(0.05, p_rel)
            v1 = round(cum_rel_1 * self._step_score(obs, o1, sig1, goal_kw, act in tried_here), 4)
            if revisits_recent:
                v1 -= 0.35
            if not pre_ok:
                v1 -= 0.65
            v1 = round(v1, 4)

            best_chain = [act]
            best_leaf_obs = o1
            best_leaf_rel = cum_rel_1
            best_total_val = v1
            # Best terminal leaf discovered at any depth. Terminals are not
            # expanded, so they leave `beam` at the next depth; this accumulator
            # keeps them eligible as the final leaf.
            terminal_best: Optional[Tuple[float, Any, str, List[str], float, bool]] = None

            # State-deduplicated zero-LLM multi-step lookahead beam for horizon H > 1.
            # `visited_beam_sigs` is scoped to this root action (per-root dedup), so
            # two different root actions may still reach the same simulated state.
            # Terminal nodes are kept as leaves and are never expanded further.
            if (
                self.planning_horizon > 1
                and pre_ok
                and not terminal_1
                and not _is_noop_prediction(obs, o1)
                and cum_rel_1 >= 0.25
            ):
                beam: List[Tuple[float, Any, str, List[str], float, bool]] = [
                    (v1, b1, o1, [act], cum_rel_1, terminal_1)
                ]
                visited_beam_sigs = {obs_sig, o1_sig}
                eff_beam = max(self.beam_width, 8)
                self._max_eff_beam_used = max(self._max_eff_beam_used, int(eff_beam))
                env_low = self.env_name.strip().lower()
                for depth in range(2, self.planning_horizon + 1):
                    next_beam: List[Tuple[float, Any, str, List[str], float, bool]] = []
                    discount = self.gamma ** (depth - 1)
                    for cum_v, cur_b, cur_o, chain, prev_rel, cur_terminal in beam:
                        if cur_terminal:
                            continue
                        if available_actions and env_low not in {"alfworld", "webshop"}:
                            raw_succ = list(available_actions[:14])
                        else:
                            raw_succ = _instantiate_belief_actions(cur_b, self.env_name) or list(
                                (available_actions or candidates)[:8]
                            )
                        succ_acts = [a for a in raw_succ if not _is_inverse_action(chain[-1], a) and a.lower() not in {"idle", "noop"}]
                        if not succ_acts:
                            succ_acts = list(raw_succ[:4])
                        for sa in succ_acts[: eff_beam]:
                            if hasattr(self.world_model, "check_precondition"):
                                try:
                                    ok_sa, _ = self.world_model.check_precondition(cur_b, sa)
                                    if not ok_sa:
                                        continue
                                except Exception:
                                    pass
                            try:
                                self._stats["wm_sim_steps"] += 1
                                nb = self.world_model.predict_belief(_safe_copy_belief(cur_b), sa)
                                no = str(self.world_model.readout_observation(nb, sa) or "")
                                nsig = (
                                    self.world_model.predict_signals(cur_b, sa, nb)
                                    if hasattr(self.world_model, "predict_signals")
                                    else {}
                                )
                            except Exception:
                                continue
                            if _is_noop_prediction(cur_o, no):
                                continue
                            no_sig = " ".join((no or "").strip().lower().split())[:240]
                            child_terminal = _signals_terminal(nsig)
                            if no_sig in visited_beam_sigs and not child_terminal:
                                continue
                            visited_beam_sigs.add(no_sig)
                            step_rel = _branch_reliability(nsig)
                            next_cum_rel = prev_rel * step_rel
                            sv = self._step_score(cur_o, no, nsig, goal_kw, False)
                            nv = round(cum_v + discount * next_cum_rel * sv, 4)
                            if next_cum_rel >= 0.15 or child_terminal:
                                next_beam.append((nv, nb, no, chain + [sa], next_cum_rel, child_terminal))
                    if not next_beam:
                        # No legal, non-duplicate successor at this depth: the
                        # current leaf is a modelled dead end, so retain the
                        # best value/leaf found so far (root or earlier depth).
                        break
                    next_beam.sort(key=lambda item: item[0], reverse=True)
                    for item in next_beam:
                        if item[5] and (terminal_best is None or item[0] > terminal_best[0]):
                            terminal_best = item
                    depth_best = next_beam[0]
                    chosen = depth_best
                    if terminal_best is not None and terminal_best[0] >= chosen[0]:
                        chosen = terminal_best
                    # A successful expansion replaces the optimistic one-step
                    # root estimate even when the best continuation is negative.
                    # A better terminal leaf found at an earlier depth survives
                    # later expansions via `terminal_best`.
                    best_total_val, _, best_leaf_obs, best_chain, best_leaf_rel, _ = chosen
                    beam = next_beam[:eff_beam]

            results.append(
                {
                    "action": act,
                    "_pred_belief_1": pred_belief_1,
                    "pred_obs_1": o1 or "(no prediction)",
                    "leaf_obs": best_leaf_obs or o1 or "(no prediction)",
                    "leaf_cum_rel": round(best_leaf_rel, 3),
                    "best_chain": best_chain,
                    "rollout_value": round(best_total_val, 4),
                    "p_rel": round(p_rel, 3),
                    "p_succ": round(p_succ, 3),
                    "p_valid": round(p_valid, 3),
                    "epistemic_uncertainty": round(u1, 3),
                    "precondition_ok": pre_ok,
                    "precondition_reason": pre_reason,
                    "is_noop": _is_noop_prediction(obs, o1),
                    "repeated_here": act in tried_here,
                    "revisits_recent": revisits_recent,
                }
            )
        return results

    def _select_pure_wm(self, evaluated: List[Dict[str, Any]]) -> str:
        """Zero-LLM selector-isolation controller: picks highest rollout-value candidate.

        Precondition validity is the only hard gate; otherwise the primary
        ranking is `rollout_value` (which already carries the cumulative
        reliability discount), with anti-loop/no-op flags only as tie-breaks.
        """
        ranked = sorted(
            evaluated,
            key=lambda item: (
                1 if item["precondition_ok"] else 0,
                item["rollout_value"],
                1 if not item.get("is_noop") else 0,
                1 if not item.get("repeated_here") else 0,
                1 if not item.get("revisits_recent") else 0,
                item.get("leaf_cum_rel", 0.0),
                item.get("p_valid", 0.0),
                item.get("p_succ", 0.5),
            ),
            reverse=True,
        )
        return ranked[0]["action"]

    def _select_without_predictions(
        self,
        obs: str,
        default_action: str,
        candidates: List[str],
        *,
        available_actions: Optional[List[str]] = None,
    ) -> str:
        """LLM selector over the common candidate pool with zero WM content.

        This is the E4 ``no_prediction`` arm: the prompt contains exactly the
        same actions as the predictive prompt's action list, but no rollout
        values, simulated observations, reliability, or validity estimates.
        """
        history_text = "\n".join(
            f"[{i+1}] Obs: {o[:160]} -> Act: {a}"
            for i, (o, a) in enumerate(self._history[-3:])
        )
        prompt = _USER_NO_PRED_SELECT.format(
            env=self.env_name,
            goal=self._goal,
            history=history_text or "(none)",
            obs=obs[:1600],
            default_action=default_action or "(none)",
            candidates="\n".join(f"  [{i+1}] {a}" for i, a in enumerate(candidates)),
        )
        try:
            self._stats["selector_llm_calls"] += 1
            raw = self._chat(self._system_prompt(), prompt, temperature=0.15)
            chosen = self._match_candidate(_extract_action(raw), candidates)
            if not chosen:
                chosen = default_action if default_action in candidates else candidates[0]
        except Exception:
            self._stats["selector_fallbacks"] += 1
            self._last_action_fallback = True
            chosen = default_action if default_action in candidates else candidates[0]
        return chosen

    @staticmethod
    def _match_candidate(chosen_raw: str, cand_actions: List[str]) -> str:
        chosen_raw = str(chosen_raw or "").strip()
        if not chosen_raw:
            return ""
        if chosen_raw in cand_actions:
            return chosen_raw
        for ca in cand_actions:
            if chosen_raw.lower() == ca.lower():
                return ca
        for ca in cand_actions:
            if chosen_raw.lower() in ca.lower() or ca.lower() in chosen_raw.lower():
                return ca
        return ""

    def _select_with_llm(
        self,
        obs: str,
        default_action: str,
        evaluated: List[Dict[str, Any]],
        *,
        available_actions: Optional[List[str]] = None,
    ) -> str:
        lines: List[str] = []
        for i, e in enumerate(evaluated):
            chain_str = " -> ".join(e["best_chain"])
            leaf_note = ""
            if (
                len(e["best_chain"]) > 1
                and e["leaf_obs"] != e["pred_obs_1"]
                and float(e.get("leaf_cum_rel", 0.0)) >= 0.42
            ):
                leaf_note = f"\n       BEST {len(e['best_chain'])}-STEP CHAIN ({chain_str}) -> {e['leaf_obs'][:260]}"
            flags: List[str] = []
            if not e.get("precondition_ok", True):
                flags.append("PRECONDITION-FAILED")
            if e.get("is_noop"):
                flags.append("NO-OP")
            if e.get("repeated_here"):
                flags.append("ALREADY-TRIED-HERE")
            if e.get("revisits_recent"):
                flags.append("REVISITS-RECENT")
            if float(e.get("p_rel", 0.0)) < 0.5 or float(e.get("epistemic_uncertainty", 0.0)) >= 0.5:
                flags.append("LOW-RELIABILITY")
            flags_note = f"\n       FLAGS: {', '.join(flags)}" if flags else "\n       FLAGS: none"
            lines.append(
                f"  [{i+1}] ACTION: {e['action']}\n"
                f"       SIM: VALUE={float(e.get('rollout_value', 0.0)):+.3f} "
                f"P_REL={float(e.get('p_rel', 0.0)):.2f} "
                f"CUM_REL={float(e.get('leaf_cum_rel', 0.0)):.2f} "
                f"P_SUCC={float(e.get('p_succ', 0.5)):.2f} "
                f"P_VALID={float(e.get('p_valid', 0.0)):.2f} "
                f"UNC={float(e.get('epistemic_uncertainty', 0.0)):.2f}"
                f"\n       1-STEP OBS: {e['pred_obs_1'][:480]}{leaf_note}{flags_note}"
            )

        history_text = "\n".join(
            f"[{i+1}] Obs: {o[:160]} -> Act: {a}"
            for i, (o, a) in enumerate(self._history[-3:])
        )
        top_wm_action = self._select_pure_wm(evaluated)
        prompt = _USER_WM_SELECT_V2.format(
            env=self.env_name,
            goal=self._goal,
            history=history_text or "(none)",
            obs=obs[:1600],
            default_action=default_action or f"(none — top WM recommendation: {top_wm_action})",
            horizon=self.planning_horizon,
            candidates="\n".join(lines),
        )
        try:
            self._stats["selector_llm_calls"] += 1
            client = self.selector_llm if self.selector_mode == "alternate" else None
            if client is None:
                raw = self._chat(self._system_prompt(), prompt, temperature=0.15)
            else:
                raw = client.generate(
                    prompt,
                    system=self._system_prompt(),
                    temperature=0.15,
                    max_tokens=512,
                ) or ""
            chosen_raw = _extract_action(raw)
            cand_actions = [e["action"] for e in evaluated]
            chosen = self._match_candidate(chosen_raw, cand_actions)
            if not chosen:
                chosen = default_action or cand_actions[0]
        except Exception:
            self._stats["selector_fallbacks"] += 1
            self._last_action_fallback = True
            chosen = default_action or evaluated[0]["action"]

        return chosen


# ---------------------------------------------------------------------------
# Episode runner — works with both AgentGym HTTP clients and BALROG clients
# ---------------------------------------------------------------------------

def run_episode(
    agent: BaseAgent,
    client,
    task_idx: int,
    max_steps: int = 30,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run one episode against a live environment server or local gym adapter."""
    if hasattr(client, "configure_max_steps"):
        client.configure_max_steps(int(max_steps))
    client.reset(task_idx)
    obs = _observe(client)
    agent.env_instruction = _env_instruction(client)
    if hasattr(agent, "set_episode_context"):
        agent.set_episode_context(task_idx)
    agent.reset(obs)
    info_dict = getattr(client, "info", None)
    if isinstance(info_dict, dict) and info_dict.get("instruction_prompt"):
        agent._goal = _extract_goal(str(info_dict["instruction_prompt"]))

    total_reward = 0.0
    last_reward = 0.0
    max_step_reward = 0.0
    done = False
    steps = 0
    progression = 0.0
    action_mismatches: List[Dict[str, Any]] = []
    n_agent_fallbacks = 0
    env_error: Optional[str] = None
    env_error_step: Optional[int] = None
    fidelity_trace = [] if getattr(agent, "track_live_fidelity", False) else None

    while not done and steps < max_steps:
        avail = _get_available_actions(client)

        if verbose:
            print(f"  [step {steps+1}] obs: {obs[:120].replace(chr(10), ' ')}")

        action = agent.act(obs, available_actions=avail if avail else None)
        if getattr(agent, "_last_action_fallback", False):
            n_agent_fallbacks += 1

        if verbose:
            print(f"           act: {action}")

        try:
            step_out = client.step(action)
            obs = step_out.state
            reward = float(step_out.reward)
            done = bool(step_out.done)
            info = getattr(step_out, "info", None) or getattr(client, "info", None)
            if isinstance(info, dict) and isinstance(info.get("progression"), (int, float)):
                progression = max(progression, float(info["progression"]))
            executed = getattr(client, "last_executed_action", None)
            if executed is not None and executed != action:
                action_mismatches.append(
                    {"step": steps + 1, "proposed": action, "executed": executed}
                )
        except Exception as e:
            env_error = f"{type(e).__name__}: {e}"
            env_error_step = steps + 1
            if verbose:
                print(f"           [step error] {e}")
            break

        if fidelity_trace is not None:
            from patchworld.worldmodel_evaluator import score_live_prediction

            fidelity_trace.append(score_live_prediction(
                getattr(agent, "_chosen_prediction", None), str(obs or ""),
                env_name=agent.env_name,
                coerced=executed is not None and executed != action,
            ))

        last_reward = reward
        max_step_reward = max(max_step_reward, reward)
        total_reward += reward
        steps += 1

    # Strict per-environment native outcome contract:
    # - BALROG: `client.success()`
    # - WebShop: exact match `last_reward >= 1.0`, soft `last_reward > 0.0`
    # - BabyAI (AgentGym): `max_step_reward > 0.5` (step-discounted win score in (0.5, 1.0])
    # - SciWorld (AgentGym): `score` in [0, 100]; strict task completion `max_step_reward >= 100.0` (or `>= 1.0` if normalized), soft `max_step_reward > 0.0`
    # - ALFWorld / Maze / TextCraft / Wordle: `max_step_reward >= 1.0` or `total_reward >= 1.0`
    env_low = getattr(agent, "env_name", "").lower()
    success_threshold: Optional[float] = None
    partial_success_70: Optional[bool] = None
    if hasattr(client, "success") and callable(getattr(client, "success")):
        success = bool(client.success())
        soft_success = success or progression > 0.0
    elif env_low == "webshop":
        success = last_reward >= 1.0
        soft_success = last_reward > 0.0 or total_reward > 0.0
    elif env_low == "babyai":
        success = max_step_reward > 0.5 or last_reward > 0.5
        soft_success = max_step_reward > 0.0
    elif env_low == "sciworld":
        # ScienceWorld's native score is a cumulative value in [-100, 100].
        # Task completion is the native full-credit threshold (100 raw / 1.0
        # normalized). The 70-point endpoint is only partial credit and is
        # reported separately instead of being folded into `success`.
        score_scale = getattr(client, "score_scale", None)
        if score_scale is None:
            info_obj = getattr(client, "info", None)
            if isinstance(info_obj, dict):
                score_scale = info_obj.get("score_scale")
        try:
            score_scale = float(score_scale)
        except (TypeError, ValueError):
            score_scale = 100.0
        if not (score_scale > 0.0):
            score_scale = 100.0
        peak_score = max(0.0, float(max_step_reward)) / score_scale
        final_score = max(0.0, float(last_reward)) / score_scale
        total_reward = final_score
        progression = min(1.0, peak_score)
        success_threshold = 1.0
        success = peak_score >= success_threshold - 1e-9
        partial_success_70 = peak_score >= 0.7 - 1e-9
        soft_success = peak_score > 0.0
    else:
        success = max_step_reward >= 1.0 or total_reward >= 1.0
        soft_success = max_step_reward > 0.0 or total_reward > 0.0

    strict_success = bool(success)

    if verbose:
        mark = "SUCCESS" if success else "FAIL"
        print(f"  [{mark}] steps={steps} total_reward={total_reward:.3f} prog={progression:.3f}")

    env_cap = getattr(client, "cap_info", None)
    eff_cap = env_cap.get("effective") if isinstance(env_cap, dict) else None

    if env_error is not None:
        termination_reason = "env_error"
    elif success:
        termination_reason = "goal_reached"
    elif steps >= max_steps or (eff_cap is not None and steps >= int(eff_cap)):
        termination_reason = "step_cap"
    elif done:
        termination_reason = "env_done"
    else:
        termination_reason = "agent_stopped"

    world_model = getattr(agent, "world_model", None)

    return {
        "task_idx": task_idx,
        "agent": agent.name(),
        "controller": agent.name(),
        "method": getattr(agent, "method_name", None) or agent.name(),
        "world_model": type(world_model).__name__ if world_model is not None else None,
        "steps": steps,
        "max_steps": int(max_steps),
        "env_cap": env_cap,
        "total_reward": round(total_reward, 4),
        "last_reward": round(last_reward, 4),
        "progression": round(progression, 4),
        "success": bool(success),
        "strict_success": bool(strict_success),
        "soft_success": bool(soft_success),
        "success_threshold": success_threshold,
        "partial_success_70": None if partial_success_70 is None else bool(partial_success_70),
        "done": bool(done),
        "termination_reason": termination_reason,
        "env_error": env_error,
        "env_error_step": env_error_step,
        "n_agent_fallbacks": n_agent_fallbacks,
        "n_action_coercions": len(action_mismatches),
        "action_mismatches": action_mismatches,
        "search_budget": agent.search_budget() if hasattr(agent, "search_budget") else None,
        "agent_stats": agent.runtime_stats(),
        **({"live_fidelity_trace": fidelity_trace} if fidelity_trace is not None else {}),
        "selection_metrics": (
            agent.selection_metrics(success) if hasattr(agent, "selection_metrics") else None
        ),
    }
