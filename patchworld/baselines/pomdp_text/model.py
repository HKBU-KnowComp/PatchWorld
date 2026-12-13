"""Text-only reimplementation of POMDP Coder (Curtis et al., 2025).

**Clean-room implementation note.**  ``aidan-curtis/pomdp_coder`` declares no
license, so no source from it is downloaded, vendored or redistributed here.
Everything below is written from the published algorithm description
(arXiv:2505.02216, in particular Algorithm 1, Algorithm 2 and the belief-space
planner in Appendix C) and adapted to the *text-only* AgentGym-style
observations used by PatchWorld.

What is reimplemented
---------------------
POMDP Coder expresses a POMDP's initial-state / transition / observation /
reward functions as short probabilistic programs, induces them with an LLM,
evaluates candidate programs by empirical *coverage*, repairs them, and then
runs a particle filter plus a belief-space planner.  This module keeps the
core, text-relevant pieces:

* ``parse_observation``  – a deterministic text **codec** from raw observation
  text to structured evidence (position, inventory, ...).  AgentGym exposes
  text directly, so the codec replaces POMDP Coder's ``Observation`` dataclass.
* ``predict_belief``     – the induced probabilistic transition model
  ``T(s' | s, a)`` applied to every particle (exact belief expansion over the
  supported next states, then pruning to ``max_particles``).
* ``correct_belief``     – reweighting by the induced observation model
  ``Z(o | s, a)`` (a text-likelihood; exact match dominates) followed by a
  resample.  When the text codec can fully explain ``o`` the evidence particle
  is injected so the filter never loses track of the true state.
* ``readout_observation``– renders the MAP particle through the induced
  observation model (the analogue of ``h(b')`` in the paper).
* ``plan_action``        – a one-step greedy planner (the paper's full
  belief-space A* is out of scope for the offline RQ1 evaluation).

The belief is a **list of weighted text-states (particles)**::

    [{"state": {<structured state dict>}, "weight": float, "action": str}, ...]

Every public method is defensive: a malformed LLM program, a missing field or
a hostile input must never raise out of this class.  The evaluator treats a
raised exception as a coverage failure, so returning something safe is the
correct behaviour.
"""

from __future__ import annotations

import copy
import math
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from patchworld.worldmodel_base import BaseWorldModel

__all__ = [
    "PomdpCoderTextWorldModel",
    "parse_maze_observation",
    "render_maze_state",
    "parse_textcraft_observation",
    "render_textcraft_state",
    "token_f1",
    "coerce_distribution",
    "coerce_text_distribution",
]

_MAZE_DIRECTIONS: Tuple[str, ...] = ("up", "down", "left", "right")

_MAZE_ACTION_DELTA: Dict[str, Tuple[int, int]] = {
    # matches the environment convention in the released maze data:
    # right -> +y, down -> +x, up -> -x, left -> -y
    "move right": (0, 1),
    "right": (0, 1),
    "move down": (1, 0),
    "down": (1, 0),
    "move up": (-1, 0),
    "up": (-1, 0),
    "move left": (0, -1),
    "left": (0, -1),
}


# ---------------------------------------------------------------------------
# small text utilities
# ---------------------------------------------------------------------------
def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def token_f1(predicted: str, actual: str) -> float:
    """Unigram token-overlap F1 (same definition as the harness metric)."""
    pred_tokens = set(_norm(predicted).split())
    actual_tokens = set(_norm(actual).split())
    if not pred_tokens or not actual_tokens:
        return 0.0
    common = pred_tokens & actual_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(actual_tokens)
    return 2 * precision * recall / (precision + recall)


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Maze text codec
# ---------------------------------------------------------------------------
_MAZE_GOAL_RE = re.compile(r"The goal is at position\s+(-?\d+)\s*,\s*(-?\d+)")
_MAZE_POS_RE = re.compile(r"Your current position is at position\s+(-?\d+)\s*,\s*(-?\d+)")
_MAZE_WALL_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("above you", "up"),
    ("below you", "down"),
    ("to your left", "left"),
    ("to your right", "right"),
)


def _walls_in_maze_tail(tail: str) -> Tuple[str, ...]:
    walls: List[str] = []
    low = tail.lower()
    for phrase, direction in _MAZE_WALL_ALIASES:
        if phrase in low and direction not in walls:
            walls.append(direction)
    return tuple(d for d in _MAZE_DIRECTIONS if d in walls)


def parse_maze_observation(obs_text: str) -> Optional[Dict[str, Any]]:
    """Parse a maze observation into canonical state fields.

    Uses the **last** goal/position mention: the released maze trajectories
    prepend a long few-shot preamble whose last line is the true current
    state, while ordinary observations contain exactly one mention.
    """
    text = "" if obs_text is None else str(obs_text)
    if not text.strip():
        return None
    if text.strip().lower() == "success":
        return {"status": "success", "obs_text": "Success", "raw_text": text}

    goals = list(_MAZE_GOAL_RE.finditer(text))
    positions = list(_MAZE_POS_RE.finditer(text))
    if not goals or not positions:
        return None
    gm = goals[-1]
    pm = positions[-1]
    tail = text[pm.end():].split("\n", 1)[0]
    state: Dict[str, Any] = {
        "goal_x": int(gm.group(1)),
        "goal_y": int(gm.group(2)),
        "agent_x": int(pm.group(1)),
        "agent_y": int(pm.group(2)),
        "local_walls": list(_walls_in_maze_tail(tail)),
        "status": "",
        "raw_text": text,
    }
    if (state["agent_x"], state["agent_y"]) == (state["goal_x"], state["goal_y"]):
        state["status"] = "success"
    return state


def _canonical_direction(value: Any) -> Optional[str]:
    if value is None:
        return None
    token = str(value).strip().lower()
    if token in _MAZE_DIRECTIONS:
        return token
    aliases = {
        "above you": "up",
        "below you": "down",
        "to your left": "left",
        "to your right": "right",
    }
    for phrase, direction in aliases.items():
        if phrase in token:
            return direction
    return None


def render_maze_state(state: Dict[str, Any]) -> str:
    """Deterministically render a maze state back into observation text."""
    if not isinstance(state, dict):
        return ""
    if str(state.get("status", "")).strip().lower() == "success":
        return "Success"
    if "raw_text" in state and len(state) <= 2:
        return str(state.get("raw_text", ""))
    ax = _as_int(state.get("agent_x"))
    ay = _as_int(state.get("agent_y"))
    gx = _as_int(state.get("goal_x"))
    gy = _as_int(state.get("goal_y"))
    if None in (ax, ay, gx, gy):
        return str(state.get("raw_text", "") or state.get("obs_text", "") or "")
    base = (
        f"The goal is at position {gx}, {gy}. "
        f"Your current position is at position {ax}, {ay}."
    )
    canonical = {
        d
        for d in (_canonical_direction(w) for w in state.get("local_walls", []) or [])
        if d is not None
    }
    walls = tuple(d for d in _MAZE_DIRECTIONS if d in canonical)
    if not walls:
        return base
    wall_text = {
        "up": "above you",
        "down": "below you",
        "left": "to your left",
        "right": "to your right",
    }
    rendered = [wall_text[d] for d in walls]
    if len(rendered) == 1:
        return f"{base} There is a wall {rendered[0]}."
    return f"{base} There are walls {', '.join(rendered)}."


def _fallback_maze_transition(state: Dict[str, Any], action: str) -> List[Tuple[Dict[str, Any], float]]:
    """Reference transition (identity-under-no-model) used only if LLM code fails."""
    nxt = _copy_state(state)
    if not isinstance(nxt, dict):
        return [(nxt, 1.0)]
    if str(nxt.get("status", "")).strip().lower() == "success":
        return [(nxt, 1.0)]
    delta = _MAZE_ACTION_DELTA.get(_norm(action))
    ax, ay = _as_int(nxt.get("agent_x")), _as_int(nxt.get("agent_y"))
    walls = {str(w) for w in nxt.get("local_walls", []) or []}
    direction = {
        (0, 1): "right",
        (1, 0): "down",
        (-1, 0): "up",
        (0, -1): "left",
    }.get(delta)
    if ax is not None and ay is not None and delta is not None and direction not in walls:
        ax += delta[0]
        ay += delta[1]
        nxt["agent_x"], nxt["agent_y"] = ax, ay
    gx, gy = _as_int(nxt.get("goal_x")), _as_int(nxt.get("goal_y"))
    if ax is not None and ay is not None and gx is not None and gy is not None and (ax, ay) == (gx, gy):
        nxt["status"] = "success"
    # local walls are not predictable from the state alone; keep the previous ones
    nxt.pop("raw_text", None)
    return [(nxt, 1.0)]


# ---------------------------------------------------------------------------
# Textcraft text codec
# ---------------------------------------------------------------------------
_TC_INVENTORY_RE = re.compile(r"\[([^\]]+)\]\s*\((\d+)\)")
_TC_GOT_RE = re.compile(r"Got\s+(\d+)\s+(.+)")
_TC_CRAFTED_RE = re.compile(r"Crafted\s+(\d+)\s+minecraft:(\S+)")
_TC_NOT_ENOUGH_RE = re.compile(r"Could not find enough items to craft\s+(?:minecraft:)?(\S+)")
_TC_NOT_FOUND_RE = re.compile(r"Could not find\s+(.+)")
_TC_GOAL_RE = re.compile(r"Goal:\s*craft\s+(.+)", re.IGNORECASE)
_TC_CRAFTCMD_RE = re.compile(r"^craft\s+\d+\s+.+$", re.MULTILINE)


def parse_textcraft_observation(obs_text: str) -> Dict[str, Any]:
    text = "" if obs_text is None else str(obs_text)
    state: Dict[str, Any] = {
        "inventory": {},
        "goal_item": "",
        "last_action_outcome": "",
        "last_item": "",
        "last_quantity": 0,
        "crafting_recipes": [],
        "last_message": text.split("\n", 1)[0].strip(),
        "raw_text": text,
    }
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("Inventory:"):
            inv: Dict[str, int] = {}
            if "not carrying anything" not in line:
                for item, count in _TC_INVENTORY_RE.findall(line):
                    inv[item.strip().lower()] = int(count)
            state["inventory"] = inv
            state["last_action_outcome"] = "inventory"
        elif line.startswith("Got "):
            m = _TC_GOT_RE.match(line)
            if m:
                state["last_action_outcome"] = "got"
                state["last_quantity"] = int(m.group(1))
                state["last_item"] = m.group(2).strip()
        elif line.startswith("Crafted "):
            m = _TC_CRAFTED_RE.match(line)
            if m:
                state["last_action_outcome"] = "crafted"
                state["last_quantity"] = int(m.group(1))
                state["last_item"] = m.group(2).strip()
        elif "Could not find enough items" in line:
            m = _TC_NOT_ENOUGH_RE.search(line)
            state["last_action_outcome"] = "not_enough_items"
            if m:
                state["last_item"] = m.group(1).strip()
        elif "Could not find a valid recipe" in line:
            state["last_action_outcome"] = "invalid_recipe"
        elif line.startswith("Could not find"):
            m = _TC_NOT_FOUND_RE.match(line)
            state["last_action_outcome"] = "not_found"
            if m:
                state["last_item"] = m.group(1).strip()
        elif line.startswith("Goal:"):
            gm = _TC_GOAL_RE.search(line)
            if gm:
                state["goal_item"] = gm.group(1).strip().rstrip(".").strip().lower()
    state["crafting_recipes"] = _TC_CRAFTCMD_RE.findall(text)
    return state


def _render_inventory(inventory: Any) -> str:
    if not isinstance(inventory, dict):
        return "Inventory: You are not carrying anything."
    items = [
        f"[{item}] ({int(count)})"
        for item, count in sorted(inventory.items())
        if _as_int(count) is not None and int(count) > 0
    ]
    if not items:
        return "Inventory: You are not carrying anything."
    return "Inventory: " + " ".join(items) + " "


def render_textcraft_state(state: Dict[str, Any]) -> str:
    if not isinstance(state, dict):
        return ""
    outcome = str(state.get("last_action_outcome", "") or "").strip().lower()
    item = str(state.get("last_item", "") or "").strip()
    qty = _as_int(state.get("last_quantity")) or 0
    if outcome == "got" and item:
        return f"Got {qty or 1} {item}"
    if outcome == "crafted" and item:
        return f"Crafted {qty or 1} minecraft:{item}"
    if outcome == "not_enough_items":
        return f"Could not find enough items to craft minecraft:{item}" if item else "Could not find enough items to craft item"
    if outcome == "not_found":
        return f"Could not find {item}" if item else "Could not find item"
    if outcome == "invalid_recipe":
        return "Could not find a valid recipe"
    if outcome == "inventory":
        return _render_inventory(state.get("inventory", {}))
    msg = str(state.get("last_message", "") or "").strip()
    raw = str(state.get("raw_text", "") or "").strip()
    if raw:
        return raw
    if msg:
        return msg
    return _render_inventory(state.get("inventory", {}))


def _get_action_item(action: str) -> Tuple[str, int]:
    m = re.match(r"get\s+(\d+)\s+(.+)", str(action or "").strip(), re.IGNORECASE)
    if m:
        return m.group(2).strip().lower(), int(m.group(1))
    return "", 0


def _craft_action_item(action: str) -> Tuple[str, int, Dict[str, int]]:
    m = re.match(
        r"craft\s+(\d+)\s+(.+?)\s+using\s+(.+)",
        str(action or "").strip(),
        re.IGNORECASE,
    )
    if not m:
        return "", 0, {}
    qty = int(m.group(1))
    item = m.group(2).strip().lower()
    ingredients: Dict[str, int] = {}
    for part in m.group(3).split(","):
        im = re.match(r"\s*(\d+)\s+(.+)", part.strip())
        if im:
            ingredients[im.group(2).strip().lower()] = int(im.group(1))
    return item, qty, ingredients


def _fallback_textcraft_transition(
    state: Dict[str, Any], action: str
) -> List[Tuple[Dict[str, Any], float]]:
    nxt = _copy_state(state)
    if not isinstance(nxt, dict):
        return [(nxt, 1.0)]
    inventory = dict(nxt.get("inventory", {}) or {})
    action = str(action or "").strip()
    low = action.lower()
    if low.startswith("get "):
        item, qty = _get_action_item(action)
        inventory[item] = inventory.get(item, 0) + qty
        nxt.update(
            inventory=inventory,
            last_action_outcome="got",
            last_item=item,
            last_quantity=qty,
        )
    elif low.startswith("craft "):
        item, qty, ingredients = _craft_action_item(action)
        can = all(inventory.get(k, 0) >= v for k, v in ingredients.items())
        if can:
            for k, v in ingredients.items():
                inventory[k] = inventory.get(k, 0) - v
            inventory[item] = inventory.get(item, 0) + qty
            nxt.update(
                inventory=inventory,
                last_action_outcome="crafted",
                last_item=item,
                last_quantity=qty,
            )
        else:
            nxt.update(last_action_outcome="not_enough_items", last_item=item, last_quantity=qty)
    elif low in {"inventory", "i"}:
        nxt["last_action_outcome"] = "inventory"
    nxt.pop("raw_text", None)
    return [(nxt, 1.0)]


# ---------------------------------------------------------------------------
# generic state helpers
# ---------------------------------------------------------------------------
def _copy_state(state: Any) -> Any:
    try:
        return copy.deepcopy(state)
    except Exception:
        return dict(state) if isinstance(state, dict) else state


def coerce_distribution(value: Any) -> List[Tuple[Any, float]]:
    """Coerce an LLM transition-model return value into ``[(state, prob)]``."""
    if value is None:
        return []
    if isinstance(value, dict) and "state" in value and len(value) <= 2:
        return [(value["state"], 1.0)]
    if isinstance(value, dict):
        # Either a single state dict or {repr: prob}; prefer a single state.
        return [(value, 1.0)]
    if isinstance(value, (list, tuple)):
        out: List[Tuple[Any, float]] = []
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                out.append((item[0], _as_float(item[1], 1.0)))
            elif isinstance(item, dict) and "state" in item:
                out.append((item["state"], _as_float(item.get("prob", item.get("probability", 1.0)), 1.0)))
        if out:
            total = sum(max(0.0, p) for _s, p in out) or 1.0
            return [(s, max(1e-9, p) / total) for s, p in out]
    return []


def coerce_text_distribution(value: Any) -> List[Tuple[str, float]]:
    """Coerce an LLM observation-model return value into ``[(text, prob)]``."""
    if value is None:
        return []
    if isinstance(value, str):
        return [(value, 1.0)]
    if isinstance(value, (list, tuple)):
        out: List[Tuple[str, float]] = []
        for item in value:
            if isinstance(item, str):
                out.append((item, 1.0))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                out.append((str(item[0]), _as_float(item[1], 1.0)))
            elif isinstance(item, dict) and "text" in item:
                out.append((str(item["text"]), _as_float(item.get("prob", item.get("probability", 1.0)), 1.0)))
        if out:
            total = sum(max(0.0, p) for _t, p in out) or 1.0
            return [(t, max(1e-9, p) / total) for t, p in out]
    return []


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class PomdpCoderTextWorldModel(BaseWorldModel):
    """Text-only POMDP Coder: LLM-induced T/Z + particle belief filter.

    Parameters
    ----------
    env:
        Environment label (``"maze"`` / ``"textcraft"``); selects the text
        codec and the reference (fallback) dynamics.
    transition_fn:
        LLM-induced ``transition_func(state, action) -> [(next_state, prob)]``.
    observation_fn:
        LLM-induced ``observation_func(state, action) -> [(obs_text, prob)]``.
    init_fn:
        Optional LLM-induced ``initial_func() -> [(state, prob)]``.
    action_forms:
        Action templates learned from the train split.
    max_particles:
        Cap on the particle count after each update.
    seed:
        RNG seed for any stochastic resampling.
    induced_source:
        The raw LLM program text (kept for transparency / auditing).
    metadata:
        Free-form induction metadata (coverage, LLM usage, ...).
    """

    def __init__(
        self,
        env: str = "",
        *,
        transition_fn: Optional[Callable[..., Any]] = None,
        observation_fn: Optional[Callable[..., Any]] = None,
        init_fn: Optional[Callable[..., Any]] = None,
        action_forms: Optional[Dict[str, List[str]]] = None,
        max_particles: int = 12,
        seed: int = 0,
        induced_source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.env = (env or "").strip().lower()
        self.transition_fn = transition_fn
        self.observation_fn = observation_fn
        self.init_fn = init_fn
        self.action_forms = dict(action_forms or {})
        self.max_particles = max(1, int(max_particles or 12))
        self.seed = int(seed or 0)
        self.induced_source = induced_source or ""
        self.metadata = dict(metadata or {})
        self._rng = random.Random(self.seed)
        self._last_action = ""

    # -- introspection -----------------------------------------------------
    @property
    def is_llm_induced(self) -> bool:
        return self.transition_fn is not None or self.observation_fn is not None

    # -- text codec --------------------------------------------------------
    def parse_observation(self, obs_text: str) -> Dict[str, Any]:
        """Extract structured evidence from observation text (never raises)."""
        try:
            text = "" if obs_text is None else str(obs_text)
            if self.env == "maze":
                parsed = parse_maze_observation(text)
                if parsed is not None:
                    return parsed
            elif self.env == "textcraft":
                return parse_textcraft_observation(text)
            else:
                generic = None
                for name in ("maze", "textcraft"):
                    if name == "maze":
                        generic = parse_maze_observation(text)
                    if generic is not None:
                        return generic
            return {"raw_text": text}
        except Exception:
            return {"raw_text": "" if obs_text is None else str(obs_text)}

    def _state_from_parse(self, parsed: Dict[str, Any]) -> Dict[str, Any]:
        state = _copy_state(parsed)
        if not isinstance(state, dict):
            state = {"raw_text": str(parsed)}
        state.pop("obs_text", None)
        return state

    def _render_state(self, state: Any, action: str = "") -> str:
        """Induced observation model Z(o|s,a), with a deterministic fallback."""
        if self.observation_fn is not None:
            try:
                out = self.observation_fn(_copy_state(state), action)
                dist = coerce_text_distribution(out)
                if dist:
                    return max(dist, key=lambda item: item[1])[0]
            except Exception:
                pass
        return self._fallback_render(state, action)

    def _fallback_render(self, state: Any, action: str = "") -> str:
        if not isinstance(state, dict):
            return str(state or "")
        try:
            if self.env == "maze":
                return render_maze_state(state)
            if self.env == "textcraft":
                return render_textcraft_state(state)
            return render_maze_state(state) or str(state.get("raw_text", ""))
        except Exception:
            return str(state.get("raw_text", "") or "")

    # -- ensemble helpers --------------------------------------------------
    @staticmethod
    def _as_particles(belief: Any) -> List[Dict[str, Any]]:
        particles: List[Dict[str, Any]] = []
        raw = belief
        if isinstance(belief, dict) and "particles" in belief:
            raw = belief.get("particles")
        if not isinstance(raw, (list, tuple)):
            return particles
        for item in raw:
            if isinstance(item, dict) and "state" in item:
                particles.append(
                    {
                        "state": item.get("state"),
                        "weight": max(1e-9, _as_float(item.get("weight"), 1.0)),
                        "action": str(item.get("action", "") or ""),
                    }
                )
        return particles

    def _normalize(self, particles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        total = sum(max(1e-12, p["weight"]) for p in particles)
        for p in particles:
            p["weight"] = max(1e-12, p["weight"]) / total
        return particles

    def _prune(self, particles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        particles = sorted(particles, key=lambda p: p["weight"], reverse=True)
        return particles[: self.max_particles]

    # -- 7-method interface ------------------------------------------------
    def init_belief(self) -> List[Dict[str, Any]]:
        """Empty particle belief (POMDP Coder's ``b <- N samples from theta_init``)."""
        try:
            if self.init_fn is not None:
                dist = coerce_distribution(self.init_fn())
                if dist:
                    particles = [{"state": s, "weight": p, "action": ""} for s, p in dist]
                    return self._prune(self._normalize(particles))
        except Exception:
            pass
        return []

    def init_belief_from_observation(self, obs_text: str) -> List[Dict[str, Any]]:
        try:
            return self.correct_belief(self.init_belief(), obs_text)
        except Exception:
            return [{"state": {"raw_text": "" if obs_text is None else str(obs_text)}, "weight": 1.0, "action": ""}]

    def extract_valid_action_forms(self) -> Dict[str, List[str]]:
        try:
            if self.action_forms:
                return {k: list(v) for k, v in self.action_forms.items()}
            if self.env == "maze":
                return {"move": ["move up", "move down", "move left", "move right"]}
            return {}
        except Exception:
            return {}

    def _transition(self, state: Any, action: str) -> List[Tuple[Any, float]]:
        if self.transition_fn is not None:
            try:
                out = self.transition_fn(_copy_state(state), action)
                dist = coerce_distribution(out)
                if dist:
                    return dist
            except Exception:
                pass
        return self._fallback_transition(state, action)

    def _fallback_transition(self, state: Any, action: str) -> List[Tuple[Any, float]]:
        try:
            if self.env == "textcraft":
                return _fallback_textcraft_transition(state, action)
            return _fallback_maze_transition(state, action)
        except Exception:
            return [(_copy_state(state), 1.0)]

    def predict_belief(self, belief: Any, action: str) -> List[Dict[str, Any]]:
        """Prior belief ``b' = sum_s b(s) T(s'|s,a)`` (exact expansion + prune)."""
        try:
            action = "" if action is None else str(action)
            particles = self._as_particles(belief)
            if not particles:
                # no belief yet: carry a raw-text placeholder forward
                return [{"state": {"raw_text": ""}, "weight": 1.0, "action": action}]
            expanded: List[Dict[str, Any]] = []
            for particle in particles:
                for next_state, prob in self._transition(particle["state"], action):
                    expanded.append(
                        {
                            "state": next_state,
                            "weight": particle["weight"] * max(1e-9, prob),
                            "action": action,
                        }
                    )
            if not expanded:
                expanded = [
                    {"state": p["state"], "weight": p["weight"], "action": action}
                    for p in particles
                ]
            self._last_action = action
            return self._prune(self._normalize(expanded))
        except Exception:
            return belief if isinstance(belief, list) else []

    def _obs_likelihood(self, state: Any, action: str, obs_text: str) -> float:
        predicted = self._render_state(state, action)
        if _norm(predicted) == _norm(obs_text):
            return 3.0
        return 0.05 + token_f1(predicted, obs_text)

    def correct_belief(self, belief_prior: Any, obs_text: str) -> List[Dict[str, Any]]:
        """Reweight particles by ``Z(o|s,a)`` and inject the evidence particle."""
        try:
            text = "" if obs_text is None else str(obs_text)
            particles = self._as_particles(belief_prior)
            action = particles[0]["action"] if particles else ""
            parsed = self.parse_observation(text)
            target = self._state_from_parse(parsed)
            if not particles:
                return self._normalize([{"state": target, "weight": 1.0, "action": action}])
            reweighted: List[Dict[str, Any]] = []
            for particle in particles:
                weight = particle["weight"] * self._obs_likelihood(particle["state"], action, text)
                reweighted.append(
                    {"state": particle["state"], "weight": max(1e-9, weight), "action": action}
                )
            # Sensor reset: the text codec can read the evidence exactly, so keep
            # a copy of the decoded state in the support (POMDP Coder resamples
            # from the proposal when no particle explains the observation).
            top = max(reweighted, key=lambda p: p["weight"])["weight"]
            reweighted.append({"state": target, "weight": max(top, 1e-9) * 1.05, "action": action})
            return self._prune(self._normalize(reweighted))
        except Exception:
            return belief_prior if isinstance(belief_prior, list) else []

    def readout_observation(self, belief: Any, action: str = "") -> str:
        """Render the MAP particle through the observation model: ``h(b')``."""
        try:
            particles = self._as_particles(belief)
            if not particles:
                return ""
            top = max(particles, key=lambda p: p["weight"])
            used_action = action or top.get("action", "")
            return self._render_state(top["state"], used_action) or ""
        except Exception:
            return ""

    # -- planning (included for algorithmic completeness) ------------------
    def plan_action(self, belief: Any, actions: Optional[Sequence[str]] = None) -> str:
        """One-step greedy planner over the learned T/Z (paper Appendix C, lite).

        The offline RQ1 evaluation never calls this; it is provided so the
        baseline exposes the paper's planning loop.  Falls back to the first
        known action when no heuristic applies.
        """
        try:
            candidates = list(actions or [])
            if not candidates:
                for forms in self.extract_valid_action_forms().values():
                    candidates.extend(forms)
            if not candidates:
                candidates = list(_MAZE_ACTION_DELTA.keys())
            particles = self._as_particles(belief)
            if not particles:
                return candidates[0]
            best_action, best_score = candidates[0], float("-inf")
            for action in candidates:
                prior = self.predict_belief(particles, action)
                score = sum(
                    p["weight"] * self._progress(p["state"], action) for p in prior
                )
                if score > best_score:
                    best_action, best_score = action, score
            return best_action
        except Exception:
            return ""

    def _progress(self, state: Any, action: str) -> float:
        """Generic progress heuristic: closer to goal (maze) / goal in inventory."""
        try:
            if not isinstance(state, dict):
                return 0.0
            if self.env == "maze":
                ax, ay = _as_int(state.get("agent_x")), _as_int(state.get("agent_y"))
                gx, gy = _as_int(state.get("goal_x")), _as_int(state.get("goal_y"))
                if None in (ax, ay, gx, gy):
                    return 0.0
                if str(state.get("status", "")).lower() == "success":
                    return 100.0
                return -float(abs(ax - gx) + abs(ay - gy))
            if self.env == "textcraft":
                goal_item = str(state.get("goal_item", "") or "").lower()
                inventory = state.get("inventory", {}) or {}
                if goal_item and goal_item in inventory:
                    return 100.0
                return float(sum(int(v) for v in inventory.values() if _as_int(v)))
            return 0.0
        except Exception:
            return 0.0

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "env": self.env,
            "max_particles": self.max_particles,
            "seed": self.seed,
            "is_llm_induced": self.is_llm_induced,
            "action_forms": self.action_forms,
            "metadata": self.metadata,
        }
