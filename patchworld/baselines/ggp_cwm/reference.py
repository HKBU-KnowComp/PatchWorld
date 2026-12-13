"""Reference (deterministic) CWM helper modules for the text adaptation.

These strings are *hand-written from the paper's helper decomposition* (Sec.
4.1-4.3).  They serve two purposes:

1. An offline, dependency-free fallback so the pipeline and tests never depend
   on a live LLM.
2. The unit-test target for the transition-accuracy validator used by the LLM
   inductor (:mod:`patchworld.baselines.ggp_cwm.induce`).

They are NOT GGP-CWM source code (none exists); they are an internal
reimplementation of the paper's OpenSpiel-style API adapted to text.
"""

from __future__ import annotations

from typing import Dict

from patchworld.baselines.ggp_cwm.model import (
    GgpCwmHelpers,
    load_helpers_from_source,
)

MAZE_REFERENCE_SOURCE = r'''
# Reference text CWM for the LMRlGym "maze" environment.
# Decomposition: transition (apply_action), legal actions, termination,
# rewards, observation function (decoder), hidden-history inference (encoder),
# heuristic value function.  Text bridges: parse_observation / render_observation.
import re

_DIRS = ("up", "down", "left", "right")
# The environment renders walls in the fixed order right, left, up, down
# (verified over all 656 wall-bearing train/val/test observations).
_WALL_ORDER = ("right", "left", "up", "down")
_DELTA = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
_OPP = {"up": "down", "down": "up", "left": "right", "right": "left"}
_WALL_TEXT = {"up": "above you", "down": "below you",
              "left": "to your left", "right": "to your right"}


def initial_state():
    return {"agent_x": None, "agent_y": None, "goal_x": None, "goal_y": None,
            "local_walls": [], "wall_map": {}, "status": "", "obs_text": ""}


def _walls_from_text(text):
    low = str(text or "").lower()
    walls = []
    if "above you" in low:
        walls.append("up")
    if "below you" in low:
        walls.append("down")
    if "to your left" in low:
        walls.append("left")
    if "to your right" in low:
        walls.append("right")
    return [d for d in _WALL_ORDER if d in walls]


def parse_observation(obs_text):
    # Text bridge: observation text -> structured evidence (paper observation).
    text = str(obs_text or "")
    if text.strip().lower() == "success":
        return {"status": "success", "obs_text": "Success", "local_walls": []}
    # Anchor on the ground-truth state format; the task instruction embeds a
    # few-shot example that would otherwise be mis-parsed as a real state.
    if not text.startswith("The goal is at position"):
        return {}
    g = re.search(r"The goal is at position (\d+), (\d+)", text)
    p = re.search(r"Your current position is at position (\d+), (\d+)", text)
    if not (g and p):
        return {}
    return {"goal_x": int(g.group(1)), "goal_y": int(g.group(2)),
            "agent_x": int(p.group(1)), "agent_y": int(p.group(2)),
            "local_walls": _walls_from_text(text), "status": "", "obs_text": text}


def render_observation(state):
    # Text bridge: structured state/observation -> observation text.
    state = state or {}
    if str(state.get("status", "")).lower() == "success":
        return "Success"
    ax, ay = state.get("agent_x"), state.get("agent_y")
    gx, gy = state.get("goal_x"), state.get("goal_y")
    if None in (ax, ay, gx, gy):
        return str(state.get("obs_text", "") or "")
    base = ("The goal is at position %s, %s. "
            "Your current position is at position %s, %s." % (gx, gy, ax, ay))
    walls = [d for d in _WALL_ORDER if d in (state.get("local_walls") or [])]
    if not walls:
        return base
    rendered = [_WALL_TEXT[d] for d in walls]
    if len(rendered) == 1:
        return base + " There is a wall " + rendered[0] + "."
    return base + " There are walls " + ", ".join(rendered) + "."


def get_observations(state):
    return dict(state or {})


def update_with_observation(state, evidence):
    # Observation correction / encoder: merge evidence and remember the walls
    # observed at the current cell (hidden-history inference for wall_map).
    s = dict(state or initial_state())
    s["wall_map"] = dict(s.get("wall_map") or {})
    for key, value in dict(evidence or {}).items():
        if key == "wall_map":
            continue
        s[key] = value
    ax, ay = s.get("agent_x"), s.get("agent_y")
    if ax is not None and ay is not None:
        s["wall_map"]["%s,%s" % (ax, ay)] = list(s.get("local_walls") or [])
    if str(s.get("status", "")).lower() != "success":
        s["obs_text"] = render_observation(s)
    return s


def apply_action(state, action):
    # Transition function: move unless blocked by an observed wall.
    s = dict(state or initial_state())
    s["wall_map"] = dict(s.get("wall_map") or {})
    ax, ay = s.get("agent_x"), s.get("agent_y")
    if ax is not None and ay is not None:
        s["wall_map"]["%s,%s" % (ax, ay)] = list(s.get("local_walls") or [])
    if str(s.get("status", "")).lower() == "success":
        return s
    move = str(action or "").strip().lower()
    if move.startswith("move "):
        move = move[5:].strip()
    delta = _DELTA.get(move)
    if delta is None or ax is None or ay is None:
        return s
    blocked = move in (s.get("local_walls") or [])
    nx, ny = ax, ay
    if not blocked:
        nx, ny = ax + delta[0], ay + delta[1]
    s["agent_x"], s["agent_y"] = nx, ny
    # Observation model: use walls learned for the destination cell if known;
    # otherwise carry the current walls minus the side we exited through (which
    # is provably open).  This is the heuristic an inductor learns from data.
    if blocked:
        predicted_walls = list(s.get("local_walls") or [])
    else:
        known = s["wall_map"].get("%s,%s" % (nx, ny))
        if known is not None:
            predicted_walls = list(known)
        else:
            predicted_walls = [d for d in (s.get("local_walls") or []) if d != _OPP[move]]
    s["local_walls"] = predicted_walls
    gx, gy = s.get("goal_x"), s.get("goal_y")
    if gx is not None and gy is not None and nx == gx and ny == gy:
        s["status"] = "success"
        s["local_walls"] = []
    s["obs_text"] = render_observation(s)
    return s


def get_current_player(state):
    return -4 if str((state or {}).get("status", "")).lower() == "success" else 0


def get_player_name(player_id):
    return {0: "agent", -1: "chance", -4: "terminal"}.get(int(player_id), "agent")


def get_rewards(state):
    return [1.0] if get_current_player(state) == -4 else [0.0]


def get_legal_actions(state):
    if get_current_player(state) == -4:
        return []
    return ["move " + d for d in _DIRS]


def resample_history(obs_action_history, player_id=0):
    # Hidden-history inference (encoder, open deck): replay observed actions.
    actions = []
    for item in (obs_action_history or []):
        try:
            action = item[1]
        except Exception:
            action = None
        if action is not None:
            actions.append(str(action))
    return actions


def value_function(state, player_id=0):
    # Heuristic value (paper Sec. 4.3): negative Manhattan distance to goal.
    s = state or {}
    if get_current_player(s) == -4:
        return 1.0 if int(player_id) == 0 else -1.0
    ax, ay = s.get("agent_x"), s.get("agent_y")
    gx, gy = s.get("goal_x"), s.get("goal_y")
    if None in (ax, ay, gx, gy):
        return 0.0
    return float(-(abs(int(gx) - int(ax)) + abs(int(gy) - int(ay))))


def action_forms():
    return {"move": ["move " + d for d in _DIRS]}
'''


TEXTCRAFT_REFERENCE_SOURCE = r'''
# Lite reference text CWM for "textcraft" (inventory / crafting).
# This is a deliberately shallow decomposition: it models the action->outcome
# text that the environment emits and tracks inventory, but it has no recipe
# goal semantics (goal items are not observable in the released trajectories).
import re

_ITEM_RE = re.compile(r"\[([^\]]+)\]\s*\((\d+)\)")
_NOT_CARRYING = "Inventory: You are not carrying anything."


def initial_state():
    return {"inventory": {}, "goal_item": None, "last_action_outcome": "",
            "crafting_recipes": [], "status": ""}


def parse_observation(obs_text):
    text = str(obs_text or "")
    if text.startswith("Crafting commands:"):
        recipes = [ln.strip() for ln in text.splitlines() if ln.strip().lower().startswith("craft ")]
        return {"crafting_recipes": recipes}
    if text.startswith("Inventory:"):
        inventory = {}
        for match in _ITEM_RE.finditer(text):
            try:
                inventory[match.group(1).strip().lower()] = int(match.group(2))
            except Exception:
                pass
        return {"inventory": inventory, "last_action_outcome": text}
    if text.startswith(("Got ", "Crafted ", "Could not ", "Success")):
        return {"last_action_outcome": text}
    return {}


def render_inventory(inventory):
    inventory = inventory or {}
    if not inventory:
        return _NOT_CARRYING
    parts = ["Inventory: "]
    for name, count in inventory.items():
        parts.append("[%s] (%s) " % (name, count))
    return "".join(parts)


def render_observation(state):
    state = state or {}
    outcome = state.get("last_action_outcome") or ""
    if outcome.startswith("inventory") or outcome == "":
        return render_inventory(state.get("inventory"))
    if outcome.lower() == "inventory":
        return render_inventory(state.get("inventory"))
    return outcome


def get_observations(state):
    return dict(state or {})


def update_with_observation(state, evidence):
    s = dict(state or initial_state())
    s["inventory"] = dict(s.get("inventory") or {})
    evidence = dict(evidence or {})
    if "inventory" in evidence:
        s["inventory"] = dict(evidence["inventory"])
    if evidence.get("crafting_recipes"):
        s["crafting_recipes"] = list(evidence["crafting_recipes"])
    if evidence.get("last_action_outcome"):
        s["last_action_outcome"] = evidence["last_action_outcome"]
    return s


def _short_to_minecraft(token):
    token = str(token or "").strip()
    if token.startswith("minecraft:"):
        return token
    return "minecraft:" + token.replace(" ", "_")


def apply_action(state, action):
    s = dict(state or initial_state())
    s["inventory"] = dict(s.get("inventory") or {})
    text = str(action or "").strip()
    low = text.lower()
    if low.startswith("get "):
        rest = text[4:].strip().split(" ", 1)
        try:
            count = int(rest[0])
        except Exception:
            count = 1
        item = rest[1].strip().lower() if len(rest) > 1 else "item"
        s["inventory"][item] = s["inventory"].get(item, 0) + count
        s["last_action_outcome"] = "Got %d %s" % (count, item)
    elif low.startswith("craft "):
        match = re.match(r"craft\s+(\d+)\s+(.+?)\s+using\s+", text, flags=re.IGNORECASE)
        if match:
            count = int(match.group(1))
            item = match.group(2).strip().lower()
            s["inventory"][item] = s["inventory"].get(item, 0) + count
            s["last_action_outcome"] = "Crafted %d %s" % (count, _short_to_minecraft(item))
        else:
            s["last_action_outcome"] = "Could not find a valid recipe"
    elif low == "inventory":
        s["last_action_outcome"] = "inventory"
    return s


def get_current_player(state):
    return -4 if str((state or {}).get("status", "")).lower() in ("success", "done") else 0


def get_player_name(player_id):
    return {0: "agent", -1: "chance", -4: "terminal"}.get(int(player_id), "agent")


def get_rewards(state):
    return [0.0]


def get_legal_actions(state):
    return ["get <N> <item>", "craft <N> <item> using <recipe>", "inventory"]


def resample_history(obs_action_history, player_id=0):
    actions = []
    for item in (obs_action_history or []):
        try:
            action = item[1]
        except Exception:
            action = None
        if action is not None:
            actions.append(str(action))
    return actions


def value_function(state, player_id=0):
    # No observable goal/reward in the released trajectories -> neutral value.
    return 0.0


def action_forms():
    return {"textcraft": ["get <N> <item>", "craft <N> <item> using <recipe>", "inventory"]}
'''


_REFERENCE_SOURCES: Dict[str, str] = {
    "maze": MAZE_REFERENCE_SOURCE,
    "textcraft": TEXTCRAFT_REFERENCE_SOURCE,
}


def reference_source(env: str) -> str:
    return _REFERENCE_SOURCES.get((env or "").strip().lower(), MAZE_REFERENCE_SOURCE)


def build_reference_helpers(env: str) -> GgpCwmHelpers:
    """Build the deterministic reference CWM helper bundle for ``env``."""
    helpers, error = load_helpers_from_source(
        reference_source(env),
        env=env,
        source_label="reference",
        transition_accuracy=0.0,
        metadata={"note": "hand-written reference decomposition, no LLM"},
    )
    if helpers is None:  # pragma: no cover - the reference module is fixed
        raise RuntimeError(f"reference CWM failed to load for env={env}: {error}")
    return helpers
