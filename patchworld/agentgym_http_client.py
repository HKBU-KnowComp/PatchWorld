from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests


_MAZE_FIRST_OBS = (
    "You are in a maze. Your goal is to reach the exit goal position in as few steps as possible.\n"
    "Valid actions are: move up, move down, move left, move right.\n"
)

_WORDLE_FIRST_OBS = """\
Welcome to the game of Wordle. Your objective is to guess a hidden 5 letter word in at most 6 attempts.
Format your guess as a 5-letter word from the valid vocabulary (or space-separated letters like "s h i r e").
After each guess, the environment returns 5 space-separated feedback letters ("b", "y", or "g"):
- "b": letter at that position is NOT in the hidden word.
- "y": letter at that position IS in the hidden word, but in a DIFFERENT position.
- "g": letter at that position IS in the hidden word at that EXACT position.

Complete list of valid vocabulary words accepted by this game:
```
{{vocab}}
```
Now let's start a new game. Pick strictly from the valid vocabulary above.
""".strip()

_OFFICIAL_CONVERSATION_START: Dict[str, str] = {
    "textcraft": (
        'You are given few useful crafting recipes to craft items in Minecraft. Crafting commands are of the format '
        '"craft [target object] using [input ingredients]".\n'
        'Every round I will give you an observation, you have to respond an action based on the state and instruction. '
        'You can "get" an object (ingredients) from the inventory or the environment, look-up the game inventory by '
        '"inventory", or "craft" (target) using any of the crafting commands.\n'
        'Reminder:\n'
        '1. Always specify the quantity when using "get" and "craft" commands. '
        '- Example of get: get 1 lapis lazuli - Example1 of craft: craft 1 blue dye using 1 lapis lazuli '
        '- Example2 of craft: craft 1 golden carrot using 8 gold nugget, 1 carrot\n'
        '2. When using "get" command, do not specify whether the item comes from the inventory or the environment.\n'
        '3. You can use ONLY crafting commands provided, do not use your own crafting commands. However, if the '
        'crafting command uses a generic ingredient like "planks", you can use special types of the same ingredient '
        'e.g. "dark oak planks" in the command instead.'
    ),
    "babyai": (
        "You are an exploration master that wants to finish every goal you are given. Every round I will give you an "
        "observation, and you have to respond an action and your thought based on the observation to finish the given "
        "task. You are placed in a room and you need to accomplish the given goal with actions.\n\n"
        "You can use the following actions:\n"
        "- turn right\n- turn left\n- move forward\n- go to <obj> <id>\n- pick up <obj> <id>\n"
        "- go through <door> <id>: <door> must be an open door.\n"
        "- toggle and go through <door> <id>: <door> can be a closed door or a locked door. If you want to open a "
        "locked door, you need to carry a key that is of the same color as the locked door.\n"
        "- toggle: there is a closed or locked door right in front of you and you can toggle it."
    ),
    "sciworld": (
        'You are an agent for science world. Every round I will give you an observation, you have to respond an action '
        'based on the observation to finish the given task. Here are the actions you may take: '
        '[{"action": "open/close OBJ", "description": "open/close a container"}, '
        '{"action": "de/activate OBJ", "description": "activate/deactivate a device"}, '
        '{"action": "connect OBJ to OBJ", "description": "connect electrical components"}, '
        '{"action": "disconnect OBJ", "description": "disconnect electrical components"}, '
        '{"action": "use OBJ [on OBJ]", "description": "use a device/item"}, '
        '{"action": "look around", "description": "describe the current room"}, '
        '{"action": "look at OBJ", "description": "describe an object in detail"}, '
        '{"action": "look in OBJ", "description": "describe a container\'s contents"}, '
        '{"action": "read OBJ", "description": "read a note or book"}, '
        '{"action": "move OBJ to OBJ", "description": "move an object to a container"}, '
        '{"action": "pick up OBJ", "description": "move an object to the inventory"}, '
        '{"action": "put down OBJ", "description": "drop an inventory item"}, '
        '{"action": "pour OBJ into OBJ", "description": "pour a liquid into a container"}, '
        '{"action": "dunk OBJ into OBJ", "description": "dunk a container into a liquid"}, '
        '{"action": "mix OBJ", "description": "chemically mix a container"}, '
        '{"action": "go to LOC", "description": "move to a new location"}, '
        '{"action": "eat OBJ", "description": "eat a food"}, '
        '{"action": "flush OBJ", "description": "flush a toilet"}, '
        '{"action": "focus on OBJ", "description": "signal intent on a task object"}, '
        '{"action": "wait", "description": "take no action for 10 iterations"}, '
        '{"action": "wait1", "description": "take no action for 1 iteration"}, '
        '{"action": "examine OBJ", "description": "provides a description of the objects present on or in a receptacle."}, '
        '{"action": "task", "description": "describe current task"}, '
        '{"action": "inventory", "description": "list your inventory"}]'
    ),
    "webshop": (
        "You are web shopping.\nI will give you instructions about what to do.\nYou have to follow the instructions.\n"
        "Every round I will give you an observation and a list of available actions, you have to respond an action "
        "based on the state and instruction.\nYou can use search action if search is available.\n"
        "You can click one of the buttons in clickables.\nAn action should be of the following structure:\n"
        "search[keywords]\nclick[value]\nIf the action is not valid, perform nothing.\n"
        "Keywords in search are up to you, but the value in click must be a value in the list of available actions.\n"
        "Remember that your keywords in search should be carefully designed."
    ),
}


@dataclass
class HttpStepOutput:
    state: str
    reward: float
    done: bool


class AgentGymHttpClient:
    """Dependency-free REST client matching all 7 official AgentGym HTTP server contracts.

    Uses `requests.Session()` with `trust_env = False` so loopback `127.0.0.1` traffic
    is never intercepted by ambient HTTP proxy variables.
    """

    def __init__(self, env_name: str, env_server_base: str, data_len: int = 200, timeout: int = 300) -> None:
        self.env_name = env_name.strip().lower()
        base = env_server_base.rstrip("/")
        if self.env_name == "maze" and not base.endswith("/maze") and ":43112" in base:
            base = f"{base}/maze"
        elif self.env_name == "wordle" and not base.endswith("/wordle") and ":43112" in base:
            base = f"{base}/wordle"
        self.env_server_base = base
        self.data_len = int(data_len)
        self.timeout = int(timeout)
        self._session = requests.Session()
        self._session.trust_env = False
        self._has_search_bar = False
        self._wordle_vocab: List[str] = []
        rule_text = _OFFICIAL_CONVERSATION_START.get(self.env_name, "")
        self.conversation_start = ([{"from": "human", "value": rule_text}] if rule_text else [])
        self.info: Dict[str, Any] = {"observation": "", "reward": 0.0, "done": False, "available_actions": []}
        self.env_id = self._create_session()
        if self.env_name == "wordle":
            try:
                v = self._get("filtered_vocab")
                if isinstance(v, list):
                    self._wordle_vocab = [str(w).strip().lower() for w in v if str(w).strip()]
            except Exception:
                self._wordle_vocab = []

    def _create_session(self) -> Any:
        if self.env_name == "textcraft":
            payload = {"minecraft_dir": "agentenv_textcraft/", "commands": None, "goal": None}
            res = self._session.post(f"{self.env_server_base}/create", json=payload, timeout=self.timeout)
        else:
            res = self._session.post(f"{self.env_server_base}/create", timeout=self.timeout)
        res.raise_for_status()
        body = res.json()
        if self.env_name == "webshop":
            return body["env_idx"] if isinstance(body, dict) and "env_idx" in body else body
        if isinstance(body, dict) and "observation" in body:
            self.info["observation"] = str(body.get("observation") or "")
        return body["id"] if isinstance(body, dict) else body

    def __len__(self) -> int:
        return self.data_len

    def _id_key(self) -> str:
        return "env_idx" if self.env_name == "webshop" else "id"

    def _post(self, path: str, data: Dict[str, Any]) -> Any:
        payload = dict(data)
        payload[self._id_key()] = self.env_id
        for attempt in range(5):
            res = self._session.post(f"{self.env_server_base}/{path}", json=payload, timeout=self.timeout)
            if res.status_code == 503 and attempt < 4:
                time.sleep(0.15 * (attempt + 1))
                continue
            res.raise_for_status()
            return res.json()
        raise RuntimeError(f"POST {self.env_server_base}/{path} failed after retries")

    def _get(self, path: str) -> Any:
        res = self._session.get(
            f"{self.env_server_base}/{path}?{self._id_key()}={self.env_id}",
            timeout=self.timeout,
        )
        res.raise_for_status()
        return res.json()

    def observe(self) -> str:
        if self.env_name == "webshop":
            obs = self._get("observation")
            obs_str = str(obs) if not isinstance(obs, dict) else str(obs.get("observation") or obs)
            self.info["observation"] = obs_str
            return obs_str
        return str(self.info.get("observation") or "")

    def get_available_actions(self) -> List[str]:
        if self.env_name == "webshop":
            try:
                avail = self._get("available_actions")
                if isinstance(avail, dict):
                    self._has_search_bar = bool(avail.get("has_search_bar"))
                    btns = list(avail.get("clickables") or [])
                    out = [f"click[{b}]" for b in btns if str(b).strip().lower() != "search"]
                    return out
            except Exception:
                pass
        return list(self.info.get("available_actions") or [])

    def reset(self, idx: int = 0) -> Dict[str, Any]:
        idx = int(idx)
        if self.env_name == "alfworld":
            resp = self._post("reset", {"game": idx, "world_type": "Text"})
            self.info = {
                "observation": str(resp.get("observation") or ""),
                "available_actions": list(resp.get("available_actions") or []),
                "reward": 0.0,
                "done": False,
            }
            return resp
        if self.env_name in {"babyai", "textcraft"}:
            resp = self._post("reset", {"data_idx": idx})
            self.info = {
                "observation": str(resp.get("observation") or ""),
                "available_actions": [],
                "reward": float(resp.get("score", resp.get("reward", 0.0)) or 0.0),
                "done": bool(resp.get("done", False)),
            }
            return resp
        if self.env_name == "sciworld":
            resp = self._post("reset", {"data_idx": idx})
            obs = f"{resp.get('task_description', '')}\n{resp.get('observation', '')}".strip()
            self.info = {
                "observation": obs,
                "available_actions": [],
                "reward": 0.0,
                "done": False,
            }
            return resp
        if self.env_name == "maze":
            resp = self._post("reset", {"game": idx})
            raw_obs = str(resp.get("observation") or "")
            obs = f"{_MAZE_FIRST_OBS}{raw_obs}".strip() if "valid actions" not in raw_obs.lower() else raw_obs
            self.info = {
                "observation": obs,
                "available_actions": ["move up", "move down", "move left", "move right"],
                "reward": 0.0,
                "done": False,
            }
            return resp if isinstance(resp, dict) else {"observation": obs}
        if self.env_name == "wordle":
            resp = self._post("reset", {"seed": idx})
            vocab_txt = "\n".join(self._wordle_vocab) if self._wordle_vocab else "(standard 5-letter English words)"
            obs = _WORDLE_FIRST_OBS.replace("{{vocab}}", vocab_txt)
            self.info = {
                "observation": obs,
                "available_actions": list(self._wordle_vocab),
                "vocab": list(self._wordle_vocab),
                "reward": 0.0,
                "done": False,
            }
            return resp if isinstance(resp, dict) else {"observation": obs}
        if self.env_name == "webshop":
            resp = self._post("reset", {"session_id": idx})
            if isinstance(resp, list) and resp:
                obs_str = str(resp[0])
            else:
                obs_str = self.observe()
            avail = self.get_available_actions()
            self.info = {
                "observation": obs_str,
                "available_actions": avail,
                "reward": 0.0,
                "done": False,
            }
            return {"observation": obs_str, "available_actions": avail}
        raise ValueError(f"Unsupported AgentGym env: {self.env_name}")

    @staticmethod
    def _extract_raw_action(text: str) -> str:
        s = (text or "").strip()
        if s.endswith("</s>"):
            s = s[:-4].strip()
        matches = re.findall(r"Action:\s*(.*?)(?=\n|$)", s, re.DOTALL)
        act = matches[-1].strip() if matches else s.splitlines()[-1].strip()
        return act.strip("\"'` ")

    def step(self, action_with_thought: str) -> HttpStepOutput:
        act = self._extract_raw_action(action_with_thought)
        if self.env_name in {"babyai", "textcraft"}:
            act = re.sub(r"[^A-Za-z0-9, ]+", "", act)
            act = " ".join(act.split()).strip()
            if self.env_name == "textcraft" and act.lower() == "look":
                act = "inventory"
        elif self.env_name == "maze":
            low = act.lower().strip()
            if low in {"up", "down", "left", "right"}:
                act = f"move {low}"
        elif self.env_name == "wordle":
            low = act.lower().strip()
            m5 = re.search(r"\b([a-z]{5})\b", low)
            if len(low) == 5 and low.isalpha():
                act = " ".join(low)
            elif m5 and not re.fullmatch(r"[a-z]( [a-z]){4}", low):
                act = " ".join(m5.group(1))

        resp = self._post("step", {"action": act})
        if isinstance(resp, dict) and "error" in resp and "observation" not in resp and "state" not in resp:
            err = str(resp["error"])
            self.info.update({"observation": err, "done": True})
            return HttpStepOutput(state=err, reward=0.0, done=True)

        obs = str(resp.get("observation") if "observation" in resp else resp.get("state", ""))
        reward = float(
            resp.get("score")
            if self.env_name in {"babyai", "sciworld"} and "score" in resp
            else resp.get("reward", 0.0)
        )
        done = bool(resp.get("done", False))
        avail = list(resp.get("available_actions") or [])
        if self.env_name == "sciworld" and not avail:
            # ScienceWorld ambiguity menus ("0: ...\n1: ...") require numeric choice strings
            menu_digits = re.findall(r"(?m)^\s*(\d+)\s*:\s+\S+", obs)
            if len(menu_digits) >= 2:
                avail = list(dict.fromkeys(menu_digits[:12]))
        if self.env_name == "wordle" and not avail and self._wordle_vocab:
            guessed_set = set()
            for m_g in re.finditer(r"guess\s*\d+\s*:\s*([a-z](?:\s+[a-z]){4}|[a-z]{5})", obs.lower()):
                guessed_set.add(m_g.group(1).replace(" ", ""))
            avail = [w for w in self._wordle_vocab if w not in guessed_set]
        elif self.env_name == "maze" and not avail:
            avail = ["move up", "move down", "move left", "move right"]
        self.info.update(
            {
                "observation": obs,
                "available_actions": avail if avail else (self.get_available_actions() if self.env_name == "webshop" else []),
                "reward": reward,
                "done": done,
            }
        )
        return HttpStepOutput(state=obs, reward=reward, done=done)

    def close(self) -> None:
        try:
            self._post("close", {})
        except Exception:
            pass


def make_agentgym_http_client(env_name: str, base_url: str, data_len: int = 200) -> Tuple[None, AgentGymHttpClient]:
    return None, AgentGymHttpClient(env_name=env_name, env_server_base=base_url, data_len=data_len)
