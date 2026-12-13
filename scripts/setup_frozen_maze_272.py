#!/usr/bin/env python3
"""Set up and verify the 272-task deduplicated Frozen Maze server (port 43115) and 4-way split."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = Path(
    os.environ.get(
        "AGENTGYM_LMRLGYM_PKG",
        str(REPO_ROOT.parent / "AgentGym/agentenv-lmrlgym/agentenv_lmrlgym"),
    )
)
TASK_FILE = Path(
    os.environ.get(
        "MAZE_TASK_FILE",
        str(REPO_ROOT / "artifacts/patchworld/maze_frozen_pool/maze_frozen_pool_20261117_tasks.json"),
    )
)
PATCH_ROOT = REPO_ROOT / "artifacts/patchworld/maze_frozen_pool/patched_lmrlgym"
LMRL_PYTHON = Path(
    os.environ.get(
        "PATCHWORLD_LMRL_PYTHON",
        str(Path.home() / "miniconda3/envs/agentenv-lmrlgym/bin/python"),
    )
)
SERVER_URL = "http://127.0.0.1:43115"


def build_patched_package() -> str:
    pkg_dst = PATCH_ROOT / "agentenv_lmrlgym"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    PATCH_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC_PKG, pkg_dst)

    pool_bytes = TASK_FILE.read_bytes()
    pool_sha256 = hashlib.sha256(pool_bytes).hexdigest()

    utils_py = pkg_dst / "maze/utils.py"
    u_txt = utils_py.read_text(encoding="utf-8")
    target_u = '    else:\n        raise ValueError(f"unknown maze name: {maze_name}")'
    replacement_u = (
        '    elif maze_name == "frozen_task":\n'
        '        task = kwargs["task"]\n'
        '        maze = np.asarray(task["maze"], dtype=float)\n'
        '        valid_goals = np.asarray([task["goal"]], dtype=int)\n'
        '        start_position = tuple(int(x) for x in task["start"])\n'
        + target_u
    )
    assert target_u in u_txt, "setup_maze_env patch anchor missing"
    utils_py.write_text(u_txt.replace(target_u, replacement_u, 1), encoding="utf-8")

    env_py = pkg_dst / "maze/environment.py"
    env_code = f'''import hashlib
import json
import os
import threading
from pathlib import Path
from .utils import setup_maze_env
from LLM_RL.environment import Text

_TASK_PATH = Path(os.environ.get("MAZE_TASK_FILE", {str(TASK_FILE)!r}))
_RAW_BYTES = _TASK_PATH.read_bytes()
_POOL_SHA256 = hashlib.sha256(_RAW_BYTES).hexdigest()
_FROZEN_TASKS = json.loads(_RAW_BYTES.decode("utf-8"))


class Lmrlgym_MazeEnv:
    def __init__(self):
        self._max_id = 0
        self.env = {{}}
        self.info = {{}}
        self.available_actions = ["move left", "move right", "move up", "move down"]
        self._lock = threading.Lock()

    def pool_info(self):
        return {{
            "task_file": str(_TASK_PATH),
            "pool_sha256": _POOL_SHA256,
            "num_tasks": len(_FROZEN_TASKS),
            "tasks": [
                {{
                    "game": int(t["game"]),
                    "task_id": t["task_id"],
                    "split": t["split"],
                    "layout_sha256": t["layout_sha256"],
                    "goal": list(t["goal"]),
                    "start": list(t["start"]),
                }}
                for t in _FROZEN_TASKS
            ],
        }}

    def create(self):
        with self._lock:
            idx = self._max_id
            self._max_id += 1
        self.info[idx] = {{"done": False, "reward": 0, "deleted": False}}
        return {{"id": idx}}

    def close(self, idx: int):
        if idx in self.info:
            self.info[idx]["deleted"] = True
            self.env.pop(idx, None)
        return {{"closed": idx}}

    def step(self, idx: int, action: str):
        try:
            self._check_id(idx)
            history = (Text(action + "\\n", True),)
            ob, reward, done = self.env[idx].step(history)
            ob = ob[-1].text
            payload = {{"observation": ob, "reward": reward, "done": done}}
            self.info[idx].update(
                {{
                    "observation": ob,
                    "reward": self.info[idx]["reward"] + reward,
                    "done": done,
                }}
            )
        except Exception as e:
            payload = {{"error": f"{{e}}"}}
        return payload

    def reset(self, idx: int, game: int, **kwargs):
        try:
            self._check_id(idx, True)
            if game < 0 or game >= len(_FROZEN_TASKS):
                raise NameError(f"The game {{game}} is out of range [0, {{len(_FROZEN_TASKS) - 1}}].")
            task = _FROZEN_TASKS[game]
            self.env[idx], ob, init_position = setup_maze_env(
                "frozen_task", task=task, **kwargs
            )
            ob = (
                self.env[idx]
                .reset(
                    options={{"goal": self.env[idx].goal, "init_position": init_position}}
                )[0]
                .text
            )
            payload = {{
                "observation": ob,
                "task_id": task["task_id"],
                "layout_sha256": task["layout_sha256"],
                "split": task["split"],
            }}
            self.info[idx] = {{
                "maze_name": task["task_id"],
                "layout_sha256": task["layout_sha256"],
                "observation": ob,
                "done": False,
                "reward": 0,
                "deleted": False,
                "goal_position": self.env[idx].goal,
                "init_position": init_position,
            }}
        except Exception as e:
            payload = {{"error": str(e)}}
        return payload

    def get_observation(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["observation"]
        except Exception as e:
            return {{"error": str(e)}}

    def get_available_actions(self):
        return self.available_actions

    def get_detailed_info(self, idx: int):
        try:
            self._check_id(idx)
            payload = self.info[idx].copy()
            payload.pop("goal_position", None)
            payload.pop("init_position", None)
            return payload
        except Exception as e:
            return {{"error": str(e)}}

    def _check_id(self, idx: int, is_reset: bool = False):
        if idx not in self.info:
            raise NameError(f"The id {{idx}} is not valid.")
        if self.info[idx]["deleted"]:
            raise NameError(f"The task with environment {{idx}} has been deleted.")
        if not is_reset and self.info[idx]["done"]:
            raise NameError(f"The task with environment {{idx}} has finished.")


maze_server = Lmrlgym_MazeEnv()
'''
    env_py.write_text(env_code, encoding="utf-8")

    srv_py = pkg_dst / "server.py"
    s_txt = srv_py.read_text(encoding="utf-8")
    extra_routes = (
        '\n@app.get("/maze/pool_info")\n'
        'def maze_pool_info():\n'
        '    return maze_server.pool_info()\n\n'
        '@app.post("/maze/close")\n'
        'def maze_close(body: dict):\n'
        '    return maze_server.close(int(body.get("id", -1)))\n'
    )
    srv_py.write_text(s_txt + extra_routes, encoding="utf-8")
    return pool_sha256


def ensure_server_running() -> Dict[str, Any]:
    sess = requests.Session()
    sess.trust_env = False
    try:
        r = sess.get(f"{SERVER_URL}/maze/pool_info", timeout=2)
        if r.status_code == 200 and r.json().get("num_tasks") == 272:
            return r.json()
    except Exception:
        pass

    log_path = PATCH_ROOT / "maze_43115.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PATCH_ROOT)
    env["MAZE_TASK_FILE"] = str(TASK_FILE)
    with log_path.open("ab") as lf:
        subprocess.Popen(
            [
                str(LMRL_PYTHON),
                "-c",
                "import uvicorn; uvicorn.run('agentenv_lmrlgym:app', host='127.0.0.1', port=43115, log_level='warning')",
            ],
            env=env,
            stdout=lf,
            stderr=lf,
            start_new_session=True,
        )

    for _ in range(40):
        time.sleep(0.5)
        try:
            r = sess.get(f"{SERVER_URL}/maze/pool_info", timeout=3)
            if r.status_code == 200 and r.json().get("num_tasks") == 272:
                return r.json()
        except Exception:
            continue
    raise RuntimeError(f"Frozen Maze server failed to start; inspect {log_path}")


def generate_splits_from_server(pool_sha256: str) -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from patchworld.agentgym_http_client import AgentGymHttpClient

    tasks = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    splits_root = REPO_ROOT / "artifacts/patchworld/splits_v2"
    cur_maze = splits_root / "maze"
    legacy_maze = splits_root / "maze_legacy26"
    if cur_maze.exists() and not legacy_maze.exists():
        shutil.move(str(cur_maze), str(legacy_maze))
    cur_maze.mkdir(parents=True, exist_ok=True)

    client = AgentGymHttpClient("maze", f"{SERVER_URL}/maze", data_len=len(tasks))
    rng = random.Random(20261120)
    all_dirs = ["move up", "move down", "move left", "move right"]

    split_map = {
        "induction": "train",
        "repair": "val_repair",
        "controller_dev": "val_select",
        "test": "test",
    }
    records_by_split: Dict[str, List[Dict[str, Any]]] = {v: [] for v in split_map.values()}
    manifest_indices: Dict[str, List[int]] = {v: [] for v in split_map.values()}

    for t in tasks:
        g = int(t["game"])
        sp = split_map[t["split"]]
        manifest_indices[sp].append(g)

        # 1) Optimal reference trajectory (verify server reaches "Success")
        r_meta = client.reset(g)
        assert r_meta.get("layout_sha256") == t["layout_sha256"], f"Layout mismatch on game {g}"
        obs = client.observe()
        steps = []
        for raw_a in t["actions"]:
            act = raw_a.strip()
            out = client.step(act)
            steps.append(
                {
                    "observation": obs,
                    "action": act,
                    "next_observation": out.state,
                    "reward": float(out.reward),
                    "done": bool(out.done),
                }
            )
            obs = out.state
            if out.done:
                break
        assert steps and steps[-1]["reward"] >= 1.0, f"Optimal rollout did not reach goal on game {g}"
        records_by_split[sp].append(
            {
                "trajectory_id": f"maze272_{sp}_{g}_opt",
                "task_idx": g,
                "task_id": t["task_id"],
                "layout_sha256": t["layout_sha256"],
                "env": "maze",
                "split": sp,
                "transitions": steps,
            }
        )

        # 2) For train and val_repair, also add 1 exploratory wall-probing rollout so
        # induced models observe blocked-wall transitions as well as free moves.
        if sp in {"train", "val_repair"}:
            client.reset(g)
            obs = client.observe()
            exp_steps = []
            opt_iter = iter([a.strip() for a in t["actions"]])
            for k in range(min(22, len(t["actions"]) + 8)):
                if k % 3 == 0:
                    act = rng.choice(all_dirs)
                else:
                    act = next(opt_iter, rng.choice(all_dirs))
                out = client.step(act)
                exp_steps.append(
                    {
                        "observation": obs,
                        "action": act,
                        "next_observation": out.state,
                        "reward": float(out.reward),
                        "done": bool(out.done),
                    }
                )
                obs = out.state
                if out.done:
                    break
            records_by_split[sp].append(
                {
                    "trajectory_id": f"maze272_{sp}_{g}_explore",
                    "task_idx": g,
                    "task_id": t["task_id"],
                    "layout_sha256": t["layout_sha256"],
                    "env": "maze",
                    "split": sp,
                    "transitions": exp_steps,
                }
            )

    client.close()

    split_sha256: Dict[str, str] = {}
    for sp, rows in records_by_split.items():
        fp = cur_maze / f"{sp}.jsonl"
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        fp.write_text(payload, encoding="utf-8")
        split_sha256[sp] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    manifest = {
        "env": "maze",
        "source": str(TASK_FILE),
        "pool_sha256": pool_sha256,
        "num_total_tasks": len(tasks),
        "val_repair_role": "optimization_replay_split_not_independent_validation",
        "splits": {
            "train": sorted(manifest_indices["train"]),
            "val_repair": sorted(manifest_indices["val_repair"]),
            "val_select": sorted(manifest_indices["val_select"]),
            "locked_test": sorted(manifest_indices["test"]),
            "test": sorted(manifest_indices["test"]),
        },
        "split_file_sha256": split_sha256,
        "task_identities": {
            str(t["game"]): {
                "task_id": t["task_id"],
                "split": t["split"],
                "layout_sha256": t["layout_sha256"],
                "bfs_distance": t["bfs_distance"],
                "band": t["band"],
            }
            for t in tasks
        },
    }
    (cur_maze / "task_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[OK] Frozen Maze 272 ready on {SERVER_URL}/maze | "
        f"train={len(records_by_split['train'])} trajs ({len(manifest_indices['train'])} tasks), "
        f"val_repair={len(records_by_split['val_repair'])} trajs ({len(manifest_indices['val_repair'])} tasks), "
        f"val_select={len(records_by_split['val_select'])} trajs ({len(manifest_indices['val_select'])} tasks), "
        f"locked_test={len(records_by_split['test'])} trajs ({len(manifest_indices['test'])} tasks)"
    )


if __name__ == "__main__":
    if "--ensure_server_only" in sys.argv and (REPO_ROOT / "artifacts/patchworld/splits_v2/maze/task_manifest.json").exists():
        info = ensure_server_running()
        print(f"[OK] Frozen Maze 272 server verified on {SERVER_URL}/maze (num_tasks={info['num_tasks']}, pool_sha256={info['pool_sha256'][:12]}...)")
    else:
        sha = build_patched_package()
        info = ensure_server_running()
        assert info["pool_sha256"] == sha
        generate_splits_from_server(sha)
