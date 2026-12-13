"""Drop-in BALROG environment client for PatchWorld v2 live evaluation.

Supports both:
  1. Direct in-process execution when running inside `artifacts/balrog/.venv`.
  2. Transparent persistent JSON-RPC subprocess fallback via `artifacts/balrog/.venv/bin/python`
     when `patchworld-rq3` is invoked from another Python environment.

Supported BALROG environment names & aliases:
  - `crafter` (`balrog_crafter`)
  - `babaisai` (`babaisyou`, `baba_is_you`, `balrog_babaisai`)
  - `balrog_babyai` (`babyai_text`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BALROG_ROOT = REPO_ROOT / "artifacts" / "balrog"

ENV_MAP = {
    "crafter": "crafter",
    "balrog_crafter": "crafter",
    "babaisai": "babaisai",
    "babaisyou": "babaisai",
    "baba_is_you": "babaisai",
    "balrog_babaisai": "babaisai",
    "balrog_babyai": "babyai",
    "babyai_text": "babyai",
}


@dataclass
class StepResult:
    state: str
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


_WORKER_SCRIPT = r"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
balrog_root = sys.argv[1]
sys.path.insert(0, os.path.join(balrog_root, "shims"))
sys.path.insert(0, os.path.join(balrog_root, "BALROG_repo"))
sys.path.insert(0, balrog_root)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from balrog_env_client import BALROGEnvClient

client = None
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    cmd = req.get("cmd")
    try:
        if cmd == "reset":
            if client is not None:
                client.close()
            client = BALROGEnvClient(
                req["env_name"],
                task=req.get("task"),
                seed=int(req["seed"]),
                max_steps=int(req.get("max_steps", 28)),
            )
            obs = client.reset(int(req["seed"]))
            resp = {
                "ok": True,
                "obs": obs,
                "info": client.info,
                "success": client.success(),
                "effective_max_steps": int(getattr(client, "max_steps", 0)),
            }
        elif cmd == "step":
            out = client.step(req["action"])
            resp = {
                "ok": True,
                "state": out.state,
                "reward": float(out.reward),
                "done": bool(out.done),
                "info": client.info,
                "success": client.success(),
            }
        elif cmd == "close":
            if client is not None:
                client.close()
            resp = {"ok": True}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            break
        else:
            resp = {"ok": False, "error": f"unknown cmd {cmd}"}
    except Exception as exc:
        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class BalrogEnvAdapter:
    """Task-manifest-aware BALROG client compatible with `WorldModelAgent` & `run_episode`."""

    def __init__(
        self,
        env_name: str,
        *,
        data_len: int = 200,
        max_steps: int = 28,
        balrog_root: Optional[Path] = None,
    ) -> None:
        key = (env_name or "").strip().lower()
        if key not in ENV_MAP:
            raise ValueError(f"Unsupported BALROG env {env_name!r}; expected one of {sorted(ENV_MAP)}")
        self.requested_env = key
        self.balrog_env = ENV_MAP[key]
        self.max_steps = int(max_steps)
        self.requested_max_steps = int(max_steps)
        self.effective_max_steps: Optional[int] = None
        self.cap_info: Dict[str, Any] = {
            "requested": int(max_steps),
            "effective": None,
            "capped": False,
            "mismatch": False,
        }
        self.last_requested_action: Optional[str] = None
        self.last_executed_action: Optional[str] = None
        self.action_coercions: int = 0
        self.balrog_root = Path(
            balrog_root or os.getenv("PATCHWORLD_BALROG_ROOT") or DEFAULT_BALROG_ROOT
        ).resolve()

        self._manifest_by_seed: Dict[int, Dict[str, Any]] = {}
        self._manifest_list: List[Dict[str, Any]] = []
        self._task_cycle: List[str] = ["default"]
        self._load_manifest()

        max_seed = max(self._manifest_by_seed.keys(), default=1899)
        self._pool_len = max(int(data_len), len(self._manifest_list), max_seed + 1)

        self._inproc_cls = self._try_import_inproc()
        self._inproc_client = None
        self._proc: Optional[subprocess.Popen] = None

        self._obs: str = ""
        self.info: Dict[str, Any] = {"available_actions": []}
        self._is_success: bool = False

    def _load_manifest(self) -> None:
        manifest_path = self.balrog_root / "data_release" / self.balrog_env / "task_manifest.json"
        if not manifest_path.exists():
            return
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._task_cycle = list(payload.get("task_cycle") or ["default"])
            for item in payload.get("test_items") or []:
                seed = int(item.get("task_idx", item.get("seed", 0)))
                entry = {"task": item.get("task") or self._task_cycle[0], "seed": seed}
                self._manifest_by_seed[seed] = entry
                self._manifest_list.append(entry)
        except Exception:
            pass

    def _resolve_task_and_seed(self, idx: int) -> tuple[str, int]:
        if idx in self._manifest_by_seed:
            e = self._manifest_by_seed[idx]
            return str(e["task"]), int(e["seed"])
        if 0 <= idx < len(self._manifest_list):
            e = self._manifest_list[idx]
            return str(e["task"]), int(e["seed"])
        seed = 1800 + int(idx) if idx < 1000 else int(idx)
        task = self._task_cycle[(seed % 100) % len(self._task_cycle)]
        return task, seed

    def _try_import_inproc(self):
        try:
            shims = str(self.balrog_root / "shims")
            repo = str(self.balrog_root / "BALROG_repo")
            root = str(self.balrog_root)
            for p in (root, repo, shims):
                if p not in sys.path:
                    sys.path.insert(0, p)
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import gym  # noqa: F401
            import balrog.environments  # noqa: F401
            from balrog_env_client import BALROGEnvClient  # type: ignore

            return BALROGEnvClient
        except Exception:
            return None

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        venv_py = self.balrog_root / ".venv" / "bin" / "python"
        if not venv_py.exists():
            raise RuntimeError(
                f"BALROG virtualenv not found at {venv_py}. Run BALROG setup or set PATCHWORLD_BALROG_ROOT."
            )
        self._proc = subprocess.Popen(
            [str(venv_py), "-u", "-c", _WORKER_SCRIPT, str(self.balrog_root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return self._proc

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        proc = self._ensure_worker()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("BALROG worker subprocess terminated unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "unknown BALROG worker error"))
        return resp

    def __len__(self) -> int:
        return self._pool_len

    def _split_initial_obs(self, raw_obs: str) -> None:
        if "\n\nObservation:\n" in raw_obs:
            instr, clean_obs = raw_obs.split("\n\nObservation:\n", 1)
            self._obs = clean_obs.strip()
            self.info["instruction_prompt"] = instr.strip()
        else:
            self._obs = raw_obs

    def reset(self, idx: int = 0) -> str:
        task, seed = self._resolve_task_and_seed(int(idx))
        if self._inproc_cls is not None:
            if self._inproc_client is not None:
                self._inproc_client.close()
            self._inproc_client = self._inproc_cls(
                self.balrog_env, task=task, seed=seed, max_steps=self.max_steps
            )
            raw_obs = str(self._inproc_client.reset(seed))
            self.info = dict(self._inproc_client.info)
            self._split_initial_obs(raw_obs)
            self._is_success = bool(self._inproc_client.success())
            self._record_cap(getattr(self._inproc_client, "max_steps", None))
            return self._obs

        resp = self._rpc(
            {"cmd": "reset", "env_name": self.balrog_env, "task": task, "seed": seed, "max_steps": self.max_steps}
        )
        raw_obs = str(resp["obs"])
        self.info = dict(resp.get("info") or {})
        self._split_initial_obs(raw_obs)
        self._is_success = bool(resp.get("success", False))
        self._record_cap(resp.get("effective_max_steps"))
        return self._obs

    def configure_max_steps(self, max_steps: int) -> None:
        """Apply the episode step cap requested by the runner (used before `reset`)."""
        self.requested_max_steps = int(max_steps)
        self.max_steps = int(max_steps)
        self.effective_max_steps = None
        self.cap_info = {
            "requested": self.requested_max_steps,
            "effective": None,
            "capped": False,
            "mismatch": False,
        }

    def _record_cap(self, effective: Any) -> None:
        try:
            eff = int(effective) if effective is not None else None
        except (TypeError, ValueError):
            eff = None
        self.effective_max_steps = eff
        self.cap_info = {
            "requested": self.requested_max_steps,
            "effective": eff,
            "capped": bool(eff is not None and eff < self.requested_max_steps),
            "mismatch": bool(eff is not None and eff != self.requested_max_steps),
        }
        if self.cap_info["mismatch"]:
            print(
                f"[balrog] WARNING effective step cap {eff} != requested {self.requested_max_steps} "
                f"for env={self.balrog_env}"
            )

    def observe(self) -> str:
        return self._obs

    def step(self, action: str) -> StepResult:
        avail = list(self.info.get("available_actions") or [])
        chosen = action
        if avail and chosen not in avail:
            # Case-insensitive exact match before falling back to first valid action
            lower_map = {a.lower(): a for a in avail}
            chosen = lower_map.get((action or "").strip().lower(), avail[0])

        self.last_requested_action = action
        self.last_executed_action = chosen
        if chosen != action:
            self.action_coercions += 1

        if self._inproc_client is not None:
            out = self._inproc_client.step(chosen)
            self._obs = out.state
            self.info = dict(self._inproc_client.info)
            self._is_success = bool(self._inproc_client.success())
            return StepResult(state=out.state, reward=float(out.reward), done=bool(out.done), info=dict(self.info))

        resp = self._rpc({"cmd": "step", "action": chosen})
        self._obs = str(resp["state"])
        self.info = dict(resp.get("info") or {})
        self._is_success = bool(resp.get("success", False))
        return StepResult(
            state=self._obs,
            reward=float(resp.get("reward", 0.0)),
            done=bool(resp.get("done", False)),
            info=dict(self.info),
        )

    def success(self) -> bool:
        return self._is_success

    def close(self) -> None:
        if self._inproc_client is not None:
            self._inproc_client.close()
            self._inproc_client = None
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._rpc({"cmd": "close"})
            except Exception:
                self._proc.terminate()
            self._proc = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def make_balrog_client(
    env_name: str, data_len: int = 200, max_steps: int = 28, **_: Any
) -> tuple[None, BalrogEnvAdapter]:
    return None, BalrogEnvAdapter(env_name, data_len=data_len, max_steps=max_steps)
