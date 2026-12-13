#!/usr/bin/env python3
"""Tiny development-only RQ3 integration smoke for the frozen Maze.

This script is deliberately separate from the paper runners:

* it reads only the ``val_select`` development ids (default 54 and 55),
  never ``locked_test``/``test`` trajectories;
* it verifies the frozen task-file SHA256, the manifest SHA256 and the live
  server's ``pool_sha256`` *before* any environment session is created;
* it accepts only a ``belief_residual_v3`` sidecar (a v2 sidecar is rejected);
* it runs the real local Maze HTTP server and the real ``WorldModelAgent``;
* the default ``pure_wm`` controller makes zero paid LLM calls, and the
  optional LLM controller is hard-capped at two tasks x three steps;
* all episode ids, worker slots, provenance hashes, terminations and errors are
  written to one run JSON. No training set, cohort, or paper table is written.

Example (zero-cost dev check while a clean RQ12 report is pending):

    python scripts/pilot_rq3.py \
      --model-path artifacts/.../generated_models/maze_patchworld_*.py \
      --allow-missing-sidecar --selector-mode pure_wm

Final check (fresh model + new v3 sidecar from a clean RQ12 report):

    python scripts/pilot_rq3.py --rq12-report artifacts/.../benchmark_maze_*.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patchworld.belief_residual import BeliefExecutableResidualWorldModel  # noqa: E402
from patchworld.config import DEFAULT_SERVER_BASE  # noqa: E402
from patchworld.world_model_agent import (  # noqa: E402
    WorldModelAgent,
    _make_env_client,
    run_episode,
)
from patchworld.worldmodel_validator import load_model_from_code  # noqa: E402

MAZE_ENV = "maze"
DEV_TASKS = (54, 55)
MAX_SMOKE_STEPS = 3
SIDECAR_VERSION = "belief_residual_v3"
TASK_FILE = REPO_ROOT / "artifacts/patchworld/maze_frozen_pool/maze_frozen_pool_20261117_tasks.json"
MANIFEST_FILE = REPO_ROOT / "artifacts/patchworld/splits_v2/maze/task_manifest.json"
PATCH_ROOT = REPO_ROOT / "artifacts/patchworld/maze_frozen_pool/patched_lmrlgym"
SERVER_LOG = PATCH_ROOT / "maze_43115.log"
DEFAULT_LMRL_PYTHON = Path(
    os.environ.get(
        "PATCHWORLD_LMRL_PYTHON",
        str(Path.home() / "miniconda3/envs/agentenv-lmrlgym/bin/python"),
    )
)


class SmokeError(RuntimeError):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _repo_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _parse_tasks(raw: str) -> List[int]:
    tasks = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not tasks:
        raise SmokeError("--tasks is empty")
    if len(set(tasks)) != len(tasks):
        raise SmokeError(f"duplicate task ids in --tasks: {tasks}")
    return tasks


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SmokeError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SmokeError(f"expected a JSON object in {path}")
    return payload


# ---------------------------------------------------------------------------
# Frozen split and pool checks (all before the first environment session)
# ---------------------------------------------------------------------------


def validate_dev_tasks(tasks: List[int]) -> Dict[str, Any]:
    manifest_bytes = MANIFEST_FILE.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("env") != MAZE_ENV:
        raise SmokeError(f"manifest env={manifest.get('env')!r}, expected {MAZE_ENV!r}")
    splits = manifest.get("splits") or {}
    dev = [int(x) for x in splits.get("val_select") or []]
    locked = set(int(x) for x in (splits.get("locked_test") or []))
    test = set(int(x) for x in (splits.get("test") or []))
    lock_union = locked | test
    if not dev:
        raise SmokeError("manifest has no val_select split")
    outside = [t for t in tasks if t not in set(dev)]
    if outside:
        raise SmokeError(f"tasks {outside} are not in val_select; refusing non-dev tasks")
    locked_hits = [t for t in tasks if t in lock_union]
    if locked_hits:
        raise SmokeError(f"tasks {locked_hits} are in locked_test/test; refusing")
    if not TASK_FILE.exists():
        raise SmokeError(f"frozen task file missing: {TASK_FILE}")
    pool_sha = _sha256_file(TASK_FILE)
    if pool_sha != manifest.get("pool_sha256"):
        raise SmokeError(
            f"task-file pool_sha256 mismatch: file={pool_sha} manifest={manifest.get('pool_sha256')}"
        )
    pool = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    if not isinstance(pool, list) or len(pool) != int(manifest.get("num_total_tasks") or -1):
        raise SmokeError(
            f"task-file length {len(pool) if isinstance(pool, list) else 'n/a'} "
            f"does not match manifest num_total_tasks={manifest.get('num_total_tasks')}"
        )
    identities: Dict[str, Any] = {}
    for task in tasks:
        row = pool[task]
        if int(row.get("game")) != task:
            raise SmokeError(f"task-file game index {row.get('game')} != requested {task}")
        if str(row.get("split")) != "controller_dev":
            raise SmokeError(f"task {task} split={row.get('split')!r}, expected controller_dev")
        identities[str(task)] = {
            "task_id": row.get("task_id"),
            "layout_sha256": row.get("layout_sha256"),
            "goal": row.get("goal"),
            "start": row.get("start"),
            "split": row.get("split"),
        }
    # Do not read test.jsonl. Only the val_select file bytes are hashed here.
    val_select_path = MANIFEST_FILE.parent / "val_select.jsonl"
    val_select_sha = _sha256_file(val_select_path)
    expected_select_sha = (manifest.get("split_file_sha256") or {}).get("val_select")
    if expected_select_sha and val_select_sha != expected_select_sha:
        raise SmokeError(
            f"val_select.jsonl sha256 mismatch: file={val_select_sha} manifest={expected_select_sha}"
        )
    return {
        "manifest_path": str(MANIFEST_FILE),
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "pool_path": str(TASK_FILE),
        "pool_sha256": pool_sha,
        "num_total_tasks": len(pool),
        "split": "val_select",
        "split_size": len(dev),
        "val_select_file": str(val_select_path),
        "val_select_sha256": val_select_sha,
        "test_split_read": False,
        "tasks": tasks,
        "task_identities": identities,
    }


# ---------------------------------------------------------------------------
# Model and v3 sidecar checks
# ---------------------------------------------------------------------------


def resolve_model_inputs(args: argparse.Namespace) -> Dict[str, Any]:
    report_path: Optional[Path] = None
    model_path: Optional[Path] = Path(args.model_path).expanduser().resolve() if args.model_path else None
    sidecar_path: Optional[Path] = Path(args.belief_sidecar).expanduser().resolve() if args.belief_sidecar else None
    report_meta: Dict[str, Any] = {}

    if args.rq12_report:
        report_path = _repo_path(args.rq12_report)
        report = _load_json(report_path)
        model_field = report.get("symbolic_model_path")
        sidecar_field = report.get("belief_sidecar_path")
        if str(report.get("eval_role") or "") != "development":
            raise SmokeError(
                f"RQ12 report eval_role={report.get('eval_role')!r}, expected 'development': {report_path}"
            )
        if not model_field:
            raise SmokeError(f"RQ12 report has no symbolic_model_path: {report_path}")
        report_model = _repo_path(str(model_field))
        report_sidecar = _repo_path(str(sidecar_field)) if sidecar_field else None
        if model_path and model_path.resolve() != report_model.resolve():
            raise SmokeError(
                f"--model-path {model_path} disagrees with report symbolic_model_path {report_model}"
            )
        if sidecar_path and report_sidecar and sidecar_path.resolve() != report_sidecar.resolve():
            raise SmokeError(
                f"--belief-sidecar {sidecar_path} disagrees with report belief_sidecar_path {report_sidecar}"
            )
        model_path = model_path or report_model
        sidecar_path = sidecar_path or report_sidecar
        prov = report.get("provenance") or {}
        report_sha = _sha256_file(report_path)
        expected_model_sha = prov.get("symbolic_model_sha256")
        if expected_model_sha:
            got = _sha256_file(model_path)
            if got != expected_model_sha:
                raise SmokeError(
                    f"report model sha256 mismatch: file={got} report={expected_model_sha}"
                )
        induction = report.get("induction") or {}
        calls = (induction.get("llm_usage") or {}).get("calls")
        runtime = (report.get("belief_residual_meta") or {}).get("stats", {}).get("runtime") or {}
        if runtime.get("patch_exceptions") not in (None, 0):
            raise SmokeError(
                f"RQ12 report is not clean: belief patch_exceptions={runtime.get('patch_exceptions')}"
            )
        report_meta = {
            "report_path": str(report_path),
            "report_sha256": report_sha,
            "eval_role": report.get("eval_role"),
            "induction_llm_calls": calls,
            "belief_patch_exceptions": runtime.get("patch_exceptions"),
            "reported_model_sha256": expected_model_sha,
            "reported_sidecar_sha256": prov.get("belief_sidecar_sha256"),
        }
        verified_hashes: Dict[str, str] = {}
        for key in (
            "train_sha256",
            "val_repair_sha256",
            "val_select_sha256",
            "development_eval_sha256",
        ):
            for raw_path, expected in (prov.get(key) or {}).items():
                file_path = _repo_path(str(raw_path))
                if not file_path.exists():
                    raise SmokeError(f"RQ12 report {key} file missing: {file_path}")
                got = _sha256_file(file_path)
                if got != str(expected):
                    raise SmokeError(
                        f"RQ12 report {key} mismatch for {file_path}: file={got} report={expected}"
                    )
                verified_hashes[str(file_path)] = got
        report_meta["verified_file_hashes"] = verified_hashes

    if model_path is None:
        raise SmokeError("provide --rq12-report or --model-path")
    if not model_path.exists():
        raise SmokeError(f"model not found: {model_path}")

    sidecar_version: Optional[str] = None
    sidecar_sha: Optional[str] = None
    if sidecar_path is not None:
        if not sidecar_path.exists():
            raise SmokeError(f"belief sidecar not found: {sidecar_path}")
        sidecar_meta = _load_json(sidecar_path)
        sidecar_version = str(sidecar_meta.get("version") or "")
        if sidecar_version != SIDECAR_VERSION:
            raise SmokeError(
                f"refusing sidecar {sidecar_path}: version={sidecar_version!r}, "
                f"required {SIDECAR_VERSION!r} (do not reuse v2-format sidecars)"
            )
        sidecar_sha = _sha256_file(sidecar_path)
        reported_sidecar_sha = report_meta.get("reported_sidecar_sha256")
        if reported_sidecar_sha and sidecar_sha != reported_sidecar_sha:
            raise SmokeError(
                f"report sidecar sha256 mismatch: file={sidecar_sha} report={reported_sidecar_sha}"
            )
    elif not args.allow_missing_sidecar:
        raise SmokeError(
            "a new belief_residual_v3 sidecar is required; pass --belief-sidecar or "
            "--rq12-report, or explicitly --allow-missing-sidecar for an interim base-model check"
        )

    code = model_path.read_text(encoding="utf-8")
    model_sha = _sha256_bytes(code.encode("utf-8"))
    model, error = load_model_from_code(code)
    if error or model is None:
        raise SmokeError(f"failed to load model {model_path}: {error}")

    return {
        "report": report_meta,
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "sidecar_path": str(sidecar_path) if sidecar_path else None,
        "sidecar_sha256": sidecar_sha,
        "sidecar_version": sidecar_version,
        "sidecar_required": not args.allow_missing_sidecar,
        "model_code": code,
        "model": model,
    }


def _fresh_world_model(model_code: str, sidecar_path: Optional[Path]) -> Any:
    model, error = load_model_from_code(model_code)
    if error or model is None:
        raise SmokeError(f"failed to load world model: {error}")
    if sidecar_path is not None:
        model = BeliefExecutableResidualWorldModel.load_sidecar(model, sidecar_path)
    return model


# ---------------------------------------------------------------------------
# Maze server locate/start (never rebuilds splits, never kills a listener)
# ---------------------------------------------------------------------------


def _pool_url(env_server_base: str) -> str:
    base = env_server_base.rstrip("/")
    if base.endswith("/maze"):
        base = base[: -len("/maze")]
    return f"{base}/maze/pool_info"


def _port_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _fetch_pool(url: str, timeout_s: float = 3.0) -> Dict[str, Any]:
    import requests

    session = requests.Session()
    session.trust_env = False
    response = session.get(url, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise SmokeError(f"{url} did not return a JSON object")
    return payload


def ensure_maze_server(env_server_base: str, *, allow_start: bool) -> Dict[str, Any]:
    pool_url = _pool_url(env_server_base)
    server_meta: Dict[str, Any] = {
        "server_base": env_server_base,
        "pool_url": pool_url,
        "started_by_smoke": False,
        "pid": None,
        "log": str(SERVER_LOG),
    }
    try:
        payload = _fetch_pool(pool_url)
        server_meta.update(payload)
        return server_meta
    except Exception as first_exc:
        if not allow_start:
            raise SmokeError(f"Maze server unreachable and --no-start-server set: {first_exc}")

    if not PATCH_ROOT.exists():
        raise SmokeError(f"patched frozen Maze package missing: {PATCH_ROOT}")
    if not TASK_FILE.exists():
        raise SmokeError(f"frozen task file missing: {TASK_FILE}")
    port = 43115
    host = "127.0.0.1"
    if _port_open(host, port):
        raise SmokeError(
            f"port {host}:{port} is occupied but /maze/pool_info failed; refusing to kill another service"
        )
    python = Path(os.environ.get("MAZE_SERVER_PYTHON", str(DEFAULT_LMRL_PYTHON)))
    if not python.exists():
        raise SmokeError(f"Maze server python not found: {python} (set MAZE_SERVER_PYTHON)")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PATCH_ROOT)
    env["MAZE_TASK_FILE"] = str(TASK_FILE)
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SERVER_LOG.open("ab") as log:
        proc = subprocess.Popen(
            [
                str(python),
                "-c",
                "import uvicorn; uvicorn.run('agentenv_lmrlgym:app', "
                "host='127.0.0.1', port=43115, log_level='warning')",
            ],
            cwd=str(PATCH_ROOT),
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    server_meta.update({"started_by_smoke": True, "pid": proc.pid})
    deadline = time.time() + 30.0
    last_exc: Optional[BaseException] = None
    while time.time() < deadline:
        time.sleep(0.5)
        if proc.poll() is not None:
            raise SmokeError(
                f"Maze server exited during startup (code={proc.returncode}); see {SERVER_LOG}"
            )
        try:
            payload = _fetch_pool(pool_url, timeout_s=2.0)
            server_meta.update(payload)
            return server_meta
        except Exception as exc:  # noqa: PERF203 - short bounded startup poll
            last_exc = exc
    raise SmokeError(f"Maze server failed to start within 30s ({last_exc}); see {SERVER_LOG}")


def verify_server_pool(server_meta: Dict[str, Any], split_meta: Dict[str, Any]) -> None:
    got = server_meta.get("pool_sha256")
    expected = split_meta["pool_sha256"]
    if got != expected:
        raise SmokeError(f"live server pool_sha256 mismatch: server={got} manifest={expected}")
    num = int(server_meta.get("num_tasks") or 0)
    if num != int(split_meta["num_total_tasks"]):
        raise SmokeError(f"live server num_tasks={num}, expected {split_meta['num_total_tasks']}")
    tasks = server_meta.get("tasks") or []
    by_game = {int(t.get("game")): t for t in tasks if isinstance(t, dict)}
    for task in split_meta["tasks"]:
        row = by_game.get(task)
        if row is None:
            raise SmokeError(f"live server does not expose game {task}")
        expected_layout = split_meta["task_identities"][str(task)]["layout_sha256"]
        if row.get("layout_sha256") != expected_layout:
            raise SmokeError(
                f"live server layout mismatch for game {task}: "
                f"server={row.get('layout_sha256')} manifest={expected_layout}"
            )


# ---------------------------------------------------------------------------
# Bounded real rollout
# ---------------------------------------------------------------------------


class _NullLLM:
    """Zero-call stand-in used only by the pure_wm controller."""

    def get_usage(self) -> Dict[str, int]:
        return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def generate(self, *args: Any, **kwargs: Any) -> str:
        raise RuntimeError("pure_wm smoke made an unexpected LLM call")


def _merge_usage(usages: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in usages:
        for key in out:
            out[key] += int((usage or {}).get(key, 0) or 0)
    return out


def run_smoke(
    *,
    model_code: str,
    sidecar_path: Optional[Path],
    server_base: str,
    tasks: List[int],
    workers: int,
    selector_mode: str,
    llm_model: str,
    seed: int,
    max_steps: int,
    planning_horizon: int,
    beam_width: int,
    data_len: int,
    run_id: str,
) -> Dict[str, Any]:
    from patchworld.inducer_llm_client import LLMClient

    n_workers = max(1, min(int(workers), len(tasks)))
    bundles: List[Dict[str, Any]] = []
    for slot in range(n_workers):
        task_obj, client = _make_env_client(
            MAZE_ENV, env_server_base=server_base, data_len=data_len
        )
        llm = _NullLLM() if selector_mode == "pure_wm" else LLMClient(model=llm_model, seed=seed)
        agent = WorldModelAgent(
            MAZE_ENV,
            llm,
            _fresh_world_model(model_code, sidecar_path),
            max_steps=max_steps,
            planning_horizon=planning_horizon,
            beam_width=beam_width,
            selector_mode=selector_mode,
        )
        bundles.append(
            {"slot": slot, "task_obj": task_obj, "client": client, "agent": agent, "llm": llm}
        )

    slot_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    for bundle in bundles:
        slot_q.put(bundle)
    episodes: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    errors: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def _job(item: Tuple[int, int]) -> None:
        pos, task_idx = item
        bundle = slot_q.get()
        slot = int(bundle["slot"])
        try:
            episode = run_episode(
                bundle["agent"], bundle["client"], task_idx, max_steps=max_steps, verbose=False
            )
            episode["episode_id"] = f"{run_id}-t{task_idx}-w{slot}"
            episode["worker_slot"] = slot
            episode["llm_usage"] = (
                bundle["llm"].get_usage() if hasattr(bundle["llm"], "get_usage") else {}
            )
            with lock:
                episodes[pos] = episode
                if episode.get("env_error"):
                    errors.append(
                        {
                            "task_idx": task_idx,
                            "worker_slot": slot,
                            "step": episode.get("env_error_step"),
                            "error": episode.get("env_error"),
                        }
                    )
        except Exception as exc:
            with lock:
                errors.append(
                    {
                        "task_idx": task_idx,
                        "worker_slot": slot,
                        "type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
        finally:
            slot_q.put(bundle)

    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_job, list(enumerate(tasks))))
    finally:
        for bundle in bundles:
            client = bundle["client"]
            if hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass

    final_episodes = [ep for ep in episodes if ep is not None]
    stats = _merge_usage([bundle["llm"].get_usage() for bundle in bundles])
    residual_stats = None
    if bundles:
        wm = getattr(bundles[0]["agent"], "world_model", None)
        residual_stats = getattr(wm, "residual_stats", None)
    return {
        "workers": n_workers,
        "episodes": final_episodes,
        "errors": errors,
        "llm_usage": stats,
        "residual_stats": residual_stats,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Development-only frozen-Maze RQ3 smoke")
    parser.add_argument("--rq12-report", default=None, help="Clean RQ12 pilot report JSON.")
    parser.add_argument("--model-path", default=None, help="Generated world-model .py (overrides report).")
    parser.add_argument("--belief-sidecar", default=None, help="New belief_residual_v3 sidecar JSON.")
    parser.add_argument(
        "--allow-missing-sidecar",
        action="store_true",
        help="Interim base-model-only check; records sidecar_required=false. Never accepts a v2 sidecar.",
    )
    parser.add_argument("--tasks", default="54,55", help="Comma-separated val_select dev task ids.")
    parser.add_argument("--workers", type=int, default=2, help="Worker slots (one fresh env session each).")
    parser.add_argument(
        "--selector-mode",
        default="pure_wm",
        choices=["pure_wm", "hybrid_gated", "llm"],
        help="pure_wm makes zero LLM calls (default for the zero-cost smoke).",
    )
    parser.add_argument("--llm-model", default="deepseek-ai/DeepSeek-V4-Flash-0731")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3, help="Hard-capped at 3 for this smoke.")
    parser.add_argument("--planning-horizon", type=int, default=3)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--data-len", type=int, default=272)
    parser.add_argument("--env-server-base", default=DEFAULT_SERVER_BASE[MAZE_ENV])
    parser.add_argument("--no-start-server", action="store_true", help="Fail if the server is not already up.")
    parser.add_argument("--output-dir", default=None, help="Run directory; defaults to a fresh pilot directory.")
    parser.add_argument("--preflight-only", action="store_true", help="Validate model/splits/pool, then exit.")
    return parser.parse_args()


def _source_state() -> Dict[str, Any]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        diff = subprocess.check_output(
            ["git", "diff", "HEAD", "--", "patchworld", "scripts", "tests"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return {
            "revision": revision,
            "worktree_patch_sha256": _sha256_bytes(diff),
            "worktree_dirty": bool(status.strip()),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    args = parse_args()
    if args.max_steps < 1 or args.max_steps > MAX_SMOKE_STEPS:
        raise SmokeError(f"--max-steps must be in [1, {MAX_SMOKE_STEPS}] for this smoke")
    tasks = _parse_tasks(args.tasks)
    if len(tasks) > 2:
        raise SmokeError(f"this smoke allows at most two dev tasks, got {tasks}")
    if args.selector_mode != "pure_wm":
        os.environ["PATCHWORLD_LLM_CACHE"] = "0"
        os.environ["PATCHWORLD_LLM_MAX_RETRIES"] = "0"

    model_inputs = resolve_model_inputs(args)
    split_meta = validate_dev_tasks(tasks)
    server_meta = ensure_maze_server(args.env_server_base, allow_start=not args.no_start_server)
    verify_server_pool(server_meta, split_meta)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"rq3dev-{stamp}-{os.getpid()}"
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "artifacts/patchworld/pilots" / f"rq3dev.{stamp}.{os.getpid()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "kind": "rq3_dev_integration_smoke",
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "argv": list(sys.argv),
        "cwd": str(Path.cwd()),
        "source": _source_state(),
        "script": {"path": str(Path(__file__).resolve()), "sha256": _sha256_file(Path(__file__).resolve())},
        "env": MAZE_ENV,
        "split": split_meta,
        "model": {
            "path": model_inputs["model_path"],
            "sha256": model_inputs["model_sha256"],
        },
        "sidecar": {
            "path": model_inputs["sidecar_path"],
            "sha256": model_inputs["sidecar_sha256"],
            "version": model_inputs["sidecar_version"],
            "required": model_inputs["sidecar_required"],
        },
        "rq12_report": model_inputs["report"],
        "server": {
            key: server_meta.get(key)
            for key in (
                "server_base",
                "pool_url",
                "pool_sha256",
                "num_tasks",
                "started_by_smoke",
                "pid",
                "log",
            )
        },
        "planner": {
            "selector_mode": args.selector_mode,
            "llm_model": args.llm_model if args.selector_mode != "pure_wm" else None,
            "seed": args.seed,
            "max_steps": args.max_steps,
            "planning_horizon": args.planning_horizon,
            "beam_width": args.beam_width,
            "workers_requested": args.workers,
        },
        "limits": {
            "dev_only": True,
            "tasks": tasks,
            "max_steps_per_task": MAX_SMOKE_STEPS,
            "locked_test_read": False,
            "training_or_score_table_written": False,
            "llm_calls_hard_bound_tasks_x_steps": len(tasks) * args.max_steps,
        },
        "preflight": {"passed": True},
    }

    if args.preflight_only:
        report["preflight"]["note"] = "preflight-only: no env session or rollout created"
        report["passed"] = True
        (out_dir / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[rq3-smoke] PREFLIGHT PASS {out_dir / 'run.json'}")
        print(
            f"[rq3-smoke] pool_sha256={split_meta['pool_sha256']} tasks={tasks} "
            f"sidecar={report['sidecar']['version']} server_started={report['server']['started_by_smoke']}"
        )
        return 0

    if args.selector_mode != "pure_wm":
        print(
            f"[rq3-smoke] bounded paid rollout: tasks={tasks} max_steps={args.max_steps} "
            f"hard_call_cap<={len(tasks) * args.max_steps} model={args.llm_model}"
        )
    else:
        print(f"[rq3-smoke] zero-LLM pure_wm rollout: tasks={tasks} max_steps={args.max_steps}")

    rollout = run_smoke(
        model_code=model_inputs["model_code"],
        sidecar_path=Path(model_inputs["sidecar_path"]) if model_inputs["sidecar_path"] else None,
        server_base=args.env_server_base,
        tasks=tasks,
        workers=args.workers,
        selector_mode=args.selector_mode,
        llm_model=args.llm_model,
        seed=args.seed,
        max_steps=args.max_steps,
        planning_horizon=args.planning_horizon,
        beam_width=args.beam_width,
        data_len=max(args.data_len, split_meta["num_total_tasks"]),
        run_id=run_id,
    )
    report["rollout"] = rollout

    got = sorted(int(ep.get("task_idx", -1)) for ep in rollout["episodes"])
    if got != sorted(tasks):
        report["passed"] = False
        report["failure"] = f"episode task ids {got} != planned {sorted(tasks)}"
    elif rollout["errors"]:
        report["passed"] = False
        report["failure"] = "rollout errors present"
    elif any(ep.get("env_error") for ep in rollout["episodes"]):
        report["passed"] = False
        report["failure"] = "env_error present"
    elif args.selector_mode == "pure_wm" and int(rollout["llm_usage"].get("calls", 0)) != 0:
        report["passed"] = False
        report["failure"] = f"pure_wm made {rollout['llm_usage'].get('calls')} LLM calls"
    elif args.selector_mode != "pure_wm":
        calls = int(rollout["llm_usage"].get("calls", 0))
        call_cap = len(tasks) * args.max_steps
        fallbacks = sum(
            int((ep.get("agent_stats") or {}).get("selector_fallbacks", 0) or 0)
            + int((ep.get("agent_stats") or {}).get("agent_fallbacks", 0) or 0)
            for ep in rollout["episodes"]
        )
        if calls <= 0:
            report["passed"] = False
            report["failure"] = "LLM controller made no calls"
        elif calls > call_cap:
            report["passed"] = False
            report["failure"] = f"LLM calls={calls} exceeded hard cap {call_cap}"
        elif fallbacks:
            report["passed"] = False
            report["failure"] = f"LLM fallback count={fallbacks} (controller did not complete a call)"
        else:
            report["passed"] = True
    elif model_inputs["sidecar_path"] and rollout.get("residual_stats"):
        runtime = (rollout["residual_stats"] or {}).get("runtime") or {}
        if int(runtime.get("patch_exceptions", 0) or 0) != 0:
            report["passed"] = False
            report["failure"] = f"sidecar patch_exceptions={runtime.get('patch_exceptions')}"
        else:
            report["passed"] = True
    else:
        report["passed"] = True

    (out_dir / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    evidence = {
        "run": str(out_dir / "run.json"),
        "passed": report.get("passed"),
        "failure": report.get("failure"),
        "pool_sha256": split_meta["pool_sha256"],
        "tasks": tasks,
        "workers": rollout["workers"],
        "episode_ids": [ep.get("episode_id") for ep in rollout["episodes"]],
        "task_idx": [ep.get("task_idx") for ep in rollout["episodes"]],
        "worker_slots": [ep.get("worker_slot") for ep in rollout["episodes"]],
        "terminations": [ep.get("termination_reason") for ep in rollout["episodes"]],
        "env_errors": [ep.get("env_error") for ep in rollout["episodes"]],
        "llm_usage": rollout["llm_usage"],
        "server_started_by_smoke": report["server"]["started_by_smoke"],
    }
    print("[rq3-smoke] " + ("PASS" if report.get("passed") else "FAIL") + " " + json.dumps(evidence))
    return 0 if report.get("passed") else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SmokeError as exc:
        print(f"[rq3-smoke] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
