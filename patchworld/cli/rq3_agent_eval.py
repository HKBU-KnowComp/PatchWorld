from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from patchworld.belief_residual import BeliefExecutableResidualWorldModel
from patchworld.inducer_llm_client import LLMClient
from patchworld.residual_memory import EpisodicResidualWorldModel
from patchworld.world_model_agent import BaseAgent, WorldModelAgent, _make_env_client, run_episode
from patchworld.worldmodel_data import Trajectory, load_trajectories
from patchworld.worldmodel_evaluator import summarize_live_prediction_curve
from patchworld.worldmodel_validator import load_model_from_code


def _summarize(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not episodes:
        return {"n": 0, "success_rate": 0.0, "mean_reward": 0.0, "mean_progression": 0.0, "mean_steps": 0.0}
    n = len(episodes)
    success_rate = sum(1 for e in episodes if bool(e.get("success"))) / float(n)
    mean_reward = sum(float(e.get("total_reward", 0.0)) for e in episodes) / float(n)
    mean_prog = sum(float(e.get("progression", 0.0)) for e in episodes) / float(n)
    mean_steps = sum(int(e.get("steps", 0)) for e in episodes) / float(n)
    first = episodes[0]
    env_error_tasks = sorted(int(e.get("task_idx", -1)) for e in episodes if e.get("env_error"))
    out = {
        "n": n,
        "success_rate": round(success_rate, 4),
        "mean_reward": round(mean_reward, 4),
        "mean_progression": round(mean_prog, 4),
        "mean_steps": round(mean_steps, 2),
        "method": first.get("method"),
        "controller": first.get("controller"),
        "world_model": first.get("world_model"),
        "search_budget": first.get("search_budget"),
        "max_steps": first.get("max_steps"),
        "env_cap": first.get("env_cap"),
        "n_env_errors": len(env_error_tasks),
        "env_error_tasks": env_error_tasks,
        # An infrastructure failure must never be laundered into an ordinary
        # scored outcome. Keep the count visible even though run_episode still
        # returns partial reward/success fields on the row.
        "n_env_error_successes": sum(1 for e in episodes if e.get("env_error") and e.get("success")),
        "summary_valid": len(env_error_tasks) == 0,
        "n_action_coercions": sum(int(e.get("n_action_coercions", 0) or 0) for e in episodes),
        "n_agent_fallbacks": sum(int(e.get("n_agent_fallbacks", 0) or 0) for e in episodes),
        "termination_reasons": {},
    }
    for e in episodes:
        reason = str(e.get("termination_reason") or "unknown")
        out["termination_reasons"][reason] = out["termination_reasons"].get(reason, 0) + 1
    return out


def _summarize_selection(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate E4 selector diagnostics with explicit step/episode denominators."""
    rows = [e.get("selection_metrics") for e in episodes if isinstance(e.get("selection_metrics"), dict)]
    if not rows:
        return {
            "n_episodes": len(episodes),
            "selector_mode": None,
            "candidate_protocol": None,
            "n_selection_steps": 0,
            "n_override_eligible_steps": 0,
            "n_override_steps": 0,
            "override_rate": None,
            "n_wm_prediction_steps": 0,
            "n_thin_pool_steps": 0,
            "n_override_episodes": 0,
            "n_override_episode_successes": 0,
            "override_episode_success_rate": None,
            "success_rate_when_override": None,
        }
    eligible = sum(int(r.get("n_override_eligible_steps", 0) or 0) for r in rows)
    overrides = sum(int(r.get("n_override_steps", 0) or 0) for r in rows)
    override_eps = sum(int(r.get("n_override_episodes", 0) or 0) for r in rows)
    override_ep_success = sum(
        1 for r in rows if int(r.get("n_override_episodes", 0) or 0) > 0 and r.get("override_episode_success")
    )
    return {
        "n_episodes": len(episodes),
        "selector_mode": rows[0].get("selector_mode"),
        "candidate_protocol": rows[0].get("candidate_protocol"),
        "n_selection_steps": sum(int(r.get("n_selection_steps", 0) or 0) for r in rows),
        "n_override_eligible_steps": eligible,
        "n_override_steps": overrides,
        "override_rate": (round(overrides / float(eligible), 4) if eligible else None),
        "n_wm_prediction_steps": sum(int(r.get("n_wm_prediction_steps", 0) or 0) for r in rows),
        "n_thin_pool_steps": sum(int(r.get("n_thin_pool_steps", 0) or 0) for r in rows),
        "n_override_episodes": override_eps,
        "n_override_episode_successes": override_ep_success,
        "override_episode_success_rate": (
            round(override_ep_success / float(override_eps), 4) if override_eps else None
        ),
        "success_rate_when_override": (
            round(override_ep_success / float(override_eps), 4) if override_eps else None
        ),
    }


def _assert_complete_arm(arm_name: str, episodes: List[Dict[str, Any]], task_indices: List[int]) -> None:
    """Fail closed unless an arm has exactly one outcome per planned task id.

    The audit found that a partial, duplicated, or stale arm could still pass as
    "paired": the join dropped missing ids, a duplicate reference id reused one
    baseline outcome, and external accepted ``n_paired >= 1``. Both runners now
    call this before any summary or paired test is written.
    """
    planned = [int(x) for x in task_indices]
    planned_set = set(planned)
    got = [int(e.get("task_idx", -1)) for e in episodes]
    counts = Counter(got)
    duplicates = sorted(t for t, c in counts.items() if c > 1)
    missing = sorted(planned_set - set(counts))
    extra = sorted(set(counts) - planned_set)
    if duplicates or missing or extra:
        raise SystemExit(
            f"[strict-arm] {arm_name} is not a complete paired arm: "
            f"planned={len(planned)} got={len(got)} duplicates={duplicates[:5]} "
            f"missing={missing[:5]} extra={extra[:5]}"
        )


def _paired_comparison(
    wm_episodes: List[Dict[str, Any]],
    base_episodes: List[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Strict paired McNemar & bootstrap 95% CI on success, progression, and reward.

    ``strict=True`` refuses to produce a "paired" result unless both arms cover
    exactly the same unique task ids. Before this check the join silently
    dropped missing ids, reused a duplicate baseline outcome, and external
    accepted ``n_paired >= 1``. Rows carrying ``env_error`` are infrastructure
    failures, not task outcomes: they are excluded from the paired statistics
    and reported separately so they cannot masquerade as wins or losses.
    """

    def _index(episodes: List[Dict[str, Any]]) -> Tuple[Dict[int, Dict[str, Any]], List[int]]:
        index: Dict[int, Dict[str, Any]] = {}
        duplicates: List[int] = []
        for ep in episodes:
            tid = int(ep["task_idx"])
            if tid in index:
                duplicates.append(tid)
            index[tid] = ep
        return index, sorted(set(duplicates))

    wm_map, wm_duplicates = _index(wm_episodes)
    base_map, base_duplicates = _index(base_episodes)
    wm_ids, base_ids = set(wm_map), set(base_map)
    only_wm = sorted(wm_ids - base_ids)
    only_base = sorted(base_ids - wm_ids)

    pairing_errors: List[str] = []
    if wm_duplicates:
        pairing_errors.append(f"duplicate world-model task_idx={wm_duplicates[:5]}")
    if base_duplicates:
        pairing_errors.append(f"duplicate baseline task_idx={base_duplicates[:5]}")
    if only_wm:
        pairing_errors.append(f"baseline missing task_idx={only_wm[:5]}")
    if only_base:
        pairing_errors.append(f"world-model missing task_idx={only_base[:5]}")
    if strict and pairing_errors:
        raise SystemExit(
            "[paired] comparison refused (strict): " + "; ".join(pairing_errors)
        )

    common = sorted(wm_ids & base_ids)
    all_pairs = [(wm_map[tid], base_map[tid]) for tid in common]
    clean_pairs = [
        (w, b)
        for w, b in all_pairs
        if not w.get("env_error") and not b.get("env_error")
    ]
    env_error_wm = sorted(int(w["task_idx"]) for w, _ in all_pairs if w.get("env_error"))
    env_error_base = sorted(int(b["task_idx"]) for _, b in all_pairs if b.get("env_error"))
    pairing_meta: Dict[str, Any] = {
        "n_planned": len(wm_ids | base_ids),
        "n_common": len(common),
        "strict": bool(strict),
        "strict_passed": not pairing_errors,
        "duplicate_ids_wm": wm_duplicates,
        "duplicate_ids_base": base_duplicates,
        "missing_in_base": only_wm,
        "missing_in_wm": only_base,
        "n_env_errors_wm": len(env_error_wm),
        "n_env_errors_base": len(env_error_base),
        "env_error_tasks_wm": env_error_wm,
        "env_error_tasks_base": env_error_base,
        "n_pairs_excluded_env_error": len(all_pairs) - len(clean_pairs),
    }

    n = len(clean_pairs)
    if n == 0:
        return {
            "n_paired": 0,
            "paired_meta": pairing_meta,
            "error": "no clean pairs after excluding env_error rows",
        }
    paired_eps = clean_pairs

    pairs = [(bool(w.get("success")), bool(b.get("success"))) for w, b in paired_eps]
    wm_wins = sum(1 for w, b in pairs if w and not b)
    base_wins = sum(1 for w, b in pairs if b and not w)
    both_win = sum(1 for w, b in pairs if w and b)
    both_fail = sum(1 for w, b in pairs if not w and not b)
    diffs = [(1.0 if w else 0.0) - (1.0 if b else 0.0) for w, b in pairs]
    mean_diff = sum(diffs) / float(n)

    prog_diffs = [float(w.get("progression", 0.0)) - float(b.get("progression", 0.0)) for w, b in paired_eps]
    rew_diffs = [float(w.get("total_reward", 0.0)) - float(b.get("total_reward", 0.0)) for w, b in paired_eps]
    mean_prog_diff = sum(prog_diffs) / float(n)
    mean_rew_diff = sum(rew_diffs) / float(n)

    # Exact two-sided binomial p-value on discordant pairs (McNemar exact test)
    m = wm_wins + base_wins
    if m == 0:
        mcnemar_p = 1.0
    else:
        k = min(wm_wins, base_wins)
        tail = sum(math.comb(m, i) for i in range(0, k + 1)) / float(2**m)
        mcnemar_p = min(1.0, 2.0 * tail)

    rnd = random.Random(seed)
    boot_succ: List[float] = []
    boot_prog: List[float] = []
    boot_rew: List[float] = []
    for _ in range(n_boot):
        idxs = [rnd.randrange(n) for _ in range(n)]
        boot_succ.append(sum(diffs[i] for i in idxs) / float(n))
        boot_prog.append(sum(prog_diffs[i] for i in idxs) / float(n))
        boot_rew.append(sum(rew_diffs[i] for i in idxs) / float(n))
    boot_succ.sort()
    boot_prog.sort()
    boot_rew.sort()
    lo_i, hi_i = int(0.025 * n_boot), int(0.975 * n_boot)

    return {
        "n_paired": n,
        "paired_meta": pairing_meta,
        "mean_success_diff": round(mean_diff, 4),
        "bootstrap_95ci": [round(boot_succ[lo_i], 4), round(boot_succ[hi_i], 4)],
        "mean_progression_diff": round(mean_prog_diff, 4),
        "progression_bootstrap_95ci": [round(boot_prog[lo_i], 4), round(boot_prog[hi_i], 4)],
        "mean_reward_diff": round(mean_rew_diff, 4),
        "reward_bootstrap_95ci": [round(boot_rew[lo_i], 4), round(boot_rew[hi_i], 4)],
        "wm_only_wins": wm_wins,
        "baseline_only_wins": base_wins,
        "both_succeed": both_win,
        "both_fail": both_fail,
        "mcnemar_exact_p": round(mcnemar_p, 6),
    }


def _load_manifest_task_indices(manifest_path: Path, split_name: str = "locked_test") -> List[int]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split_name in payload and isinstance(payload[split_name], dict):
        raw = payload[split_name].get("task_idx") or []
        return [int(x) for x in raw]
    if split_name in payload and isinstance(payload[split_name], list):
        return [int(x) for x in payload[split_name]]
    splits_sec = payload.get("splits")
    if isinstance(splits_sec, dict) and split_name in splits_sec:
        entry = splits_sec[split_name]
        if isinstance(entry, list):
            return [int(x) for x in entry]
        if isinstance(entry, dict) and isinstance(entry.get("task_idx"), list):
            return [int(x) for x in entry["task_idx"]]
    if "test_items" in payload and isinstance(payload["test_items"], list):
        items = payload["test_items"]
        if split_name == "test_collected":
            items = [it for it in items if it.get("collected", True)]
        return [int(it.get("task_idx", it.get("seed", i))) for i, it in enumerate(items)]
    if "task_indices" in payload and isinstance(payload["task_indices"], list):
        return [int(x) for x in payload["task_indices"]]
    raise SystemExit(f"Could not find split '{split_name}.task_idx' in manifest: {manifest_path}")


# BALROG release environments use seed numbers (base 1800) as their task ids and
# a separate `data_release/<env>/task_manifest.json` shape. The adapter will
# silently synthesize a seed (1800 + idx) for an id outside the release pool, so
# a mismatched manifest must be rejected before any live episode is launched.
BALROG_ENV_ALIASES: Dict[str, str] = {
    "crafter": "crafter",
    "balrog_crafter": "crafter",
    "babaisai": "babaisai",
    "balrog_babaisai": "babaisai",
    "babaisyou": "babaisai",
    "baba_is_you": "babaisai",
    "balrog_babyai": "babyai",
    "babyai_text": "babyai",
}


def _balrog_release_env(env: str) -> Optional[str]:
    return BALROG_ENV_ALIASES.get(str(env or "").strip().lower())


def _manifest_env_matches(declared: Any, env: str) -> bool:
    declared_l = str(declared or "").strip().lower()
    if not declared_l:
        return True
    balrog = _balrog_release_env(env)
    if balrog is not None:
        return declared_l == balrog
    return declared_l == str(env or "").strip().lower()


def _balrog_seed_domain(payload: Dict[str, Any], manifest_path: Path) -> set:
    items = payload.get("test_items")
    if not isinstance(items, list) or not items:
        raise SystemExit(
            f"[manifest] BALROG manifest has no `test_items` seed domain: {manifest_path}"
        )
    domain: set = set()
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise SystemExit(f"[manifest] BALROG test_items[{i}] is not an object: {manifest_path}")
        raw = item.get("task_idx", item.get("seed"))
        try:
            domain.add(int(raw))
        except (TypeError, ValueError):
            raise SystemExit(
                f"[manifest] BALROG test_items[{i}] has no integer task_idx/seed: {manifest_path}"
            )
    return domain


def resolve_live_task_selection(
    manifest_path: Path,
    split_name: str,
    num_tasks: int,
    *,
    env: str,
    task_start: int = 0,
    n_available: Optional[int] = None,
    require_exact: bool = True,
) -> Dict[str, Any]:
    """Resolve one unique ordered live task list, failing closed on drift.

    This is the single resolver both runners use. It rejects duplicate or
    negative manifest ids, a manifest whose declared ``env`` does not match the
    run, BALROG ids outside the release seed domain, ids the environment pool
    cannot serve, and (when ``require_exact``) a request for more tasks than the
    split contains. The old external runner silently sliced and the old RQ3
    runner silently filtered invalid ids, so the two could launch different
    tasks from the same manifest.
    """
    try:
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[manifest] cannot parse {manifest_path}: {exc}")
    if not isinstance(payload, dict):
        raise SystemExit(f"[manifest] expected a JSON object: {manifest_path}")
    declared_env = payload.get("env")
    if declared_env is not None and not _manifest_env_matches(declared_env, env):
        raise SystemExit(
            f"[manifest] env mismatch: manifest={declared_env!r} run={env!r} ({manifest_path})"
        )
    # `babyai` exists both as an AgentGym env (locked_test, id < pool size) and as
    # a BALROG release env (seed_layout, ids around 1800). Without this structural
    # check the shared name would let an AgentGym run consume BALROG seeds.
    if (
        _balrog_release_env(env) is None
        and isinstance(payload.get("seed_layout"), dict)
    ):
        raise SystemExit(
            f"[manifest] {manifest_path} is a BALROG release manifest (seed_layout) "
            f"but run env={env!r} is not a BALROG environment"
        )

    pool = _load_manifest_task_indices(Path(manifest_path), split_name=split_name)
    if not pool:
        raise SystemExit(f"[manifest] split {split_name!r} is empty: {manifest_path}")
    counts = Counter(pool)
    duplicates = sorted(t for t, c in counts.items() if c > 1)
    if duplicates:
        raise SystemExit(
            f"[manifest] split {split_name!r} has duplicate task ids {duplicates[:10]}: {manifest_path}"
        )
    negative = [t for t in pool if t < 0]
    if negative:
        raise SystemExit(
            f"[manifest] split {split_name!r} has negative task ids {negative[:10]}: {manifest_path}"
        )

    if _balrog_release_env(env) is not None:
        domain = _balrog_seed_domain(payload, Path(manifest_path))
        outside = [t for t in pool if t not in domain]
        if outside:
            raise SystemExit(
                f"[manifest] BALROG ids {outside[:10]} are outside the release seed domain "
                f"(the adapter would synthesize a different seed): {manifest_path}"
            )

    start = int(task_start or 0)
    if start < 0:
        raise SystemExit(f"[manifest] task_start must be >= 0, got {start}")
    remaining = pool[start:]
    requested = int(num_tasks or 0)
    if requested > 0:
        selected = remaining[:requested]
        if require_exact and len(selected) != requested:
            raise SystemExit(
                f"[manifest] split {split_name!r} has {len(remaining)} tasks after "
                f"task_start={start}, need exactly {requested}: {manifest_path}"
            )
    else:
        selected = list(remaining)
    if not selected:
        raise SystemExit(
            f"[manifest] no live tasks selected: split={split_name!r} size={len(pool)} "
            f"start={start} requested={requested}: {manifest_path}"
        )
    if n_available is not None:
        unservable = [t for t in selected if not (0 <= int(t) < int(n_available))]
        if unservable:
            raise SystemExit(
                f"[manifest] task ids {unservable[:10]} are outside the environment pool "
                f"size {n_available}: {manifest_path}"
            )

    return {
        "task_indices": [int(t) for t in selected],
        "manifest_split_size": len(pool),
        "manifest_start": start,
        "manifest_requested": requested,
        "manifest_env": declared_env,
        "balrog_seed_domain_checked": _balrog_release_env(env) is not None,
    }


def _c2_env_key(env: Any) -> str:
    raw = str(env or "").strip().lower()
    return _balrog_release_env(raw) or raw


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_c2_induction_report(path: Path, *, env: str, model_sha256: str) -> Dict[str, Any]:
    """Load and identity-check a benchmark induction report (fail closed)."""
    if not path.exists():
        raise SystemExit(f"[c2] induction report not found: {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[c2] cannot parse induction report {path}: {exc}")
    if not isinstance(report, dict):
        raise SystemExit(f"[c2] induction report is not a JSON object: {path}")
    declared_env = report.get("env")
    if _c2_env_key(declared_env) != _c2_env_key(env):
        raise SystemExit(
            f"[c2] induction env mismatch: report={declared_env!r} run={env!r} ({path})"
        )
    prov = report.get("provenance")
    if not isinstance(prov, dict):
        raise SystemExit(f"[c2] induction report has no provenance object: {path}")
    report_model_sha = prov.get("symbolic_model_sha256")
    if report_model_sha != model_sha256:
        raise SystemExit(
            f"[c2] symbolic model mismatch: report={report_model_sha} run={model_sha256} ({path})"
        )
    return report


def _load_text_residual_evidence(
    path: Path,
    *,
    env: str,
    model_sha256: str,
) -> Dict[str, Any]:
    """Reconstruct the exact train subset used to build the Text-Res induction arm.

    The benchmark persists ``selected_train_indices`` into the sorted file load
    order plus per-file hashes. We replay that order, verify every hash and the
    recorded index digest, and refuse to build a residual wrapper if anything
    drifted. A residual memory built from a different train subset is a
    different method, not a C2 control.
    """
    report = _load_c2_induction_report(path, env=env, model_sha256=model_sha256)
    prov = report["provenance"]
    selected = prov.get("selected_train_indices")
    if not isinstance(selected, list) or not selected:
        raise SystemExit(
            f"[c2] induction report lacks non-empty provenance.selected_train_indices: {path}"
        )
    try:
        selected = [int(x) for x in selected]
    except (TypeError, ValueError):
        raise SystemExit(f"[c2] selected_train_indices is not an integer list: {path}")
    if len(set(selected)) != len(selected):
        raise SystemExit(f"[c2] selected_train_indices contains duplicates: {path}")
    if min(selected) < 0:
        raise SystemExit(f"[c2] selected_train_indices contains negative values: {path}")
    selected_sha = hashlib.sha256(json.dumps(selected).encode()).hexdigest()
    expected_sha = prov.get("selected_train_indices_sha256")
    if expected_sha != selected_sha:
        raise SystemExit(
            f"[c2] selected_train_indices_sha256 mismatch: report={expected_sha} "
            f"recomputed={selected_sha} ({path})"
        )
    train_size_used = report.get("train_size_used")
    if train_size_used is not None and int(train_size_used) != len(selected):
        raise SystemExit(
            f"[c2] train_size_used={train_size_used} != len(selected_train_indices)="
            f"{len(selected)} ({path})"
        )

    train_sha = prov.get("train_sha256")
    if not isinstance(train_sha, dict) or not train_sha:
        raise SystemExit(f"[c2] induction report lacks provenance.train_sha256: {path}")
    paths = sorted(Path(p) for p in train_sha.keys())
    train_glob = report.get("train_glob")
    if train_glob:
        on_disk = sorted(
            p for p in (Path(x) for x in glob(str(train_glob))) if p.is_file() and p.suffix == ".jsonl"
        )
        if [str(p) for p in on_disk] != [str(p) for p in paths]:
            raise SystemExit(
                f"[c2] induction train file set drifted from report: "
                f"report={[str(p) for p in paths][:3]}... disk={[str(p) for p in on_disk][:3]}... ({path})"
            )
    for p in paths:
        if not p.exists():
            raise SystemExit(f"[c2] induction train file missing: {p} ({path})")
        actual = _file_sha256(p)
        expected = str(train_sha[str(p)])
        if actual != expected:
            raise SystemExit(
                f"[c2] induction train file hash mismatch: {p} report={expected} actual={actual}"
            )
    trajectories: List[Trajectory] = load_trajectories(paths)
    if not trajectories:
        raise SystemExit(f"[c2] induction train files loaded zero trajectories: {path}")
    out_of_range = [i for i in selected if i >= len(trajectories)]
    if out_of_range:
        raise SystemExit(
            f"[c2] selected_train_indices outside loaded pool (n={len(trajectories)}): "
            f"{out_of_range[:5]} ({path})"
        )

    residual = report.get("residual_memory")
    config = residual.get("config") if isinstance(residual, dict) else None
    if not isinstance(config, dict):
        raise SystemExit(
            f"[c2] induction report has no residual_memory.config; it was not a Text-Res run: {path}"
        )
    for key in ("max_entries", "min_count", "min_confidence"):
        if key not in config:
            raise SystemExit(f"[c2] residual_memory.config missing {key!r}: {path}")
    try:
        clean_config = {
            "max_entries": int(config["max_entries"]),
            "min_count": int(config["min_count"]),
            "min_confidence": float(config["min_confidence"]),
        }
    except (TypeError, ValueError):
        raise SystemExit(f"[c2] residual_memory.config has non-numeric values: {path}")
    residual_stats = residual.get("stats")
    if isinstance(residual_stats, dict) and "train_trajectories" in residual_stats:
        if int(residual_stats["train_trajectories"]) != len(selected):
            raise SystemExit(
                f"[c2] residual_memory.stats.train_trajectories="
                f"{residual_stats['train_trajectories']} != len(selected_train_indices)="
                f"{len(selected)} ({path})"
            )

    selected_trajectories = [trajectories[i] for i in selected]
    return {
        "report": report,
        "report_sha256": _file_sha256(path),
        "train_paths": [str(p) for p in paths],
        "train_trajectories": selected_trajectories,
        "selected_train_indices": selected,
        "selected_train_indices_sha256": selected_sha,
        "residual_config": clean_config,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PatchWorld v2 RQ3 live-agent evaluation.")
    parser.add_argument("--env", required=True, help="Environment name (AgentGym or BALROG).")
    parser.add_argument("--model_path", required=True, help="Path to induced world model .py file.")
    parser.add_argument(
        "--belief_sidecar",
        default=None,
        help="Optional path to .belief_sidecar.json for BeliefExecutableResidualWorldModel.",
    )
    parser.add_argument(
        "--llm_model",
        default="deepseek-ai/DeepSeek-V4-Flash-0731",
        help="LLM model used by agent decision prompts at runtime.",
    )
    parser.add_argument(
        "--planning_horizon",
        type=int,
        default=3,
        help="Zero-LLM symbolic beam rollout horizon H (e.g. 1, 3, 5).",
    )
    parser.add_argument("--beam_width", type=int, default=4, help="Beam width for multi-step rollout.")
    parser.add_argument(
        "--selector_mode",
        default="hybrid_gated",
        choices=[
            "hybrid_gated",
            "llm",
            "pure_wm",
            "no_prediction",
            "fixed",
            "random",
            "alternate",
        ],
        help=(
            "Action-selection controller mode. `pure_wm` = zero selector LLM calls; "
            "`no_prediction` = LLM selector over the shared candidate pool with no WM "
            "predictions; `fixed` = proposer default; `random` = seeded uniform choice; "
            "`alternate` = normal predictive selection with a distinct selector LLM."
        ),
    )
    parser.add_argument(
        "--candidate_protocol",
        default=None,
        choices=["default", "shared"],
        help=(
            "Candidate pool protocol. `shared` omits belief-derived actions, "
            "valid-action templates, and precondition pruning; E4 controls force it. "
            "Any E4 control flag forces `shared`; otherwise defaults to `default`."
        ),
    )
    parser.add_argument(
        "--selector_llm_model",
        default=None,
        help="Distinct model for --selector_mode alternate (required for that arm).",
    )
    parser.add_argument(
        "--e4_controls",
        action="store_true",
        help=(
            "Run the E4 selector-isolation controls (no_prediction, fixed, random, "
            "alternate) on the exact same tasks, candidates, horizon, and seed."
        ),
    )
    parser.add_argument(
        "--no_prediction_control",
        action="store_true",
        help="Also run the no-prediction candidate-and-reranking selector control.",
    )
    parser.add_argument(
        "--fixed_selector_control",
        action="store_true",
        help="Also run the fixed (proposer-default) selector control.",
    )
    parser.add_argument(
        "--random_selector_control",
        action="store_true",
        help="Also run the seeded random selector control.",
    )
    parser.add_argument(
        "--alternate_selector_control",
        action="store_true",
        help="Also run the alternate-selector control (requires --selector_llm_model).",
    )
    parser.add_argument(
        "--world_model_variant",
        default="auto",
        choices=["auto", "simple", "text_residual", "belief_exec"],
        help=(
            "C2 live world-model arm: `simple` = induced symbolic model, "
            "`text_residual` = train-subset episodic text residual, "
            "`belief_exec` = belief-executable sidecar. `auto` preserves the old "
            "behavior: belief_exec when a sidecar exists, else simple."
        ),
    )
    parser.add_argument(
        "--induction_report",
        default=None,
        help=(
            "Benchmark report JSON used to replay the exact induction train subset "
            "for --world_model_variant text_residual, and to verify cell provenance "
            "for simple/belief_exec."
        ),
    )
    parser.add_argument(
        "--c2_controls",
        action="store_true",
        help=(
            "Run the canonical C2 live Simple/Text-Res/Belief-Exec arms on the same "
            "tasks, horizon, selector, and seeds. Requires --induction_report for "
            "Text-Res and a belief sidecar for Belief-Exec."
        ),
    )
    parser.add_argument(
        "--task_manifest",
        default=None,
        help="Optional task_manifest.json path (e.g. artifacts/patchworld/splits_v2/<env>/task_manifest.json).",
    )
    parser.add_argument(
        "--manifest_split",
        default="locked_test",
        help="Split key in task_manifest.json (default: locked_test).",
    )
    parser.add_argument("--num_tasks", type=int, default=200, help="Max number of tasks to evaluate (<=0 uses all).")
    parser.add_argument("--task_start", type=int, default=0, help="Task start offset.")
    parser.add_argument("--max_steps", type=int, default=30, help="Max steps per episode.")
    parser.add_argument("--data_len", type=int, default=200, help="Minimum task pool length for env client.")
    parser.add_argument("--env_server_base", default=None, help="Override environment server base URL.")
    parser.add_argument("--react_baseline", action="store_true", help="Also evaluate ReAct baseline on exact same tasks.")
    parser.add_argument(
        "--pure_wm_control",
        action="store_true",
        help="Also evaluate zero-LLM selector-isolation `pure_wm` controller on exact same tasks.",
    )
    parser.add_argument(
        "--h1_control",
        action="store_true",
        help="When planning_horizon > 1, also evaluate H=1 1-step lookahead control on exact same tasks.",
    )
    parser.add_argument(
        "--depth_scan", action="store_true",
        help="E5/P5: paired H=1,3,5,8 and pre-action forecast curves along live trajectories. Requires H=3.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="If output_json already exists with matching task_indices, reuse completed arms.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent episode worker slots.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="LLM sampling seed for reproducible arms (also separates LLM-cache entries).",
    )
    parser.add_argument("--save_episodes", action="store_true", default=True, help="Store per-episode details in output JSON.")
    parser.add_argument(
        "--output_json",
        default=None,
        help="Where to save the RQ3 report JSON.",
    )
    return parser.parse_args()


def _merge_runtime_stats(stats_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for st in stats_list:
        for k, v in (st or {}).items():
            if isinstance(v, (int, float)):
                merged[k] = merged.get(k, 0) + v
    return merged


def _merge_residual_stats(models: List[Any]) -> Optional[Dict[str, Any]]:
    stats = [st for wm in models if (st := getattr(wm, "residual_stats", None))]
    if not stats:
        return None
    workers = [st.get("runtime", {}) for st in stats]
    runtime = _merge_runtime_stats(workers)
    for hits, calls, rate in (
        ("executable_patch_hits", "predict_calls", "patch_hit_rate"),
        ("memory_hits", "queries", "memory_hit_rate"),
    ):
        if calls in runtime:
            runtime[rate] = round(runtime.get(hits, 0) / max(1, runtime[calls]), 4)
    if "predict_calls" in runtime:
        runtime["per_patch_exceptions"] = _merge_runtime_stats(
            [r.get("per_patch_exceptions", {}) for r in workers]
        )
        runtime["worker_last_patch_errors"] = [r["last_patch_error"] for r in workers if r.get("last_patch_error")]
    return {**stats[0], "runtime": runtime, "n_workers": len(workers)}


def _run_arm_episodes(
    arm_name: str,
    task_indices: List[int],
    *,
    max_steps: int,
    workers: int,
    make_worker_bundle: Callable[[], Tuple[Any, Any, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Any], float]:
    """Run `task_indices` across `workers` isolated `(task, client, agent)` worker slots."""
    n_total = len(task_indices)
    workers = max(1, min(int(workers), n_total))
    t0 = time.perf_counter()

    if workers == 1:
        t_obj, cli, agent = make_worker_bundle()
        _ = t_obj
        episodes: List[Dict[str, Any]] = []
        try:
            for ep_i, idx in enumerate(task_indices, 1):
                episodes.append(run_episode(agent, cli, idx, max_steps=max_steps, verbose=False))
                if ep_i == 1 or ep_i % 5 == 0 or ep_i == n_total:
                    succ = sum(1 for e in episodes if e.get("success"))
                    print(f"[patchworld-rq3] {arm_name} {ep_i}/{n_total} succ_so_far={succ}/{ep_i} elapsed={time.perf_counter() - t0:.1f}s")
        finally:
            if hasattr(cli, "close"):
                try:
                    cli.close()
                except Exception:
                    pass
        wall_s = round(time.perf_counter() - t0, 3)
        return episodes, agent.runtime_stats(), [agent], wall_s

    bundles = [make_worker_bundle() for _ in range(workers)]
    slot_q: "queue.Queue[Tuple[Any, Any, Any]]" = queue.Queue()
    for b in bundles:
        slot_q.put(b)

    results: List[Optional[Dict[str, Any]]] = [None] * n_total
    done_lock = threading.Lock()
    done_count = 0
    succ_count = 0

    def _job(pos_and_idx: Tuple[int, int]) -> None:
        nonlocal done_count, succ_count
        pos, idx = pos_and_idx
        t_obj, cli, agent = slot_q.get()
        _ = t_obj
        try:
            ep = run_episode(agent, cli, idx, max_steps=max_steps, verbose=False)
            results[pos] = ep
            with done_lock:
                done_count += 1
                if ep.get("success"):
                    succ_count += 1
                if done_count == 1 or done_count % 5 == 0 or done_count == n_total:
                    print(
                        f"[patchworld-rq3] {arm_name} {done_count}/{n_total} "
                        f"succ_so_far={succ_count}/{done_count} elapsed={time.perf_counter() - t0:.1f}s"
                    )
        finally:
            slot_q.put((t_obj, cli, agent))

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_job, list(enumerate(task_indices))))
    finally:
        for _, cli, _ in bundles:
            if hasattr(cli, "close"):
                try:
                    cli.close()
                except Exception:
                    pass

    wall_s = round(time.perf_counter() - t0, 3)
    agents = [ag for _, _, ag in bundles]
    merged_stats = _merge_runtime_stats([ag.runtime_stats() for ag in agents])
    final_eps = [r for r in results if r is not None]
    return final_eps, merged_stats, agents, wall_s


def main() -> None:
    args = parse_args()
    if args.depth_scan and (args.planning_horizon != 3 or args.selector_mode in WorldModelAgent.NON_PREDICTIVE_SELECTORS):
        raise SystemExit("--depth_scan needs a predictive selector and --planning_horizon 3")
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"model path not found: {model_path}")

    code = model_path.read_text(encoding="utf-8")
    import requests
    from patchworld.config import DEFAULT_SERVER_BASE

    model_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
    sidecar_candidate = Path(args.belief_sidecar) if args.belief_sidecar else model_path.with_suffix(".belief_sidecar.json")
    sidecar_exists = sidecar_candidate.exists()
    sidecar_used: Optional[str] = str(sidecar_candidate) if sidecar_exists else None
    sidecar_sha256: Optional[str] = (_file_sha256(sidecar_candidate) if sidecar_exists else None)

    effective_main_variant = args.world_model_variant
    if effective_main_variant == "auto":
        effective_main_variant = "belief_exec" if sidecar_exists else "simple"

    if args.selector_mode == "alternate" and not args.selector_llm_model:
        raise SystemExit(
            "[e4] --selector_mode alternate requires --selector_llm_model; "
            "the alternate arm must not silently reuse the proposer model"
        )
    if args.alternate_selector_control and not args.selector_llm_model:
        raise SystemExit("[e4] --alternate_selector_control requires --selector_llm_model")
    if args.e4_controls and not args.selector_llm_model:
        raise SystemExit("[e4] --e4_controls includes the alternate arm; pass --selector_llm_model")
    if (args.selector_mode == "alternate" or args.alternate_selector_control or args.e4_controls) and (
        args.selector_llm_model == args.llm_model
    ):
        raise SystemExit("[e4] --selector_llm_model must differ from --llm_model")

    c2_report: Optional[Dict[str, Any]] = None
    if args.induction_report:
        c2_report = _load_c2_induction_report(
            Path(args.induction_report), env=args.env, model_sha256=model_sha256
        )
        report_sidecar_sha = c2_report["provenance"].get("belief_sidecar_sha256")
        if sidecar_sha256 and report_sidecar_sha and sidecar_sha256 != report_sidecar_sha:
            raise SystemExit(
                f"[c2] belief sidecar hash mismatch: report={report_sidecar_sha} "
                f"run={sidecar_sha256} ({sidecar_candidate})"
            )

    text_residual_evidence: Optional[Dict[str, Any]] = None
    need_text_residual = effective_main_variant == "text_residual" or args.c2_controls
    if need_text_residual:
        if not args.induction_report:
            raise SystemExit(
                "[c2] Text-Res requires --induction_report with provenance for the exact "
                "induction train subset; refusing to build residual memory from an "
                "unverified pool"
            )
        text_residual_evidence = _load_text_residual_evidence(
            Path(args.induction_report), env=args.env, model_sha256=model_sha256
        )
    if args.c2_controls and not sidecar_exists:
        raise SystemExit(
            f"[c2] Belief-Exec arm requires a belief sidecar; not found at {sidecar_candidate}"
        )

    candidate_protocol = args.candidate_protocol
    e4_requested = bool(
        args.e4_controls
        or args.no_prediction_control
        or args.fixed_selector_control
        or args.random_selector_control
        or args.alternate_selector_control
    )
    if e4_requested:
        if candidate_protocol == "default":
            raise SystemExit(
                "[e4] selector-isolation controls require the shared candidate protocol; "
                "remove --candidate_protocol default"
            )
        candidate_protocol = "shared"
    elif candidate_protocol is None:
        candidate_protocol = "default"
    if args.selector_mode in WorldModelAgent.NON_PREDICTIVE_SELECTORS:
        candidate_protocol = "shared"

    def _fresh_world_model(variant: str) -> Any:
        wm, load_error = load_model_from_code(code)
        if load_error or wm is None:
            raise SystemExit(f"failed to load world model: {load_error}")
        if variant == "simple":
            return wm
        if variant == "text_residual":
            if text_residual_evidence is None:
                raise SystemExit("[c2] Text-Res evidence not loaded")
            cfg = text_residual_evidence["residual_config"]
            return EpisodicResidualWorldModel(
                wm,
                text_residual_evidence["train_trajectories"],
                env_name=args.env,
                max_entries=cfg["max_entries"],
                min_count=cfg["min_count"],
                min_confidence=cfg["min_confidence"],
                allow_domain_heuristics=False,
            )
        if variant == "belief_exec":
            if not sidecar_exists:
                raise SystemExit(f"[c2] belief sidecar not found: {sidecar_candidate}")
            return BeliefExecutableResidualWorldModel.load_sidecar(wm, sidecar_candidate)
        raise SystemExit(f"unknown world_model_variant={variant!r}")

    _fresh_world_model(effective_main_variant)  # Fail before allocating episode workers.

    manifest_indices: Optional[List[int]] = None
    manifest_sha256: Optional[str] = None
    manifest_raw: Dict[str, Any] = {}
    manifest_path: Optional[Path] = None
    manifest_split_size: Optional[int] = None
    effective_data_len = args.data_len
    if args.task_manifest:
        manifest_path = Path(args.task_manifest)
        if not manifest_path.exists():
            raise SystemExit(f"task manifest not found: {manifest_path}")
        manifest_bytes = manifest_path.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        try:
            parsed_m = json.loads(manifest_bytes.decode("utf-8"))
            if isinstance(parsed_m, dict):
                manifest_raw = parsed_m
        except Exception:
            manifest_raw = {}
        manifest_indices = _load_manifest_task_indices(manifest_path, split_name=args.manifest_split)
        if manifest_indices:
            effective_data_len = max(effective_data_len, max(manifest_indices) + 1)

    server_pool_meta: Optional[Dict[str, Any]] = None
    if args.env.strip().lower() == "maze":
        srv_base = (args.env_server_base or DEFAULT_SERVER_BASE.get("maze", "")).rstrip("/")
        sess = requests.Session()
        sess.trust_env = False
        try:
            r_pool = sess.get(f"{srv_base}/pool_info", timeout=5)
            r_pool.raise_for_status()
            pinfo = r_pool.json()
            server_pool_meta = {
                "server_base": srv_base,
                "num_tasks": pinfo.get("num_tasks"),
                "pool_sha256": pinfo.get("pool_sha256"),
            }
            if manifest_path and (not manifest_raw.get("pool_sha256") or pinfo.get("pool_sha256") != manifest_raw["pool_sha256"]):
                raise SystemExit(
                    f"Maze server pool_sha256 mismatch: server={pinfo.get('pool_sha256')} vs manifest={manifest_raw.get('pool_sha256')}"
                )
            if manifest_indices and max(manifest_indices) >= int(pinfo.get("num_tasks", 0)):
                raise SystemExit(
                    f"Maze manifest index {max(manifest_indices)} exceeds server pool size {pinfo.get('num_tasks')}"
                )
        except SystemExit:
            raise
        except Exception as exc:
            raise SystemExit(f"Maze server pool verification failed on {srv_base}/pool_info: {exc}")

    probe_task, probe_client = _make_env_client(args.env, env_server_base=args.env_server_base, data_len=effective_data_len)
    _ = probe_task
    n_available = len(probe_client)
    if hasattr(probe_client, "close"):
        try:
            probe_client.close()
        except Exception:
            pass

    if manifest_indices is not None:
        # One explicit resolver shared with external_baselines.py. It rejects
        # duplicates, a mismatched manifest env, BALROG ids outside the release
        # seed domain, ids the pool cannot serve, and a count larger than the
        # split. The old path silently filtered invalid ids, so the two runners
        # could launch different task sets from the same manifest.
        selection = resolve_live_task_selection(
            manifest_path,  # type: ignore[arg-type]
            args.manifest_split,
            args.num_tasks,
            env=args.env,
            task_start=args.task_start,
            n_available=n_available,
            require_exact=True,
        )
        task_indices = selection["task_indices"]
        manifest_split_size = selection["manifest_split_size"]
    else:
        end = min(args.task_start + args.num_tasks, n_available) if args.num_tasks > 0 else n_available
        task_indices = list(range(args.task_start, end))

    if not task_indices:
        raise SystemExit(
            f"no tasks to evaluate: available={n_available}, start={args.task_start}, num_tasks={args.num_tasks}"
        )

    print(
        f"[patchworld-rq3] preflight env={args.env} manifest_sha256={manifest_sha256} "
        f"split={args.manifest_split if manifest_path else None} split_size={manifest_split_size} "
        f"n={len(task_indices)} ids={task_indices[:8]}{'...' if len(task_indices) > 8 else ''} "
        f"max_steps={args.max_steps} H={args.planning_horizon} model={args.llm_model}"
    )

    if args.output_json:
        out_path = Path(args.output_json)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path(f"artifacts/patchworld/results/rq3_{args.env}_{ts}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _flush_report(rep: Dict[str, Any]) -> None:
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    fingerprint_payload = json.dumps(
        {
            "env": args.env,
            "model_sha256": model_sha256,
            "sidecar_sha256": sidecar_sha256,
            "manifest_sha256": manifest_sha256,
            "task_indices": task_indices,
            "llm_model": args.llm_model,
            "selector_llm_model": args.selector_llm_model,
            "planning_horizon": args.planning_horizon,
            "beam_width": args.beam_width,
            "selector_mode": args.selector_mode,
            "candidate_protocol": candidate_protocol,
            "world_model_variant": effective_main_variant,
            "induction_report_sha256": (
                text_residual_evidence["report_sha256"] if text_residual_evidence else None
            ),
            "seed": args.seed,
            "max_steps": args.max_steps,
            "depth_scan": args.depth_scan,
            "env_server_base": args.env_server_base or DEFAULT_SERVER_BASE.get(args.env),
            "server_pool_meta": server_pool_meta,
        },
        sort_keys=True,
    )
    run_fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()

    existing_report: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            if loaded.get("run_fingerprint") == run_fingerprint and loaded.get("task_indices") == task_indices:
                existing_report = loaded
                print(f"[patchworld-rq3] resuming from fingerprint-verified report: {out_path}")
            else:
                print(
                    f"[patchworld-rq3] refusing stale resume ({out_path}): run_fingerprint or task_indices changed"
                )
        except Exception:
            existing_report = {}

    def _can_reuse_arm(arm_key: str) -> bool:
        sec = existing_report.get(arm_key)
        if not isinstance(sec, dict):
            return False
        eps = sec.get("episodes")
        if not isinstance(eps, list) or len(eps) != len(task_indices):
            return False
        try:
            _assert_complete_arm(f"resume:{arm_key}", eps, task_indices)
        except SystemExit:
            return False
        return True

    def _sum_usage(*usages: Dict[str, Any]) -> Dict[str, Any]:
        keys = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")
        return {k: sum(int((u or {}).get(k, 0) or 0) for u in usages) for k in keys}

    def _run_wm_variant(
        arm_key: str,
        selector_mode: str,
        variant: str,
        *,
        horizon: int,
        candidate_protocol_override: Optional[str] = None,
        track_live_fidelity: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run (or resume) one live world-model arm with shared task list/seed."""
        if _can_reuse_arm(arm_key):
            sec = existing_report[arm_key]
            print(f"[patchworld-rq3] reusing completed arm: {arm_key} ({len(task_indices)} eps)")
            return sec["episodes"], sec
        proposer_llm = LLMClient(model=args.llm_model, seed=args.seed)
        selector_llm = None
        if selector_mode == "alternate":
            if not args.selector_llm_model:
                raise SystemExit(
                    f"[e4] arm {arm_key} requires --selector_llm_model for alternate selection"
                )
            selector_llm = LLMClient(model=args.selector_llm_model, seed=args.seed)
        cp = candidate_protocol_override or candidate_protocol
        episodes, stats, agents, wall_s = _run_arm_episodes(
            arm_key,
            task_indices,
            max_steps=args.max_steps,
            workers=args.workers,
            make_worker_bundle=lambda: (
                *(_make_env_client(args.env, env_server_base=args.env_server_base, data_len=effective_data_len)),
                WorldModelAgent(
                    args.env,
                    proposer_llm,
                    _fresh_world_model(variant),
                    max_steps=args.max_steps,
                    planning_horizon=horizon,
                    beam_width=args.beam_width,
                    selector_mode=selector_mode,
                    selector_llm=selector_llm,
                    selection_seed=int(args.seed or 0),
                    candidate_protocol=cp,
                    track_live_fidelity=track_live_fidelity,
                ),
            ),
        )
        proposer_usage = proposer_llm.get_usage()
        if selector_llm is not None:
            selector_usage = selector_llm.get_usage()
            usage = _sum_usage(proposer_usage, selector_usage)
            usage["by_role"] = {
                "proposer": proposer_usage,
                "selector": selector_usage,
            }
        else:
            usage = _sum_usage(proposer_usage)
            usage["by_role"] = {"controller": proposer_usage}
        res_stats = _merge_residual_stats([a.world_model for a in agents])
        sec = {
            "summary": _summarize(episodes),
            "selection_summary": _summarize_selection(episodes),
            "runtime_stats": stats,
            "residual_stats": res_stats,
            "llm_usage": usage,
            "wall_clock_s": wall_s,
            "episodes": episodes if args.save_episodes else [],
            "selector_mode": selector_mode,
            "candidate_protocol": cp,
            "world_model_variant": variant,
            "planning_horizon": horizon,
            "selector_llm_model": args.selector_llm_model if selector_mode == "alternate" else None,
        }
        if track_live_fidelity:
            sec["live_prediction_curve"] = summarize_live_prediction_curve(episodes)
        _assert_complete_arm(arm_key, episodes, task_indices)
        return episodes, sec

    wm_episodes, wm_sec = _run_wm_variant(
        "world_model_agent", args.selector_mode, effective_main_variant,
        horizon=args.planning_horizon, track_live_fidelity=args.depth_scan,
    )
    wm_runtime_stats = wm_sec.get("runtime_stats", {})
    wm_wall_s = wm_sec.get("wall_clock_s", 0.0)
    wm_usage = wm_sec.get("llm_usage", {})
    wm_res_stats = wm_sec.get("residual_stats")

    report: Dict[str, Any] = {
        **existing_report,
        "timestamp": datetime.now().isoformat(),
        "run_fingerprint": run_fingerprint,
        "provenance": {
            "model_sha256": model_sha256,
            "sidecar_sha256": sidecar_sha256,
            "manifest_sha256": manifest_sha256,
            "manifest_split_size": manifest_split_size,
            "server_pool_meta": server_pool_meta,
            "induction_report": args.induction_report,
            "induction_report_sha256": (
                text_residual_evidence["report_sha256"] if text_residual_evidence else None
            ),
            "text_residual_training": (
                {
                    "selected_train_indices": text_residual_evidence["selected_train_indices"],
                    "selected_train_indices_sha256": text_residual_evidence[
                        "selected_train_indices_sha256"
                    ],
                    "n_train_used": len(text_residual_evidence["train_trajectories"]),
                    "train_paths": text_residual_evidence["train_paths"],
                    "residual_config": text_residual_evidence["residual_config"],
                }
                if text_residual_evidence
                else None
            ),
        },
        "preflight": {
            "env": args.env,
            "task_indices": task_indices,
            "manifest_split": args.manifest_split if manifest_path else None,
            "manifest_split_size": manifest_split_size,
            "max_steps": args.max_steps,
            "planning_horizon": args.planning_horizon,
            "beam_width": args.beam_width,
            "selector_mode": args.selector_mode,
            "candidate_protocol": candidate_protocol,
            "selector_llm_model": args.selector_llm_model,
            "world_model_variant": effective_main_variant,
            "llm_model": args.llm_model,
            "seed": args.seed,
        },
        "env": args.env,
        "model_path": str(model_path),
        "belief_sidecar": sidecar_used,
        "llm_model": args.llm_model,
        "world_model_variant": effective_main_variant,
        "planner_config": {
            "planning_horizon": args.planning_horizon,
            "beam_width": args.beam_width,
            "selector_mode": args.selector_mode,
            "candidate_protocol": candidate_protocol,
            "selector_llm_model": args.selector_llm_model,
            "world_model_variant": effective_main_variant,
            "seed": args.seed,
            "workers": args.workers,
        },
        "task_manifest": args.task_manifest,
        "manifest_split": args.manifest_split if args.task_manifest else None,
        "task_start": args.task_start,
        "num_tasks_requested": args.num_tasks,
        "num_tasks_available": n_available,
        "task_indices": task_indices,
        "world_model_agent": {
            **wm_sec,
            "summary": _summarize(wm_episodes),
            "selection_summary": _summarize_selection(wm_episodes),
            "runtime_stats": wm_runtime_stats,
            "residual_stats": wm_res_stats,
            "llm_usage": wm_usage,
            "wall_clock_s": wm_wall_s,
            "episodes": wm_episodes if args.save_episodes else [],
            "selector_mode": args.selector_mode,
            "candidate_protocol": candidate_protocol,
            "world_model_variant": effective_main_variant,
        },
    }
    _flush_report(report)

    react_episodes: List[Dict[str, Any]] = []
    if args.react_baseline:
        if _can_reuse_arm("react_baseline"):
            print(f"[patchworld-rq3] reusing completed arm: react_baseline ({len(task_indices)} eps)")
            r_sec = existing_report["react_baseline"]
            react_episodes = r_sec["episodes"]
            report["react_baseline"] = r_sec
        else:
            react_llm = LLMClient(model=args.llm_model, seed=args.seed)
            react_episodes, react_stats, _, react_wall_s = _run_arm_episodes(
                "react",
                task_indices,
                max_steps=args.max_steps,
                workers=args.workers,
                make_worker_bundle=lambda: (
                    *(_make_env_client(args.env, env_server_base=args.env_server_base, data_len=effective_data_len)),
                    BaseAgent(args.env, react_llm, max_steps=args.max_steps),
                ),
            )
            report["react_baseline"] = {
                "summary": _summarize(react_episodes),
                "runtime_stats": react_stats,
                "llm_usage": react_llm.get_usage(),
                "wall_clock_s": react_wall_s,
                "episodes": react_episodes if args.save_episodes else [],
            }
        _assert_complete_arm("react_baseline", react_episodes, task_indices)
        report["paired_vs_react"] = _paired_comparison(wm_episodes, react_episodes)
        _flush_report(report)

    if args.pure_wm_control and args.selector_mode != "pure_wm":
        pure_wm_episodes, pure_wm_sec = _run_wm_variant(
            "pure_wm_control",
            "pure_wm",
            effective_main_variant,
            horizon=args.planning_horizon,
            candidate_protocol_override=candidate_protocol,
        )
        report["pure_wm_control"] = pure_wm_sec
        report["paired_vs_pure_wm"] = _paired_comparison(wm_episodes, pure_wm_episodes)
        if react_episodes:
            report["paired_pure_wm_vs_react"] = _paired_comparison(pure_wm_episodes, react_episodes)
        _flush_report(report)

    if (args.h1_control or args.depth_scan) and args.planning_horizon > 1:
        h1_episodes, h1_sec = _run_wm_variant(
            "h1_control",
            args.selector_mode,
            effective_main_variant,
            horizon=1,
            candidate_protocol_override=candidate_protocol,
            track_live_fidelity=args.depth_scan,
        )
        report["h1_control"] = h1_sec
        report["paired_h_vs_h1"] = _paired_comparison(wm_episodes, h1_episodes)
        _flush_report(report)

    if args.depth_scan:
        for horizon in (5, 8):
            arm_key = f"depth_h{horizon}"
            episodes, section = _run_wm_variant(
                arm_key, args.selector_mode, effective_main_variant,
                horizon=horizon, track_live_fidelity=True,
            )
            report[arm_key] = section
            report[f"paired_h{horizon}_vs_h3"] = _paired_comparison(episodes, wm_episodes)
            _flush_report(report)
        report["depth_scan"] = {"1": "h1_control", "3": "world_model_agent", "5": "depth_h5", "8": "depth_h8"}
        _flush_report(report)

    # ------------------------------------------------------------------
    # E4 selector isolation: same proposer, task list, horizon, and seed.
    # Non-predictive controls force the shared candidate protocol, so the
    # world model contributes neither candidates nor validity pruning.
    # ------------------------------------------------------------------
    e4_modes: List[str] = []
    if args.e4_controls:
        e4_modes.extend(["no_prediction", "fixed", "random", "alternate"])
    for flag, mode in (
        (args.no_prediction_control, "no_prediction"),
        (args.fixed_selector_control, "fixed"),
        (args.random_selector_control, "random"),
        (args.alternate_selector_control, "alternate"),
    ):
        if flag and mode not in e4_modes:
            e4_modes.append(mode)
    for mode in e4_modes:
        arm_key = f"e4_{mode}"
        control_protocol = (
            "shared"
            if mode in WorldModelAgent.NON_PREDICTIVE_SELECTORS
            else candidate_protocol
        )
        if mode == args.selector_mode and control_protocol == candidate_protocol:
            report[f"e4_{mode}"] = {
                **report["world_model_agent"],
                "selector_mode": mode,
                "candidate_protocol": control_protocol,
            }
            continue
        episodes, sec = _run_wm_variant(
            arm_key,
            mode,
            effective_main_variant,
            horizon=args.planning_horizon,
            candidate_protocol_override=control_protocol,
        )
        report[arm_key] = sec
        report[f"paired_wm_vs_{mode}"] = _paired_comparison(wm_episodes, episodes)
        print(
            f"[patchworld-rq3] {arm_key} summary: {sec['summary']} "
            f"selection: {sec['selection_summary']} "
            f"paired_vs_wm={report[f'paired_wm_vs_{mode}']}"
        )
        _flush_report(report)

    # ------------------------------------------------------------------
    # C2 live controls: canonical Simple / Text-Res / Belief-Exec cells with
    # the same base model, task list, selector, horizon, and seeds. Text-Res
    # reuses the exact induction train subset (verified above) or fails closed.
    # ------------------------------------------------------------------
    if args.c2_controls:
        c2_cells: Dict[str, Any] = {}
        for variant in ("simple", "text_residual", "belief_exec"):
            arm_key = f"c2_live_{variant}"
            if variant == effective_main_variant:
                sec = {
                    **report["world_model_agent"],
                    "world_model_variant": variant,
                }
                episodes = wm_episodes
            else:
                episodes, sec = _run_wm_variant(
                    arm_key,
                    args.selector_mode,
                    variant,
                    horizon=args.planning_horizon,
                    candidate_protocol_override=candidate_protocol,
                )
                report[arm_key] = sec
                report[f"paired_wm_vs_c2_{variant}"] = _paired_comparison(wm_episodes, episodes)
            if variant == "text_residual" and text_residual_evidence is not None:
                sec["training_provenance"] = {
                    "induction_report": args.induction_report,
                    "induction_report_sha256": text_residual_evidence["report_sha256"],
                    "selected_train_indices": text_residual_evidence["selected_train_indices"],
                    "selected_train_indices_sha256": text_residual_evidence[
                        "selected_train_indices_sha256"
                    ],
                    "n_train_used": len(text_residual_evidence["train_trajectories"]),
                    "residual_config": text_residual_evidence["residual_config"],
                }
            report[arm_key] = sec
            c2_cells[variant] = {
                "summary": sec.get("summary"),
                "selection_summary": sec.get("selection_summary"),
                "world_model_variant": variant,
                "selector_mode": args.selector_mode,
                "candidate_protocol": sec.get("candidate_protocol", candidate_protocol),
                "llm_usage": sec.get("llm_usage"),
                "residual_stats": sec.get("residual_stats"),
            }
            print(f"[patchworld-rq3] {arm_key} summary: {sec.get('summary')}")
        report["c2_live_controls"] = c2_cells
        _flush_report(report)

    print(f"[patchworld-rq3] report: {out_path}")
    print(f"[patchworld-rq3] world_model_agent summary: {report['world_model_agent']['summary']}")
    print(
        f"[patchworld-rq3] world_model_variant={effective_main_variant} "
        f"selector_mode={args.selector_mode} candidate_protocol={candidate_protocol}"
    )
    print(
        f"[patchworld-rq3] selection_summary: {report['world_model_agent']['selection_summary']}"
    )
    if args.react_baseline:
        print(f"[patchworld-rq3] react_baseline summary: {report['react_baseline']['summary']}")
        print(f"[patchworld-rq3] paired_vs_react: {report['paired_vs_react']}")


if __name__ == "__main__":
    main()
