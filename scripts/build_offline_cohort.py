#!/usr/bin/env python3
"""Freeze one offline evaluation cohort per environment, shared by every method.

Before this script, PatchWorld scored a random subsample of the locked test
trajectories (`_subsample(eval_all, --max_eval, seed + 1)` in
patchworld/cli/benchmark.py) while the programmatic baselines scored a
file-order prefix (`eval_trajs[:--max_eval_trajs]` in
patchworld/cli/external_baselines.py) and LLM-Direct a shorter prefix at a
shorter horizon. The L1/L2/L3 columns were therefore not measured on the same
transitions, so cross-method offline comparison was not a legal comparison.

This writes an explicit transition-id list per environment. Both CLIs consume it
with `--offline_cohort`, and `select_transition_cohort(..., require_all=True)`
fails loudly if the ids no longer resolve, so a silent cohort drift cannot reach
a paper table.

LLM-Direct cannot afford the full cohort, so it gets a declared nested subset
(the first `--llm_direct_trajs` trajectories of the same cohort) rather than a
differently sampled slice.

Usage:
  python3 scripts/build_offline_cohort.py \
      --env maze \
      --eval_glob 'artifacts/patchworld/splits_v2/maze/test.jsonl' \
      --output artifacts/patchworld/cohorts_v3/offline_cohort_maze.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Any, Dict, List

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patchworld.worldmodel_data import load_trajectories  # noqa: E402
from patchworld.worldmodel_evaluator import make_transition_id  # noqa: E402


def _load_paths(pattern: str) -> List[Path]:
    matches = sorted(glob(pattern, recursive=True))
    paths = [Path(p) for p in matches]
    return [p for p in paths if p.is_file()]


def _cohort_block(trajs: List[Any], n_trajectories: int, max_horizon: int, cohort_id: str) -> Dict[str, Any]:
    kept = trajs[:n_trajectories] if n_trajectories > 0 else trajs
    transition_ids: List[str] = []
    for traj_index, traj in enumerate(kept):
        for step_index in range(min(len(traj.transitions), max_horizon)):
            transition_ids.append(
                make_transition_id(traj, step_index, trajectory_index=traj_index)
            )
    digest = hashlib.sha256("\n".join(sorted(transition_ids)).encode("utf-8")).hexdigest()
    return {
        "cohort_id": cohort_id,
        "cohort_sha256": digest,
        "max_horizon": max_horizon,
        "n_trajectories": len(kept),
        "n_transitions": len(transition_ids),
        "transition_ids": transition_ids,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--eval_glob", required=True, help="Locked test trajectories; must match what the CLIs load.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max_horizon", type=int, default=10)
    ap.add_argument("--trajs", type=int, default=40, help="Trajectories in the shared cohort.")
    ap.add_argument("--llm_direct_trajs", type=int, default=5, help="Nested subset size for LLM-Direct.")
    args = ap.parse_args()

    paths = _load_paths(args.eval_glob)
    if not paths:
        raise SystemExit(f"[cohort] ERROR: --eval_glob {args.eval_glob!r} matched 0 files")
    trajs = load_trajectories(paths)
    if not trajs:
        raise SystemExit(f"[cohort] ERROR: no trajectories loaded from {args.eval_glob!r}")
    if len(trajs) < args.trajs:
        print(
            f"[cohort] WARNING env={args.env}: only {len(trajs)} eval trajectories "
            f"available, requested {args.trajs}"
        )

    primary = _cohort_block(trajs, args.trajs, args.max_horizon, f"v3-{args.env}-primary")
    llm_direct = _cohort_block(
        trajs, args.llm_direct_trajs, args.max_horizon, f"v3-{args.env}-llm_direct"
    )
    if not set(llm_direct["transition_ids"]).issubset(set(primary["transition_ids"])):
        raise SystemExit("[cohort] ERROR: llm_direct cohort is not a subset of the shared cohort")

    payload = {
        "env": args.env,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "eval_glob": args.eval_glob,
        "source_files": [
            {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths
        ],
        "n_eval_trajectories_available": len(trajs),
        "max_horizon": args.max_horizon,
        "cohorts": {"primary": primary, "llm_direct": llm_direct},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[cohort] env={args.env} primary={primary['n_trajectories']}traj/"
        f"{primary['n_transitions']}transitions sha={primary['cohort_sha256'][:12]} "
        f"llm_direct={llm_direct['n_transitions']}transitions -> {out}"
    )


if __name__ == "__main__":
    main()
