"""Programmatic RQ1/RQ2 driver for an external baseline program file.

Evaluates *any* program file at the standard seven-method interface and reports
the PatchWorld RQ1/RQ2 metrics, **Base** vs. **+Residual**
(:class:`patchworld.residual_memory.EpisodicResidualWorldModel`).

It supports PoE-World / WorldCoder / POMDP-Coder / GGP-CWM programs: as long
as the file either

1. defines a duck-typed ``*WorldModel`` class with the seven methods (loaded via
   :func:`patchworld.worldmodel_validator.load_model_from_code`), or
2. exposes a functional/module entry point accepted by
   :class:`patchworld.baseline_worldmodel_adapter.BaselineWorldModelAdapter`,

it can be evaluated directly via this standalone module.

Example
-------
::

    python -m patchworld.baselines.harness.run_programmatic \
        --env maze \
        --program artifacts/patchworld/baselines_recon/maze_worldcoder_program.py \
        --train_glob 'artifacts/patchworld/data_release/maze/maze_traj_train.jsonl' \
        --eval_glob  'artifacts/patchworld/data_release/maze/maze_traj_test.jsonl' \
        --use_residual --run_rollout
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Any, Dict, List

from patchworld.baseline_worldmodel_adapter import BaselineWorldModelAdapter
from patchworld.residual_memory import EpisodicResidualWorldModel
from patchworld.worldmodel_data import Trajectory, get_stats, load_trajectories
from patchworld.worldmodel_evaluator import (
    compute_autoregressive_rollout_token_f1,
    compute_experience_fit,
    compute_logged_action_discrimination,
    compute_observation_fit,
)
from patchworld.worldmodel_validator import load_model_from_code

# Match the unified benchmark and external-baseline runners: candidate
# negatives are drawn from the first 250 train trajectories, never from eval.
DECISION_CANDIDATE_TRAIN_CAP = 250


def _load_paths(pattern: str) -> List[Path]:
    return [
        p
        for p in sorted(Path(p) for p in glob(pattern))
        if p.is_file() and p.suffix == ".jsonl"
    ]


def _load_trajs(pattern: str) -> List[Trajectory]:
    paths = _load_paths(pattern)
    if not paths:
        raise SystemExit(f"No trajectory files matched: {pattern}")
    trajs = load_trajectories(paths)
    if not trajs:
        raise SystemExit(f"No trajectories loaded from: {pattern}")
    return trajs


def _subsample(trajs: List[Trajectory], max_count: int, seed: int) -> List[Trajectory]:
    if max_count <= 0 or len(trajs) <= max_count:
        return trajs
    return random.Random(seed).sample(trajs, max_count)


def _evaluate(
    model: Any,
    train: List[Trajectory],
    eval_: List[Trajectory],
    env: str,
    *,
    decision_train: List[Trajectory] | None = None,
) -> Dict[str, Dict]:
    decision_train = (
        decision_train
        if decision_train is not None
        else train[:DECISION_CANDIDATE_TRAIN_CAP]
    )
    return {
        "train": {
            "experience_fit": compute_experience_fit(model, train),
            "observation_fit": compute_observation_fit(model, train, env_name=env),
        },
        "eval": {
            "experience_fit": compute_experience_fit(model, eval_),
            "observation_fit": compute_observation_fit(model, eval_, env_name=env),
            "decision_fidelity": compute_logged_action_discrimination(
                model,
                eval_,
                train_trajectories=decision_train,
                env_name=env,
            ),
        },
    }


def load_program(path: Path, env_name: str):
    """Load an external program, preferring the native loader then the adapter."""
    if not path.exists():
        raise SystemExit(f"program not found: {path}")
    code = path.read_text(encoding="utf-8")
    model, load_error = load_model_from_code(code)
    if model is not None and not load_error:
        return model, "native", ""

    adapter = BaselineWorldModelAdapter.from_file(str(path), env_name=env_name)
    if adapter.load_error and adapter.baseline is None:
        raise SystemExit(
            f"failed to load program {path}: native='{load_error}'; "
            f"adapter='{adapter.load_error}'"
        )
    return adapter, "adapter", load_error or ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an external baseline program (RQ1/RQ2, base vs +residual)."
    )
    parser.add_argument("--env", required=True, help="Environment name (e.g. maze, wordle).")
    parser.add_argument("--program", required=True, help="Path to the baseline program .py file.")
    parser.add_argument("--train_glob", required=True, help="Glob for train JSONL trajectories.")
    parser.add_argument("--eval_glob", required=True, help="Glob for eval JSONL trajectories.")
    parser.add_argument("--output_dir", default="artifacts/patchworld/results/programmatic")
    parser.add_argument("--max_train", type=int, default=0, help="Max train trajectories; <=0 uses all.")
    parser.add_argument("--max_eval", type=int, default=0, help="Max eval trajectories; <=0 uses all.")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--use_residual",
        action="store_true",
        help="Also evaluate EpisodicResidualWorldModel(base, train_trajs).",
    )
    parser.add_argument("--residual_memory_max_entries", type=int, default=0)
    parser.add_argument("--residual_memory_min_count", type=int, default=1)
    parser.add_argument("--residual_memory_min_confidence", type=float, default=1.0)

    parser.add_argument("--run_rollout", action="store_true", help="Compute RQ2 rollout metrics.")
    parser.add_argument("--rollout_horizon", type=int, default=15)
    parser.add_argument("--rollout_steps", default="1,2,3,5,8,10,15")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    train_all = _load_trajs(args.train_glob)
    eval_all = _load_trajs(args.eval_glob)
    train_trajs = _subsample(train_all, args.max_train, args.seed)
    eval_trajs = _subsample(eval_all, args.max_eval, args.seed + 1)
    decision_train_trajs = train_all[:DECISION_CANDIDATE_TRAIN_CAP]

    model, loader, native_error = load_program(Path(args.program), args.env)

    report: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "env": args.env,
        "program_path": str(args.program),
        "loader": loader,
        "native_load_error": native_error,
        "train_glob": args.train_glob,
        "eval_glob": args.eval_glob,
        "train_stats_pool": get_stats(train_all),
        "eval_stats_pool": get_stats(eval_all),
        "train_size_used": len(train_trajs),
        "eval_size_used": len(eval_trajs),
        "base": _evaluate(
            model,
            train_trajs,
            eval_trajs,
            args.env,
            decision_train=decision_train_trajs,
        ),
    }

    if args.use_residual:
        residual = EpisodicResidualWorldModel(
            model,
            train_trajs,
            env_name=args.env,
            max_entries=args.residual_memory_max_entries,
            min_count=args.residual_memory_min_count,
            min_confidence=args.residual_memory_min_confidence,
        )
        report["residual"] = _evaluate(
            residual,
            train_trajs,
            eval_trajs,
            args.env,
            decision_train=decision_train_trajs,
        )
        report["residual_memory"] = {"stats": residual.residual_stats}

    if args.run_rollout:
        steps = [int(s.strip()) for s in args.rollout_steps.split(",") if s.strip()]
        report["rq2_rollout"] = {
            "base": compute_autoregressive_rollout_token_f1(
                model, eval_trajs, max_horizon=args.rollout_horizon, report_steps=steps
            )
        }
        if args.use_residual:
            residual_for_rollout = EpisodicResidualWorldModel(
                model,
                train_trajs,
                env_name=args.env,
                max_entries=args.residual_memory_max_entries,
                min_count=args.residual_memory_min_count,
                min_confidence=args.residual_memory_min_confidence,
            )
            report["rq2_rollout"]["residual"] = compute_autoregressive_rollout_token_f1(
                residual_for_rollout,
                eval_trajs,
                max_horizon=args.rollout_horizon,
                report_steps=steps,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_tag = str(args.env).replace("/", "_")
    out_path = out_dir / f"programmatic_{env_tag}_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    base_eval = report["base"]["eval"]["observation_fit"]
    base_decision = report["base"]["eval"].get("decision_fidelity", {})
    print(f"[programmatic] loader={loader} program={args.program}")
    print(
        "[programmatic] base eval observation_fit: "
        f"F1={base_eval.get('mean_token_f1')} "
        f"BLEU={base_eval.get('mean_bleu4')} "
        f"EM={base_eval.get('exact_match_rate')}"
    )
    print(
        "[programmatic] base eval decision_fidelity: "
        f"top1={base_decision.get('logged_action_top1_rate')} "
        f"AUC={base_decision.get('logged_action_auc')} "
        f"n={base_decision.get('n_evaluated')}"
    )
    if "residual" in report:
        res_eval = report["residual"]["eval"]["observation_fit"]
        res_decision = report["residual"]["eval"].get("decision_fidelity", {})
        print(
            "[programmatic] residual eval observation_fit: "
            f"F1={res_eval.get('mean_token_f1')} "
            f"BLEU={res_eval.get('mean_bleu4')} "
            f"EM={res_eval.get('exact_match_rate')}"
        )
        print(
            "[programmatic] residual eval decision_fidelity: "
            f"top1={res_decision.get('logged_action_top1_rate')} "
            f"AUC={res_decision.get('logged_action_auc')} "
            f"n={res_decision.get('n_evaluated')}"
        )
    print(f"[programmatic] report: {out_path}")


if __name__ == "__main__":
    main()
