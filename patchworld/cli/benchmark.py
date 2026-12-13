from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Dict, List

# E6/P3 candidate negatives come from the first 250 train trajectories. The
# external-baseline runner uses exactly `load_trajectories(train)[:250]`, so both
# runners build the same train-only action vocabulary even when PatchWorld
# subsamples a smaller induction pool.
DECISION_CANDIDATE_TRAIN_CAP = 250


def _hash_paths(pattern: str) -> Dict[str, str]:
    if not pattern:
        return {}
    out: Dict[str, str] = {}
    for p in _load_paths(pattern):
        out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out

from patchworld.belief_residual import (
    BeliefExecutableResidualWorldModel,
    reject_locked_test_split,
)
from patchworld.inducer_llm_client import LLMClient
from patchworld.residual_memory import EpisodicResidualWorldModel
from patchworld.worldmodel_data import Trajectory, get_stats, load_trajectories
from patchworld.worldmodel_evaluator import (
    compute_autoregressive_rollout_token_f1,
    compute_experience_fit,
    compute_logged_action_discrimination,
    compute_observation_fit,
    select_transition_cohort,
    write_transition_sidecar,
)
from patchworld.worldmodel_inducer import Inducer
from patchworld.worldmodel_validator import load_model_from_code


def _load_paths(pattern: str) -> List[Path]:
    paths = [Path(p) for p in glob(pattern)]
    return [p for p in sorted(paths) if p.is_file() and p.suffix == ".jsonl"]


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
    rnd = random.Random(seed)
    return rnd.sample(trajs, max_count)


def _evaluate_model(
    model: object,
    train: List[Trajectory],
    eval_: List[Trajectory],
    env: str,
    *,
    cohort: Dict | None = None,
    transition_recorder: List[Dict] | None = None,
    decision_train_trajectories: List[Trajectory] | None = None,
) -> Dict[str, Dict]:
    return {
        "train": {
            "experience_fit": compute_experience_fit(model, train),
            "observation_fit": compute_observation_fit(model, train, env_name=env),
        },
        "eval": {
            "experience_fit": compute_experience_fit(model, eval_),
            "observation_fit": compute_observation_fit(
                model,
                eval_,
                env_name=env,
                train_trajectories=train,
                cohort=cohort,
                transition_recorder=transition_recorder,
            ),
            "decision_fidelity": compute_logged_action_discrimination(
                model,
                eval_,
                train_trajectories=(
                    decision_train_trajectories
                    if decision_train_trajectories is not None
                    else train
                ),
                env_name=env,
                cohort=cohort,
            ),
        },
    }


def _val_select_block(model: object, trajs: List[Trajectory], env: str) -> Dict[str, Dict]:
    return {
        "experience_fit": compute_experience_fit(model, trajs),
        "observation_fit": compute_observation_fit(model, trajs, env_name=env),
    }


def _selection_metrics(block: Dict[str, Dict]) -> Dict[str, float]:
    obs = block.get("observation_fit", {})
    exp = block.get("experience_fit", {})
    return {
        "mean_token_f1": float(obs.get("mean_token_f1", 0.0)),
        "state_match_rate": float(obs.get("state_match_rate", 0.0)),
        "coverage": float(obs.get("coverage", 0.0)),
        "experience_fit_overall": float(exp.get("overall", 0.0)),
        "n_transitions": int(obs.get("n_transitions", 0)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone PatchWorld benchmark runner.")
    parser.add_argument("--env", required=True, help="Environment name (e.g. maze, textcraft, webshop).")
    parser.add_argument("--train_glob", required=True, help="Glob for train JSONL trajectories.")
    parser.add_argument(
        "--val_repair_glob",
        default=None,
        help="Glob for CEGIS repair validation JSONL trajectories (strictly isolated from eval/test).",
    )
    parser.add_argument(
        "--val_select_glob",
        default=None,
        help="Optional glob for model selection / calibration validation JSONL trajectories.",
    )
    parser.add_argument("--eval_glob", required=True, help="Glob for locked test/eval JSONL trajectories.")
    parser.add_argument("--eval_role", choices=("locked_test", "development"), default="locked_test")
    parser.add_argument(
        "--output_dir",
        default="artifacts/patchworld/results",
        help="Output directory for generated models and benchmark reports.",
    )
    parser.add_argument("--max_train", type=int, default=0, help="Max train trajectories; <=0 uses all.")
    parser.add_argument("--max_val", type=int, default=0, help="Max validation trajectories; <=0 uses all.")
    parser.add_argument(
        "--max_val_select",
        type=int,
        default=0,
        help=(
            "Max val_select trajectories; <=0 falls back to --max_val. Separate from --max_val "
            "because val_repair drives CEGIS LLM spend while val_select only scores already-built "
            "candidates, so the acceptance split can be widened for free."
        ),
    )
    parser.add_argument("--max_eval", type=int, default=0, help="Max eval trajectories; <=0 uses all.")
    parser.add_argument(
        "--offline_cohort",
        default="",
        help=(
            "Frozen offline cohort JSON from scripts/build_offline_cohort.py. When given, the "
            "locked-test transitions scored for L1/L2/L3 come from the cohort instead of a "
            "per-run sample, so PatchWorld and the external baselines share one denominator."
        ),
    )
    parser.add_argument(
        "--offline_cohort_key",
        default="primary",
        help="Which cohort inside --offline_cohort to use (primary or llm_direct).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for trajectory subsampling and LLM sampling (also separates LLM-cache entries).",
    )

    parser.add_argument(
        "--model",
        default="deepseek-ai/DeepSeek-V4-Flash-0731",
        help="OpenAI-compatible model identifier for induction.",
    )
    parser.add_argument("--induction_strategy", default="tracepatch", choices=["tracepatch", "naive_induction"])
    parser.add_argument("--max_refine_rounds", type=int, default=15)
    parser.add_argument("--contrastive_max_per_pattern", type=int, default=5)
    parser.add_argument("--contrastive_max_transitions", type=int, default=60)
    parser.add_argument("--patch_candidates_per_round", type=int, default=4)
    parser.add_argument("--patch_beam_size", type=int, default=2)
    parser.add_argument("--patch_no_improve_patience", type=int, default=2)

    parser.add_argument("--run_rollout", action="store_true", help="Compute autoregressive rollout metrics (RQ2-style).")
    parser.add_argument("--rollout_horizon", type=int, default=15)
    parser.add_argument("--rollout_steps", default="1,2,3,5,8,10,15")

    parser.add_argument(
        "--use_residual_memory",
        action="store_true",
        help="Evaluate train-only residual memory wrapper in addition to base symbolic model.",
    )
    parser.add_argument("--residual_memory_max_entries", type=int, default=0)
    parser.add_argument("--residual_memory_min_count", type=int, default=1)
    parser.add_argument("--residual_memory_min_confidence", type=float, default=1.0)
    parser.add_argument(
        "--use_belief_residual",
        action="store_true",
        help="Synthesize & evaluate BeliefExecutableResidualWorldModel (PatchWorld v2).",
    )
    parser.add_argument("--belief_residual_max_patches", type=int, default=5)
    parser.add_argument("--belief_residual_candidates", type=int, default=2)

    parser.add_argument(
        "--existing_model_path",
        default=None,
        help="Optional path to an already-induced world model .py file (skips base induction, runs RQ1/RQ2 & residual evaluation).",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    train_all = _load_trajs(args.train_glob)
    eval_all = _load_trajs(args.eval_glob)
    val_repair_all = _load_trajs(args.val_repair_glob) if args.val_repair_glob else []
    val_select_all = _load_trajs(args.val_select_glob) if args.val_select_glob else []

    locked_eval_hashes = set(_hash_paths(args.eval_glob).values())
    for role, pattern in (
        ("train", args.train_glob),
        ("val_repair", args.val_repair_glob),
        ("val_select", args.val_select_glob),
    ):
        if not pattern:
            continue
        shared = locked_eval_hashes & set(_hash_paths(pattern).values())
        if shared:
            raise SystemExit(
                f"{role} split shares files with the locked test split "
                f"(sha256={sorted(shared)}); the locked test must never feed proposal, "
                "acceptance, or selection."
            )

    try:
        train_all = reject_locked_test_split(train_all, "train")
        val_repair_all = reject_locked_test_split(val_repair_all, "proposal (val_repair)")
        val_select_all = reject_locked_test_split(
            val_select_all, "acceptance/selection (val_select)"
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    train_trajs = _subsample(train_all, args.max_train, args.seed)
    pool_indices = {id(t): i for i, t in enumerate(train_all)}
    selected_train_indices = [pool_indices[id(t)] for t in train_trajs]
    decision_train_trajs = train_all[:DECISION_CANDIDATE_TRAIN_CAP]
    val_repair_trajs = _subsample(val_repair_all, args.max_val, args.seed + 2) if val_repair_all else None
    repair_indices = {id(t): i for i, t in enumerate(val_repair_all)}
    selected_val_repair_indices = [repair_indices[id(t)] for t in (val_repair_trajs or [])]
    max_val_select = args.max_val_select if args.max_val_select > 0 else args.max_val
    val_select_trajs = _subsample(val_select_all, max_val_select, args.seed + 3) if val_select_all else []
    # Offline cohort: when a frozen cohort file is given, the locked-test transitions
    # that every method scores are read from it instead of being sampled per run, so
    # PatchWorld and the external baselines share one L1/L2/L3 denominator.
    offline_cohort: Dict | None = None
    cohort_meta: Dict | None = None
    if args.offline_cohort:
        cohort_file = Path(args.offline_cohort)
        if not cohort_file.exists():
            raise SystemExit(f"--offline_cohort not found: {cohort_file}")
        cohort_doc = json.loads(cohort_file.read_text(encoding="utf-8"))
        if str(cohort_doc.get("env", "")) != args.env:
            raise SystemExit(
                f"--offline_cohort env mismatch: file={cohort_doc.get('env')!r} run={args.env!r}"
            )
        declared_source = {item["path"]: item["sha256"] for item in cohort_doc.get("source_files", [])}
        if declared_source != _hash_paths(args.eval_glob):
            raise SystemExit("--offline_cohort source files differ from the current evaluation inputs")
        spec = (cohort_doc.get("cohorts") or {}).get(args.offline_cohort_key)
        if not spec:
            raise SystemExit(
                f"--offline_cohort has no cohort {args.offline_cohort_key!r} "
                f"(available: {sorted((cohort_doc.get('cohorts') or {}).keys())})"
            )
        eval_trajs, cohort_desc = select_transition_cohort(
            eval_all,
            transition_ids=spec.get("transition_ids"),
            max_horizon=spec.get("max_horizon"),
            cohort_id=str(spec.get("cohort_id", "")),
            require_all=True,
        )
        offline_cohort = cohort_desc
        if cohort_desc['cohort_sha256'] != spec['cohort_sha256']:
            raise SystemExit('Resolved transition IDs differ from declared cohort digest')
        cohort_meta = {
            "source": str(cohort_file),
            "source_sha256": hashlib.sha256(cohort_file.read_bytes()).hexdigest(),
            "cohort_key": args.offline_cohort_key,
            "declared_cohort_sha256": spec.get("cohort_sha256"),
            "resolved": cohort_desc,
        }
    else:
        eval_trajs = _subsample(eval_all, args.max_eval, args.seed + 1)

    if (args.use_residual_memory or args.use_belief_residual) and not val_select_trajs:
        raise SystemExit(
            "--val_select_glob is required when residual variants are enabled: variant "
            "acceptance and arm selection must be scored on val_select, never on val_repair "
            "or the locked test split."
        )

    # Raw per-transition predictions are kept so any fidelity number in the paper can
    # be recomputed, or rescored under a different metric, without re-running the LLM.
    prediction_records: Dict[str, List[Dict]] = {
        "simple_state": [],
        "simple_state_residual": [],
        "belief_executable_residual": [],
    }

    out_dir = Path(args.output_dir)
    model_dir = out_dir / "generated_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = model_dir / f"{args.env}_patchworld_{ts}.py"

    llm = LLMClient(model=args.model, seed=args.seed)
    inducer = Inducer(
        llm=llm,
        max_refine_rounds=args.max_refine_rounds,
        contrastive_max_per_pattern=args.contrastive_max_per_pattern,
        contrastive_max_transitions=args.contrastive_max_transitions,
        induction_strategy=args.induction_strategy,
        patch_candidates_per_round=args.patch_candidates_per_round,
        patch_beam_size=args.patch_beam_size,
        patch_no_improve_patience=args.patch_no_improve_patience,
        verbose=args.verbose,
        show_progress=args.verbose,
        induction_track="simple_state",
    )

    t_induce0 = time.perf_counter()
    if args.existing_model_path:
        src_model = Path(args.existing_model_path)
        if not src_model.exists():
            raise SystemExit(f"existing_model_path not found: {src_model}")
        code = src_model.read_text(encoding="utf-8")
        if src_model.resolve() != model_path.resolve():
            model_path.write_text(code, encoding="utf-8")
        induce_wall_s = 0.0
    else:
        if args.verbose:
            print(
                f"[patchworld-benchmark] inducing model for env={args.env} "
                f"train={len(train_trajs)} val_repair={len(val_repair_trajs) if val_repair_trajs else 'auto_train_split'} "
                f"locked_eval={len(eval_trajs)}"
            )
        # Strictly isolate locked eval_trajs from CEGIS repair!
        code = inducer.induce(args.env, train_trajs, validation_trajectories=val_repair_trajs)
        induce_wall_s = round(time.perf_counter() - t_induce0, 3)
        model_path.write_text(code, encoding="utf-8")

    model, load_error = load_model_from_code(code)
    if load_error or model is None:
        raise SystemExit(f"Generated model failed to load: {load_error}")

    induction_scoring_split = None
    if not args.existing_model_path:
        induction_scoring_split = "val_repair" if val_repair_trajs else "train"

    report: Dict[str, object] = {
        "timestamp": datetime.now().isoformat(),
        "env": args.env,
        "model": args.model,
        "seed": args.seed,
        "eval_role": args.eval_role,
        "train_glob": args.train_glob,
        "val_repair_glob": args.val_repair_glob,
        "val_repair_role": "optimization_replay_split_not_independent_validation",
        "val_select_glob": args.val_select_glob,
        "eval_glob": args.eval_glob,
        "provenance": {
            "symbolic_model_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "train_sha256": _hash_paths(args.train_glob),
            "selected_train_indices": selected_train_indices,
            "selected_train_indices_sha256": hashlib.sha256(json.dumps(selected_train_indices).encode()).hexdigest(),
            "val_repair_sha256": _hash_paths(args.val_repair_glob),
            "selected_val_repair_indices": selected_val_repair_indices,
            "selected_val_repair_indices_sha256": hashlib.sha256(json.dumps(selected_val_repair_indices).encode()).hexdigest(),
            "val_select_sha256": _hash_paths(args.val_select_glob),
            ("locked_eval_sha256" if args.eval_role == "locked_test" else "development_eval_sha256"): _hash_paths(args.eval_glob),
        },
        "train_stats_pool": get_stats(train_all),
        "val_repair_stats_pool": get_stats(val_repair_all) if val_repair_all else None,
        "val_select_stats_pool": get_stats(val_select_all) if val_select_all else None,
        "eval_stats_pool": get_stats(eval_all),
        "train_size_used": len(train_trajs),
        "val_repair_size_used": len(val_repair_trajs) if val_repair_trajs else 0,
        "val_select_size_used": len(val_select_trajs),
        "eval_size_used": len(eval_trajs),
        "induction": {
            "strategy": args.induction_strategy,
            "max_refine_rounds": args.max_refine_rounds,
            "wall_clock_s": induce_wall_s,
            "candidate_scoring_split": induction_scoring_split,
            "candidate_scoring_items": 0
            if induction_scoring_split is None
            else (
                len(val_repair_trajs)
                if induction_scoring_split == "val_repair" and val_repair_trajs
                else len(train_trajs)
            ),
            "candidate_scoring_owner": None
            if induction_scoring_split is None
            else "patchworld/worldmodel_inducer.py",
            "stats": dict(inducer.last_induce_stats or {}),
            "llm_usage": llm.get_usage(),
        },
        "symbolic_model_path": str(model_path),
        "data_roles": {
            "train": {
                "role": "optimization_fit_and_proposal",
                "n_trajectories_loaded": len(train_all),
                "n_used_for_induction": len(train_trajs),
                "used_for_base_program_candidate_scoring": induction_scoring_split == "train",
            },
            "val_repair": {
                "role": "proposal_and_optimization_replay_split",
                "n_trajectories_loaded": len(val_repair_all),
                "n_used_for_proposal": len(val_repair_trajs) if val_repair_trajs else 0,
                "used_for_patch_proposal": True,
                "used_for_patch_acceptance": False,
                "used_for_arm_selection": False,
                "used_for_base_program_candidate_scoring": induction_scoring_split
                == "val_repair",
            },
            "val_select": {
                "role": "sole_acceptance_and_arm_selection_split",
                "n_trajectories_loaded": len(val_select_all),
                "n_used_for_acceptance": len(val_select_trajs),
                "used_for_patch_acceptance": bool(val_select_trajs),
                "used_for_arm_selection": bool(val_select_trajs),
                "used_for_base_program_candidate_scoring": False,
            },
            args.eval_role: {
                "role": "reporting_only_never_used_for_any_decision",
                "n_trajectories_loaded": len(eval_all),
                "n_used_for_reporting": len(eval_trajs),
                "used_for_acceptance": False,
            },
            "locked_test_guard": {
                "passed": True,
                "checked_splits": ["train", "val_repair", "val_select"],
                "method": "split_label_and_sha256_file_overlap_with_locked_eval",
            },
        },
        "simple_state": _evaluate_model(
            model,
            train_trajs,
            eval_trajs,
            args.env,
            cohort=offline_cohort,
            transition_recorder=prediction_records["simple_state"],
            decision_train_trajectories=decision_train_trajs,
        ),
    }
    if val_select_trajs:
        report["simple_state"]["val_select"] = _val_select_block(model, val_select_trajs, args.env)

    residual_model = None
    if args.use_residual_memory:
        residual_model = EpisodicResidualWorldModel(
            model,
            train_trajs,
            env_name=args.env,
            max_entries=args.residual_memory_max_entries,
            min_count=args.residual_memory_min_count,
            min_confidence=args.residual_memory_min_confidence,
        )
        report["simple_state_residual"] = _evaluate_model(
            residual_model,
            train_trajs,
            eval_trajs,
            args.env,
            cohort=offline_cohort,
            transition_recorder=prediction_records["simple_state_residual"],
            decision_train_trajectories=decision_train_trajs,
        )
        report["residual_memory"] = {
            "stats": residual_model.residual_stats,
            "config": {"max_entries": args.residual_memory_max_entries,
                       "min_count": args.residual_memory_min_count,
                       "min_confidence": args.residual_memory_min_confidence},
        }

    belief_res_model = None
    if args.use_belief_residual:
        t_bres0 = time.perf_counter()
        belief_res_model = BeliefExecutableResidualWorldModel.from_trajectories(
            model,
            train_trajs,
            val_repair_trajectories=val_repair_trajs,
            val_select_trajectories=val_select_trajs,
            llm_client=llm,
            base_code=code,
            env_name=args.env,
            max_patches=args.belief_residual_max_patches,
            candidates_per_cluster=args.belief_residual_candidates,
        )
        bres_wall_s = round(time.perf_counter() - t_bres0, 3)
        sidecar_path = model_dir / f"{args.env}_patchworld_{ts}.belief_sidecar.json"
        belief_res_model.save_sidecar(sidecar_path)
        report['provenance']['belief_sidecar_sha256'] = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
        report["belief_sidecar_path"] = str(sidecar_path)
        report["belief_executable_residual"] = _evaluate_model(
            belief_res_model,
            train_trajs,
            eval_trajs,
            args.env,
            cohort=offline_cohort,
            transition_recorder=prediction_records["belief_executable_residual"],
            decision_train_trajectories=decision_train_trajs,
        )
        report["belief_residual_meta"] = {
            "wall_clock_s": bres_wall_s,
            "stats": belief_res_model.residual_stats,
            "acceptance": belief_res_model.acceptance_record,
        }

    if val_select_trajs:
        arm_models: Dict[str, object] = {"simple_state": model}
        if residual_model is not None:
            arm_models["simple_state_residual"] = residual_model
        if belief_res_model is not None:
            arm_models["belief_executable_residual"] = belief_res_model
        arm_scores: Dict[str, Dict[str, float]] = {}
        for arm_name, arm_model in arm_models.items():
            arm_report = report.setdefault(arm_name, {})
            block = arm_report.get("val_select") if isinstance(arm_report, dict) else None
            if block is None:
                block = _val_select_block(arm_model, val_select_trajs, args.env)
                arm_report["val_select"] = block
            arm_scores[arm_name] = _selection_metrics(block)
        arm_order = ["simple_state", "simple_state_residual", "belief_executable_residual"]
        selected_arm = max(
            arm_scores,
            key=lambda name: (
                arm_scores[name]["mean_token_f1"],
                arm_scores[name]["state_match_rate"],
                arm_scores[name]["coverage"],
                arm_scores[name]["experience_fit_overall"],
                -arm_order.index(name),
            ),
        )
        report["arm_selection"] = {
            "decision_split": "val_select",
            "proposal_split": "train+val_repair",
            "n_trajectories": len(val_select_trajs),
            "n_transitions": arm_scores[selected_arm]["n_transitions"],
            "metric_priority": [
                "mean_token_f1",
                "state_match_rate",
                "coverage",
                "experience_fit_overall",
            ],
            "tie_break": "prefer_simpler_arm",
            "arms_scored": arm_scores,
            "selected_arm": selected_arm,
            "selected_metrics": arm_scores[selected_arm],
            "arms_accepted": 1,
            "arms_rejected": len(arm_scores) - 1,
            "locked_test_used": False,
        }

    if args.run_rollout:
        rollout_steps = [int(s.strip()) for s in args.rollout_steps.split(",") if s.strip()]
        report["rq2_rollout"] = {
            "simple_state": compute_autoregressive_rollout_token_f1(
                model,
                eval_trajs,
                max_horizon=args.rollout_horizon,
                report_steps=rollout_steps,
                cohort=offline_cohort,
            )
        }
        if residual_model is not None:
            report["rq2_rollout"]["simple_state_residual"] = compute_autoregressive_rollout_token_f1(
                residual_model,
                eval_trajs,
                max_horizon=args.rollout_horizon,
                report_steps=rollout_steps,
                cohort=offline_cohort,
            )
        if belief_res_model is not None:
            report["rq2_rollout"]["belief_executable_residual"] = compute_autoregressive_rollout_token_f1(
                belief_res_model,
                eval_trajs,
                max_horizon=args.rollout_horizon,
                report_steps=rollout_steps,
                cohort=offline_cohort,
            )

    report["offline_cohort"] = cohort_meta or {
        "source": None,
        "cohort_key": None,
        "note": "no frozen cohort: locked-test transitions were sampled for this run only",
    }

    sidecars: Dict[str, Dict] = {}
    for arm, records in prediction_records.items():
        if not records:
            continue
        sidecar = write_transition_sidecar(
            out_dir / "predictions" / f"{args.env}_{arm}_{ts}.jsonl.gz",
            records,
        )
        sidecars[arm] = sidecar
    if sidecars:
        report["prediction_sidecars"] = sidecars

    report['total_llm_usage'] = llm.get_usage()
    if belief_res_model is not None:
        report['belief_residual_meta']['stats'] = belief_res_model.residual_stats

    report_path = out_dir / f"benchmark_{args.env}_{ts}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[patchworld-benchmark] model:  {model_path}")
    print(f"[patchworld-benchmark] report: {report_path}")


if __name__ == "__main__":
    main()
