from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from patchworld.worldmodel_base import (
    BaseWorldModel,
    GraphState,
    canonicalize_action_template,
    default_abstract_belief_key,
)
from patchworld.worldmodel_data import Trajectory
from patchworld.worldmodel_evaluator import _token_f1, compute_observation_fit
from patchworld.worldmodel_validator import _call_with_timeout


LOCKED_TEST_SPLIT_NAMES = frozenset({"test", "locked_test", "eval"})


def reject_locked_test_split(trajectories: Iterable[Trajectory], role: str) -> List[Trajectory]:
    """Materialize `trajectories`, refusing any that carry the locked test-split label."""
    trajs = list(trajectories)
    offenders = sorted(
        {
            str(t.split).strip().lower()
            for t in trajs
            if str(t.split).strip().lower() in LOCKED_TEST_SPLIT_NAMES
        }
    )
    if offenders:
        raise ValueError(
            f"{role} was handed locked test-split trajectories (split={offenders}); "
            "the locked test split must never be used for proposal, acceptance, or selection."
        )
    return trajs


BELIEF_RESIDUAL_PATCH_PROMPT = """You are synthesizing a guarded executable Python **Belief-State Residual Patch** for a symbolic world model in `{env_name}`.

Unlike text-memorization residuals, a Belief-State Residual Patch operates directly on the structured `belief` state produced by `BaseWorldModel` so that multi-step rollouts (`b_t -> b_{{t+1}} -> ... -> b_{{t+H}}`) propagate repaired latent state accurately.

### Base World Model Code (Reference)
```python
{base_code_excerpt}
```

### Clustered Failure Counterexamples (`b_t`, `action`, `sym_next_belief`, `oracle_next_belief`, `sym_obs`, `true_next_obs`)
 Cluster Action Signature: `{cluster_signature}`
{counterexamples_block}

### Task
Write ONE self-contained Python class `GeneratedBeliefPatch` implementing:
```python
import copy
import re

class GeneratedBeliefPatch:
    name = "{patch_name}"
    action_regex = r"{action_regex_hint}"

    def guard(self, belief, action: str, sym_next_belief) -> bool:
        \"\"\"Return True ONLY when `belief` and `action` match the specific structural condition where the base model fails.\"\"\"
        ...

    def apply_belief(self, belief, action: str, sym_next_belief):
        \"\"\"Return a NEW (copied) repaired `next_belief` preserving all existing fields & types of `sym_next_belief`.\"\"\"
        ...

    def apply_readout(self, belief, action: str, patched_next_belief, sym_obs: str):
        \"\"\"Return repaired observation string `str` if `readout_observation(patched_next_belief, action)` still misses the target format, OR return `None` to delegate rendering to the base model's `readout_observation(patched_next_belief, action)`.\"\"\"
        return None
```

STRICT RULES:
1. Pure Python stdlib only (`re`, `copy`, `math`, `collections`). No network/file I/O, no external imports.
2. NEVER mutate `belief` or `sym_next_belief` in place — copy before modifying.
3. GENERALIZE ACROSS ENTITY INSTANCES/TYPES: Do NOT overfit `guard(...)` to one example noun (e.g. do NOT check `loc.startswith("desk")` if the failure applies to ANY receptacle `<rec> #`!). Match structural conditions on `belief` (`location`, `receptacles`, `object_locations`, `receptacle_states`, `inventory`, etc.).
4. Prefer fixing `apply_belief` so symbolic state stays consistent across multi-step rollouts; ALSO return a concrete string from `apply_readout` whenever the base model's `readout_observation` would return `"Nothing happens."` or miss the target observation template!
5. Output ONLY valid Python code inside ```python ... ```.
"""


def _safe_copy_belief(belief: Any) -> Any:
    try:
        return copy.deepcopy(belief)
    except Exception:
        if isinstance(belief, dict):
            return dict(belief)
        return belief


def _extract_belief_dict(belief: Any) -> Dict[str, Any]:
    if isinstance(belief, dict):
        return belief
    if isinstance(belief, GraphState):
        return belief.metadata if isinstance(belief.metadata, dict) else {}
    if hasattr(belief, "__dict__") and isinstance(belief.__dict__, dict):
        return belief.__dict__
    return {}


def _scalar_or_short_repr(val: Any, depth: int = 0) -> Any:
    if isinstance(val, (bool, int, float)) or val is None:
        return val
    if isinstance(val, str) and len(val) <= 140:
        return val
    if isinstance(val, (set, frozenset, list, tuple)):
        items = list(val)[:15]
        if all(isinstance(x, (str, int, float, bool)) for x in items):
            return sorted(str(x) for x in items) if isinstance(val, (set, frozenset)) else items
    if isinstance(val, dict) and depth < 2:
        out: Dict[str, Any] = {}
        for k, v in list(val.items())[:15]:
            sub = _scalar_or_short_repr(v, depth + 1)
            if sub is not None and sub != {} and sub != []:
                out[str(k)] = sub
        return out
    return None


def compute_belief_delta(sym_next: Any, oracle_next: Any) -> Dict[str, Any]:
    """Compute scalar/shallow field differences `oracle_next - sym_next` for dict-like beliefs."""
    d_sym = _extract_belief_dict(sym_next)
    d_ora = _extract_belief_dict(oracle_next)
    if not d_sym and not d_ora:
        return {}
    skip = {
        "message",
        "raw_obs",
        "raw_observation",
        "last_obs",
        "history",
        "obs_history",
        "action_history",
        "possible_words",
        "candidate_words",
    }
    delta: Dict[str, Any] = {}
    for key in sorted(set(d_sym.keys()) | set(d_ora.keys()), key=str):
        ks = str(key)
        if ks in skip or ks.startswith("_"):
            continue
        vs = _scalar_or_short_repr(d_sym.get(key))
        vo = _scalar_or_short_repr(d_ora.get(key))
        if vo is not None and vs != vo:
            delta[ks] = vo
    return delta


def _coarse_action_verb(action: str) -> str:
    a = " ".join((action or "").strip().lower().split())
    if not a:
        return "empty"
    if "[" in a:
        return a.split("[", 1)[0].strip() + "[...]"
    tokens = a.split(" ")
    if len(tokens) >= 2 and tokens[0] in {"go", "pick", "put", "turn", "toggle", "look", "move", "take"}:
        return f"{tokens[0]} {tokens[1]}"
    return tokens[0]


def _is_noop_observation(
    obs: str,
    next_obs: str,
    *,
    action: str = "",
    reward: float = 0.0,
    done: bool = False,
) -> bool:
    if done or abs(float(reward or 0.0)) > 1e-6:
        return False
    n = " ".join((next_obs or "").strip().lower().split())
    o = " ".join((obs or "").strip().lower().split())
    a = " ".join((action or "").strip().lower().split())
    if not n:
        return True
    if n == o:
        if a.startswith("click[") and a not in {
            "click[< prev]",
            "click[next >]",
            "click[back to search]",
        }:
            return False
        return True
    strict_noop_phrases = (
        "nothing happens",
        "invalid action",
        "not a valid action",
        "unknown command",
        "no known action",
        "cannot do that",
        "can't do that",
    )
    if any(p in n for p in strict_noop_phrases):
        return True
    if len(n) <= 200:
        short_noop_phrases = (
            "you can't",
            "you cannot",
            "blocked",
            "could not",
        )
        if any(p in n for p in short_noop_phrases):
            return True
    return False


@dataclass
class BeliefSignatureBucket:
    count: int = 0
    f1_sum: float = 0.0
    noop_count: int = 0
    pos_reward_count: int = 0
    traj_success_count: int = 0
    reward_sum: float = 0.0
    delta_votes: Dict[str, int] = field(default_factory=dict)
    delta_payloads: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "f1_sum": self.f1_sum,
            "noop_count": self.noop_count,
            "pos_reward_count": self.pos_reward_count,
            "traj_success_count": self.traj_success_count,
            "reward_sum": self.reward_sum,
            "delta_votes": self.delta_votes,
            "delta_payloads": self.delta_payloads,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BeliefSignatureBucket":
        return cls(
            count=int(raw.get("count", 0)),
            f1_sum=float(raw.get("f1_sum", 0.0)),
            noop_count=int(raw.get("noop_count", 0)),
            pos_reward_count=int(raw.get("pos_reward_count", 0)),
            traj_success_count=int(raw.get("traj_success_count", 0)),
            reward_sum=float(raw.get("reward_sum", 0.0)),
            delta_votes=dict(raw["delta_votes"]),
            delta_payloads=dict(raw["delta_payloads"]),
        )


def _compile_patch_source(source: str) -> Tuple[Optional[Any], Optional[str]]:
    """Validate AST safety and instantiate `GeneratedBeliefPatch` (or first patch class)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return None, f"SyntaxError: {exc}"

    forbidden_imports = {"os", "sys", "subprocess", "socket", "requests", "urllib", "pathlib", "shutil", "pickle"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    return None, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_imports:
                return None, f"forbidden import from: {node.module}"

    ns: Dict[str, Any] = {}
    try:
        exec(compile(tree, "<belief_residual_patch>", "exec"), ns)  # noqa: S102
    except Exception as exc:
        return None, f"exec error: {exc}"

    patch_cls = ns.get("GeneratedBeliefPatch")
    if patch_cls is None:
        for obj in ns.values():
            if isinstance(obj, type) and hasattr(obj, "guard") and hasattr(obj, "apply_belief"):
                patch_cls = obj
                break
    if patch_cls is None:
        return None, "no GeneratedBeliefPatch class with guard/apply_belief found"
    try:
        return patch_cls(), None
    except Exception as exc:
        return None, f"instantiation error: {exc}"


class BeliefExecutableResidualWorldModel(BaseWorldModel):
    """World-model wrapper applying belief-conditioned executable patches & calibrated diagnostics.

    Key advantages over v1 `EpisodicResidualWorldModel` (text-table lookup):
      1. Operates on structured `belief` (`predict_belief`), so repaired state propagates
         through multi-step rollouts (`H=3, 5`) rather than returning cached text at t=1.
      2. Generalizes across unseen surface observations via instance-invariant belief
         signatures `phi(belief, action)` and executable Python `guard(belief, action, sym_next)` predicates.
      3. Exposes calibrated `(p_rel, p_succ, p_valid, expected_reward)` diagnostics conditioned
         on `belief` for downstream tree-search & confidence-gated action selection.
    """

    def __init__(
        self,
        base_model: BaseWorldModel,
        *,
        patch_sources: Optional[List[str]] = None,
        exact_belief_stats: Optional[Dict[str, BeliefSignatureBucket]] = None,
        template_stats: Optional[Dict[str, BeliefSignatureBucket]] = None,
        global_stats: Optional[BeliefSignatureBucket] = None,
        apply_consensus_deltas: bool = True,
        per_patch_timeout_s: float = 0.25,
    ):
        self.base_model = base_model
        self.patch_sources: List[str] = list(patch_sources or [])
        self.patches: List[Any] = []
        for src in self.patch_sources:
            inst, err = _compile_patch_source(src)
            if inst is not None and err is None:
                self.patches.append(inst)

        self.exact_belief_stats: Dict[str, BeliefSignatureBucket] = dict(exact_belief_stats or {})
        self.template_stats: Dict[str, BeliefSignatureBucket] = dict(template_stats or {})
        self.global_stats: BeliefSignatureBucket = global_stats or BeliefSignatureBucket()
        self.apply_consensus_deltas = bool(apply_consensus_deltas)
        self.per_patch_timeout_s = float(per_patch_timeout_s)
        self.acceptance_record: Dict[str, Any] = {}

        # Runtime telemetry (including explicit patch exception tracking)
        self._runtime_calls = 0
        self._patch_hits = 0
        self._delta_hits = 0
        self._patch_exceptions = 0
        self._per_patch_exceptions: Dict[int, int] = {}
        self._last_patch_error: str = ""
        self._last_readout_override: Dict[int, str] = {}

    @classmethod
    def from_trajectories(
        cls,
        base_model: BaseWorldModel,
        train_trajectories: Iterable[Trajectory],
        *,
        val_repair_trajectories: Optional[Iterable[Trajectory]] = None,
        val_select_trajectories: Optional[Iterable[Trajectory]] = None,
        llm_client: Optional[Any] = None,
        base_code: str = "",
        env_name: str = "",
        max_patches: int = 4,
        candidates_per_cluster: int = 2,
        apply_consensus_deltas: bool = True,
    ) -> "BeliefExecutableResidualWorldModel":
        """Build calibrated belief-signature statistics and optionally synthesize executable patches.

        `train` and `val_repair` only propose counterexamples and candidate patches.
        Every keep/reject decision is scored on `val_select`; the locked test split is never read.
        """
        train_list = reject_locked_test_split(train_trajectories, "train")
        val_list = reject_locked_test_split(
            val_repair_trajectories or [], "proposal (val_repair)"
        )
        acceptance_list = reject_locked_test_split(
            val_select_trajectories or [], "acceptance (val_select)"
        )

        exact_stats, tmpl_stats, global_bucket, failure_clusters = mine_belief_residuals(
            base_model,
            train_list,
            extra_trajectories=val_list,
        )

        acceptance_record: Dict[str, Any] = {
            "proposal_split": "train+val_repair",
            "proposal_train_items": len(train_list),
            "proposal_val_repair_items": len(val_list),
            "acceptance_split": "val_select",
            "acceptance_items": len(acceptance_list),
            "locked_test_used": False,
            "patch_induction": {"attempted": False},
            "consensus_deltas": {
                "decision_split": "val_select",
                "acceptance_items": len(acceptance_list),
                "scored": False,
            },
        }

        accepted_sources: List[str] = []
        if llm_client is not None and val_list and failure_clusters and max_patches > 0:
            if not acceptance_list:
                raise ValueError(
                    "Belief-residual patch induction requires a non-empty val_select acceptance "
                    "split; refusing to accept patches on the val_repair proposal split."
                )
            accepted_sources = induce_belief_residual_patches(
                base_model=base_model,
                base_code=base_code,
                env_name=env_name,
                failure_clusters=failure_clusters,
                val_repair_trajectories=val_list,
                acceptance_trajectories=acceptance_list,
                llm_client=llm_client,
                max_patches=max_patches,
                candidates_per_cluster=candidates_per_cluster,
                decision_record=acceptance_record["patch_induction"],
            )
            if accepted_sources:
                # Re-calibrate reliability statistics with accepted patches active!
                patched_probe = cls(
                    base_model,
                    patch_sources=accepted_sources,
                    apply_consensus_deltas=False,
                )
                exact_stats, tmpl_stats, global_bucket, _ = mine_belief_residuals(
                    patched_probe,
                    train_list,
                    extra_trajectories=val_list,
                    collect_failures=False,
                )

        # Validate whether `apply_consensus_deltas=True` helps or harms BOTH 1-step fit
        # and multi-step open-loop rollout on `val_select` (preventing autoregressive drift).
        use_deltas = bool(apply_consensus_deltas)
        delta_record = acceptance_record["consensus_deltas"]
        if use_deltas and acceptance_list:
            from patchworld.worldmodel_evaluator import (
                compute_autoregressive_rollout_token_f1,
                compute_observation_fit,
            )

            eval_slice = acceptance_list[:15]
            probe_off = cls(
                base_model,
                patch_sources=accepted_sources,
                exact_belief_stats=exact_stats,
                template_stats=tmpl_stats,
                global_stats=global_bucket,
                apply_consensus_deltas=False,
            )
            probe_on = cls(
                base_model,
                patch_sources=accepted_sources,
                exact_belief_stats=exact_stats,
                template_stats=tmpl_stats,
                global_stats=global_bucket,
                apply_consensus_deltas=True,
            )
            f1_off = float(compute_observation_fit(probe_off, eval_slice, env_name=env_name).get("mean_token_f1", 0.0))
            f1_on = float(compute_observation_fit(probe_on, eval_slice, env_name=env_name).get("mean_token_f1", 0.0))
            ro_off = float(
                compute_autoregressive_rollout_token_f1(probe_off, eval_slice[:10], max_horizon=5, report_steps=[1, 3, 5]).get(
                    "rollout_auc_token_f1", 0.0
                )
            )
            ro_on = float(
                compute_autoregressive_rollout_token_f1(probe_on, eval_slice[:10], max_horizon=5, report_steps=[1, 3, 5]).get(
                    "rollout_auc_token_f1", 0.0
                )
            )
            regression = f1_on < f1_off - 1e-4 or ro_on < ro_off - 0.005
            if regression:
                use_deltas = False
            delta_record.update(
                {
                    "scored": True,
                    "decision": "disabled" if regression else "enabled",
                    "items": len(eval_slice),
                    "rollout_items": len(eval_slice[:10]),
                    "f1_off": f1_off,
                    "f1_on": f1_on,
                    "rollout_off": ro_off,
                    "rollout_on": ro_on,
                    "accepted": 0 if regression else 1,
                    "rejected": 1 if regression else 0,
                }
            )
        elif use_deltas:
            delta_record["reason"] = "no_val_select_acceptance_split"

        model = cls(
            base_model,
            patch_sources=accepted_sources,
            exact_belief_stats=exact_stats,
            template_stats=tmpl_stats,
            global_stats=global_bucket,
            apply_consensus_deltas=use_deltas,
        )
        model.acceptance_record = acceptance_record
        return model

    @property
    def residual_stats(self) -> Dict[str, Any]:
        calls = max(1, self._runtime_calls)
        return {
            "residual_type": "belief_executable_v2",
            "num_executable_patches": len(self.patches),
            "num_belief_signatures": len(self.exact_belief_stats),
            "num_action_templates": len(self.template_stats),
            "total_indexed_transitions": self.global_stats.count,
            "runtime": {
                "predict_calls": self._runtime_calls,
                "executable_patch_hits": self._patch_hits,
                "consensus_delta_hits": self._delta_hits,
                "patch_exceptions": self._patch_exceptions,
                "per_patch_exceptions": dict(self._per_patch_exceptions),
                "last_patch_error": self._last_patch_error,
                "patch_hit_rate": round(self._patch_hits / float(calls), 4) if self._runtime_calls else 0.0,
            },
        }

    def save_sidecar(self, path: Path) -> None:
        payload = {
            "version": "belief_residual_v3",
            "per_patch_timeout_s": self.per_patch_timeout_s,
            "apply_consensus_deltas": self.apply_consensus_deltas,
            "patch_sources": self.patch_sources,
            "global_stats": self.global_stats.to_dict(),
            "template_stats": {k: v.to_dict() for k, v in self.template_stats.items()},
            "exact_belief_stats": {k: v.to_dict() for k, v in self.exact_belief_stats.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_sidecar(cls, base_model: BaseWorldModel, path: Path) -> "BeliefExecutableResidualWorldModel":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("version") != "belief_residual_v3":
            raise ValueError(f"Unsupported belief sidecar version in {path}; regenerate it from induction")
        model = cls(
            base_model,
            patch_sources=list(raw.get("patch_sources") or []),
            exact_belief_stats={
                k: BeliefSignatureBucket.from_dict(v) for k, v in (raw.get("exact_belief_stats") or {}).items()
            },
            template_stats={
                k: BeliefSignatureBucket.from_dict(v) for k, v in (raw.get("template_stats") or {}).items()
            },
            global_stats=BeliefSignatureBucket.from_dict(raw.get("global_stats") or {}),
            apply_consensus_deltas=bool(raw.get("apply_consensus_deltas", True)),
            per_patch_timeout_s=float(raw["per_patch_timeout_s"]),
        )
        if len(model.patches) != len(model.patch_sources):
            raise ValueError(f"Some accepted belief patches failed to load from {path}")
        return model

    # ------------------------------------------------------------------
    # BaseWorldModel interface delegation + belief-residual execution
    # ------------------------------------------------------------------
    def parse_observation(self, obs_text: str) -> Dict:
        return self.base_model.parse_observation(obs_text)

    def extract_valid_action_forms(self) -> Dict[str, List[str]]:
        return self.base_model.extract_valid_action_forms()

    def init_belief(self) -> Any:
        return self.base_model.init_belief()

    def init_belief_from_observation(self, obs_text: str) -> Any:
        return self.base_model.init_belief_from_observation(obs_text)

    def abstract_belief_key(self, belief: Any, action: str = "") -> str:
        if hasattr(self.base_model, "abstract_belief_key"):
            try:
                return str(self.base_model.abstract_belief_key(belief, action))
            except Exception:
                pass
        return default_abstract_belief_key(belief, action)

    def check_precondition(self, belief: Any, action: str) -> Tuple[bool, str]:
        if hasattr(self.base_model, "check_precondition"):
            ok, reason = self.base_model.check_precondition(belief, action)
            if not ok:
                return False, reason
        action_norm = " ".join((action or "").strip().lower().split())
        if action_norm.startswith("click["):
            # WebShop/SciWorld click transitions may leave the visible text identical while
            # still navigating, buying, or opening a container; never prune them as no-ops.
            return True, ""
        sig = self.abstract_belief_key(belief, action)
        eb = self.exact_belief_stats.get(sig)
        if eb is not None and eb.count >= 5 and eb.noop_count == eb.count and eb.pos_reward_count == 0:
            try:
                predicted = self.base_model.predict_belief(_safe_copy_belief(belief), action)
                state = _extract_belief_dict(predicted)
                if bool(state.get("done")) or bool(state.get("terminal")):
                    return True, ""
                if hasattr(self.base_model, "predict_signals"):
                    signals = self.base_model.predict_signals(belief, action, predicted)
                    if bool(signals.get("done")) or bool(signals.get("terminal")):
                        return True, ""
            except Exception:
                pass
            return False, f"empirical_exact_noop_in_belief(n={eb.count})"
        return True, ""

    def predict_belief(self, belief: Any, action: str) -> Any:
        self._runtime_calls += 1
        sym_next = self.base_model.predict_belief(belief, action)
        current_next = sym_next
        patched_by_code = False
        readout_override: Optional[str] = None

        for p_idx, patch in enumerate(self.patches):
            action_pat = getattr(patch, "action_regex", "")
            if action_pat:
                try:
                    if not re.search(action_pat, (action or "").strip(), flags=re.IGNORECASE):
                        continue
                except re.error:
                    pass
            try:
                matched = bool(
                    _call_with_timeout(
                        patch.guard, belief, action, current_next, timeout_s=self.per_patch_timeout_s
                    )
                )
            except Exception as exc:
                self._patch_exceptions += 1
                self._per_patch_exceptions[p_idx] = self._per_patch_exceptions.get(p_idx, 0) + 1
                self._last_patch_error = f"guard[{p_idx}]: {type(exc).__name__}: {exc}"
                matched = False
            if not matched:
                continue
            try:
                candidate_next = _call_with_timeout(
                    patch.apply_belief,
                    _safe_copy_belief(belief),
                    action,
                    _safe_copy_belief(current_next),
                    timeout_s=self.per_patch_timeout_s,
                )
                if candidate_next is not None:
                    current_next = candidate_next
                    patched_by_code = True
                if hasattr(patch, "apply_readout"):
                    sym_obs = self.base_model.readout_observation(current_next, action)
                    ov = _call_with_timeout(
                        patch.apply_readout,
                        belief,
                        action,
                        current_next,
                        sym_obs,
                        timeout_s=self.per_patch_timeout_s,
                    )
                    if isinstance(ov, str) and ov.strip():
                        readout_override = ov
            except Exception as exc:
                self._patch_exceptions += 1
                self._per_patch_exceptions[p_idx] = self._per_patch_exceptions.get(p_idx, 0) + 1
                self._last_patch_error = f"apply[{p_idx}]: {type(exc).__name__}: {exc}"
                continue

        if patched_by_code:
            self._patch_hits += 1
        elif self.apply_consensus_deltas:
            sig = self.abstract_belief_key(belief, action)
            bucket = self.exact_belief_stats.get(sig)
            if bucket is not None and bucket.count >= 2 and bucket.delta_votes:
                top_sig, top_votes = max(bucket.delta_votes.items(), key=lambda kv: kv[1])
                if top_votes / float(bucket.count) >= 0.85:
                    delta = bucket.delta_payloads.get(top_sig)
                    if delta and isinstance(current_next, dict):
                        copied = _safe_copy_belief(current_next)
                        for dk, dv in delta.items():
                            orig_val = copied.get(dk)
                            if isinstance(orig_val, set) and isinstance(dv, list):
                                copied[dk] = set(dv)
                            elif isinstance(orig_val, tuple) and isinstance(dv, list):
                                copied[dk] = tuple(dv)
                            else:
                                copied[dk] = copy.deepcopy(dv)
                        current_next = copied
                        self._delta_hits += 1

        if readout_override is not None:
            if isinstance(current_next, dict):
                current_next = _safe_copy_belief(current_next)
                current_next["_patchworld_readout_override"] = readout_override
            else:
                self._last_readout_override[id(current_next)] = readout_override

        return current_next

    def correct_belief(self, belief_prior: Any, obs_text: str) -> Any:
        if isinstance(belief_prior, dict) and "_patchworld_readout_override" in belief_prior:
            cleaned = dict(belief_prior)
            cleaned.pop("_patchworld_readout_override", None)
            belief_prior = cleaned
        corrected = self.base_model.correct_belief(belief_prior, obs_text)
        for patch in self.patches:
            if hasattr(patch, "apply_correct"):
                try:
                    patched_corr = _call_with_timeout(
                        patch.apply_correct,
                        belief_prior,
                        obs_text,
                        _safe_copy_belief(corrected),
                        timeout_s=self.per_patch_timeout_s,
                    )
                    if patched_corr is not None:
                        corrected = patched_corr
                except Exception:
                    continue
        return corrected

    def readout_observation(self, belief: Any, action: str = "") -> str:
        if isinstance(belief, dict) and isinstance(belief.get("_patchworld_readout_override"), str):
            return belief["_patchworld_readout_override"]
        ov = self._last_readout_override.pop(id(belief), None)
        if isinstance(ov, str) and ov.strip():
            return ov
        return self.base_model.readout_observation(belief, action)

    def predict_action_diagnostics(self, belief: Any, action: str) -> Dict[str, float]:
        """Return calibrated `(p_rel, p_succ, p_valid, expected_reward, support)` for `(belief, action)`.

        Uses hierarchical Empirical-Bayes smoothing:
          exact `abstract_belief_key(belief, action)` -> `canonicalize_action_template(action)` -> global prior.
        """
        g = self.global_stats
        g_rel = (g.f1_sum + 1.2) / float(g.count + 2.0) if g.count > 0 else 0.55
        g_succ = (g.traj_success_count + 1.0) / float(g.count + 2.0) if g.count > 0 else 0.50
        g_valid = 1.0 - ((g.noop_count + 0.5) / float(g.count + 2.0)) if g.count > 0 else 0.75

        tmpl = canonicalize_action_template(action)
        tb = self.template_stats.get(tmpl)
        if tb is not None and tb.count > 0:
            prior_w = 3.0
            t_rel = (tb.f1_sum + prior_w * g_rel) / float(tb.count + prior_w)
            t_succ = (tb.traj_success_count + prior_w * g_succ) / float(tb.count + prior_w)
            t_valid = ((tb.count - tb.noop_count) + prior_w * g_valid) / float(tb.count + prior_w)
            t_rew = tb.reward_sum / float(tb.count)
        else:
            t_rel, t_succ, t_valid, t_rew = g_rel, g_succ, g_valid, 0.0

        sig = self.abstract_belief_key(belief, action)
        eb = self.exact_belief_stats.get(sig)
        if eb is not None and eb.count > 0:
            prior_w = 2.0
            p_rel = (eb.f1_sum + prior_w * t_rel) / float(eb.count + prior_w)
            p_succ = (eb.traj_success_count + prior_w * t_succ) / float(eb.count + prior_w)
            p_valid = ((eb.count - eb.noop_count) + prior_w * t_valid) / float(eb.count + prior_w)
            exp_rew = (eb.reward_sum + prior_w * t_rew) / float(eb.count + prior_w)
            support = float(eb.count)
        else:
            p_rel, p_succ, p_valid, exp_rew = t_rel, t_succ, t_valid, t_rew
            support = float(tb.count if tb is not None else 0)

        return {
            "p_rel": round(min(1.0, max(0.0, p_rel)), 4),
            "p_succ": round(min(1.0, max(0.0, p_succ)), 4),
            "p_valid": round(min(1.0, max(0.0, p_valid)), 4),
            "expected_reward": round(exp_rew, 4),
            "support": support,
        }

    def predict_signals(
        self,
        belief: Any,
        action: str,
        next_belief: Any = None,
    ) -> Dict[str, float]:
        base_sig = self.base_model.predict_signals(belief, action, next_belief)
        diag = self.predict_action_diagnostics(belief, action)
        reward = base_sig.get("reward", 0.0)
        if abs(reward) < 1e-6 and abs(diag["expected_reward"]) > 0.0:
            reward = diag["expected_reward"]
        uncertainty = max(base_sig.get("epistemic_uncertainty", 0.0), round(1.0 - diag["p_rel"], 4))
        goal_progress = base_sig.get("goal_progress", 0.0)
        if abs(goal_progress) < 1e-6:
            goal_progress = round((diag["p_succ"] - 0.5) * diag["p_valid"], 4)
        return {
            "reward": round(float(reward), 4),
            "done": float(base_sig.get("done", 0.0)),
            "goal_progress": round(float(goal_progress), 4),
            "epistemic_uncertainty": round(float(uncertainty), 4),
            "p_rel": diag["p_rel"],
            "p_succ": diag["p_succ"],
            "p_valid": diag["p_valid"],
        }


def mine_belief_residuals(
    model: BaseWorldModel,
    train_trajectories: List[Trajectory],
    *,
    extra_trajectories: Optional[List[Trajectory]] = None,
    low_f1_threshold: float = 0.65,
    max_examples_per_cluster: int = 8,
    collect_failures: bool = True,
) -> Tuple[
    Dict[str, BeliefSignatureBucket],
    Dict[str, BeliefSignatureBucket],
    BeliefSignatureBucket,
    Dict[str, List[Dict[str, Any]]],
]:
    """Replay trajectories to index `(belief_key, action)` stats & cluster belief-transition failures."""
    exact_stats: Dict[str, BeliefSignatureBucket] = {}
    template_stats: Dict[str, BeliefSignatureBucket] = {}
    global_bucket = BeliefSignatureBucket()
    failure_clusters: Dict[str, List[Dict[str, Any]]] = {}
    cluster_deficits: Dict[str, float] = {}

    all_trajs = list(train_trajectories) + list(extra_trajectories or [])
    for traj in all_trajs:
        if not traj.transitions:
            continue
        traj_succeeded = bool(
            any((st.done and st.reward > 0) or st.reward >= 1.0 for st in traj.transitions)
            or sum(st.reward for st in traj.transitions) > 0.0
        )
        try:
            belief = model.init_belief()
        except Exception:
            continue

        prev_next_obs: Optional[str] = None
        for step_idx, step in enumerate(traj.transitions):
            try:
                if step_idx == 0 or prev_next_obs != step.observation:
                    belief = model.correct_belief(belief, step.observation)
                b_key = (
                    model.abstract_belief_key(belief, step.action)
                    if hasattr(model, "abstract_belief_key")
                    else default_abstract_belief_key(belief, step.action)
                )
                act_tmpl = canonicalize_action_template(step.action)
                sym_next = model.predict_belief(belief, step.action)
                sym_obs = str(model.readout_observation(sym_next, step.action) or "")
                oracle_next = model.correct_belief(_safe_copy_belief(sym_next), step.next_observation)
            except Exception as exc:
                prev_next_obs = None
                if collect_failures:
                    verb = _coarse_action_verb(step.action)
                    c_key = f"{verb}::exception"
                    failure_clusters.setdefault(c_key, [])
                    if len(failure_clusters[c_key]) < max_examples_per_cluster:
                        failure_clusters[c_key].append(
                            {
                                "action": step.action,
                                "obs": (step.observation or "")[:240],
                                "belief": _extract_belief_dict(belief),
                                "sym_next_belief": {},
                                "oracle_next_belief": {},
                                "sym_obs": f"<EXCEPTION: {exc}>",
                                "true_next_obs": (step.next_observation or "")[:240],
                                "f1": 0.0,
                            }
                        )
                continue

            f1 = _token_f1(sym_obs, step.next_observation)
            is_noop = _is_noop_observation(
                step.observation,
                step.next_observation,
                action=step.action,
                reward=step.reward,
                done=step.done,
            )
            delta = compute_belief_delta(sym_next, oracle_next)
            delta_sig = json.dumps(delta, sort_keys=True) if delta else ""

            for bucket in (
                global_bucket,
                template_stats.setdefault(act_tmpl, BeliefSignatureBucket()),
                exact_stats.setdefault(b_key, BeliefSignatureBucket()),
            ):
                bucket.count += 1
                bucket.f1_sum += f1
                if is_noop:
                    bucket.noop_count += 1
                if step.reward > 0:
                    bucket.pos_reward_count += 1
                if traj_succeeded:
                    bucket.traj_success_count += 1
                bucket.reward_sum += float(step.reward)

            if delta_sig:
                eb = exact_stats[b_key]
                eb.delta_votes[delta_sig] = eb.delta_votes.get(delta_sig, 0) + 1
                eb.delta_payloads.setdefault(delta_sig, delta)

            if collect_failures and f1 < low_f1_threshold:
                verb = _coarse_action_verb(step.action)
                delta_keys = ",".join(sorted(delta.keys())[:4]) if delta else "readout_only"
                c_key = f"{verb}::delta[{delta_keys}]"
                cluster_deficits[c_key] = cluster_deficits.get(c_key, 0.0) + (1.0 - f1)
                failure_clusters.setdefault(c_key, [])
                if len(failure_clusters[c_key]) < max_examples_per_cluster:
                    failure_clusters[c_key].append(
                        {
                            "_cluster_deficit": round(cluster_deficits[c_key], 2),
                            "action": step.action,
                            "obs": (step.observation or "")[:240],
                            "belief": {
                                k: _scalar_or_short_repr(v)
                                for k, v in _extract_belief_dict(belief).items()
                                if _scalar_or_short_repr(v) is not None
                            },
                            "sym_next_belief": {
                                k: _scalar_or_short_repr(v)
                                for k, v in _extract_belief_dict(sym_next).items()
                                if _scalar_or_short_repr(v) is not None
                            },
                            "oracle_next_belief": {
                                k: _scalar_or_short_repr(v)
                                for k, v in _extract_belief_dict(oracle_next).items()
                                if _scalar_or_short_repr(v) is not None
                            },
                            "belief_delta": delta,
                            "sym_obs": sym_obs[:240],
                            "true_next_obs": (step.next_observation or "")[:240],
                            "f1": round(f1, 4),
                        }
                    )

            belief = oracle_next
            prev_next_obs = step.next_observation

    for c_key, exs in failure_clusters.items():
        if exs:
            exs[0]["_total_cluster_deficit"] = round(cluster_deficits.get(c_key, float(len(exs))), 3)

    return exact_stats, template_stats, global_bucket, failure_clusters


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text or "", flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return (text or "").strip()


def induce_belief_residual_patches(
    *,
    base_model: BaseWorldModel,
    base_code: str,
    env_name: str,
    failure_clusters: Dict[str, List[Dict[str, Any]]],
    val_repair_trajectories: List[Trajectory],
    acceptance_trajectories: Optional[List[Trajectory]] = None,
    llm_client: Any,
    max_patches: int = 4,
    candidates_per_cluster: int = 2,
    min_f1_gain: float = 0.002,
    decision_record: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Synthesize guarded executable belief patches and verify each one on the acceptance split.

    `val_repair_trajectories` only supplies proposal provenance; every accept/reject metric is
    computed on `acceptance_trajectories` (val_select).
    """
    record = decision_record if decision_record is not None else {}
    record.update(
        {
            "attempted": True,
            "proposal_split": "train+val_repair",
            "proposal_val_repair_items": len(val_repair_trajectories),
            "acceptance_split": "val_select",
            "acceptance_items": len(acceptance_trajectories or []),
            "locked_test_used": False,
            "clusters_ranked": 0,
            "clusters_attempted": 0,
            "candidates_attempted": 0,
            "candidates_llm_failed": 0,
            "candidates_rejected_compile": 0,
            "candidates_rejected_coverage": 0,
            "candidates_rejected_no_gain": 0,
            "candidates_rejected_rollout": 0,
            "candidates_accepted": 0,
            "patches_accepted": 0,
            "patches_rejected": 0,
        }
    )
    if not val_repair_trajectories or not failure_clusters:
        return []
    if not acceptance_trajectories:
        raise ValueError(
            "induce_belief_residual_patches requires a non-empty val_select acceptance split; "
            "refusing to score patch acceptance on val_repair."
        )

    ranked_clusters = sorted(
        failure_clusters.items(),
        key=lambda kv: float(kv[1][0].get("_total_cluster_deficit", len(kv[1]))) if kv[1] else 0.0,
        reverse=True,
    )[: max(max_patches * 2, 4)]

    eval_slice = acceptance_trajectories[: min(40, len(acceptance_trajectories))]
    accepted_sources: List[str] = []
    record["clusters_ranked"] = len(ranked_clusters)
    record["acceptance_slice_items"] = len(eval_slice)
    record["acceptance_rollout_items"] = len(eval_slice[:10])

    current_wrapper = BeliefExecutableResidualWorldModel(
        base_model, patch_sources=accepted_sources, apply_consensus_deltas=False
    )
    baseline_fit = compute_observation_fit(current_wrapper, eval_slice, env_name=env_name)
    best_f1 = float(baseline_fit.get("mean_token_f1", 0.0))
    best_state_match = float(baseline_fit.get("state_match_rate", 0.0))
    best_coverage = float(baseline_fit.get("coverage", 1.0))
    from patchworld.worldmodel_evaluator import compute_autoregressive_rollout_token_f1

    best_rollout = float(
        compute_autoregressive_rollout_token_f1(
            current_wrapper, eval_slice[:10], max_horizon=5, report_steps=[1, 3, 5]
        ).get("rollout_auc_token_f1", 0.0)
    )
    record["baseline"] = {
        "mean_token_f1": best_f1,
        "state_match_rate": best_state_match,
        "coverage": best_coverage,
        "rollout_auc_token_f1": best_rollout,
    }

    code_excerpt = (base_code or "")[:14000]
    for cluster_idx, (cluster_sig, examples) in enumerate(ranked_clusters):
        if len(accepted_sources) >= max_patches:
            break
        if not examples:
            continue
        record["clusters_attempted"] += 1
        verb_part = cluster_sig.split("::", 1)[0]
        action_regex_hint = "^" + re.escape(verb_part.replace("[...]", "\\["))
        ce_lines = []
        for idx, ex in enumerate(examples[:5], start=1):
            ce_lines.append(
                f"Example {idx} (F1={ex['f1']}):\n"
                f"  action: {ex['action']!r}\n"
                f"  belief_before: {json.dumps(ex['belief'], ensure_ascii=False)[:360]}\n"
                f"  sym_next_belief: {json.dumps(ex['sym_next_belief'], ensure_ascii=False)[:360]}\n"
                f"  oracle_next_belief: {json.dumps(ex['oracle_next_belief'], ensure_ascii=False)[:360]}\n"
                f"  belief_delta: {json.dumps(ex.get('belief_delta', {}), ensure_ascii=False)[:260]}\n"
                f"  sym_obs: {ex['sym_obs']!r}\n"
                f"  true_next_obs: {ex['true_next_obs']!r}"
            )
        prompt = BELIEF_RESIDUAL_PATCH_PROMPT.format(
            env_name=env_name or "interactive_env",
            base_code_excerpt=code_excerpt,
            cluster_signature=cluster_sig,
            counterexamples_block="\n\n".join(ce_lines),
            patch_name=f"patch_{cluster_idx}_{re.sub(r'[^a-z0-9]+', '_', verb_part)}",
            action_regex_hint=action_regex_hint,
        )

        best_cand_src: Optional[str] = None
        for cand_i in range(max(1, candidates_per_cluster)):
            record["candidates_attempted"] += 1
            temp = 0.15 if cand_i == 0 else 0.50
            try:
                raw_resp = llm_client.generate(prompt, temperature=temp, max_tokens=4096)
            except Exception:
                record["candidates_llm_failed"] += 1
                continue
            cand_src = _extract_python_code(raw_resp)
            inst, err = _compile_patch_source(cand_src)
            if inst is None or err is not None:
                record["candidates_rejected_compile"] += 1
                continue

            trial_sources = accepted_sources + [cand_src]
            trial_model = BeliefExecutableResidualWorldModel(
                base_model, patch_sources=trial_sources, apply_consensus_deltas=False
            )
            trial_fit = compute_observation_fit(trial_model, eval_slice, env_name=env_name)
            trial_f1 = float(trial_fit.get("mean_token_f1", 0.0))
            trial_sm = float(trial_fit.get("state_match_rate", 0.0))
            trial_cov = float(trial_fit.get("coverage", 1.0))

            # Strict zero-regression gate on val_select (both 1-step fit AND 5-step open-loop rollout!)
            if trial_cov + 1e-4 < best_coverage:
                record["candidates_rejected_coverage"] += 1
                continue
            if (trial_f1 >= best_f1 + min_f1_gain) or (
                trial_f1 >= best_f1 - 1e-4 and trial_sm >= best_state_match + 0.005
            ):
                trial_ro = float(
                    compute_autoregressive_rollout_token_f1(
                        trial_model, eval_slice[:10], max_horizon=5, report_steps=[1, 3, 5]
                    ).get("rollout_auc_token_f1", 0.0)
                )
                if trial_ro + 0.005 < best_rollout:
                    record["candidates_rejected_rollout"] += 1
                    continue
                best_f1 = trial_f1
                best_state_match = trial_sm
                best_coverage = max(best_coverage, trial_cov)
                best_rollout = max(best_rollout, trial_ro)
                best_cand_src = cand_src
                record["candidates_accepted"] += 1
            else:
                record["candidates_rejected_no_gain"] += 1

        if best_cand_src is not None:
            accepted_sources.append(best_cand_src)

    record["patches_accepted"] = len(accepted_sources)
    record["patches_rejected"] = max(0, record["clusters_attempted"] - len(accepted_sources))
    record["final"] = {
        "mean_token_f1": best_f1,
        "state_match_rate": best_state_match,
        "coverage": best_coverage,
        "rollout_auc_token_f1": best_rollout,
    }
    return accepted_sources
