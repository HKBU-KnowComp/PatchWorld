"""Evaluation metrics for induced world models.

Two primary metrics:
  - experience_fit:   how well the model replays *known* trajectories
                      (parse + transition/prediction consistency)
  - observation_fit:  how well the model predicts *unseen* next observations
                      (token-F1 between predicted and actual next obs text)

Use evaluate_world_model() as the main entry point.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import ast
import copy
import gzip
import hashlib
import importlib
import json
import random
import re
from statistics import mean, pstdev
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from patchworld.residual_memory import transition_key
from patchworld.worldmodel_base import (
    belief_diagnostics,
    belief_supports_latent_inference,
    coerce_maze_state,
    coerce_textcraft_state,
    coerce_webshop_state,
    coerce_wordle_state,
)
from patchworld.worldmodel_data import Trajectory, Transition
from patchworld.worldmodel_validator import load_model_from_code

TRANSITION_RECORD_SCHEMA_VERSION = 1
DECISION_FIDELITY_SCHEMA_VERSION = 1
DEFAULT_DECISION_CANDIDATE_K = 3

_bleu_mod = None
try:
    _bleu_mod = importlib.import_module("nltk.translate.bleu_score")
except ModuleNotFoundError:
    _bleu_mod = None

SmoothingFunction = getattr(_bleu_mod, "SmoothingFunction", None)
sentence_bleu = getattr(_bleu_mod, "sentence_bleu", None)

STATE_FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "room": (
        "room",
        "agent_location",
        "location",
        "current_room",
        "current_location",
        "position",
    ),
    "objects": (
        "objects",
        "object_locations",
        "visible_objects",
        "room_objects",
        "items",
    ),
    "inventory": (
        "inventory",
        "carrying",
        "held_items",
        "held_objects",
        "bag",
    ),
}
SPECIALIZED_FIELD_NAMES: Tuple[str, ...] = (
    "agent_position",
    "goal_position",
    "wall_set",
    "terminal_status",
    "wordle_feedback",
    "wordle_status",
    "wordle_candidate_count",
    "textcraft_inventory",
    "textcraft_goal_item",
    "textcraft_last_action",
    "textcraft_recipe_count",
    "webshop_page_type",
    "webshop_page_number",
    "webshop_filters",
    "webshop_asin",
    "webshop_goal_completed",
)


def _token_f1(predicted: str, actual: str) -> float:
    """Compute unigram set token overlap F1 between two strings."""
    pred_tokens = set(predicted.lower().split())
    actual_tokens = set(actual.lower().split())
    if not pred_tokens or not actual_tokens:
        return 0.0
    common = pred_tokens & actual_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(actual_tokens)
    return 2 * precision * recall / (precision + recall)


def _token_f1_multiset(predicted: str, actual: str) -> float:
    """Compute bag-of-words (multiset) unigram F1 preserving token multiplicity."""
    pred_list = predicted.lower().split()
    actual_list = actual.lower().split()
    if not pred_list or not actual_list:
        return 0.0
    common_count = sum((Counter(pred_list) & Counter(actual_list)).values())
    if common_count == 0:
        return 0.0
    precision = common_count / float(len(pred_list))
    recall = common_count / float(len(actual_list))
    return 2.0 * precision * recall / (precision + recall)


def _norm_obs_action_key(obs: str, action: str) -> Tuple[str, str]:
    """Shared with EpisodicResidualWorldModel: see residual_memory.transition_key."""
    return transition_key(obs, action)


def _decode_structured_observation(obs_text: str) -> Optional[Dict[str, Any]]:
    stripped = str(obs_text or "").strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        decoded = json.loads(stripped)
    except Exception:
        try:
            decoded = ast.literal_eval(stripped)
        except Exception:
            return None
    return decoded if isinstance(decoded, dict) else None


def _canonical_parse_with_backend(
    obs_text: str,
    parser: Optional[Callable[[str], Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    structured = _decode_structured_observation(obs_text)
    if structured is not None:
        return structured, "structured"
    if parser is None:
        return None, "none"
    try:
        parsed = parser(obs_text)
    except Exception:
        return None, "method_parser_error"
    if isinstance(parsed, dict):
        return parsed, "method_parser"
    return None, "method_parser_non_dict"


def canonical_parse_observation(
    obs_text: str,
    *,
    parser: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Parse observation text through the single path used for scoring.

    Structured observations (JSON or Python-literal dicts) are decoded without
    consulting the method. Free text falls back to `parser` because the
    repository has no environment-generic text decoder; the resulting dict is
    then reduced by the environment-keyed extractors in
    `compare_parsed_observations`, so field definitions never depend on the
    method. Returns None when no dict can be produced.
    """
    return _canonical_parse_with_backend(obs_text, parser)[0]


def build_seen_transition_keys(trajectories: Iterable[Trajectory]) -> Set[Tuple[str, str]]:
    """Build normalized `(observation, action)` key set from train trajectories."""
    keys: Set[Tuple[str, str]] = set()
    for traj in trajectories:
        for step in traj.transitions:
            keys.add(_norm_obs_action_key(step.observation, step.action))
    return keys


def normalize_action(action: Any) -> str:
    """Canonical action identity used for candidate sampling and deduplication."""
    return " ".join(str(action or "").strip().lower().split())


def build_train_action_vocabulary(
    trajectories: Iterable[Trajectory],
) -> Dict[str, str]:
    """Return `normalized_action -> canonical surface form` from train only.

    The canonical surface is the lexicographically smallest observed spelling,
    so the vocabulary and its sha256 are independent of file/load order. That
    matters when PatchWorld and an external baseline build the candidate pool
    from different prefixes of the same train files.
    """
    vocabulary: Dict[str, str] = {}
    for traj in trajectories:
        for step in getattr(traj, "transitions", []) or []:
            normalized = normalize_action(step.action)
            surface = " ".join(str(step.action).split())
            if normalized and (
                normalized not in vocabulary or surface < vocabulary[normalized]
            ):
                vocabulary[normalized] = surface
    return dict(sorted(vocabulary.items()))


def action_vocabulary_sha256(vocabulary: Dict[str, str]) -> str:
    """Stable fingerprint of the train-only candidate action pool."""
    payload = "\n".join(
        f"{normalized}\t{surface}"
        for normalized, surface in sorted(vocabulary.items())
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _candidate_seed(
    *,
    seed: int,
    env_name: str,
    transition_id: str,
    logged_action: str,
    candidate_k: int,
    vocabulary_sha256: str,
) -> int:
    payload = "|".join(
        [
            str(int(seed)),
            str(env_name or "").strip().lower(),
            str(transition_id),
            normalize_action(logged_action),
            str(int(candidate_k)),
            str(vocabulary_sha256),
        ]
    )
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)


def sample_action_candidates(
    logged_action: str,
    vocabulary: Dict[str, str],
    *,
    transition_id: str,
    env_name: str = "",
    candidate_k: int = DEFAULT_DECISION_CANDIDATE_K,
    seed: int = 0,
    vocabulary_sha256: Optional[str] = None,
) -> List[str]:
    """Deterministically sample `k` train negatives plus the logged action.

    The candidate identity is keyed by the transition id, the logged action,
    the train action vocabulary and `candidate_k`. Every method scored on the
    same transition therefore receives the same candidate list. The logged
    action is always first and never appears among the negatives.
    """
    logged_surface = str(logged_action)
    logged_normalized = normalize_action(logged_action)
    if not logged_normalized:
        return []
    negative_pool = [name for name in vocabulary if name != logged_normalized]
    if candidate_k <= 0 or not negative_pool:
        return [logged_surface]
    effective_k = min(int(candidate_k), len(negative_pool))
    vocabulary_sha = vocabulary_sha256 or action_vocabulary_sha256(vocabulary)
    rng = random.Random(
        _candidate_seed(
            seed=seed,
            env_name=env_name,
            transition_id=transition_id,
            logged_action=logged_action,
            candidate_k=effective_k,
            vocabulary_sha256=vocabulary_sha,
        )
    )
    sampled = sorted(rng.sample(negative_pool, effective_k))
    return [logged_surface] + [vocabulary[name] for name in sampled]


def _coerce_action_vocabulary(
    candidate_actions: Optional[Iterable[str]],
    train_trajectories: Optional[Iterable[Trajectory]],
) -> Dict[str, str]:
    if candidate_actions is not None:
        vocabulary: Dict[str, str] = {}
        for action in candidate_actions:
            normalized = normalize_action(action)
            surface = " ".join(str(action).split())
            if normalized and (
                normalized not in vocabulary or surface < vocabulary[normalized]
            ):
                vocabulary[normalized] = surface
        return dict(sorted(vocabulary.items()))
    if train_trajectories is not None:
        return build_train_action_vocabulary(train_trajectories)
    return {}


def build_action_candidate_sets(
    trajectories: Iterable[Trajectory],
    *,
    train_trajectories: Optional[Iterable[Trajectory]] = None,
    candidate_actions: Optional[Iterable[str]] = None,
    candidate_k: int = DEFAULT_DECISION_CANDIDATE_K,
    seed: int = 0,
    env_name: str = "",
) -> Dict[str, Any]:
    """Build the per-transition candidate action sets shared by every method.

    Returns a dict with `candidate_sets` (`candidate_set_id -> candidate list`),
    the train-only `vocabulary`, its `vocabulary_sha256`, and duplicate-id
    diagnostics. `candidate_set_id` includes the normalized logged action, so
    two steps sharing a transition id but logging different actions cannot
    borrow each other's candidate list.
    """
    vocabulary = _coerce_action_vocabulary(candidate_actions, train_trajectories)
    vocabulary_sha = action_vocabulary_sha256(vocabulary)
    candidate_sets: Dict[str, List[str]] = {}
    duplicate_candidate_set_ids = 0
    n_steps_scanned = 0
    for traj_index, traj in enumerate(trajectories):
        traj_env = (getattr(traj, "env", "") or env_name).strip().lower()
        for step_index, step in enumerate(getattr(traj, "transitions", []) or []):
            n_steps_scanned += 1
            logged_normalized = normalize_action(step.action)
            if not logged_normalized:
                continue
            transition_id = make_transition_id(
                traj, step_index, trajectory_index=traj_index
            )
            candidate_set_id = f"{transition_id}|{logged_normalized}"
            if candidate_set_id in candidate_sets:
                duplicate_candidate_set_ids += 1
                continue
            candidate_sets[candidate_set_id] = sample_action_candidates(
                step.action,
                vocabulary,
                transition_id=transition_id,
                env_name=traj_env,
                candidate_k=candidate_k,
                seed=seed,
                vocabulary_sha256=vocabulary_sha,
            )
    return {
        "candidate_sets": candidate_sets,
        "vocabulary": [vocabulary[name] for name in sorted(vocabulary)],
        "vocabulary_sha256": vocabulary_sha,
        "vocabulary_size": len(vocabulary),
        "candidate_k": int(candidate_k),
        "seed": int(seed),
        "n_steps_scanned": n_steps_scanned,
        "n_candidate_set_ids": len(candidate_sets),
        "duplicate_candidate_set_ids": duplicate_candidate_set_ids,
    }



def make_transition_id(
    traj: Trajectory,
    step_index: int,
    *,
    trajectory_index: Optional[int] = None,
) -> str:
    """Stable id used by transition cohorts and the raw-prediction sidecar."""
    steps = getattr(traj, "transitions", []) or []
    explicit = (
        getattr(steps[step_index], "_transition_id", None)
        if 0 <= step_index < len(steps) else None
    )
    if explicit:
        return str(explicit)
    env = str(getattr(traj, "env", "") or "").strip().lower()
    split = str(getattr(traj, "split", "") or "").strip().lower()
    item_id = str(getattr(traj, "item_id", "") or "").strip()
    if not item_id:
        item_id = (
            f"task{getattr(traj, 'task_idx', -1)}"
            if trajectory_index is None
            else f"idx{trajectory_index}"
        )
    rollout = getattr(traj, "rollout_index", 0)
    return f"{env}|{split}|{item_id}|r{rollout}|s{step_index}"


def select_transition_cohort(
    trajectories: Iterable[Trajectory],
    *,
    transition_ids: Optional[Iterable[str]] = None,
    max_horizon: Optional[int] = None,
    cohort_id: str = "",
    require_all: bool = True,
) -> Tuple[List[Trajectory], Dict[str, Any]]:
    """Select one explicit transition cohort shared by every method.

    Args:
        trajectories: candidate trajectories, in a deterministic file order.
        transition_ids: ids from `make_transition_id` to keep. None keeps all
            transitions (up to `max_horizon`).
        max_horizon: fixed per-trajectory step cap; ids beyond the cap are not
            selected and count toward `missing_transition_ids`. None keeps all
            steps.
        cohort_id: optional human label; defaults to `cohort-<sha256[:12]>`.
        require_all: raise ValueError when a requested id is absent.

    Returns:
        (filtered_trajectories, descriptor) where descriptor contains
        cohort_id, cohort_sha256, selection, max_horizon, n_trajectories,
        n_transitions, requested_transitions, matched_transitions and
        missing_transition_ids. Pass the descriptor to the evaluators as
        `cohort=` to record it in the report.

    Note:
        Per-transition L1/L2 scoring accepts non-contiguous ids. Autoregressive
        rollout needs each selected trajectory to remain a contiguous prefix
        (s0..sk) because predicted observations are fed back step by step.
    """
    source = list(trajectories)
    requested: Optional[List[str]] = None if transition_ids is None else [str(t) for t in transition_ids]
    requested_set = set(requested) if requested is not None else None
    selected: Dict[int, List[Tuple[int, Transition]]] = {}
    selected_ids: List[str] = []
    seen_requested: Set[str] = set()

    for traj_index, traj in enumerate(source):
        for step_index, step in enumerate(traj.transitions):
            if max_horizon is not None and step_index >= max_horizon:
                break
            transition_id = make_transition_id(traj, step_index, trajectory_index=traj_index)
            if requested_set is not None and transition_id not in requested_set:
                continue
            selected.setdefault(traj_index, []).append((step_index, step))
            selected_ids.append(transition_id)
            if requested_set is not None:
                seen_requested.add(transition_id)

    missing = sorted(requested_set - seen_requested) if requested_set is not None else []
    if missing and require_all:
        raise ValueError(
            f"transition cohort missing {len(missing)} requested ids, e.g. {missing[:3]}"
        )

    filtered: List[Trajectory] = []
    for traj_index in sorted(selected):
        traj = source[traj_index]
        copied: List[Transition] = []
        for step_index, step in selected[traj_index]:
            transition = Transition(
                observation=step.observation,
                action=step.action,
                next_observation=step.next_observation,
                reward=step.reward,
                done=step.done,
            )
            setattr(
                transition,
                "_transition_id",
                make_transition_id(traj, step_index, trajectory_index=traj_index),
            )
            copied.append(transition)
        if copied:
            filtered.append(
                Trajectory(
                    transitions=copied,
                    env=traj.env,
                    item_id=traj.item_id,
                    task_idx=traj.task_idx,
                    rollout_index=traj.rollout_index,
                    split=traj.split,
                    success=traj.success,
                    total_reward=traj.total_reward,
                )
            )

    cohort_sha256 = hashlib.sha256(
        "\n".join(sorted(requested if requested is not None else selected_ids)).encode("utf-8")
    ).hexdigest()
    contiguous_prefix = all(
        [step_index for step_index, _ in items] == list(range(len(items)))
        for items in selected.values()
    )
    descriptor: Dict[str, Any] = {
        "cohort_id": cohort_id or f"cohort-{cohort_sha256[:12]}",
        "cohort_sha256": cohort_sha256,
        "selection": (
            "explicit_transition_ids" if requested is not None
            else ("all_transitions_up_to_max_horizon" if max_horizon is not None else "all_transitions")
        ),
        "max_horizon": max_horizon,
        "n_trajectories": len(filtered),
        "n_transitions": len(selected_ids),
        "contiguous_prefix": contiguous_prefix,
        "requested_transitions": len(requested) if requested is not None else None,
        "matched_transitions": len(seen_requested) if requested is not None else len(selected_ids),
        "missing_transition_ids": missing,
    }
    return filtered, descriptor


def write_transition_sidecar(
    path: str,
    records: Iterable[Dict[str, Any]],
    *,
    compress: Optional[bool] = None,
) -> Dict[str, Any]:
    """Write compact per-transition records as JSONL (optionally gzipped).

    `compress=None` follows the path suffix (.gz). Returns the sidecar path,
    sha256 of the exact bytes on disk, record count and schema version.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = list(records)
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) + "\n"
        for row in rows
    )
    gzipped = target.suffix.lower() == ".gz" if compress is None else bool(compress)
    payload = gzip.compress(text.encode("utf-8"), mtime=0) if gzipped else text.encode("utf-8")
    target.write_bytes(payload)
    return {
        "path": str(target),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "n_records": len(rows),
        "schema_version": TRANSITION_RECORD_SCHEMA_VERSION,
        "bytes": len(payload),
        "encoding": "gzip" if gzipped else "plain",
    }


def _safe_bleu4(predicted: str, actual: str) -> float:
    """Sentence BLEU-4 with smoothing; returns 0 on unavailable deps/errors."""
    if not sentence_bleu or not SmoothingFunction:
        return 0.0
    pred_tokens = predicted.split()
    ref_tokens = actual.split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    try:
        smoothing = SmoothingFunction().method1
        return float(
            sentence_bleu(
                [ref_tokens],
                pred_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smoothing,
            )
        )
    except Exception:
        return 0.0


def _is_non_error_prediction(predicted_obs: str) -> bool:
    """Coverage counts non-empty and non-error-like predictions only."""
    if not predicted_obs or not predicted_obs.strip():
        return False
    lo = predicted_obs.lower()
    return not any(marker in lo for marker in ("traceback", "exception", "error:"))


def _infer_env_name(model: Any) -> str:
    cls_name = getattr(getattr(model, "__class__", None), "__name__", "") or ""
    lowered = cls_name.lower()
    for env_name in ("alfworld", "babyai", "maze", "sciworld", "textcraft", "webshop", "wordle"):
        if env_name in lowered:
            return env_name
    return ""


def _init_belief_from_first_observation(model: Any, first_obs: str) -> Any:
    try:
        belief = model.init_belief()
    except Exception:
        belief = {}
    try:
        corrected = model.correct_belief(belief, first_obs)
        return belief if corrected is None else corrected
    except Exception:
        return belief


def _predict_belief_prior(model: Any, belief: Any, action: str) -> Any:
    return model.predict_belief(belief, action)


def _readout_observation_from_belief(model: Any, belief: Any, action: str) -> str:
    return model.readout_observation(belief, action) or ""


def _correct_belief_with_observation(model: Any, belief_prior: Any, obs_text: str) -> Any:
    corrected = model.correct_belief(belief_prior, obs_text)
    return belief_prior if corrected is None else corrected


def _is_placeholder_prediction(predicted_obs: str, env_name: str = "") -> bool:
    text = (predicted_obs or "").strip().lower()
    if not text:
        return False
    generic_patterns = (
        "<asin>",
        "<title>",
        "<price>",
        "<rating>",
        "<filter_options>",
        "<product_details>",
        "<results_list>",
        "<description_content>",
        "<features_content>",
        "<reviews_content>",
        "[room_name]",
        "action effect not modeled.",
        "no known action matches that input",
        "sample product",
        "placeholder",
    )
    if any(pattern in text for pattern in generic_patterns):
        return True

    env = (env_name or "").strip().lower()
    if env == "webshop" and text.count("[sep]") >= 4 and re.search(r"<[^>]+>", text):
        return True
    if env in {"alfworld", "sciworld", "textcraft"} and text == "nothing happens.":
        return True
    if env == "textcraft" and "could not find enough items to craft item" in text:
        return True
    return False


def _canonical_key(key: Any) -> str:
    return str(key).strip().lower()


def _normalize_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return " ".join(value.strip().lower().split())
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    return str(value).strip().lower()


def _normalize_value(value: Any, _seen: Optional[set[int]] = None) -> Any:
    if _seen is None:
        _seen = set()

    is_container = isinstance(value, (dict, set, frozenset, list, tuple))
    obj_id = id(value)
    if is_container:
        if obj_id in _seen:
            # Prevent infinite recursion on self-referential beliefs/parsed structures.
            return "<cycle>"
        _seen.add(obj_id)

    try:
        if isinstance(value, dict):
            return {
                _canonical_key(k): _normalize_value(v, _seen)
                for k, v in sorted(value.items(), key=lambda item: _canonical_key(item[0]))
            }
        if isinstance(value, (set, frozenset, list, tuple)):
            normalized_items = [_normalize_value(item, _seen) for item in value]
            return tuple(sorted(normalized_items, key=lambda item: repr(item)))
        return _normalize_scalar(value)
    finally:
        if is_container:
            _seen.remove(obj_id)


def _first_present(parsed: Dict[str, Any], keys: Iterable[str]) -> Tuple[bool, Any]:
    for key in keys:
        if key in parsed:
            return True, _normalize_value(parsed[key])
        lowered = key.lower()
        for candidate, value in parsed.items():
            if _canonical_key(candidate) == lowered:
                return True, _normalize_value(value)
    return False, None


def extract_observation_state_fields(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Extract canonical observation fields used for state-level scoring."""
    if not isinstance(parsed, dict):
        return {}
    fields: Dict[str, Any] = {}
    for field_name, aliases in STATE_FIELD_ALIASES.items():
        present, value = _first_present(parsed, aliases)
        if present:
            fields[field_name] = value
    return fields


def normalize_parsed_observation(parsed: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        return {}
    return {
        _canonical_key(key): _normalize_value(value)
        for key, value in sorted(parsed.items(), key=lambda item: _canonical_key(item[0]))
    }


def extract_maze_state_fields(parsed: Dict[str, Any]) -> Dict[str, Any]:
    maze_state = coerce_maze_state(parsed)
    if maze_state is None:
        return {}
    fields: Dict[str, Any] = {}
    if maze_state.agent_x is not None and maze_state.agent_y is not None:
        fields["agent_position"] = (maze_state.agent_x, maze_state.agent_y)
    if maze_state.goal_x is not None and maze_state.goal_y is not None:
        fields["goal_position"] = (maze_state.goal_x, maze_state.goal_y)
    if maze_state.local_walls or "local_walls" in parsed or "walls" in parsed:
        fields["wall_set"] = maze_state.local_walls
    if maze_state.status:
        fields["terminal_status"] = maze_state.status
    return fields


def extract_wordle_state_fields(parsed: Dict[str, Any]) -> Dict[str, Any]:
    wordle_state = coerce_wordle_state(parsed)
    if wordle_state is None:
        return {}
    fields: Dict[str, Any] = {}
    if wordle_state.current_feedback:
        fields["wordle_feedback"] = wordle_state.current_feedback
    if wordle_state.status:
        fields["wordle_status"] = wordle_state.status
    if wordle_state.candidate_count is not None:
        fields["wordle_candidate_count"] = wordle_state.candidate_count
    return fields


def extract_textcraft_state_fields(parsed: Dict[str, Any]) -> Dict[str, Any]:
    textcraft_state = coerce_textcraft_state(parsed)
    if textcraft_state is None:
        return {}
    fields: Dict[str, Any] = {}
    if textcraft_state.inventory:
        fields["textcraft_inventory"] = textcraft_state.inventory
    if textcraft_state.goal_item:
        fields["textcraft_goal_item"] = textcraft_state.goal_item
    if textcraft_state.last_action_outcome:
        fields["textcraft_last_action"] = textcraft_state.last_action_outcome
    if textcraft_state.recipe_count is not None:
        fields["textcraft_recipe_count"] = textcraft_state.recipe_count
    return fields


def extract_webshop_state_fields(parsed: Dict[str, Any]) -> Dict[str, Any]:
    webshop_state = coerce_webshop_state(parsed)
    if webshop_state is None:
        return {}
    fields: Dict[str, Any] = {}
    if webshop_state.page_type:
        fields["webshop_page_type"] = webshop_state.page_type
    if webshop_state.current_page_number is not None:
        fields["webshop_page_number"] = webshop_state.current_page_number
    if webshop_state.selected_filters:
        fields["webshop_filters"] = webshop_state.selected_filters
    if webshop_state.asin:
        fields["webshop_asin"] = webshop_state.asin
    fields["webshop_goal_completed"] = webshop_state.goal_completed
    return fields


_ALL_STATE_EXTRACTORS: Tuple[Any, ...] = (
    extract_maze_state_fields,
    extract_wordle_state_fields,
    extract_textcraft_state_fields,
    extract_webshop_state_fields,
)

# Which specialized extractors are meaningful per environment. Environments that
# are listed with an empty tuple are scored on the generic room/objects/inventory
# fields only: running every extractor on every environment lets one env's fields
# score another's rows (e.g. extract_webshop_state_fields always emits
# webshop_goal_completed, so Wordle rows were scored through Webshop fields).
ENV_STATE_EXTRACTORS: Dict[str, Tuple[Any, ...]] = {
    "maze": (extract_maze_state_fields,),
    "maze_legacy26": (extract_maze_state_fields,),
    "wordle": (extract_wordle_state_fields,),
    "textcraft": (extract_textcraft_state_fields,),
    "webshop": (extract_webshop_state_fields,),
    "alfworld": (),
    "babyai": (),
    "sciworld": (),
    "babaisai": (),
    "crafter": (),
    "balrog_babyai": (),
}


def state_extractors_for_env(env_name: str = "") -> Tuple[Any, ...]:
    """Extractors to apply for `env_name`; unknown names keep the legacy merge-all."""
    env = (env_name or "").strip().lower()
    if not env:
        return _ALL_STATE_EXTRACTORS
    return ENV_STATE_EXTRACTORS.get(env, _ALL_STATE_EXTRACTORS)


_EXTRACTOR_FIELD_NAMES: Dict[Any, Tuple[str, ...]] = {
    extract_maze_state_fields: ("agent_position", "goal_position", "wall_set", "terminal_status"),
    extract_wordle_state_fields: ("wordle_feedback", "wordle_status", "wordle_candidate_count"),
    extract_textcraft_state_fields: (
        "textcraft_inventory",
        "textcraft_goal_item",
        "textcraft_last_action",
        "textcraft_recipe_count",
    ),
    extract_webshop_state_fields: (
        "webshop_page_type",
        "webshop_page_number",
        "webshop_filters",
        "webshop_asin",
        "webshop_goal_completed",
    ),
}


def state_extraction_coverage(env_name: str = "") -> Dict[str, Any]:
    """Describe which extractors and fields can score `env_name`."""
    env = (env_name or "").strip().lower()
    extractors = state_extractors_for_env(env)
    known = env in ENV_STATE_EXTRACTORS
    specialized_fields: List[str] = []
    for extractor in extractors:
        for field_name in _EXTRACTOR_FIELD_NAMES.get(extractor, ()):
            if field_name not in specialized_fields:
                specialized_fields.append(field_name)
    has_specialized = bool(extractors)
    if not has_specialized:
        extractor_coverage = "none"
    elif known:
        extractor_coverage = "specialized"
    else:
        extractor_coverage = "merge_all_fallback"
    return {
        "env": env,
        "known_environment": known,
        "extractor_coverage": extractor_coverage,
        "extractor_names": [getattr(extractor, "__name__", str(extractor)) for extractor in extractors],
        "has_specialized_extractor": has_specialized,
        "generic_fields": ["room", "objects", "inventory"],
        "specialized_fields": specialized_fields,
    }


def extract_state_fields(parsed: Dict[str, Any], env_name: str = "") -> Dict[str, Any]:
    """Canonical field view of one parsed observation for `env_name`."""
    if not isinstance(parsed, dict):
        return {}
    fields = extract_observation_state_fields(normalize_parsed_observation(parsed))
    for extractor in state_extractors_for_env(env_name):
        fields.update(extractor(parsed))
    return fields


def compare_parsed_observations(
    predicted: Dict[str, Any],
    actual: Dict[str, Any],
    env_name: str = "",
) -> Dict[str, Any]:
    """Compare parsed predicted and gold observations at state level."""
    pred_norm = normalize_parsed_observation(predicted)
    actual_norm = normalize_parsed_observation(actual)
    pred_specialized_fields: Dict[str, Any] = {}
    actual_specialized_fields: Dict[str, Any] = {}
    for extractor in state_extractors_for_env(env_name):
        pred_specialized_fields.update(extractor(predicted))
        actual_specialized_fields.update(extractor(actual))
    pred_fields = extract_observation_state_fields(pred_norm)
    actual_fields = extract_observation_state_fields(actual_norm)
    if pred_specialized_fields or actual_specialized_fields:
        pred_fields = {**pred_fields, **pred_specialized_fields}
        actual_fields = {**actual_fields, **actual_specialized_fields}
        field_matches: Dict[str, Optional[bool]] = {}
        compared_fields = 0
        matched_fields = 0
        ordered_fields = ("room", "objects", "inventory") + SPECIALIZED_FIELD_NAMES
        for field_name in ordered_fields:
            pred_has = field_name in pred_fields
            actual_has = field_name in actual_fields
            if not pred_has and not actual_has:
                field_matches[field_name] = None
                continue
            compared_fields += 1
            match = pred_fields.get(field_name) == actual_fields.get(field_name)
            field_matches[field_name] = match
            if match:
                matched_fields += 1
        return {
            "state_match": matched_fields == compared_fields if compared_fields > 0 else False,
            "field_matches": field_matches,
            "compared_fields": compared_fields,
            "field_level_compared": compared_fields,
            "field_level_matched": matched_fields,
            "comparison_basis": "specialized_fields",
            "vacuous": False,
            "compared_field_names": [
                field_name for field_name, match in field_matches.items() if match is not None
            ],
            "field_match_fraction": (matched_fields / compared_fields if compared_fields > 0 else 0.0),
            "predicted_fields": pred_fields,
            "actual_fields": actual_fields,
        }

    field_matches: Dict[str, Optional[bool]] = {}
    compared_fields = 0
    matched_fields = 0
    for field_name in ("room", "objects", "inventory"):
        pred_has = field_name in pred_fields
        actual_has = field_name in actual_fields
        if not pred_has and not actual_has:
            field_matches[field_name] = None
            continue
        compared_fields += 1
        match = pred_fields.get(field_name) == actual_fields.get(field_name)
        field_matches[field_name] = match
        if match:
            matched_fields += 1

    field_level_compared = compared_fields
    field_level_matched = matched_fields
    if compared_fields == 0:
        full_state_match = pred_norm == actual_norm
        field_matches["full_state"] = full_state_match
        compared_fields = 1
        matched_fields = 1 if full_state_match else 0

    return {
        "state_match": matched_fields == compared_fields,
        "field_matches": field_matches,
        "compared_fields": compared_fields,
        "field_level_compared": field_level_compared,
        "field_level_matched": field_level_matched,
        "comparison_basis": "generic_fields" if field_level_compared > 0 else "full_state",
        "vacuous": field_level_compared == 0 and not pred_norm and not actual_norm,
        "compared_field_names": [
            field_name for field_name, match in field_matches.items() if match is not None
        ],
        "field_match_fraction": (matched_fields / compared_fields if compared_fields > 0 else 0.0),
        "predicted_fields": pred_fields,
        "actual_fields": actual_fields,
    }


def compute_experience_fit(model: Any, trajectories: List[Trajectory]) -> Dict:
    """Measure how accurately the model replays known trajectories.

    Returns:
        parse_success_rate        – fraction of obs parsed without exception
        predict_success_rate      – fraction of transitions predicted without exception
        overall                   – mean of parse/predict rates
    """
    parse_total = parse_ok = 0
    predict_total = predict_ok = 0
    latent_belief_total = latent_belief_ok = 0

    for traj in trajectories:
        if not traj.transitions:
            continue
        belief = _init_belief_from_first_observation(model, traj.transitions[0].observation)
        state: Dict = {}
        env_name = (getattr(traj, "env", "") or "").strip().lower()

        for step in traj.transitions:
            next_parsed: Dict[str, Any] = {}
            # Parse observation — succeed if either parse_observation OR correction works
            parse_total += 1
            parse_succeeded = False
            try:
                parsed = model.parse_observation(step.observation)
                if isinstance(parsed, dict):
                    state.update(parsed)
                parse_succeeded = True
            except NotImplementedError:
                pass
            except Exception:
                pass
            try:
                belief = _correct_belief_with_observation(model, belief, step.observation)
                parse_succeeded = True
            except Exception:
                pass
            if env_name and env_name != "maze":
                latent_belief_total += 1
                if belief_supports_latent_inference(belief, env_name):
                    latent_belief_ok += 1
            if parse_succeeded:
                parse_ok += 1

            try:
                parsed_next_candidate = model.parse_observation(step.next_observation)
                if isinstance(parsed_next_candidate, dict):
                    next_parsed = parsed_next_candidate
            except Exception:
                next_parsed = {}

            current_maze = coerce_maze_state(state)
            next_maze = coerce_maze_state(next_parsed)
            is_maze_transition = current_maze is not None or next_maze is not None

            # Predict — succeed if either predict_next OR predict_observation works
            predict_total += 1
            predict_succeeded = False
            predicted_state: Any = None
            try:
                predicted_state = model.predict_belief(belief, step.action)
                predict_succeeded = True
            except NotImplementedError:
                pass
            except Exception:
                pass
            predicted_obs = ""
            try:
                predicted_obs = model.readout_observation(predicted_state, step.action) or ""
            except Exception:
                predicted_obs = ""
            if is_maze_transition:
                predict_succeeded = False
                if isinstance(predicted_state, dict) and next_parsed:
                    next_state_comparison = compare_parsed_observations(
                        predicted_state, next_parsed, env_name
                    )
                    state_ok = next_state_comparison["state_match"]
                else:
                    state_ok = False
                render_ok = False
                if predicted_obs:
                    try:
                        predicted_obs_parsed = model.parse_observation(predicted_obs)
                    except Exception:
                        predicted_obs_parsed = {}
                    if isinstance(predicted_obs_parsed, dict) and next_parsed:
                        render_ok = compare_parsed_observations(
                            predicted_obs_parsed, next_parsed, env_name
                        )["state_match"]
                predict_succeeded = state_ok and render_ok
            elif not predict_succeeded and predicted_obs:
                predict_succeeded = True
            if predict_succeeded:
                predict_ok += 1

            # Advance state with next observation
            if isinstance(next_parsed, dict):
                state.update(next_parsed)
            try:
                belief = _correct_belief_with_observation(model, belief, step.next_observation)
            except Exception:
                pass

    def _rate(ok: int, total: int) -> float:
        return ok / total if total > 0 else 0.0

    psr = _rate(parse_ok, parse_total)
    pred_sr = _rate(predict_ok, predict_total)

    return {
        "parse_success_rate": round(psr, 4),
        "predict_success_rate": round(pred_sr, 4),
        "latent_belief_tracking_rate": round(_rate(latent_belief_ok, latent_belief_total), 4),
        "overall": round((psr + pred_sr) / 2, 4),
        "n_trajectories": len(trajectories),
        "n_transitions": predict_total,
    }


def compute_observation_fit(
    model: Any,
    trajectories: List[Trajectory],
    *,
    progress_every: int = 0,
    progress_prefix: str = "",
    env_name: str = "",
    train_trajectories: Optional[Iterable[Trajectory]] = None,
    seen_train_keys: Optional[Set[Tuple[str, str]]] = None,
    transition_recorder: Optional[List[Dict[str, Any]]] = None,
    cohort: Optional[Dict[str, Any]] = None,
) -> Dict:
    """Measure how well the model predicts next observation text.

    Calls predict_belief(belief, action) + readout_observation(prior, action) before each step.
    If the model returns a non-empty, non-error string, token-F1 against actual next_obs
    is recorded. If the model always returns '', coverage is 0 and mean_f1
    is 0.

    Note:
        Some baselines (e.g. WorldCoder/Poe-World) report "observation fit" as an
        *exact match* ratio on the predicted next observation text. To make
        metrics comparable across baselines, we also compute exact-match rates
        here (both on covered transitions and over all transitions).

    Args:
        progress_every: If > 0 and progress_prefix is set, print a line every N transitions.
        progress_prefix: Label for progress lines (e.g. \"[maze] neurosymbolic train\").
        transition_recorder: Optional list; one record per transition is appended
            for the raw-prediction sidecar (see write_transition_sidecar).
        cohort: Optional descriptor from select_transition_cohort. A raw request
            with `transition_ids`/`max_horizon` is applied to `trajectories`
            here; the resulting descriptor is recorded in the report.

    Returns:
        mean_token_f1_pre_correction – primary metric: readout from prior belief b' (before correction)
        mean_token_f1_post_correction – auxiliary metric: readout after correcting with true next obs
        mean_token_f1            – MACRO average: mean of per-transition unigram set-F1 over
                                   covered transitions (denominator = coverage numerator,
                                   not pooled token counts)
        mean_bleu4               – average sentence BLEU-4 across covered transitions
        exact_match_rate         – fraction of covered transitions with predicted_obs == actual_next_obs
        exact_match_rate_all     – fraction of all transitions with a correct exact-match prediction
        state_match_rate         – fraction of parsed covered transitions matching on key state fields
        state_match_rate_all     – fraction of all transitions matching on key state fields
        state_coverage           – fraction of transitions where both predicted and gold obs parsed
        state_environment_coverage – per-environment state coverage: compared fields, vacuous
                                   comparisons, extractor coverage and field-level rates
        room_match_rate          – fraction of comparable parsed transitions with matching room/location
        objects_match_rate       – fraction of comparable parsed transitions with matching objects
        inventory_match_rate     – fraction of comparable parsed transitions with matching inventory
        coverage                 – fraction of transitions where model gave a prediction
        post_correction_coverage – fraction of transitions where post-correction readout was available
        n_transitions            – total transitions evaluated
    """
    inferred_env_name = (env_name or _infer_env_name(model)).strip().lower()
    active_seen_keys: Optional[Set[Tuple[str, str]]] = seen_train_keys
    if active_seen_keys is None and train_trajectories is not None:
        active_seen_keys = build_seen_transition_keys(train_trajectories)
    if cohort is not None and (
        cohort.get("transition_ids") is not None or "cohort_sha256" not in cohort
    ):
        trajectories, cohort = select_transition_cohort(
            trajectories,
            transition_ids=cohort.get("transition_ids"),
            max_horizon=cohort.get("max_horizon"),
            cohort_id=str(cohort.get("cohort_id", "") or ""),
            require_all=bool(cohort.get("require_all", True)),
        )
    elif cohort is not None and cohort.get("n_transitions") is not None:
        actual_n = sum(len(t.transitions) for t in trajectories)
        expected_n = int(cohort["n_transitions"])
        if actual_n != expected_n:
            raise ValueError(
                f"pre-selected cohort expects {expected_n} transitions, "
                f"got {actual_n}; pass filtered trajectories from select_transition_cohort"
            )
    cohort_max_horizon: Optional[int] = None
    if cohort is not None and cohort.get("max_horizon") is not None:
        cohort_max_horizon = int(cohort["max_horizon"])

    total = covered = 0
    f1_sum = 0.0
    f1_multiset_sum = 0.0
    bleu4_sum = 0.0
    seen_total = seen_covered = 0
    seen_f1_sum = seen_f1_multiset_sum = seen_bleu4_sum = 0.0
    unseen_total = unseen_covered = 0
    unseen_f1_sum = unseen_f1_multiset_sum = unseen_bleu4_sum = 0.0
    unseen_state_covered = unseen_state_ok = 0
    post_corrected_covered = 0
    post_corrected_f1_sum = 0.0
    em_ok = 0
    em_ok_all = 0
    state_covered = 0
    state_match_ok = 0
    state_match_fraction_sum = 0.0
    covered_non_placeholder = 0
    non_placeholder_f1_sum = 0.0
    state_covered_non_placeholder = 0
    state_match_ok_non_placeholder = 0
    placeholder_violations = 0
    predicted_parse_ok = 0
    predicted_parse_attempts = 0
    field_stats = {
        "room": {"covered": 0, "ok": 0},
        "objects": {"covered": 0, "ok": 0},
        "inventory": {"covered": 0, "ok": 0},
        "agent_position": {"covered": 0, "ok": 0},
        "goal_position": {"covered": 0, "ok": 0},
        "wall_set": {"covered": 0, "ok": 0},
        "terminal_status": {"covered": 0, "ok": 0},
        "wordle_feedback": {"covered": 0, "ok": 0},
        "wordle_status": {"covered": 0, "ok": 0},
        "wordle_candidate_count": {"covered": 0, "ok": 0},
        "textcraft_inventory": {"covered": 0, "ok": 0},
        "textcraft_goal_item": {"covered": 0, "ok": 0},
        "textcraft_last_action": {"covered": 0, "ok": 0},
        "textcraft_recipe_count": {"covered": 0, "ok": 0},
        "webshop_page_type": {"covered": 0, "ok": 0},
        "webshop_page_number": {"covered": 0, "ok": 0},
        "webshop_filters": {"covered": 0, "ok": 0},
        "webshop_asin": {"covered": 0, "ok": 0},
        "webshop_goal_completed": {"covered": 0, "ok": 0},
    }
    total_transitions = sum(
        len(t.transitions[:cohort_max_horizon]) if cohort_max_horizon is not None
        else len(t.transitions)
        for t in trajectories
    )
    belief_candidate_count_sum = 0.0
    belief_candidate_count_steps = 0
    state_fields_compared_sum = 0
    state_fields_matched_sum = 0
    state_full_state_fallbacks = 0
    state_vacuous_comparisons = 0
    state_vacuous_matches = 0
    state_non_vacuous_covered = 0
    state_non_vacuous_match_ok = 0
    parse_backends: Dict[str, Counter] = {"predicted": Counter(), "true": Counter()}
    env_stats: Dict[str, Dict[str, Any]] = {}

    def _env_stats(env: str) -> Dict[str, Any]:
        if env not in env_stats:
            env_stats[env] = {
                "n_transitions": 0,
                "covered": 0,
                "state_covered": 0,
                "state_match_ok": 0,
                "fields_compared_sum": 0,
                "fields_matched_sum": 0,
                "full_state_fallbacks": 0,
                "vacuous_comparisons": 0,
                "vacuous_matches": 0,
                "comparison_basis": {},
                "field_stats": {
                    field_name: {"covered": 0, "ok": 0} for field_name in field_stats
                },
            }
        return env_stats[env]

    for traj_index, traj in enumerate(trajectories):
        steps = (
            traj.transitions[:cohort_max_horizon]
            if cohort_max_horizon is not None else traj.transitions
        )
        if not steps:
            continue
        traj_env_name = (getattr(traj, "env", "") or inferred_env_name).strip().lower()
        stats = _env_stats(traj_env_name)
        belief = _init_belief_from_first_observation(model, steps[0].observation)

        for step_index, step in enumerate(steps):
            total += 1
            stats["n_transitions"] += 1
            if (
                progress_every > 0
                and progress_prefix
                and total_transitions > 0
                and total % progress_every == 0
            ):
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(
                    f"[{ts}] {progress_prefix}  observation_fit  "
                    f"transition {total}/{total_transitions}",
                    flush=True,
                )

            if traj_env_name:
                diagnostics = belief_diagnostics(belief)
                if diagnostics["candidate_count"] > 0:
                    belief_candidate_count_sum += diagnostics["candidate_count"]
                    belief_candidate_count_steps += 1

            # Predict step (prior): b' = f(b, a), then readout pre-correction o' = h(b').
            # Generated models may raise at any stage; keep evaluation running.
            try:
                belief_prior = _predict_belief_prior(model, belief, step.action)
            except Exception:
                belief_prior = belief
                predicted_obs = ""
            else:
                try:
                    predicted_obs = _readout_observation_from_belief(model, belief_prior, step.action)
                except Exception:
                    predicted_obs = ""

            is_seen_key = (
                _norm_obs_action_key(step.observation, step.action) in active_seen_keys
                if active_seen_keys is not None
                else False
            )
            if active_seen_keys is not None:
                if is_seen_key:
                    seen_total += 1
                else:
                    unseen_total += 1

            actual_parsed, actual_parse_backend = _canonical_parse_with_backend(
                step.next_observation, model.parse_observation
            )
            parse_backends["true"][actual_parse_backend] += 1
            step_f1: Optional[float] = None
            step_f1_ms: Optional[float] = None
            step_bleu: Optional[float] = None
            placeholder_prediction: Optional[bool] = None
            pred_parsed: Optional[Dict[str, Any]] = None
            pred_parse_backend = "none"
            comparison: Optional[Dict[str, Any]] = None

            if _is_non_error_prediction(predicted_obs):
                covered += 1
                stats["covered"] += 1
                placeholder_prediction = _is_placeholder_prediction(predicted_obs, traj_env_name)
                if placeholder_prediction:
                    placeholder_violations += 1
                else:
                    covered_non_placeholder += 1
                step_f1 = _token_f1(predicted_obs, step.next_observation)
                step_f1_ms = _token_f1_multiset(predicted_obs, step.next_observation)
                step_bleu = _safe_bleu4(predicted_obs, step.next_observation)
                f1_sum += step_f1
                f1_multiset_sum += step_f1_ms
                bleu4_sum += step_bleu
                if active_seen_keys is not None:
                    if is_seen_key:
                        seen_covered += 1
                        seen_f1_sum += step_f1
                        seen_f1_multiset_sum += step_f1_ms
                        seen_bleu4_sum += step_bleu
                    else:
                        unseen_covered += 1
                        unseen_f1_sum += step_f1
                        unseen_f1_multiset_sum += step_f1_ms
                        unseen_bleu4_sum += step_bleu
                if not placeholder_prediction:
                    non_placeholder_f1_sum += step_f1
                if predicted_obs == step.next_observation:
                    em_ok += 1
                    em_ok_all += 1
                predicted_parse_attempts += 1
                pred_parsed, pred_parse_backend = _canonical_parse_with_backend(
                    predicted_obs, model.parse_observation
                )
                if isinstance(pred_parsed, dict):
                    predicted_parse_ok += 1
                if isinstance(pred_parsed, dict) and isinstance(actual_parsed, dict):
                    state_covered += 1
                    stats["state_covered"] += 1
                    comparison = compare_parsed_observations(
                        pred_parsed, actual_parsed, traj_env_name
                    )
                    state_match_fraction_sum += comparison["field_match_fraction"]
                    state_fields_compared_sum += comparison["field_level_compared"]
                    state_fields_matched_sum += comparison["field_level_matched"]
                    if comparison["comparison_basis"] == "full_state":
                        state_full_state_fallbacks += 1
                        stats["full_state_fallbacks"] += 1
                    if comparison["vacuous"]:
                        state_vacuous_comparisons += 1
                        stats["vacuous_comparisons"] += 1
                        if comparison["state_match"]:
                            state_vacuous_matches += 1
                            stats["vacuous_matches"] += 1
                    else:
                        state_non_vacuous_covered += 1
                    if comparison["state_match"]:
                        state_match_ok += 1
                        stats["state_match_ok"] += 1
                        if not comparison["vacuous"]:
                            state_non_vacuous_match_ok += 1
                    stats["comparison_basis"][comparison["comparison_basis"]] = (
                        stats["comparison_basis"].get(comparison["comparison_basis"], 0) + 1
                    )
                    if active_seen_keys is not None and not is_seen_key:
                        unseen_state_covered += 1
                        if comparison["state_match"]:
                            unseen_state_ok += 1
                    if not placeholder_prediction:
                        state_covered_non_placeholder += 1
                        if comparison["state_match"]:
                            state_match_ok_non_placeholder += 1
                    for field_name in field_stats:
                        field_match = comparison["field_matches"].get(field_name)
                        if field_match is None:
                            continue
                        field_stats[field_name]["covered"] += 1
                        stats["field_stats"][field_name]["covered"] += 1
                        if field_match:
                            field_stats[field_name]["ok"] += 1
                            stats["field_stats"][field_name]["ok"] += 1
                    stats["fields_compared_sum"] += comparison["field_level_compared"]
                    stats["fields_matched_sum"] += comparison["field_level_matched"]

            parse_backends["predicted"][pred_parse_backend] += 1
            if transition_recorder is not None:
                if comparison is not None:
                    predicted_fields = comparison["predicted_fields"]
                    true_fields = comparison["actual_fields"]
                    state_match: Optional[bool] = comparison["state_match"]
                    state_compared_fields = comparison["field_level_compared"]
                    state_vacuous: Optional[bool] = comparison["vacuous"]
                else:
                    predicted_fields = extract_state_fields(pred_parsed or {}, traj_env_name)
                    true_fields = extract_state_fields(actual_parsed or {}, traj_env_name)
                    state_match = None
                    state_compared_fields = None
                    state_vacuous = None
                transition_recorder.append(
                    {
                        "schema_version": TRANSITION_RECORD_SCHEMA_VERSION,
                        "transition_id": make_transition_id(
                            traj, step_index, trajectory_index=traj_index
                        ),
                        "env": traj_env_name,
                        "split": getattr(traj, "split", ""),
                        "item_id": getattr(traj, "item_id", ""),
                        "task_idx": getattr(traj, "task_idx", None),
                        "rollout_index": getattr(traj, "rollout_index", None),
                        "trajectory_index": traj_index,
                        "step_index": step_index,
                        "action": step.action,
                        "predicted_observation": predicted_obs,
                        "true_next_observation": step.next_observation,
                        "predicted_parsed": pred_parsed,
                        "true_parsed": actual_parsed,
                        "predicted_parse_backend": pred_parse_backend,
                        "true_parse_backend": actual_parse_backend,
                        "predicted_fields": predicted_fields,
                        "true_fields": true_fields,
                        "covered": step_f1 is not None,
                        "token_f1": step_f1,
                        "token_f1_multiset": step_f1_ms,
                        "bleu4": step_bleu,
                        "exact_match": (
                            predicted_obs == step.next_observation if step_f1 is not None else None
                        ),
                        "state_match": state_match,
                        "state_compared_fields": state_compared_fields,
                        "state_vacuous": state_vacuous,
                        "is_seen_key": is_seen_key if active_seen_keys is not None else None,
                    }
                )

            # Correction step with the ground-truth next observation:
            # b = g(b', o_{t+1}); then optional post-correction readout o'' = h(b).
            try:
                belief = _correct_belief_with_observation(
                    model, belief_prior, step.next_observation
                )
            except Exception:
                # Keep prior belief if correction fails.
                belief = belief_prior
            try:
                corrected_obs = _readout_observation_from_belief(model, belief, step.action)
            except Exception:
                corrected_obs = ""
            if _is_non_error_prediction(corrected_obs):
                post_corrected_covered += 1
                post_corrected_f1_sum += _token_f1(corrected_obs, step.next_observation)

    mean_f1 = f1_sum / covered if covered > 0 else 0.0
    mean_f1_multiset = f1_multiset_sum / covered if covered > 0 else 0.0
    mean_bleu4 = bleu4_sum / covered if covered > 0 else 0.0
    mean_f1_post_correction = (
        post_corrected_f1_sum / post_corrected_covered if post_corrected_covered > 0 else 0.0
    )
    exact_match_rate = em_ok / covered if covered > 0 else 0.0
    exact_match_rate_all = em_ok_all / total if total > 0 else 0.0
    state_match_rate = state_match_ok / state_covered if state_covered > 0 else 0.0
    state_match_rate_all = state_match_ok / total if total > 0 else 0.0
    state_match_rate_non_placeholder = (
        state_match_ok_non_placeholder / state_covered_non_placeholder
        if state_covered_non_placeholder > 0 else 0.0
    )
    state_field_match_rate = (
        state_match_fraction_sum / state_covered if state_covered > 0 else 0.0
    )
    state_coverage = state_covered / total if total > 0 else 0.0
    coverage = covered / total if total > 0 else 0.0
    post_correction_coverage = post_corrected_covered / total if total > 0 else 0.0
    non_placeholder_coverage = covered_non_placeholder / total if total > 0 else 0.0
    mean_f1_non_placeholder = (
        non_placeholder_f1_sum / covered_non_placeholder if covered_non_placeholder > 0 else 0.0
    )
    placeholder_violation_rate = placeholder_violations / covered if covered > 0 else 0.0
    placeholder_violation_rate_all = placeholder_violations / total if total > 0 else 0.0
    predicted_parse_success_rate = (
        predicted_parse_ok / predicted_parse_attempts if predicted_parse_attempts > 0 else 0.0
    )
    predicted_parse_success_rate_all = predicted_parse_ok / total if total > 0 else 0.0
    sanctioned_token_f1 = mean_f1 * coverage * (1.0 - placeholder_violation_rate_all)
    state_mean_fields_compared = (
        state_fields_compared_sum / state_covered if state_covered > 0 else 0.0
    )
    state_vacuous_rate = (
        state_vacuous_comparisons / state_covered if state_covered > 0 else 0.0
    )
    state_vacuous_match_rate = (
        state_vacuous_matches / state_vacuous_comparisons
        if state_vacuous_comparisons > 0 else 0.0
    )
    state_match_rate_non_vacuous = (
        state_non_vacuous_match_ok / state_non_vacuous_covered
        if state_non_vacuous_covered > 0 else 0.0
    )
    state_non_vacuous_coverage = (
        state_non_vacuous_covered / state_covered if state_covered > 0 else 0.0
    )
    state_environment_coverage: Dict[str, Dict[str, Any]] = {}
    for coverage_env_name, env_stat in sorted(env_stats.items()):
        extractor_coverage = state_extraction_coverage(coverage_env_name)
        env_state_covered = env_stat["state_covered"]
        env_non_vacuous = env_state_covered - env_stat["vacuous_comparisons"]
        state_environment_coverage[coverage_env_name] = {
            "n_transitions": env_stat["n_transitions"],
            "covered_transitions": env_stat["covered"],
            "state_covered_transitions": env_state_covered,
            "state_coverage": round(env_state_covered / env_stat["n_transitions"], 4)
            if env_stat["n_transitions"] > 0 else 0.0,
            "fields_compared_total": env_stat["fields_compared_sum"],
            "fields_matched_total": env_stat["fields_matched_sum"],
            "mean_fields_compared_per_state_transition": round(
                env_stat["fields_compared_sum"] / env_state_covered, 4
            ) if env_state_covered > 0 else 0.0,
            "full_state_fallbacks": env_stat["full_state_fallbacks"],
            "vacuous_comparisons": env_stat["vacuous_comparisons"],
            "vacuous_matches": env_stat["vacuous_matches"],
            "state_match_rate": round(env_stat["state_match_ok"] / env_state_covered, 4)
            if env_state_covered > 0 else 0.0,
            "state_match_rate_non_vacuous": round(
                (env_stat["state_match_ok"] - env_stat["vacuous_matches"]) / env_non_vacuous, 4
            ) if env_non_vacuous > 0 else 0.0,
            "comparison_basis": dict(sorted(env_stat["comparison_basis"].items())),
            "extractor_coverage": extractor_coverage,
            "has_specialized_extractor": extractor_coverage["has_specialized_extractor"],
            "state_metric_usable": bool(env_state_covered > 0 and env_non_vacuous > 0),
            "field_metrics": {
                field_name: {
                    "covered": env_stat["field_stats"][field_name]["covered"],
                    "ok": env_stat["field_stats"][field_name]["ok"],
                    "coverage": round(
                        env_stat["field_stats"][field_name]["covered"] / env_state_covered, 4
                    ) if env_state_covered > 0 else 0.0,
                    "match_rate": round(
                        env_stat["field_stats"][field_name]["ok"]
                        / env_stat["field_stats"][field_name]["covered"], 4
                    ) if env_stat["field_stats"][field_name]["covered"] > 0 else 0.0,
                }
                for field_name in field_stats
                if env_stat["field_stats"][field_name]["covered"] > 0
            },
        }
    state_metric_usable_envs = sorted(
        env_name for env_name, report in state_environment_coverage.items()
        if report["state_metric_usable"]
    )
    state_metric_unusable_envs = sorted(
        env_name for env_name, report in state_environment_coverage.items()
        if not report["state_metric_usable"]
    )
    state_metric_usable = bool(state_metric_usable_envs) and not state_metric_unusable_envs
    field_metrics = {}
    for field_name, stats in field_stats.items():
        field_coverage = stats["covered"] / state_covered if state_covered > 0 else 0.0
        field_metrics[f"{field_name}_match_rate"] = round(
            stats["ok"] / stats["covered"], 4
        ) if stats["covered"] > 0 else 0.0
        field_metrics[f"{field_name}_match_rate_all"] = round(
            stats["ok"] / total, 4
        ) if total > 0 else 0.0
        field_metrics[f"{field_name}_coverage"] = round(field_coverage, 4)

    result = {
        "mean_token_f1_pre_correction": round(mean_f1, 4),
        "mean_token_f1_post_correction": round(mean_f1_post_correction, 4),
        "mean_token_f1": round(mean_f1, 4),
        "mean_token_f1_aggregation": "macro_mean_of_per_transition_unigram_set_f1",
        "mean_token_f1_denominator": "covered_transitions",
        "mean_token_f1_num_transitions": covered,
        "mean_token_f1_post_correction_num_transitions": post_corrected_covered,
        "mean_token_f1_multiset": round(mean_f1_multiset, 4),
        "mean_bleu4": round(mean_bleu4, 4),
        "exact_match_rate": round(exact_match_rate, 4),
        "exact_match_rate_all": round(exact_match_rate_all, 4),
        "state_match_rate": round(state_match_rate, 4),
        "state_match_rate_all": round(state_match_rate_all, 4),
        "mean_state_field_match_rate": round(state_field_match_rate, 4),
        "state_coverage": round(state_coverage, 4),
        "state_fields_compared_total": state_fields_compared_sum,
        "state_fields_matched_total": state_fields_matched_sum,
        "state_mean_fields_compared": round(state_mean_fields_compared, 4),
        "state_full_state_fallback_rate": round(
            state_full_state_fallbacks / state_covered, 4
        ) if state_covered > 0 else 0.0,
        "state_vacuous_comparison_rate": round(state_vacuous_rate, 4),
        "state_vacuous_match_rate": round(state_vacuous_match_rate, 4),
        "state_match_rate_non_vacuous": round(state_match_rate_non_vacuous, 4),
        "state_non_vacuous_coverage": round(state_non_vacuous_coverage, 4),
        "state_metric_usable_envs": state_metric_usable_envs,
        "state_metric_unusable_envs": state_metric_unusable_envs,
        "state_metric_usable": state_metric_usable,
        "state_environment_coverage": state_environment_coverage,
        "state_parse_backends": {
            "predicted": dict(sorted(parse_backends["predicted"].items())),
            "true": dict(sorted(parse_backends["true"].items())),
        },
        "coverage": round(coverage, 4),
        "post_correction_coverage": round(post_correction_coverage, 4),
        "non_placeholder_coverage": round(non_placeholder_coverage, 4),
        "mean_token_f1_non_placeholder": round(mean_f1_non_placeholder, 4),
        "state_match_rate_non_placeholder": round(state_match_rate_non_placeholder, 4),
        "placeholder_violation_rate": round(placeholder_violation_rate, 4),
        "placeholder_violation_rate_all": round(placeholder_violation_rate_all, 4),
        "predicted_parse_success_rate": round(predicted_parse_success_rate, 4),
        "predicted_parse_success_rate_all": round(predicted_parse_success_rate_all, 4),
        "sanctioned_token_f1": round(sanctioned_token_f1, 4),
        "mean_belief_candidate_count": round(
            belief_candidate_count_sum / belief_candidate_count_steps, 4
        ) if belief_candidate_count_steps > 0 else 0.0,
        "n_transitions": total,
    }
    result.update(field_metrics)
    if active_seen_keys is not None:
        result["seen_key_decomp"] = {
            "key": "normalized_observation_action",
            "key_source": "patchworld.residual_memory.transition_key",
            "seen_transitions": seen_total,
            "unseen_transitions": unseen_total,
            "seen_share": round(seen_total / float(total), 4) if total > 0 else 0.0,
            "seen_mean_token_f1_denominator": "seen_covered_transitions",
            "seen_covered_transitions": seen_covered,
            "seen_mean_token_f1": round(seen_f1_sum / float(seen_covered), 4) if seen_covered > 0 else 0.0,
            "seen_mean_token_f1_multiset": round(seen_f1_multiset_sum / float(seen_covered), 4) if seen_covered > 0 else 0.0,
            "seen_mean_bleu4": round(seen_bleu4_sum / float(seen_covered), 4) if seen_covered > 0 else 0.0,
            "unseen_mean_token_f1_denominator": "unseen_covered_transitions",
            "unseen_covered_transitions": unseen_covered,
            "unseen_mean_token_f1": round(unseen_f1_sum / float(unseen_covered), 4) if unseen_covered > 0 else 0.0,
            "unseen_mean_token_f1_multiset": round(unseen_f1_multiset_sum / float(unseen_covered), 4) if unseen_covered > 0 else 0.0,
            "unseen_mean_bleu4": round(unseen_bleu4_sum / float(unseen_covered), 4) if unseen_covered > 0 else 0.0,
            "unseen_state_match_rate": round(unseen_state_ok / float(unseen_state_covered), 4) if unseen_state_covered > 0 else 0.0,
            "unseen_state_covered_transitions": unseen_state_covered,
        }
    if cohort is not None:
        result["cohort"] = cohort
    return result


def _is_llm_backed_model(model: Any) -> bool:
    """Detect models that would spend an LLM call per prediction.

    E6 is a deterministic, zero-LLM metric. An LLM-backed baseline must be
    skipped unless the caller explicitly opts in, otherwise evaluating k+1
    candidates would quietly multiply paid calls.
    """
    return getattr(model, "llm", None) is not None


def _normalize_observation_text(text: Any) -> str:
    """Whitespace-stable observation text used by sensitivity diagnostics."""
    return " ".join(str(text or "").split())


def _decision_score(predicted: str, actual: str) -> float:
    """Deterministic score used to rank candidate actions.

    Whitespace-token set F1 is the same L1 surface score used elsewhere in this
    module, so E6 asks "does L1 prefer the logged action?" without a
    model-specific parser, judge, or LLM call.
    """
    return _token_f1(predicted, actual)


def _predict_action_outcome(
    model: Any,
    belief: Any,
    action: str,
) -> Tuple[str, Any, Optional[str]]:
    """Predict one counterfactual from an independent copy of `belief`.

    Returns `(predicted_observation, predicted_prior, error_tag)`. An error is
    represented as an empty prediction scored 0.0, so a model cannot improve
    its E6 score by raising on hard candidates. Copying the belief prevents an
    in-place `predict_belief` implementation from contaminating later
    candidates in the same set.
    """
    try:
        working_belief = copy.deepcopy(belief)
    except Exception:
        working_belief = belief
    try:
        prior = model.predict_belief(working_belief, action)
    except Exception as exc:
        return "", None, f"predict_belief:{type(exc).__name__}"
    try:
        observation = model.readout_observation(prior, action) or ""
    except Exception as exc:
        return "", prior, f"readout_observation:{type(exc).__name__}"
    return str(observation), prior, None


def _advance_belief_with_true_action(
    model: Any,
    belief: Any,
    action: str,
    next_observation: str,
    prior: Any,
) -> Any:
    """Advance the eval belief exactly as `compute_observation_fit` does."""
    if prior is None:
        try:
            prior = _predict_belief_prior(model, belief, action)
        except Exception:
            prior = belief
    try:
        return _correct_belief_with_observation(model, prior, next_observation)
    except Exception:
        return prior


def _apply_decision_cohort(
    trajectories: Iterable[Trajectory],
    cohort: Optional[Dict[str, Any]],
) -> Tuple[List[Trajectory], Optional[Dict[str, Any]], Optional[int]]:
    """Mirror `compute_observation_fit` cohort handling for E6 rows."""
    traj_list = list(trajectories)
    if cohort is None:
        return traj_list, None, None
    if cohort.get("transition_ids") is not None or "cohort_sha256" not in cohort:
        selected, descriptor = select_transition_cohort(
            traj_list,
            transition_ids=cohort.get("transition_ids"),
            max_horizon=cohort.get("max_horizon"),
            cohort_id=str(cohort.get("cohort_id", "") or ""),
            require_all=bool(cohort.get("require_all", True)),
        )
        max_horizon = descriptor.get("max_horizon")
        return selected, descriptor, int(max_horizon) if max_horizon is not None else None
    if cohort.get("n_transitions") is not None:
        actual_n = sum(len(t.transitions) for t in traj_list)
        expected_n = int(cohort["n_transitions"])
        if actual_n != expected_n:
            raise ValueError(
                f"pre-selected cohort expects {expected_n} transitions, "
                f"got {actual_n}; pass filtered trajectories from select_transition_cohort"
            )
    max_horizon = cohort.get("max_horizon")
    return traj_list, cohort, int(max_horizon) if max_horizon is not None else None


def _rate_or_none(numerator: float, denominator: int) -> Optional[float]:
    return round(numerator / float(denominator), 4) if denominator > 0 else None


def compute_logged_action_discrimination(
    model: Any,
    trajectories: List[Trajectory],
    *,
    train_trajectories: Optional[Iterable[Trajectory]] = None,
    candidate_actions: Optional[Iterable[str]] = None,
    env_name: str = "",
    candidate_k: int = DEFAULT_DECISION_CANDIDATE_K,
    seed: int = 0,
    cohort: Optional[Dict[str, Any]] = None,
    decision_recorder: Optional[List[Dict[str, Any]]] = None,
    allow_llm_backed_model: bool = False,
) -> Dict[str, Any]:
    """E6/P3: deterministic logged-action discrimination among `k+1` candidates.

    For each evaluated transition `(o_t, a_t, o_{t+1})`, the model starts from
    the same belief used by `compute_observation_fit`, applies the logged action
    and `k` deterministic train-only negative actions, and scores every readout
    against the single logged next observation `o_{t+1}` with whitespace-token
    set F1. Negatives are sampled from the train action vocabulary, never from
    the eval cohort, and the per-transition RNG seed is derived from the
    transition id, logged action, vocabulary and `candidate_k`. Every method
    scored on the same cohort therefore sees identical candidate sets.

    Metrics and tie policy:
      - `logged_action_top1_rate` (primary): expected top-1 under a uniform
        random tie-break among the best-scoring candidates. A tie group of size
        g contributes `1/g`; a negative ranking strictly above the logged action
        contributes 0.
      - `logged_action_top1_not_beaten_rate`: no negative strictly outranks the
        logged action (strict win or tie for first).
      - `logged_action_top1_strict_rate`: logged action strictly above every
        negative. `strict + tied = not_beaten`.
      - `logged_action_top1_tied_rate`: logged action ties for first but is not
        strictly above every negative.
      - `logged_action_auc`: macro mean of the per-transition probability that
        the logged action outranks a uniformly sampled negative; ties count 0.5.
      - `logged_action_auc_pooled`: pooled wins/ties over all comparisons.
      - `logged_action_mean_rank` / `logged_action_mrr`: midrank, so a tie with
        t negatives counts as `t/2` places, not a free first-place rank.
      - `action_sensitivity_*`: does changing the action change the predicted
        observation at all? A model that ignores actions scores 0 even if its
        text F1 is high.

    Errors are scored as empty predictions (0.0) and counted explicitly.
    Transitions with an empty logged action, no usable train negative, or an
    empty logged next observation are excluded from all rates and reported in
    the `n_skipped_*` counters (`n_evaluated + n_skipped_total = n_transitions`).
    An LLM-backed model is skipped by default because each candidate readout
    would be a paid call; pass `allow_llm_backed_model=True` only for an
    explicit offline audit.

    Returns a JSON-safe dict. Rates are `None` when their denominator is zero.
    """
    inferred_env_name = (env_name or _infer_env_name(model)).strip().lower()
    if not allow_llm_backed_model and _is_llm_backed_model(model):
        return {
            "available": False,
            "skipped": True,
            "reason": "llm_backed_model_would_require_paid_calls",
            "schema_version": DECISION_FIDELITY_SCHEMA_VERSION,
            "n_transitions": 0,
            "n_evaluated": 0,
        }

    traj_list, active_cohort, cohort_max_horizon = _apply_decision_cohort(
        trajectories, cohort
    )
    vocabulary = _coerce_action_vocabulary(candidate_actions, train_trajectories)
    vocabulary_sha = action_vocabulary_sha256(vocabulary)
    if not vocabulary:
        n_transitions = sum(
            len(getattr(traj, "transitions", []) or []) for traj in traj_list
        )
        return {
            "available": False,
            "skipped": False,
            "reason": "no_train_action_vocabulary",
            "schema_version": DECISION_FIDELITY_SCHEMA_VERSION,
            "candidate_source": "train_action_vocabulary",
            "candidate_k_requested": int(candidate_k),
            "candidate_vocab_size": 0,
            "candidate_vocab_sha256": vocabulary_sha,
            "candidate_seed": int(seed),
            "n_transitions": n_transitions,
            "n_evaluated": 0,
            "n_skipped_no_negatives": n_transitions,
            "n_skipped_empty_target": 0,
            "n_skipped_empty_logged_action": 0,
            "n_skipped_total": n_transitions,
            "n_evaluated_non_degenerate": 0,
            "cohort": active_cohort,
        }

    total = 0
    evaluated = 0
    skipped_no_negatives = 0
    skipped_empty_target = 0
    skipped_empty_logged_action = 0
    candidate_predictions = 0
    candidate_predict_errors = 0
    empty_predictions = 0
    transitions_with_prediction_error = 0
    transitions_all_empty = 0
    transitions_logged_action_empty = 0
    non_degenerate = 0
    negative_comparisons = 0
    wins = ties = losses = 0
    top1_sum = top1_strict_sum = top1_tied_sum = top1_not_beaten_sum = 0.0
    chance_sum = 0.0
    top1_non_degenerate_sum = auc_non_degenerate_sum = 0.0
    auc_sum = rank_sum = mrr_sum = 0.0
    sensitivity_any_sum = sensitivity_diff_sum = 0.0
    diversity_sum = score_spread_sum = 0.0
    k_effective_values: List[int] = []
    seen_candidate_set_ids: set = set()
    duplicate_candidate_set_ids = 0
    candidate_sets_hasher = hashlib.sha256()
    n_candidate_sets_hashed = 0

    for traj_index, traj in enumerate(traj_list):
        steps = (
            traj.transitions[:cohort_max_horizon]
            if cohort_max_horizon is not None
            else traj.transitions
        )
        if not steps:
            continue
        traj_env = (getattr(traj, "env", "") or inferred_env_name).strip().lower()
        belief = _init_belief_from_first_observation(model, steps[0].observation)

        for step_index, step in enumerate(steps):
            total += 1
            transition_id = make_transition_id(
                traj, step_index, trajectory_index=traj_index
            )
            logged_normalized = normalize_action(step.action)
            if not logged_normalized:
                skipped_empty_logged_action += 1
                belief = _advance_belief_with_true_action(
                    model, belief, step.action, step.next_observation, None
                )
                continue

            candidate_set_id = f"{transition_id}|{logged_normalized}"
            if candidate_set_id in seen_candidate_set_ids:
                duplicate_candidate_set_ids += 1
            else:
                seen_candidate_set_ids.add(candidate_set_id)
            candidates = sample_action_candidates(
                step.action,
                vocabulary,
                transition_id=transition_id,
                env_name=traj_env,
                candidate_k=candidate_k,
                seed=seed,
                vocabulary_sha256=vocabulary_sha,
            )
            candidate_sets_hasher.update(
                f"{candidate_set_id}\t{','.join(candidates)}\n".encode("utf-8")
            )
            n_candidate_sets_hashed += 1
            negative_candidates = candidates[1:]

            if not negative_candidates:
                skipped_no_negatives += 1
                belief = _advance_belief_with_true_action(
                    model, belief, step.action, step.next_observation, None
                )
                continue

            if not str(step.next_observation or "").strip():
                # With an empty target every candidate would score 0.0 and the
                # transition would look like a tie; exclude it and say so.
                skipped_empty_target += 1
                belief = _advance_belief_with_true_action(
                    model, belief, step.action, step.next_observation, None
                )
                continue

            evaluated += 1
            k_effective = len(negative_candidates)
            k_effective_values.append(k_effective)
            logged_candidate = candidates[0]

            predictions: Dict[str, str] = {}
            errors: List[Dict[str, str]] = []
            logged_prior: Any = None
            logged_prediction = ""
            for candidate in candidates:
                prediction, prior, error = _predict_action_outcome(
                    model, belief, candidate
                )
                candidate_predictions += 1
                if error:
                    candidate_predict_errors += 1
                    errors.append(
                        {
                            "action": candidate,
                            "error": error,
                        }
                    )
                if not _normalize_observation_text(prediction):
                    empty_predictions += 1
                predictions[candidate] = prediction
                if normalize_action(candidate) == logged_normalized:
                    logged_prior = prior
                    logged_prediction = prediction

            if errors:
                transitions_with_prediction_error += 1
            if not _normalize_observation_text(logged_prediction):
                transitions_logged_action_empty += 1
            if not any(
                _normalize_observation_text(value)
                for value in predictions.values()
            ):
                transitions_all_empty += 1

            scores = {
                candidate: _decision_score(prediction, step.next_observation)
                for candidate, prediction in predictions.items()
            }
            logged_score = scores[logged_candidate]
            negative_scores = [scores[candidate] for candidate in negative_candidates]
            wins_t = sum(1 for score in negative_scores if logged_score > score)
            ties_t = sum(1 for score in negative_scores if logged_score == score)
            losses_t = k_effective - wins_t - ties_t

            auc_t = (wins_t + 0.5 * ties_t) / float(k_effective)
            top1_strict_t = 1.0 if losses_t == 0 and ties_t == 0 else 0.0
            top1_tied_t = 1.0 if losses_t == 0 and ties_t > 0 else 0.0
            top1_not_beaten_t = 1.0 if losses_t == 0 else 0.0
            top1_expected_t = (1.0 / float(1 + ties_t)) if losses_t == 0 else 0.0
            chance_t = 1.0 / float(k_effective + 1)
            rank_t = 1.0 + float(losses_t) + 0.5 * float(ties_t)
            mrr_t = 1.0 / rank_t

            logged_prediction_text = _normalize_observation_text(logged_prediction)
            negative_diffs = [
                1.0
                if _normalize_observation_text(predictions[candidate])
                != logged_prediction_text
                else 0.0
                for candidate in negative_candidates
            ]
            sensitivity_any_t = 1.0 if any(negative_diffs) else 0.0
            sensitivity_diff_t = sum(negative_diffs) / float(k_effective)
            distinct_predictions = len(
                {_normalize_observation_text(value) for value in predictions.values()}
            )
            diversity_t = distinct_predictions / float(k_effective + 1)
            score_spread_t = max(scores.values()) - min(scores.values())

            negative_comparisons += k_effective
            wins += wins_t
            ties += ties_t
            losses += losses_t
            top1_sum += top1_expected_t
            top1_strict_sum += top1_strict_t
            top1_tied_sum += top1_tied_t
            top1_not_beaten_sum += top1_not_beaten_t
            chance_sum += chance_t
            auc_sum += auc_t
            rank_sum += rank_t
            mrr_sum += mrr_t
            sensitivity_any_sum += sensitivity_any_t
            sensitivity_diff_sum += sensitivity_diff_t
            diversity_sum += diversity_t
            score_spread_sum += score_spread_t
            has_non_empty_prediction = any(
                _normalize_observation_text(value)
                for value in predictions.values()
            )
            if has_non_empty_prediction:
                non_degenerate += 1
                top1_non_degenerate_sum += top1_expected_t
                auc_non_degenerate_sum += auc_t

            if decision_recorder is not None:
                decision_recorder.append(
                    {
                        "schema_version": DECISION_FIDELITY_SCHEMA_VERSION,
                        "transition_id": transition_id,
                        "candidate_set_id": candidate_set_id,
                        "env": traj_env,
                        "split": getattr(traj, "split", ""),
                        "step_index": step_index,
                        "logged_action": step.action,
                        "k_effective": k_effective,
                        "candidate_actions": candidates,
                        "candidate_predictions": predictions,
                        "candidate_scores": {
                            candidate: round(scores[candidate], 6)
                            for candidate in candidates
                        },
                        "logged_action_score": round(logged_score, 6),
                        "logged_action_rank": round(rank_t, 6),
                        "top1_not_beaten": bool(top1_not_beaten_t),
                        "top1_strict": bool(top1_strict_t),
                        "top1_tied": bool(top1_tied_t),
                        "top1_expected": round(top1_expected_t, 6),
                        "auc": round(auc_t, 6),
                        "wins": wins_t,
                        "ties": ties_t,
                        "losses": losses_t,
                        "distinct_predictions": distinct_predictions,
                        "negative_difference_rate": round(sensitivity_diff_t, 6),
                        "prediction_errors": errors,
                        "logged_action_prediction_empty": not _normalize_observation_text(
                            logged_prediction
                        ),
                    }
                )

            belief = _advance_belief_with_true_action(
                model,
                belief,
                step.action,
                step.next_observation,
                logged_prior,
            )

    result: Dict[str, Any] = {
        "available": evaluated > 0,
        "skipped": False,
        "schema_version": DECISION_FIDELITY_SCHEMA_VERSION,
        "candidate_source": "train_action_vocabulary",
        "candidate_generation": (
            "uniform_without_replacement_from_train_vocabulary_excluding_logged_action"
        ),
        "candidate_sets_deterministic": True,
        "candidate_k_requested": int(candidate_k),
        "candidate_vocab_size": len(vocabulary),
        "candidate_vocab_sha256": vocabulary_sha,
        "candidate_sets_sha256": candidate_sets_hasher.hexdigest(),
        "n_candidate_sets_hashed": n_candidate_sets_hashed,
        "candidate_seed": int(seed),
        "score_metric": "whitespace_token_set_f1_vs_logged_next_observation",
        "tie_handling_top1": (
            "expected_top1_uniform_random_tiebreak_among_best_scoring_candidates"
        ),
        "tie_handling_auc": "ties_count_as_half_a_win",
        "rank_handling": "midrank_ties_count_as_half_a_place",
        "top1_denominator": "n_evaluated",
        "auc_denominator": "n_evaluated",
        "auc_pooled_denominator": "n_negative_comparisons",
        "error_denominator": (
            "n_candidate_predictions over n_evaluated transitions"
        ),
        "skipped_transition_policy": (
            "empty logged action, empty logged next observation, or no usable "
            "train negative is excluded from every rate and counted separately"
        ),
        "n_transitions": total,
        "n_evaluated": evaluated,
        "n_skipped_no_negatives": skipped_no_negatives,
        "n_skipped_empty_target": skipped_empty_target,
        "n_skipped_empty_logged_action": skipped_empty_logged_action,
        "n_skipped_total": (
            skipped_no_negatives
            + skipped_empty_target
            + skipped_empty_logged_action
        ),
        "n_duplicate_candidate_set_ids": duplicate_candidate_set_ids,
        "n_evaluated_non_degenerate": non_degenerate,
        "n_candidate_predictions": candidate_predictions,
        "n_candidate_predict_errors": candidate_predict_errors,
        "n_empty_predictions": empty_predictions,
        "n_transitions_with_prediction_error": transitions_with_prediction_error,
        "n_transitions_all_empty_predictions": transitions_all_empty,
        "n_transitions_logged_action_empty": transitions_logged_action_empty,
        "n_negative_comparisons": negative_comparisons,
        "n_wins": wins,
        "n_ties": ties,
        "n_losses": losses,
        "logged_action_top1_rate": _rate_or_none(top1_sum, evaluated),
        "logged_action_top1_not_beaten_rate": _rate_or_none(
            top1_not_beaten_sum, evaluated
        ),
        "logged_action_top1_strict_rate": _rate_or_none(top1_strict_sum, evaluated),
        "logged_action_top1_tied_rate": _rate_or_none(top1_tied_sum, evaluated),
        "logged_action_top1_chance_rate": _rate_or_none(chance_sum, evaluated),
        "logged_action_top1_rate_non_degenerate": _rate_or_none(
            top1_non_degenerate_sum, non_degenerate
        ),
        "logged_action_auc": _rate_or_none(auc_sum, evaluated),
        "logged_action_auc_non_degenerate": _rate_or_none(
            auc_non_degenerate_sum, non_degenerate
        ),
        "logged_action_auc_pooled": _rate_or_none(
            wins + 0.5 * ties, negative_comparisons
        ),
        "logged_action_mean_rank": _rate_or_none(rank_sum, evaluated),
        "logged_action_mrr": _rate_or_none(mrr_sum, evaluated),
        "logged_action_tie_rate": _rate_or_none(ties, negative_comparisons),
        "action_sensitivity_rate": _rate_or_none(sensitivity_any_sum, evaluated),
        "action_sensitivity_mean_negative_difference": _rate_or_none(
            sensitivity_diff_sum, evaluated
        ),
        "prediction_diversity_mean": _rate_or_none(diversity_sum, evaluated),
        "score_spread_mean": _rate_or_none(score_spread_sum, evaluated),
        "candidate_k_effective_min": (
            min(k_effective_values) if k_effective_values else None
        ),
        "candidate_k_effective_max": (
            max(k_effective_values) if k_effective_values else None
        ),
        "candidate_k_effective_mean": _rate_or_none(
            sum(k_effective_values), len(k_effective_values)
        ),
    }
    if evaluated == 0:
        result["reason"] = "no_evaluable_transitions"
    if active_cohort is not None:
        result["cohort"] = active_cohort
    return result


def score_live_prediction(
    predicted: Optional[str], actual: str, *, env_name: str, coerced: bool = False
) -> Dict[str, Any]:
    """Score the pre-step readout against the live outcome of the same action."""
    if coerced:
        return {"status": "coerced_action", "token_f1": None}
    if not predicted or predicted == "(no prediction)" or _is_placeholder_prediction(predicted, env_name):
        return {"status": "missing_prediction", "token_f1": 0.0}
    return {"status": "scored", "token_f1": _token_f1(predicted, actual)}


def summarize_live_prediction_curve(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """P5: predict before execution; observe and correct before the next choice.

    The x axis is elapsed environment steps, not open-loop forecast lead time.
    Only episodes reaching each step contribute; missing forecasts score zero.
    """
    by_step: Dict[int, List[Dict[str, Any]]] = {}
    for episode in episodes:
        for t, row in enumerate(episode["live_fidelity_trace"], start=1):
            by_step.setdefault(t, []).append(row)
    curve = {}
    for t, rows in sorted(by_step.items()):
        scores = [row["token_f1"] for row in rows if row["token_f1"] is not None]
        curve[str(t)] = {
            "mean_token_f1": round(mean(scores), 4) if scores else None,
            "n": len(scores),
            "n_reached": len(rows),
            "n_missing_prediction": sum(row["status"] == "missing_prediction" for row in rows),
            "n_coerced_action": sum(row["status"] == "coerced_action" for row in rows),
        }
    return {
        "mode": "live_policy_one_step_forecast_with_observation_feedback",
        "n_episodes": len(episodes),
        "n_env_error_episodes": sum(bool(row.get("env_error")) for row in episodes),
        "token_f1_by_step": curve,
    }


def compute_autoregressive_rollout_token_f1(
    model: Any,
    trajectories: List[Trajectory],
    *,
    max_horizon: int = 15,
    report_steps: Optional[List[int]] = None,
    progress_every: int = 0,
    progress_prefix: str = "",
    progress_logger: Optional[Callable[[str], None]] = None,
    cohort: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """RQ2-style autoregressive rollout using ground-truth actions and predicted feedback.

    rollout_auc_token_f1 keeps its existing value for report compatibility, but it is
    NOT a step-weighted area under the curve: it is the uniform mean of the per-step
    mean F1 values at the observed report_steps.
    """
    env_name = _infer_env_name(model)
    if cohort is not None and (
        cohort.get("transition_ids") is not None or "cohort_sha256" not in cohort
    ):
        trajectories, cohort = select_transition_cohort(
            trajectories,
            transition_ids=cohort.get("transition_ids"),
            max_horizon=cohort.get("max_horizon"),
            cohort_id=str(cohort.get("cohort_id", "") or ""),
            require_all=bool(cohort.get("require_all", True)),
        )
    elif cohort is not None and cohort.get("n_transitions") is not None:
        actual_n = sum(len(t.transitions) for t in trajectories)
        expected_n = int(cohort["n_transitions"])
        if actual_n != expected_n:
            raise ValueError(
                f"pre-selected cohort expects {expected_n} transitions, "
                f"got {actual_n}; pass filtered trajectories from select_transition_cohort"
            )
    if cohort is not None and cohort.get("contiguous_prefix") is False:
        raise ValueError(
            "autoregressive rollout requires a contiguous prefix cohort "
            "(s0..sk per trajectory); select a prefix cohort for L3"
        )
    if cohort is not None and cohort.get("max_horizon") is not None:
        max_horizon = min(max_horizon, int(cohort["max_horizon"]))
    if report_steps is None:
        report_steps = [1, 2, 3, 5, 8, 10, 15]
    step_set = {s for s in report_steps if s > 0}
    per_step_scores: Dict[int, List[float]] = {s: [] for s in sorted(step_set)}
    per_step_placeholder_counts: Dict[int, int] = {s: 0 for s in sorted(step_set)}
    episodes_used = 0
    eligible_episodes = sum(1 for traj in trajectories if traj.transitions)
    total_predictions = 0
    placeholder_predictions = 0

    def _emit(msg: str) -> None:
        if progress_logger is not None:
            progress_logger(msg)
            return
        now = datetime.now().strftime("%H:%M:%S")
        print(f"[{now}] {msg}", flush=True)

    if progress_every > 0:
        prefix = f"{progress_prefix} " if progress_prefix else ""
        _emit(
            f"{prefix}rollout start: eligible_episodes={eligible_episodes}, "
            f"max_horizon={max_horizon}, report_steps={sorted(step_set)}"
        )

    for traj in trajectories:
        if not traj.transitions:
            continue
        episodes_used += 1
        first_obs = traj.transitions[0].observation
        belief = _init_belief_from_first_observation(model, first_obs)

        for t, step in enumerate(traj.transitions[:max_horizon]):
            step_id = t + 1
            try:
                belief_prior = _predict_belief_prior(model, belief, step.action)
            except Exception:
                belief_prior = belief
                predicted_obs = ""
            else:
                try:
                    predicted_obs = _readout_observation_from_belief(model, belief_prior, step.action)
                except Exception:
                    predicted_obs = ""
            total_predictions += 1
            is_placeholder = _is_placeholder_prediction(predicted_obs, env_name)
            if is_placeholder:
                placeholder_predictions += 1

            if step_id in step_set:
                per_step_scores[step_id].append(_token_f1(predicted_obs, step.next_observation))
                if is_placeholder:
                    per_step_placeholder_counts[step_id] += 1

            feedback_obs = predicted_obs
            try:
                belief = _correct_belief_with_observation(model, belief_prior, feedback_obs)
            except Exception:
                belief = belief_prior

        if progress_every > 0 and episodes_used % progress_every == 0:
            prefix = f"{progress_prefix} " if progress_prefix else ""
            _emit(f"{prefix}rollout progress: episodes={episodes_used}/{eligible_episodes}")

    summary: Dict[str, Any] = {}
    for step in sorted(step_set):
        vals = per_step_scores.get(step, [])
        if vals:
            summary[str(step)] = {
                "mean_token_f1": round(mean(vals), 4),
                "std_token_f1": round(pstdev(vals), 4) if len(vals) > 1 else 0.0,
                "n": len(vals),
                "placeholder_violation_rate": round(
                    per_step_placeholder_counts.get(step, 0) / float(len(vals)), 4
                ),
            }
        else:
            summary[str(step)] = {
                "mean_token_f1": 0.0,
                "std_token_f1": 0.0,
                "n": 0,
                "placeholder_violation_rate": 0.0,
            }

    observed_step_means = [
        payload["mean_token_f1"]
        for payload in summary.values()
        if payload.get("n", 0) > 0
    ]
    observed_steps = [step for step in sorted(step_set) if summary[str(step)].get("n", 0) > 0]
    first_f1 = summary[str(observed_steps[0])]["mean_token_f1"] if observed_steps else 0.0
    last_f1 = summary[str(observed_steps[-1])]["mean_token_f1"] if observed_steps else 0.0

    result = {
        "max_horizon": max_horizon,
        "report_steps": sorted(step_set),
        "episodes_used": episodes_used,
        "token_f1_by_step": summary,
        "rollout_auc_token_f1": round(mean(observed_step_means), 4) if observed_step_means else 0.0,
        "rollout_auc_token_f1_definition": "uniform_mean_of_observed_report_step_means",
        "rollout_auc_token_f1_is_auc": False,
        "rollout_auc_token_f1_denominator": "observed_report_steps",
        "rollout_observed_steps": observed_steps,
        "rollout_degradation": round(first_f1 - last_f1, 4) if observed_steps else 0.0,
        "placeholder_violation_rate": round(
            placeholder_predictions / float(max(1, total_predictions)), 4
        ),
    }
    if cohort is not None:
        result["cohort"] = cohort
    if progress_every > 0:
        prefix = f"{progress_prefix} " if progress_prefix else ""
        _emit(f"{prefix}rollout done: episodes={episodes_used}/{eligible_episodes}")
    return result


def build_skipped_train_metrics_split(
    train_trajs: List[Trajectory],
) -> Dict[str, Any]:
    """Placeholder train split when experience_fit / observation_fit are skipped."""
    n_traj = len(train_trajs)
    n_trans = sum(len(t.transitions) for t in train_trajs)
    return {
        "skipped": True,
        "reason": "skip_train_metrics",
        "experience_fit": {
            "skipped": True,
            "latent_belief_tracking_rate": 0.0,
            "n_trajectories": n_traj,
            "n_transitions": n_trans,
        },
        "observation_fit": {
            "skipped": True,
            "n_trajectories": n_traj,
            "n_transitions": n_trans,
            "coverage": 0.0,
        },
    }


def evaluate_world_model(
    model_code: str,
    train_trajs: List[Trajectory],
    eval_trajs: List[Trajectory],
    *,
    observation_fit_progress_every: int = 0,
    observation_fit_env_label: str = "",
    skip_train_metrics: bool = False,
    cohort: Optional[Dict[str, Any]] = None,
    transition_records_path: Optional[str] = None,
) -> Dict:
    """Top-level evaluation: load model from generated code and run all metrics.

    Returns a nested dict:
    {
        "train": {"experience_fit": {...}, "observation_fit": {...}},
        "eval":  {"experience_fit": {...}, "observation_fit": {...}},
        "load_error": str | None,
        "cohort": {...} | absent,
        "raw_predictions": {...} | absent,
    }

    `cohort` may be a descriptor from select_transition_cohort or a dict with
    `transition_ids` / `max_horizon` to apply to eval_trajs here. When
    `transition_records_path` is set, eval per-transition records are written
    as a JSONL(.gz) sidecar and referenced from `raw_predictions` and
    `eval.observation_fit.transition_records`.
    """
    model, load_error = load_model_from_code(model_code)

    if load_error or model is None:
        stub = {
            "parse_success_rate": 0.0,
            "predict_success_rate": 0.0,
            "overall": 0.0,
            "latent_belief_tracking_rate": 0.0,
            "n_trajectories": 0,
            "n_transitions": 0,
        }
        obs_stub = {
            "mean_token_f1_pre_correction": 0.0,
            "mean_token_f1_post_correction": 0.0,
            "mean_token_f1": 0.0,
            "coverage": 0.0,
            "post_correction_coverage": 0.0,
            "state_match_rate": 0.0,
            "state_match_rate_all": 0.0,
            "mean_state_field_match_rate": 0.0,
            "state_coverage": 0.0,
            "room_match_rate": 0.0,
            "objects_match_rate": 0.0,
            "inventory_match_rate": 0.0,
            "n_transitions": 0,
        }
        return {
            "train": {"experience_fit": stub, "observation_fit": obs_stub},
            "eval": {"experience_fit": stub, "observation_fit": obs_stub},
            "load_error": load_error or "unknown load error",
        }

    result: Dict = {"load_error": None}
    active_cohort = cohort
    if cohort is not None and (
        cohort.get("transition_ids") is not None or "cohort_sha256" not in cohort
    ):
        eval_trajs, active_cohort = select_transition_cohort(
            eval_trajs,
            transition_ids=cohort.get("transition_ids"),
            max_horizon=cohort.get("max_horizon"),
            cohort_id=str(cohort.get("cohort_id", "") or ""),
            require_all=bool(cohort.get("require_all", True)),
        )
    if active_cohort is not None:
        result["cohort"] = active_cohort
    if skip_train_metrics:
        result["train"] = build_skipped_train_metrics_split(train_trajs)
    else:
        prefix_tr = ""
        if observation_fit_env_label:
            prefix_tr = f"[{observation_fit_env_label}] symbolic train"
        result["train"] = {
            "experience_fit": compute_experience_fit(model, train_trajs),
            "observation_fit": compute_observation_fit(
                model,
                train_trajs,
                progress_every=observation_fit_progress_every,
                progress_prefix=prefix_tr,
            ),
        }
    prefix_ev = ""
    if observation_fit_env_label:
        prefix_ev = f"[{observation_fit_env_label}] symbolic eval"
    eval_transition_records: Optional[List[Dict[str, Any]]] = (
        [] if transition_records_path is not None else None
    )
    result["eval"] = {
        "experience_fit": compute_experience_fit(model, eval_trajs),
        "observation_fit": compute_observation_fit(
            model,
            eval_trajs,
            progress_every=observation_fit_progress_every,
            progress_prefix=prefix_ev,
            transition_recorder=eval_transition_records,
            cohort=active_cohort,
        ),
    }
    if transition_records_path is not None:
        sidecar = write_transition_sidecar(
            transition_records_path, eval_transition_records or []
        )
        result["eval"]["observation_fit"]["transition_records"] = sidecar
        result["raw_predictions"] = sidecar
    return result
