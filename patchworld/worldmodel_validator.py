import importlib.util
import os
import signal
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

from patchworld.worldmodel_base import (
    belief_supports_latent_inference,
    coerce_alfworld_state,
    coerce_babyai_state,
    coerce_balrog_state,
    coerce_maze_state,
    coerce_sciworld_state,
    coerce_textcraft_state,
    coerce_webshop_state,
    coerce_wordle_state,
)
from patchworld.worldmodel_data import Trajectory
from patchworld.worldmodel_signals import belief_snapshot


_TRACE_TIMEOUT_SKIP_MODULES = frozenset({"patchworld.worldmodel_validator", "contextlib"})

_TIMEOUT_NOTES = {
    "signal": (
        "SIGALRM interval timer enforces the bound in the main thread and can interrupt "
        "C extensions that hold the GIL; generated code that swallows every TimeoutError "
        "can still extend wall time until the next interval tick."
    ),
    "trace": (
        "sys.settrace line guard enforces a bounded timeout for pure-Python guards in worker "
        "threads (and on platforms without SIGALRM). It cannot interrupt blocking C calls "
        "(I/O, numpy, regex backtracking) or code that disables tracing, so a C-level hang "
        "remains possible."
    ),
    "none": (
        "No runtime timeout mechanism is available on this platform/thread; generated methods "
        "may run unbounded."
    ),
}


def _timeout_mode() -> str:
    """Return the timeout mechanism that `_method_timeout` will use right now."""
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):
        return "signal"
    if hasattr(sys, "settrace"):
        return "trace"
    return "none"


def timeout_capabilities() -> Dict[str, Any]:
    """Describe the active timeout guard and its known limits (for run reports)."""
    mode = _timeout_mode()
    return {
        "thread": threading.current_thread().name,
        "is_main_thread": threading.current_thread() is threading.main_thread(),
        "mode": mode,
        "interrupts_python": mode != "none",
        "interrupts_c_extensions": mode == "signal",
        "notes": _TIMEOUT_NOTES[mode],
    }


@contextmanager
def _method_timeout(seconds: float):
    """Best-effort bounded timeout for generated model method calls.

    Main thread: SIGALRM interval timer (works on Unix, interrupts C calls that hold the GIL).
    Worker threads: line-level `sys.settrace` deadline guard, so pure-Python candidate
    guards still get a bounded timeout instead of silently running unbounded. See
    `timeout_capabilities()` for the documented limits of each mode.
    """
    seconds = float(seconds)
    if seconds <= 0:
        yield
        return

    mode = _timeout_mode()
    if mode == "none":
        yield
        return

    if mode == "signal":
        def _handler(signum, frame):  # pragma: no cover - runtime safety net
            raise TimeoutError(f"model method timed out after {seconds:.2f}s")

        old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _handler)
        # Repeating interval: if generated code swallows the first TimeoutError, the next
        # tick re-raises instead of leaving the call unbounded.
        previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds, seconds)
        try:
            yield
        finally:
            # Restore any enclosing guard's timer instead of cancelling it outright, so
            # nested `_call_with_timeout` scopes stay bounded.
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
            signal.signal(signal.SIGALRM, old_handler)
        return

    # Worker thread: signal handlers are unavailable, so trace the current thread and
    # abort at the next Python line/frame once the deadline passes.
    deadline = time.monotonic() + seconds
    previous_trace = sys.gettrace()

    def _trace(frame, event, arg):
        # Never let the deadline fire inside the guard/context-manager plumbing itself:
        # raising there could skip the `finally` restore and poison the thread's tracer.
        if frame.f_globals.get("__name__") in _TRACE_TIMEOUT_SKIP_MODULES:
            return _trace
        if time.monotonic() >= deadline:
            raise TimeoutError(f"model method timed out after {seconds:.2f}s")
        return _trace

    sys.settrace(_trace)
    try:
        yield
    finally:
        sys.settrace(previous_trace)


def _call_with_timeout(
    fn,
    *args: Any,
    timeout_s: float,
):
    with _method_timeout(timeout_s):
        return fn(*args)


def _load_module_from_code(code: str):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        path = f.name

    spec = importlib.util.spec_from_file_location("generated_worldmodel", path)
    module = importlib.util.module_from_spec(spec)
    if not spec or not spec.loader:
        raise RuntimeError("Failed to create module spec for generated world model.")
    spec.loader.exec_module(module)
    return module


def load_model_from_code(code: str) -> Tuple[Any, str]:
    """Dynamically load generated model code and return an instance."""
    try:
        module = _load_module_from_code(code)
    except Exception as e:
        return None, f"Code failed to load: {e}"

    from patchworld.worldmodel_base import BaseWorldModel

    candidates = []
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if (
            isinstance(attr, type)
            and attr_name.endswith("WorldModel")
            and attr is not BaseWorldModel
            and issubclass(attr, BaseWorldModel)
        ):
            candidates.append((attr_name, attr))

    # Prefer the most-derived class (longest MRO = most specific subclass)
    candidates.sort(key=lambda x: len(x[1].__mro__), reverse=True)

    for attr_name, attr in candidates:
        try:
            return attr(), ""
        except Exception as e:
            return None, f"Failed to instantiate {attr_name}: {e}"

    # Fallback: accept duck-typed classes ending with WorldModel even when the
    # LLM forgets to subclass BaseWorldModel.
    required_methods = (
        "init_belief",
        "init_belief_from_observation",
        "predict_belief",
        "correct_belief",
        "readout_observation",
        "parse_observation",
        "extract_valid_action_forms",
    )
    duck_candidates = []
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if not (isinstance(attr, type) and attr_name.endswith("WorldModel")):
            continue
        if all(callable(getattr(attr, method, None)) for method in required_methods):
            duck_candidates.append((attr_name, attr))

    for attr_name, attr in duck_candidates:
        try:
            return attr(), ""
        except Exception as e:
            return None, f"Failed to instantiate duck-typed {attr_name}: {e}"

    return None, "No loadable *WorldModel class found in generated code."


def validate_model(
    code: str,
    trajectories: List[Trajectory],
    max_trajectories: int = 20,
    show_progress: bool = False,
    progress_label: str = "",
    *,
    attach_step_text_to_first_n_errors: int = 0,
    method_timeout_s: Optional[float] = None,
    runtime_report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Replay trajectories through generated model, collect validation errors."""
    label = progress_label or "validate"

    timeout_s = (
        float(method_timeout_s)
        if method_timeout_s is not None
        else float(os.environ.get("PATCHWORLD_VALIDATOR_METHOD_TIMEOUT_S", "2.0"))
    )
    if runtime_report is not None:
        caps = timeout_capabilities()
        runtime_report.update(caps)
        runtime_report.update(
            {
                "validator": "validate_model",
                "timeout_s": timeout_s,
                "timeout_capabilities": caps,
            }
        )

    model, load_error = load_model_from_code(code)
    if load_error:
        return [
            {
                "error_type": "load_error",
                "error": load_error,
                "action": "",
                "state": {},
                "expected": "",
                "got": "",
            }
        ]

    errors: List[Dict[str, Any]] = []
    sample = trajectories[:max_trajectories]
    total = len(sample)
    if show_progress:
        print(f"[worldmodel_validator] {label}: start trajectories={total}")

    for traj_idx, traj in enumerate(sample, start=1):
        if show_progress and (traj_idx == 1 or traj_idx == total or traj_idx % 10 == 0):
            print(f"[worldmodel_validator] {label}: trajectory {traj_idx}/{total}")
        state: Dict[str, Any] = {}
        env_name = (getattr(traj, "env", "") or "").strip().lower()
        try:
            belief = _call_with_timeout(model.init_belief, timeout_s=timeout_s)
        except Exception:
            belief = {}
        prev_next_observation: Optional[str] = None

        for step_idx, step in enumerate(traj.transitions):
            detail_remaining = [max(0, int(attach_step_text_to_first_n_errors))]
            predicted_obs_for_detail = ""

            def add_err(err: Dict[str, Any], *, pred_obs: Optional[str] = None) -> None:
                if detail_remaining[0] > 0:
                    err = dict(err)
                    err["observation"] = (step.observation or "")[:8000]
                    err["next_observation"] = (step.next_observation or "")[:8000]
                    po = (predicted_obs_for_detail if pred_obs is None else pred_obs) or ""
                    if po:
                        err["predicted_observation"] = po[:8000]
                    detail_remaining[0] -= 1
                errors.append(err)

            actual_next_parsed: Dict[str, Any] = {}
            try:
                parsed = _call_with_timeout(
                    model.parse_observation,
                    step.observation,
                    timeout_s=timeout_s,
                )
                if isinstance(parsed, dict):
                    state.update(parsed)
            except Exception as e:
                add_err(
                    {
                        "error_type": "parse_error",
                        "action": step.action,
                        "state": dict(state),
                        "expected": "successful parse",
                        "got": str(e),
                    }
                )
                prev_next_observation = None
                continue

            if step_idx == 0 or prev_next_observation != step.observation:
                try:
                    belief = _call_with_timeout(
                        model.correct_belief,
                        belief,
                        step.observation,
                        timeout_s=timeout_s,
                    )
                except Exception as e:
                    add_err(
                        {
                            "error_type": "correct_belief_error",
                            "action": step.action,
                            "state": belief_snapshot(belief),
                            "expected": "correct_belief(belief, observation) without exception",
                            "got": str(e),
                        }
                    )
            if env_name in {"wordle", "webshop", "alfworld", "babyai", "balrog_babyai", "sciworld", "textcraft"}:
                if not belief_supports_latent_inference(belief, env_name):
                    add_err(
                        {
                            "error_type": "missing_latent_belief",
                            "action": step.action,
                            "state": belief_snapshot(belief),
                            "expected": f"belief with latent support for partial-observation env `{env_name}`",
                            "got": "belief contains only directly observed state/text",
                        }
                    )

            if step_idx > 0 and env_name in {"babyai", "balrog_babyai", "babyai_text"}:
                obs_baby = coerce_babyai_state(parsed) if isinstance(parsed, dict) else None
                if obs_baby is not None and obs_baby.visible_entities:
                    try:
                        corr_ro = (
                            _call_with_timeout(
                                model.readout_observation,
                                belief,
                                "",
                                timeout_s=timeout_s,
                            )
                            or ""
                        )
                        corr_parsed = (
                            _call_with_timeout(
                                model.parse_observation,
                                corr_ro,
                                timeout_s=timeout_s,
                            )
                            if corr_ro
                            else {}
                        )
                        ro_baby = coerce_babyai_state(corr_parsed) if isinstance(corr_parsed, dict) else None
                        ro_ents = set(ro_baby.visible_entities) if ro_baby is not None else set()
                        if not (set(obs_baby.visible_entities) & ro_ents):
                            add_err(
                                {
                                    "error_type": "stale_belief_update",
                                    "action": step.action,
                                    "state": belief_snapshot(belief),
                                    "expected": (
                                        "correct_belief(belief, obs) must reconcile newly observed entities: "
                                        f"{list(obs_baby.visible_entities)[:4]}"
                                    ),
                                    "got": (
                                        "readout after correct_belief missed observed entities: "
                                        f"{list(ro_ents)[:4]}"
                                    ),
                                },
                                pred_obs=corr_ro,
                            )
                    except Exception:
                        pass

            transition_had_effect = (
                (step.next_observation or "").strip() != (step.observation or "").strip()
                or float(getattr(step, "reward", 0.0) or 0.0) != 0.0
                or bool(getattr(step, "done", False))
            )
            if step_idx > 0 and transition_had_effect and hasattr(model, "check_precondition"):
                try:
                    pre_res = _call_with_timeout(
                        model.check_precondition,
                        belief,
                        step.action,
                        timeout_s=timeout_s,
                    )
                    if isinstance(pre_res, tuple) and pre_res:
                        pre_ok = bool(pre_res[0])
                        pre_reason = str(pre_res[1]) if len(pre_res) > 1 else ""
                    else:
                        pre_ok = bool(pre_res)
                        pre_reason = ""
                    if not pre_ok:
                        add_err(
                            {
                                "error_type": "precondition_false_negative",
                                "action": step.action,
                                "state": belief_snapshot(belief),
                                "expected": "check_precondition(belief, action) == True (action produced an observed transition effect)",
                                "got": f"False ({pre_reason})" if pre_reason else "False",
                            }
                        )
                except Exception:
                    pass

            try:
                predicted_next_state = _call_with_timeout(
                    model.predict_belief,
                    belief,
                    step.action,
                    timeout_s=timeout_s,
                )
            except Exception as e:
                add_err(
                    {
                        "error_type": "predict_error",
                        "action": step.action,
                        "state": dict(state),
                        "expected": "successful prediction",
                        "got": str(e),
                    }
                )
                prev_next_observation = None
                continue

            if (
                not bool(getattr(step, "done", False))
                and float(getattr(step, "reward", 0.0) or 0.0) <= 0.0
                and hasattr(model, "predict_signals")
            ):
                try:
                    pred_sig = _call_with_timeout(
                        model.predict_signals,
                        belief,
                        step.action,
                        predicted_next_state,
                        timeout_s=timeout_s,
                    )
                    if (
                        isinstance(pred_sig, dict)
                        and float(pred_sig.get("done", 0.0) or 0.0) >= 0.5
                        and float(pred_sig.get("reward", 0.0) or 0.0) >= 0.5
                    ):
                        add_err(
                            {
                                "error_type": "premature_terminal_signal",
                                "action": step.action,
                                "state": belief_snapshot(belief),
                                "expected": (
                                    f"done={bool(getattr(step, 'done', False))}, "
                                    f"reward={float(getattr(step, 'reward', 0.0) or 0.0)} "
                                    "(non-terminal transition must not claim done>=0.5 and reward>=0.5)"
                                ),
                                "got": (
                                    f"predict_signals returned done={pred_sig.get('done')}, "
                                    f"reward={pred_sig.get('reward')}"
                                ),
                            }
                        )
                except Exception:
                    pass
            try:
                actual_next_parsed_candidate = _call_with_timeout(
                    model.parse_observation,
                    step.next_observation,
                    timeout_s=timeout_s,
                )
                if isinstance(actual_next_parsed_candidate, dict):
                    actual_next_parsed = actual_next_parsed_candidate
            except Exception:
                actual_next_parsed = {}
            current_maze = coerce_maze_state(state)
            next_maze = coerce_maze_state(actual_next_parsed)
            if (current_maze is not None or next_maze is not None) and isinstance(predicted_next_state, dict):
                from patchworld.worldmodel_evaluator import compare_parsed_observations

                transition_comparison = compare_parsed_observations(
                    predicted_next_state, actual_next_parsed, env_name
                )
                if not transition_comparison["state_match"]:
                    add_err(
                        {
                            "error_type": "maze_state_transition_mismatch",
                            "action": step.action,
                            "state": belief_snapshot(belief),
                            "expected": str(transition_comparison["actual_fields"])[:300],
                            "got": str(transition_comparison["predicted_fields"])[:300],
                        }
                    )

            predicted_obs = ""
            try:
                predicted_obs = (
                    _call_with_timeout(
                        model.readout_observation,
                        predicted_next_state,
                        step.action,
                        timeout_s=timeout_s,
                    )
                    or ""
                )
            except Exception as e:
                add_err(
                    {
                        "error_type": "predict_observation_error",
                        "action": step.action,
                        "state": belief_snapshot(belief),
                        "expected": "readout_observation(predicted_belief, action) without exception",
                        "got": str(e),
                    }
                )
            predicted_obs_for_detail = predicted_obs
            if not str(predicted_obs or "").strip():
                add_err(
                    {
                        "error_type": "empty_readout_observation",
                        "action": step.action,
                        "state": belief_snapshot(belief),
                        "expected": "non-empty predicted next-observation text from readout_observation",
                        "got": "empty string",
                    }
                )
            if predicted_obs:
                try:
                    predicted_parsed = _call_with_timeout(
                        model.parse_observation,
                        predicted_obs,
                        timeout_s=timeout_s,
                    )
                    actual_parsed = actual_next_parsed or _call_with_timeout(
                        model.parse_observation,
                        step.next_observation,
                        timeout_s=timeout_s,
                    )
                    if isinstance(predicted_parsed, dict) and isinstance(actual_parsed, dict):
                        from patchworld.worldmodel_evaluator import compare_parsed_observations

                        comparison = compare_parsed_observations(
                            predicted_parsed, actual_parsed, env_name
                        )
                        if not comparison["state_match"]:
                            add_err(
                                {
                                    "error_type": "render_roundtrip_mismatch",
                                    "action": step.action,
                                    "state": belief_snapshot(belief),
                                    "expected": str(comparison["actual_fields"])[:300],
                                    "got": str(comparison["predicted_fields"])[:300],
                                }
                            )
                        predicted_maze = coerce_maze_state(predicted_parsed)
                        actual_maze = coerce_maze_state(actual_parsed)
                        if (
                            actual_maze is not None
                            and actual_maze.status != "success"
                            and actual_maze.local_walls
                            and predicted_maze is not None
                            and not predicted_maze.local_walls
                        ):
                            add_err(
                                {
                                    "error_type": "maze_render_missing_walls",
                                    "action": step.action,
                                    "state": belief_snapshot(belief),
                                    "expected": str(actual_maze.local_walls),
                                    "got": str(predicted_maze.local_walls),
                                }
                            )
                        predicted_wordle = coerce_wordle_state(predicted_parsed)
                        actual_wordle = coerce_wordle_state(actual_parsed)
                        if (
                            actual_wordle is not None
                            and actual_wordle.current_feedback
                            and (
                                predicted_wordle is None
                                or predicted_wordle.current_feedback != actual_wordle.current_feedback
                            )
                        ):
                            add_err(
                                {
                                    "error_type": "wordle_feedback_mismatch",
                                    "action": step.action,
                                    "state": belief_snapshot(belief),
                                    "expected": str(actual_wordle.current_feedback),
                                    "got": str(
                                        predicted_wordle.current_feedback if predicted_wordle is not None else ()
                                    ),
                                }
                            )
                        predicted_textcraft = coerce_textcraft_state(predicted_parsed)
                        actual_textcraft = coerce_textcraft_state(actual_parsed)
                        if (
                            actual_textcraft is not None
                            and actual_textcraft.inventory
                            and (
                                predicted_textcraft is None
                                or predicted_textcraft.inventory != actual_textcraft.inventory
                            )
                        ):
                            add_err(
                                {
                                    "error_type": "textcraft_inventory_mismatch",
                                    "action": step.action,
                                    "state": belief_snapshot(belief),
                                    "expected": str(actual_textcraft.inventory),
                                    "got": str(
                                        predicted_textcraft.inventory if predicted_textcraft is not None else ()
                                    ),
                                }
                            )
                        predicted_webshop = coerce_webshop_state(predicted_parsed)
                        actual_webshop = coerce_webshop_state(actual_parsed)
                        if (
                            actual_webshop is not None
                            and actual_webshop.page_type
                            and (
                                predicted_webshop is None
                                or predicted_webshop.page_type != actual_webshop.page_type
                            )
                        ):
                            add_err(
                                {
                                    "error_type": "webshop_page_state_mismatch",
                                    "action": step.action,
                                    "state": belief_snapshot(belief),
                                    "expected": actual_webshop.page_type,
                                    "got": predicted_webshop.page_type if predicted_webshop is not None else "",
                                }
                            )

                        env_lower = (traj.env or "").strip().lower()
                        if env_lower == "alfworld":
                            pred_alf = coerce_alfworld_state(predicted_parsed)
                            act_alf = coerce_alfworld_state(actual_parsed)
                            if act_alf is not None and (
                                pred_alf is None
                                or (act_alf.location and pred_alf.location != act_alf.location)
                                or (act_alf.inventory and pred_alf.inventory != act_alf.inventory)
                            ):
                                add_err(
                                    {
                                        "error_type": "alfworld_state_mismatch",
                                        "action": step.action,
                                        "state": belief_snapshot(belief),
                                        "expected": f"loc={act_alf.location} inv={act_alf.inventory}",
                                        "got": (
                                            f"loc={pred_alf.location} inv={pred_alf.inventory}"
                                            if pred_alf is not None
                                            else "None"
                                        ),
                                    }
                                )
                        elif env_lower in {"babyai", "balrog_babyai", "babyai_text"}:
                            pred_baby = coerce_babyai_state(predicted_parsed)
                            act_baby = coerce_babyai_state(actual_parsed)
                            if act_baby is not None and (
                                pred_baby is None
                                or (act_baby.carrying and pred_baby.carrying != act_baby.carrying)
                                or (act_baby.direction and pred_baby.direction != act_baby.direction)
                            ):
                                add_err(
                                    {
                                        "error_type": "babyai_state_mismatch",
                                        "action": step.action,
                                        "state": belief_snapshot(belief),
                                        "expected": f"dir={act_baby.direction} carry={act_baby.carrying}",
                                        "got": (
                                            f"dir={pred_baby.direction} carry={pred_baby.carrying}"
                                            if pred_baby is not None
                                            else "None"
                                        ),
                                    }
                                )
                        elif env_lower == "sciworld":
                            pred_sci = coerce_sciworld_state(predicted_parsed)
                            act_sci = coerce_sciworld_state(actual_parsed)
                            if act_sci is not None and (
                                pred_sci is None
                                or (act_sci.location and pred_sci.location != act_sci.location)
                                or (act_sci.inventory and pred_sci.inventory != act_sci.inventory)
                            ):
                                add_err(
                                    {
                                        "error_type": "sciworld_state_mismatch",
                                        "action": step.action,
                                        "state": belief_snapshot(belief),
                                        "expected": f"loc={act_sci.location} inv={act_sci.inventory}",
                                        "got": (
                                            f"loc={pred_sci.location} inv={pred_sci.inventory}"
                                            if pred_sci is not None
                                            else "None"
                                        ),
                                    }
                                )
                        elif env_lower in {"crafter", "babaisai", "babaisyou", "baba_is_you", "twenty_fourty_eight", "2048", "minihack"}:
                            pred_bal = coerce_balrog_state(predicted_parsed, game_hint=env_lower)
                            act_bal = coerce_balrog_state(actual_parsed, game_hint=env_lower)
                            if act_bal is not None and (
                                pred_bal is None
                                or (act_bal.player_pos is not None and pred_bal.player_pos != act_bal.player_pos)
                                or (
                                    act_bal.active_rules_or_board
                                    and pred_bal.active_rules_or_board != act_bal.active_rules_or_board
                                )
                            ):
                                add_err(
                                    {
                                        "error_type": "balrog_state_mismatch",
                                        "action": step.action,
                                        "state": belief_snapshot(belief),
                                        "expected": f"pos={act_bal.player_pos} board={act_bal.active_rules_or_board[:3]}",
                                        "got": (
                                            f"pos={pred_bal.player_pos} board={pred_bal.active_rules_or_board[:3]}"
                                            if pred_bal is not None
                                            else "None"
                                        ),
                                    }
                                )
                except Exception as e:
                    add_err(
                        {
                            "error_type": "render_roundtrip_parse_error",
                            "action": step.action,
                            "state": belief_snapshot(belief),
                            "expected": "parse_observation(readout_observation(...)) without exception",
                            "got": str(e),
                        }
                    )

            if isinstance(actual_next_parsed, dict):
                state.update(actual_next_parsed)
            try:
                belief = _call_with_timeout(
                    model.correct_belief,
                    predicted_next_state,
                    step.next_observation,
                    timeout_s=timeout_s,
                )
                prev_next_observation = step.next_observation
            except Exception as e:
                prev_next_observation = None
                add_err(
                    {
                        "error_type": "next_correct_belief_error",
                        "action": step.action,
                        "state": belief_snapshot(belief),
                        "expected": "correct_belief(predicted_next_state, next_observation)",
                        "got": str(e),
                    }
                )

    if show_progress:
        print(f"[worldmodel_validator] {label}: done errors={len(errors)}")
    return errors


def validate_rollout_drift(
    model: Any,
    trajectories: List[Trajectory],
    *,
    horizon: int = 4,
    stride: int = 3,
    min_token_f1: float = 0.35,
    max_errors: int = 64,
    per_call_timeout_s: float = 1.5,
    runtime_report: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    """Open-loop multi-step rollout validator for CEGIS long-horizon repair.

    Starts from teacher-forced `belief_t`, rolls forward `k = 1..horizon` steps
    WITHOUT ground-truth observation correction (`predict_belief` only, or
    self-fed `readout_observation`), and emits `rollout_drift_mismatch` /
    `rollout_runtime_error` counterexamples when multi-step predictions collapse.
    """
    errors: List[Dict] = []
    if runtime_report is not None:
        caps = timeout_capabilities()
        runtime_report.update(caps)
        runtime_report.update(
            {
                "validator": "validate_rollout_drift",
                "timeout_s": float(per_call_timeout_s),
                "timeout_capabilities": caps,
            }
        )
    if horizon <= 1 or not trajectories:
        return errors

    def _quick_f1(pred: str, gold: str) -> float:
        pt = set((pred or "").lower().split())
        gt = set((gold or "").lower().split())
        if not pt or not gt:
            return 0.0
        inter = len(pt & gt)
        return (2.0 * inter / float(len(pt) + len(gt))) if inter else 0.0

    for traj in trajectories:
        if len(errors) >= max_errors:
            break
        n_steps = len(traj.transitions)
        if n_steps < 2:
            continue
        try:
            belief = _call_with_timeout(model.init_belief, timeout_s=per_call_timeout_s)
        except Exception:
            continue

        prev_next_obs: Optional[str] = None
        for start_idx in range(n_steps):
            if len(errors) >= max_errors:
                break
            step0 = traj.transitions[start_idx]
            try:
                if start_idx == 0 or prev_next_obs != step0.observation:
                    belief = _call_with_timeout(
                        model.correct_belief, belief, step0.observation, timeout_s=per_call_timeout_s
                    )
            except Exception:
                prev_next_obs = None
                continue

            if start_idx % max(1, stride) == 0 and start_idx + 1 < n_steps:
                roll_belief = belief
                action_chain: List[str] = []
                end_idx = min(n_steps, start_idx + horizon)
                for k_idx in range(start_idx, end_idx):
                    st = traj.transitions[k_idx]
                    action_chain.append(st.action)
                    try:
                        roll_belief = _call_with_timeout(
                            model.predict_belief, roll_belief, st.action, timeout_s=per_call_timeout_s
                        )
                        pred_obs = _call_with_timeout(
                            model.readout_observation, roll_belief, st.action, timeout_s=per_call_timeout_s
                        )
                    except Exception as exc:
                        errors.append(
                            {
                                "error_type": "rollout_runtime_error",
                                "horizon_step": len(action_chain),
                                "action": " -> ".join(action_chain),
                                "state": belief_snapshot(belief),
                                "expected": (st.next_observation or "")[:220],
                                "got": str(exc)[:220],
                            }
                        )
                        break
                    if len(action_chain) >= 2:
                        f1 = _quick_f1(str(pred_obs), st.next_observation)
                        if f1 < min_token_f1:
                            errors.append(
                                {
                                    "error_type": "rollout_drift_mismatch",
                                    "horizon_step": len(action_chain),
                                    "action": " -> ".join(action_chain),
                                    "state": belief_snapshot(belief),
                                    "expected": (st.next_observation or "")[:220],
                                    "got": str(pred_obs)[:220],
                                    "rollout_f1": round(f1, 4),
                                }
                            )
                            break

            # Advance teacher-forced belief for next anchor
            try:
                next_prior = _call_with_timeout(
                    model.predict_belief, belief, step0.action, timeout_s=per_call_timeout_s
                )
                belief = _call_with_timeout(
                    model.correct_belief, next_prior, step0.next_observation, timeout_s=per_call_timeout_s
                )
                prev_next_obs = step0.next_observation
            except Exception:
                prev_next_obs = None

    return errors
