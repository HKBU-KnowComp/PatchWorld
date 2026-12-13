"""Thin adapter that makes *any* baseline program look like a PatchWorld world model.

Motivation
----------
``patchworld.residual_memory.EpisodicResidualWorldModel`` is a *model-agnostic*
wrapper: it only ever needs the following seven methods from its ``base_model``

    parse_observation(obs_text)                 -> dict
    extract_valid_action_forms()                -> dict
    init_belief()                               -> belief
    init_belief_from_observation(obs_text)      -> belief
    predict_belief(belief, action)              -> belief_prior
    correct_belief(belief_prior, obs_text)      -> belief
    readout_observation(belief, action="")      -> str

The residual memory itself is keyed purely on the normalized
``(observation, action)`` pair (see ``residual_memory._transition_key``); it
never inspects the belief.  Therefore *any* dynamics model that can be
expressed with those seven methods can be wrapped and lifted by the residual,
regardless of architecture (symbolic program, POMDP planner, GGP, LLM, ...).

This module provides :class:`BaselineWorldModelAdapter`, a defensive shim that
turns an arbitrary baseline program into exactly that seven-method interface.

Supported baseline shapes
-------------------------
1. **A program file / source string that defines a duck-typed
   ``*WorldModel`` class.**  The class is instantiated (no-arg constructor).
   This covers generated PatchWorld programs as well as external baseline
   programs that simply expose a class with the right method names.

2. **A module exposing functional entry points** such as
   ``predict_observation(state_or_obs, action)`` or ``step(state, action)``.
   Module-level ``parse_observation`` / ``init_state`` / ``readout_observation``
   (and common aliases) are picked up when present.

Belief representation
---------------------
The adapter deliberately keeps the baseline's own belief/state **opaque**.  Its
belief is a plain dict::

    {
        "last_observation": "<most recent observed text>",
        "state": <whatever the baseline transition returned, or None>,
        # optional, only while a predict step cached an observation:
        "predicted_observation": "<next-observation text>",
    }

The residual wrapper stores its per-belief bookkeeping keyed on ``id(belief)``;
the adapter always returns a *fresh* dict from ``predict_belief`` /
``correct_belief`` so those ids stay stable until the caller advances the
belief.

Exception safety
----------------
Every public method is wrapped internally.  A baseline that raises, returns the
wrong type, or is missing an entry point must never crash the evaluation loop;
the adapter degrades to the identity behaviour (readout returns the current
observation) and keeps going.  This mirrors how the benchmark evaluates
generated programs.

CLI / programmatic use
----------------------
::

    from patchworld.baseline_worldmodel_adapter import BaselineWorldModelAdapter

    adapter, err = BaselineWorldModelAdapter.from_file("baseline.py")
    adapter = BaselineWorldModelAdapter(baseline=my_object)         # object
    adapter = BaselineWorldModelAdapter.from_module(some_module)    # module
    adapter = BaselineWorldModelAdapter.from_source(code_string)    # source
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = [
    "BaselineWorldModelAdapter",
    "INTERFACE_METHODS",
]

#: The canonical seven-method interface required by the residual wrapper.
INTERFACE_METHODS: Tuple[str, ...] = (
    "parse_observation",
    "extract_valid_action_forms",
    "init_belief",
    "init_belief_from_observation",
    "predict_belief",
    "correct_belief",
    "readout_observation",
)

# Belief dict keys.  These are intentionally private-ish to avoid clashing with
# a baseline that happens to use the same names; the adapter always wraps the
# baseline state under ``_STATE_KEY``.
_OBS_KEY = "last_observation"
_STATE_KEY = "state"
_PRED_KEY = "predicted_observation"

# Candidate attribute names, in priority order.
_PARSE_NAMES = ("parse_observation", "parse", "parse_obs")
_ACTION_NAMES = ("extract_valid_action_forms", "valid_action_forms", "action_forms")
_INIT_NAMES = ("init_belief", "init_state", "initial_state", "reset")
_CORRECT_NAMES = ("correct_belief", "update_belief", "observe", "update")
_TRANSITION_NAMES = (
    "predict_belief",
    "predict_state",
    "transition",
    "step",
    "predict_next",
    "next_state",
)
# ``predict_observation`` is intentionally *not* in this list: it is an
# observation model, handled separately below.
_READOUT_NAMES = (
    "readout_observation",
    "render_observation",
    "format_observation",
    "observation",
    "render",
    "to_text",
)
_PREDICT_OBS_NAMES = ("predict_observation",)


def _first_callable(obj: Any, names: Tuple[str, ...]) -> Optional[Callable[..., Any]]:
    """Return the first callable attribute of ``obj`` matching ``names``."""
    for name in names:
        candidate = getattr(obj, name, None)
        if callable(candidate):
            return candidate
    return None


def _try_call(fn: Optional[Callable[..., Any]], *args: Any) -> Tuple[bool, Any]:
    """Call ``fn(*args)`` defensively.

    Returns ``(ok, value)``.  Missing function -> ``(False, None)``; any
    exception -> ``(False, None)``.  A ``TypeError`` caused by an arity
    mismatch is retried with a single argument before giving up.
    """
    if fn is None:
        return False, None
    try:
        return True, fn(*args)
    except TypeError:
        if len(args) > 1:
            try:
                return True, fn(args[0])
            except Exception:
                return False, None
        return False, None
    except Exception:
        return False, None


def _exec_source(source: str, name: str = "baseline_program") -> Tuple[Optional[Any], str]:
    """Execute ``source`` as a module and return ``(module, error)``."""
    try:
        spec = importlib.util.spec_from_loader(name, loader=None)
        if spec is None:  # pragma: no cover - defensive
            return None, "could not create module spec"
        module = importlib.util.module_from_spec(spec)
        exec(compile(source, f"<{name}>", "exec"), module.__dict__)
    except Exception as exc:  # noqa: BLE001 - never let loading crash a run
        return None, f"failed to execute baseline source: {exc}"
    return module, ""


def _resolve_baseline(module: Any) -> Tuple[Optional[Any], str]:
    """Resolve a baseline object from a loaded module.

    Preference order:

    1. A duck-typed ``*WorldModel`` class (instantiate it).
    2. The module itself when it exposes a functional entry point
       (``predict_observation`` / ``step`` / ``predict_belief`` / ...).
    """
    if module is None:
        return None, "no baseline module"

    # 1) duck-typed class ---------------------------------------------------
    class_names = [
        name
        for name in dir(module)
        if name.endswith("WorldModel") and isinstance(getattr(module, name, None), type)
    ]
    # Prefer the most-derived subclass when several are present.
    class_names.sort(
        key=lambda n: len(getattr(getattr(module, n), "__mro__", ())), reverse=True
    )
    for name in class_names:
        cls = getattr(module, name)
        try:
            return cls(), ""
        except TypeError:
            # Constructor requires arguments; try an attribute-less instance.
            try:
                return cls.__new__(cls), ""
            except Exception:
                continue
        except Exception:
            continue

    # 2) functional module --------------------------------------------------
    functional = _TRANSITION_NAMES + _PREDICT_OBS_NAMES + _PARSE_NAMES + _READOUT_NAMES
    if any(callable(getattr(module, n, None)) for n in functional):
        return module, ""

    return None, "no *WorldModel class or functional baseline entry point found"


class BaselineWorldModelAdapter:
    """Adapt an arbitrary baseline program to the seven-method interface.

    Parameters
    ----------
    baseline:
        A pre-built baseline object/module.  When omitted, provide exactly one
        of ``module`` / ``path`` / ``source``.
    module:
        An already-imported Python module object.
    path:
        Path to a ``.py`` program file to execute and adapt.
    source:
        Python source text to execute and adapt.
    env_name:
        Optional environment label, carried for observability only.
    """

    def __init__(
        self,
        baseline: Any = None,
        *,
        module: Any = None,
        path: Optional[str] = None,
        source: Optional[str] = None,
        env_name: str = "",
    ) -> None:
        self.env_name = env_name
        self.load_error = ""
        self.baseline: Any = None
        self.baseline_kind = "unknown"

        if baseline is not None:
            self.baseline = baseline
            self.baseline_kind = "object"
        else:
            resolved_module, err = self._resolve_module(module=module, path=path, source=source)
            if err:
                self.load_error = err
                # Fall back to an identity baseline rather than crashing: the
                # residual wrapper will then operate as residual-only.
                self.baseline = None
                self.baseline_kind = "identity-fallback"
            else:
                resolved, err = _resolve_baseline(resolved_module)
                if err or resolved is None:
                    self.load_error = err or "baseline could not be resolved"
                    self.baseline = None
                    self.baseline_kind = "identity-fallback"
                else:
                    self.baseline = resolved
                    self.baseline_kind = "module" if resolved is resolved_module else "class"

        # Cache the resolved entry points once.  If the baseline is ``None``
        # (load failure) every lookup returns ``None`` and the adapter behaves
        # like the identity model.
        self._parse_fn = _first_callable(self.baseline, _PARSE_NAMES)
        self._action_fn = _first_callable(self.baseline, _ACTION_NAMES)
        self._init_fn = _first_callable(self.baseline, _INIT_NAMES)
        self._correct_fn = _first_callable(self.baseline, _CORRECT_NAMES)
        self._transition_fn = _first_callable(self.baseline, _TRANSITION_NAMES)
        self._readout_fn = _first_callable(self.baseline, _READOUT_NAMES)
        self._predict_obs_fn = _first_callable(self.baseline, _PREDICT_OBS_NAMES)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_module(
        *,
        module: Any,
        path: Optional[str],
        source: Optional[str],
    ) -> Tuple[Optional[Any], str]:
        if module is not None:
            return module, ""
        if source is not None:
            return _exec_source(source)
        if path is not None:
            p = Path(path)
            try:
                text = p.read_text(encoding="utf-8")
            except OSError as exc:
                return None, f"could not read baseline program {p}: {exc}"
            return _exec_source(text, name=p.stem or "baseline_program")
        return None, "no baseline specified (need baseline/module/path/source)"

    @classmethod
    def from_file(cls, path: str, *, env_name: str = "") -> "BaselineWorldModelAdapter":
        """Build an adapter from a ``.py`` program file."""
        return cls(path=path, env_name=env_name)

    @classmethod
    def from_module(cls, module: Any, *, env_name: str = "") -> "BaselineWorldModelAdapter":
        """Build an adapter from an imported module object."""
        return cls(module=module, env_name=env_name)

    @classmethod
    def from_source(cls, source: str, *, env_name: str = "") -> "BaselineWorldModelAdapter":
        """Build an adapter from Python source text."""
        return cls(source=source, env_name=env_name)

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    @property
    def available_entry_points(self) -> Dict[str, str]:
        """Map canonical role -> resolved baseline attribute name."""
        roles = {
            "parse": self._parse_fn,
            "action_forms": self._action_fn,
            "init": self._init_fn,
            "correct": self._correct_fn,
            "transition": self._transition_fn,
            "readout": self._readout_fn,
            "predict_observation": self._predict_obs_fn,
        }
        out: Dict[str, str] = {}
        for role, fn in roles.items():
            if fn is None:
                continue
            out[role] = getattr(fn, "__name__", role)
        return out

    # ------------------------------------------------------------------
    # seven-method interface (each method is exception-safe)
    # ------------------------------------------------------------------
    def parse_observation(self, obs_text: str) -> Dict[str, Any]:
        """Parse observation text; falls back to ``{"observation": text}``."""
        text = "" if obs_text is None else str(obs_text)
        if self._parse_fn is not None:
            try:
                parsed = self._parse_fn(text)
                if isinstance(parsed, dict):
                    return parsed
                if parsed is not None:
                    return {"parsed": parsed}
            except Exception:
                pass
        return {"observation": text}

    def extract_valid_action_forms(self) -> Dict[str, Any]:
        """Return baseline action templates; ``{}`` when unavailable."""
        if self._action_fn is not None:
            try:
                forms = self._action_fn()
                if isinstance(forms, dict):
                    return forms
            except Exception:
                pass
        return {}

    def init_belief(self) -> Dict[str, Any]:
        """Empty belief carrying an (opaque) baseline initial state."""
        state: Any = None
        if self._init_fn is not None:
            _, raw = _try_call(self._init_fn)
            if raw is not None:
                # ``reset()``-style entry points may return ``(obs, info)``.
                if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
                    raw = raw[0]
                state = raw
        return {_OBS_KEY: "", _STATE_KEY: state}

    def init_belief_from_observation(self, obs_text: str) -> Dict[str, Any]:
        """Initialise from the first observation (init + correct)."""
        try:
            return self.correct_belief(self.init_belief(), obs_text)
        except Exception:  # pragma: no cover - correct_belief is defensive
            return {_OBS_KEY: "" if obs_text is None else str(obs_text), _STATE_KEY: None}

    def predict_belief(self, belief: Any, action: str) -> Dict[str, Any]:
        """Prior belief after ``action`` (no observation correction).

        If the baseline exposes a state transition (``predict_belief`` /
        ``step`` / ``transition`` / ...) it advances the opaque state.  If it
        only exposes an observation model (``predict_observation``), the
        predicted observation is cached and used by ``readout_observation``.
        """
        base = belief if isinstance(belief, dict) else {}
        nxt: Dict[str, Any] = dict(base)
        nxt.pop(_PRED_KEY, None)
        obs = base.get(_OBS_KEY, "")
        state = base.get(_STATE_KEY)

        if self._transition_fn is not None:
            arg = state if state is not None else obs
            ok, new_state = _try_call(self._transition_fn, arg, action)
            if ok and new_state is not None:
                nxt[_STATE_KEY] = new_state
            return nxt

        if self._predict_obs_fn is not None:
            ok, predicted = _try_call(self._predict_obs_fn, obs, action)
            if ok and predicted is not None:
                predicted_text = str(predicted)
                nxt[_PRED_KEY] = predicted_text
                nxt[_STATE_KEY] = predicted_text
            return nxt

        return nxt

    def correct_belief(self, belief_prior: Any, obs_text: str) -> Dict[str, Any]:
        """Record the new observation and, when possible, update baseline state."""
        base = belief_prior if isinstance(belief_prior, dict) else {}
        nxt: Dict[str, Any] = dict(base)
        text = "" if obs_text is None else str(obs_text)
        nxt[_OBS_KEY] = text
        nxt.pop(_PRED_KEY, None)
        if self._correct_fn is not None:
            state = base.get(_STATE_KEY)
            arg = state if state is not None else text
            ok, new_state = _try_call(self._correct_fn, arg, text)
            if ok and new_state is not None:
                nxt[_STATE_KEY] = new_state
        return nxt

    def readout_observation(self, belief: Any, action: str = "") -> str:
        """Render the next-observation text implied by the belief.

        Degrades to returning the most recent observed text (identity
        readout), which is exactly what the residual-only ablation needs.
        """
        base = belief if isinstance(belief, dict) else {}
        cached = base.get(_PRED_KEY)
        if cached is not None:
            return str(cached)

        if self._readout_fn is not None:
            state = base.get(_STATE_KEY)
            obs = base.get(_OBS_KEY, "")
            arg = state if state is not None else obs
            ok, out = _try_call(self._readout_fn, arg, action)
            if ok and out is not None and str(out).strip():
                return str(out)

        return str(base.get(_OBS_KEY, "") or "")

    # ------------------------------------------------------------------
    # convenience wrappers (not part of the 7-method contract)
    # ------------------------------------------------------------------
    def predict_observation(self, belief: Any, action: str) -> str:
        try:
            return self.readout_observation(self.predict_belief(belief, action), action)
        except Exception:  # pragma: no cover - both callees are defensive
            return ""

    def transition(self, belief: Any, action: str) -> Any:
        return self.predict_belief(belief, action)

    def predict_next(self, belief: Any, action: str) -> Any:
        return self.predict_belief(belief, action)
