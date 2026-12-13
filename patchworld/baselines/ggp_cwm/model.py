"""Clean-room text-only adaptation of the GGP-CWM helper decomposition.

Source of truth
---------------
Lehrach et al. 2025, "Code World Models for General Game Playing",
arXiv:2510.04542 / ICLR 2026, https://openreview.net/forum?id=1UoB7IWiku.
The paper releases no public code; `facebookresearch/cwm` is Meta's unrelated
32B "Code World Model" LLM.

What the paper's decomposition contains (Sec. 4.1-4.3, Appendix G)
------------------------------------------------------------------
The synthesized "Code World Model" (CWM) is an OpenSpiel-style Python module::

    def apply_action(state, action) -> State        # transition (+ termination)
    def get_current_player(state) -> int            # -1 chance, -4 terminal
    def get_player_name(player_id) -> str
    def get_rewards(state) -> list[float]           # reward function
    def get_legal_actions(state) -> list[Action]    # legal-action enumeration
    def get_observations(state) -> list[Obs]        # observation function (decoder)
    def resample_history(obs_action_history, player_id) -> list[Action]  # encoder
    def value_function(state, player_id) -> float   # heuristic value (Sec. 4.3)

The inference function (``resample_history``) is the novel part for imperfect
information: it reconstructs a hidden action history from only the observing
player's ``(observation, action)`` history; the CWM then decodes hidden states
and observations (the "regularized autoencoder", Sec. 4.2/4.4).

Adaptation to *text-only* AgentGym (this file)
----------------------------------------------
AgentGym has no pixels/OpenSpiel state, so we add two thin text bridges that the
paper does not have:

    parse_observation(obs_text) -> dict            # text  -> evidence / State
    render_observation(state)   -> str             # State -> text

The paper's belief is a latent (hidden) state/history; here ``GgpCwmTextWorldModel``
carries a latent state dict (plus history) as its belief, exposes the paper's
helper functions, and binds them to the seven-method PatchWorld interface:

    correct_belief        <- inference function (encoder; ``resample_history``)
    readout_observation   <- observation function (decoder; ``get_observations``)
    predict_belief        <- transition function (``apply_action``)
    extract_valid_action_forms <- legal-action enumeration
    init_belief / init_belief_from_observation / parse_observation

Note: this is a decomposition-level reimplementation of a text adaptation,
not the paper's OpenSpiel/(IS)MCTS harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# Functions that an induced reference/LLM module must define.  These mirror the
# paper's CWM API (Sec. 4.1) plus the two text bridges used by this adaptation.
REQUIRED_HELPER_FUNCTIONS: Tuple[str, ...] = (
    "parse_observation",
    "render_observation",
    "apply_action",
    "get_current_player",
    "get_player_name",
    "get_rewards",
    "get_legal_actions",
    "get_observations",
    "resample_history",
    "value_function",
)

# Optional helpers that a module may define.
OPTIONAL_HELPER_FUNCTIONS: Tuple[str, ...] = (
    "initial_state",
    "update_with_observation",
    "action_forms",
)


@dataclass
class GgpCwmHelpers:
    """Bundle of the paper's CWM helper functions + text bridges.

    Every callable is expected to be deterministic and exception-safe; the
    owning :class:`GgpCwmTextWorldModel` additionally guards every call so a
    malformed induced helper can never propagate an exception.
    """

    env: str = ""
    parse_observation: Callable[..., Any] = None
    render_observation: Callable[..., Any] = None
    apply_action: Callable[..., Any] = None
    get_current_player: Callable[..., Any] = None
    get_player_name: Callable[..., Any] = None
    get_rewards: Callable[..., Any] = None
    get_legal_actions: Callable[..., Any] = None
    get_observations: Callable[..., Any] = None
    resample_history: Callable[..., Any] = None
    value_function: Callable[..., Any] = None
    initial_state: Optional[Callable[..., Any]] = None
    update_with_observation: Optional[Callable[..., Any]] = None
    action_forms: Optional[Callable[..., Any]] = None
    source: str = "reference"
    transition_accuracy: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def has_required(self) -> bool:
        return all(
            callable(getattr(self, name, None)) for name in REQUIRED_HELPER_FUNCTIONS
        )


def _missing_helpers(module: types.ModuleType) -> List[str]:
    return [
        name
        for name in REQUIRED_HELPER_FUNCTIONS
        if not callable(getattr(module, name, None))
    ]


def load_helpers_from_source(
    source: str,
    env: str = "",
    *,
    source_label: str = "llm",
    transition_accuracy: float = 0.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[GgpCwmHelpers], str]:
    """Execute an induced CWM module and wrap its helpers.

    Returns ``(helpers, error)``.  ``helpers`` is ``None`` iff the source could
    not be executed or is missing required functions.
    """
    module = types.ModuleType("ggp_cwm_induced")
    module.__dict__["__name__"] = "ggp_cwm_induced"
    try:
        exec(compile(str(source or ""), "<ggp_cwm_induced>", "exec"), module.__dict__)
    except Exception as exc:  # noqa: BLE001 - a bad LLM sample must not crash
        return None, f"exec failed: {exc.__class__.__name__}: {exc}"

    missing = _missing_helpers(module)
    if missing:
        return None, "missing required functions: " + ", ".join(missing)

    helpers = GgpCwmHelpers(
        env=env,
        parse_observation=module.parse_observation,
        render_observation=module.render_observation,
        apply_action=module.apply_action,
        get_current_player=module.get_current_player,
        get_player_name=module.get_player_name,
        get_rewards=module.get_rewards,
        get_legal_actions=module.get_legal_actions,
        get_observations=module.get_observations,
        resample_history=module.resample_history,
        value_function=module.value_function,
        initial_state=getattr(module, "initial_state", None),
        update_with_observation=getattr(module, "update_with_observation", None),
        action_forms=getattr(module, "action_forms", None),
        source=source_label,
        transition_accuracy=float(transition_accuracy),
        metadata=dict(metadata or {}),
    )
    return helpers, ""


class GgpCwmTextWorldModel:
    """Belief = latent state/history; helpers = the paper's CWM decomposition.

    Implements the seven-method PatchWorld interface and **never raises** from
    any public method: malformed observations, helper bugs, and partial helper
    modules all degrade to empty/neutral values.
    """

    # Keys that carry CWM metadata inside the belief dict.  They are prefixed so
    # that canonical parsers (``coerce_maze_state`` etc.) ignore them.
    _META_PREFIX = "_ggp_"

    def __init__(
        self,
        helpers: Optional[GgpCwmHelpers] = None,
        *,
        env_name: str = "",
        player_id: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.helpers = helpers
        self.env_name = (env_name or getattr(helpers, "env", "") or "").strip().lower()
        try:
            self.player_id = int(player_id)
        except Exception:
            self.player_id = 0
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self._init_state: Dict[str, Any] = {}
        if helpers is not None and callable(getattr(helpers, "initial_state", None)):
            init = self._call(helpers.initial_state, default={})
            if isinstance(init, dict):
                self._init_state = dict(init)

    # ------------------------------------------------------------------
    # Exception-safe helper invocation
    # ------------------------------------------------------------------
    @staticmethod
    def _call(fn: Optional[Callable[..., Any]], *args: Any, default: Any = None) -> Any:
        if not callable(fn):
            return default
        try:
            return fn(*args)
        except Exception:  # noqa: BLE001 - induced code may be wrong
            return default

    @classmethod
    def _strip_meta(cls, belief: Any) -> Dict[str, Any]:
        if not isinstance(belief, dict):
            return {}
        return {
            key: value
            for key, value in belief.items()
            if not (isinstance(key, str) and key.startswith(cls._META_PREFIX))
            and key != "hidden_state"
        }

    # ------------------------------------------------------------------
    # Belief construction
    # ------------------------------------------------------------------
    def _reward_for_player(self, rewards: Any) -> float:
        if isinstance(rewards, (list, tuple)) and rewards:
            idx = min(max(self.player_id, 0), len(rewards) - 1)
            try:
                return float(rewards[idx])
            except Exception:
                return 0.0
        if isinstance(rewards, (int, float)):
            return float(rewards)
        return 0.0

    def _new_belief(self, state: Any) -> Dict[str, Any]:
        state = dict(state) if isinstance(state, dict) else {}
        belief: Dict[str, Any] = dict(state)
        current_player = self._call(
            getattr(self.helpers, "get_current_player", None), state, default=0
        )
        try:
            terminal = int(current_player) == -4
        except Exception:
            terminal = False
        rewards = self._call(
            getattr(self.helpers, "get_rewards", None), state, default=[0.0]
        )
        legal = self._call(
            getattr(self.helpers, "get_legal_actions", None), state, default=[]
        )
        value = self._call(
            getattr(self.helpers, "value_function", None), state, self.player_id, default=0.0
        )
        belief[self._META_PREFIX + "terminal"] = bool(terminal)
        belief[self._META_PREFIX + "reward"] = self._reward_for_player(rewards)
        belief[self._META_PREFIX + "value"] = float(value or 0.0)
        belief[self._META_PREFIX + "legal_actions"] = (
            [str(a) for a in legal] if isinstance(legal, (list, tuple)) else []
        )
        # Declared latent signal so PatchWorld's belief diagnostics see a hidden
        # state (the paper's state/history is latent for imperfect information).
        belief["hidden_state"] = {
            key: value for key, value in state.items() if key != "hidden_state"
        }
        return belief

    # ------------------------------------------------------------------
    # Seven-method PatchWorld interface
    # ------------------------------------------------------------------
    def parse_observation(self, obs_text: str) -> Dict[str, Any]:
        parsed = self._call(
            getattr(self.helpers, "parse_observation", None), obs_text, default={}
        )
        return dict(parsed) if isinstance(parsed, dict) else {}

    def extract_valid_action_forms(self) -> Dict[str, List[str]]:
        forms = self._call(getattr(self.helpers, "action_forms", None), default=None)
        if isinstance(forms, dict) and forms:
            return {str(k): [str(a) for a in v] for k, v in forms.items()}
        actions = self._call(
            getattr(self.helpers, "get_legal_actions", None), self._init_state, default=[]
        )
        if not isinstance(actions, (list, tuple)):
            actions = []
        key = self.env_name or "action"
        return {key: [str(action) for action in actions]}

    def init_belief(self) -> Dict[str, Any]:
        return self._new_belief(self._init_state)

    def init_belief_from_observation(self, obs_text: str) -> Dict[str, Any]:
        try:
            return self.correct_belief(self.init_belief(), obs_text)
        except Exception:  # noqa: BLE001
            return self.init_belief()

    def predict_belief(self, belief: Any, action: str) -> Dict[str, Any]:
        try:
            base = dict(belief) if isinstance(belief, dict) else self.init_belief()
            state = self._strip_meta(base)
            new_state = self._call(
                getattr(self.helpers, "apply_action", None), state, action, default=state
            )
            if not isinstance(new_state, dict):
                new_state = state
            new_belief = self._new_belief(new_state)
            new_belief[self._META_PREFIX + "history"] = list(
                base.get(self._META_PREFIX + "history") or []
            )
            new_belief[self._META_PREFIX + "obs_text"] = str(
                base.get(self._META_PREFIX + "obs_text", "") or ""
            )
            new_belief[self._META_PREFIX + "pending_action"] = str(action)
            return new_belief
        except Exception:  # noqa: BLE001
            return belief if isinstance(belief, dict) else self.init_belief()

    def correct_belief(self, belief_prior: Any, obs_text: str) -> Dict[str, Any]:
        try:
            prior = dict(belief_prior) if isinstance(belief_prior, dict) else self.init_belief()
            evidence = self.parse_observation(obs_text)
            prior_state = self._strip_meta(prior)

            updater = getattr(self.helpers, "update_with_observation", None)
            if callable(updater):
                merged = self._call(updater, prior_state, evidence, default=None)
            else:
                merged = None
            if not isinstance(merged, dict):
                merged = dict(prior_state)
                merged.update(evidence)

            # Hidden-history encoder (paper Sec. 4.2): reconstruct the action
            # history from the observed (observation, action) history.
            history = list(prior.get(self._META_PREFIX + "history") or [])
            pending = prior.get(self._META_PREFIX + "pending_action")
            prev_obs = prior.get(self._META_PREFIX + "obs_text", "")
            if pending is not None:
                history.append((prev_obs, pending))
            history.append((str(obs_text or ""), None))
            sampled = self._call(
                getattr(self.helpers, "resample_history", None),
                history,
                self.player_id,
                default=[],
            )
            if not isinstance(sampled, (list, tuple)):
                sampled = []

            belief = self._new_belief(merged)
            belief[self._META_PREFIX + "history"] = history
            belief[self._META_PREFIX + "hidden_history"] = [str(a) for a in sampled]
            belief[self._META_PREFIX + "obs_text"] = str(obs_text or "")
            belief.pop(self._META_PREFIX + "pending_action", None)
            return belief
        except Exception:  # noqa: BLE001
            return belief_prior if isinstance(belief_prior, dict) else self.init_belief()

    def readout_observation(self, belief: Any, action: str = "") -> str:
        try:
            state = self._strip_meta(belief)
            observation = self._call(
                getattr(self.helpers, "get_observations", None), state, default=state
            )
            target = observation if isinstance(observation, dict) else state
            text = self._call(
                getattr(self.helpers, "render_observation", None), target, default=""
            )
            if not text:
                text = self._call(
                    getattr(self.helpers, "render_observation", None), state, default=""
                )
            return str(text or "")
        except Exception:  # noqa: BLE001
            return ""

    # ------------------------------------------------------------------
    # Backward-compatible wrappers / convenience accessors
    # ------------------------------------------------------------------
    def transition(self, belief: Any, action: str) -> Dict[str, Any]:
        return self.predict_belief(belief, action)

    def predict_next(self, state: Any, action: str) -> Dict[str, Any]:
        return self.predict_belief(state, action)

    def predict_observation(self, belief: Any, action: str) -> str:
        return self.readout_observation(self.predict_belief(belief, action), action)

    def value_of(self, belief: Any) -> float:
        if isinstance(belief, dict):
            try:
                return float(belief.get(self._META_PREFIX + "value", 0.0) or 0.0)
            except Exception:
                return 0.0
        return 0.0

    def reward_of(self, belief: Any) -> float:
        if isinstance(belief, dict):
            try:
                return float(belief.get(self._META_PREFIX + "reward", 0.0) or 0.0)
            except Exception:
                return 0.0
        return 0.0

    def is_terminal(self, belief: Any) -> bool:
        return bool(isinstance(belief, dict) and belief.get(self._META_PREFIX + "terminal"))

    def legal_actions(self, belief: Any) -> List[str]:
        if isinstance(belief, dict):
            actions = belief.get(self._META_PREFIX + "legal_actions")
            if isinstance(actions, (list, tuple)):
                return [str(a) for a in actions]
        return []
