"""Unified External Baselines Evaluator (RQ1, RQ2, and Live RQ3 on Exact Locked Instances).

Evaluates 5 external world-model baselines on the exact same 4-way splits, locked task
manifests, and LLM backbone (`deepseek-ai/DeepSeek-V4-Flash-0731`) as PatchWorld v2:
  1. `llm_direct`   : Direct k=3 action-matched in-context LLM world model
  2. `pomdp_coder`  : Clean-room text POMDP Coder (Curtis et al., 2025; particle filter + T/Z repair)
  3. `ggp_cwm`      : Clean-room GGP-CWM (Lehrach et al., 2025; 10-helper OpenSpiel CWM decomposition)
  4. `worldcoder`   : Clean-room WorldCoder (Tang et al., NeurIPS 2024; monolithic step() + first-mismatch debug)
  5. `poe_world`    : Programmatic Product-of-Experts (Piriyakulkij et al., 2025; ref commit e30ae42a; modular experts + fitted log-linear weights)

No hand-coded domain physics fallbacks are used in any induced baseline.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import math
import os
import random
import re
import time
import types
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from patchworld.baselines.ggp_cwm.induce import (
    build_induction_prompt as build_ggp_prompt,
    extract_code_block,
    validate_helpers,
)
from patchworld.baselines.ggp_cwm.model import (
    GgpCwmHelpers,
    GgpCwmTextWorldModel,
    REQUIRED_HELPER_FUNCTIONS,
    load_helpers_from_source,
)
from patchworld.baselines.harness.llm_direct import LLMDirectWorldModel
from patchworld.baselines.pomdp_text.model import (
    PomdpCoderTextWorldModel,
    coerce_distribution,
    coerce_text_distribution,
    token_f1,
)
from patchworld.cli.rq3_agent_eval import (
    _assert_complete_arm,
    _load_manifest_task_indices,
    _paired_comparison,
    _run_arm_episodes,
    _summarize,
    resolve_live_task_selection,
)
from patchworld.config import DEFAULT_SERVER_BASE

_DEFAULT_MAX_STEPS: Dict[str, int] = {
    "alfworld": 30,
    "sciworld": 50,
    "babyai": 25,
    "maze": 25,
    "wordle": 6,
    "textcraft": 20,
    "webshop": 15,
    "babaisai": 35,
    "crafter": 28,
    "balrog_babyai": 30,
}
from patchworld.inducer_llm_client import LLMClient
from patchworld.world_model_agent import WorldModelAgent, _make_env_client
from patchworld.worldmodel_base import BaseWorldModel
from patchworld.worldmodel_data import Trajectory, Transition, load_trajectories
from patchworld.worldmodel_evaluator import (
    compute_autoregressive_rollout_token_f1,
    compute_logged_action_discrimination,
    compute_observation_fit,
    select_transition_cohort,
    write_transition_sidecar,
)


def _load_paths(pattern: str) -> List[Path]:
    matches = sorted(glob(pattern, recursive=True))
    if matches:
        return [Path(p) for p in matches]
    p = Path(pattern)
    return [p] if p.exists() else []


def _hash_paths(paths: Sequence[Path]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in paths:
        try:
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
    return out


def _sample_diverse_steps(trajs: Sequence[Trajectory], max_items: int = 18, seed: int = 42) -> List[Tuple[str, str, str, float, bool]]:
    by_verb: Dict[str, List[Tuple[str, str, str, float, bool]]] = {}
    for t in trajs:
        for s in t.transitions:
            act = str(s.action or "").strip()
            verb = act.split("[")[0].split()[0].lower() if act else "noop"
            by_verb.setdefault(verb, []).append(
                (str(s.observation), act, str(s.next_observation), float(s.reward), bool(s.done))
            )
    rng = random.Random(seed)
    for rows in by_verb.values():
        rng.shuffle(rows)
    out: List[Tuple[str, str, str, float, bool]] = []
    verbs = sorted(by_verb.keys())
    idx = 0
    while len(out) < max_items and verbs:
        progressed = False
        for v in verbs:
            if idx < len(by_verb[v]):
                out.append(by_verb[v][idx])
                progressed = True
                if len(out) >= max_items:
                    break
        if not progressed:
            break
        idx += 1
    return out


def _format_step_examples(rows: Sequence[Tuple[str, str, str, float, bool]], max_chars: int = 380) -> str:
    blocks: List[str] = []
    for i, (obs, act, nobs, rew, done) in enumerate(rows, 1):
        blocks.append(
            f"Example {i}:\n"
            f"  obs      = {obs[:max_chars]!r}\n"
            f"  action   = {act!r}\n"
            f"  next_obs = {nobs[:max_chars]!r}\n"
            f"  reward   = {rew}, done = {done}"
        )
    return "\n\n".join(blocks)


# ===========================================================================
# 1. Universal POMDP Coder (Curtis et al., 2025; particle filter + T/Z repair)
# ===========================================================================
class UniversalPomdpCoderWorldModel(PomdpCoderTextWorldModel):
    """Extends PomdpCoderTextWorldModel with an LLM-induced `parse_func` and zero handcoded physics fallback."""

    def __init__(
        self,
        env: str,
        *,
        parse_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        transition_fn: Optional[Callable[..., Any]] = None,
        observation_fn: Optional[Callable[..., Any]] = None,
        max_particles: int = 12,
        induced_source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            env=env,
            transition_fn=transition_fn,
            observation_fn=observation_fn,
            max_particles=max_particles,
            induced_source=induced_source,
            metadata=metadata,
        )
        self.parse_fn = parse_fn

    def parse_observation(self, obs_text: str) -> Dict[str, Any]:
        text = "" if obs_text is None else str(obs_text)
        if self.parse_fn is not None:
            try:
                parsed = self.parse_fn(text)
                if isinstance(parsed, dict) and parsed:
                    return parsed
            except Exception:
                pass
        return {"raw_text": text}

    def _fallback_render(self, state: Any, action: str = "") -> str:
        # Strict clean-room rule: no domain-hardcoded renderer fallback.
        if isinstance(state, dict):
            return str(state.get("obs_text") or state.get("raw_text") or "")
        return str(state or "")

    def predict_belief(self, belief: Any, action: str) -> List[Dict[str, Any]]:
        self._last_action = str(action or "")
        particles = self._as_particles(belief)
        if not particles:
            return [{"state": {}, "weight": 1.0, "action": self._last_action}]
        expanded: Dict[str, Dict[str, Any]] = {}
        for particle in particles:
            dist: List[Tuple[Any, float]] = []
            if self.transition_fn is not None:
                try:
                    raw = self.transition_fn(copy.deepcopy(particle["state"]), self._last_action)
                    dist = coerce_distribution(raw)
                except Exception:
                    dist = []
            if not dist:
                dist = [(copy.deepcopy(particle["state"]), 1.0)]
            for next_state, prob in dist:
                key = repr(sorted(next_state.items())) if isinstance(next_state, dict) else repr(next_state)
                w = particle["weight"] * max(1e-9, prob)
                if key in expanded:
                    expanded[key]["weight"] += w
                else:
                    expanded[key] = {"state": next_state, "weight": w, "action": self._last_action}
        return self._prune(self._normalize(list(expanded.values())))


def induce_universal_pomdp_coder(
    env: str,
    train_trajs: Sequence[Trajectory],
    val_repair_trajs: Sequence[Trajectory],
    llm: LLMClient,
    *,
    max_repair_rounds: int = 3,
    seed: int = 42,
) -> Tuple[UniversalPomdpCoderWorldModel, str, Dict[str, Any]]:
    rows = _sample_diverse_steps(train_trajs, max_items=16, seed=seed)
    score_pool = list(val_repair_trajs[:20]) if val_repair_trajs else list(train_trajs[:20])

    prompt = (
        f"You are implementing a probabilistic POMDP program (POMDP Coder; Curtis et al., 2025) "
        f"for the text environment '{env}'.\n\n"
        "Write a self-contained Python 3 module defining THREE pure functions:\n"
        "1. `parse_func(obs_text: str) -> dict`: extract structured state variables from raw observation text.\n"
        "2. `transition_func(state: dict, action: str) -> list[tuple[dict, float]]`: return a probability "
        "distribution `[(next_state_dict, prob), ...]` summing to 1.0 (do not mutate `state` in place).\n"
        "3. `observation_func(state: dict, action: str) -> list[tuple[str, float]]`: return a probability "
        "distribution `[(predicted_obs_text, prob), ...]` rendering the observation implied by `state`.\n\n"
        f"Observed transitions from '{env}':\n\n{_format_step_examples(rows)}\n\n"
        "Return ONLY one ```python ... ``` code block using Python stdlib only."
    )

    def _compile(src: str) -> Optional[UniversalPomdpCoderWorldModel]:
        mod = types.ModuleType("pomdp_coder_induced")
        try:
            exec(compile(src, "<pomdp_coder>", "exec"), mod.__dict__)
        except Exception:
            return None
        p_fn = getattr(mod, "parse_func", None)
        t_fn = getattr(mod, "transition_func", None)
        o_fn = getattr(mod, "observation_func", None)
        if not (callable(p_fn) and callable(t_fn) and callable(o_fn)):
            return None
        return UniversalPomdpCoderWorldModel(
            env=env,
            parse_fn=p_fn,
            transition_fn=t_fn,
            observation_fn=o_fn,
            max_particles=12,
            induced_source=src,
        )

    best_model: Optional[UniversalPomdpCoderWorldModel] = None
    best_code = ""
    best_f1 = -1.0
    history: List[Dict[str, Any]] = []

    raw = llm.generate(prompt, temperature=0.2)
    cur_code = extract_code_block(raw)
    for r in range(max_repair_rounds + 1):
        cand = _compile(cur_code)
        if cand is not None:
            f1 = float(compute_observation_fit(cand, score_pool, env_name=env).get("mean_token_f1", 0.0))
            history.append({"round": r, "val_f1": round(f1, 4), "compiled": True})
            if f1 > best_f1:
                best_f1 = f1
                best_model = cand
                best_code = cur_code
            if r == max_repair_rounds or f1 >= 0.96:
                break
            # Collect failing transitions on val_repair (Algorithm 2 repair)
            fails: List[str] = []
            for tr in score_pool:
                b = cand.init_belief()
                for st in tr.transitions:
                    b = cand.correct_belief(b, st.observation)
                    b_next = cand.predict_belief(b, st.action)
                    pred = cand.readout_observation(b_next, st.action)
                    if token_f1(pred, st.next_observation) < 0.75:
                        fails.append(
                            f"obs={st.observation[:240]!r}\naction={st.action!r}\n"
                            f"predicted={pred[:240]!r}\ntrue_next_obs={st.next_observation[:240]!r}"
                        )
                    b = b_next
                    if len(fails) >= 8:
                        break
                if len(fails) >= 8:
                    break
            if not fails:
                break
            rep_prompt = (
                f"Repair the POMDP Coder module for '{env}' so its particle filter (`parse_func`, "
                f"`transition_func`, `observation_func`) accurately covers these failing transitions:\n\n"
                + "\n---\n".join(fails)
                + f"\n\nCurrent code:\n```python\n{best_code}\n```\nReturn ONLY the complete repaired ```python ... ``` block."
            )
            cur_code = extract_code_block(llm.generate(rep_prompt, temperature=0.2))
        else:
            history.append({"round": r, "val_f1": 0.0, "compiled": False})
            if r == max_repair_rounds:
                break
            rep_prompt = (
                f"Your previous POMDP Coder Python module for '{env}' failed to compile or missed "
                f"one of `parse_func`, `transition_func`, `observation_func`.\n"
                f"Previous output:\n```python\n{cur_code}\n```\n"
                "Return ONLY a valid self-contained ```python ... ``` module defining all three functions."
            )
            cur_code = extract_code_block(llm.generate(rep_prompt, temperature=0.2))

    if best_model is None:
        best_model = UniversalPomdpCoderWorldModel(env=env)
    return best_model, best_code, {"val_f1": round(max(0.0, best_f1), 4), "rounds": history}


# ===========================================================================
# 2. Universal GGP-CWM (Lehrach et al., 2025; strict LLM-induced CWM helpers)
# ===========================================================================
def induce_universal_ggp_cwm(
    env: str,
    train_trajs: Sequence[Trajectory],
    val_repair_trajs: Sequence[Trajectory],
    llm: LLMClient,
    *,
    max_retries: int = 2,
) -> Tuple[GgpCwmTextWorldModel, str, Dict[str, Any]]:
    score_pool = list(val_repair_trajs[:20]) if val_repair_trajs else list(train_trajs[:20])
    prompt = build_ggp_prompt(env, train_trajs)
    best_helpers: Optional[GgpCwmHelpers] = None
    best_code = ""
    best_f1 = -1.0
    history: List[Dict[str, Any]] = []

    cur_prompt = prompt
    for attempt in range(max_retries + 1):
        raw = llm.generate(cur_prompt, temperature=0.2)
        src = extract_code_block(raw)
        helpers, err = load_helpers_from_source(src, env=env, source_label="llm")
        if helpers is not None:
            cand = GgpCwmTextWorldModel(helpers, env_name=env)
            f1 = float(compute_observation_fit(cand, score_pool, env_name=env).get("mean_token_f1", 0.0))
            history.append({"attempt": attempt, "compiled": True, "val_f1": round(f1, 4)})
            if f1 > best_f1:
                best_f1 = f1
                best_helpers = helpers
                best_code = src
            if attempt == max_retries or f1 >= 0.90:
                break
            val_diag = validate_helpers(helpers, score_pool, env)
            cur_prompt = (
                f"Improve your GGP-CWM OpenSpiel helper module for '{env}'. "
                f"Current validation token-F1 is {f1:.3f} (sample errors: {val_diag.get('errors', [])[:4]}).\n"
                f"Ensure all 10 required functions ({', '.join(REQUIRED_HELPER_FUNCTIONS)}) work together "
                f"cleanly.\nCurrent code:\n```python\n{src}\n```\nReturn ONLY one ```python ... ``` block."
            )
        else:
            history.append({"attempt": attempt, "compiled": False, "error": err})
            if attempt == max_retries:
                break
            cur_prompt = (
                f"Your GGP-CWM module for '{env}' failed validation with `{err}`.\n"
                f"Ensure all 10 required functions ({', '.join(REQUIRED_HELPER_FUNCTIONS)}) are defined.\n"
                f"Previous code:\n```python\n{src}\n```\nReturn ONLY one valid ```python ... ``` block."
            )

    if best_helpers is None:
        # Safe neutral identity helpers (NOT hand-coded domain physics) so evaluator records honest 0/identity score
        neutral_src = (
            "def parse_observation(t): return {'obs': str(t or '')}\n"
            "def render_observation(s): return str((s or {}).get('obs', ''))\n"
            "def apply_action(s, a): return dict(s or {})\n"
            "def get_current_player(s): return 0\n"
            "def get_player_name(p): return 'agent'\n"
            "def get_rewards(s): return [0.0]\n"
            "def get_legal_actions(s): return []\n"
            "def get_observations(s): return [render_observation(s)]\n"
            "def resample_history(h, p, o): return {'obs': str(o or '')}\n"
            "def value_function(s): return [0.0]\n"
        )
        best_helpers, _ = load_helpers_from_source(neutral_src, env=env, source_label="neutral_compile_fallback")
        best_code = neutral_src

    return (
        GgpCwmTextWorldModel(best_helpers, env_name=env),
        best_code,
        {"val_f1": round(max(0.0, best_f1), 4), "attempts": history, "used_handcoded_physics": False},
    )


# ===========================================================================
# 3. Clean-room WorldCoder (Tang et al., NeurIPS 2024; monolithic step + first-mismatch debug)
# ===========================================================================
class WorldCoderAdaptedModel(BaseWorldModel):
    """Wraps WorldCoder's `WorldModel(reset(obs)->state, step(state, action)->(next_state, obs, reward, done))`."""

    def __init__(self, inner_cls: type) -> None:
        self._cls = inner_cls

    def _inst(self) -> Any:
        try:
            return self._cls()
        except TypeError:
            return object.__new__(self._cls)

    def parse_observation(self, obs_text: str) -> Any:
        try:
            return self._inst().reset(str(obs_text or ""))
        except Exception:
            return {"raw_obs": str(obs_text or "")}

    def init_belief(self) -> Any:
        return {"state": None, "last_obs": "", "reward": 0.0, "done": False}

    def correct_belief(self, belief: Any, obs_text: str) -> Any:
        text = str(obs_text or "")
        inst = self._inst()
        prev_state = belief.get("state") if isinstance(belief, dict) else None
        try:
            if prev_state is not None and hasattr(inst, "update"):
                st = inst.update(copy.deepcopy(prev_state), text)
            else:
                st = inst.reset(text)
        except Exception:
            st = {"raw_obs": text}
        return {"state": st, "last_obs": text, "reward": 0.0, "done": False}

    def predict_belief(self, belief: Any, action: str) -> Any:
        cur = belief.get("state") if isinstance(belief, dict) else belief
        last_obs = belief.get("last_obs", "") if isinstance(belief, dict) else ""
        try:
            out = self._inst().step(copy.deepcopy(cur), str(action or ""))
            if isinstance(out, tuple) and len(out) >= 2:
                ns = out[0]
                pred_obs = str(out[1] or "")
                rew = float(out[2]) if len(out) >= 3 and isinstance(out[2], (int, float)) else 0.0
                done = bool(out[3]) if len(out) >= 4 else False
                return {"state": ns, "last_obs": pred_obs, "reward": rew, "done": done}
        except Exception:
            pass
        return {"state": copy.deepcopy(cur), "last_obs": str(last_obs), "reward": 0.0, "done": False}

    def readout_observation(self, belief: Any, action: str = "") -> str:
        if isinstance(belief, dict):
            return str(belief.get("last_obs") or "")
        return str(belief or "")

    def predict_signals(self, belief: Any, action: str, next_belief: Any = None) -> Dict[str, float]:
        nb = next_belief if isinstance(next_belief, dict) else {}
        r = float(nb.get("reward", 0.0))
        d = 1.0 if nb.get("done") else 0.0
        return {"reward": r, "done": d, "goal_progress": max(0.0, min(1.0, r)), "epistemic_uncertainty": 0.25}


def induce_worldcoder_baseline(
    env: str,
    train_trajs: Sequence[Trajectory],
    val_repair_trajs: Sequence[Trajectory],
    llm: LLMClient,
    *,
    debug_rounds: int = 4,
    seed: int = 42,
) -> Tuple[WorldCoderAdaptedModel, str, Dict[str, Any]]:
    rows = _sample_diverse_steps(train_trajs, max_items=16, seed=seed)
    replay_pool = list(val_repair_trajs[:20]) if val_repair_trajs else list(train_trajs[:20])

    init_prompt = (
        f"You are WorldCoder (Tang et al., NeurIPS 2024): synthesize a single monolithic Python class "
        f"`WorldModel` modeling the transition & reward dynamics of '{env}'.\n\n"
        "Required interface:\n"
        "```python\n"
        "class WorldModel:\n"
        "    def __init__(self) -> None:\n"
        "        '''MUST take zero required arguments.'''\n"
        "        pass\n"
        "    def reset(self, obs_text: str) -> dict:\n"
        "        '''Parse initial/current observation text into a state dict.'''\n"
        "    def update(self, state: dict, obs_text: str) -> dict:\n"
        "        '''Update state dict given a newly observed text.'''\n"
        "    def step(self, state: dict, action: str) -> tuple[dict, str, float, bool]:\n"
        "        '''Return (next_state, predicted_next_obs_text, predicted_reward, done) without mutating state.'''\n"
        "```\n\n"
        f"Observed transitions from '{env}':\n\n{_format_step_examples(rows)}\n\n"
        "Return ONLY one ```python ... ``` code block using Python stdlib only."
    )

    def _compile_wc(src: str) -> Optional[WorldCoderAdaptedModel]:
        mod = types.ModuleType("worldcoder_induced")
        try:
            exec(compile(src, "<worldcoder>", "exec"), mod.__dict__)
        except Exception:
            return None
        cls = getattr(mod, "WorldModel", None)
        if not isinstance(cls, type):
            return None
        cand = WorldCoderAdaptedModel(cls)
        try:
            b0 = cand.correct_belief(cand.init_belief(), "smoke")
            _ = cand.predict_belief(b0, "noop")
        except Exception:
            return None
        return cand

    best_model: Optional[WorldCoderAdaptedModel] = None
    best_code = ""
    best_f1 = -1.0
    history: List[Dict[str, Any]] = []

    cur_code = extract_code_block(llm.generate(init_prompt, temperature=0.2))
    for r in range(debug_rounds + 1):
        cand = _compile_wc(cur_code)
        if cand is not None:
            f1 = float(compute_observation_fit(cand, replay_pool, env_name=env).get("mean_token_f1", 0.0))
            history.append({"round": r, "compiled": True, "val_f1": round(f1, 4)})
            if f1 > best_f1:
                best_f1 = f1
                best_model = cand
                best_code = cur_code
            if r == debug_rounds or f1 >= 0.96:
                break
            # WorldCoder sequential first-mismatch debugging: find first mismatching transition in replay buffer
            mismatch = None
            for tr in replay_pool:
                b = cand.init_belief()
                for st in tr.transitions:
                    b = cand.correct_belief(b, st.observation)
                    bn = cand.predict_belief(b, st.action)
                    pred = cand.readout_observation(bn, st.action)
                    if token_f1(pred, st.next_observation) < 0.70:
                        mismatch = (st.observation, st.action, pred, st.next_observation, st.reward, st.done)
                        break
                    b = bn
                if mismatch is not None:
                    break
            if mismatch is None:
                break
            obs_m, act_m, pred_m, true_m, rew_m, done_m = mismatch
            dbg_prompt = (
                f"Debug and rewrite the monolithic `WorldModel` class for '{env}'.\n"
                f"First failing replay transition:\n"
                f"  obs      = {obs_m[:350]!r}\n"
                f"  action   = {act_m!r}\n"
                f"  your_obs = {pred_m[:350]!r}\n"
                f"  true_obs = {true_m[:350]!r} (reward={rew_m}, done={done_m})\n\n"
                f"Current program:\n```python\n{best_code}\n```\n"
                "Rewrite the full `WorldModel` class fixing this bug without breaking previously working actions. "
                "Return ONLY one ```python ... ``` block."
            )
            cur_code = extract_code_block(llm.generate(dbg_prompt, temperature=0.2))
        else:
            history.append({"round": r, "compiled": False, "val_f1": 0.0})
            if r == debug_rounds:
                break
            dbg_prompt = (
                f"Your `WorldModel` class for '{env}' failed to compile.\n"
                f"Previous code:\n```python\n{cur_code}\n```\n"
                "Return ONLY a valid ```python ... ``` block defining `class WorldModel` with `reset`, `update`, `step`."
            )
            cur_code = extract_code_block(llm.generate(dbg_prompt, temperature=0.2))

    if best_model is None:
        class _FallbackWC:
            def reset(self, obs_text: str) -> dict:
                return {"obs": obs_text}
            def step(self, state: dict, action: str):
                return state, str((state or {}).get("obs", "")), 0.0, False
        best_model = WorldCoderAdaptedModel(_FallbackWC)

    return best_model, best_code, {"val_f1": round(max(0.0, best_f1), 4), "rounds": history}


# ===========================================================================
# 4. Programmatic PoE-World (Piriyakulkij et al., 2025; ref commit e30ae42a)
#    Modular programmatic experts + log-linear weight fitting over val_repair
# ===========================================================================
class PoEWorldAdaptedModel(BaseWorldModel):
    """Combines M programmatic experts `expert_m(state, action)->dict` via fitted log-linear weights `w_m`."""

    def __init__(
        self,
        parse_fn: Callable[[str], Dict[str, Any]],
        render_fn: Callable[[Dict[str, Any], str], str],
        experts: Sequence[Callable[[Dict[str, Any], str], Optional[Dict[str, Any]]]],
        weights: Sequence[float],
    ) -> None:
        self.parse_fn = parse_fn
        self.render_fn = render_fn
        self.experts = list(experts)
        self.weights = list(weights)

    def parse_observation(self, obs_text: str) -> Dict[str, Any]:
        try:
            d = self.parse_fn(str(obs_text or ""))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
        return {"raw_obs": str(obs_text or "")}

    def init_belief(self) -> Dict[str, Any]:
        return {}

    def correct_belief(self, belief: Any, obs_text: str) -> Dict[str, Any]:
        parsed = self.parse_observation(obs_text)
        base = copy.deepcopy(belief) if isinstance(belief, dict) else {}
        # Drop an expert-predicted readout override carried over from the prior step *before*
        # merging fresh parsed evidence, so stale overrides cannot shadow real observations.
        base.pop("obs_override", None)
        base.update(parsed)
        base["_last_obs"] = str(obs_text or "")
        return base

    def predict_belief(self, belief: Any, action: str) -> Dict[str, Any]:
        state = copy.deepcopy(belief) if isinstance(belief, dict) else {}
        act = str(action or "")
        # Product-of-Experts weighted attribute voting across active programmatic experts
        field_votes: Dict[str, List[Tuple[Any, float]]] = {}
        for fn, w in zip(self.experts, self.weights):
            if w <= 1e-6:
                continue
            try:
                delta = fn(copy.deepcopy(state), act)
            except Exception:
                delta = None
            if not isinstance(delta, dict):
                continue
            for k, v in delta.items():
                if v is not None:
                    field_votes.setdefault(k, []).append((v, float(w)))

        nxt = copy.deepcopy(state)
        for k, candidates in field_votes.items():
            score_by_repr: Dict[str, Tuple[float, Any]] = {}
            for val, w in candidates:
                rk = repr(val)
                prev_w, _ = score_by_repr.get(rk, (0.0, val))
                score_by_repr[rk] = (prev_w + w, val)
            best_val = max(score_by_repr.values(), key=lambda item: item[0])[1]
            nxt[k] = best_val
        return nxt

    def readout_observation(self, belief: Any, action: str = "") -> str:
        if isinstance(belief, dict):
            if isinstance(belief.get("obs_override"), str) and belief["obs_override"].strip():
                return belief["obs_override"]
            try:
                out = self.render_fn(copy.deepcopy(belief), str(action or ""))
                if isinstance(out, str) and out.strip():
                    return out
            except Exception:
                pass
            return str(belief.get("_last_obs") or belief.get("raw_obs") or "")
        return str(belief or "")


def induce_poeworld_baseline(
    env: str,
    train_trajs: Sequence[Trajectory],
    val_repair_trajs: Sequence[Trajectory],
    llm: LLMClient,
    *,
    seed: int = 42,
) -> Tuple[PoEWorldAdaptedModel, str, Dict[str, Any]]:
    rows = _sample_diverse_steps(train_trajs, max_items=18, seed=seed)
    fit_pool = list(val_repair_trajs[:20]) if val_repair_trajs else list(train_trajs[:20])

    prompt = (
        f"You are implementing PoE-World (Programmatic Product-of-Experts World Model; Piriyakulkij et al., 2025) "
        f"for the text environment '{env}'.\n\n"
        "Write a single self-contained Python 3 module defining:\n"
        "1. `parse_obs(obs_text: str) -> dict`: parse observation text into structured state fields.\n"
        "2. `render_state(state: dict, action: str) -> str`: render state dict back into predicted observation text.\n"
        "3. `EXPERTS: list[callable]`: a list of 4 to 8 modular programmatic expert functions "
        "`expert_k(state: dict, action: str) -> dict | None`. Each expert handles one specific aspect/verb/mechanic "
        "(e.g., movement, inventory/pickup, containers/doors, crafting/buying, goal/terminal message) and returns "
        "ONLY the dict of state fields (or `'obs_override'`) it predicts will change, or `None` if abstaining.\n\n"
        f"Observed transitions from '{env}':\n\n{_format_step_examples(rows)}\n\n"
        "Return ONLY one ```python ... ``` code block using Python stdlib only."
    )

    def _compile_poe(src: str) -> Optional[Tuple[Callable, Callable, List[Callable]]]:
        mod = types.ModuleType("poeworld_induced")
        try:
            exec(compile(src, "<poeworld>", "exec"), mod.__dict__)
        except Exception:
            return None
        p_fn = getattr(mod, "parse_obs", None)
        r_fn = getattr(mod, "render_state", None)
        exps = getattr(mod, "EXPERTS", None)
        if not isinstance(exps, (list, tuple)):
            exps = [v for k, v in sorted(mod.__dict__.items()) if k.startswith("expert") and callable(v)]
        exps = [fn for fn in exps if callable(fn)]
        if not (callable(p_fn) and callable(r_fn) and exps):
            return None
        return p_fn, r_fn, exps

    raw = llm.generate(prompt, temperature=0.2)
    code = extract_code_block(raw)
    compiled = _compile_poe(code)
    if compiled is None:
        retry_prompt = (
            f"Your PoE-World module for '{env}' failed to compile or missed `parse_obs`, `render_state`, or `EXPERTS`.\n"
            f"Previous code:\n```python\n{code}\n```\n"
            "Return ONLY a valid ```python ... ``` module defining `parse_obs`, `render_state`, and `EXPERTS`."
        )
        code = extract_code_block(llm.generate(retry_prompt, temperature=0.2))
        compiled = _compile_poe(code)

    if compiled is None:
        p_fn = lambda t: {"raw_obs": str(t or "")}
        r_fn = lambda s, a: str((s or {}).get("raw_obs", ""))
        exps = [lambda s, a: None]
        weights = [1.0]
        return PoEWorldAdaptedModel(p_fn, r_fn, exps, weights), code, {"num_experts": 0, "weights": []}

    p_fn, r_fn, exps = compiled
    # Fit log-linear expert weights w_m via exponentiated gradient over fit_pool (PoE weight learning)
    weights = [1.0 for _ in exps]
    sample_steps: List[Tuple[str, str, str]] = []
    for tr in fit_pool:
        for st in tr.transitions:
            sample_steps.append((st.observation, st.action, st.next_observation))
            if len(sample_steps) >= 120:
                break
        if len(sample_steps) >= 120:
            break

    if sample_steps and len(exps) > 1:
        lr = 0.8
        for _epoch in range(6):
            grads = [0.0 for _ in exps]
            active_counts = [0 for _ in exps]
            for obs_t, act_t, nobs_t in sample_steps:
                try:
                    st_d = p_fn(obs_t) if callable(p_fn) else {}
                except Exception:
                    st_d = {}
                if not isinstance(st_d, dict):
                    st_d = {}
                for m_idx, fn in enumerate(exps):
                    try:
                        delta = fn(copy.deepcopy(st_d), act_t)
                    except Exception:
                        delta = None
                    if not isinstance(delta, dict) or not delta:
                        continue
                    cand_s = copy.deepcopy(st_d)
                    cand_s.update(delta)
                    try:
                        pred_o = (
                            str(cand_s["obs_override"])
                            if isinstance(cand_s.get("obs_override"), str)
                            else str(r_fn(cand_s, act_t) or "")
                        )
                    except Exception:
                        pred_o = ""
                    f1_m = token_f1(pred_o, nobs_t)
                    grads[m_idx] += (f1_m - 0.5)
                    active_counts[m_idx] += 1
            for m_idx in range(len(exps)):
                if active_counts[m_idx] > 0:
                    mean_g = grads[m_idx] / active_counts[m_idx]
                    weights[m_idx] = max(0.05, min(10.0, weights[m_idx] * math.exp(lr * mean_g)))

    model = PoEWorldAdaptedModel(p_fn, r_fn, exps, weights)
    val_f1 = float(compute_observation_fit(model, fit_pool, env_name=env).get("mean_token_f1", 0.0))
    return (
        model,
        code,
        {
            "poe_world_ref_commit": "e30ae42ae3c78774c1e52f66dff730c01e8b9016",
            "num_experts": len(exps),
            "fitted_weights": [round(w, 4) for w in weights],
            "val_f1": round(val_f1, 4),
        },
    )


def load_universal_pomdp_coder_from_source(
    env: str, src: str
) -> Tuple[UniversalPomdpCoderWorldModel, Dict[str, Any]]:
    mod = types.ModuleType("pomdp_coder_induced")
    exec(compile(src, "<pomdp_coder>", "exec"), mod.__dict__)
    p_fn = getattr(mod, "parse_func", None)
    t_fn = getattr(mod, "transition_func", None)
    o_fn = getattr(mod, "observation_func", None)
    if not (callable(p_fn) and callable(t_fn) and callable(o_fn)):
        raise ValueError(f"pomdp_coder source for {env} missing parse_func/transition_func/observation_func")
    wm = UniversalPomdpCoderWorldModel(
        env=env,
        parse_fn=p_fn,
        transition_fn=t_fn,
        observation_fn=o_fn,
        max_particles=12,
        induced_source=src,
    )
    return wm, {"reused_existing_model": True}


def load_universal_ggp_cwm_from_source(
    env: str, src: str
) -> Tuple[GgpCwmTextWorldModel, Dict[str, Any]]:
    helpers, err = load_helpers_from_source(src, env=env, source_label="llm_reused")
    if helpers is None:
        raise ValueError(f"ggp_cwm source for {env} failed to load: {err}")
    return GgpCwmTextWorldModel(helpers, env_name=env), {
        "reused_existing_model": True,
        "used_handcoded_physics": False,
    }


def load_worldcoder_from_source(
    env: str, src: str
) -> Tuple[WorldCoderAdaptedModel, Dict[str, Any]]:
    mod = types.ModuleType("worldcoder_induced")
    exec(compile(src, "<worldcoder>", "exec"), mod.__dict__)
    cls = getattr(mod, "WorldModel", None)
    if not isinstance(cls, type):
        raise ValueError(f"worldcoder source for {env} missing class WorldModel")
    return WorldCoderAdaptedModel(cls), {"reused_existing_model": True}


def load_poeworld_from_source(
    env: str,
    src: str,
    train_trajs: Sequence[Trajectory],
    val_repair_trajs: Sequence[Trajectory],
) -> Tuple[PoEWorldAdaptedModel, Dict[str, Any]]:
    mod = types.ModuleType("poeworld_induced")
    exec(compile(src, "<poeworld>", "exec"), mod.__dict__)
    p_fn = getattr(mod, "parse_obs", None)
    r_fn = getattr(mod, "render_state", None)
    exps = getattr(mod, "EXPERTS", None)
    if not isinstance(exps, (list, tuple)):
        exps = [v for k, v in sorted(mod.__dict__.items()) if k.startswith("expert") and callable(v)]
    exps = [fn for fn in exps if callable(fn)]
    if not (callable(p_fn) and callable(r_fn) and exps):
        raise ValueError(f"poe_world source for {env} missing parse_obs/render_state/EXPERTS")
    fit_pool = list(val_repair_trajs[:20]) if val_repair_trajs else list(train_trajs[:20])
    weights = [1.0 for _ in exps]
    sample_steps: List[Tuple[str, str, str]] = []
    for tr in fit_pool:
        for st in tr.transitions:
            sample_steps.append((st.observation, st.action, st.next_observation))
            if len(sample_steps) >= 120:
                break
        if len(sample_steps) >= 120:
            break
    if sample_steps and len(exps) > 1:
        lr = 0.8
        for _epoch in range(6):
            grads = [0.0 for _ in exps]
            active_counts = [0 for _ in exps]
            for obs_t, act_t, nobs_t in sample_steps:
                try:
                    st_d = p_fn(obs_t) if callable(p_fn) else {}
                except Exception:
                    st_d = {}
                if not isinstance(st_d, dict):
                    st_d = {}
                for m_idx, fn in enumerate(exps):
                    try:
                        delta = fn(copy.deepcopy(st_d), act_t)
                    except Exception:
                        delta = None
                    if not isinstance(delta, dict) or not delta:
                        continue
                    cand_s = copy.deepcopy(st_d)
                    cand_s.update(delta)
                    try:
                        pred_o = (
                            str(cand_s["obs_override"])
                            if isinstance(cand_s.get("obs_override"), str)
                            else str(r_fn(cand_s, act_t) or "")
                        )
                    except Exception:
                        pred_o = ""
                    f1_m = token_f1(pred_o, nobs_t)
                    grads[m_idx] += (f1_m - 0.5)
                    active_counts[m_idx] += 1
            for m_idx in range(len(exps)):
                if active_counts[m_idx] > 0:
                    mean_g = grads[m_idx] / active_counts[m_idx]
                    weights[m_idx] = max(0.05, min(10.0, weights[m_idx] * math.exp(lr * mean_g)))
    model = PoEWorldAdaptedModel(p_fn, r_fn, exps, weights)
    return model, {
        "reused_existing_model": True,
        "poe_world_ref_commit": "e30ae42ae3c78774c1e52f66dff730c01e8b9016",
        "num_experts": len(exps),
        "fitted_weights": [round(w, 4) for w in weights],
    }


    # Also safeguard per-method loop in main so one baseline failure never aborts remaining baselines!
def _evaluate_rq12(
    wm: Any,
    train_trajs: List[Trajectory],
    eval_trajs: List[Trajectory],
    env: str,
    *,
    max_eval_trajs: Optional[int] = None,
    cohort: Optional[Dict[str, Any]] = None,
    max_horizon: int = 10,
    report_steps: Optional[List[int]] = None,
    transition_recorder: Optional[List[Dict[str, Any]]] = None,
    decision_train_trajectories: Optional[List[Trajectory]] = None,
) -> Dict[str, Any]:
    # With a frozen cohort every method scores the same transition ids, so the
    # file-order prefix below is only the fallback for cohort-less runs.
    eval_slice = eval_trajs if cohort else (eval_trajs[:max_eval_trajs] if max_eval_trajs else eval_trajs)
    if (
        cohort is not None
        and cohort.get("transition_ids") is None
        and "cohort_sha256" in cohort
        and cohort.get("n_transitions") is not None
    ):
        actual_n = sum(len(t.transitions) for t in eval_slice)
        expected_n = int(cohort["n_transitions"])
        if actual_n != expected_n:
            raise ValueError(
                f"pre-selected cohort expects {expected_n} transitions, "
                f"but eval_slice contains {actual_n}; pass filtered trajectories "
                f"from select_transition_cohort or include transition_ids in cohort."
            )
    obs_fit = compute_observation_fit(
        wm,
        eval_slice,
        env_name=env,
        train_trajectories=train_trajs,
        cohort=cohort,
        transition_recorder=transition_recorder,
    )
    roll = compute_autoregressive_rollout_token_f1(
        wm,
        eval_slice,
        max_horizon=max_horizon,
        report_steps=report_steps or [1, 2, 3, 5, 8, 10],
        cohort=cohort,
    )
    # E6/P3: same train-only candidate sets for every programmatic method. The
    # helper skips LLM-backed models by default, so llm_direct does not pay for
    # k+1 extra readouts.
    decision_fidelity = compute_logged_action_discrimination(
        wm,
        eval_slice,
        train_trajectories=train_trajs if decision_train_trajectories is None else decision_train_trajectories,
        env_name=env,
        cohort=cohort,
    )
    return {
        "observation_fit": obs_fit,
        "rollout_horizon": roll,
        "decision_fidelity": decision_fidelity,
    }


_USAGE_KEYS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")


def _merge_usage(usages: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Sum LLM usage records (calls/tokens), ignoring absent keys."""
    out = {key: 0 for key in _USAGE_KEYS}
    for usage in usages:
        if not isinstance(usage, dict):
            continue
        for key in _USAGE_KEYS:
            out[key] += int(usage.get(key, 0) or 0)
    return out


def predict_llm_direct_live_cost(
    *,
    n_tasks: int,
    max_steps: int,
    candidate_cap: int,
    planning_horizon: int,
    controller_calls_per_step: int = 2,
) -> Dict[str, Any]:
    """Upper-bound live call budget for LLM-Direct's predictor + controller.

    The old live report recorded only the controller ``LLMClient`` usage. Every
    predictor call happens on a per-worker ``LLMDirectWorldModel`` client, so the
    prediction cost was invisible. This budget is derived from the planned task
    count, step cap, candidate cap, and horizon, and is compared with observed
    calls after the run. It is an upper bound, not a guarantee.
    """
    tasks = max(0, int(n_tasks))
    steps = max(0, int(max_steps))
    cap = max(1, int(candidate_cap))
    horizon = max(1, int(planning_horizon))
    controller = tasks * steps * max(0, int(controller_calls_per_step))
    predictor = tasks * steps * cap * horizon
    return {
        "tasks": tasks,
        "max_steps": steps,
        "candidate_cap": cap,
        "planning_horizon": horizon,
        "controller_calls_per_step_upper": max(0, int(controller_calls_per_step)),
        "predicted_controller_calls_upper": controller,
        "predicted_predictor_calls_upper": predictor,
        "predicted_total_calls_upper": controller + predictor,
    }


def _validate_reference_report(
    ref_doc: Dict[str, Any],
    *,
    path: Path,
    env: str,
    model: str,
    task_indices: List[int],
    manifest_sha256: Optional[str],
    planning_horizon: int,
    max_steps: int,
    seed: Optional[int],
) -> None:
    """Refuse to pair against a stale or differently-scoped reference run."""
    errors: List[str] = []
    if str(ref_doc.get("env", "")) != env:
        errors.append(f"env={ref_doc.get('env')!r} != {env!r}")
    ref_ids = ref_doc.get("task_indices")
    if not isinstance(ref_ids, list):
        errors.append("missing task_indices")
    else:
        try:
            ref_ids_int = [int(x) for x in ref_ids]
        except (TypeError, ValueError):
            ref_ids_int = []
            errors.append("non-integer task_indices")
        if ref_ids_int != [int(x) for x in task_indices]:
            errors.append(
                f"task_indices mismatch (ref n={len(ref_ids_int)}, this run n={len(task_indices)})"
            )
    ref_model = ref_doc.get("llm_model")
    if ref_model is not None and str(ref_model) != str(model):
        errors.append(f"llm_model={ref_model!r} != {model!r}")
    prov = ref_doc.get("provenance") or {}
    if manifest_sha256 is not None:
        if str(prov.get("manifest_sha256") or "") != str(manifest_sha256):
            errors.append(
                f"provenance.manifest_sha256={prov.get('manifest_sha256')!r} != {manifest_sha256!r}"
            )
    planner = ref_doc.get("planner_config") or {}
    if planner.get("planning_horizon") is not None:
        if int(planner["planning_horizon"]) != int(planning_horizon):
            errors.append(
                f"planning_horizon={planner['planning_horizon']} != {planning_horizon}"
            )
    if seed is not None and planner.get("seed") is not None:
        if int(planner["seed"]) != int(seed):
            errors.append(f"seed={planner['seed']} != {seed}")
    for arm_key in ("world_model_agent", "react_baseline", "pure_wm_control", "h1_control"):
        sec = ref_doc.get(arm_key)
        if not isinstance(sec, dict):
            continue
        eps = sec.get("episodes") or sec.get("details")
        if not isinstance(eps, list) or not eps:
            continue
        ids = [int(e.get("task_idx", -1)) for e in eps]
        if len(ids) != len(set(ids)):
            errors.append(f"{arm_key} has duplicate task_idx")
        if set(ids) != set(int(x) for x in task_indices):
            errors.append(f"{arm_key} episode ids do not match task_indices")
        bad_caps = [
            int(e.get("task_idx", -1))
            for e in eps
            if e.get("max_steps") is not None and int(e["max_steps"]) != int(max_steps)
        ]
        if bad_caps:
            errors.append(f"{arm_key} max_steps mismatch on {bad_caps[:5]}")
    if errors:
        raise SystemExit(
            f"[ext-baselines] reference RQ3 report {path} is not pairable: " + "; ".join(errors)
        )


def _rq3_entry_reusable(
    entry: Dict[str, Any],
    method: str,
    task_indices: List[int],
    *,
    planning_horizon: int,
    max_steps: int,
) -> Tuple[bool, str]:
    """Only resume a live arm that was produced by this exact protocol.

    An old report can carry a complete-looking ``rq3`` block from the unfair
    LLM-Direct protocol (horizon 1, candidate cap 5) or from before predictor
    usage and env_error reporting existed. Reusing it would silently mix
    protocols, so stale blocks force a rerun.
    """
    sec = entry.get("rq3")
    if not isinstance(sec, dict):
        return False, "missing rq3 block"
    eps = sec.get("episodes")
    if not isinstance(eps, list) or not eps:
        return False, "missing rq3 episodes"
    if int(sec.get("planning_horizon", -1)) != int(planning_horizon):
        return False, (
            f"planning_horizon {sec.get('planning_horizon')} != {planning_horizon}"
        )
    if int(sec.get("max_steps", -1)) != int(max_steps):
        return False, f"max_steps {sec.get('max_steps')} != {max_steps}"
    try:
        _assert_complete_arm(f"resume:{method}", eps, task_indices)
    except SystemExit as exc:
        return False, str(exc)
    if method == "llm_direct":
        if not isinstance(sec.get("llm_usage_breakdown"), dict):
            return False, "missing predictor/controller llm_usage_breakdown"
        if not isinstance(sec.get("cost_prediction"), dict):
            return False, "missing live cost_prediction"
        if not isinstance(sec.get("env_errors"), dict):
            return False, "missing env_error report"
        if not (sec.get("env_errors") or {}).get("summary_valid"):
            return False, "previous arm contained env_error rows"
    return True, ""


def _load_frozen_cohort(
    cohort_file: Path,
    eval_trajs: Sequence[Trajectory],
    eval_paths: Sequence[Path],
    env: str,
) -> Tuple[List[Trajectory], List[Trajectory], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load and prove the declared nested cohort pair, failing closed on drift.

    The LLM-Direct cohort must be a true subset of the shared primary cohort
    (same trajectories, same horizon), not a differently sampled slice. The
    declared SHA/counts must also match what the ids resolve to now, and the
    recorded source-file hashes must match the eval files in this run.
    """
    if not cohort_file.exists():
        raise SystemExit(f"[ext-baselines] --offline_cohort not found: {cohort_file}")
    try:
        doc = json.loads(cohort_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[ext-baselines] cannot parse --offline_cohort {cohort_file}: {exc}")
    if not isinstance(doc, dict):
        raise SystemExit(f"[ext-baselines] --offline_cohort is not a JSON object: {cohort_file}")
    if str(doc.get("env", "")) != env:
        raise SystemExit(
            f"[ext-baselines] --offline_cohort env mismatch: file={doc.get('env')!r} run={env!r}"
        )

    specs = doc.get("cohorts") or {}
    missing = [key for key in ("primary", "llm_direct") if not isinstance(specs.get(key), dict)]
    if missing:
        raise SystemExit(
            f"[ext-baselines] --offline_cohort must declare the frozen nested pair; "
            f"missing {missing} (available: {sorted(specs.keys())})"
        )

    source_files = doc.get("source_files") or []
    recorded_hashes = {
        str(sf.get("sha256")) for sf in source_files if isinstance(sf, dict) and sf.get("sha256")
    }
    current_hashes = set(_hash_paths(list(eval_paths)).values())
    if not recorded_hashes:
        raise SystemExit(
            f"[ext-baselines] --offline_cohort has no source_files sha256; cannot prove "
            f"the locked test source is frozen: {cohort_file}"
        )
    unverified = sorted(recorded_hashes - current_hashes)
    if unverified:
        raise SystemExit(
            f"[ext-baselines] --offline_cohort source hashes do not match this run's eval "
            f"files (missing {unverified[:3]}); rebuild the cohort or point at the right split"
        )

    resolved: Dict[str, Tuple[List[Trajectory], Dict[str, Any]]] = {}
    for key in ("primary", "llm_direct"):
        spec = specs[key]
        ids = spec.get("transition_ids")
        if not isinstance(ids, list) or not ids:
            raise SystemExit(
                f"[ext-baselines] cohort {key!r} must carry an explicit non-empty transition_ids list"
            )
        try:
            trajs, desc = select_transition_cohort(
                eval_trajs,
                transition_ids=ids,
                max_horizon=spec.get("max_horizon"),
                cohort_id=str(spec.get("cohort_id", "")),
                require_all=True,
            )
        except ValueError as exc:
            raise SystemExit(
                f"[ext-baselines] cohort {key!r} does not resolve against this eval split: {exc}"
            )
        declared_sha = spec.get("cohort_sha256")
        if declared_sha and str(declared_sha) != str(desc.get("cohort_sha256")):
            raise SystemExit(
                f"[ext-baselines] cohort {key!r} sha256 drift: declared={declared_sha} "
                f"resolved={desc.get('cohort_sha256')}"
            )
        for field in ("n_transitions", "n_trajectories", "max_horizon"):
            if spec.get(field) is not None and int(spec[field]) != int(desc.get(field, -1)):
                raise SystemExit(
                    f"[ext-baselines] cohort {key!r} {field} drift: declared={spec[field]} "
                    f"resolved={desc.get(field)}"
                )
        resolved[key] = (trajs, desc)

    primary_spec = specs["primary"]
    llm_spec = specs["llm_direct"]
    primary_ids = {str(x) for x in primary_spec.get("transition_ids") or []}
    llm_ids = {str(x) for x in llm_spec.get("transition_ids") or []}
    if not llm_ids <= primary_ids:
        outside = sorted(llm_ids - primary_ids)
        raise SystemExit(
            f"[ext-baselines] llm_direct cohort is not nested in the primary cohort "
            f"({len(outside)} ids outside, e.g. {outside[:3]})"
        )
    primary_h = primary_spec.get("max_horizon")
    llm_h = llm_spec.get("max_horizon")
    if primary_h is None or llm_h is None:
        raise SystemExit(
            "[ext-baselines] both cohorts must declare max_horizon to prove nesting"
        )
    if int(llm_h) > int(primary_h):
        raise SystemExit(
            f"[ext-baselines] llm_direct max_horizon {llm_h} exceeds primary {primary_h}"
        )

    meta = {
        "source": str(cohort_file),
        "source_sha256": hashlib.sha256(cohort_file.read_bytes()).hexdigest(),
        "source_files_verified": True,
        "primary": {
            **resolved["primary"][1],
            "declared_cohort_sha256": primary_spec.get("cohort_sha256"),
            "declared_n_transitions": primary_spec.get("n_transitions"),
        },
        "llm_direct": {
            **resolved["llm_direct"][1],
            "declared_cohort_sha256": llm_spec.get("cohort_sha256"),
            "declared_n_transitions": llm_spec.get("n_transitions"),
        },
        "nesting": {
            "llm_direct_subset_of_primary": True,
            "n_primary_transitions": len(primary_ids),
            "n_llm_direct_transitions": len(llm_ids),
            "primary_max_horizon": int(primary_h),
            "llm_direct_max_horizon": int(llm_h),
        },
    }
    return (
        resolved["primary"][0],
        resolved["llm_direct"][0],
        resolved["primary"][1],
        resolved["llm_direct"][1],
        meta,
    )


def _evaluate_live_rq3(
    method_name: str,
    wm_factory: Callable[[], Any],
    env: str,
    task_indices: List[int],
    *,
    llm_model: str,
    api_base: str,
    env_server_base: str,
    max_steps: int,
    planning_horizon: int,
    workers: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    eff_data_len = max(200, (max(task_indices) + 1) if task_indices else 200)
    arm_llm = LLMClient(model=llm_model, seed=seed)
    # Each worker gets its own predictor LLM client (for LLM-Direct this is the
    # expensive part). Keep a handle to every world model so prediction usage can
    # be aggregated; the previous report only counted the controller's client.
    created_models: List[Any] = []

    def _fresh_wm() -> Any:
        wm = wm_factory()
        created_models.append(wm)
        return wm

    def _build_worker() -> Tuple[str, Any, WorldModelAgent]:
        kind, client = _make_env_client(
            env,
            env_server_base=env_server_base or None,
            data_len=eff_data_len,
            max_steps=max_steps,
        )
        ag = WorldModelAgent(
            env,
            arm_llm,
            _fresh_wm(),
            max_steps=max_steps,
            planning_horizon=planning_horizon,
            method_name=method_name,
        )
        return kind, client, ag

    episodes, runtime_stats, agents, wall_s = _run_arm_episodes(
        f"ext_{method_name}",
        task_indices,
        max_steps=max_steps,
        workers=workers,
        make_worker_bundle=_build_worker,
    )
    _assert_complete_arm(f"ext:{method_name}", episodes, task_indices)

    # Aggregate predictor usage by distinct LLM client; LLM-Direct's per-worker
    # world model holds its own client and was previously invisible in `llm_usage`.
    predictor_clients: Dict[int, Any] = {}
    for wm in created_models:
        predictor_llm = getattr(wm, "llm", None)
        # Never count the controller client twice if a world model happens to
        # share it.
        if (
            predictor_llm is not None
            and predictor_llm is not arm_llm
            and hasattr(predictor_llm, "get_usage")
        ):
            predictor_clients.setdefault(id(predictor_llm), predictor_llm)
    controller_usage = _merge_usage([arm_llm.get_usage()])
    predictor_usage = _merge_usage(
        [client.get_usage() for client in predictor_clients.values()]
    )
    total_usage = _merge_usage([controller_usage, predictor_usage])
    predictor_calls = sum(
        int(getattr(wm, "predict_calls", 0) or 0)
        for wm in created_models
        if getattr(wm, "predict_calls", None) is not None
    )

    summary = _summarize(episodes)
    search_budget = None
    if agents and hasattr(agents[0], "search_budget"):
        search_budget = dict(agents[0].search_budget())
        search_budget["beam_width_used_peak"] = max(
            a.search_budget()["beam_width_used_peak"] for a in agents if hasattr(a, "search_budget")
        )
    candidate_cap = 0
    if agents:
        candidate_cap = int(
            (search_budget or {}).get("candidate_cap")
            or getattr(agents[0], "MAX_CANDIDATES", 0)
            or 0
        )
    cost_prediction = predict_llm_direct_live_cost(
        n_tasks=len(task_indices),
        max_steps=max_steps,
        candidate_cap=candidate_cap or 1,
        planning_horizon=planning_horizon,
    )
    cost_prediction.update(
        {
            "method": method_name,
            "observed_controller_calls": int(controller_usage.get("calls", 0)),
            "observed_predictor_calls": int(predictor_calls),
            "observed_total_calls": int(total_usage.get("calls", 0)),
        }
    )
    env_error_tasks = sorted(int(e.get("task_idx", -1)) for e in episodes if e.get("env_error"))
    scored_with_env_error = sorted(
        int(e.get("task_idx", -1))
        for e in episodes
        if e.get("env_error") and (e.get("success") or float(e.get("total_reward", 0.0) or 0.0) > 0.0)
    )
    return {
        "method": method_name,
        "controller": agents[0].name() if agents else None,
        "world_model": type(agents[0].world_model).__name__ if agents else None,
        "max_steps": int(max_steps),
        "planning_horizon": int(planning_horizon),
        "search_budget": search_budget,
        "summary": summary,
        "success_rate": summary.get("success_rate", 0.0),
        "mean_reward": summary.get("mean_reward", 0.0),
        "mean_progression": summary.get("mean_progression", 0.0),
        "mean_steps": summary.get("mean_steps", 0.0),
        "runtime_stats": runtime_stats,
        "wall_clock_s": wall_s,
        # Backwards-compatible total; the breakdown makes predictor vs controller
        # cost explicit instead of silently reporting only the controller.
        "llm_usage": total_usage,
        "llm_usage_breakdown": {
            "controller": controller_usage,
            "predictor": predictor_usage,
            "total": total_usage,
            "predictor_clients": len(predictor_clients),
        },
        "cost_prediction": cost_prediction,
        "env_errors": {
            "count": len(env_error_tasks),
            "task_indices": env_error_tasks,
            "scored_despite_env_error": scored_with_env_error,
            "summary_valid": len(env_error_tasks) == 0,
        },
        "episodes": episodes,
    }


def _matched_training_indices(report, *, env, train_hashes, repair_hashes, train_size, repair_size):
    prov = report.get("provenance") or {}
    if report.get("env") != env or prov.get("train_sha256") != train_hashes or prov.get("val_repair_sha256") != repair_hashes:
        raise SystemExit("[ext-baselines] induction report training/repair inputs do not match")
    for role, pool_size in (("train", train_size), ("val_repair", repair_size)):
        name = f"selected_{role}_indices"
        ids = prov.get(name)
        if (
            not isinstance(ids, list)
            or (pool_size and not ids)
            or any(type(i) is not int or not 0 <= i < pool_size for i in ids)
            or len(set(ids)) != len(ids)
            or hashlib.sha256(json.dumps(ids).encode()).hexdigest() != prov.get(f"{name}_sha256")
            or len(ids) != report.get(f"{role}_size_used")
        ):
            raise SystemExit(f"[ext-baselines] invalid or missing ordered training indices: {name}")
    return prov["selected_train_indices"], prov["selected_val_repair_indices"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified external baselines on locked splits & tasks.")
    parser.add_argument("--env", required=True)
    parser.add_argument(
        "--methods",
        default="pomdp_coder,ggp_cwm,worldcoder,poe_world,llm_direct",
        help="Comma-separated baselines from: pomdp_coder,ggp_cwm,worldcoder,poe_world,llm_direct",
    )
    parser.add_argument("--train_glob", required=True)
    parser.add_argument("--val_repair_glob", default="")
    parser.add_argument("--induction_report", default="", help="Verify and use PatchWorld's exact ordered train/repair subsets.")
    parser.add_argument("--eval_glob", required=True)
    parser.add_argument("--task_manifest", default="")
    parser.add_argument("--manifest_split", default="locked_test")
    parser.add_argument("--num_live_tasks", type=int, default=20, help="0 = skip live RQ3; >0 = run N locked tasks")
    parser.add_argument("--max_eval_trajs", type=int, default=40)
    parser.add_argument("--llm_direct_max_eval_trajs", type=int, default=15)
    parser.add_argument(
        "--offline_cohort",
        default="",
        help=(
            "Frozen transition cohort from scripts/build_offline_cohort.py. "
            "Every method then scores the same locked-test transitions, and the "
            "--max_eval_trajs / --llm_direct_max_eval_trajs prefixes are ignored."
        ),
    )
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Flash-0731")
    parser.add_argument("--api_base", default="https://api.deepinfra.com/v1/openai")
    parser.add_argument("--env_server_base", default="")
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--planning_horizon", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="LLM sampling seed for induction and live arms (also separates LLM-cache entries).",
    )
    parser.add_argument("--compare_rq3_json", default="", help="Optional PatchWorld/ReAct rq3 json for paired tests")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse_existing_models",
        action="store_true",
        help="Load existing induced <env>_<method>.py files from --output_dir instead of re-inducing via LLM.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"external_baselines_{args.env}.json"
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    train_paths = _load_paths(args.train_glob)
    val_paths = _load_paths(args.val_repair_glob) if args.val_repair_glob else []
    eval_paths = _load_paths(args.eval_glob)
    train_pool = load_trajectories(train_paths)
    repair_pool = load_trajectories(val_paths) if val_paths else []
    decision_train_trajs = train_pool[:250]  # Same train-only distractor pool as benchmark.py.
    train_hashes, repair_hashes = _hash_paths(train_paths), _hash_paths(val_paths)
    training_report_sha = None
    if args.induction_report:
        training_report = Path(args.induction_report).read_bytes()
        training_report_sha = hashlib.sha256(training_report).hexdigest()
        train_ids, repair_ids = _matched_training_indices(
            json.loads(training_report), env=args.env, train_hashes=train_hashes,
            repair_hashes=repair_hashes, train_size=len(train_pool), repair_size=len(repair_pool),
        )
        train_trajs = [train_pool[i] for i in train_ids]
        val_trajs = [repair_pool[i] for i in repair_ids]
    else:
        train_trajs, val_trajs = train_pool[:250], repair_pool[:80]
    eval_trajs = load_trajectories(eval_paths)
    if not train_trajs:
        raise SystemExit(f"[ext-baselines] ERROR: --train_glob {args.train_glob!r} matched 0 trajectories!")
    if not eval_trajs:
        raise SystemExit(f"[ext-baselines] ERROR: --eval_glob {args.eval_glob!r} matched 0 trajectories!")

    task_indices: List[int] = []
    manifest_sha256: Optional[str] = None
    manifest_split_size: Optional[int] = None
    if args.num_live_tasks > 0:
        if not args.task_manifest or not Path(args.task_manifest).exists():
            raise SystemExit(
                f"[ext-baselines] ERROR: live evaluation needs an existing --task_manifest "
                f"(got {args.task_manifest!r}); refusing to fall back to range(n), which can include train tasks."
            )
        mp = Path(args.task_manifest)
        manifest_sha256 = hashlib.sha256(mp.read_bytes()).hexdigest()
        # Shared resolver with patchworld-rq3: rejects duplicates, a mismatched
        # manifest env, BALROG ids outside the release seed domain, and a count
        # larger than the split. No silent prefix slicing.
        selection = resolve_live_task_selection(
            mp,
            args.manifest_split,
            args.num_live_tasks,
            env=args.env,
            require_exact=True,
        )
        task_indices = selection["task_indices"]
        manifest_split_size = selection["manifest_split_size"]
        if len(task_indices) != args.num_live_tasks:
            raise SystemExit(
                f"[ext-baselines] ERROR: resolved {len(task_indices)} task ids, "
                f"need {args.num_live_tasks}."
            )

    srv_base = args.env_server_base or DEFAULT_SERVER_BASE.get(args.env, "")
    max_steps = args.max_steps or _DEFAULT_MAX_STEPS.get(args.env, 30)

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    methods_set = set(methods)
    provenance_now = {
        "train_sha256": train_hashes,
        "val_repair_sha256": repair_hashes,
        "matched_training_report_sha256": training_report_sha,
        "locked_eval_sha256": _hash_paths(eval_paths),
        "manifest_sha256": manifest_sha256,
        "manifest_split": args.manifest_split,
        "manifest_split_size": manifest_split_size,
        "locked_task_indices": task_indices,
        "planning_horizon": args.planning_horizon,
        "max_steps": max_steps,
        "seed": args.seed,
    }

    ref_arms: Dict[str, List[Dict[str, Any]]] = {}
    ref_meta: Optional[Dict[str, Any]] = None
    if args.compare_rq3_json:
        ref_path = Path(args.compare_rq3_json)
        if not ref_path.exists():
            raise SystemExit(f"[ext-baselines] --compare_rq3_json not found: {ref_path}")
        try:
            ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"[ext-baselines] cannot parse --compare_rq3_json {ref_path}: {exc}")
        _validate_reference_report(
            ref_doc,
            path=ref_path,
            env=args.env,
            model=args.model,
            task_indices=task_indices,
            manifest_sha256=manifest_sha256,
            planning_horizon=args.planning_horizon,
            max_steps=max_steps,
            seed=args.seed,
        )
        for arm_key in (
            "world_model_agent",
            "react_baseline",
            "pure_wm_control",
            "h1_control",
        ):
            sec = ref_doc.get(arm_key)
            if isinstance(sec, dict):
                eps = sec.get("episodes") or sec.get("details")
                if isinstance(eps, list):
                    ref_arms[arm_key] = eps
        ref_meta = {
            "path": str(ref_path),
            "sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "task_indices": [int(x) for x in ref_doc.get("task_indices") or []],
            "arms": sorted(ref_arms.keys()),
        }

    # One frozen cohort per env makes the L1/L2/L3 columns comparable across methods:
    # before this, PatchWorld scored a random sample and the baselines a file-order
    # prefix, so the fidelity columns were never measured on the same transitions.
    primary_eval_trajs: List[Trajectory] = eval_trajs
    llm_direct_eval_trajs: List[Trajectory] = eval_trajs
    primary_cohort: Optional[Dict[str, Any]] = None
    llm_direct_cohort: Optional[Dict[str, Any]] = None
    cohort_meta: Optional[Dict[str, Any]] = None
    if args.offline_cohort:
        (
            primary_eval_trajs,
            llm_direct_eval_trajs,
            primary_cohort,
            llm_direct_cohort,
            cohort_meta,
        ) = _load_frozen_cohort(
            Path(args.offline_cohort),
            eval_trajs,
            eval_paths,
            args.env,
        )
    elif "llm_direct" in methods_set:
        raise SystemExit(
            "[ext-baselines] ERROR: --methods llm_direct requires --offline_cohort "
            "with a declared nested llm_direct subset. A separately sampled prefix "
            "cannot be compared against the primary cohort."
        )

    # The offline cohort and reference report must participate in the resume
    # fingerprint: otherwise a changed cohort or stale reference could inherit
    # old episodes and paired tests under the new provenance.
    provenance_now["offline_cohort_sha256"] = (cohort_meta or {}).get("source_sha256")
    provenance_now["reference_rq3_sha256"] = (ref_meta or {}).get("sha256")

    existing: Dict[str, Any] = {}
    preserved_sidecars: Dict[str, Dict[str, Any]] = {}
    if out_json.exists():
        try:
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            lp = loaded.get("provenance") or {}
            same_provenance = (
                loaded.get("env") == args.env
                and loaded.get("model") == args.model
                and all(lp.get(k) == v for k, v in provenance_now.items())
            )
            if same_provenance:
                loaded_baselines = loaded.get("baselines") or {}
                loaded_sidecars = loaded.get("prediction_sidecars") or {}
                for k, v in loaded_baselines.items():
                    # Always preserve sibling methods not requested in this invocation so
                    # staged runs (e.g. programmatic baselines followed by llm_direct)
                    # never clobber each other; only skip requested methods when --resume.
                    if k not in methods_set or args.resume:
                        existing[k] = v
                        if k in loaded_sidecars:
                            preserved_sidecars[k] = loaded_sidecars[k]
            elif args.resume:
                print("[ext-baselines] refusing stale resume: provenance changed, starting fresh")
        except Exception:
            existing = {}
            preserved_sidecars = {}

    results: Dict[str, Any] = dict(existing)
    prediction_sidecars: Dict[str, Dict[str, Any]] = dict(preserved_sidecars)

    for m in methods:
        method_predictions: List[Dict[str, Any]] = []
        reusable = False
        if m in results and results[m].get("rq12"):
            if args.num_live_tasks > 0 and task_indices:
                reusable, why = _rq3_entry_reusable(
                    results[m],
                    m,
                    task_indices,
                    planning_horizon=args.planning_horizon,
                    max_steps=max_steps,
                )
                if not reusable:
                    print(f"[ext-baselines] rerunning {m}: {why}")
            else:
                reusable = True
        if reusable:
            print(f"[ext-baselines] reusing completed {m} on {args.env}")
            continue

        print(f"[ext-baselines] running {m} on env={args.env} ...")
        llm_ind = LLMClient(model=args.model, seed=args.seed)
        t_m0 = time.perf_counter()
        code_src = ""
        meta: Dict[str, Any] = {}

        if m == "pomdp_coder":
            existing_py = out_dir / f"{args.env}_pomdp_coder.py"
            if args.reuse_existing_models and existing_py.exists():
                code_src = existing_py.read_text(encoding="utf-8")
                wm_inst, meta = load_universal_pomdp_coder_from_source(args.env, code_src)
                meta["model_path"] = str(existing_py)
            else:
                wm_inst, code_src, meta = induce_universal_pomdp_coder(args.env, train_trajs, val_trajs, llm_ind)
                if code_src:
                    existing_py.write_text(code_src, encoding="utf-8")
            wm_factory = (
                lambda _e=args.env, _p=wm_inst.parse_fn, _t=wm_inst.transition_fn, _o=wm_inst.observation_fn: UniversalPomdpCoderWorldModel(
                    _e, parse_fn=_p, transition_fn=_t, observation_fn=_o
                )
            )
            rq12 = _evaluate_rq12(
                wm_inst,
                train_trajs,
                primary_eval_trajs,
                args.env,
                max_eval_trajs=args.max_eval_trajs,
                cohort=primary_cohort,
                transition_recorder=method_predictions,
                decision_train_trajectories=decision_train_trajs,
            )
        elif m == "ggp_cwm":
            existing_py = out_dir / f"{args.env}_ggp_cwm.py"
            if args.reuse_existing_models and existing_py.exists():
                code_src = existing_py.read_text(encoding="utf-8")
                wm_inst, meta = load_universal_ggp_cwm_from_source(args.env, code_src)
                meta["model_path"] = str(existing_py)
            else:
                wm_inst, code_src, meta = induce_universal_ggp_cwm(args.env, train_trajs, val_trajs, llm_ind)
                if code_src:
                    existing_py.write_text(code_src, encoding="utf-8")
            wm_factory = lambda _h=wm_inst.helpers, _e=args.env: GgpCwmTextWorldModel(_h, env_name=_e)
            rq12 = _evaluate_rq12(
                wm_inst,
                train_trajs,
                primary_eval_trajs,
                args.env,
                max_eval_trajs=args.max_eval_trajs,
                cohort=primary_cohort,
                transition_recorder=method_predictions,
                decision_train_trajectories=decision_train_trajs,
            )
        elif m == "worldcoder":
            existing_py = out_dir / f"{args.env}_worldcoder.py"
            if args.reuse_existing_models and existing_py.exists():
                code_src = existing_py.read_text(encoding="utf-8")
                wm_inst, meta = load_worldcoder_from_source(args.env, code_src)
                meta["model_path"] = str(existing_py)
            else:
                wm_inst, code_src, meta = induce_worldcoder_baseline(args.env, train_trajs, val_trajs, llm_ind)
                if code_src:
                    existing_py.write_text(code_src, encoding="utf-8")
            wm_factory = lambda _cls=wm_inst._cls: WorldCoderAdaptedModel(_cls)
            rq12 = _evaluate_rq12(
                wm_inst,
                train_trajs,
                primary_eval_trajs,
                args.env,
                max_eval_trajs=args.max_eval_trajs,
                cohort=primary_cohort,
                transition_recorder=method_predictions,
                decision_train_trajectories=decision_train_trajs,
            )
        elif m == "poe_world":
            existing_py = out_dir / f"{args.env}_poeworld.py"
            if args.reuse_existing_models and existing_py.exists():
                code_src = existing_py.read_text(encoding="utf-8")
                wm_inst, meta = load_poeworld_from_source(args.env, code_src, train_trajs, val_trajs)
                meta["model_path"] = str(existing_py)
            else:
                wm_inst, code_src, meta = induce_poeworld_baseline(args.env, train_trajs, val_trajs, llm_ind)
                if code_src:
                    existing_py.write_text(code_src, encoding="utf-8")
            wm_factory = (
                lambda _pf=wm_inst.parse_fn, _rf=wm_inst.render_fn, _ex=wm_inst.experts, _wt=wm_inst.weights: PoEWorldAdaptedModel(_pf, _rf, _ex, _wt)
            )
            rq12 = _evaluate_rq12(
                wm_inst,
                train_trajs,
                primary_eval_trajs,
                args.env,
                max_eval_trajs=args.max_eval_trajs,
                cohort=primary_cohort,
                transition_recorder=method_predictions,
                decision_train_trajectories=decision_train_trajs,
            )
        elif m == "llm_direct":
            raw_ic = _sample_diverse_steps(train_trajs, max_items=3, seed=42)
            ic_steps = [
                Transition(observation=o, action=a, next_observation=no, reward=rw, done=dn)
                for (o, a, no, rw, dn) in raw_ic
            ]
            def _make_llmd(_ic=ic_steps, _env=args.env) -> LLMDirectWorldModel:
                return LLMDirectWorldModel(
                    llm=LLMClient(model=args.model, seed=args.seed),
                    in_context_transitions=_ic,
                    k=3,
                    env_name=_env,
                    max_obs_chars=1800,
                )
            wm_inst = _make_llmd()
            wm_factory = _make_llmd
            # LLM-Direct scores a declared nested subset of the shared cohort (its
            # per-transition LLM cost makes the full cohort unaffordable), never a
            # differently sampled slice.
            if llm_direct_cohort:
                rq12 = _evaluate_rq12(
                    wm_inst,
                    train_trajs,
                    llm_direct_eval_trajs,
                    args.env,
                    cohort=llm_direct_cohort,
                    # Use the cohort's declared horizon instead of silently
                    # scoring direct at 5 while every other method reports 10.
                    max_horizon=int(llm_direct_cohort.get("max_horizon") or 10),
                    report_steps=[1, 2, 3, 5, 8, 10],
                    transition_recorder=method_predictions,
                )
            else:
                llmd_slice = eval_trajs[: args.llm_direct_max_eval_trajs]
                obs_fit = compute_observation_fit(
                    wm_inst,
                    llmd_slice,
                    env_name=args.env,
                    train_trajectories=train_trajs,
                    transition_recorder=method_predictions,
                )
                roll = compute_autoregressive_rollout_token_f1(
                    wm_inst, llmd_slice, max_horizon=5, report_steps=[1, 2, 3, 5]
                )
                rq12 = {"observation_fit": obs_fit, "rollout_horizon": roll}
            meta = {"k_shot": 3, "eval_llm_usage": wm_inst.llm.get_usage()}
        else:
            raise SystemExit(f"Unknown baseline method: {m}")

        induce_wall = round(time.perf_counter() - t_m0, 3)
        entry: Dict[str, Any] = {
            "method": m,
            "induce_wall_clock_s": induce_wall,
            "induce_llm_usage": llm_ind.get_usage(),
            "code_sha256": hashlib.sha256(code_src.encode("utf-8")).hexdigest() if code_src else None,
            "meta": meta,
            "rq12": rq12,
        }

        if args.num_live_tasks > 0 and task_indices:
            # Same horizon and candidate cap for every arm: the earlier special
            # case (horizon 1, MAX_CANDIDATES 5) gave LLM-Direct a different search
            # problem, so its success rate was not comparable.
            rq3_res = _evaluate_live_rq3(
                m,
                wm_factory,
                args.env,
                task_indices,
                llm_model=args.model,
                api_base=args.api_base,
                env_server_base=srv_base,
                max_steps=max_steps,
                planning_horizon=args.planning_horizon,
                workers=args.workers,
                seed=args.seed,
            )
            # Paired comparison against PatchWorld v2, ReAct, and pure-WM control
            # on the identical task id set. Strict comparisons refuse duplicates or
            # partial coverage; env_error rows are excluded and reported.
            paired: Dict[str, Any] = {}
            for ref_name, ref_details in ref_arms.items():
                paired[f"{ref_name}_vs_{m}"] = _paired_comparison(
                    ref_details, rq3_res["episodes"]
                )
            rq3_res["paired_vs_reference"] = paired
            entry["rq3"] = rq3_res
            entry["controller"] = rq3_res.get("controller")
            entry["world_model"] = rq3_res.get("world_model")

        if method_predictions:
            sidecar = write_transition_sidecar(
                out_dir / "predictions" / f"{args.env}_{m}_{run_ts}.jsonl.gz",
                method_predictions,
            )
            prediction_sidecars[m] = sidecar
            entry["prediction_sidecar"] = sidecar

        results[m] = entry
        f1_now = rq12["observation_fit"].get("mean_token_f1", 0.0)
        succ_now = entry.get("rq3", {}).get("success_rate", None)
        print(f"[ext-baselines] DONE {m} on {args.env}: test_F1={f1_now:.4f} live_succ={succ_now}")

        report = {
            "timestamp": datetime.now().isoformat(),
            "env": args.env,
            "model": args.model,
            "val_repair_role": "optimization_replay_split_not_independent_validation",
            "provenance": dict(provenance_now),
            "preflight": {
                "env": args.env,
                "task_indices": task_indices,
                "manifest_split": args.manifest_split,
                "manifest_split_size": manifest_split_size,
                "max_steps": max_steps,
                "planning_horizon": args.planning_horizon,
                "llm_model": args.model,
                "seed": args.seed,
            },
            "reference_rq3": ref_meta,
            "offline_cohort": cohort_meta
            or {
                "source": None,
                "note": "no frozen cohort: offline transitions were a file-order prefix for this run only",
            },
            "prediction_sidecars": prediction_sidecars,
            "baselines": results,
        }
        tmp_json = out_json.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_json, out_json)


if __name__ == "__main__":
    main()
