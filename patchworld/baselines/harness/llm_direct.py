"""LLM-Direct baseline: text-to-text next-observation prediction.

The paper's **LLM-Direct** baseline carries *no world model*. To predict the
next observation it conditions a large language model on the current observation
and action plus ``k`` in-context transitions sampled from the training split
(``k = 3`` by default, matching the paper: *"LLM-Direct predicts with k=3
in-context transitions"*).

This module exposes the baseline as an ordinary seven-method world model
(:class:`patchworld.worldmodel_base.BaseWorldModel`) so it can be driven by the
*exact* evaluation functions used by :mod:`patchworld.cli.benchmark`:

* :func:`patchworld.worldmodel_evaluator.compute_observation_fit` (RQ1:
  Token F1 / BLEU-4 / exact match), and
* :func:`patchworld.worldmodel_evaluator.compute_autoregressive_rollout_token_f1`
  (RQ2: autoregressive rollout Token F1).

Because the metric code path is shared, LLM-Direct rows are directly comparable
to PatchWorld/PoE/WorldCoder rows produced by ``patchworld-benchmark``.

The only LLM dependency is :class:`patchworld.inducer_llm_client.LLMClient`
(or any object exposing ``generate`` / ``extract_rules``); tests inject an
offline fake.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from patchworld.worldmodel_base import BaseWorldModel
from patchworld.worldmodel_data import Trajectory, Transition
from patchworld.worldmodel_evaluator import (
    compute_autoregressive_rollout_token_f1,
    compute_observation_fit,
)

__all__ = [
    "LLMDirectWorldModel",
    "build_llm_direct_model",
    "clean_prediction",
    "evaluate_llm_direct",
    "sample_in_context_transitions",
]

# Labels a chatty model may prepend to the answer. We keep the text *after* the
# last occurrence of any of these.
_ANSWER_LABELS = (
    "next observation:",
    "next observation :",
    "next_obs:",
    "next obs:",
    "answer:",
    "prediction:",
)

# Line prefixes that are almost certainly commentary rather than the answer.
_COMMENTARY_PREFIXES = (
    "here",
    "the next observation",
    "we can",
    "based on",
    "note:",
    "certainly",
    "sure",
    "example",
    "explanation",
    "reasoning",
    "because",
)


def _truncate(text: str, max_chars: int) -> str:
    text = "" if text is None else str(text)
    if max_chars and len(text) > max_chars:
        return text[:max_chars].rstrip() + " ..."
    return text


def clean_prediction(raw: Any) -> str:
    """Best-effort extraction of the predicted observation from an LLM reply.

    Handles the common failure modes of a chat model: markdown code fences,
    ``Next observation:`` labels, wrapping quotes/backticks, and a leading
    explanatory paragraph before the answer.
    """
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""

    # Drop a single wrapping ```...``` fence (with optional language tag).
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_+-]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text).strip()

    lowered = text.lower()
    for label in _ANSWER_LABELS:
        idx = lowered.rfind(label)
        if idx != -1:
            text = text[idx + len(label):].strip()
            break

    # Strip one layer of matching quotes/backticks.
    if len(text) >= 2 and text[0] in "\"'`" and text[-1] == text[0]:
        text = text[1:-1].strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0]

    for line in lines:
        if not line.lower().startswith(_COMMENTARY_PREFIXES):
            return line
    return lines[0]


def sample_in_context_transitions(
    train_trajs: Sequence[Trajectory],
    k: int = 3,
    seed: int = 42,
) -> List[Transition]:
    """Deterministically sample ``k`` train transitions for the prompt.

    A fixed ``seed`` makes the prompt (and therefore the LLM cache key) stable
    across re-runs. When the train split has fewer transitions than ``k`` we
    return all of them.
    """
    pool: List[Transition] = [
        step for traj in train_trajs for step in traj.transitions
    ]
    k = max(1, int(k))
    if not pool:
        return []
    if len(pool) <= k:
        return list(pool)
    rnd = random.Random(int(seed))
    return rnd.sample(pool, k)


def _format_example(index: int, step: Transition, max_obs_chars: int = 0) -> str:
    return (
        f"Example {index}:\n"
        f"Observation: {_truncate(step.observation, max_obs_chars)}\n"
        f"Action: {step.action}\n"
        f"Next observation: {_truncate(step.next_observation, max_obs_chars)}"
    )


def build_llm_direct_prompt(
    observation: str,
    action: str,
    in_context: Sequence[Transition],
    env_name: str = "",
    max_obs_chars: int = 0,
) -> str:
    """Build the LLM-Direct prediction prompt (public for tests/inspection)."""
    env_label = env_name or "text"
    examples = "\n\n".join(
        _format_example(i + 1, step, max_obs_chars) for i, step in enumerate(in_context)
    )
    header = (
        f'You are predicting the next observation of the "{env_label}" text '
        "environment. Below are in-context transitions; each shows the current "
        "observation, the action taken, and the resulting next observation."
    )
    if not examples:
        examples = "(no in-context examples available)"
    return (
        f"{header}\n\n"
        f"{examples}\n\n"
        "Now predict the next observation for the transition below.\n"
        "Respond with ONLY the next observation text. Do not add explanations, "
        "labels, quotes, or code fences.\n\n"
        f"Observation:\n{_truncate(observation, max_obs_chars)}\n\n"
        f"Action:\n{action}\n\n"
        "Next observation:"
    )


class LLMDirectWorldModel(BaseWorldModel):
    """Seven-method world model whose dynamics is a prompted LLM.

    Belief is a plain dict::

        {
            "observation": "<most recent true/predicted observation text>",
            "predicted":   "<next-observation text produced by predict_belief>",
        }

    ``predict_belief`` calls the LLM once. ``readout_observation`` returns the
    cached prediction. ``correct_belief`` simply records the new observation
    (LLM-Direct has no persistent latent belief), which is exactly what the
    evaluator needs to advance the predict/correct loop and to run the
    autoregressive RQ2 rollout.
    """

    def __init__(
        self,
        llm: Any,
        in_context_transitions: Iterable[Transition] = (),
        *,
        k: int = 3,
        env_name: str = "",
        max_obs_chars: int = 0,
        call_method: str = "generate",
    ) -> None:
        self.llm = llm
        self.env_name = env_name
        self.k = max(1, int(k))
        self.max_obs_chars = max(0, int(max_obs_chars))
        self.call_method = (call_method or "generate").strip().lower()
        self.in_context: List[Transition] = list(in_context_transitions)[: self.k]
        self.predict_calls = 0
        self.last_prompt = ""

    # -- prompting -----------------------------------------------------------
    def build_prompt(self, observation: str, action: str) -> str:
        return build_llm_direct_prompt(
            observation,
            action,
            self.in_context,
            env_name=self.env_name,
            max_obs_chars=self.max_obs_chars,
        )

    def _call_llm(self, prompt: str) -> str:
        self.last_prompt = prompt
        if self.call_method == "extract_rules" and hasattr(self.llm, "extract_rules"):
            return self.llm.extract_rules(prompt)
        return self.llm.generate(prompt)

    def predict_observation(self, observation: str, action: str) -> str:
        """Convenience helper (not part of the 7-method contract)."""
        prompt = self.build_prompt(observation, action)
        return clean_prediction(self._call_llm(prompt))

    # -- seven-method interface ---------------------------------------------
    def parse_observation(self, obs_text: str) -> Dict:
        # LLM-Direct has no structured state/parser. Raising keeps the
        # evaluator honest: state-level metrics are not fabricated.
        raise NotImplementedError("LLM-Direct does not parse structured state.")

    def extract_valid_action_forms(self) -> Dict[str, List[str]]:
        return {}

    def init_belief(self) -> Dict[str, Any]:
        return {"observation": "", "predicted": None}

    def correct_belief(self, belief_prior: Any, obs_text: str) -> Dict[str, Any]:
        text = "" if obs_text is None else str(obs_text)
        return {"observation": text, "predicted": None}

    def predict_belief(self, belief: Any, action: str) -> Dict[str, Any]:
        current = ""
        if isinstance(belief, dict):
            pred_prev = belief.get("predicted")
            current = str(pred_prev if pred_prev is not None else (belief.get("observation", "") or ""))
        prompt = self.build_prompt(current, action)
        raw = self._call_llm(prompt)
        self.predict_calls += 1
        pred_clean = clean_prediction(raw)
        return {
            "observation": pred_clean,
            "predicted": pred_clean,
        }

    def readout_observation(self, belief: Any, action: str = "") -> str:
        if isinstance(belief, dict):
            predicted = belief.get("predicted")
            if predicted is not None:
                return str(predicted)
        return ""


def build_llm_direct_model(
    llm: Any,
    train_trajs: Sequence[Trajectory],
    *,
    env_name: str = "",
    k: int = 3,
    seed: int = 42,
    max_obs_chars: int = 0,
    call_method: str = "generate",
) -> LLMDirectWorldModel:
    """Instantiate an :class:`LLMDirectWorldModel` with sampled in-context data."""
    in_context = sample_in_context_transitions(train_trajs, k=k, seed=seed)
    return LLMDirectWorldModel(
        llm,
        in_context,
        k=k,
        env_name=env_name,
        max_obs_chars=max_obs_chars,
        call_method=call_method,
    )


def _serialize_examples(examples: Sequence[Transition], max_chars: int = 400) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for step in examples:
        out.append(
            {
                "observation": _truncate(step.observation, max_chars),
                "action": str(step.action),
                "next_observation": _truncate(step.next_observation, max_chars),
            }
        )
    return out


def evaluate_llm_direct(
    *,
    llm: Any,
    train_trajs: Sequence[Trajectory],
    eval_trajs: Sequence[Trajectory],
    env_name: str,
    k: int = 3,
    seed: int = 42,
    include_train: bool = False,
    run_rollout: bool = False,
    rollout_horizon: int = 5,
    rollout_steps: Optional[Sequence[int]] = None,
    max_obs_chars: int = 0,
    call_method: str = "generate",
    debug_samples: int = 0,
) -> Dict[str, Any]:
    """Run RQ1 (and optional RQ2) for LLM-Direct on one environment.

    Returns a report dict whose metric blocks are literally the same objects
    ``patchworld-benchmark`` stores under ``simple_state``. Reports the base
    ``observation_fit`` for ``eval`` (and ``train`` when requested), plus an
    optional ``rq2_rollout`` block.
    """
    model = build_llm_direct_model(
        llm,
        train_trajs,
        env_name=env_name,
        k=k,
        seed=seed,
        max_obs_chars=max_obs_chars,
        call_method=call_method,
    )

    report: Dict[str, Any] = {
        "env": env_name,
        "k": k,
        "seed": seed,
        "call_method": call_method,
        "in_context_examples": _serialize_examples(model.in_context),
        "eval": {
            "observation_fit": compute_observation_fit(
                model, list(eval_trajs), env_name=env_name
            )
        },
    }
    if include_train:
        report["train"] = {
            "observation_fit": compute_observation_fit(
                model, list(train_trajs), env_name=env_name
            )
        }
    if run_rollout:
        report["rq2_rollout"] = compute_autoregressive_rollout_token_f1(
            model,
            list(eval_trajs),
            max_horizon=rollout_horizon,
            report_steps=list(rollout_steps) if rollout_steps else [1, 2, 3, 5],
        )
    if debug_samples > 0:
        samples: List[Dict[str, str]] = []
        for traj in eval_trajs:
            for step in traj.transitions:
                samples.append(
                    {
                        "observation": _truncate(step.observation, 300),
                        "action": str(step.action),
                        "predicted": _truncate(
                            model.predict_observation(step.observation, step.action), 300
                        ),
                        "gold": _truncate(step.next_observation, 300),
                    }
                )
                if len(samples) >= debug_samples:
                    break
            if len(samples) >= debug_samples:
                break
        report["debug_samples"] = samples
    report["llm_predict_calls"] = model.predict_calls
    return report
