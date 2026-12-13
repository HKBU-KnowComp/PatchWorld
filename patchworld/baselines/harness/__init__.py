"""Baseline harness utilities for PatchWorld comparative evaluations.

Provides standalone evaluation harnesses for comparing external world-model
baselines against PatchWorld under identical metrics and data splits:

* :mod:`patchworld.baselines.harness.llm_direct` -- the **LLM-Direct** baseline
  (no world model): predict the next observation from the current observation +
  ``k`` in-context train transitions (``k=3`` by default, matching the paper).
  It runs through the same :func:`patchworld.worldmodel_evaluator.compute_observation_fit`
  path as :mod:`patchworld.cli.benchmark`, so RQ1 Token F1 / BLEU-4 / exact
  match are directly comparable.

* :mod:`patchworld.baselines.harness.run_programmatic` -- a thin programmatic
  RQ1/RQ2 driver for an *external* baseline program file (PoE-World /
  WorldCoder / POMDP-Coder / GGP-CWM / any PatchWorld-generated program),
  evaluated Base vs. ``+Residual`` via :class:`EpisodicResidualWorldModel`.
"""

from __future__ import annotations

from patchworld.baselines.harness.llm_direct import (
    LLMDirectWorldModel,
    build_llm_direct_model,
    clean_prediction,
    evaluate_llm_direct,
    sample_in_context_transitions,
)

__all__ = [
    "LLMDirectWorldModel",
    "build_llm_direct_model",
    "clean_prediction",
    "evaluate_llm_direct",
    "sample_in_context_transitions",
]
