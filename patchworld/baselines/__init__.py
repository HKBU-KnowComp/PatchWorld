"""Baseline world models and baseline harnesses for PatchWorld comparisons.

Sub-packages:

* :mod:`patchworld.baselines.harness` -- shared baseline harness utilities:
  an LLM-Direct one-step predictor and a programmatic RQ1/RQ2 driver for
  external baseline programs.
* :mod:`patchworld.baselines.pomdp_text` -- clean-room text-only adaptation of
  POMDP-Coder (Curtis et al., 2025).
* :mod:`patchworld.baselines.ggp_cwm` -- clean-room text-only adaptation of the
  GGP-CWM helper decomposition (Lehrach et al., 2025).
"""

from __future__ import annotations

__all__ = ["harness"]
