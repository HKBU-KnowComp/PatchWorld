"""Clean-room text-only adaptation of the GGP-CWM helper decomposition.

GGP-CWM = Lehrach et al. 2025, "Code World Models for General Game Playing"
(arXiv:2510.04542, ICLR 2026). It has no public code release and is unrelated
to Meta's ``facebookresearch/cwm`` 32B "Code World Model" LLM.

This package reimplements the paper's helper decomposition for the text-only
PatchWorld/AgentGym setting and exposes it through the seven-method interface
used by :class:`patchworld.residual_memory.EpisodicResidualWorldModel`.
"""

from patchworld.baselines.ggp_cwm.induce import (
    induce_ggp_cwm_helpers,
    validate_helpers,
)
from patchworld.baselines.ggp_cwm.model import (
    GgpCwmHelpers,
    GgpCwmTextWorldModel,
    load_helpers_from_source,
)
from patchworld.baselines.ggp_cwm.reference import (
    build_reference_helpers,
    reference_source,
)

__all__ = [
    "GgpCwmHelpers",
    "GgpCwmTextWorldModel",
    "load_helpers_from_source",
    "induce_ggp_cwm_helpers",
    "validate_helpers",
    "build_reference_helpers",
    "reference_source",
]
