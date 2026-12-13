"""Clean-room, text-only adaptation of POMDP-Coder for comparative evaluation.

Written from the published algorithm description (Curtis et al. 2025,
arXiv:2505.02216) for text-based interactive environments. None of the upstream
repository source code is vendored or redistributed.

Public API
----------
* :class:`~patchworld.baselines.pomdp_text.model.PomdpCoderTextWorldModel`
* :func:`~patchworld.baselines.pomdp_text.induce.induce_pomdp_text_model`
"""

from patchworld.baselines.pomdp_text.model import (  # noqa: F401
    PomdpCoderTextWorldModel,
    parse_maze_observation,
    parse_textcraft_observation,
    render_maze_state,
    render_textcraft_state,
    token_f1,
)
from patchworld.baselines.pomdp_text.induce import (  # noqa: F401
    induce_pomdp_text_model,
    load_program,
)

__all__ = [
    "PomdpCoderTextWorldModel",
    "induce_pomdp_text_model",
    "load_program",
    "parse_maze_observation",
    "parse_textcraft_observation",
    "render_maze_state",
    "render_textcraft_state",
    "token_f1",
]
