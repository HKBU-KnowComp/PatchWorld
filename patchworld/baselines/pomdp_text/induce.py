"""Minimal LLM-driven inductor for :class:`PomdpCoderTextWorldModel`.

This is the text-only, "lite" reimplementation of POMDP Coder's learning loop
(Curtis et al., 2025, Algorithm 2).  It is intentionally small and honest:

1. **Propose** (1 LLM call).  Given a compact specification of the state
   schema, the action space and a handful of parsed example transitions, the
   LLM writes a short probabilistic program with ``transition_func`` and
   ``observation_func`` (plus an optional ``initial_func``).
2. **Evaluate.**  The candidate is loaded defensively and scored by empirical
   coverage (mean token-F1 of the predicted next observation), exactly the
   metric the PatchWorld RQ1 harness reports.
3. **Repair** (<= ``max_iterations`` extra LLM calls).  If coverage is below
   ``target_coverage``, the failing transitions are shown back to the LLM and
   a corrected program is requested.  The best-scoring candidate wins.

The full algorithm maintains a Thompson-sampled tree of candidates with Beta
posteriors and a training/test split; here we keep a linear beam of the best
programs.  It is a faithful-but-lite reimplementation, not a reproduction of
the original (unlicensed) codebase.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from patchworld.baselines.pomdp_text.model import (
    PomdpCoderTextWorldModel,
    _norm,
    render_maze_state,
    render_textcraft_state,
    token_f1,
)
from patchworld.worldmodel_data import Trajectory, Transition
from patchworld.worldmodel_evaluator import compute_observation_fit

__all__ = ["induce_pomdp_text_model", "load_program"]


# ---------------------------------------------------------------------------
# exec sandbox
# ---------------------------------------------------------------------------
def _safe_builtins() -> Dict[str, Any]:
    import builtins

    allowed = (
        "abs all any bool callable chr dict divmod enumerate filter float format "
        "frozenset getattr hasattr hash id int isinstance issubclass iter len list "
        "map max min next object ord pow range repr reversed round set slice sorted "
        "str sum tuple type vars zip"
    ).split()
    namespace: Dict[str, Any] = {name: getattr(builtins, name) for name in allowed}
    for exc_name in (
        "Exception",
        "ValueError",
        "KeyError",
        "IndexError",
        "TypeError",
        "ZeroDivisionError",
        "RuntimeError",
        "AttributeError",
        "NameError",
    ):
        namespace[exc_name] = getattr(builtins, exc_name)
    namespace["True"] = True
    namespace["False"] = False
    namespace["None"] = None

    real_import = builtins.__import__
    allowed_modules = {
        "re",
        "math",
        "random",
        "copy",
        "json",
        "itertools",
        "collections",
        "functools",
        "string",
        "typing",
    }

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        root = str(name).split(".")[0]
        if root not in allowed_modules:
            raise ImportError(f"import of '{name}' is not allowed in induced programs")
        return real_import(name, *args, **kwargs)

    namespace["__import__"] = _guarded_import
    return namespace


def _extract_code(text: str) -> str:
    """Return the first fenced code block, or the raw text."""
    if not text:
        return ""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def load_program(source: str) -> Tuple[Dict[str, Callable[..., Any]], str]:
    """Defensively exec an LLM program; return ``(functions, error)``."""
    functions: Dict[str, Callable[..., Any]] = {}
    code = _extract_code(source)
    if not code.strip():
        return functions, "empty program"
    namespace: Dict[str, Any] = {"__builtins__": _safe_builtins()}
    namespace.update(
        {
            "re": __import__("re"),
            "math": __import__("math"),
            "random": __import__("random"),
            "copy": __import__("copy"),
            "json": __import__("json"),
            "itertools": __import__("itertools"),
            "collections": __import__("collections"),
        }
    )
    try:
        exec(compile(code, "<pomdp_text_induced>", "exec"), namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return functions, f"exec failed: {exc.__class__.__name__}: {exc}"

    alias = {
        "transition_func": ("transition_func", "transition_model", "transition", "next_state"),
        "observation_func": ("observation_func", "observation_model", "observation", "render_observation"),
        "initial_func": ("initial_func", "initial_state_func", "initial_state", "init_state"),
    }
    for role, names in alias.items():
        for name in names:
            candidate = namespace.get(name)
            if callable(candidate):
                functions[role] = candidate
                break
    if "transition_func" not in functions and "observation_func" not in functions:
        return functions, "no transition_func/observation_func defined"
    return functions, ""


# ---------------------------------------------------------------------------
# prompt construction
# ---------------------------------------------------------------------------
_MAZE_SCHEMA = """\
State dict (maze):
  agent_x: int, agent_y: int          # current cell, 0-indexed
  goal_x:  int, goal_y:  int          # goal cell
  local_walls: list[str]              # subset of ["up","down","left","right"]
  status: str                         # "" while running, "success" at the goal
Action strings: "move up", "move down", "move left", "move right".
Conventions, verified from the data:
  move right -> agent_y + 1; move down -> agent_x + 1;
  move up    -> agent_x - 1; move left -> agent_y - 1.
A move into a direction listed in local_walls leaves the position unchanged.
When the agent reaches the goal the environment returns exactly "Success".
local_walls for the NEXT cell is unknown; copying the current local_walls is
the best available estimate.
Rendering rules (observation_func should reproduce these exactly):
  running: "The goal is at position {goal_x}, {goal_y}. Your current position
  is at position {agent_x}, {agent_y}." followed, when local_walls is not empty,
  by " There is a wall above you." (single) or " There are walls above you,
  below you." (multiple). Use the phrases "above you", "below you", "to your
  left", "to your right", emitted in the order up, down, left, right.
  success: "Success"."""

_TEXTCRAFT_SCHEMA = """\
State dict (textcraft):
  inventory: dict[str,int]            # lowercase item -> count
  goal_item: str                      # lowercase item to craft (may be "")
  last_action_outcome: str            # "", "got", "crafted", "not_enough_items",
                                      # "not_found", "invalid_recipe", "inventory"
  last_item: str, last_quantity: int  # populated by the previous action
Action strings look like "get 8 terracotta", "craft 8 green terracotta using 8
terracotta, 1 green dye", "inventory".
Rendering rules:
  outcome "got" -> "Got {last_quantity} {last_item}"
  outcome "crafted" -> "Crafted {last_quantity} minecraft:{last_item}"
  outcome "inventory" -> "Inventory: " + " ".join("[item] (count)") sorted by
    item, or "Inventory: You are not carrying anything." when empty.
  outcome "not_enough_items" -> "Could not find enough items to craft minecraft:{last_item}\""""

_INTERFACE = """\
Define exactly these Python functions:

```python
def transition_func(state, action):
    # state is a dict as described above; action is a string.
    # Return a list of (next_state_dict, probability) pairs, e.g.
    #   [(next_state, 1.0)]
    # Probabilities must be non-negative.

def observation_func(state, action):
    # Return a list of (observation_text, probability) pairs, or a single str.

def initial_func():
    # Optional. Return a list of (state_dict, probability) pairs.
```

Rules:
- Pure Python; only the standard library (re, math, random, copy, json).
- Do NOT read files, call the network, or import anything else.
- Copy incoming state dicts before mutating; return new dicts.
- Be deterministic for deterministic environments.
- The function will be executed as-is, so it must not raise for any valid state.
"""


def _parse_state(env: str, obs_text: str) -> Dict[str, Any]:
    try:
        if env == "maze":
            from patchworld.baselines.pomdp_text.model import parse_maze_observation

            parsed = parse_maze_observation(obs_text)
            if parsed is not None:
                parsed.pop("raw_text", None)
                parsed.pop("obs_text", None)
                return parsed
        elif env == "textcraft":
            from patchworld.baselines.pomdp_text.model import parse_textcraft_observation

            parsed = parse_textcraft_observation(obs_text)
            parsed.pop("crafting_recipes", None)
            parsed.pop("last_message", None)
            return parsed
    except Exception:
        pass
    return {"raw_text": obs_text}


def _render(env: str, state: Dict[str, Any]) -> str:
    try:
        if env == "textcraft":
            return render_textcraft_state(state)
        return render_maze_state(state)
    except Exception:
        return str(state.get("raw_text", "") if isinstance(state, dict) else "")


def _few_shot_examples(
    env: str,
    train_trajs: Sequence[Trajectory],
    max_examples: int,
    seed: int,
) -> List[Tuple[Dict[str, Any], str, Dict[str, Any]]]:
    import random

    rows: List[Tuple[Dict[str, Any], str, Dict[str, Any]]] = []
    rnd = random.Random(seed)
    steps: List[Tuple[str, str, str]] = []
    for traj in train_trajs:
        for step in traj.transitions:
            steps.append((step.observation, step.action, step.next_observation))
    rnd.shuffle(steps)
    for obs, action, next_obs in steps:
        state = _parse_state(env, obs)
        next_state = _parse_state(env, next_obs)
        if env == "maze" and not _is_maze_state(next_state):
            continue
        if env == "maze" and not _is_maze_state(state):
            continue
        rows.append((state, action, next_state))
        if len(rows) >= max_examples:
            break
    return rows


def _is_maze_state(state: Dict[str, Any]) -> bool:
    return isinstance(state, dict) and state.get("agent_x") is not None and state.get("goal_x") is not None


def _format_examples(rows: Sequence[Tuple[Dict[str, Any], str, Dict[str, Any]]]) -> str:
    lines = []
    for state, action, next_state in rows:
        lines.append(f"state = {state}")
        lines.append(f"action = {action!r}")
        lines.append(f"next_state = {next_state}")
        lines.append("")
    return "\n".join(lines)


def _build_prompt(
    env: str,
    rows: Sequence[Tuple[Dict[str, Any], str, Dict[str, Any]]],
) -> str:
    schema = _TEXTCRAFT_SCHEMA if env == "textcraft" else _MAZE_SCHEMA
    return (
        f"You are writing a probabilistic POMDP model for a text environment "
        f"called '{env}'.\n\n"
        f"{schema}\n\n"
        f"Here are example observed transitions (state, action, next_state):\n\n"
        f"{_format_examples(rows)}\n"
        f"{_INTERFACE}\n"
        f"Return ONLY the Python code block."
    )


def _build_repair_prompt(
    env: str,
    source: str,
    failures: Sequence[Tuple[Dict[str, Any], str, str, str]],
) -> str:
    lines = []
    for state, action, predicted, actual in failures:
        lines.append(f"state = {state}")
        lines.append(f"action = {action!r}")
        lines.append(f"model predicted: {predicted!r}")
        lines.append(f"true next observation: {actual!r}")
        lines.append("")
    return (
        f"The following POMDP program for '{env}' does not predict the observed "
        f"next observations. Repair it so the listed transitions are covered.\n\n"
        f"Current program:\n```python\n{source}\n```\n\n"
        f"Failing transitions:\n\n{''.join(lines)}\n"
        f"{_INTERFACE}\n"
        f"Return ONLY the corrected Python code block."
    )


# ---------------------------------------------------------------------------
# coverage / scoring
# ---------------------------------------------------------------------------
def _single_step_trajs(
    train_trajs: Sequence[Trajectory],
    max_examples: int,
    seed: int,
) -> List[Trajectory]:
    import random

    steps: List[Transition] = []
    template: Optional[Trajectory] = None
    for traj in train_trajs:
        if template is None and traj.transitions:
            template = traj
        steps.extend(traj.transitions)
    if not steps:
        return []
    rnd = random.Random(seed + 1)
    rnd.shuffle(steps)
    steps = steps[:max_examples]
    env = template.env if template is not None else ""
    return [
        Trajectory(
            transitions=[step],
            env=env,
            item_id="score",
            task_idx=-1,
            rollout_index=0,
            split="train",
            success=False,
            total_reward=0.0,
        )
        for step in steps
    ]


def _score(model: PomdpCoderTextWorldModel, trajs: Sequence[Trajectory], env: str) -> float:
    if not trajs:
        return 0.0
    try:
        return float(compute_observation_fit(model, list(trajs), env_name=env).get("mean_token_f1", 0.0))
    except Exception:
        return 0.0


def _collect_failures(
    model: PomdpCoderTextWorldModel,
    trajs: Sequence[Trajectory],
    *,
    threshold: float,
    max_failures: int,
) -> List[Tuple[Dict[str, Any], str, str, str]]:
    failures: List[Tuple[Dict[str, Any], str, str, str]] = []
    for traj in trajs:
        for step in traj.transitions:
            try:
                belief = model.init_belief_from_observation(step.observation)
                prior = model.predict_belief(belief, step.action)
                predicted = model.readout_observation(prior, step.action)
            except Exception:
                predicted = ""
            if token_f1(predicted, step.next_observation) >= threshold:
                continue
            state = model.parse_observation(step.observation)
            if isinstance(state, dict):
                state = {k: v for k, v in state.items() if k not in {"raw_text", "obs_text"}}
            failures.append((state, step.action, predicted, step.next_observation))
            if len(failures) >= max_failures:
                return failures
    return failures


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def _collect_action_forms(train_trajs: Sequence[Trajectory]) -> Dict[str, List[str]]:
    seen: List[str] = []
    for traj in train_trajs:
        for step in traj.transitions:
            action = str(step.action or "").strip()
            if action and action not in seen:
                seen.append(action)
    if not seen:
        return {}
    # Group concrete strings back into verb templates (first token).
    groups: Dict[str, List[str]] = {}
    for action in seen:
        verb = action.split(" ", 1)[0]
        groups.setdefault(verb, [])
        if action not in groups[verb]:
            groups[verb].append(action)
    # Cap the concrete examples per verb to keep the dict readable.
    return {verb: actions[:16] for verb, actions in sorted(groups.items())}


def induce_pomdp_text_model(
    env: str,
    train_trajs: Sequence[Trajectory],
    *,
    llm: Any = None,
    max_iterations: int = 1,
    target_coverage: float = 0.95,
    max_prompt_examples: int = 6,
    max_score_examples: int = 32,
    max_failures: int = 8,
    max_particles: int = 12,
    seed: int = 0,
) -> PomdpCoderTextWorldModel:
    """Induce a text-only POMDP Coder model from train trajectories.

    ``llm`` must expose ``generate(prompt) -> str`` (see
    :class:`patchworld.inducer_llm_client.LLMClient`).  When ``llm`` is ``None``
    or every LLM candidate fails to load, the returned model still implements
    the full interface using its reference dynamics, with ``metadata`` recording
    the failure.  This guarantees the benchmark never crashes on a bad LLM
    response.
    """
    env = (env or "").strip().lower()
    action_forms = _collect_action_forms(train_trajs)
    rows = _few_shot_examples(env, train_trajs, max_prompt_examples, seed)
    score_trajs = _single_step_trajs(train_trajs, max_score_examples, seed)

    metadata: Dict[str, Any] = {
        "implementation": "pomdp_text_internal",
        "paper": "Curtis et al. 2025, arXiv:2505.02216",
        "llm_calls": 0,
        "status": "pending",
        "candidates": [],
        "selected_coverage": 0.0,
        "target_coverage": target_coverage,
        "max_iterations": max_iterations,
        "prompt_examples": len(rows),
        "score_examples": len(score_trajs),
        "action_forms": action_forms,
    }

    best_source = ""
    best_functions: Dict[str, Callable[..., Any]] = {}
    best_obs_fn: Optional[Callable[..., Any]] = None
    best_score = -1.0
    best_model: Optional[PomdpCoderTextWorldModel] = None

    if llm is None or not rows:
        metadata["status"] = "no_llm" if llm is None else "no_examples"
        return PomdpCoderTextWorldModel(
            env=env,
            action_forms=action_forms,
            max_particles=max_particles,
            seed=seed,
            induced_source="",
            metadata=metadata,
        )

    prompt = _build_prompt(env, rows)
    source = ""
    for iteration in range(max_iterations + 1):
        if iteration == 0:
            request_prompt = prompt
        else:
            if best_model is None:
                break
            failures = _collect_failures(
                best_model,
                score_trajs,
                threshold=0.6,
                max_failures=max_failures,
            )
            if not failures:
                break
            request_prompt = _build_repair_prompt(env, best_source, failures)
        try:
            source = llm.generate(request_prompt)
            metadata["llm_calls"] += 1
        except Exception as exc:  # noqa: BLE001
            metadata["status"] = f"llm_error:{exc.__class__.__name__}"
            break

        functions, error = load_program(source)
        if error:
            metadata["candidates"].append(
                {
                    "iteration": iteration,
                    "variant": "load_failed",
                    "load_error": error,
                    "coverage": 0.0,
                    "source_chars": len(_extract_code(source)),
                    "has_transition": functions.get("transition_func") is not None,
                    "has_observation": functions.get("observation_func") is not None,
                }
            )
            continue

        # Model selection over the two observation-model hypotheses (the paper's
        # argmax-coverage rule): the LLM's Z, or the deterministic text codec.
        variants = (
            ("llm_observation", functions.get("observation_func")),
            ("reference_render", None),
        )
        reachable_target = False
        for variant_name, observation_fn in variants:
            candidate = PomdpCoderTextWorldModel(
                env=env,
                transition_fn=functions.get("transition_func"),
                observation_fn=observation_fn,
                init_fn=functions.get("initial_func"),
                action_forms=action_forms,
                max_particles=max_particles,
                seed=seed,
                induced_source=_extract_code(source),
                metadata={"iteration": iteration, "variant": variant_name},
            )
            coverage = _score(candidate, score_trajs, env)
            metadata["candidates"].append(
                {
                    "iteration": iteration,
                    "variant": variant_name,
                    "load_error": "",
                    "coverage": round(coverage, 4),
                    "source_chars": len(_extract_code(source)),
                    "has_transition": functions.get("transition_func") is not None,
                    "has_observation": observation_fn is not None,
                }
            )
            if coverage >= best_score:
                best_score = coverage
                best_source = _extract_code(source)
                best_functions = functions
                best_model = candidate
                best_obs_fn = observation_fn
            if coverage >= target_coverage:
                reachable_target = True
        if reachable_target:
            metadata["status"] = "converged"
            break

    if best_functions:
        metadata["observation_model"] = (
            "llm_observation" if best_obs_fn is not None else "reference_render"
        )
        if metadata["status"] == "pending":
            metadata["status"] = "selected"
        metadata["selected_coverage"] = round(max(0.0, best_score), 4)
    elif metadata["status"] == "pending":
        metadata["status"] = "llm_program_unusable"

    return PomdpCoderTextWorldModel(
        env=env,
        transition_fn=best_functions.get("transition_func"),
        observation_fn=best_obs_fn,
        init_fn=best_functions.get("initial_func"),
        action_forms=action_forms,
        max_particles=max_particles,
        seed=seed,
        induced_source=best_source,
        metadata=metadata,
    )
