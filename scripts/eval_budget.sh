#!/usr/bin/env bash
# Single source of truth for the live-evaluation budget (task count N and episode
# step cap) used by every RQ3 / external-baseline sweep.
#
# Before this file existed, N and max_steps were duplicated across
# run_full_agentgym_and_baselines.sh, run_rq3.sh and run_balrog_rq3.sh, which is
# how the paper ended up with per-env N of 15/20/25/30/50 and arms that were not
# compared on the same number of tasks. Change a number here and every sweep
# picks it up.
#
# Usage:
#   source "$(dirname "${BASH_SOURCE[0]}")/eval_budget.sh"
#   n="$(budget_live_n maze)"
#   s="$(budget_max_steps maze)"
#
# Overrides (environment):
#   LIVE_N=100                 # same N for every environment
#   LIVE_N_MAZE=200            # per-env override, env name upper-cased
#   MAX_STEPS_WEBSHOP=20

# Default task count per environment for live (RQ3) evaluation.
# All arms of an environment MUST run this same N, otherwise the paired tests
# are not comparable.
BUDGET_LIVE_N_DEFAULT="${LIVE_N:-50}"

# Locked-test pool sizes, for reference when raising N:
#   alfworld 524  babyai 180  maze 200  sciworld 453  textcraft 96
#   webshop 826   wordle 193  babaisai/crafter/balrog_babyai 100 each
# N is bounded by LLM cost, not by data.

# Per-environment episode step caps (environment horizon, not a budget knob:
# these follow each benchmark's own task spec).
declare -A BUDGET_MAX_STEPS=(
  [wordle]=6
  [webshop]=15
  [textcraft]=20
  [maze]=25
  [babyai]=25
  # ScienceWorld tasks need more steps than the AgentGym default: at 25 steps
  # 40/50 episodes ended by truncation rather than by the task finishing, so the
  # cap and not the world model bound the score. 50 leaves headroom (observed
  # mean 49-51 steps when the cap was probed at 60) without doubling again.
  [sciworld]=50
  [alfworld]=30
  [babaisai]=35
  [crafter]=28
  [balrog_babyai]=30
)

# Offline fidelity evaluation (RQ1/RQ2) trajectory caps.
BUDGET_MAX_EVAL_TRAJS="${MAX_EVAL_TRAJS:-40}"
BUDGET_MAX_EVAL_TRAJS_BALROG="${MAX_EVAL_TRAJS_BALROG:-30}"
BUDGET_LLM_DIRECT_MAX_EVAL_TRAJS="${LLM_DIRECT_MAX_EVAL_TRAJS:-5}"

_budget_env_key() {
  echo "$1" | tr '[:lower:]-' '[:upper:]_'
}

# budget_live_n <env> -> task count for live evaluation
budget_live_n() {
  local env="$1"
  local key
  key="LIVE_N_$(_budget_env_key "${env}")"
  echo "${!key:-${BUDGET_LIVE_N_DEFAULT}}"
}

# budget_max_steps <env> -> episode step cap
budget_max_steps() {
  local env="$1"
  local key
  key="MAX_STEPS_$(_budget_env_key "${env}")"
  if [[ -n "${!key:-}" ]]; then
    echo "${!key}"
    return
  fi
  local fallback="${BUDGET_MAX_STEPS[${env}]:-}"
  if [[ -z "${fallback}" ]]; then
    echo "[eval_budget] no max_steps configured for env='${env}'" >&2
    return 1
  fi
  echo "${fallback}"
}

# budget_max_eval_trajs <env> -> offline fidelity trajectory cap
budget_max_eval_trajs() {
  case "$1" in
    babaisai | crafter | balrog_babyai) echo "${BUDGET_MAX_EVAL_TRAJS_BALROG}" ;;
    *) echo "${BUDGET_MAX_EVAL_TRAJS}" ;;
  esac
}
