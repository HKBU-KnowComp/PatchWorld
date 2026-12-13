#!/usr/bin/env bash
# v3 collection dispatcher.
#
# Wall-clock here is dominated by DeepInfra rate-limit backoff, not by compute, so
# throughput comes from running several environments at once rather than from more
# workers inside one environment. ENV_PARALLEL caps how many environments are in
# flight; WORKERS caps episode slots inside one environment.
#
# Usage:
#   RUN_ID=v3_fresh scripts/run_v3_sweep.sh preflight   # zero-LLM check of task lists, caps, programs
#   RUN_ID=v3_fresh scripts/run_v3_sweep.sh cohort      # zero-LLM: freeze the shared offline transition cohorts
#   RUN_ID=v3_fresh scripts/run_v3_sweep.sh induce      # Stage 0: fresh PatchWorld induction + RQ1/RQ2, 10 envs
#   RUN_ID=v3_fresh scripts/run_v3_sweep.sh patchworld  # Stage A: PatchWorld arms, 10 envs
#   RUN_ID=v3_fresh scripts/run_v3_sweep.sh baselines   # Stage B1: 4 programmatic baselines
#   RUN_ID=v3_fresh scripts/run_v3_sweep.sh llm_direct  # Stage B2: in-context LLM baseline
#   ENVS=maze,webshop RUN_ID=v3_fresh scripts/run_v3_sweep.sh patchworld
#
# Every output lives under artifacts/patchworld/runs/${RUN_ID}/. A RUN_ID names one
# run; reusing it is reusing that run. The first writing stage drops a stage marker
# and later stages refuse output files that predate it, so an old report from a
# previous run cannot be mistaken for this one.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# Re-entry must not depend on the script's executable bit: xargs execs the
# command directly, so call bash explicitly with an absolute path.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# shellcheck source=scripts/eval_budget.sh
source "${REPO_ROOT}/scripts/eval_budget.sh"

STAGE="${1:?usage: run_v3_sweep.sh preflight|cohort|induce|patchworld|baselines|llm_direct}"

MODEL="${MODEL:-deepseek-ai/DeepSeek-V4-Flash-0731}"
SEED="${SEED:-1}"
WORKERS="${WORKERS:-4}"
ENV_PARALLEL="${ENV_PARALLEL:-4}"
# Headline planning depth. Every arm that owns a world model plans at the same depth,
# otherwise a PatchWorld-vs-baseline gap could just be a search-budget gap
# (including LLM-Direct, whose predictor calls are separately metered).
PLANNING_HORIZON="${PLANNING_HORIZON:-3}"
ALL_ENVS="maze wordle textcraft babyai alfworld webshop sciworld babaisai crafter balrog_babyai"
ENVS="${ENVS:-}"
if [[ -n "${ENVS}" ]]; then
  ENV_LIST="$(echo "${ENVS}" | tr ',' ' ')"
else
  ENV_LIST="${ALL_ENVS}"
fi
for env in ${ENV_LIST}; do
  case " ${ALL_ENVS} " in
    *" ${env} "*) ;;
    *) echo "[v3-sweep] FATAL unknown env='${env}' in ENVS; known: ${ALL_ENVS}" >&2; exit 1 ;;
  esac
done

# Every arm of one run writes below the same run root. The default name is stable
# so the documented preflight -> cohort -> induce -> ... sequence shares a root;
# use a new RUN_ID (not RESUME=1) to start a genuinely fresh run.
RUN_ID="${RUN_ID:-v3}"
if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "[v3-sweep] FATAL RUN_ID='${RUN_ID}' contains unsupported characters" >&2
  exit 1
fi
RUN_ROOT="${RUN_ROOT:-artifacts/patchworld/runs/${RUN_ID}}"
STAGE_MARKER="${RUN_ROOT}/.stage_marker"

AG_RQ12_DIR="${RUN_ROOT}/agentgym_rq12"
BALROG_RQ12_DIR="${RUN_ROOT}/balrog_rq12"
AG_RQ3_DIR="${RUN_ROOT}/agentgym_rq3"
BALROG_RQ3_DIR="${RUN_ROOT}/balrog_rq3"
EXT_DIR="${RUN_ROOT}/external_baselines"
LOG_DIR="${RUN_ROOT}/logs"
# One frozen transition cohort per env. Without it PatchWorld scores a random
# locked-test sample and the baselines a file-order prefix, so the L1/L2/L3 columns
# would not be measured on the same transitions and could not be compared.
COHORT_DIR="${RUN_ROOT}/cohorts"

# Data roots are overridable so the zero-LLM checks can run against a fixture.
AG_SPLITS_ROOT="${AG_SPLITS_ROOT:-artifacts/patchworld/splits_v2}"
BALROG_DATA_ROOT="${BALROG_DATA_ROOT:-artifacts/balrog/data_release}"

# val_select is the sole acceptance split, and at --max_val 25 four envs (wordle 95,
# textcraft 138, babyai 171, webshop 175 transitions) give a thin accept/reject signal.
# Widening it costs no LLM calls: val_select only scores candidates that already exist,
# while val_repair is what drives CEGIS spend.
MAX_VAL_SELECT="${MAX_VAL_SELECT:-60}"
# RESUME=1 re-attaches to a partially finished run; the default refuses to reuse any
# earlier output so a stale file cannot leak into the v3 cohort.
RESUME="${RESUME:-0}"
resume_flag() { [[ "${RESUME}" == "1" ]] && echo "--resume" || true; }
REUSE_MODELS="${REUSE_MODELS:-0}"
reuse_models_flag() { [[ "${REUSE_MODELS}" == "1" ]] && echo "--reuse_existing_models" || true; }

# Preflight and cohort are deliberately zero-LLM: they must run without a key so
# the launch gate can be inspected before any credential is exposed.
requires_llm_credential() {
  case "$1" in
    preflight | cohort | __worker_preflight | __worker_cohort | __check_artifacts) return 1 ;;
    *) return 0 ;;
  esac
}
if requires_llm_credential "${STAGE}"; then
  if [[ -z "${DEEPINFRA_TOKEN:-}${DEEPINFRA_API_KEY:-}${PATCHWORLD_LLM_API_KEY:-}" ]]; then
    echo "[v3-sweep] no LLM credential exported; set DEEPINFRA_TOKEN first" >&2
    exit 1
  fi
  mkdir -p "${RUN_ROOT}"
  if [[ ! -e "${STAGE_MARKER}" ]]; then
    : >"${STAGE_MARKER}"
  fi
fi

mkdir -p "${AG_RQ12_DIR}" "${BALROG_RQ12_DIR}" "${AG_RQ3_DIR}" "${BALROG_RQ3_DIR}" "${EXT_DIR}" "${LOG_DIR}" "${COHORT_DIR}"

# Keep the per-model concurrency modest: every env process shares one DeepInfra
# quota, so a high ceiling just converts into longer model-busy cooldowns.
export PATCHWORLD_LLM_MODEL_BUSY_MIN_SLEEP_S="${PATCHWORLD_LLM_MODEL_BUSY_MIN_SLEEP_S:-3.0}"

is_balrog() {
  case "$1" in
    babaisai | crafter | balrog_babyai) return 0 ;;
    *) return 1 ;;
  esac
}

# Split/manifest location differs between the AgentGym and BALROG releases.
split_dir_for() {
  local env="$1"
  if is_balrog "${env}"; then
    local d="${env}"
    [[ "${env}" == "balrog_babyai" ]] && d="babyai"
    echo "${BALROG_DATA_ROOT}/${d}"
  else
    echo "${AG_SPLITS_ROOT}/${env}"
  fi
}

manifest_for() {
  echo "$(split_dir_for "$1")/task_manifest.json"
}

# BALROG manifests hold no `locked_test` key; their locked pool is the 100 entries
# of `test_items` (seed_layout.test_locked, base 1800). `test_collected` is only the
# 30-seed subset that also has recorded trajectories, which live evaluation does not
# need -- rq3_usage instructs instantiating each item by its seed -- so using the
# full pool is what gives BALROG the same N=50 as the AgentGym envs.
manifest_split_for() {
  if is_balrog "$1"; then echo "test_all"; else echo "locked_test"; fi
}

# BALROG trajectory files are prefixed with the data directory name, AgentGym ones
# are plain train/val_repair/test.jsonl.
traj_glob_for() {
  local env="$1" split="$2"
  local dir
  dir="$(split_dir_for "${env}")"
  if is_balrog "${env}"; then
    local p="${env}"
    [[ "${env}" == "balrog_babyai" ]] && p="babyai"
    echo "${dir}/${p}_traj_${split}.jsonl"
  else
    local name="${split}"
    [[ "${split}" == "test" ]] && name="test"
    echo "${dir}/${name}.jsonl"
  fi
}

# Model + sidecar + induction-data hashes come from the single fresh induction
# report of this run. Any ambiguity (no report, several reports, missing sidecar,
# mismatched hash) is fatal, never a guess and never a fallback to a previous
# report or a sibling sidecar.
fresh_artifacts_for() {
  local env="$1" root
  if is_balrog "${env}"; then root="${BALROG_RQ12_DIR}"; else root="${AG_RQ12_DIR}"; fi
  python3 - "${root}" "${env}" \
    "$(traj_glob_for "${env}" train)" "$(traj_glob_for "${env}" val_repair)" \
    "$(traj_glob_for "${env}" val_select)" "$(traj_glob_for "${env}" test)" <<'PY'
import hashlib
import json
import sys
from glob import glob
from pathlib import Path

root = Path(sys.argv[1])
env = sys.argv[2]
train_glob, val_repair_glob, val_select_glob, eval_glob = sys.argv[3:7]
root_r = root.resolve()


def fail(message):
    sys.exit(f"[v3-sweep] FATAL env={env}: {message}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_paths(pattern: str):
    out = {}
    for raw in sorted(glob(pattern, recursive=True)):
        path = Path(raw)
        if path.is_file():
            out[str(path)] = sha256(path)
    return out


reports = sorted(root.glob(f"benchmark_{env}_*.json"))
if len(reports) != 1:
    fail(f"expected exactly one fresh induction report in {root}, found {len(reports)}")
report_path = reports[0]
if report_path.parent.resolve() != root_r:
    fail(f"report {report_path} is outside the run root {root_r}")
try:
    report = json.loads(report_path.read_text(encoding="utf-8"))
except Exception as exc:
    fail(f"cannot read report {report_path}: {exc}")

if str(report.get("env")) != env:
    fail(f"report env={report.get('env')!r} != {env!r}")

provenance = report.get("provenance")
if not isinstance(provenance, dict):
    fail(f"report {report_path} has no provenance block")

model_raw = report.get("symbolic_model_path")
if not model_raw:
    fail(f"report {report_path} has no symbolic_model_path")
model = Path(model_raw)
if not model.is_file():
    fail(f"recorded symbolic model is missing: {model}")

sidecar_raw = report.get("belief_sidecar_path")
if not sidecar_raw:
    fail(
        f"report {report_path} has no belief_sidecar_path; refusing to derive one "
        "from the model filename"
    )
sidecar = Path(sidecar_raw)
if not sidecar.is_file():
    fail(f"recorded belief sidecar is missing: {sidecar}")

for label, path in (("symbolic model", model), ("belief sidecar", sidecar)):
    try:
        path.resolve().relative_to(root_r)
    except ValueError:
        fail(f"{label} {path} is outside the fresh run root {root_r}")

model_sha = str(provenance.get("symbolic_model_sha256") or "")
if not model_sha:
    fail(f"report {report_path} has no provenance.symbolic_model_sha256")
if sha256(model) != model_sha:
    fail(f"symbolic model hash mismatch for {model}: on-disk={sha256(model)} report={model_sha}")

sidecar_sha = str(provenance.get("belief_sidecar_sha256") or "")
if not sidecar_sha:
    fail(
        f"report {report_path} has no provenance.belief_sidecar_sha256; "
        "benchmark must record the exact sidecar hash before live evaluation"
    )
if sha256(sidecar) != sidecar_sha:
    fail(f"belief sidecar hash mismatch for {sidecar}: on-disk={sha256(sidecar)} report={sidecar_sha}")

for field, pattern, prov_key in (
    ("train_glob", train_glob, "train_sha256"),
    ("val_repair_glob", val_repair_glob, "val_repair_sha256"),
    ("val_select_glob", val_select_glob, "val_select_sha256"),
    ("eval_glob", eval_glob, "locked_eval_sha256"),
):
    recorded_glob = report.get(field)
    if recorded_glob != pattern:
        fail(f"report {field}={recorded_glob!r} != current selection {pattern!r}")
    recorded = provenance.get(prov_key)
    current = hash_paths(pattern)
    if recorded != current:
        fail(f"report provenance.{prov_key} does not match the current {field} files")

print(model)
print(sidecar)
print(report_path)
PY
}

cohort_file_for() {
  echo "${COHORT_DIR}/offline_cohort_$1.json"
}

# Zero-LLM: freeze the transition ids every method will score. Must run before
# induce, and the file must not change afterwards -- select_transition_cohort fails
# loudly on drift rather than silently scoring a different set.
run_cohort_env() {
  local env="$1" out max_eval
  out="$(cohort_file_for "${env}")"
  max_eval="$(budget_max_eval_trajs "${env}")"
  if [[ -f "${out}" && "${RESUME}" != "1" ]]; then
    echo "[v3-sweep] FATAL env=${env}: ${out} already exists; delete it or use RESUME=1" >&2
    return 1
  fi
  if [[ -f "${out}" ]]; then
    echo "[v3-sweep] SKIP cohort env=${env} (RESUME=1, cohort exists)"
    return 0
  fi
  python3 scripts/build_offline_cohort.py \
    --env "${env}" \
    --eval_glob "$(traj_glob_for "${env}" test)" \
    --output "${out}" \
    --max_horizon 10 \
    --trajs "${max_eval}" \
    --llm_direct_trajs "${BUDGET_LLM_DIRECT_MAX_EVAL_TRAJS}"
}

run_induce_env() {
  local env="$1"
  local root split_dir max_eval log
  if is_balrog "${env}"; then root="${BALROG_RQ12_DIR}"; else root="${AG_RQ12_DIR}"; fi
  if compgen -G "${root}/benchmark_${env}_*.json" >/dev/null && [[ "${RESUME}" != "1" ]]; then
    echo "[v3-sweep] FATAL env=${env}: ${root} already holds a benchmark report; use a clean dir or RESUME=1" >&2
    return 1
  fi
  if compgen -G "${root}/benchmark_${env}_*.json" >/dev/null; then
    echo "[v3-sweep] SKIP induce env=${env} (RESUME=1, report exists)"
    return 0
  fi
  max_eval="$(budget_max_eval_trajs "${env}")"
  log="${LOG_DIR}/v3_rq12_${env}.log"
  local cohort
  cohort="$(cohort_file_for "${env}")"
  if [[ ! -f "${cohort}" ]]; then
    echo "[v3-sweep] FATAL env=${env}: missing ${cohort}; run 'scripts/run_v3_sweep.sh cohort' first" >&2
    return 1
  fi
  local vs_args=()
  [[ -s "$(traj_glob_for "${env}" val_select)" ]] && vs_args=(--val_select_glob "$(traj_glob_for "${env}" val_select)")
  echo "[v3-sweep] START induce env=${env} max_eval=${max_eval}"
  python3 -u -m patchworld.cli.benchmark \
    --env "${env}" \
    --train_glob "$(traj_glob_for "${env}" train)" \
    --val_repair_glob "$(traj_glob_for "${env}" val_repair)" \
    "${vs_args[@]}" \
    --eval_glob "$(traj_glob_for "${env}" test)" \
    --output_dir "${root}" \
    --model "${MODEL}" \
    --seed "${SEED}" \
    --max_train 100 --max_val 25 --max_eval "${max_eval}" \
    --max_val_select "${MAX_VAL_SELECT}" \
    --offline_cohort "${cohort}" --offline_cohort_key primary \
    --max_refine_rounds 6 --patch_candidates_per_round 2 --patch_beam_size 2 --patch_no_improve_patience 2 \
    --run_rollout --rollout_horizon 10 --rollout_steps "1,2,3,5,8,10" \
    --use_residual_memory --use_belief_residual \
    --belief_residual_max_patches 4 --belief_residual_candidates 2 \
    --verbose >"${log}" 2>&1
  echo "[v3-sweep] DONE induce env=${env}"
}

# Zero-LLM check: prints everything that decides what gets run, and fails on any
# split/manifest/program inconsistency before money is spent.
run_preflight_env() {
  local env="$1" n steps manifest split
  n="$(budget_live_n "${env}")"; steps="$(budget_max_steps "${env}")"
  manifest="$(manifest_for "${env}")"; split="$(manifest_split_for "${env}")"
  python3 - "${env}" "${manifest}" "${split}" "${n}" "${steps}" "${PLANNING_HORIZON}" \
    "$(traj_glob_for "${env}" train)" "$(traj_glob_for "${env}" val_repair)" \
    "$(traj_glob_for "${env}" val_select)" "$(traj_glob_for "${env}" test)" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

env, manifest, split, n, steps, hor, tr, vr, vs, te = sys.argv[1:11]
n, steps, hor = int(n), int(steps), int(hor)
BALROG = {"babaisai", "crafter", "balrog_babyai"}
BALROG_MANIFEST_ENV = {"babaisai": "babaisai", "crafter": "crafter", "balrog_babyai": "babyai"}
ROLES = ("train", "val_repair", "val_select", "test")
paths = {"train": tr, "val_repair": vr, "val_select": vs, "test": te}


def fail(message):
    sys.exit(f"[preflight] FAIL env={env}: {message}")


def as_int(value, where):
    try:
        return int(value)
    except (TypeError, ValueError):
        fail(f"{where} is not an integer: {value!r}")


def manifest_role_ids(payload, role):
    if role in payload:
        entry = payload[role]
        if isinstance(entry, dict) and isinstance(entry.get("task_idx"), list):
            return [as_int(x, f"manifest {role}.task_idx") for x in entry["task_idx"]]
        if isinstance(entry, list):
            return [as_int(x, f"manifest {role}") for x in entry]
    splits = payload.get("splits")
    if isinstance(splits, dict) and role in splits:
        entry = splits[role]
        if isinstance(entry, list):
            return [as_int(x, f"manifest splits.{role}") for x in entry]
        if isinstance(entry, dict) and isinstance(entry.get("task_idx"), list):
            return [as_int(x, f"manifest splits.{role}.task_idx") for x in entry["task_idx"]]
    return None


def trajectory_ids(path, role):
    file_path = Path(path)
    if not file_path.is_file():
        fail(f"missing {role} trajectory file: {file_path}")
    found = []
    for line_no, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            fail(f"{file_path}:{line_no} is not valid JSON: {exc}")
        meta = row.get("metadata") or {}
        raw = meta.get("task_idx", row.get("task_idx"))
        if raw is None:
            fail(f"{file_path}:{line_no} has no task_idx")
        found.append(as_int(raw, f"{file_path}:{line_no} task_idx"))
    if not found:
        fail(f"{role} trajectory file is empty: {file_path}")
    return set(found)


def assert_disjoint(label, groups):
    for i, left in enumerate(ROLES):
        if not groups[left]:
            fail(f"{label} role {left!r} is empty")
        for right in ROLES[i + 1:]:
            overlap = groups[left] & groups[right]
            if overlap:
                shown = sorted(overlap)[:6]
                fail(f"{label} role overlap {left}∩{right}={len(overlap)} {shown}")


manifest_path = Path(manifest)
if not manifest_path.is_file():
    fail(f"missing manifest: {manifest_path}")
try:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
except Exception as exc:
    fail(f"cannot read manifest {manifest_path}: {exc}")

declared_env = str(payload.get("env") or "").strip().lower()
expected_env = BALROG_MANIFEST_ENV[env] if env in BALROG else env
if declared_env != expected_env:
    fail(f"manifest env mismatch: {declared_env!r} != {expected_env!r} in {manifest_path}")

manifest_roles = {}
if env in BALROG:
    layout = payload.get("seed_layout")
    if not isinstance(layout, dict):
        fail(f"BALROG manifest has no seed_layout: {manifest_path}")
    if layout.get("disjoint") is not True:
        fail(f"BALROG seed_layout.disjoint is not true: {manifest_path}")
    domains = {}
    for role in ("train", "val_repair", "val_select", "test_locked"):
        entry = layout.get(role)
        if not isinstance(entry, dict):
            fail(f"BALROG seed_layout.{role} is missing: {manifest_path}")
        base = as_int(entry.get("base"), f"seed_layout.{role}.base")
        count = as_int(entry.get("count"), f"seed_layout.{role}.count")
        if count <= 0:
            fail(f"BALROG seed_layout.{role}.count must be positive")
        domains[role] = set(range(base, base + count))
    items = payload.get("test_items")
    if not isinstance(items, list) or not items:
        fail(f"BALROG manifest test_items is missing or empty: {manifest_path}")
    test_seeds = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            fail(f"BALROG test_items[{index}] is not an object")
        seed = as_int(item.get("seed", item.get("task_idx")), f"test_items[{index}].seed")
        task_idx = as_int(item.get("task_idx", item.get("seed")), f"test_items[{index}].task_idx")
        if task_idx != seed:
            fail(f"BALROG test_items[{index}] task_idx={task_idx} != seed={seed}")
        if seed not in domains["test_locked"]:
            low, high = min(domains["test_locked"]), max(domains["test_locked"])
            fail(f"BALROG seed {seed} at test_items[{index}] is outside the locked domain [{low}, {high}]")
        test_seeds.append(seed)
    if len(set(test_seeds)) != len(test_seeds):
        fail("BALROG test_items contains duplicate seeds")
    if set(test_seeds) != domains["test_locked"]:
        fail(
            f"BALROG test_items covers {len(set(test_seeds))} seeds, "
            f"seed_layout.test_locked declares {len(domains['test_locked'])}"
        )
    manifest_roles = {
        "train": domains["train"],
        "val_repair": domains["val_repair"],
        "val_select": domains["val_select"],
        "test": set(test_seeds),
    }
else:
    for role in ROLES:
        lookup = split if role == "test" else role
        ids = manifest_role_ids(payload, lookup)
        if ids is None:
            fail(f"manifest has no role {lookup!r}: {manifest_path}")
        if not ids:
            fail(f"manifest role {lookup!r} is empty: {manifest_path}")
        if len(set(ids)) != len(ids):
            fail(f"manifest role {lookup!r} has duplicate task ids: {manifest_path}")
        manifest_roles[role] = set(ids)

assert_disjoint("manifest", manifest_roles)
traj_roles = {role: trajectory_ids(paths[role], role) for role in ROLES}
assert_disjoint("trajectory", traj_roles)

for role in ROLES:
    outside = traj_roles[role] - manifest_roles[role]
    if outside:
        shown = sorted(outside)[:6]
        fail(f"{role} trajectory ids outside the manifest role: {len(outside)} {shown}")
    # BALROG's recorded test split is the 30-seed collected subset, so only the
    # live pool is required to be larger there. Every other role is a complete
    # partition and must match its manifest exactly.
    if not (env in BALROG and role == "test"):
        missing = manifest_roles[role] - traj_roles[role]
        if missing:
            shown = sorted(missing)[:6]
            fail(f"{role} trajectory file is missing manifest ids: {len(missing)} {shown}")

pool = manifest_roles["test"]
if len(pool) < n:
    fail(f"locked pool has {len(pool)} tasks, need n={n}")

manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
sizes = {role: len(manifest_roles[role]) for role in ROLES}
traj_sizes = {role: len(traj_roles[role]) for role in ROLES}
print(
    f"[preflight] env={env} manifest={manifest_path} sha256={manifest_sha[:12]} "
    f"split={split} pool={len(pool)} n={n} max_steps={steps} H={hor} "
    f"roles={sizes} traj={traj_sizes} overlaps=none"
)
PY
}

run_patchworld_env() {
  local env="$1"
  local n steps manifest model sidecar report out log artifacts
  n="$(budget_live_n "${env}")"
  steps="$(budget_max_steps "${env}")"
  manifest="$(manifest_for "${env}")"
  artifacts="$(fresh_artifacts_for "${env}")"
  model="$(printf '%s\n' "${artifacts}" | sed -n '1p')"
  sidecar="$(printf '%s\n' "${artifacts}" | sed -n '2p')"
  report="$(printf '%s\n' "${artifacts}" | sed -n '3p')"
  if [[ -z "${model}" || -z "${sidecar}" || ! -f "${sidecar}" ]]; then
    echo "[v3-sweep] FATAL env=${env}: induction report did not yield a model/sidecar pair" >&2
    return 1
  fi
  if is_balrog "${env}"; then out="${BALROG_RQ3_DIR}/rq3_${env}.json"; else out="${AG_RQ3_DIR}/rq3_${env}.json"; fi
  log="${LOG_DIR}/v3_rq3_${env}.log"
  if [[ -e "${out}" && "${RESUME}" != "1" ]]; then
    echo "[v3-sweep] FATAL env=${env}: ${out} already exists; use a clean RUN_ID or RESUME=1" >&2
    return 1
  fi

  echo "[v3-sweep] START patchworld env=${env} n=${n} steps=${steps} model=${model} sidecar=${sidecar}"
  python3 -u -m patchworld.cli.rq3_agent_eval \
    --env "${env}" \
    --model_path "${model}" \
    --belief_sidecar "${sidecar}" \
    --world_model_variant belief_exec --induction_report "${report}" --c2_controls \
    --llm_model "${MODEL}" \
    --seed "${SEED}" \
    --task_manifest "${manifest}" \
    --manifest_split "$(manifest_split_for "${env}")" \
    --num_tasks "${n}" \
    --planning_horizon "${PLANNING_HORIZON}" \
    --beam_width 4 \
    --max_steps "${steps}" \
    --workers "${WORKERS}" \
    --react_baseline \
    --pure_wm_control \
    --h1_control \
    --save_episodes \
    $(resume_flag) \
    --output_json "${out}" >"${log}" 2>&1
  echo "[v3-sweep] DONE patchworld env=${env} -> ${out}"
}

run_baselines_env() {
  local env="$1" methods="$2" tag="$3"
  local n steps manifest max_eval log compare out artifacts induction_report
  n="$(budget_live_n "${env}")"
  steps="$(budget_max_steps "${env}")"
  manifest="$(manifest_for "${env}")"
  max_eval="$(budget_max_eval_trajs "${env}")"
  artifacts="$(fresh_artifacts_for "${env}")"
  induction_report="$(printf '%s\n' "${artifacts}" | sed -n '3p')"
  # llm_direct reads its offline slice from a separate flag; --max_eval_trajs is ignored for it.
  local eval_cap_args=(--max_eval_trajs "${max_eval}")
  if [[ "${tag}" == "llm_direct" ]]; then
    eval_cap_args=(--llm_direct_max_eval_trajs "${BUDGET_LLM_DIRECT_MAX_EVAL_TRAJS}")
  fi
  log="${LOG_DIR}/v3_ext_${tag}_${env}.log"
  out="${EXT_DIR}/external_baselines_${env}.json"
  if is_balrog "${env}"; then compare="${BALROG_RQ3_DIR}/rq3_${env}.json"; else compare="${AG_RQ3_DIR}/rq3_${env}.json"; fi

  # The programmatic stage creates the per-env file; llm_direct then merges its
  # sibling method into the same file. A file that predates this run's stage
  # marker is stale and must not be inherited.
  if [[ -e "${out}" && "${RESUME}" != "1" && ! "${out}" -nt "${STAGE_MARKER}" ]]; then
    echo "[v3-sweep] FATAL env=${env}: ${out} predates this run; use a new RUN_ID or RESUME=1" >&2
    return 1
  fi

  local cohort
  cohort="$(cohort_file_for "${env}")"
  if [[ ! -f "${cohort}" ]]; then
    echo "[v3-sweep] FATAL env=${env}: missing ${cohort}; run 'scripts/run_v3_sweep.sh cohort' first" >&2
    return 1
  fi

  local compare_args=()
  [[ -f "${compare}" ]] && compare_args=(--compare_rq3_json "${compare}")

  echo "[v3-sweep] START ${tag} env=${env} n=${n} methods=${methods}"
  python3 -u -m patchworld.cli.external_baselines \
    --env "${env}" \
    --methods "${methods}" \
    --model "${MODEL}" \
    --seed "${SEED}" \
    --train_glob "$(traj_glob_for "${env}" train)" \
    --val_repair_glob "$(traj_glob_for "${env}" val_repair)" \
    --induction_report "${induction_report}" \
    --eval_glob "$(traj_glob_for "${env}" test)" \
    --task_manifest "${manifest}" \
    --manifest_split "$(manifest_split_for "${env}")" \
    --num_live_tasks "${n}" \
    --max_steps "${steps}" \
    --planning_horizon "${PLANNING_HORIZON}" \
    "${eval_cap_args[@]}" \
    --offline_cohort "${cohort}" \
    --workers "${WORKERS}" \
    "${compare_args[@]}" \
    $(resume_flag) \
    $(reuse_models_flag) \
    --output_dir "${EXT_DIR}" >"${log}" 2>&1
  echo "[v3-sweep] DONE ${tag} env=${env} -> ${out}"
}

# Each parallel slot re-invokes this script in worker mode rather than calling an
# exported function: bash cannot export the BUDGET_MAX_STEPS associative array, and
# an exported function would also run without `set -e`, so a failing env would
# report success. Re-entry gives every worker the real budget table and error
# handling.
case "${STAGE}" in
  __worker_preflight)
    run_preflight_env "${2:?worker needs an env}"
    exit 0
    ;;
  __worker_cohort)
    run_cohort_env "${2:?worker needs an env}"
    exit 0
    ;;
  __worker_induce)
    run_induce_env "${2:?worker needs an env}"
    exit 0
    ;;
  __worker_patchworld)
    run_patchworld_env "${2:?worker needs an env}"
    exit 0
    ;;
  __worker_baselines)
    run_baselines_env "${2:?worker needs an env}" "pomdp_coder,ggp_cwm,worldcoder,poe_world" prog
    exit 0
    ;;
  __worker_llm_direct)
    run_baselines_env "${2:?worker needs an env}" "llm_direct" llm_direct
    exit 0
    ;;
  # Internal zero-LLM helper used by the tests and for manual diagnostics.
  __check_artifacts)
    fresh_artifacts_for "${2:?check_artifacts needs an env}"
    exit 0
    ;;
esac

fan_out() {
  local worker="$1" failed=0
  echo "${ENV_LIST}" | tr ' ' '\n' | grep -v '^$' \
    | xargs -I{} -P "${ENV_PARALLEL}" bash "${SELF}" "${worker}" {} || failed=1
  return "${failed}"
}

case "${STAGE}" in
  preflight) fan_out __worker_preflight ;;
  cohort) fan_out __worker_cohort ;;
  induce) fan_out __worker_induce ;;
  patchworld) fan_out __worker_patchworld ;;
  baselines) fan_out __worker_baselines ;;
  llm_direct) fan_out __worker_llm_direct ;;
  *)
    echo "[v3-sweep] unknown stage '${STAGE}'" >&2
    exit 1
    ;;
esac

echo "[v3-sweep] stage ${STAGE} complete"
