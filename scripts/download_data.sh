#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

HF_REPO="${HF_REPO:-HKBU-KnowComp/patchworld-trajectories}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts}"
EXCLUDE_LEGACY="${EXCLUDE_LEGACY:-1}"

if command -v hf >/dev/null 2>&1; then
  HF_BIN="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_BIN="huggingface-cli"
else
  echo "[download-data] huggingface_hub CLI not found. Install with: pip install -U huggingface_hub"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

echo "[download-data] repo=${HF_REPO}"
echo "[download-data] output=${OUTPUT_DIR}"

EXTRA_EXCLUDES=()
if [[ "${EXCLUDE_LEGACY}" == "1" ]]; then
  EXTRA_EXCLUDES+=(--exclude "legacy_v1/*")
fi

"${HF_BIN}" download "${HF_REPO}" \
  --repo-type dataset \
  --local-dir "${OUTPUT_DIR}" \
  --exclude "*.tar.gz" \
  "${EXTRA_EXCLUDES[@]}" \
  "$@"

echo "[download-data] done -> ${OUTPUT_DIR}"
echo "[download-data] expected layout:"
echo "  AgentGym v2 splits: ${OUTPUT_DIR}/patchworld/splits_v2/<env>/{train,val_repair,val_select,test}.jsonl"
echo "  Frozen Maze pool:   ${OUTPUT_DIR}/patchworld/maze_frozen_pool/maze_frozen_pool_20261117_tasks.json"
echo "  BALROG splits:      ${OUTPUT_DIR}/balrog/data_release/{babaisai,babyai,crafter}/<env>_traj_{train,val_repair,val_select,test}.jsonl"
echo "  (Set EXCLUDE_LEGACY=0 to also download legacy_v1/)"
