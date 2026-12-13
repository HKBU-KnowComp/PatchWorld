---
license: mit
task_categories:
  - other
language:
  - en
tags:
  - agent
  - world-model
  - trajectories
  - agentgym
  - balrog
  - patchworld
size_categories:
  - 10K<n<100K
---

# PatchWorld Trajectory Splits & Experimental Records

Trajectory splits and experimental artifacts for reproducing the **PatchWorld** paper (offline world-model induction, RQ1/RQ2 fidelity & rollout evaluation, and RQ3 shared-instance online planning across 10 AgentGym and BALROG environments).

**Code:** [HKBU-KnowComp/PatchWorld](https://github.com/HKBU-KnowComp/PatchWorld)

## 1. Trajectory Splits (`artifacts/patchworld/splits_v2` & `artifacts/balrog/data_release`)

Ten interactive text environments (7 AgentGym + 3 BALROG), isolated under strict four-way instance-disjoint splits (`train`, `val_repair`, `val_select`, `test`):

- **AgentGym (7):** `patchworld/splits_v2/{alfworld,babyai,maze,sciworld,textcraft,webshop,wordle}/{train,val_repair,val_select,test}.jsonl` + `task_manifest.json`
- **Frozen Maze pool:** `patchworld/maze_frozen_pool/maze_frozen_pool_20261117_tasks.json`
- **BALROG (3):** `balrog/data_release/{babaisai,babyai,crafter}/<env>_traj_{train,val_repair,val_select,test}.jsonl` + `task_manifest.json`
- **Legacy v1 splits:** preserved verbatim under `legacy_v1/<env>/<env>_traj_{train,val,test}.jsonl`

### JSONL Schema

Each line is one trajectory with:

- `metadata`: `env`, `item_id`, `task_idx`, `rollout_index`, `split`, `success`, `total_reward`
- `transitions`: list of `{observation, action, next_observation, reward, done}`

### Download Trajectories

```bash
bash scripts/download_data.sh
```

Or via the Hugging Face CLI (skips `legacy_v1/` by default):

```bash
huggingface-cli download HKBU-KnowComp/patchworld-trajectories \
  --repo-type dataset \
  --local-dir artifacts \
  --exclude "legacy_v1/*" \
  --exclude "*.tar.gz"
```

## 2. Experimental Records Bundle (Maintainer Upload)

Maintainers publishing a staged experimental-records bundle (e.g., containing `manifest.json` SHA256 checksums and per-environment reports) to a separate Hugging Face Dataset repository can use `scripts/upload_data.sh`:

```bash
HF_TOKEN=... \
  HF_REPO=HKBU-KnowComp/patchworld-experiments \
  SOURCE_DIR=/path/to/staged_experiment_records \
  DATASET_README=/path/to/staged_experiment_records/README.md \
  COMMIT_MESSAGE="Upload PatchWorld 10-env experimental records" \
  bash scripts/upload_data.sh
```
