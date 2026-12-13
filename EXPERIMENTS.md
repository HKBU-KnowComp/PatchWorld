# PatchWorld Experiments Runbook

End-to-end reproduction guide for **RQ1** (one-step observation & state fidelity), **RQ2** (multi-step autoregressive rollout & action discrimination), **RQ3** (shared-instance online planning), and comparative baselines across all **10 benchmark environments** (7 AgentGym + 3 BALROG).

## 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
pip install -e ".[dev]"   # installs pytest and huggingface_hub
```

Verify the installation with the offline test suite (artifact-dependent tests are skipped automatically until trajectory data is downloaded):

```bash
python -m pytest -q tests test_scripts
```

Configure LLM credentials for synthesis and online planning:

```bash
export PATCHWORLD_LLM_API_KEY="<your-api-key>"
export PATCHWORLD_LLM_BASE_URL="<your-openai-compatible-base-url>" # optional
export PATCHWORLD_LLM_CACHE=1
```

## 2. Data Splits & Strict Four-Way Isolation

Download the trajectory splits from Hugging Face:

```bash
bash scripts/download_data.sh
```

PatchWorld enforces strict four-way instance-disjoint splits per environment:
- `train`: offline trajectories for contrastive mining and initial synthesis.
- `val_repair`: replay trajectories used solely inside the CEGIS repair loop.
- `val_select`: independent validation split used for model selection and belief-residual gating.
- `locked_test` (`test`): held-out split evaluated once for final reporting.

### Environments (10 Total)

- **AgentGym (7):** `alfworld`, `babyai`, `maze` (272-task deduplicated Frozen Maze), `sciworld`, `textcraft`, `webshop`, `wordle`
- **BALROG (3):** `babaisai`, `balrog_babyai`, `crafter`

## 3. RQ1 & RQ2: World-Model Induction and Offline Evaluation

### Single-Environment Pilot

Run induction + repair + evaluation for all three variants (`Simple`, `Text-Res`, `Belief-Exec`) on one environment:

```bash
bash scripts/pilot_rq12.sh maze
```

### Full CLI Invocation

```bash
patchworld-benchmark \
  --env alfworld \
  --train_glob "artifacts/patchworld/splits_v2/alfworld/train.jsonl" \
  --val_repair_glob "artifacts/patchworld/splits_v2/alfworld/val_repair.jsonl" \
  --val_select_glob "artifacts/patchworld/splits_v2/alfworld/val_select.jsonl" \
  --eval_glob "artifacts/patchworld/splits_v2/alfworld/test.jsonl" \
  --model deepseek-ai/DeepSeek-V4-Flash-0731 \
  --use_residual_memory \
  --use_belief_residual \
  --run_rollout \
  --output_dir artifacts/patchworld/runs/alfworld_rq12
```

Each run emits:
- The induced Python world model (`<env>_patchworld_*.py`)
- The belief-residual sidecar (`<env>_patchworld_*.belief_sidecar.json`)
- A JSON benchmark report with L1 Token F1, L2 State Match, multi-step Rollout F1, and Action Top-1 / AUC metrics.

### Multi-Environment Sweep

`scripts/run_v3_sweep.sh` takes an explicit stage argument (e.g., `preflight`, `rq12`, `rq3`, `baselines`) and a shared `RUN_ID`:

```bash
RUN_ID=my-run-01 bash scripts/run_v3_sweep.sh preflight
RUN_ID=my-run-01 bash scripts/run_v3_sweep.sh rq12
```

Note: `scripts/run_v3_sweep.sh` expects the 4-way AgentGym splits under `artifacts/patchworld/splits_v2/<env>/` (with `task_manifest.json`) and the 3 BALROG splits under `artifacts/balrog/data_release/<env>/`.

To build a deterministic nested offline cohort for paired comparisons (e.g., against `LLM-Direct`):

```bash
python scripts/build_offline_cohort.py --help
```

## 4. RQ3: Shared-Instance Online Planning

### 4.1 AgentGym Servers (7 Environments)

Install per-server conda environments (one conda env per AgentGym server):

```bash
git clone --recursive https://github.com/marcos0318/AgentGym ../AgentGym
bash scripts/install_agentgym_envs.sh
bash scripts/start_agentgym_servers.sh
```

Default server ports:
- `36001`: `alfworld`
- `43113`: `sciworld`
- `43111`: `babyai`
- `43112`: `lmrlgym` (`wordle`)
- `43101`: `textcraft`
- `43114`: `webshop`
- `43115`: Frozen Maze 272 (launch via `python scripts/setup_frozen_maze_272.py --ensure_server_only` after placing the frozen task pool JSON; override paths with `AGENTGYM_LMRLGYM_PKG`, `MAZE_TASK_FILE`, and `PATCHWORLD_LMRL_PYTHON`)

Stop all servers when finished:

```bash
bash scripts/stop_agentgym_servers.sh
```

### 4.2 Running Online Evaluation

Run a quick 2-task Frozen Maze development pilot (`val_select` task IDs `54,55`):

```bash
python scripts/pilot_rq3.py \
  --tasks 54,55 \
  --model-path examples/generated_world_models/maze_world_model.py \
  --allow-missing-sidecar
```

Run full shared-instance RQ3 evaluation (`patchworld-rq3`) comparing `PatchWorld`, `ReAct`, and `Pure-WM` at lookahead horizon `H=3` (or `H=1` via `--h1_control`):

```bash
patchworld-rq3 \
  --env alfworld \
  --model_path examples/generated_world_models/alfworld_world_model.py \
  --task_manifest artifacts/patchworld/splits_v2/alfworld/task_manifest.json \
  --planning_horizon 3 \
  --react_baseline \
  --pure_wm_control \
  --llm_model deepseek-ai/DeepSeek-V4-Flash-0731
```

For BALROG environments (`babaisai`, `balrog_babyai`, `crafter`), install BALROG along with the `balrog_env_client` adapter (see `patchworld/balrog_client.py`) and pass the corresponding `task_manifest.json` to `patchworld-rq3`.

## 5. Comparative Baselines

Use `patchworld-external-baselines` to run standardized offline and online comparisons for `LLM-Direct`, `POMDP-Coder`, `GGP-CWM`, `WorldCoder`, and `PoE-World` on the same splits and metrics:

```bash
patchworld-external-baselines --help
```

To verify that any external seven-method world-model program integrates cleanly with the shared RQ3 planner offline (no live server needed):

```bash
python -m patchworld.baselines.harness.rq3_reuse_check \
  --env maze \
  --model_path examples/generated_world_models/maze_world_model.py
```

## 6. Inspecting Example Induced World Models

Ready-to-inspect symbolic world models induced across all 10 benchmark environments are included under `examples/generated_world_models/`:

- AgentGym: `alfworld_world_model.py`, `babyai_world_model.py`, `maze_world_model.py`, `sciworld_world_model.py`, `textcraft_world_model.py`, `webshop_world_model.py`, `wordle_world_model.py`
- BALROG: `babaisai_world_model.py`, `balrog_babyai_world_model.py`, `crafter_world_model.py`
