# PatchWorld

<div align="center">
  <p>Gradient-free optimization of executable world models for agent environments</p>
  <a href="https://arxiv.org/abs/2605.30880"><img src="https://img.shields.io/badge/arXiv-2605.30880-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2605.30880v5"><img src="https://img.shields.io/badge/Paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <a href="https://our0boros.party/projects/patchworld/"><img src="https://img.shields.io/badge/Project-Website-2563EB?logo=googlechrome&logoColor=white" alt="Project website"></a>
  <a href="https://huggingface.co/datasets/HKBU-KnowComp/patchworld-trajectories"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face dataset"></a>
</div>

![Figure 1. Three coupled challenges of black-box text POMDP code induction: hidden state, unstructured text observations, and underdetermined preconditions from passive logs.](assets/figure-1-challenges.svg)

Figure 1. The illustration shows how an executable belief model handles hidden state and text observations, and why passive interaction logs alone may not identify valid action preconditions.

PatchWorld learns executable world models from offline observation-action trajectories. It mines contrastive transitions, synthesizes a symbolic state model, and repairs replay failures with typed, AST-checked code edits. The resulting frozen predictor runs without LLM calls.

The repository includes three predictor variants: a symbolic program, a program with train-only text residual memory, and a program with selection-gated executable belief-state patches. Evaluation covers one-step fidelity, autoregressive rollouts, action discrimination, and live planning.

The benchmark includes ten interactive text environments: seven AgentGym environments (`alfworld`, `babyai`, `maze`, `sciworld`, `textcraft`, `webshop`, `wordle`) and three BALROG environments (`babaisai`, `balrog_babyai`, `crafter`). The Maze set uses a deduplicated 272-task pool. Comparative baselines include `ReAct`, `Pure-WM`, `LLM-Direct`, `POMDP-Coder`, `WorldCoder`, `PoE-World`, and `GGP-CWM`.

## Key Results (10-Environment Macro, DeepSeek-V4-Flash)

| Method | Pred. LLM? | Offline Token F1 (L1) | State Match (L2) | Rollout F1 | Action Top-1 | Online SR (%, $H=3$) |
|---|---:|---:|---:|---:|---:|---:|
| ReAct (Model-Free) | -- | -- | -- | -- | -- | 53.2 |
| Pure-WM (Zero-LLM) | No | -- | -- | -- | -- | 26.8 |
| POMDP-Coder | No | 0.691 | 0.479 | 0.571 | 0.539 | 52.6 |
| WorldCoder | No | 0.659 | 0.554 | 0.552 | 0.487 | 55.0 |
| GGP-CWM | No | 0.474 | 0.527 | 0.405 | 0.315 | 58.8 |
| PoE-World | No | 0.625 | 0.601 | 0.521 | 0.489 | 64.0 |
| PatchWorld (Simple) | No | 0.783 | 0.694 | 0.721 | 0.573 | 64.2 |
| PatchWorld (Text-Res) | No | 0.791 | 0.698 | 0.733 | 0.585 | 62.6 |
| PatchWorld (Belief-Exec) | No | 0.795 | 0.693 | 0.730 | 0.603 | 64.0 (65.4 at $H=1$) |

With Qwen3-Coder-480B as the synthesis backbone, PatchWorld Simple at $H=3$ reaches 68.4% 10-environment online success rate (+15.2 pp over ReAct).

## Install

Create a virtual environment (or conda environment) and install PatchWorld along with the AgentGym client:

```bash
python -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
```

Or create a named conda environment in one step:

```bash
PATCHWORLD_CONDA_ENV=patchworld bash scripts/install.sh
conda activate patchworld
```

`scripts/install.sh` installs PatchWorld in editable mode plus the AgentGym client from GitHub with `--no-deps` so it does not overwrite PatchWorld's dependencies (`torch`, `transformers`, `requests`, etc.).

To run the local unit and runtime-integrity test suite (no LLM API key or live server required):

```bash
pip install -e ".[dev]"
python -m pytest -q tests test_scripts
```

Security note: During induction and validation, PatchWorld executes LLM-synthesized Python world-model code locally. Run `patchworld-induce` / `patchworld-benchmark` in an isolated environment (e.g., container or dedicated VM) with least-privilege credentials.

## Download Data (Hugging Face)

Trajectory splits are not stored in this GitHub repository. Download them from Hugging Face:

- Dataset: [HKBU-KnowComp/patchworld-trajectories](https://huggingface.co/datasets/HKBU-KnowComp/patchworld-trajectories)

```bash
pip install -U huggingface_hub
bash scripts/download_data.sh
```

This populates `artifacts/patchworld/data_release/` with per-environment JSONL files and `manifest.json`. Each trajectory line has:
- `metadata`: `env`, `item_id`, `task_idx`, `rollout_index`, `split`, `success`, `total_reward`
- `transitions`: list of `{observation, action, next_observation, reward, done}`

## Environment Variables

Configure any OpenAI-compatible LLM endpoint for world-model induction and online planning:

- `PATCHWORLD_LLM_API_KEY` (or `DEEPINFRA_API_KEY`)
- `PATCHWORLD_LLM_BASE_URL` (optional; defaults to the configured OpenAI-compatible endpoint)
- `PATCHWORLD_LLM_CACHE=1` (optional SQLite response cache)

## Quick Start

### 1. Induce a Symbolic World Model

```bash
patchworld-induce \
  --env maze \
  --train_glob "artifacts/patchworld/splits_v2/maze/train.jsonl" \
  --output_model artifacts/patchworld/generated/maze_world_model.py
```

### 2. Offline Fidelity & Rollout Evaluation (RQ1 / RQ2)

Run a quick pilot across all three PatchWorld variants (Simple, Text-Res, Belief-Exec):

```bash
bash scripts/pilot_rq12.sh maze
```

Or run the full benchmark CLI directly (all three variants + multi-step rollout):

```bash
patchworld-benchmark \
  --env maze \
  --train_glob "artifacts/patchworld/splits_v2/maze/train.jsonl" \
  --val_repair_glob "artifacts/patchworld/splits_v2/maze/val_repair.jsonl" \
  --val_select_glob "artifacts/patchworld/splits_v2/maze/val_select.jsonl" \
  --eval_glob "artifacts/patchworld/splits_v2/maze/test.jsonl" \
  --model deepseek-ai/DeepSeek-V4-Flash-0731 \
  --use_residual_memory \
  --use_belief_residual \
  --run_rollout
```

### 3. Shared-Instance Live Planning (RQ3)

See [EXPERIMENTS.md](EXPERIMENTS.md) for setting up AgentGym / BALROG servers, running `patchworld-rq3`, and executing comparative baselines (`patchworld-external-baselines`).

## Repository Layout

- `patchworld/`: Core package — contrastive induction, parser-gated synthesis, AST-verified CEGIS repair, belief-state & text residual patches, offline evaluator, lookahead planner, AgentGym HTTP & BALROG clients.
- `patchworld/cli/`: CLI entry points (`patchworld-induce`, `patchworld-benchmark`, `patchworld-rq3`, `patchworld-external-baselines`, `patchworld-package-data`).
- `patchworld/baselines/`: Comparative baseline implementations and shared evaluation harnesses (`harness`, `pomdp_text`, `ggp_cwm`).
- `examples/generated_world_models/`: Induced symbolic world models for all 10 benchmark environments (7 AgentGym + 3 BALROG).
- `scripts/`: Installation, Hugging Face data download/upload, AgentGym server lifecycle, Frozen Maze setup, and pilot/sweep runners.
- `tests/` & `test_scripts/`: Offline unit tests and runtime-integrity guards.
- `EXPERIMENTS.md`: End-to-end reproduction guide for RQ1, RQ2, RQ3, and baselines.

## Citation

If you find PatchWorld useful in your research, please cite:

```bibtex
@misc{bai2026patchworldgradientfreeoptimizationexecutable,
      title={PatchWorld: Gradient-Free Optimization of Executable World Models for Agent Environments},
      author={Jiaxin Bai and Hongjun Xu and Yue Guo and Yifei Dong and Jiaxuan Xiong and Tianshi Zheng and Yixia Li and Tianqing Fang and Yufei Li and Yisen Gao and Haoyu Huang and Zhongwei Xie and Hong Ting Tsang and Zihao Wang and Lihui Liu and Jeff Z. Pan and Yangqiu Song},
      year={2026},
      eprint={2605.30880},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.30880},
}
```

## License

MIT — see [LICENSE](LICENSE).
