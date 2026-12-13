#!/usr/bin/env bash
# Development-only smoke: two trajectories per role, no locked tasks.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts/patchworld/pilots
env=${1:-maze}
case "$env" in maze|webshop) ;; *) echo 'usage: pilot_rq12.sh [maze|webshop]' >&2; exit 2;; esac
run=$(mktemp -d "artifacts/patchworld/pilots/$env.XXXXXXXX")
echo "[pilot] $run"
git rev-parse HEAD > "$run/revision"
git diff HEAD -- patchworld scripts > "$run/worktree.patch"
python3 - "$run" "$env" <<'PY'
import json, sys
from pathlib import Path
root, dest = Path('artifacts/patchworld/splits_v2') / sys.argv[2], Path(sys.argv[1])
used = set()
for role, source, offset in [('train','train',0), ('repair','val_repair',0),
                             ('select','val_select',0), ('dev','val_select',2)]:
    rows = [json.loads(row) for row in (root / (source + '.jsonl')).read_text().splitlines()]
    by_id = {}
    for row in rows:
        md = row.get('metadata') or row
        assert md['split'] in {source, 'val' if source.startswith('val_') else source} and row['transitions']
        by_id.setdefault(md['task_idx'],row)
    ids = sorted(by_id)[offset:offset+2]
    assert len(ids) == 2 and used.isdisjoint(ids)
    used.update(ids)
    (dest / (role + '.jsonl')).write_text(''.join(json.dumps(by_id[i])+'\n' for i in ids))
    print(role, ids)
PY
python3 scripts/build_offline_cohort.py --env "$env" --eval_glob "$run/dev.jsonl" \
  --output "$run/cohort.json" --trajs 2 --llm_direct_trajs 1 --max_horizon 3
export PATCHWORLD_LLM_CACHE=0 PATCHWORLD_LLM_MAX_RETRIES=0
python3 -u -m patchworld.cli.benchmark --env "$env" --model deepseek-ai/DeepSeek-V4-Flash-0731 \
  --seed 1 --eval_role development --train_glob "$run/train.jsonl" --val_repair_glob "$run/repair.jsonl" \
  --val_select_glob "$run/select.jsonl" --eval_glob "$run/dev.jsonl" --offline_cohort "$run/cohort.json" \
  --output_dir "$run/rq12" --max_refine_rounds 1 --patch_candidates_per_round 1 --patch_beam_size 1 \
  --belief_residual_max_patches 1 --belief_residual_candidates 1 --use_residual_memory --use_belief_residual \
  --run_rollout --rollout_horizon 3 --rollout_steps 1,2,3 --verbose > "$run/benchmark.log" 2>&1 || {
  echo "[pilot] induction/evaluation failed; see $run/benchmark.log" >&2; exit 1; }
python3 - "$run" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]); report, = (root/'rq12').glob('benchmark_*.json')
r = json.loads(report.read_text()); spec = json.loads((root/'cohort.json').read_text())['cohorts']['primary']
assert r['offline_cohort']['resolved']['cohort_sha256'] == spec['cohort_sha256']
assert hashlib.sha256(Path(r['symbolic_model_path']).read_bytes()).hexdigest() == r['provenance']['symbolic_model_sha256']
assert r['induction']['llm_usage']['calls'] > 0 and Path(r['belief_sidecar_path']).is_file()
assert r['eval_role'] == 'development' and r['provenance']['selected_train_indices'] == [0, 1]
assert hashlib.sha256(Path(r['belief_sidecar_path']).read_bytes()).hexdigest() == r['provenance']['belief_sidecar_sha256']
assert r['belief_residual_meta']['stats']['runtime']['patch_exceptions'] == 0
for arm in ('simple_state','simple_state_residual','belief_executable_residual'):
    fit = r[arm]['eval']['observation_fit']; roll = r['rq2_rollout'][arm]
    assert fit['mean_token_f1_num_transitions'] == fit['n_transitions'] == spec['n_transitions']
    decision = r[arm]['eval']['decision_fidelity']
    assert decision['n_evaluated'] == spec['n_transitions'] and decision['n_candidate_predict_errors'] == 0
    assert all(roll['token_f1_by_step'][str(i)]['n'] == 2 for i in (1,2,3))
    print(arm, 'steps:', fit['n_transitions'], 'observed horizons:', roll['rollout_observed_steps'])
print('[pilot] PASS (dev only):', report)
PY
