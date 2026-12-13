"""Guards for the v3 collection dispatcher.

These tests are zero-LLM. They cover the launch-gate properties the v3 audit
requires:

* preflight and cohort run without any API credential;
* preflight validates all ten manifests, every data role is nonempty, and no
  two roles overlap (including the BALROG seed domain);
* the dispatcher re-enters through ``bash`` so a non-executable script still
  works under xargs;
* live evaluation consumes exactly the model/sidecar recorded by the fresh
  induction report, with matching hashes, and never falls back to an older
  report or a sibling sidecar.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from glob import glob
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_v3_sweep.sh"
AG_SPLITS = REPO / "artifacts" / "patchworld" / "splits_v2"
BALROG_DATA = REPO / "artifacts" / "balrog" / "data_release"
CREDENTIAL_VARS = ("DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY", "PATCHWORLD_LLM_API_KEY")
ALL_ENVS = (
    "maze",
    "wordle",
    "textcraft",
    "babyai",
    "alfworld",
    "webshop",
    "sciworld",
    "babaisai",
    "crafter",
    "balrog_babyai",
)


def _manifest_exists(env: str) -> bool:
    if env in ("babaisai", "crafter"):
        return (BALROG_DATA / env / "task_manifest.json").is_file()
    if env == "balrog_babyai":
        return (BALROG_DATA / "babyai" / "task_manifest.json").is_file()
    return (AG_SPLITS / env / "task_manifest.json").is_file()


HAS_ALL_DATA = all(_manifest_exists(env) for env in ALL_ENVS)
HAS_MAZE = _manifest_exists("maze")


def _clean_env(**extra: str) -> dict:
    env = {key: value for key, value in os.environ.items() if key not in CREDENTIAL_VARS}
    env["PYTHONPATH"] = str(REPO)
    env.setdefault("ENV_PARALLEL", "2")
    env.update(extra)
    return env


def _run(
    script: Path,
    stage: str,
    *args: str,
    run_root: Path,
    envs: str | None = None,
    ag_root: Path | None = None,
    balrog_root: Path | None = None,
    cwd: Path = REPO,
    timeout: int = 240,
) -> subprocess.CompletedProcess:
    env = _clean_env(
        RUN_ID="pytest",
        RUN_ROOT=str(run_root),
    )
    if envs is not None:
        env["ENVS"] = envs
    if ag_root is not None:
        env["AG_SPLITS_ROOT"] = str(ag_root)
    if balrog_root is not None:
        env["BALROG_DATA_ROOT"] = str(balrog_root)
    return subprocess.run(
        ["bash", str(script), stage, *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def _hash_paths(pattern: str) -> dict:
    out = {}
    for raw in sorted(glob(pattern, recursive=True)):
        path = Path(raw)
        if path.is_file():
            out[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _glob_for(env: str, split: str, ag_root: Path = AG_SPLITS) -> str:
    if env in ("babaisai", "crafter", "balrog_babyai"):
        prefix = "babyai" if env == "balrog_babyai" else env
        return f"artifacts/balrog/data_release/{prefix}/{prefix}_traj_{split}.jsonl"
    return str(Path(ag_root) / env / f"{split}.jsonl")


def _write_traj(path: Path, ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps({"metadata": {"task_idx": task}}) + "\n" for task in ids),
        encoding="utf-8",
    )


def _make_agentgym_fixture(root: Path, *, train=(0, 1), repair=(2, 3), select=(4, 5), test=(6, 7)) -> Path:
    env_dir = root / "maze"
    env_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "env": "maze",
        "splits": {
            "train": list(train),
            "val_repair": list(repair),
            "val_select": list(select),
            "locked_test": list(test),
        },
    }
    (env_dir / "task_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_traj(env_dir / "train.jsonl", list(train))
    _write_traj(env_dir / "val_repair.jsonl", list(repair))
    _write_traj(env_dir / "val_select.jsonl", list(select))
    _write_traj(env_dir / "test.jsonl", list(test))
    return root


def _make_balrog_fixture(root: Path, *, test_items: list[dict] | None = None) -> Path:
    env_dir = root / "babaisai"
    env_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "env": "babaisai",
        "seed_layout": {
            "train": {"base": 1500, "count": 2},
            "val_repair": {"base": 1600, "count": 2},
            "val_select": {"base": 1700, "count": 2},
            "test_locked": {"base": 1800, "count": 2},
            "test_collected": {"base": 1800, "count": 2},
            "disjoint": True,
        },
        "test_items": test_items
        if test_items is not None
        else [
            {"seed": 1800, "task_idx": 1800},
            {"seed": 1801, "task_idx": 1801},
        ],
    }
    (env_dir / "task_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_traj(env_dir / "babaisai_traj_train.jsonl", [1500, 1501])
    _write_traj(env_dir / "babaisai_traj_val_repair.jsonl", [1600, 1601])
    _write_traj(env_dir / "babaisai_traj_val_select.jsonl", [1700, 1701])
    _write_traj(env_dir / "babaisai_traj_test.jsonl", [1800, 1801])
    return root


def _artifact_report(
    root: Path,
    env: str,
    *,
    ag_root: Path = AG_SPLITS,
    sidecar_hash: str | None = None,
    train_hash: dict | None = None,
    model_path: Path | None = None,
) -> tuple[Path, Path, Path]:
    model_dir = root / "generated_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / f"{env}_patchworld_20260101_000000.py"
    model.write_text("class WorldModel:\n    pass\n", encoding="utf-8")
    sidecar = model_dir / f"{env}_patchworld_20260101_000000.belief_sidecar.json"
    sidecar.write_text('{"beliefs": []}\n', encoding="utf-8")

    globs = {
        "train_glob": _glob_for(env, "train", ag_root),
        "val_repair_glob": _glob_for(env, "val_repair", ag_root),
        "val_select_glob": _glob_for(env, "val_select", ag_root),
        "eval_glob": _glob_for(env, "test", ag_root),
    }
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    sidecar_sha = sidecar_hash if sidecar_hash is not None else hashlib.sha256(sidecar.read_bytes()).hexdigest()
    provenance = {
        "symbolic_model_sha256": model_sha,
        "belief_sidecar_sha256": sidecar_sha,
        "train_sha256": train_hash if train_hash is not None else _hash_paths(globs["train_glob"]),
        "val_repair_sha256": _hash_paths(globs["val_repair_glob"]),
        "val_select_sha256": _hash_paths(globs["val_select_glob"]),
        "locked_eval_sha256": _hash_paths(globs["eval_glob"]),
    }
    report = {
        "env": env,
        "symbolic_model_path": str(model_path if model_path is not None else model),
        "belief_sidecar_path": str(sidecar),
        **globs,
        "provenance": provenance,
    }
    report_path = root / f"benchmark_{env}_20260101_000000.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report_path, model, sidecar


def test_shell_syntax() -> None:
    result = subprocess.run(["bash", "-n", str(SCRIPT)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not HAS_ALL_DATA, reason="ten-environment release data is not present")
def test_preflight_all_ten_needs_no_credential(tmp_path: Path) -> None:
    result = _run(SCRIPT, "preflight", run_root=tmp_path / "run")
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("[preflight] env=")]
    assert len(lines) == 10, result.stdout
    assert all("overlaps=none" in line for line in lines)
    assert "stage preflight complete" in result.stdout


@pytest.mark.skipif(not HAS_MAZE, reason="maze release data is not present")
def test_cohort_needs_no_credential(tmp_path: Path) -> None:
    result = _run(SCRIPT, "cohort", run_root=tmp_path / "run", envs="maze")
    assert result.returncode == 0, result.stdout + result.stderr
    cohort = tmp_path / "run" / "cohorts" / "offline_cohort_maze.json"
    assert cohort.is_file()
    payload = json.loads(cohort.read_text(encoding="utf-8"))
    assert payload["cohorts"]["primary"]["transition_ids"]


def test_preflight_rejects_role_overlap(tmp_path: Path) -> None:
    ag_root = _make_agentgym_fixture(tmp_path / "ag", repair=(1, 2))
    result = _run(
        SCRIPT,
        "preflight",
        run_root=tmp_path / "run",
        envs="maze",
        ag_root=ag_root,
        balrog_root=BALROG_DATA,
    )
    assert result.returncode != 0
    assert "role overlap" in (result.stdout + result.stderr)


def test_preflight_rejects_empty_role(tmp_path: Path) -> None:
    ag_root = _make_agentgym_fixture(tmp_path / "ag", select=())
    result = _run(
        SCRIPT,
        "preflight",
        run_root=tmp_path / "run",
        envs="maze",
        ag_root=ag_root,
        balrog_root=BALROG_DATA,
    )
    assert result.returncode != 0
    assert "is empty" in (result.stdout + result.stderr)


def test_preflight_rejects_balrog_seed_outside_domain(tmp_path: Path) -> None:
    balrog_root = _make_balrog_fixture(
        tmp_path / "balrog",
        test_items=[{"seed": 1700, "task_idx": 1700}, {"seed": 1801, "task_idx": 1801}],
    )
    result = _run(
        SCRIPT,
        "preflight",
        run_root=tmp_path / "run",
        envs="babaisai",
        ag_root=AG_SPLITS,
        balrog_root=balrog_root,
    )
    assert result.returncode != 0
    assert "outside the locked domain" in (result.stdout + result.stderr)


def test_preflight_rejects_balrog_task_idx_not_seed(tmp_path: Path) -> None:
    balrog_root = _make_balrog_fixture(
        tmp_path / "balrog",
        test_items=[{"seed": 1800, "task_idx": 1801}, {"seed": 1801, "task_idx": 1801}],
    )
    result = _run(
        SCRIPT,
        "preflight",
        run_root=tmp_path / "run",
        envs="babaisai",
        ag_root=AG_SPLITS,
        balrog_root=balrog_root,
    )
    assert result.returncode != 0
    assert "task_idx=1801 != seed=1800" in (result.stdout + result.stderr)


def test_artifacts_accept_exact_hashes(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    root = run_root / "agentgym_rq12"
    ag_root = _make_agentgym_fixture(tmp_path / "ag")
    _, model, sidecar = _artifact_report(root, "maze", ag_root=ag_root)
    result = _run(SCRIPT, "__check_artifacts", "maze", run_root=run_root, ag_root=ag_root)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(model) in result.stdout
    assert str(sidecar) in result.stdout


def test_artifacts_reject_missing_sidecar_hash(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    root = run_root / "agentgym_rq12"
    ag_root = _make_agentgym_fixture(tmp_path / "ag")
    report_path, _, _ = _artifact_report(root, "maze", ag_root=ag_root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["provenance"].pop("belief_sidecar_sha256")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    result = _run(SCRIPT, "__check_artifacts", "maze", run_root=run_root, ag_root=ag_root)
    assert result.returncode != 0
    assert "belief_sidecar_sha256" in (result.stdout + result.stderr)


def test_artifacts_reject_sidecar_hash_mismatch(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    root = run_root / "agentgym_rq12"
    ag_root = _make_agentgym_fixture(tmp_path / "ag")
    _artifact_report(root, "maze", ag_root=ag_root, sidecar_hash="0" * 64)
    result = _run(SCRIPT, "__check_artifacts", "maze", run_root=run_root, ag_root=ag_root)
    assert result.returncode != 0
    assert "sidecar hash mismatch" in (result.stdout + result.stderr)


def test_artifacts_reject_train_hash_mismatch(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    root = run_root / "agentgym_rq12"
    ag_root = _make_agentgym_fixture(tmp_path / "ag")
    _artifact_report(root, "maze", ag_root=ag_root, train_hash={"stale": "0" * 64})
    result = _run(SCRIPT, "__check_artifacts", "maze", run_root=run_root, ag_root=ag_root)
    assert result.returncode != 0
    assert "train_sha256" in (result.stdout + result.stderr)


def test_artifacts_reject_model_outside_run_root(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    root = run_root / "agentgym_rq12"
    ag_root = _make_agentgym_fixture(tmp_path / "ag")
    outside = tmp_path / "old_run" / "generated_models" / "maze_patchworld_old.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("class Old:\n    pass\n", encoding="utf-8")
    _artifact_report(root, "maze", ag_root=ag_root, model_path=outside)
    result = _run(SCRIPT, "__check_artifacts", "maze", run_root=run_root, ag_root=ag_root)
    assert result.returncode != 0
    assert "outside the fresh run root" in (result.stdout + result.stderr)


def test_artifacts_reject_two_reports(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    root = run_root / "agentgym_rq12"
    ag_root = _make_agentgym_fixture(tmp_path / "ag")
    _artifact_report(root, "maze", ag_root=ag_root)
    (root / "benchmark_maze_20250101_000000.json").write_text("{}", encoding="utf-8")
    result = _run(SCRIPT, "__check_artifacts", "maze", run_root=run_root, ag_root=ag_root)
    assert result.returncode != 0
    assert "exactly one fresh induction report" in (result.stdout + result.stderr)


@pytest.mark.skipif(not HAS_MAZE, reason="maze release data is not present")
def test_fan_out_uses_bash_for_non_executable_script(tmp_path: Path) -> None:
    copied_scripts = tmp_path / "scripts"
    copied_scripts.mkdir()
    copied = copied_scripts / "run_v3_sweep.sh"
    shutil.copy2(SCRIPT, copied)
    shutil.copy2(REPO / "scripts" / "eval_budget.sh", copied_scripts / "eval_budget.sh")
    copied.chmod(0o644)

    result = _run(
        copied,
        "preflight",
        run_root=tmp_path / "run",
        envs="maze",
        ag_root=AG_SPLITS,
        balrog_root=BALROG_DATA,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[preflight] env=maze" in result.stdout


def test_unknown_env_is_rejected(tmp_path: Path) -> None:
    result = _run(
        SCRIPT,
        "preflight",
        run_root=tmp_path / "run",
        envs="not_an_env",
        ag_root=AG_SPLITS,
        balrog_root=BALROG_DATA,
    )
    assert result.returncode != 0
    assert "unknown env" in (result.stdout + result.stderr)
