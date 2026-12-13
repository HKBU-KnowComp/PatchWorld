"""Focused, no-network tests for the development-only RQ3 smoke helpers."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/pilot_rq3.py"


def _load_pilot():
    spec = importlib.util.spec_from_file_location("pilot_rq3", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


pilot = _load_pilot()


_HAS_FROZEN_MAZE_ARTIFACTS = pilot.MANIFEST_FILE.exists() and pilot.TASK_FILE.exists()


@pytest.mark.skipif(
    not _HAS_FROZEN_MAZE_ARTIFACTS,
    reason="Requires downloaded Frozen Maze artifacts (bash scripts/download_data.sh)",
)
def test_dev_tasks_are_val_select_and_pool_hash_matches_manifest():
    meta = pilot.validate_dev_tasks([54, 55])
    assert meta["pool_sha256"] == "9de9d4c38efe991b4df2d9c43819a296060eeff88b3ecc097a2a9f0c4a14ff47"
    assert meta["split"] == "val_select"
    assert meta["test_split_read"] is False
    assert meta["task_identities"]["54"]["split"] == "controller_dev"
    assert meta["task_identities"]["55"]["split"] == "controller_dev"


@pytest.mark.skipif(
    not _HAS_FROZEN_MAZE_ARTIFACTS,
    reason="Requires downloaded Frozen Maze artifacts (bash scripts/download_data.sh)",
)
def test_locked_test_task_is_rejected():
    with pytest.raises(pilot.SmokeError, match="not in val_select"):
        pilot.validate_dev_tasks([72])


def test_v2_sidecar_is_rejected_before_any_session(tmp_path):
    model = tmp_path / "model.py"
    model.write_text("", encoding="utf-8")
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text('{"version": "belief_residual_v2"}', encoding="utf-8")
    args = argparse.Namespace(
        rq12_report=None,
        model_path=str(model),
        belief_sidecar=str(sidecar),
        allow_missing_sidecar=False,
    )
    with pytest.raises(pilot.SmokeError, match="do not reuse v2-format sidecars"):
        pilot.resolve_model_inputs(args)


def test_smoke_parse_rejects_duplicate_tasks():
    with pytest.raises(pilot.SmokeError, match="duplicate task ids"):
        pilot._parse_tasks("54,54")
