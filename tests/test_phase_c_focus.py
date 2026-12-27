from __future__ import annotations

import json
from pathlib import Path

from experiments.dashboard_server import load_combined_matrix
from experiments.run_phase_c_focus import build_focus_cells, find_completed_run


def _mk_run(root: Path, name: str, arm: str, schedule: str, seed: int, completed: bool, invalid: bool = False):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_meta.json").write_text(json.dumps({
        "arm": arm, "schedule": schedule, "seed": seed, "env": "pong",
    }))
    (d / "summary.json").write_text(json.dumps({
        "status": "completed" if completed else "running", "post_warmup_raw_frames": 250000,
    }))
    if invalid:
        (d / "INVALID_REASON.txt").write_text("invalid test")
    return d


def test_focus_cells_match_predeclared_plan():
    cells = build_focus_cells()
    assert len(cells) == 12
    # First 8: H1 core stationary on seeds 1 and 2, four core arms each.
    for i in range(8):
        assert cells[i]["schedule"] == "stationary"
        assert cells[i]["seed"] == (1 if i < 4 else 2)
        assert cells[i]["arm"] in ("GAR1_frozen", "Pure_RuleBook_RLS", "MFEC", "Random")
    # Last 4: H2 aba_switch on seeds 0 and 1.
    for i in range(8, 12):
        assert cells[i]["schedule"] == "aba_switch"
        assert cells[i]["seed"] == (0 if i < 10 else 1)
        assert cells[i]["arm"] in ("GAR1_frozen", "no_surprise_no_consol")


def test_find_completed_run_skips_invalid_and_finds_suffix(tmp_path: Path):
    _mk_run(tmp_path, "phaseC_pong_GAR1_frozen_stationary_s0", "GAR1_frozen", "stationary", 0, completed=True, invalid=True)
    good = _mk_run(tmp_path, "phaseC_pong_GAR1_frozen_stationary_s0_r1", "GAR1_frozen", "stationary", 0, completed=True)
    found = find_completed_run(tmp_path, "GAR1_frozen", "stationary", 0)
    assert found == good
    assert find_completed_run(tmp_path, "MFEC", "stationary", 5) is None


def test_load_combined_matrix_reconciles_suffix_and_stale_running(tmp_path: Path):
    _mk_run(tmp_path, "phaseC_pong_GAR1_frozen_stationary_s0_r1", "GAR1_frozen", "stationary", 0, completed=True)
    running_live = _mk_run(tmp_path, "phaseC_pong_no_surprise_no_consol_stationary_s0", "no_surprise_no_consol", "stationary", 0, completed=False)
    import time
    (running_live / "live").mkdir(exist_ok=True)
    (running_live / "live" / "status.json").write_text(json.dumps({"updated_at": time.perf_counter(), "live_raw_frames": 90000}))

    (tmp_path / "phase_c").mkdir()
    (tmp_path / "phase_c" / "matrix_status.json").write_text(json.dumps({
        "wall_cap_min": 225, "elapsed_min": 80, "frozen_config_sha256": "abc",
        "cells": [
            {"arm": "GAR1_frozen", "schedule": "stationary", "seed": 0, "status": "completed", "run_id": "phaseC_pong_GAR1_frozen_stationary_s0"},
            {"arm": "no_surprise_no_consol", "schedule": "stationary", "seed": 0, "status": "running", "run_id": running_live.name},
            {"arm": "MFEC", "schedule": "stationary", "seed": 2, "status": "pending"},
        ],
        "counts_by_status": {"completed": 1, "running": 1, "pending": 1},
    }))
    # No focus file yet -> falls back to w1 and reconciles suffix run_id.
    m = load_combined_matrix(tmp_path)
    assert m is not None
    by_arm = {c["arm"]: c for c in m["cells"]}
    assert by_arm["GAR1_frozen"]["status"] == "completed"
    assert by_arm["GAR1_frozen"]["run_id"].endswith("_r1")
    assert by_arm["no_surprise_no_consol"]["status"] == "running"

    # With focus file active, stale non-live running flips to pending once live file ages.
    (tmp_path / "phase_c_focus").mkdir()
    (tmp_path / "phase_c_focus" / "matrix_status.json").write_text(json.dumps({
        "wall_cap_min": 205, "elapsed_min": 1, "frozen_config_sha256": "abc",
        "cells": [{"arm": "GAR1_frozen", "schedule": "stationary", "seed": 1, "status": "running", "run_id": "nonexistent"}],
        "counts_by_status": {"running": 1},
    }))
    m2 = load_combined_matrix(tmp_path)
    assert m2["active_cell_index"] is not None
    assert m2["cells"][m2["active_cell_index"]]["arm"] == "no_surprise_no_consol"
    statuses = {(c["arm"], c["seed"]): c["status"] for c in m2["cells"]}
    assert statuses[("GAR1_frozen", 1)] == "pending"
    assert statuses[("GAR1_frozen", 0)] == "completed"
