"""Fast unit tests for Phase C cell plan and live dashboard HTTP serving (no training, no test seeds)."""
from __future__ import annotations

import csv
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.dashboard_server import DashboardData, _Handler
from experiments.run_phase_c import build_cell_plan


def test_phase_c_cell_plan_order_and_determinism():
    cells = build_cell_plan([0, 1, 2], ["stat_p1", "aba_p1"])
    # stat_p1 first: 15 cells, seed-major interleaving.
    first_15 = cells[:15]
    assert all(c["schedule"] == "stationary" for c in first_15)
    assert [c["seed"] for c in first_15] == [0] * 5 + [1] * 5 + [2] * 5
    assert [c["arm"] for c in first_15[:5]] == ["GAR1_frozen", "Pure_RuleBook_RLS", "Random", "MFEC", "no_surprise_no_consol"]
    # aba_p1 follows on same seeds.
    next_15 = cells[15:]
    assert all(c["schedule"] == "aba_switch" for c in next_15)
    assert next_15[0]["arm"] == "GAR1_frozen" and next_15[1]["arm"] == "no_surprise_no_consol"
    assert len({c["run_id"] for c in cells}) == len(cells)
    # Determinism
    assert build_cell_plan([0, 1, 2], ["stat_p1", "aba_p1"]) == cells


def _write_fixture_run(root: Path) -> Path:
    rd = root / "phaseC_pong_GAR1_frozen_stationary_s0"
    (rd / "live").mkdir(parents=True)
    meta = {
        "run_id": rd.name, "arm": "GAR1_frozen", "schedule": "stationary", "seed": 0, "env": "pong",
        "lens_sha256": "abc123def456", "shared_warmup_sha256": "warm12345678", "config_sha256": "cfg123456789",
        "git_commit": "deadbeef1234",
    }
    (rd / "run_meta.json").write_text(json.dumps(meta))
    (rd / "config_resolved.yaml").write_text("referee:\n  open_thresh: 9.51\n  close_thresh: 1.4\n")
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(rd / "live" / "train_frame.png")
    (rd / "live" / "status.json").write_text(json.dumps({
        "updated_at": 1.0, "live_raw_frames": 30000, "post_warmup_decisions": 7500,
        "ep_return_so_far": -10.0, "ep_decisions_so_far": 500, "last_action": 2, "mode": 0, "s_fast": 0.8,
        "beta": 0.5, "scorer_perm_id": 0, "recent_actions": [0, 1, 2],
    }))
    fields = ["budget_target_raw_frames", "budget_raw_frames", "decision_step", "eval_ep_idx", "eval_perm_id", "greedy_return"]
    with (rd / "eval_checkpoints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ep in range(5):
            w.writerow({"budget_target_raw_frames": 25000, "budget_raw_frames": 25004, "decision_step": 6250,
                        "eval_ep_idx": ep, "eval_perm_id": 0, "greedy_return": -21.0 + (1 if ep == 0 else 0)})
    with (rd / "episodes.csv").open("w", newline="") as f:
        ew = csv.DictWriter(f, fieldnames=["episode_idx", "agent_return", "raw_frames"])
        ew.writeheader()
        for e in range(25):
            ew.writerow({"episode_idx": e, "agent_return": -21.0 + (e % 2), "raw_frames": 3000 + e * 4})
    (rd / "metrics_steps.jsonl").write_text("\n".join(json.dumps({"post_warmup_raw_frames": i * 100, "s_fast": 0.5, "mode": 0}) for i in range(20)) + "\n")
    (rd / "switch_log.csv").write_text("total_decision_step,post_warmup_raw_frames,perm_id,perm,reason\n2000,0,0,[0, 1, 2, 3],initial_or_resume\n")
    matrix = {
        "active_cell_index": 0, "cells": [{"index": 0, "run_id": rd.name, "arm": "GAR1_frozen", "schedule": "stationary", "seed": 0, "status": "running"}],
        "counts_by_status": {"running": 1}, "frozen_config_sha256": "8353b4c5",
    }
    (root / "phase_c").mkdir(parents=True, exist_ok=True)
    (root / "phase_c" / "matrix_status.json").write_text(json.dumps(matrix))
    return rd


def test_dashboard_http_server_reads_only_files_and_blocks_traversal(tmp_path: Path):
    rd = _write_fixture_run(tmp_path)
    data = DashboardData(tmp_path)

    class H(_Handler):
        pass
    H.data = data
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            assert r.status == 200 and b"GAR-1 Live Pong Dashboard" in r.read()
        with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
            payload = json.loads(r.read())
        assert payload["selected"]["run_id"] == rd.name
        assert payload["selected"]["budgets"][0]["budget_target"] == 25000
        assert payload["selected"]["budgets"][0]["n_episodes"] == 5
        assert abs(payload["selected"]["budgets"][0]["mean"] - (-20.8)) < 1e-6
        assert payload["lens_check"]["all_consistent"] is True
        assert len(payload["selected"]["train_eps"]) == 25
        assert payload["selected"]["train_eps"][0][0] == 0
        # PNG serving works
        with urllib.request.urlopen(base + f"/file/{rd.name}/live/train_frame.png", timeout=5) as r:
            assert r.status == 200 and r.headers.get("Content-Type") == "image/png"
        # Path traversal is refused
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(base + "/file/../phase_c/matrix_status.json", timeout=5)
        assert ei.value.code in (400, 403, 404)
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
