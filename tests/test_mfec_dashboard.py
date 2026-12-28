"""Unit tests for the live MFEC dashboard aggregation logic (reads only provided log files)."""
from __future__ import annotations

import json

import pytest

import experiments.p1.live_mfec_dashboard as dash


def test_dashboard_aggregates_only_complete_five_episode_seed_means(tmp_path, monkeypatch):
    base = tmp_path / "base"
    runs = base / "runs"
    live = base / "live"
    runs.mkdir(parents=True)
    live.mkdir()
    monkeypatch.setattr(dash, "BASE_OUT", base)
    monkeypatch.setattr(dash, "RUNS_DIR", runs)
    monkeypatch.setattr(dash, "LIVE_DIR", live)
    monkeypatch.setattr(dash, "FROZEN_DIR", tmp_path / "no_configs")

    # Run A complete with 1 seed: 5 evals mean = (-21 + -20 + -19 + -18 + -17)/5 = -19.0
    rdir = runs / "MFEC_Lens_Bk_seed0"
    rdir.mkdir()
    (rdir / "summary.json").write_text(json.dumps({
        "greedy_by_budget_mean_over_5eps": {"25000": -19.0},
        "greedy_by_budget_all_eps": {"25000": [-21, -20, -19, -18, -17]},
    }))
    (rdir / "episodes.csv").write_text(
        "episode_idx,decision_step,raw_frames_post_warmup,episode_return,episode_decisions\n"
        "1,100,400,-20.0,100\n2,200,800,-18.0,100\n"
    )

    # Run B incomplete (no summary.json), partial eval CSV with 3 episodes (<5) -> must NOT enter mean table
    rdir_b = runs / "MFEC_Spatial_C8x8_seed1"
    rdir_b.mkdir()
    (rdir_b / "eval_checkpoints.csv").write_text(
        "budget_raw_frames,decision_step,eval_ep_idx,eval_seed,greedy_return,episode_decisions,raw_frames_eval,reached_terminal\n"
        "25000,5000,0,7000,-5.0,200,800,True\n"
        "25000,5000,1,7001,-6.0,200,800,True\n"
        "25000,5000,2,7002,-4.0,200,800,True\n"
    )
    (rdir_b / "episodes.csv").write_text(
        "episode_idx,decision_step,raw_frames_post_warmup,episode_return,episode_decisions\n"
        "1,100,400,-21.0,100\n"
    )

    st = dash.collect_state()
    table = {r["arm"]: r["budgets"] for r in st["summary_table"]}
    assert table["MFEC_Lens_Bk"]["25000"]["n"] == 1
    assert table["MFEC_Lens_Bk"]["25000"]["mean"] == pytest.approx(-19.0)
    assert table["MFEC_Spatial_C8x8"]["25000"]["n"] == 0
    assert table["MFEC_Spatial_C8x8"]["25000"]["mean"] is None
    # Partial live runs still surface in training curves and recent episodes
    assert "MFEC_Spatial_C8x8" in st["train_curves"]
