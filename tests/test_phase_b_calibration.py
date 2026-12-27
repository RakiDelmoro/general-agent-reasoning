"""Unit tests for pre-declared Phase B calibration rules (fast, no env workers)."""
import pytest

from gar.core.config import default_config, validate_config
from experiments.calibrate import (
    ValidationABASchedule,
    apply_candidate,
    assert_validation_seeds,
    build_candidate_grid,
    make_no_surprise_twin,
    select_frozen_candidate,
    select_surprise_on_pair,
)


def test_validation_seed_firewall():
    assert_validation_seeds([101, 102, 103])
    for bad in ([0], [1], [101, 2]):
        with pytest.raises(ValueError):
            assert_validation_seeds(bad)


def test_validation_schedule_and_grid_rules():
    vs1 = ValidationABASchedule(101)
    vs1b = ValidationABASchedule(101)
    assert vs1.t1 == vs1b.t1 and 6000 <= vs1.t1 < 8000
    p_before, pid_b = vs1.perm_at(vs1.t1 - 1)
    p_at, pid_a = vs1.perm_at(vs1.t1)
    assert p_before == [0, 1, 2, 3] and pid_b == 0
    assert p_at == [0, 1, 3, 2] and pid_a == 1

    grid = build_candidate_grid(q99=3.1, q995=4.2, d1_p50=0.08)
    assert len(grid) == 8
    assert grid[0]["open_thresh"] == 2.5 and grid[0]["close_thresh"] == 1.4 and grid[0]["tau_close"] == 0.1
    for g in grid:
        assert g["close_thresh"] < g["open_thresh"]
        assert 0.02 <= g["tau_close"] <= 0.1
    assert grid[1]["tau_close"] != grid[0]["tau_close"]

    cfg_on = apply_candidate(default_config(), grid[3])
    assert cfg_on["referee"]["open_thresh"] == grid[3]["open_thresh"]
    assert cfg_on["policy"]["tau_close"] == grid[3]["tau_close"]
    twin = make_no_surprise_twin(cfg_on)
    assert twin["referee"]["use_surprise_plasticity"] is False
    assert twin["policy"]["tau_close"] == cfg_on["policy"]["tau_close"]
    assert twin["memory"]["alpha_surprise"] == cfg_on["memory"]["alpha_surprise"]
    validate_config(twin)


def test_shortlist_and_final_selection_honesty():
    # All pass <2%: picks lowest and highest among passers (not middle).
    screen = [
        {"grid_index": 0, "surprise_time_pct": 1.9},
        {"grid_index": 1, "surprise_time_pct": 0.2},
        {"grid_index": 2, "surprise_time_pct": 3.5},
        {"grid_index": 3, "surprise_time_pct": 1.1},
    ]
    a, b, trace = select_surprise_on_pair(screen)
    assert (a, b) == (1, 0)
    assert trace["n_eligible_below_2pct"] == 3

    # One eligible (0.4%) plus closer-to-1% filler: picks 0.4% first, then 2.2% (dist 1.2 < others).
    screen_one = [
        {"grid_index": 0, "surprise_time_pct": 10.0},
        {"grid_index": 1, "surprise_time_pct": 2.2},
        {"grid_index": 2, "surprise_time_pct": 5.0},
        {"grid_index": 3, "surprise_time_pct": 0.4},
    ]
    a1, b1, trace1 = select_surprise_on_pair(screen_one)
    assert (a1, b1) == (3, 1) and trace1["n_eligible_below_2pct"] == 1

    # None pass <2%: picks 2 closest to 1% midpoint (2.2% dist 1.2, 4.5% dist 3.5), distinct indices.
    screen_bad = [
        {"grid_index": 0, "surprise_time_pct": 10.0},
        {"grid_index": 1, "surprise_time_pct": 2.2},
        {"grid_index": 2, "surprise_time_pct": 4.5},
        {"grid_index": 3, "surprise_time_pct": 5.0},
    ]
    a2, b2, trace2 = select_surprise_on_pair(screen_bad)
    assert {a2, b2} == {1, 2}
    assert trace2["n_eligible_below_2pct"] == 0

    # Final rule never claims supported when Surprise ON fails to beat OFF or fails <2% alarm guard.
    cands = [
        {"grid_index": 1, "stage2_surprise_pct": 1.0, "mean_paired_delta": -0.5},
        {"grid_index": 3, "stage2_surprise_pct": 2.4, "mean_paired_delta": 4.0},
    ]
    res = select_frozen_candidate(cands)
    assert res["h2_validation_status"] == "NOT_SUPPORTED_ON_VALIDATION"
    assert res["chosen_grid_index"] == 1  # lowest stationary Surprise % fallback

    cands_supported = [
        {"grid_index": 1, "stage2_surprise_pct": 0.8, "mean_paired_delta": 1.2},
        {"grid_index": 3, "stage2_surprise_pct": 1.1, "mean_paired_delta": 2.5},
    ]
    res2 = select_frozen_candidate(cands_supported)
    assert res2["h2_validation_status"] == "SUPPORTED_ON_VALIDATION"
    assert res2["chosen_grid_index"] == 3
