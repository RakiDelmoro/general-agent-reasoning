"""Independent dataset integrity, leakage, and ground-truth cross-check validator.

Pure numpy + stdlib (runs in either .venv or .venv-gym).
Never used by any perception encoder.

Usage:
    .venv/bin/python -m perception.validate_dataset --dataset-dir results/p1/dataset
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED_DATA_KEYS = {
    "obs", "action", "reward", "next_obs", "terminated", "truncated", "episode_id", "step_in_episode",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(dataset_dir: str | Path) -> dict:
    d = Path(dataset_dir)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    splits = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    report: dict = {"checks": {}, "failures": []}

    def check(name: str, ok: bool, detail) -> None:
        report["checks"][name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            report["failures"].append(f"{name}: {detail}")

    with np.load(d / "data.npz") as dz:
        keys = set(dz.files)
        check("data_keys_exact", keys == EXPECTED_DATA_KEYS, sorted(keys))
        obs = dz["obs"]
        nobs = dz["next_obs"]
        act = dz["action"]
        rew = dz["reward"]
        term = dz["terminated"]
        trunc = dz["truncated"]
        eid = dz["episode_id"]
        step = dz["step_in_episode"]
        N = obs.shape[0]

        check("obs_shape_dtype", obs.shape == (N, 64, 64, 3) and obs.dtype == np.uint8, f"{obs.shape} {obs.dtype}")
        check("nobs_shape_dtype", nobs.shape == (N, 64, 64, 3) and nobs.dtype == np.uint8, f"{nobs.shape} {nobs.dtype}")
        check("scalars_finite_and_types",
              act.dtype == np.int64 and rew.dtype == np.float32 and term.dtype == bool and trunc.dtype == bool and np.isfinite(rew).all(),
              f"act={act.dtype} rew={rew.dtype} term={term.dtype} finite={np.isfinite(rew).all()}")
        check("action_range", bool(((act >= 0) & (act <= 3)).all()), f"min={int(act.min())} max={int(act.max())}")

        ep_ids_present = sorted(set(int(x) for x in np.unique(eid)))
        boundary_ok = True
        all_lens = []
        for ep in ep_ids_present:
            idx = np.where(eid == ep)[0]
            s = step[idx]
            t_ep = term[idx]
            tr_ep = trunc[idx]
            if not (np.array_equal(s, np.arange(len(idx))) and not (t_ep[:-1].any() or tr_ep[:-1].any()) and bool(t_ep[-1] or tr_ep[-1])):
                boundary_ok = False
            all_lens.append(len(idx))
        check("episode_step_contiguity_and_flags", boundary_ok, f"unique episodes={len(ep_ids_present)}, min/mean/max len={min(all_lens):.0f}/{np.mean(all_lens):.1f}/{max(all_lens)}")

        # Temporal overlap sanity: next_obs of non-terminal steps equals next row's obs (no reordered frames)
        nonterm_same_ep = (eid[:-1] == eid[1:]) & (~term[:-1]) & (~trunc[:-1])
        sub_idx = np.where(nonterm_same_ep)[0][::50]  # subsample for fast check (every 50th)
        exact_next = np.array_equal(nobs[sub_idx], obs[sub_idx + 1])
        check("next_obs_matches_next_observation", exact_next, f"checked {len(sub_idx)} subsampled non-terminal pairs")

    with np.load(d / "labels.npz") as lz:
        lkeys = set(lz.files)
        check("labels_separate_file_disjoint_keys", len(lkeys & EXPECTED_DATA_KEYS) == 0, f"label keys ({len(lkeys)}) disjoint from experience keys")
        check("labels_length_matches", all(lz[k].shape[0] == N for k in lkeys), f"N={N}")
        bp = lz["ball_present"]
        vel_valid = lz["vel_valid"]
        finite_labels = all(np.isfinite(lz[k]).all() for k in lkeys if lz[k].dtype == np.float32)
        check("labels_finite", finite_labels, f"finite={finite_labels}")

        # Split integrity
        tr_set, va_set, te_set = set(splits["train"]), set(splits["validation"]), set(splits["test"])
        all_set = tr_set | va_set | te_set
        disjoint = not (tr_set & va_set or tr_set & te_set or va_set & te_set)
        check("splits_disjoint_and_complete",
              disjoint and all_set == set(ep_ids_present) and len(tr_set) == 60 and len(va_set) == 16 and len(te_set) == 36,
              f"sizes=({len(tr_set)},{len(va_set)},{len(te_set)}), overlap={(tr_set & va_set) | (tr_set & te_set) | (va_set & te_set)}")

        # Policy diversity per split
        with open(d / "episodes.csv", newline="", encoding="utf-8") as f:
            erows = list(csv.DictReader(f))
        policy_by_split: dict[str, dict[str, int]] = {}
        for sp_name in ("train", "validation", "test"):
            sp_ids = {int(x) for x in splits[sp_name]}
            counts: dict[str, int] = {}
            for r in erows:
                if int(r["episode_id"]) in sp_ids:
                    counts[r["policy"]] = counts.get(r["policy"], 0) + 1
            policy_by_split[sp_name] = counts
        check("all_three_policies_present_in_every_split", all(len(v) == 3 for v in policy_by_split.values()), policy_by_split)

        # Ground-truth pixel-vs-RAM cross-checks on VALIDATION frames only (never fit on them)
        va_mask = np.isin(eid, np.array(sorted(va_set)))
        bp_px_agree_val = float((bp[va_mask] == lz["px_ball_detected"][va_mask]).mean())
        bp_px_agree_all = float((bp == lz["px_ball_detected"]).mean())
        check("ball_present_pixel_agreement", bp_px_agree_val >= 0.98 and bp_px_agree_all >= 0.98,
              f"validation={bp_px_agree_val:.5f}, all={bp_px_agree_all:.5f}")

        # Compare RAM-derived labels to independent sprite centroids on validation unoccluded frames (native units)
        both_ball = va_mask & bp & lz["px_ball_detected"]
        n_native = (lz["px_ball_x_64"][both_ball] + 0.5) * (160.0 / 64.0) - 0.5
        y_native = (lz["px_ball_y_64"][both_ball] + 0.5) * (210.0 / 64.0) - 0.5
        bx_native = (lz["ball_x_64"][both_ball] + 0.5) * (160.0 / 64.0) - 0.5
        by_native = (lz["ball_y_64"][both_ball] + 0.5) * (210.0 / 64.0) - 0.5
        med_err_x_nat = float(np.median(np.abs(n_native - bx_native)))
        med_err_y_nat = float(np.median(np.abs(y_native - by_native)))
        check("validation_ball_ram_vs_pixel_centroid_median_error",
              med_err_x_nat < 1.0 and med_err_y_nat < 1.0,
              f"median |dx|={med_err_x_nat:.4f} native px, |dy|={med_err_y_nat:.4f} native px (n={int(both_ball.sum())})")

        p_ok = va_mask & lz["px_our_paddle_ok"]
        oy_px_nat = (lz["px_our_paddle_y_64"][p_ok] + 0.5) * (210.0 / 64.0) - 0.5
        oy_ram_nat = (lz["our_paddle_y_64"][p_ok] + 0.5) * (210.0 / 64.0) - 0.5
        med_err_our_paddle_nat = float(np.median(np.abs(oy_px_nat - oy_ram_nat)))
        check("validation_our_paddle_label_accuracy", med_err_our_paddle_nat < 1.0, f"median |dy|={med_err_our_paddle_nat:.4f} native px")

        # Velocity target sanity: strictly causal (t vs t-1 within episode), never teleport across serve
        check("vel_valid_only_when_ball_in_play", bool((bp[vel_valid]).all()), f"vel_valid count={int(vel_valid.sum())} ({100*vel_valid.mean():.1f}%)")
        max_vx = float(np.max(np.abs(lz["vx_64"][vel_valid]))) if vel_valid.any() else 0.0
        max_vy = float(np.max(np.abs(lz["vy_64"][vel_valid]))) if vel_valid.any() else 0.0
        check("velocity_targets_have_no_serve_teleports", max_vx < 20.0 and max_vy < 20.0,
              f"max |vx|={max_vx:.2f}, max |vy|={max_vy:.2f} px per decision interval on vel_valid frames")
        check("velocity_zero_when_invalid", bool(np.all(lz["vx_64"][~vel_valid] == 0) and np.all(lz["vy_64"][~vel_valid] == 0)),
              "vx, vy explicitly zeroed on invalid/masked frames")

        # Target distributions per split (sanity that position coverage is broad)
        dist = {}
        for sp_name in ("train", "validation", "test"):
            sp_mask = np.isin(eid, np.array(sorted(splits[sp_name])))
            m = sp_mask & bp
            oy_all = lz["our_paddle_y_64"][sp_mask]
            dist[sp_name] = {
                "n_ball_in_play": int(m.sum()),
                "ball_x_64_mean_std": [round(float(lz["ball_x_64"][m].mean()), 2), round(float(lz["ball_x_64"][m].std()), 2)],
                "ball_y_64_mean_std": [round(float(lz["ball_y_64"][m].mean()), 2), round(float(lz["ball_y_64"][m].std()), 2)],
                "our_paddle_y_64_all_mean_std": [round(float(oy_all.mean()), 2), round(float(oy_all.std()), 2)],
            }
        report["split_target_distributions"] = dist

    # Checksum integrity vs manifest
    data_sha = sha256_file(d / "data.npz")
    labels_sha = sha256_file(d / "labels.npz")
    check("manifest_checksums_match", data_sha == manifest["data_npz_sha256"] and labels_sha == manifest["labels_npz_sha256"],
          f"data match={data_sha == manifest['data_npz_sha256']}, labels match={labels_sha == manifest['labels_npz_sha256']}")
    check("train_only_label_calibration_residuals", all(v["mae_native_px"] < 0.5 for v in manifest["label_calibration_train_only"].values()),
          {k: round(v["mae_native_px"], 4) for k, v in manifest["label_calibration_train_only"].items()})

    report["data_sha256"] = data_sha
    report["labels_sha256"] = labels_sha
    report["splits_sha256"] = manifest["splits_json_sha256"]
    report["passed"] = len(report["failures"]) == 0
    (d / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="results/p1/dataset")
    args = p.parse_args()
    rep = validate(args.dataset_dir)
    for name, info in rep["checks"].items():
        print(f"[{'PASS' if info['passed'] else 'FAIL'}] {name}: {info['detail']}")
    print("overall passed:", rep["passed"])
    if not rep["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
