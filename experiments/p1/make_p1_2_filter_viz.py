"""Visualize the 16 frozen GAR Sensory Lens filters and spatial responses using TRAIN frames ONLY.

Outputs docs/research/figures/p1_2_filters_and_response_maps.png.
Scorer ground-truth ball position is drawn only as a visual reference for humans;
it is never given to the lens or any encoder.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gar.core.adapters import gray_to_uint8, rgb_to_gray
from perception.representations import SensoryLensEncoder, SpatialSensoryEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = REPO_ROOT / "results" / "p1" / "dataset"
OUT_PNG = REPO_ROOT / "docs" / "research" / "figures" / "p1_2_filters_and_response_maps.png"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads((DATASET_DIR / "splits.json").read_text())
    train_ids = np.asarray(splits["train"], dtype=np.int64)
    train_mask = np.isin(np.load(DATASET_DIR / "data.npz")["episode_id"], train_ids)

    with np.load(DATASET_DIR / "data.npz") as dz:
        obs_tr = dz["obs"][train_mask]
        nobs_tr = dz["next_obs"][train_mask]
        act_tr = dz["action"][train_mask]
        r_tr = dz["reward"][train_mask]
        t_tr = dz["terminated"][train_mask]
        tr_tr = dz["truncated"][train_mask]
        eid_tr = dz["episode_id"][train_mask]
    with np.load(DATASET_DIR / "labels.npz") as lz:
        bp_tr = lz["ball_present"][train_mask]
        bx_tr = lz["ball_x_64"][train_mask]
        by_tr = lz["ball_y_64"][train_mask]

    lens_enc = SensoryLensEncoder("B_f", device=device)
    n_warm = 2000
    gray_t = gray_to_uint8(rgb_to_gray(obs_tr[:n_warm], device=device)).cpu().numpy()
    gray_next = gray_to_uint8(rgb_to_gray(nobs_tr[:n_warm], device=device)).cpu().numpy()
    lens_enc.fit_on_transition_grays(
        gray_t, act_tr[:n_warm], r_tr[:n_warm], gray_next, t_tr[:n_warm], tr_tr[:n_warm], max_steps=n_warm,
    )
    print(f"Train-only lens sha256: {lens_enc.lens_sha256()}")
    F = lens_enc.lens.F.detach().cpu().numpy()  # [16, 64]

    ep0 = int(eid_tr[0])
    idx_ep0 = np.where((eid_tr == ep0) & bp_tr)[0]
    picks = [int(idx_ep0[len(idx_ep0) // 5]), int(idx_ep0[len(idx_ep0) // 2]), int(idx_ep0[4 * len(idx_ep0) // 5])]

    spatial_enc = SpatialSensoryEncoder("C_8x8", device=device)
    spatial_enc.lens.load_state_dict(lens_enc.state_dict()["lens"])
    bins8 = spatial_enc.bin_slices(8)

    fig = plt.figure(figsize=(18, 15), constrained_layout=True)
    gs = fig.add_gridspec(6, 8, height_ratios=[0.8, 0.8, 0.22, 1.15, 1.15, 1.15])
    for i in range(16):
        r, c = divmod(i, 8)
        ax = fig.add_subplot(gs[r, c])
        filt = F[i].reshape(8, 8)
        m = max(abs(float(filt.min())), abs(float(filt.max())), 1e-6)
        ax.imshow(filt, cmap="RdBu_r", vmin=-m, vmax=m)
        ax.set_title(f"Filter {i}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    ax_txt = fig.add_subplot(gs[2, :])
    ax_txt.axis("off")
    ax_txt.text(
        0.0, 0.5,
        "Top two rows: the 16 frozen 8×8 filters F (top-8 PCA + top-8 slow-feature eigenvectors of contrast-normalized 8×8 patches).\n"
        "Each filter responds on a 15×15 patch grid (stride 4 px on 64×64 image). Green circle = scorer ground-truth ball position "
        "drawn ONLY for human reference — never input to the lens.",
        fontsize=11, va="center",
    )

    show_filters = [0, 3, 7, 11]
    for row_idx, pick in enumerate(picks):
        img = obs_tr[pick]
        gray = rgb_to_gray(img, device)
        resp = spatial_enc.unpooled_resp_from_gray(gray.unsqueeze(0))[0].cpu().numpy()

        ax_img = fig.add_subplot(gs[3 + row_idx, 0])
        ax_img.imshow(gray.cpu().numpy(), cmap="gray")
        ax_img.scatter([bx_tr[pick]], [by_tr[pick]], s=70, facecolors="none", edgecolors="lime", linewidths=2)
        ax_img.set_title(f"Train gray frame\nep {int(eid_tr[pick])}, bx={bx_tr[pick]:.1f}, by={by_tr[pick]:.1f}", fontsize=9)
        ax_img.set_xticks([]); ax_img.set_yticks([])

        ax_b = fig.add_subplot(gs[3 + row_idx, 1])
        bf = lens_enc.lens.f_tilde(gray).cpu().numpy().reshape(16, 4, 4)
        ax_b.imshow(bf[show_filters[0]], cmap="viridis")
        ax_b.set_title(f"B_f 4×4 bins (F[{show_filters[0]}])", fontsize=9)
        ax_b.set_xticks([]); ax_b.set_yticks([])

        for j, fidx in enumerate(show_filters):
            ax = fig.add_subplot(gs[3 + row_idx, 2 + j])
            ax.imshow(resp[fidx], cmap="inferno", extent=[-4, 68, 68, -4])
            ax.scatter([bx_tr[pick]], [by_tr[pick]], s=60, facecolors="none", edgecolors="lime", linewidths=1.8)
            ax.set_title(f"F[{fidx}] unpooled 15×15", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

        ax_u = fig.add_subplot(gs[3 + row_idx, 6])
        ax_u.imshow(resp[15], cmap="inferno", extent=[-4, 68, 68, -4])
        ax_u.scatter([bx_tr[pick]], [by_tr[pick]], s=60, facecolors="none", edgecolors="lime", linewidths=1.8)
        ax_u.set_title("F[15] unpooled 15×15", fontsize=9)
        ax_u.set_xticks([]); ax_u.set_yticks([])

        grid8 = np.array([[resp[0, r0:r1, c0:c1].mean() for c0, c1 in bins8] for r0, r1 in bins8])
        ax_c = fig.add_subplot(gs[3 + row_idx, 7])
        ax_c.imshow(grid8, cmap="inferno", extent=[-4, 68, 68, -4])
        ax_c.scatter([bx_tr[pick]], [by_tr[pick]], s=60, facecolors="none", edgecolors="lime", linewidths=1.8)
        ax_c.set_title("F[0] pooled to 8×8 bins", fontsize=9)
        ax_c.set_xticks([]); ax_c.set_yticks([])

    fig.suptitle("GAR Sensory Lens: frozen 8×8 filters and spatial responses (Train frames only)", fontsize=15)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
