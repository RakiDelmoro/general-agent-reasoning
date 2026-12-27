"""Dashboard reading ONLY files under results/ (CSV/JSONL/saved PNGs); never simulates data."""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: Path, max_rows: int = 20000) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if len(rows) >= max_rows:
                    break
    return rows


def render_dashboard(results_root: Path, out_html: Path) -> Path:
    results_root = Path(results_root)
    out_html = Path(out_html)
    assets = out_html.parent / (out_html.stem + "_assets")
    assets.mkdir(parents=True, exist_ok=True)

    runs = []
    for d in sorted(results_root.iterdir() if results_root.exists() else []):
        if d.is_dir() and (d / "run_meta.json").exists():
            meta = json.loads((d / "run_meta.json").read_text())
            runs.append((d, meta))

    # 1. Greedy eval curves grouped by arm+schedule, mean +/- std across seeds at each budget.
    groups = defaultdict(list)
    for d, meta in runs:
        rows = _read_csv(d / "eval_checkpoints.csv")
        if not rows:
            continue
        by_b: dict[float, list[float]] = defaultdict(list)
        for r in rows:
            try:
                by_b[float(r["budget_target_raw_frames"])].append(float(r["greedy_return"]))
            except (KeyError, ValueError):
                pass
        if by_b:
            groups[(meta.get("env"), meta.get("arm"), meta.get("schedule"))].append(
                (sorted(by_b.keys()), [float(np.mean(by_b[b])) for b in sorted(by_b.keys())])
            )
    fig, ax = plt.subplots(figsize=(10, 5))
    for (env, arm, sch), series_list in sorted(groups.items(), key=lambda x: str(x[0])):
        xs = series_list[0][0]
        if len(series_list[0][0]) < 1:
            continue
        # Align on union of budgets present in all seeds of group.
        common_b = set(series_list[0][0])
        for bx, _ in series_list[1:]:
            common_b &= set(bx)
        if not common_b:
            continue
        common_b = sorted(common_b)
        means = []
        for b in common_b:
            vals = []
            for bx, my in series_list:
                vals.append(my[bx.index(b)])
            means.append(vals)
        mu = [np.mean(v) for v in means]
        sd = [np.std(v) for v in means]
        line = ax.plot(common_b, mu, marker="o", label=f"{env}/{arm}/{sch}")[0]
        ax.fill_between(common_b, np.array(mu) - np.array(sd), np.array(mu) + np.array(sd), alpha=0.15, color=line.get_color())
    ax.set_xlabel("Post-warm-up raw frames (nominal checkpoint)")
    ax.set_ylabel("Greedy episode return (mean ± std across seeds)")
    ax.set_title("Greedy evaluation curves from logged eval_checkpoints.csv")
    if groups:
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    eval_png = assets / "eval_curves.png"
    fig.savefig(eval_png, dpi=110)
    plt.close(fig)

    # 2. s_fast and Surprise spans + chapter markers from real event logs (first 4 runs).
    fig, axes = plt.subplots(min(4, max(1, len(runs))), 1, figsize=(10, 3 * min(4, max(1, len(runs)))), squeeze=False)
    plotted = 0
    obs_imgs_html = []
    for d, meta in runs:
        rows = _read_jsonl(d / "metrics_steps.jsonl")
        if not rows:
            continue
        if plotted < 4:
            ax = axes[plotted][0]
            xs = [r["post_warmup_raw_frames"] for r in rows]
            ys = [r["s_fast"] for r in rows]
            ax.plot(xs, ys, lw=0.8, label="s_fast")
            # Surprise spans: consecutive logged points with mode==1.
            in_span = False
            start_x = xs[0]
            for r, x in zip(rows, xs):
                if r["mode"] == 1 and not in_span:
                    in_span, start_x = True, x
                elif r["mode"] != 1 and in_span:
                    ax.axvspan(start_x, x, color="tab:red", alpha=0.2)
                    in_span = False
            for r in rows:
                if r.get("chapter_opened"):
                    ax.axvline(r["post_warmup_raw_frames"], color="tab:purple", ls="--", lw=1)
            ax.set_title(f"s_fast + Surprise spans (pink) + chapter tags (purple): {d.name}")
            ax.set_xlabel("Post-warm-up raw frames")
            plotted += 1
        for p in sorted((d / "frames").glob("*.png"))[:3] if (d / "frames").exists() else []:
            b64 = base64.b64encode(p.read_bytes()).decode()
            obs_imgs_html.append(
                f'<figure style="display:inline-block;margin:4px"><img src="data:image/png;base64,{b64}" width="128">'
                f"<figcaption>observed frames: {html.escape(d.name)} / {html.escape(p.name)}</figcaption></figure>"
            )
        if plotted >= 4 and obs_imgs_html:
            break
    for ax in list(axes.flat)[plotted:]:
        ax.axis("off")
    fig.tight_layout()
    sfast_png = assets / "sfast_events.png"
    fig.savefig(sfast_png, dpi=110)
    plt.close(fig)

    # Training episode returns table summary.
    ep_rows_html = []
    for d, meta in runs[:30]:
        eps = _read_csv(d / "episodes.csv")
        returns = [float(r["agent_return"]) for r in eps if r.get("agent_return")]
        last_r = float(np.mean(returns[-10:])) if returns else float("nan")
        ep_rows_html.append(
            f"<tr><td>{html.escape(d.name)}</td><td>{html.escape(str(meta.get('arm')))}</td>"
            f"<td>{len(eps)}</td><td>{last_r:.3f}</td></tr>"
        )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>GAR-1 Live Experiment Dashboard</title></head><body>
<h1>GAR-1 Experiment Dashboard</h1>
<p>Generated solely from logged files in <code>{html.escape(str(results_root))}</code>. Auto-refreshes every 30s.</p>
<h2>Greedy eval curves</h2><img src="{html.escape(eval_png.name)}" width="900">
<h2>Training return (last 10 episodes mean)</h2>
<table border="1"><tr><th>Run</th><th>Arm</th><th>Episodes</th><th>Mean last-10 return</th></tr>{''.join(ep_rows_html)}</table>
<h2>Surprise diagnostics</h2><img src="{html.escape(sfast_png.name)}" width="900">
<h2>observed frames</h2><div>{''.join(obs_imgs_html) or 'No saved observed frames yet.'}</div>
</body></html>"""
    # Fix relative asset paths relative to out_html location.
    rel_assets = assets.relative_to(out_html.parent).as_posix()
    doc = doc.replace(f'src="{eval_png.name}"', f'src="{rel_assets}/{eval_png.name}"')
    doc = doc.replace(f'src="{sfast_png.name}"', f'src="{rel_assets}/{sfast_png.name}"')
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "dashboard.html"))
    p.add_argument("--watch-seconds", type=float, default=0.0, help="0 = render once and exit")
    p.add_argument("--serve", action="store_true", help="Run live HTTP dashboard server (reads results/ only)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.serve:
        from experiments.dashboard_server import serve_dashboard
        serve_dashboard(Path(args.results_root), host=args.host, port=args.port)
        return 0
    out = render_dashboard(Path(args.results_root), Path(args.out))
    print(out)
    if args.watch_seconds > 0:
        import time
        while True:
            time.sleep(args.watch_seconds)
            render_dashboard(Path(args.results_root), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
