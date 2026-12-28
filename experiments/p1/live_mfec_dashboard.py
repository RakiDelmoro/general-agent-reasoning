"""Live localhost dashboard for online MFEC-on-Pong perception validation.

Reads ONLY real files produced by run_mfec_validation.py:
  - results/perception/mfec_validation/live/{status.json, train_latest.png, eval_latest.png, eval_live.json}
  - results/perception/mfec_validation/orchestrator_status.json
  - results/perception/mfec_validation/runs/<arm>_seed<S>/{summary.json, eval_checkpoints.csv, episodes.csv}
  - configs/perception/mfec_frozen_*.yaml (for frozen hyperparameter display)

Never generates simulated arrays. Serves on http://127.0.0.1:8765 (and port-forwarded WSL localhost).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BASE_OUT = REPO_ROOT / "results" / "perception" / "mfec_validation"
RUNS_DIR = BASE_OUT / "runs"
LIVE_DIR = BASE_OUT / "live"
FROZEN_DIR = REPO_ROOT / "configs" / "perception"

ARM_COLORS = {
    "MFEC_Lens_Bk": "#38bdf8",
    "MFEC_Raw_A16": "#94a3b8",
    "MFEC_Spatial_C8x8": "#a78bfa",
    "MFEC_Stock": "#f59e0b",
}


def safe_json(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_state() -> dict:
    status = safe_json(LIVE_DIR / "status.json") or {}
    eval_live = safe_json(LIVE_DIR / "eval_live.json") or {}
    orch = safe_json(BASE_OUT / "orchestrator_status.json") or {}

    frozen_params = {}
    if FROZEN_DIR.is_dir():
        for f in sorted(FROZEN_DIR.glob("mfec_frozen_*.yaml")):
            try:
                d = yaml.safe_load(f.read_text(encoding="utf-8"))
                frozen_params[d["arm"]] = {"merge_dist": d["merge_dist"], "sigma_k": d["sigma_k"]}
            except Exception:
                pass

    budgets = [25000, 50000, 100000, 250000]
    arms = ["MFEC_Lens_Bk", "MFEC_Raw_A16", "MFEC_Spatial_C8x8", "MFEC_Stock"]
    greedy = {a: {str(b): [] for b in budgets} for a in arms}
    train_curves = {}
    recent_episodes = {}
    contact_sheets = {}

    if RUNS_DIR.is_dir():
        for rdir in sorted(RUNS_DIR.iterdir()):
            if not rdir.is_dir():
                continue
            # Parse arm and seed from directory name (arm names may contain underscores)
            found_arm = None
            found_seed = None
            for a in arms:
                if rdir.name.startswith(a + "_seed"):
                    found_arm = a
                    found_seed = int(rdir.name.split("_seed")[-1])
                    break
            if not found_arm:
                continue

            # Completed summaries
            sj = safe_json(rdir / "summary.json")
            if sj:
                for b, mean_val in sj.get("greedy_by_budget_mean_over_5eps", {}).items():
                    if b in greedy[found_arm]:
                        greedy[found_arm][b].append({"seed": found_seed, "mean": mean_val})
                # Summary per-episode training curve means per 20k bucket
                ep_csv = rdir / "episodes.csv"
                pts = []
                if ep_csv.is_file():
                    with open(ep_csv, newline="", encoding="utf-8") as f:
                        for row in csv.DictReader(f):
                            try:
                                pts.append((int(row["raw_frames_post_warmup"]), float(row["episode_return"])))
                            except Exception:
                                pass
                # Bin training episode returns into 10k-frame windows for clean curves
                binned: dict[int, list[float]] = {}
                for raw, ret in pts:
                    w = (raw // 10_000) * 10_000
                    binned.setdefault(w, []).append(ret)
                train_curves.setdefault(found_arm, {})[str(found_seed)] = [
                    {"raw": w + 5000, "ret": sum(v) / len(v), "n": len(v)} for w, v in sorted(binned.items())
                ]

            # Live in-progress run partial data (no summary.json yet)
            else:
                ep_csv = rdir / "episodes.csv"
                if ep_csv.is_file():
                    recent = []
                    with open(ep_csv, newline="", encoding="utf-8") as f:
                        for row in csv.DictReader(f):
                            try:
                                recent.append({"raw": int(row["raw_frames_post_warmup"]), "ret": float(row["episode_return"]), "ep": int(row["episode_idx"])})
                            except Exception:
                                pass
                    if recent:
                        recent_episodes[f"{found_arm} (seed {found_seed}, LIVE)"] = recent[-60:]
                # Partial eval CSV rows so live curves update DURING a run at 25k/50k/100k checkpoints!
                ev_csv = rdir / "eval_checkpoints.csv"
                if ev_csv.is_file():
                    by_b: dict[int, list[float]] = {}
                    with open(ev_csv, newline="", encoding="utf-8") as f:
                        for row in csv.DictReader(f):
                            try:
                                by_b.setdefault(int(row["budget_raw_frames"]), []).append(float(row["greedy_return"]))
                            except Exception:
                                pass
                    for b, vals in by_b.items():
                        if str(b) in greedy[found_arm] and len(vals) >= 5:
                            # Only include seeds with all 5 eval episodes at this checkpoint so comparison is fair
                            greedy[found_arm][str(b)].append({"seed": found_seed, "mean": sum(vals[:5]) / 5.0})

        # Also partial training curves from all runs (even incomplete)
        for rdir in sorted(RUNS_DIR.iterdir()):
            if not rdir.is_dir():
                continue
            for a in arms:
                if rdir.name.startswith(a + "_seed"):
                    s = int(rdir.name.split("_seed")[-1])
                    ep_csv = rdir / "episodes.csv"
                    if ep_csv.is_file() and str(s) not in train_curves.get(a, {}):
                        binned: dict[int, list[float]] = {}
                        with open(ep_csv, newline="", encoding="utf-8") as f:
                            for row in csv.DictReader(f):
                                try:
                                    raw = int(row["raw_frames_post_warmup"])
                                    ret = float(row["episode_return"])
                                    binned.setdefault((raw // 10_000) * 10_000, []).append(ret)
                                except Exception:
                                    pass
                        if binned:
                            train_curves.setdefault(a, {})[str(s)] = [
                                {"raw": w + 5000, "ret": sum(v) / len(v), "n": len(v)} for w, v in sorted(binned.items())
                            ]

        # Latest observed contact sheet
        sheets = sorted(RUNS_DIR.glob("*/observed_frames_*.png"), key=lambda p: p.stat().st_mtime)
        latest_sheet = str(sheets[-1].relative_to(BASE_OUT)) if sheets else None
    else:
        latest_sheet = None

    # Aggregate table means/stds from per-seed points already collected
    summary_table = []
    import math
    for a in arms:
        row = {"arm": a, "budgets": {}}
        for b in budgets:
            pts = greedy[a][str(b)]
            vals = [p["mean"] for p in pts]
            n = len(vals)
            mean_v = sum(vals) / n if n else None
            std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / (n - 1)) if n > 1 else None
            row["budgets"][str(b)] = {"n": n, "mean": mean_v, "std": std_v, "per_seed": pts}
        summary_table.append(row)

    imgs = {
        "train": (LIVE_DIR / "train_latest.png").is_file(),
        "eval": (LIVE_DIR / "eval_latest.png").is_file(),
    }

    # Real validation-tuning progress from logged files written by the runner
    val_summary = safe_json(BASE_OUT / "validation_summary.json") or {}
    scale_stats = safe_json(BASE_OUT / "scale_stats.json") or {}
    val_table = []
    for arm in ("MFEC_Lens_Bk", "MFEC_Raw_A16", "MFEC_Spatial_C8x8"):
        done_cands = val_summary.get("arms", {}).get(arm, [])
        by_idx = {c["candidate_index"]: c for c in done_cands}
        scale_cands = scale_stats.get(arm, {}).get("candidates", [])
        rows_c = []
        for ci in range(4):
            cinfo = scale_cands[ci] if ci < len(scale_cands) else {}
            done = by_idx.get(ci + 1)
            rows_c.append({
                "candidate_index": ci + 1,
                "merge_dist": done["merge_dist"] if done else (cinfo.get("merge_dist") if cinfo else None),
                "sigma_k": done["sigma_k"] if done else (cinfo.get("sigma_k") if cinfo else None),
                "mean_val_return": done["mean_val_greedy_return_6eps"] if done else None,
            })
        sel_file = FROZEN_DIR / f"mfec_frozen_{arm}.yaml"
        frozen_ok = sel_file.is_file()
        val_table.append({"arm": arm, "candidates": rows_c, "frozen": frozen_ok})

    return {
        "now": time.time(),
        "status": status,
        "eval_live": eval_live,
        "orch": orch,
        "val_table": val_table,
        "frozen_params": frozen_params,
        "summary_table": summary_table,
        "greedy_points": greedy,
        "train_curves": train_curves,
        "recent_episodes": recent_episodes,
        "colors": ARM_COLORS,
        "images": imgs,
        "latest_sheet": latest_sheet,
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GAR Perception — Live MFEC on Pong</title>
<style>
  :root { color-scheme: dark; }
  body { background:#0f172a; color:#e2e8f0; font-family: system-ui, -apple-system, sans-serif; margin:0; padding:18px; }
  h1 { margin:0 0 4px 0; font-size:21px; }
  h2 { margin:18px 0 8px 0; font-size:16px; color:#93c5fd; }
  .muted { color:#94a3b8; font-size:13px; }
  .banner { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px 14px; margin-top:10px; }
  .barwrap { background:#0f172a; height:14px; border-radius:7px; overflow:hidden; margin-top:8px; border:1px solid #334155;}
  .barfill { background:#3b82f6; height:100%; transition: width 0.4s; }
  .frames { display:grid; grid-template-columns: 1fr 1fr; gap:16px; margin-top:14px; }
  @media(max-width:900px){ .frames{grid-template-columns:1fr;} }
  .card { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px; }
  .imgrow { display:flex; align-items:center; justify-content:center; gap:8px; }
  .side { font-size:11px; color:#facc15; font-weight:700; writing-mode:vertical-rl; text-align:center; }
  .side.left { transform:rotate(180deg); color:#cbd5e1; }
  img.game { width:256px; height:256px; image-rendering:pixelated; border:1px solid #475569; border-radius:4px; background:#000; }
  .grid2 { display:grid; grid-template-columns: 1fr 1fr; gap:16px; }
  @media(max-width:1000px){ .grid2{grid-template-columns:1fr;} }
  canvas { width:100%; height:280px; background:#0b1222; border:1px solid #334155; border-radius:8px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { border-bottom:1px solid #334155; padding:7px 8px; text-align:left; }
  th { color:#93c5fd; font-weight:600; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; background:#0f172a; border:1px solid #334155; margin-right:6px;}
</style>
</head>
<body>
<h1>MFEC on Pong — Live Perception Validation</h1>
<div class="muted">Raw-pixel online learning, non-backprop MFEC · Main learner (left panel) and frozen greedy evaluation (right panel) on separate environments · Refreshes every 1.5s from real logs</div>

<div class="banner" id="statusBanner">Loading live status...</div>

<div class="frames">
  <div class="card">
    <div style="display:flex;justify-content:space-between;"><b>Live training player (learning online)</b><span class="muted" id="trainMeta"></span></div>
    <div class="imgrow" style="margin-top:8px;">
      <div class="side left">← CPU paddle</div>
      <img class="game" id="trainImg" alt="live training frame" />
      <div class="side">★ OUR paddle</div>
    </div>
    <div class="muted" id="trainAction"></div>
  </div>
  <div class="card">
    <div style="display:flex;justify-content:space-between;"><b>Frozen greedy evaluation (no learning)</b><span class="muted" id="evalMeta"></span></div>
    <div class="imgrow" style="margin-top:8px;">
      <div class="side left">← CPU paddle</div>
      <img class="game" id="evalImg" alt="greedy eval frame" />
      <div class="side">★ OUR paddle</div>
    </div>
    <div class="muted" id="evalCaption"></div>
  </div>
</div>

<div class="card" id="valCard" style="margin-top:14px;">
  <h2 style="margin-top:0;">Validation tuning live (validation seeds 101 &amp; 102 only — agent never uses test seeds here)</h2>
  <div class="muted" id="valProgress"></div>
  <div id="valTables" style="margin-top:8px;"></div>
</div>

<h2>Greedy return by arm and budget (post-warm-up live raw frames)</h2>
<div class="card">
  <table id="summaryTable"></table>
  <div class="muted" style="margin-top:6px;">n = number of independent training seeds with complete 5-episode greedy evals. Ranges `-21` (score 0–21) up to better scores (e.g. -18 ≈ 3 points scored on average). Never a single cherry-picked episode.</div>
</div>

<div class="grid2" style="margin-top:14px;">
  <div class="card">
    <b>Greedy eval curves (thick = mean across seeds, thin = individual seeds)</b>
    <canvas id="greedyCanvas" width="700" height="280" style="margin-top:8px;"></canvas>
  </div>
  <div class="card">
    <b>Training episode return curves (10k-frame bins, all seeds)</b>
    <canvas id="trainCanvas" width="700" height="280" style="margin-top:8px;"></canvas>
  </div>
</div>

<div class="grid2" style="margin-top:14px;">
  <div class="card">
    <b>Frozen MFEC settings (tuned on validation seeds 101,102 only)</b>
    <div id="frozenDiv" class="muted" style="margin-top:6px;"></div>
  </div>
  <div class="card">
    <b>Real observed frames (saved at latest greedy checkpoint)</b>
    <div id="sheetDiv" class="muted" style="margin-top:6px;"></div>
  </div>
</div>

<script>
let latestSheetUrl = null;
function drawChart(canvas, seriesList, xlabel) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const W = canvas.width, H = canvas.height, padL = 48, padR = 14, padT = 18, padB = 30;
  let allX = [], allY = [];
  for (const s of seriesList) for (const p of s.pts) { allX.push(p[0]); allY.push(p[1]); }
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
  if (!allX.length) { ctx.fillText('Waiting for real logged runs to complete budgets...', 60, 140); return; }
  const xmin = Math.min(...allX), xmax = Math.max(...allX);
  let ymin = Math.min(...allY), ymax = Math.max(...allY);
  if (ymax - ymin < 4) { ymin -= 2; ymax += 2; }
  ymin = Math.floor(ymin); ymax = Math.ceil(ymax);
  const sx = x => padL + (xmax > xmin ? (x - xmin) / (xmax - xmin) : 0.5) * (W - padL - padR);
  const sy = y => padT + (1 - (y - ymin) / (ymax - ymin)) * (H - padT - padB);
  ctx.strokeStyle = '#334155';
  for (let i=0;i<=4;i++){
    const yv = ymin + (ymax-ymin)*i/4, yy = sy(yv);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W-padR, yy); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.fillText(yv.toFixed(1), 6, yy+4);
  }
  ctx.fillText(xlabel, W/2 - 50, H - 6);
  for (const s of seriesList) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2.5;
    ctx.globalAlpha = s.alpha !== undefined ? s.alpha : 1;
    ctx.beginPath();
    s.pts.forEach((p, i) => { const x = sx(p[0]), y = sy(p[1]); if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  // Legend top right
  let lx = W - 225, ly = 14;
  ctx.font = '10px sans-serif';
  for (const s of seriesList.filter(x=>x.width && x.width >= 2.5).slice(0,5)) {
    ctx.fillStyle = s.color; ctx.fillRect(lx, ly-7, 10, 3);
    ctx.fillStyle = '#e2e8f0'; ctx.fillText(s.name, lx+14, ly);
    ly += 15;
  }
}

async function refresh() {
  try {
    const res = await fetch('/api/state?nocache=' + Date.now());
    const d = await res.json();
    const st = d.status || {}, orch = d.orch || {};
    const ts = st.timestamp ? new Date(st.timestamp * 1000).toLocaleTimeString() : 'not started yet';
    const raw = st.live_raw_frames || 0, tgt = st.target_raw_frames || 50000;
    const pct = Math.min(100, 100 * raw / Math.max(tgt, 1));
    document.getElementById('statusBanner').innerHTML =
      `<span class="pill">Phase: <b>${orch.phase || st.mode || 'starting'}</b></span>` +
      `<span class="pill">Arm: <b>${st.arm || '—'}</b></span>` +
      `<span class="pill">Seed: <b>${st.seed !== undefined ? st.seed : '—'}</b></span>` +
      `<span class="pill">Live raw frames: <b>${raw.toLocaleString()} / ${tgt.toLocaleString()}</b> (post-warm-up)</span>` +
      `<span class="pill">Speed: <b>${(st.dec_per_sec || 0).toFixed(0)}</b> dec/s</span>` +
      `<span class="pill">Mem notes: <b>${st.mem_size || 0}</b> / 20,000</span>` +
      `<div class="barwrap"><div class="barfill" style="width:${pct}%"></div></div>` +
      `<div class="muted" style="margin-top:5px;">Last status update: ${ts} · Shared 2,000-step warm-up replayed identically into every arm (outside live frame budget). Lens SHA: ${(st.lens_sha256 || 'pending').slice(0,12)}…</div>`;

    document.getElementById('trainMeta').textContent = `seed ${st.seed ?? '—'} · decisions ${(st.decision_steps||0).toLocaleString()}`;
    document.getElementById('trainAction').textContent = `Last chosen action: ${st.last_action || '—'} · Current episode return so far: ${(st.current_ep_return ?? 0).toFixed(1)} · Previous closed episode return: ${st.last_ep_return !== null && st.last_ep_return !== undefined ? st.last_ep_return.toFixed(1) : '—'}`;
    document.getElementById('evalMeta').textContent = d.eval_live && d.eval_live.decisions ? `step ${d.eval_live.decisions}` : '';
    document.getElementById('evalCaption').textContent = d.eval_live && d.eval_live.label ? `${d.eval_live.label} · return so far: ${d.eval_live.ep_return_so_far} · action: ${d.eval_live.last_action}` : 'Greedy eval snapshots run at budgets 25k / 50k / 100k / 250k on separate fixed-seed environments.';

    if (d.images.train) document.getElementById('trainImg').src = '/live/train_latest.png?t=' + Date.now();
    if (d.images.eval) document.getElementById('evalImg').src = '/live/eval_latest.png?t=' + Date.now();

    // Validation tuning panel
    const vp = (d.orch && d.orch.validation_progress) || { completed_candidates: 0, total_candidates: 24 };
    document.getElementById('valProgress').innerHTML = `Completed validation candidate evaluations: <b>${vp.completed_candidates || 0} / ${vp.total_candidates || 24}</b>` +
      (d.orch && d.orch.last_validation_result ? ` · Last finished: <b>${d.orch.last_validation_result.arm}</b> candidate ${d.orch.last_validation_result.candidate} → mean validation greedy return <b>${d.orch.last_validation_result.mean_val_return}</b>` : '') +
      `<br><span class="muted">Each candidate trains on 50,000 post-warm-up raw frames on validation seeds 101 &amp; 102, then plays 3 greedy episodes on fixed eval seeds 8000–8002 per seed.</span>`;
    let vhtml = '';
    for (const vt of (d.val_table || [])) {
      vhtml += `<div style="margin-bottom:8px;"><b style="color:${d.colors[vt.arm]}">${vt.arm}</b> ${vt.frozen ? '<span class="pill" style="color:#4ade80">FROZEN</span>' : ''}<table style="margin-top:4px;"><tr><th>Candidate</th><th>merge_dist</th><th>sigma_k</th><th>Mean validation greedy return</th></tr>`;
      for (const c of vt.candidates) {
        const mr = c.merge_dist !== null && c.merge_dist !== undefined ? Number(c.merge_dist).toFixed(5) : '—';
        const sk = c.sigma_k !== null && c.sigma_k !== undefined ? Number(c.sigma_k).toFixed(5) : '—';
        vhtml += `<tr><td>Cand ${c.candidate_index}</td><td>${mr}</td><td>${sk}</td><td>${c.mean_val_return !== null ? '<b>' + c.mean_val_return.toFixed(2) + '</b>' : '<span class="muted">running / pending</span>'}</td></tr>`;
      }
      vhtml += '</table></div>';
    }
    document.getElementById('valTables').innerHTML = vhtml;

    // Table
    let html = '<tr><th>Arm</th><th>25k raw</th><th>50k raw</th><th>100k raw</th><th>250k raw</th></tr>';
    for (const r of d.summary_table) {
      html += `<tr><td style="color:${d.colors[r.arm] || '#fff'}">${r.arm}</td>`;
      for (const b of ['25000','50000','100000','250000']) {
        const c = r.budgets[b];
        html += c.mean !== null ? `<td><b>${c.mean.toFixed(2)}</b> ± ${(c.std||0).toFixed(2)}<br><span class="muted">n=${c.n}</span></td>` : `<td class="muted">pending</td>`;
      }
      html += '</tr>';
    }
    document.getElementById('summaryTable').innerHTML = html;

    // Greedy curves
    const gSeries = [];
    const bKeys = ['25000','50000','100000','250000'];
    for (const r of d.summary_table) {
      const col = d.colors[r.arm] || '#fff';
      const seedsSeen = new Set();
      for (const b of bKeys) for (const p of r.budgets[b].per_seed) seedsSeen.add(p.seed);
      for (const seed of seedsSeen) {
        const pts = [];
        for (const b of bKeys) { const v = r.budgets[b].per_seed.find(p=>p.seed==seed); if (v) pts.push([Number(b)/1000, v.mean]); }
        if (pts.length) gSeries.push({ name: r.arm, color: col, alpha: 0.28, width: 1, pts });
      }
      const mpts = [];
      for (const b of bKeys) { if (r.budgets[b].mean !== null) mpts.push([Number(b)/1000, r.budgets[b].mean]); }
      if (mpts.length) gSeries.push({ name: r.arm, color: col, width: 3, pts: mpts });
    }
    drawChart(document.getElementById('greedyCanvas'), gSeries, 'Budget (thousands of post-warm-up raw frames)');

    // Training curves
    const tSeries = [];
    for (const [arm, bySeed] of Object.entries(d.train_curves || {})) {
      for (const [seed, pts] of Object.entries(bySeed)) {
        if (pts.length >= 2) tSeries.push({ name: arm, color: d.colors[arm] || '#fff', width: 2, alpha: 0.85, pts: pts.map(p=>[p.raw/1000, p.ret]) });
      }
    }
    drawChart(document.getElementById('trainCanvas'), tSeries, 'Live post-warm-up raw frames (thousands)');

    // Frozen settings
    const fp = d.frozen_params || {};
    let fhtml = Object.keys(fp).length ? '<table><tr><th>Arm</th><th>merge_dist</th><th>sigma_k</th></tr>' : '<p>No frozen validation configs yet — running equal-budget validation tuning on seeds 101 &amp; 102 first.</p>';
    for (const [a, p] of Object.entries(fp)) fhtml += `<tr><td>${a}</td><td>${Number(p.merge_dist).toFixed(6)}</td><td>${Number(p.sigma_k).toFixed(6)}</td></tr>`;
    if (Object.keys(fp).length) fhtml += '</table>';
    document.getElementById('frozenDiv').innerHTML = fhtml;

    if (d.latest_sheet) {
      const url = '/results_file/' + d.latest_sheet + '?t=' + Date.now();
      if (url !== latestSheetUrl) {
        document.getElementById('sheetDiv').innerHTML = `<img src="${url}" style="max-width:100%; border-radius:6px;" alt="observed greedy eval frames"/>`;
        latestSheetUrl = url;
      }
    }
  } catch (e) {
    document.getElementById('statusBanner').innerText = 'Dashboard refresh error: ' + e;
  }
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # quiet stdout

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/state":
                self._send(200, json.dumps(collect_state()).encode("utf-8"), "application/json")
                return
            if path in ("/live/train_latest.png", "/live/eval_latest.png"):
                fp = LIVE_DIR / path.split("/")[-1]
                if fp.is_file():
                    self._send(200, fp.read_bytes(), "image/png")
                else:
                    self._send(404, b"not yet", "text/plain")
                return
            if path.startswith("/results_file/"):
                rel = path[len("/results_file/"):]
                fp = (BASE_OUT / rel).resolve()
                if str(fp).startswith(str(BASE_OUT.resolve())) and fp.is_file():
                    self._send(200, fp.read_bytes(), "image/png")
                else:
                    self._send(404, b"not found", "text/plain")
                return
            self._send(404, b"not found", "text/plain")
        except Exception as e:
            self._send(500, str(e).encode("utf-8"), "text/plain")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Live MFEC dashboard serving on http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
