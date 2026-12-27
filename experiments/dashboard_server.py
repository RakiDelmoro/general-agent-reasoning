"""Live HTTP dashboard for watching agents play and reading logged curves.

Reads ONLY logged files under results/ (run_meta.json, summary.json, live/*.png,
live/*.json, eval_checkpoints.csv, episodes.csv, metrics_steps.jsonl, switch_log.csv,
and results/phase_c/matrix_status.json). Never simulates data, never imports gar.core,
and never touches agent state.
"""
from __future__ import annotations

import csv
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

BUDGETS = [25000, 50000, 100000, 250000]
ACTION_NAMES = {
    "pong": {0: "NOOP", 1: "FIRE", 2: "UP", 3: "DOWN"},
    "maze": {0: "LEFT", 1: "RIGHT", 2: "FORWARD"},
}


def _read_csv(path: Path, max_bytes_tail: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    size = path.stat().st_size
    if max_bytes_tail is None or size <= max_bytes_tail:
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with path.open("rb") as f:
        f.seek(size - max_bytes_tail)
        f.readline()  # drop partial line
        raw = f.read().decode("utf-8", errors="replace")
    lines = raw.splitlines()
    if not lines:
        return []
    with path.open("r", encoding="utf-8") as fh:
        header = next(csv.reader([fh.readline()]))
    out = []
    for ln in lines:
        parts = next(csv.reader([ln]))
        if len(parts) == len(header):
            out.append(dict(zip(header, parts)))
    return out


def _tail_jsonl(path: Path, max_bytes: int = 600_000) -> list[dict]:
    if not path.exists():
        return []
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
            f.readline()
        raw = f.read().decode("utf-8", errors="replace")
    rows = []
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return rows


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": float("nan"), "std": 0.0, "min": 0.0, "max": 0.0}
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return {"mean": m, "std": math.sqrt(var), "min": min(vals), "max": max(vals)}


def _file_url(results_root: Path, p: Path) -> str | None:
    if not p.exists():
        return None
    rel = p.relative_to(results_root).as_posix()
    return f"/file/{rel}?m={p.stat().st_mtime_ns}"


def load_combined_matrix(results_root: Path) -> dict | None:
    """Merge Wave-1 and focus matrix status files and reconcile against completed runs on disk.

    A completed summary.json on disk (without INVALID_REASON.txt or CAP_INTERRUPTED.txt)
    always marks the cell completed and resolves its real run_id (including suffix names
    like _r1). Stale 'running' flags from a stopped queue reset to pending unless a fresh
    live/status.json exists on disk.
    """
    w1 = _read_json(results_root / "phase_c" / "matrix_status.json")
    wf = _read_json(results_root / "phase_c_focus" / "matrix_status.json")
    base = dict(wf) if wf else (dict(w1) if w1 else {})
    if not base:
        return None
    base["matrix_label"] = "Phase C — Pong focus queue (H1 core + H2 A→B→A)" if wf else "Phase C — Pong main comparisons"

    completed_by_key: dict[tuple, tuple[float, Path]] = {}
    for sp in results_root.glob("phaseC_pong_*/summary.json"):
        d = sp.parent
        if (d / "INVALID_REASON.txt").exists() or (d / "CAP_INTERRUPTED.txt").exists():
            continue
        s = _read_json(sp) or {}
        if s.get("status") != "completed":
            continue
        m = _read_json(d / "run_meta.json") or {}
        key = (m.get("arm"), m.get("schedule"), m.get("seed"))
        mt = sp.stat().st_mtime
        if key not in completed_by_key or mt > completed_by_key[key][0]:
            completed_by_key[key] = (mt, d)

    raw_cells = list(wf.get("cells", []) if wf else [])
    for c in (w1.get("cells", []) if w1 else []):
        key = (c.get("arm"), c.get("schedule"), c.get("seed"))
        if not any((x.get("arm"), x.get("schedule"), x.get("seed")) == key for x in raw_cells):
            raw_cells.append(c)

    merged_cells: list[dict] = []
    seen_keys: set[tuple] = set()
    now_perf = time.perf_counter()
    for c in raw_cells:
        cell = dict(c)
        key = (cell.get("arm"), cell.get("schedule"), cell.get("seed"))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cell["index"] = len(merged_cells)
        if key in completed_by_key:
            d = completed_by_key[key][1]
            cell["run_id"] = d.name
            cell["status"] = "completed"
            if not cell.get("completed_budget_targets"):
                cell["completed_budget_targets"] = [25000, 50000, 100000, 250000]
        else:
            cell["status"] = cell.get("status") or "pending"
            if cell["status"] == "running":
                rid = cell.get("run_id") or ""
                live = _read_json(results_root / rid / "live" / "status.json") or {}
                fresh = bool(live and (now_perf - float(live.get("updated_at", 0))) < 10.0)
                if not fresh:
                    cell["status"] = "pending"
        merged_cells.append(cell)

    counts: dict[str, int] = {}
    for c in merged_cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    running_indices = [c["index"] for c in merged_cells if c["status"] == "running"]
    base["active_cell_index"] = running_indices[0] if running_indices else None
    base["cells"] = merged_cells
    base["counts_by_status"] = counts
    return base


class DashboardData:
    def __init__(self, results_root: Path):
        self.results_root = Path(results_root).resolve()

    def _discover_runs(self, matrix: dict | None) -> list[tuple[Path, dict]]:
        wanted_ids: list[str] = []
        if matrix:
            wanted_ids = [c.get("run_id") for c in matrix.get("cells", []) if c.get("run_id")]
            active_idx = matrix.get("active_cell_index")
            if active_idx is not None:
                for c in matrix.get("cells", []):
                    if c.get("index") == active_idx and c.get("run_id"):
                        wanted_ids.insert(0, c["run_id"])
        seen: set[Path] = set()
        out: list[tuple[Path, dict]] = []
        for rid in wanted_ids:
            d = (self.results_root / rid).resolve()
            if d in seen or not (d / "run_meta.json").exists():
                continue
            seen.add(d)
            m = _read_json(d / "run_meta.json") or {}
            out.append((d, m))
        # Also include any other runs currently writing live frames (e.g., manual runs).
        for d in sorted(self.results_root.glob("*/run_meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            rd = d.parent.resolve()
            if rd in seen or (rd / "live" / "status.json").exists():
                if rd in seen:
                    continue
                # Only include live-active or non-smoke runs to keep selector tidy.
                live = _read_json(rd / "live" / "status.json")
                if live and (time.perf_counter() - float(live.get("updated_at", 0))) < 60.0:
                    seen.add(rd)
                    out.append((rd, _read_json(d) or {}))
        return out

    def _budget_rows(self, run_dir: Path) -> list[dict]:
        rows = _read_csv(run_dir / "eval_checkpoints.csv")
        by_b: dict[int, list[dict]] = {}
        for r in rows:
            try:
                b = int(float(r["budget_target_raw_frames"]))
                ret = float(r["greedy_return"])
            except (KeyError, TypeError, ValueError):
                continue
            by_b.setdefault(b, []).append({"ret": ret, "row": r})
        out = []
        for b in sorted(by_b):
            entries = by_b[b]
            rets = [e["ret"] for e in entries]
            st = _stats(rets)
            sample_row = entries[-1]["row"]
            pids = sorted({int(float(e["row"].get("eval_perm_id", 0) or 0)) for e in entries if e["row"].get("eval_perm_id") is not None})
            out.append({
                "budget_target": b,
                "budget_raw_frames": int(float(sample_row.get("budget_raw_frames", b) or b)),
                "decision_step": int(float(sample_row.get("decision_step", 0) or 0)),
                "n_episodes": len(rets), **st, "rewards": rets, "eval_perm_ids": pids,
            })
        return out

    def state(self, run_id: str | None, schedule_view: str | None) -> dict:
        now_perf = time.perf_counter()
        matrix = load_combined_matrix(self.results_root)
        runs = self._discover_runs(matrix)

        run_summaries = []
        budgets_map = {}
        for d, m in runs:
            bs = self._budget_rows(d)
            budgets_map[d.name] = bs
            summary = _read_json(d / "summary.json") or {}
            sp = summary.get("summary_status") or ("completed" if summary.get("status") == "completed" else ("running" if not summary else summary.get("status")))
            live = _read_json(d / "live" / "status.json")
            is_live = bool(live and (now_perf - float(live.get("updated_at", 0))) < 5.0 and summary.get("status") != "completed")
            run_summaries.append({
                "run_id": d.name, "arm": m.get("arm"), "schedule": m.get("schedule"), "seed": m.get("seed"),
                "env": m.get("env"), "status": ("running" if is_live else (summary.get("status") or "incomplete")),
                "is_live": is_live,
                "budgets": {str(x["budget_target"]): round(x["mean"], 2) for x in bs},
                "n_budgets": len(bs), "lens_sha256": (m.get("lens_sha256") or "")[:12],
                "config_sha256": (m.get("config_sha256") or "")[:12],
                "git_commit": (m.get("git_commit") or "")[:8],
            })

        active_run_id = None
        if matrix and matrix.get("active_cell_index") is not None:
            for c in matrix.get("cells", []):
                if c.get("index") == matrix["active_cell_index"]:
                    active_run_id = c.get("run_id")
                    break
        if run_id and any(r["run_id"] == run_id for r in run_summaries):
            sel_id = run_id
        elif active_run_id and any(r["run_id"] == active_run_id for r in run_summaries):
            sel_id = active_run_id
        else:
            sel_id = run_summaries[0]["run_id"] if run_summaries else None

        selected = None
        curves = []
        if sel_id is not None:
            rd = self.results_root / sel_id
            meta = _read_json(rd / "run_meta.json") or {}
            summary = _read_json(rd / "summary.json")
            cfg = {}
            cp = rd / "config_resolved.yaml"
            if cp.exists():
                try:
                    cfg = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
                except Exception:
                    cfg = {}
            live = _read_json(rd / "live" / "status.json")
            eval_live = _read_json(rd / "live" / "eval_status.json")
            eval_is_now = bool(
                summary is None or summary.get("status") != "completed"
            ) and bool(eval_live and (now_perf - float(eval_live.get("updated_at", 0))) < 2.5)

            mrows = _tail_jsonl(rd / "metrics_steps.jsonl", 650_000)
            sfast_pts = [[r.get("post_warmup_raw_frames", 0), r.get("s_fast", 0.0), r.get("mode", 0)] for r in mrows]
            switch_rows = _read_csv(rd / "switch_log.csv")
            switches = [{
                "raw": r.get("post_warmup_raw_frames"), "pid": r.get("perm_id"),
                "reason": r.get("reason"), "total_dec": r.get("total_decision_step"),
            } for r in switch_rows]
            ep_rows = _read_csv(rd / "episodes.csv", max_bytes_tail=120_000)[-40:]
            train_eps = [[int(float(r.get("episode_idx", 0))), float(r.get("agent_return", 0)), float(r.get("raw_frames", 0))]
                         for r in ep_rows if r.get("agent_return") not in (None, "")]

            sel_summary_row = next((r for r in run_summaries if r["run_id"] == sel_id), {})
            selected = {
                "run_id": sel_id, "meta": {
                    "arm": meta.get("arm"), "schedule": meta.get("schedule"), "seed": meta.get("seed"),
                    "env": meta.get("env"), "config_sha256": (meta.get("config_sha256") or "")[:12],
                    "git_commit": (meta.get("git_commit") or "")[:8],
                    "lens_sha256": (meta.get("lens_sha256") or "")[:12],
                    "warmup_sha256": (meta.get("shared_warmup_sha256") or "")[:12],
                    "resume_note": meta.get("resume_note"),
                },
                "status": sel_summary_row.get("status"),
                "summary": summary,
                "budgets": self._budget_rows(rd),
                "train_eps": train_eps,
                "sfast": sfast_pts, "switches": switches,
                "open_thresh": cfg.get("referee", {}).get("open_thresh"),
                "close_thresh": cfg.get("referee", {}).get("close_thresh"),
                "live": live, "live_age_s": round(now_perf - float(live.get("updated_at", 0)), 1) if live else None,
                "train_img": _file_url(self.results_root, rd / "live" / "train_frame.png"),
                "eval_live": eval_live, "eval_is_now": eval_is_now,
                "eval_img": _file_url(self.results_root, rd / "live" / "eval_frame.png"),
                "end_obs_images": [
                    {"url": _file_url(self.results_root, p), "name": p.name}
                    for p in sorted((rd / "frames").glob("*.png"))[-12:]
                ] if (rd / "frames").exists() else [],
            }

        # Greedy eval curves for Phase C runs matching schedule view, mean ± std across seed means.
        target_schedule = schedule_view or (selected["meta"]["schedule"] if selected else "stationary")
        # Build per (arm, schedule, seed) budget means so averaging is across seeds, not 5 episodes x 3 seeds pooled.
        per_asc: dict[tuple[str, str, int], dict[int, float]] = {}
        for r in run_summaries:
            for b in budgets_map.get(r["run_id"], []):
                per_asc.setdefault((str(r["arm"]), str(r["schedule"]), int(r["seed"])), {})[int(b["budget_target"])] = float(b["mean"])
        per_ag: dict[tuple[str, str], list[dict[int, float]]] = {}
        for (arm, sch, seed), bm in per_asc.items():
            if sch == target_schedule:
                per_ag.setdefault((arm, sch), []).append(bm)
        for (arm, sch), list_bm in sorted(per_ag.items()):
            pts = []
            for b in BUDGETS:
                vals = [bm[b] for bm in list_bm if b in bm]
                if vals:
                    st = _stats(vals)
                    pts.append({"budget": b, "mean": st["mean"], "std": st["std"], "n_seeds": len(vals)})
            if pts:
                curves.append({"arm": arm, "schedule": sch, "points": pts})

        # Lens hash consistency check per shared warm-up file across reported runs (feature arms only).
        lens_groups: dict[str, set[str]] = {}
        for d, m in runs:
            wsha = m.get("shared_warmup_sha256")
            lsha = m.get("lens_sha256")
            if wsha and lsha:
                lens_groups.setdefault(wsha[:12], set()).add(str(lsha))
        lens_check = {"n_warmup_groups_checked": len(lens_groups), "all_consistent": all(len(v) == 1 for v in lens_groups.values())}

        if matrix and "started_at_epoch" in matrix:
            matrix = {**matrix, "elapsed_min": round((time.time() - float(matrix["started_at_epoch"])) / 60.0, 2)}

        return {
            "server_time": time.strftime("%H:%M:%S"), "active_run_id": active_run_id,
            "schedule_view": target_schedule, "matrix": matrix, "runs": run_summaries,
            "selected": selected, "curves": curves, "lens_check": lens_check,
        }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GAR-1 Live Pong Dashboard</title>
<style>
:root { color-scheme: dark; --bg:#0f1419; --card:#18212b; --border:#2b3847; --fg:#e6edf3; --muted:#9aa7b4; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --err:#f85149; }
* { box-sizing: border-box; }
body { margin:0; padding:18px 24px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-size:14px; }
h1 { font-size:22px; margin:0 0 4px 0; }
h2 { font-size:16px; margin:0 0 10px 0; }
h3 { font-size:14px; margin:0 0 6px 0; color:var(--muted); font-weight:600; }
a { color:var(--accent); text-decoration:none; }
.muted { color:var(--muted); font-size:12px; }
.row { display:flex; gap:16px; flex-wrap:wrap; margin-bottom:16px; }
.card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
.grow { flex:1 1 380px; min-width:360px; }
.big { font-size:26px; font-weight:700; }
.badge { display:inline-block; padding:2px 8px; border-radius:6px; font-size:12px; font-weight:600; margin-right:6px; }
.b-ok { background:rgba(63,185,80,0.16); color:var(--ok); }
.b-run { background:rgba(88,166,255,0.18); color:var(--accent); }
.b-sur { background:rgba(248,81,73,0.22); color:var(--err); }
.b-warn { background:rgba(210,153,34,0.18); color:var(--warn); }
.b-muted { background:rgba(154,167,180,0.12); color:var(--muted); }
.pixel-frame { width:256px; height:256px; image-rendering:pixelated; border-radius:6px; background:#000; border:1px solid var(--border); display:block; }
.frame-box { display:flex; align-items:stretch; gap:6px; flex:none; width:300px; }
.side-lbl { writing-mode:vertical-rl; text-orientation:mixed; display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:700; letter-spacing:0.5px; border-radius:4px; width:18px; flex:none; }
.side-left { background:rgba(255,166,87,0.16); color:#ffa657; border:1px solid rgba(255,166,87,0.45); }
.side-right { background:rgba(63,185,80,0.25); color:#3fb950; border:1.5px solid #3fb950; }
.frame-wrap { display:flex; gap:18px; align-items:flex-start; flex-wrap:wrap; }
.kv { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:8px; margin-top:10px; }
.kv div { background:#111923; border:1px solid #222d39; padding:7px 9px; border-radius:6px; }
.kv .lbl { font-size:11px; color:var(--muted); display:block; }
.kv .val { font-size:16px; font-weight:600; }
table { width:100%; border-collapse:collapse; font-size:12.5px; }
th, td { padding:6px 8px; border-bottom:1px solid #25303c; text-align:left; white-space:nowrap; }
th { color:var(--muted); font-weight:600; }
tr.sel { background:rgba(88,166,255,0.12); }
tr.clickable { cursor:pointer; }
tr.clickable:hover { background:rgba(88,166,255,0.07); }
.act-chip { display:inline-block; min-width:52px; text-align:center; padding:2px 5px; margin:1px; border-radius:4px; background:#233041; font-size:11px; }
select, label.chk { background:#111923; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 8px; font-size:13px; }
select { min-width:360px; background-color:#111923 !important; color:#e6edf3 !important; }
select option { background-color:#111923; color:#e6edf3; }
.bar { height:10px; background:#0d131a; border-radius:6px; overflow:hidden; border:1px solid var(--border); }
.bar > div { height:100%; background:var(--accent); }
</style>
</head>
<body>
<h1>GAR-1 Live Pong Dashboard <span class="muted" id="clock" style="font-weight:400;font-size:14px"></span></h1>
<div class="muted" style="margin-bottom:12px">Reads ONLY real files under <code>results/</code> (no simulated data). Frames below are exact observed 64×64 pixels upscaled 4× (labels are HTML, never drawn into agent inputs). Auto-refreshes every 1s.</div>

<div class="card" style="margin-bottom:16px" id="matrixBanner"></div>

<div class="row">
  <div class="card grow">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
      <h2>1. Agent training live (ε-greedy + exploration, learning ON)</h2>
      <div id="trainLiveBadge"></div>
    </div>
    <div style="margin:0 0 8px 0;font-size:12.5px"><span style="color:#ffa657;font-weight:700">Far-left paddle (col ~6) = CPU opponent</span> &nbsp;|&nbsp; <span style="color:#3fb950;font-weight:800">Far-right paddle (col ~56, near right wall) = ★ OUR AGENT</span></div>
    <div class="frame-wrap">
      <div class="frame-box">
        <div class="side-lbl side-left">◀ CPU</div>
        <img id="trainImg" class="pixel-frame" alt="Latest real observed training frame">
        <div class="side-lbl side-right">★ OURS ▶</div>
      </div>
      <div style="flex:1;min-width:210px">
        <div class="big" id="trainAct">—</div>
        <div class="muted" id="trainRegime">—</div>
        <div class="kv" id="trainKV"></div>
      </div>
    </div>
    <div style="margin-top:10px"><span class="muted">Last 24 actions: </span><span id="recentActs"></span></div>
  </div>

  <div class="card grow">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
      <h2>2. Greedy evaluation agent (ε=0, bonus=0, zero learning)</h2>
      <div id="evalLiveBadge"></div>
    </div>
    <div style="margin:0 0 8px 0;font-size:12.5px"><span style="color:#ffa657;font-weight:700">Far-left paddle (col ~6) = CPU opponent</span> &nbsp;|&nbsp; <span style="color:#3fb950;font-weight:800">Far-right paddle (col ~56, near right wall) = ★ OUR AGENT</span></div>
    <div class="frame-wrap">
      <div class="frame-box">
        <div class="side-lbl side-left">◀ CPU</div>
        <img id="evalImg" class="pixel-frame" alt="Latest real observed greedy-eval frame" style="opacity:0.85">
        <div class="side-lbl side-right">★ OURS ▶</div>
      </div>
      <div style="flex:1;min-width:210px">
        <div class="muted" id="evalStatusNote">No evaluation running yet.</div>
        <div class="kv" id="evalKV"></div>
      </div>
    </div>
  </div>
</div>

<div class="card" style="margin-bottom:16px">
  <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:10px">
    <h2 style="margin:0">Inspect run:</h2>
    <select id="runSelect"></select>
    <label class="chk"><input type="checkbox" id="followActive" checked> Follow active run</label>
    <button id="btnStat" class="chk" style="cursor:pointer">Curve schedule: stationary</button>
    <span class="muted" id="selMeta"></span>
  </div>
  <div style="margin-bottom:14px;overflow-x:auto">
    <h3>Greedy return by budget checkpoint (selected run)</h3>
    <table id="budgetTable"></table>
  </div>
  <div>
    <h3>Surprise meter s_fast + Surprise spans (pink) + scorer-only switch lines (orange, NEVER given to agent)</h3>
    <div id="sfastSvg"></div>
  </div>
</div>

<div class="row">
  <div class="card grow">
    <h2>Greedy eval curves across seeds (mean ± std; exact n_seeds in legend — mean ± std over per-seed means)</h2>
    <div id="curvesSvg"></div>
  </div>
  <div class="card grow">
    <h2>Training episode returns (last 40 completed episodes of selected run)</h2>
    <div id="epSvg"></div>
  </div>
</div>

<div class="card" style="margin-bottom:16px">
  <h2>Matrix cells (click a row to inspect that run) — greedy mean return at each budget</h2>
  <div style="overflow-x:auto"><table id="matrixTable"></table></div>
</div>

<div class="card">
  <h2>Saved end-of-episode observed frames from selected run</h2>
  <div id="endFrames" style="display:flex;gap:10px;flex-wrap:wrap"></div>
</div>

<script>
let manualRunId = null;
let curveSched = "stationary";
const ACT_PONG = {0:"NOOP",1:"FIRE",2:"UP",3:"DOWN"};
const ACT_MAZE = {0:"LEFT",1:"RIGHT",2:"FORWARD"};
const COLORS = ["#58a6ff","#f85149","#3fb950","#d29922","#bc8cff","#39c5cf","#ff7b72","#79c0ff","#ffa657"];
function esc(s){return String(s==null?"":s).replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));}
function fmt(x, d=2){ if(x===null||x===undefined||Number.isNaN(Number(x))) return "—"; return Number(x).toFixed(d); }

function linePlotSVG(pts, opts){
  // pts: [{x, y}], opts: {w,h,xmin,xmax,ymin,ymax,ylines:[{y,color,label}],spans:[{x0,x1}],vlines:[{x,label}]}
  const w = opts.w||560, h = opts.h||210, padL=48, padR=14, padT=16, padB=28;
  let xs = pts.map(p=>p[0]).filter(v=>Number.isFinite(v));
  let ys = pts.map(p=>p[1]).filter(v=>Number.isFinite(v));
  (opts.spans||[]).forEach(s=>{xs.push(s.x0,s.x1);});
  (opts.vlines||[]).forEach(v=>{if(Number.isFinite(v.x)) xs.push(v.x);});
  (opts.ylines||[]).forEach(l=>{ys.push(l.y);});
  const xmin = opts.xmin!==undefined?opts.xmin:(xs.length?Math.min(...xs):0);
  const xmax = opts.xmax!==undefined?opts.xmax:(xs.length?Math.max(...xs):1);
  let ymin = opts.ymin!==undefined?opts.ymin:(ys.length?Math.min(...ys):0);
  let ymax = opts.ymax!==undefined?opts.ymax:(ys.length?Math.max(...ys):1);
  if(ymin===ymax){ymin-=1; ymax+=1;}
  const ypad = (ymax-ymin)*0.08; if(opts.ymin===undefined) ymin-=ypad; if(opts.ymax===undefined) ymax+=ypad;
  const X = x => padL + (xmax===xmin?0:(x-xmin)/(xmax-xmin))*(w-padL-padR);
  const Y = y => padT + (1-(y-ymin)/(ymax-ymin))*(h-padT-padB);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w+30}px" xmlns="http://www.w3.org/2000/svg">`;
  // grid & ticks
  for(let i=0;i<=4;i++){
    const yv = ymin + i*(ymax-ymin)/4, yy = Y(yv);
    s += `<line x1="${padL}" y1="${yy}" x2="${w-padR}" y2="${yy}" stroke="#2b3847" stroke-width="1"/>`;
    s += `<text x="${padL-5}" y="${yy+3}" font-size="10" fill="#9aa7b4" text-anchor="end">${yv.toFixed(opts.ydec||1)}</text>`;
  }
  for(let i=0;i<=4;i++){
    const xv = xmin + i*(xmax-xmin)/4, xx = X(xv);
    s += `<text x="${xx}" y="${h-8}" font-size="10" fill="#9aa7b4" text-anchor="middle">${Math.round(xv).toLocaleString()}</text>`;
  }
  (opts.spans||[]).forEach(sp=>{ if(sp.x1>=xmin && sp.x0<=xmax) s += `<rect x="${Math.max(padL,X(sp.x0))}" y="${padT}" width="${Math.max(1,X(sp.x1)-Math.max(padL,X(sp.x0)))}" height="${h-padT-padB}" fill="rgba(248,81,73,0.22)"/>`; });
  (opts.ylines||[]).forEach(l=>{ s += `<line x1="${padL}" y1="${Y(l.y)}" x2="${w-padR}" y2="${Y(l.y)}" stroke="${l.color}" stroke-dasharray="4,3" stroke-width="1.2"/>`; });
  (opts.vlines||[]).forEach(v=>{ if(v.x>=xmin && v.x<=xmax){ s += `<line x1="${X(v.x)}" y1="${padT}" x2="${X(v.x)}" y2="${h-padB}" stroke="#d29922" stroke-dasharray="5,3" stroke-width="1.6"/>`; s += `<text x="${X(v.x)+3}" y="${padT+10}" font-size="9" fill="#d29922">${esc(v.label)}</text>`; }});
  if(pts.length){
    const d = pts.map((p,i)=>(i===0?"M":"L")+X(p[0]).toFixed(1)+","+Y(p[1]).toFixed(1)).join(" ");
    s += `<path d="${d}" fill="none" stroke="${opts.color||"#58a6ff"}" stroke-width="1.5"/>`;
  }
  s += `</svg>`;
  return s;
}

function buildCurvesSVG(curves, sched){
  const groups = curves.filter(c=>c.schedule===sched);
  const w=590, h=300, padL=52, padR=20, padT=24, padB=44;
  const allMeans = groups.flatMap(g=>g.points.flatMap(p=>[p.mean-p.std,p.mean+p.std]));
  let ymin = allMeans.length?Math.min(...allMeans,-21):-22, ymax = allMeans.length?Math.max(...allMeans,-15):0;
  if(Math.abs(ymax-ymin)<4){ ymin-=2; ymax+=2; }
  const padY=(ymax-ymin)*0.1; ymin-=padY; ymax+=padY;
  const budgets=[25000,50000,100000,250000];
  const X=b=>padL+(budgets.indexOf(b)<0?0:budgets.indexOf(b))/(budgets.length-1)*(w-padL-padR);
  const Y=y=>padT+(1-(y-ymin)/(ymax-ymin))*(h-padT-padB);
  let s=`<svg viewBox="0 0 ${w} ${h}" width="100%" xmlns="http://www.w3.org/2000/svg">`;
  for(let i=0;i<=4;i++){const yv=ymin+i*(ymax-ymin)/4, yy=Y(yv); s+=`<line x1="${padL}" y1="${yy}" x2="${w-padR}" y2="${yy}" stroke="#2b3847"/><text x="${padL-5}" y="${yy+3}" font-size="10" fill="#9aa7b4" text-anchor="end">${yv.toFixed(1)}</text>`;}
  budgets.forEach((b,i)=>{ const xx=X(b); s+=`<line x1="${xx}" y1="${padT}" x2="${xx}" y2="${h-padB}" stroke="#222d39"/><text x="${xx}" y="${h-24}" font-size="11" fill="#9aa7b4" text-anchor="middle">${b/1000}k raw</text>`; });
  groups.forEach((g,gi)=>{
    const col=COLORS[gi%COLORS.length];
    const pts=g.points.map(p=>`${X(p.budget)},${Y(p.mean)}`).join(" ");
    s+=`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2.2"/>`;
    g.points.forEach(p=>{
      const xx=X(p.budget), y1=Y(p.mean+p.std), y2=Y(p.mean-p.std), ym=Y(p.mean);
      s+=`<line x1="${xx-4}" y1="${y1}" x2="${xx+4}" y2="${y1}" stroke="${col}" stroke-width="1.4"/><line x1="${xx}" y1="${y1}" x2="${xx}" y2="${y2}" stroke="${col}" stroke-width="1.2"/><line x1="${xx-4}" y1="${y2}" x2="${xx+4}" y2="${y2}" stroke="${col}" stroke-width="1.4"/><circle cx="${xx}" cy="${ym}" r="3.2" fill="${col}"/>`;
    });
    const ly=20+gi*15;
    s+=`<rect x="${padL+gi*112}" y="${ly-9}" width="10" height="10" fill="${col}"/><text x="${padL+gi*112+13}" y="${ly}" font-size="9.5" fill="#e6edf3">${esc(g.arm.slice(0,15))} (n=${g.points[g.points.length-1].n_seeds})</text>`;
  });
  const sub = sched==="aba_switch" ? "Budgets = post-warm-up raw frames; aba_switch eval uses active perm at that budget (see Eval perm col.)" : "Budgets = post-warm-up raw env frames · Error bars = ±1 SD across seeds";
  s+=`<text x="${padL}" y="${h-6}" font-size="9.5" fill="#9aa7b4">${esc(sub)}</text></svg>`;
  return s;
}

let lastTrainMtime = "", lastEvalMtime = "";
function updateImages(sel){
  const ti = document.getElementById("trainImg");
  if(sel && sel.train_img && sel.train_img !== lastTrainMtime){ ti.src = sel.train_img; lastTrainMtime = sel.train_img; }
  ti.style.visibility = (sel && sel.train_img) ? "visible" : "hidden";
  const ei = document.getElementById("evalImg");
  if(sel && sel.eval_img && sel.eval_img !== lastEvalMtime){ ei.src = sel.eval_img; lastEvalMtime = sel.eval_img; }
  ei.style.visibility = (sel && sel.eval_img) ? "visible" : "hidden";
  ei.style.opacity = (sel && sel.eval_is_now) ? "1.0" : "0.55";
}

async function poll(){
  try{
    const q = new URLSearchParams();
    if(manualRunId) q.set("run_id", manualRunId);
    q.set("schedule_view", curveSched);
    const r = await fetch("/api/state?"+q.toString(), {cache:"no-store"});
    const st = await r.json();
    document.getElementById("clock").textContent = "· updated " + st.server_time;

    // Matrix banner
    const m = st.matrix;
    if(m){
      const tot = m.cells.length, done = m.counts_by_status.completed||0, runN = m.counts_by_status.running||0;
      const pct = tot? Math.round(100*done/tot):0;
      const fin = m.finished_reason ? `<span class="badge b-warn">${esc(m.finished_reason)}</span>` : `<span class="badge b-run">MATRIX RUNNING</span>`;
      document.getElementById("matrixBanner").innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:8px">
          <div><b>${esc(m.matrix_label||"Phase C — Pong main comparisons")}</b> ${fin} <span class="badge b-muted">frozen config sha ${esc((m.frozen_config_sha256||"").slice(0,12))}</span> <span class="badge b-muted">git ${esc((m.git_commit||"").slice(0,8))}</span></div>
          <div class="muted">Elapsed ${fmt(m.elapsed_min,1)} min / cap ${fmt(m.wall_cap_min,0)} min · Done ${done}/${tot} cells ${runN?`(${runN} running)`:""}</div>
        </div>
        <div class="bar"><div style="width:${pct}%"></div></div>
        <div class="muted" style="margin-top:6px">${esc(m.protocol_note||"")} Parallel=${esc(m.parallel)}. Checkpoints: 25k / 50k / 100k / 250k raw frames, 5 greedy episodes on eval seeds 7000–7004 each.</div>`;
    } else {
      document.getElementById("matrixBanner").innerHTML = `<span class="muted">No matrix_status.json yet (a standalone run or warm-up may still be running).</span>`;
    }

    // Populate run selector
    const sel = document.getElementById("runSelect");
    const prevVal = sel.value;
    sel.innerHTML = st.runs.map(r=>`<option value="${esc(r.run_id)}" ${r.run_id===(st.selected?st.selected.run_id:"")?"selected":""}>${esc(r.arm)} · ${esc(r.schedule)} · seed ${esc(r.seed)} ${r.is_live?"🔴 LIVE":""} (${esc(r.status)})</option>`).join("");
    if(manualRunId && st.runs.some(r=>r.run_id===manualRunId)) sel.value = manualRunId;

    const s = st.selected;
    if(!s){
      document.getElementById("trainLiveBadge").innerHTML = `<span class="badge b-warn">Waiting for first agent</span>`;
    } else {
      const names = s.meta.env==="maze"?ACT_MAZE:ACT_PONG;
      updateImages(s);
      const lv = s.live;
      const liveFresh = lv && s.live_age_s !== null && s.live_age_s < 5;
      document.getElementById("trainLiveBadge").innerHTML = liveFresh && s.status!=="completed"
        ? `<span class="badge b-ok">● PLAYING LIVE</span>` : `<span class="badge b-muted">Training ${esc(s.status)} (showing last frame)</span>`;
      if(lv){
        const la = lv.last_action;
        document.getElementById("trainAct").textContent = "Action: " + (names[la] || la);
        const isSur = lv.mode===1;
        document.getElementById("trainRegime").innerHTML = (isSur?`<span class="badge b-sur">SURPRISE MODE</span>`:`<span class="badge b-muted">STEADY MODE</span>`) + ` ` +
          (lv.scorer_perm_id ? `<span class="badge b-warn">Scorer regime B: UP/DOWN swapped (never told to agent)</span>` : `<span class="badge b-muted">Scorer regime A: normal controls</span>`);
        document.getElementById("trainKV").innerHTML = `
          <div><span class="lbl">Post-warm-up raw frames</span><span class="val">${Number(lv.live_raw_frames).toLocaleString()}</span></div>
          <div><span class="lbl">Post-warm-up decisions</span><span class="val">${Number(lv.post_warmup_decisions).toLocaleString()}</span></div>
          <div><span class="lbl">Episode return so far</span><span class="val">${fmt(lv.ep_return_so_far,1)}</span></div>
          <div><span class="lbl">Episode decisions / frames</span><span class="val">${lv.ep_decisions_so_far} / ${lv.ep_raw_frames_so_far}</span></div>
          <div><span class="lbl">s_fast (open ${fmt(s.open_thresh,2)})</span><span class="val">${fmt(lv.s_fast,3)}</span></div>
          <div><span class="lbl">Blend β (memory weight)</span><span class="val">${fmt(lv.beta,3)}</span></div>`;
        document.getElementById("recentActs").innerHTML = (lv.recent_actions||[]).map(a=>`<span class="act-chip">${esc(names[a]||a)}</span>`).join("");
      } else {
        document.getElementById("trainAct").textContent = "In warm-up / starting…";
        document.getElementById("trainKV").innerHTML = `<div><span class="lbl">Run status</span><span class="val">${esc(s.status)}</span></div>`;
        document.getElementById("recentActs").textContent = "—";
      }

      // Greedy eval live panel
      document.getElementById("evalLiveBadge").innerHTML = s.eval_is_now ? `<span class="badge b-ok">● GREEDY EVAL LIVE</span>` : `<span class="badge b-muted">Eval idle (dimmed last frame)</span>`;
      const ev = s.eval_live;
      if(s.eval_is_now && ev){
        const permTxt = (s.meta.schedule==="aba_switch" && Number(ev.eval_perm_id)>0) ? " · Regime B (UP↔DOWN swapped)" : " · Regime A (normal)";
        document.getElementById("evalStatusNote").innerHTML = `Evaluating checkpoint <b>${Number(ev.budget_target_raw_frames).toLocaleString()}</b> raw frames${esc(permTxt)} · Episode <b>${ev.ep_idx+1}</b> · returns so far: [${(ev.completed_episode_returns||[]).map(x=>fmt(x,0)).join(", ")}]`;
        document.getElementById("evalKV").innerHTML = `
          <div><span class="lbl">Greedy episode return so far</span><span class="val">${fmt(ev.eval_ep_return_so_far,1)}</span></div>
          <div><span class="lbl">Episode decisions / raw frames</span><span class="val">${ev.eval_ep_decisions_so_far} / ${ev.eval_ep_raw_frames_so_far}</span></div>
          <div><span class="lbl">Eval seed</span><span class="val">${ev.eval_seed}</span></div>`;
      } else {
        const btxt = (s.budgets||[]).map(b=>`${b.budget_target/1000}k: ${fmt(b.mean,2)}`).join(" · ");
        document.getElementById("evalStatusNote").innerHTML = s.eval_img
          ? `Evaluation is not running this second. Dimmed frame is the last saved observed greedy frame. Latest greedy results: ${esc(btxt||"none yet")}`
          : `No greedy evaluation has run yet for this run (first greedy eval at 25k post-warm-up raw frames).`;
        document.getElementById("evalKV").innerHTML = "";
      }

      document.getElementById("selMeta").textContent = `${s.meta.arm} / ${s.meta.schedule} / seed ${s.meta.seed} · config ${s.meta.config_sha256} · lens ${s.meta.lens_sha256} · git ${s.meta.git_commit}`;

      // Budget table
      document.getElementById("budgetTable").innerHTML = `<tr><th>Budget (target raw)</th><th>Achieved raw</th><th>Decisions</th><th>Eval perm</th><th>n_eps</th><th>Greedy mean ± std</th><th>Min – max</th><th>Episode returns</th></tr>` +
        (s.budgets.length ? s.budgets.map(b=>`<tr><td>${Number(b.budget_target).toLocaleString()}</td><td>${Number(b.budget_raw_frames).toLocaleString()}</td><td>${Number(b.decision_step).toLocaleString()}</td><td>${b.eval_perm_ids && b.eval_perm_ids.length ? (b.eval_perm_ids[0]===0?"A (normal)":"B (swapped)") : "A"}</td><td>${b.n_episodes}</td><td><b>${fmt(b.mean,2)} ± ${fmt(b.std,2)}</b></td><td>${fmt(b.min,1)} – ${fmt(b.max,1)}</td><td class="muted">[${b.rewards.map(x=>fmt(x,0)).join(", ")}]</td></tr>`).join("")
          : `<tr><td colspan="8" class="muted">No budget checkpoints reached yet. First checkpoint at 25,000 post-warm-up raw frames.</td></tr>`);

      // s_fast SVG with Surprise spans
      const spans=[]; let stX=null;
      (s.sfast||[]).forEach((p,i)=>{
        if(p[2]===1 && stX===null) stX=p[0];
        if(p[2]!==1 && stX!==null){ spans.push({x0:stX,x1:p[0]}); stX=null; }
      });
      if(stX!==null && s.sfast.length) spans.push({x0:stX,x1:s.sfast[s.sfast.length-1][0]});
      const vl = (s.switches||[]).filter(w=>String(w.reason)==="ground_truth_switch")
        .map(w=>({x:Number(w.raw), label:Number(w.pid)>0?"swap ON (UP↔DOWN)":"restore A"}));
      // include initial line too lightly omitted; show true switches only
      document.getElementById("sfastSvg").innerHTML = linePlotSVG((s.sfast||[]).map(p=>[Number(p[0]),Number(p[1])]), {
        w:860,h:220,ymin:0,color:"#58a6ff",spans:spans,vlines:vl,ylines:[
          ...(s.open_thresh?[{y:Number(s.open_thresh),color:"#f85149",label:"open"}]:[]),
          ...(s.close_thresh?[{y:Number(s.close_thresh),color:"#d29922",label:"close"}]:[]),
        ]
      }) + `<div class="muted">x-axis = post-warm-up raw frames (recent tail window); blue = s_fast, pink = Surprise mode, dashed red/amber = open/close thresholds, orange vertical = ground-truth perm switches (scorer-only). Openings count in summary: ${s.summary?esc(s.summary.surprise_openings):"in progress"}</div>`;

      document.getElementById("endFrames").innerHTML = s.end_obs_images.length ? s.end_obs_images.map(o=>`<div style="text-align:center"><img src="${o.url}" class="pixel-frame" style="width:128px;height:128px"><div class="muted" style="font-size:10px">${esc(o.name)}</div></div>`).join("") : `<span class="muted">Saved at each eval episode end (first saved at 25k raw frames).</span>`;

      if(document.getElementById("followActive").checked && s.run_id!==manualRunId){ manualRunId = null; }
    }

    document.getElementById("curvesSvg").innerHTML = buildCurvesSVG(st.curves||[], curveSched) +
      `<div style="margin-top:6px">${(st.curves||[]).filter(c=>c.schedule===curveSched).map((c,i)=>`<span style="margin-right:12px;font-size:12px"><span style="display:inline-block;width:10px;height:10px;background:${COLORS[i%COLORS.length]};margin-right:4px"></span>${esc(c.arm)}: ` + c.points.map(p=>`${p.budget/1000}k=${fmt(p.mean,1)}(n=${p.n_seeds})`).join(", ") + `</span>`).join("")}</div>`;

    if(s){
      const eps = s.train_eps||[];
      document.getElementById("epSvg").innerHTML = eps.length ? linePlotSVG(eps.map(e=>[e[0],e[1]]), {w:540,h:250,color:"#3fb950",ydec:1}) : `<span class="muted">Waiting for completed training episodes (Pong game lasts ~764 decisions at floor).</span>`;
    }

    // Matrix cells table
    const mcells = m ? m.cells : st.runs.map((r,i)=>({index:i, arm:r.arm, schedule:r.schedule, seed:r.seed, status:r.status, run_id:r.run_id, completed_budget_targets:[]}));
    document.getElementById("matrixTable").innerHTML = `<tr><th>#</th><th>Arm</th><th>Schedule</th><th>Seed</th><th>Status</th><th>Live raw frames</th><th>Completed budgets</th><th>25k</th><th>50k</th><th>100k</th><th>250k</th></tr>` +
      mcells.map(c=>{
        const rs = st.runs.find(r=>r.run_id===c.run_id) || {};
        const b = rs.budgets || {};
        const stBadge = c.status==="completed"?`<span class="badge b-ok">done</span>`:c.status==="running"?`<span class="badge b-run">running</span>`:c.status==="failed"?`<span class="badge b-sur">failed</span>`:`<span class="badge b-muted">${esc(c.status)}</span>`;
        const raw = rs.budgets && m && m.active_cell_index===c.index && st.selected && st.selected.live ? st.selected.live.live_raw_frames.toLocaleString() : (st.selected && st.selected.run_id===c.run_id && st.selected.live && c.status!=="completed" ? st.selected.live.live_raw_frames.toLocaleString() : "—");
        const bud = (c.completed_budget_targets||[]).map(x=>`${Number(x)/1000}k`).join(", ") || "—";
        return `<tr class="clickable ${st.selected && st.selected.run_id===c.run_id?'sel':''}" onclick="selectRun('${esc(c.run_id)}')">
          <td>${c.index+1}</td><td>${esc(c.arm)}</td><td>${esc(c.schedule)}</td><td>${esc(c.seed)}</td><td>${stBadge}</td><td>${raw}</td><td class="muted">${esc(bud)}</td>
          <td>${b["25000"]!==undefined?b["25000"]:"—"}</td><td>${b["50000"]!==undefined?b["50000"]:"—"}</td><td>${b["100000"]!==undefined?b["100000"]:"—"}</td><td>${b["250000"]!==undefined?b["250000"]:"—"}</td></tr>`;
      }).join("");

    document.getElementById("btnStat").textContent = "Curve schedule: " + curveSched + " (click to toggle)";
  }catch(e){
    document.getElementById("clock").textContent = "· reconnecting (" + e + ")";
  }
}
function selectRun(rid){
  manualRunId = rid;
  document.getElementById("followActive").checked = false;
  poll();
}
document.getElementById("runSelect").addEventListener("change", e=>selectRun(e.target.value));
document.getElementById("followActive").addEventListener("change", e=>{ if(e.target.checked){ manualRunId=null; poll(); } });
document.getElementById("btnStat").addEventListener("click", ()=>{ curveSched = curveSched==="stationary"?"aba_switch":"stationary"; poll(); });
poll();
setInterval(poll, 1000);
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "GARDashboard/1.0"
    data: DashboardData = None  # set on subclass/factory

    def log_message(self, fmt, *args):
        pass  # keep server stdout clean

    def _send(self, code: int, body: bytes, ctype: str):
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
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path == "/" or path == "/index.html":
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/state":
            run_id = qs.get("run_id", [None])[0]
            sch = qs.get("schedule_view", [None])[0]
            payload = self.data.state(run_id, sch)
            self._send(200, json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8")
            return
        if path.startswith("/file/"):
            rel = path[len("/file/"):]
            target = (self.data.results_root / rel).resolve()
            try:
                target.relative_to(self.data.results_root)
            except ValueError:
                self._send(403, b"forbidden", "text/plain")
                return
            if not target.exists() or target.suffix.lower() != ".png":
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, target.read_bytes(), "image/png")
            return
        self._send(404, b"not found", "text/plain")


def serve_dashboard(results_root: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    data = DashboardData(results_root)

    class BoundHandler(_Handler):
        pass

    BoundHandler.data = data
    httpd = ThreadingHTTPServer((host, port), BoundHandler)
    httpd.daemon_threads = True
    print(f"GAR-1 live dashboard serving at http://{host}:{port} (reading {Path(results_root).resolve()})", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
