"""Watch analyses run: a notebook widget, text bars, and the snapshot both use.

``dmv.monitor(workdir)`` returns a widget in a notebook (one bar per analysis,
grouped by sweep; click one for its log), or prints text bars until everything
ends in a terminal. It only reads files the supervisor and adapters write, so it
can be opened, closed and reopened at any time, from any kernel.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dega_multiverse.utils import in_notebook, now_iso, parse_iso, read_json, tail

# -- the snapshot ----------------------------------------------------------------------------


def snapshot(workdir: str | os.PathLike, analyses: Sequence[str] | None = None) -> dict[str, Any]:
    """What every view shows: per-analysis state, progress, time, memory; the budget."""
    from dega_multiverse.envs import detect_accelerator
    from dega_multiverse.plan import Multiverse
    from dega_multiverse.runner import _resolve_targets, analysis_state, job_dir
    from dega_multiverse.supervisor import get_budget, info_path, is_running

    mv = Multiverse(workdir)
    plan = mv.analyses
    accelerator = detect_accelerator()
    now = time.time()
    jobs: dict[str, dict[str, Any]] = {}
    rows = []
    for name in _resolve_targets(mv, analyses):
        info = analysis_state(mv, name, accelerator)
        state = info["state"]
        run = info.get("run") or {}
        job_id = info.get("job_id")
        if job_id and job_id not in jobs:
            folder = job_dir(mv.workdir, job_id)
            jobs[job_id] = {"live": read_json(folder / "live.json") or {}, "job": read_json(folder / "job.json") or {}}
        live = jobs.get(job_id, {}).get("live", {}) if job_id else {}
        job = jobs.get(job_id, {}).get("job", {}) if job_id else {}
        progress = read_json(job_dir(mv.workdir, job_id) / "out" / name / "progress.json") if job_id else None
        started = parse_iso(info.get("started"))
        ended = parse_iso(info.get("ended"))
        elapsed = (ended or now) - started if started and state in ("running", "done", "failed", "cancelled") else None
        if state == "done" and run.get("wall_s") is not None:
            elapsed = run.get("wall_s")  # the analysis's own time, not its job's
        fraction = None
        step = None
        eta = None
        if state == "running":
            if progress and progress.get("step") not in (None, "done"):
                step = progress.get("step")
                fraction = progress.get("fraction")
            estimate = _estimate_s(job, mv.n_elements)
            if fraction is None and estimate and elapsed is not None:
                fraction = min(0.95, elapsed / estimate)
                eta = max(0.0, estimate - elapsed)
        elif state == "done":
            fraction = 1.0
        rows.append(
            {
                "name": name,
                "method": plan[name]["method"],
                "sweep": plan[name].get("sweep") or "",
                "state": state,
                "step": step,
                "fraction": fraction,
                "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
                "eta_s": round(eta, 1) if eta is not None else None,
                "rss_gb": live.get("rss_gb") if state == "running" else None,
                "peak_rss_gb": info.get("peak_rss_gb") or live.get("peak_rss_gb"),
                "memory_gb": info.get("memory_gb"),
                "n_labels": run.get("n_labels_achieved") if state == "done" else None,
                "target": run.get("n_labels_target") if state == "done" else None,
                "runtime_s": run.get("runtime_s") if state == "done" else None,
                "error": info.get("error"),
                "error_kind": info.get("error_kind"),
                "job_id": job_id,
            }
        )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    supervisor = read_json(info_path(), {}) or {}
    return {
        "workdir": str(mv.workdir),
        "title": mv.workdir.name,
        "time": now_iso(),
        "supervisor": {
            "running": is_running(),
            "budget": supervisor.get("budget") or get_budget(),
            "memory_reserved_gb": supervisor.get("memory_reserved_gb", 0),
            "threads_reserved": supervisor.get("threads_reserved", 0),
        },
        "counts": counts,
        "active": any(r["state"] in ("queued", "building_env", "running") for r in rows),
        "analyses": rows,
    }


def _estimate_s(job: dict[str, Any], n_elements: int) -> float | None:
    per_100k = job.get("runtime_s_per_100k")
    if not per_100k:
        return None
    return float(per_100k) * max(n_elements, 1) / 1e5


def log_tail(workdir: str | os.PathLike, analysis: str, lines: int = 25) -> str:
    from dega_multiverse.runner import job_dir, read_status

    status = read_status(workdir, analysis)
    head = ""
    if status.get("error"):
        head = f"[{status.get('error_kind', 'error')}] {status['error']}\n\n"
    if not status.get("job_id"):
        return head or "(no job log)"
    text = tail(job_dir(workdir, status["job_id"]) / "log.txt", lines)
    if not text and status.get("error_kind") == "env_build":
        from dega_multiverse import paths

        logs = sorted(paths.envs_dir().glob(f"{status.get('method', '')}-*.build.log"), key=lambda p: p.stat().st_mtime)
        text = tail(logs[-1], lines) if logs else ""
    return head + (text or "(log is empty)")


# -- text bars -------------------------------------------------------------------------------

_ICONS = {"done": "✓", "failed": "✕", "running": "▶", "queued": "·", "building_env": "⚙", "cancelled": "–", "stale": "↻", "not run": " ", "lost": "?"}


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 1:
        return "<1s"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def text_bars(snap: dict[str, Any], width: int = 24) -> str:
    rows = snap["analyses"]
    if not rows:
        return "no analyses"
    name_w = min(36, max(len(r["name"]) for r in rows))
    counts = ", ".join(f"{n} {s}" for s, n in sorted(snap["counts"].items()))
    budget = snap["supervisor"]["budget"]
    lines = [
        f"{snap['title']}: {counts}   "
        f"[memory {snap['supervisor']['memory_reserved_gb']:.1f}/{budget.get('max_memory_gb', 0):.0f} GB, "
        f"threads {snap['supervisor']['threads_reserved']}/{int(budget.get('max_threads', 0))}]"
    ]
    sweep = None
    for r in rows:
        if r["sweep"] != sweep:
            sweep = r["sweep"]
            lines.append(f"  {sweep or '(single analyses)'}")
        fraction = r["fraction"] or 0.0
        filled = int(round(fraction * width))
        bar = "█" * filled + "░" * (width - filled)
        detail = []
        if r["state"] == "done" and r["n_labels"] is not None:
            detail.append(f"{r['n_labels']} labels" + (f" (target {r['target']})" if r["target"] else ""))
        if r["step"]:
            detail.append(str(r["step"]))
        if r["elapsed_s"] is not None:
            detail.append(_duration(r["elapsed_s"]))
        if r["eta_s"]:
            detail.append(f"~{_duration(r['eta_s'])} left")
        if r["rss_gb"] is not None:
            detail.append(f"{r['rss_gb']:.1f}/{r['memory_gb'] or 0:.1f} GB")
        if r["state"] == "failed" and r["error"]:
            detail.append(str(r["error"]).splitlines()[0][:60])
        lines.append(
            f"    {r['name'][:name_w]:<{name_w}} {bar} {_ICONS.get(r['state'], ' ')} {r['state']:<12} {'  '.join(detail)}"
        )
    return "\n".join(lines)


def watch(workdir: str | os.PathLike, analyses: Sequence[str] | None = None, interval: float = 2.0) -> dict[str, Any]:
    """Print text bars until no analysis is queued or running."""
    clear = sys.stdout.isatty()
    while True:
        snap = snapshot(workdir, analyses)
        if clear:
            sys.stdout.write("\x1b[2J\x1b[H")
        print(text_bars(snap), flush=True)
        if not snap["active"]:
            return snap
        time.sleep(interval)


# -- the widget ------------------------------------------------------------------------------

_ESM = r"""
const STATE = {
  queued:       { icon: "·", label: "queued" },
  building_env: { icon: "⚙", label: "building env" },
  running:      { icon: "▶", label: "running" },
  done:         { icon: "✓", label: "done" },
  failed:       { icon: "✕", label: "failed" },
  cancelled:    { icon: "–", label: "cancelled" },
  stale:        { icon: "↻", label: "stale" },
  lost:         { icon: "?", label: "lost" },
  "not run":    { icon: " ", label: "not run" },
};

function dur(s) {
  if (s === null || s === undefined) return "";
  if (s < 1) return "<1s";
  s = Math.round(s);
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m" + String(s % 60).padStart(2, "0") + "s";
  return Math.floor(s / 3600) + "h" + String(Math.floor((s % 3600) / 60)).padStart(2, "0") + "m";
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function fmt(v) {
  if (v === null || v === undefined) return "";
  if (Math.abs(v) >= 10000) return (v / 1000).toFixed(v >= 100000 ? 0 : 1) + "K";
  if (Number.isInteger(v)) return v.toLocaleString();
  return v >= 100 ? Math.round(v).toLocaleString() : v.toFixed(1);
}

// One horizontal bar chart (one series, so no legend): value at each bar's tip,
// a hover tooltip on each bar, an optional dashed reference line.
function barChart(root, tooltip, title, rows, key, unit, ref) {
  const card = el("div", "dmv-card");
  card.appendChild(el("div", "dmv-card-title", title));
  const vals = rows.map((r) => r[key]).filter((v) => v !== null && v !== undefined);
  const max = niceMax(Math.max(...vals, ref || 0));
  const plot = el("div", "dmv-plot");
  for (const r of rows) {
    const v = r[key];
    const line = el("div", "dmv-chart-row");
    line.appendChild(el("div", "dmv-chart-name", r.name));
    const track = el("div", "dmv-chart-track");
    if (v !== null && v !== undefined) {
      const bar = el("div", "dmv-chart-bar");
      bar.style.width = Math.max(0.5, (100 * v) / max) + "%";
      bar.tabIndex = 0;
      const show = (ev) => {
        tooltip.replaceChildren();
        tooltip.appendChild(el("div", "dmv-tip-value", fmt(v) + (unit ? " " + unit : "")));
        tooltip.appendChild(el("div", "dmv-tip-name", r.name));
        tooltip.style.display = "block";
        const box = root.getBoundingClientRect();
        const at = ev.clientX !== undefined ? ev : bar.getBoundingClientRect();
        tooltip.style.left = ((ev.clientX ?? at.right) - box.left + 12) + "px";
        tooltip.style.top = ((ev.clientY ?? at.top) - box.top + 12) + "px";
      };
      bar.addEventListener("pointermove", show);
      bar.addEventListener("focus", show);
      bar.addEventListener("pointerleave", () => (tooltip.style.display = "none"));
      bar.addEventListener("blur", () => (tooltip.style.display = "none"));
      track.appendChild(bar);
      track.appendChild(el("span", "dmv-chart-value", fmt(v)));
    }
    if (ref) {
      const rl = el("div", "dmv-ref");
      rl.style.left = (100 * ref) / max + "%";
      track.appendChild(rl);
    }
    line.appendChild(track);
    plot.appendChild(line);
  }
  card.appendChild(plot);
  const axisRow = el("div", "dmv-chart-row dmv-axis-row");
  axisRow.appendChild(el("div", ""));
  const axis = el("div", "dmv-axis");
  axis.appendChild(el("span", "", "0"));
  axis.appendChild(el("span", "", fmt(max) + (unit ? " " + unit : "")));
  axisRow.appendChild(axis);
  card.appendChild(axisRow);
  if (ref) card.appendChild(el("div", "dmv-ref-note", "dashed line: target " + fmt(ref)));
  return card;
}

function render({ model, el: host }) {
  const root = el("div", "dmv-root");
  host.appendChild(root);
  const tooltip = el("div", "dmv-tooltip");

  function draw() {
    const data = model.get("data") || {};
    const rows = data.analyses || [];
    const selected = model.get("selected");
    root.replaceChildren();

    const head = el("div", "dmv-head");
    head.appendChild(el("span", "dmv-title", data.title || "dega-multiverse"));
    const counts = data.counts || {};
    const parts = Object.keys(counts).sort().map((s) => counts[s] + " " + ((STATE[s] || {}).label || s));
    head.appendChild(el("span", "dmv-sub", parts.join(" · ")));
    const sup = data.supervisor || {};
    const b = sup.budget || {};
    head.appendChild(el("span", "dmv-sub dmv-right",
      "memory " + (sup.memory_reserved_gb || 0).toFixed(1) + " / " + Math.round(b.max_memory_gb || 0) + " GB · threads " +
      (sup.threads_reserved || 0) + " / " + Math.round(b.max_threads || 0) + (sup.running ? "" : " · supervisor idle")));
    root.appendChild(head);

    const list = el("div", "dmv-list");
    let sweep = null;
    for (const r of rows) {
      if (r.sweep !== sweep) {
        sweep = r.sweep;
        list.appendChild(el("div", "dmv-group", sweep || "single analyses"));
      }
      const row = el("div", "dmv-row" + (r.name === selected ? " dmv-selected" : ""));
      row.tabIndex = 0;
      row.title = "click for the log";
      row.appendChild(el("div", "dmv-name", r.name));
      const meter = el("div", "dmv-meter dmv-" + r.state.replace(" ", "_"));
      const fill = el("div", "dmv-fill");
      fill.style.width = (100 * (r.fraction || 0)) + "%";
      if (r.state === "running" && (r.fraction === null || r.fraction === undefined)) fill.className += " dmv-indeterminate";
      meter.appendChild(fill);
      row.appendChild(meter);
      const st = STATE[r.state] || { icon: "", label: r.state };
      const stateEl = el("div", "dmv-state dmv-s-" + r.state.replace(" ", "_"));
      stateEl.appendChild(el("span", "dmv-icon", st.icon));
      stateEl.appendChild(el("span", "", st.label));
      row.appendChild(stateEl);
      const d = [];
      if (r.state === "done" && r.n_labels !== null) d.push(r.n_labels + " labels" + (r.target ? " (target " + r.target + ")" : ""));
      if (r.step) d.push(r.step);
      if (r.elapsed_s !== null && r.elapsed_s !== undefined) d.push(dur(r.elapsed_s));
      if (r.eta_s) d.push("~" + dur(r.eta_s) + " left");
      if (r.rss_gb !== null && r.rss_gb !== undefined) d.push(r.rss_gb.toFixed(1) + " / " + (r.memory_gb || 0).toFixed(1) + " GB");
      if (r.state === "failed" && r.error) d.push(String(r.error).split("\n")[0].slice(0, 80));
      row.appendChild(el("div", "dmv-detail", d.join(" · ")));
      const pick = () => { model.set("selected", r.name === selected ? "" : r.name); model.save_changes(); };
      row.addEventListener("click", pick);
      row.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } });
      list.appendChild(row);
    }
    root.appendChild(list);

    if (selected) {
      const log = el("div", "dmv-log");
      log.appendChild(el("div", "dmv-card-title", "log · " + selected));
      log.appendChild(el("pre", "", model.get("log_tail") || "…"));
      root.appendChild(log);
    }

    const done = rows.filter((r) => r.state === "done");
    if (!data.active && done.length) {
      const charts = el("div", "dmv-charts");
      const targets = [...new Set(done.map((r) => r.target).filter((t) => t))];
      charts.appendChild(barChart(root, tooltip, "Labels per analysis", done, "n_labels", "", targets.length === 1 ? targets[0] : null));
      charts.appendChild(barChart(root, tooltip, "Runtime per analysis", done, "runtime_s", "s", null));
      root.appendChild(charts);
    }
    root.appendChild(tooltip);
  }

  model.on("change:data", draw);
  model.on("change:selected", draw);
  model.on("change:log_tail", draw);
  draw();
}

export default { render };
"""

_CSS = r"""
.dmv-root {
  --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --accent: #257de0; --accent-track: #cce3fd; --good: #0aac23; --good-text: #006c10;
  --critical: #dc3c3d; --warning: #fbb315; --neutral: #efefef; --hover: rgba(11,11,11,0.04);
  --ring: rgba(11,11,11,0.10);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 12px; color: var(--ink);
  background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 10px 12px;
  position: relative; max-width: 1100px;
}
@media (prefers-color-scheme: dark) {
  .dmv-root { --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
    --accent: #338ced; --accent-track: #0e3d7e; --good: #0aac23; --good-text: #53c556; --critical: #dc3c3d;
    --neutral: #383838; --hover: rgba(255,255,255,0.05); --ring: rgba(255,255,255,0.10); }
}
body[data-jp-theme-light="true"] .dmv-root, body.vscode-light .dmv-root {
  --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --accent: #257de0; --accent-track: #cce3fd; --good-text: #006c10; --neutral: #efefef;
  --hover: rgba(11,11,11,0.04); --ring: rgba(11,11,11,0.10);
}
body[data-jp-theme-light="false"] .dmv-root, body.vscode-dark .dmv-root {
  --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
  --accent: #338ced; --accent-track: #0e3d7e; --good-text: #53c556; --neutral: #383838;
  --hover: rgba(255,255,255,0.05); --ring: rgba(255,255,255,0.10);
}
.dmv-head { display: flex; gap: 12px; align-items: baseline; margin-bottom: 6px; flex-wrap: wrap; }
.dmv-title { font-weight: 600; font-size: 13px; }
.dmv-sub { color: var(--ink-2); }
.dmv-right { margin-left: auto; font-variant-numeric: tabular-nums; }
.dmv-list { max-height: 420px; overflow-y: auto; }
.dmv-group { color: var(--ink-2); font-weight: 600; margin: 8px 0 2px; }
.dmv-row { display: grid; grid-template-columns: minmax(120px, 230px) minmax(80px, 1fr) 110px minmax(120px, 2fr);
  gap: 10px; align-items: center; padding: 3px 4px; border-radius: 4px; cursor: pointer; }
.dmv-row:hover, .dmv-row:focus-visible { background: var(--hover); outline: none; }
.dmv-selected { background: var(--hover); }
.dmv-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dmv-meter { height: 8px; border-radius: 4px; background: var(--accent-track); overflow: hidden; }
.dmv-fill { height: 100%; border-radius: 4px; background: var(--accent); transition: width 0.6s ease; }
.dmv-done .dmv-fill { background: var(--good); }
.dmv-failed { background: var(--neutral); } .dmv-failed .dmv-fill { width: 100% !important; background: var(--critical); }
.dmv-queued, .dmv-not_run, .dmv-cancelled, .dmv-stale, .dmv-lost { background: var(--neutral); }
.dmv-building_env { background: var(--neutral); }
.dmv-building_env .dmv-fill { width: 30% !important; background: var(--warning); animation: dmv-slide 1.6s ease-in-out infinite; }
.dmv-indeterminate { width: 30% !important; animation: dmv-slide 1.6s ease-in-out infinite; }
@keyframes dmv-slide { 0% { margin-left: -30%; } 100% { margin-left: 100%; } }
@media (prefers-reduced-motion: reduce) { .dmv-indeterminate, .dmv-building_env .dmv-fill { animation: none; margin-left: 0; } }
.dmv-state { display: flex; gap: 5px; align-items: center; color: var(--ink-2); white-space: nowrap; }
.dmv-icon { width: 12px; text-align: center; font-weight: 700; }
.dmv-s-done .dmv-icon { color: var(--good-text); } .dmv-s-failed .dmv-icon { color: var(--critical); }
.dmv-s-done, .dmv-s-failed, .dmv-s-running { color: var(--ink); }
.dmv-detail { color: var(--ink-2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; }
.dmv-log { margin-top: 8px; border-top: 1px solid var(--grid); padding-top: 6px; }
.dmv-log pre { max-height: 240px; overflow: auto; margin: 4px 0 0; font-size: 11px; color: var(--ink); white-space: pre-wrap; }
.dmv-charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; margin-top: 10px;
  border-top: 1px solid var(--grid); padding-top: 8px; }
.dmv-card-title { font-weight: 600; margin-bottom: 4px; }
.dmv-plot { max-height: 360px; overflow-y: auto; }
.dmv-chart-row { display: grid; grid-template-columns: minmax(90px, 180px) 1fr; gap: 8px; align-items: center; height: 18px; }
.dmv-chart-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink-2); }
.dmv-chart-track { position: relative; height: 12px; display: flex; align-items: center; border-left: 1px solid var(--axis); }
.dmv-chart-bar { height: 12px; background: var(--accent); border-radius: 0 4px 4px 0; outline: none; }
.dmv-chart-bar:hover, .dmv-chart-bar:focus-visible { filter: brightness(1.15); }
.dmv-chart-value { margin-left: 4px; color: var(--ink); font-variant-numeric: tabular-nums; white-space: nowrap; }
.dmv-ref { position: absolute; top: -3px; bottom: -3px; border-left: 1.5px dashed var(--ink-2); pointer-events: none; }
.dmv-ref-note { color: var(--ink-2); margin-top: 2px; }
.dmv-axis-row { height: auto; padding-right: 0; }
.dmv-axis { display: flex; justify-content: space-between; color: var(--ink-2);
  font-variant-numeric: tabular-nums; border-top: 1px solid var(--grid); padding-top: 2px; }
.dmv-plot, .dmv-axis-row { scrollbar-gutter: stable; }
.dmv-tooltip { position: absolute; display: none; pointer-events: none; background: var(--surface); color: var(--ink);
  border: 1px solid var(--ring); border-radius: 6px; padding: 4px 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.12); z-index: 10; }
.dmv-tip-value { font-weight: 600; font-size: 13px; }
.dmv-tip-name { color: var(--ink-2); }
"""


def _widget_class():
    import anywidget
    import traitlets

    class ProgressWidget(anywidget.AnyWidget):
        """Live progress of a multiverse's analyses (updated by a background thread)."""

        _esm = _ESM
        _css = _CSS
        data = traitlets.Dict().tag(sync=True)
        selected = traitlets.Unicode("").tag(sync=True)
        log_tail = traitlets.Unicode("").tag(sync=True)

        def __init__(self, workdir: str | os.PathLike, analyses: Sequence[str] | None = None, interval: float = 2.0):
            super().__init__()
            self._workdir = Path(workdir)
            self._analyses = list(analyses) if analyses else None
            self._interval = interval
            self._stop = threading.Event()
            self.refresh()
            self.observe(lambda change: self._update_log(), names="selected")
            self._thread = threading.Thread(target=self._loop, name="dmv-monitor", daemon=True)
            self._thread.start()

        def refresh(self) -> None:
            try:
                self.data = snapshot(self._workdir, self._analyses)
            except Exception as exc:  # keep the widget alive; show the error in the title
                self.data = {**(self.data or {}), "title": f"monitor error: {exc!r}"}
            self._update_log()

        def _update_log(self) -> None:
            if self.selected:
                self.log_tail = log_tail(self._workdir, self.selected)

        def _loop(self) -> None:
            idle_rounds = 0
            while not self._stop.wait(self._interval):
                self.refresh()
                idle_rounds = 0 if self.data.get("active") else idle_rounds + 1
                if idle_rounds >= 2:  # one more refresh after the end, then stop polling
                    break

        def stop(self) -> None:
            self._stop.set()

        def close(self) -> None:
            self.stop()
            super().close()

    return ProgressWidget


def monitor(workdir: str | os.PathLike, analyses: Sequence[str] | None = None, interval: float = 2.0):
    """A progress widget in a notebook; text bars until the end in a terminal."""
    if in_notebook():
        return _widget_class()(workdir, analyses, interval)
    return watch(workdir, analyses, interval)
