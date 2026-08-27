#pragma once

// Embedded single-page web UI for the setr-inspect HTTP host (served at GET /).
// The page is a self-contained HTML5 document: inline CSS + vanilla JS, no
// external assets, fully offline. It consumes the host's JSON API
// (/api/stats, /api/root, /api/node/<id>, /api/node/<id>/children, /api/flat,
// /api/top, /api/json, /api/reload) and exposes every setr-inspect CLI feature
// as a switchable tab.
//
// clang-format never reformats raw-string literal contents, so the whole page
// lives untouched inside the R"setr_web(...)setr_web" literal below.

#include <string_view>

namespace setr::inspect {

const std::string_view kWebPage = R"setr_web(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>SETR · Inspect</title>
<style>
:root {
  --bg0: #05070b;
  --bg1: #090c11;
  --bg2: #0b0f15;
  --ink: #dfe7ec;
  --dim: #8a9aa8;
  --faint: #56677a;
  --accent: #7cc7ff;
  --accent-contrast: #04131f;
  --amber: #ffb03a;
  --red: #ff6a5a;
  --line: rgba(124, 199, 255, 0.12);
  --line-strong: rgba(124, 199, 255, 0.22);
  --serif: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, serif;
  --mono: "SF Mono", "Cascadia Mono", "DejaVu Sans Mono", monospace;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html { scrollbar-width: thin; scrollbar-color: #1b2530 transparent; }
body {
  margin: 0;
  background: var(--bg0);
  color: var(--ink);
  font-family: var(--mono);
  font-size: 14px;
  line-height: 1.5;
  overflow-x: hidden;
}
body::before {
  content: "";
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background:
    repeating-linear-gradient(0deg, rgba(124, 199, 255, 0.02) 0 1px, transparent 1px 48px),
    repeating-linear-gradient(90deg, rgba(124, 199, 255, 0.02) 0 1px, transparent 1px 48px);
}
body::after {
  content: "";
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background:
    radial-gradient(ellipse 90% 60% at 6% -12%, rgba(124, 199, 255, 0.05), transparent 60%),
    radial-gradient(ellipse 50% 40% at 112% 112%, rgba(124, 199, 255, 0.035), transparent 60%),
    radial-gradient(circle at 25% 40%, rgba(124, 199, 255, 0.02) 0 1px, transparent 1.4px),
    radial-gradient(circle at 75% 70%, rgba(124, 199, 255, 0.015) 0 1px, transparent 1.4px),
    radial-gradient(ellipse 130% 95% at 50% 50%, transparent 55%, rgba(0, 0, 0, 0.5));
  background-size: auto, auto, 3px 3px, 4px 4px, auto;
}
::selection { background: rgba(124, 199, 255, 0.22); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
*::-webkit-scrollbar { width: 10px; height: 10px; }
*::-webkit-scrollbar-thumb { background: #1b2530; border-radius: 5px; }
*::-webkit-scrollbar-track { background: transparent; }

.app {
  position: relative; z-index: 1;
  display: grid;
  grid-template-columns: 232px minmax(0, 1fr);
  min-height: 100vh;
}

/* --- left rail ------------------------------------------------------------ */
.rail {
  display: flex; flex-direction: column;
  height: 100vh; position: sticky; top: 0;
  background: var(--bg1);
  border-right: 1px solid var(--line-strong);
  animation: bootIn 0.5s cubic-bezier(0.2, 0.7, 0.3, 1) both;
}
.brand { padding: 30px 22px 22px; border-bottom: 1px solid var(--line); }
.brand-kicker {
  font-size: 10px; letter-spacing: 2.5px; text-transform: uppercase;
  color: var(--accent);
}
.brand-mark {
  font-family: var(--serif);
  font-style: italic;
  font-size: 46px;
  line-height: 1;
  margin-top: 10px;
  color: var(--ink);
}
.brand-sub { margin-top: 10px; font-size: 10px; letter-spacing: 1px; color: var(--faint); }

.tabs { flex: 1; padding: 22px 0; }
.tab {
  display: flex; align-items: center; gap: 12px;
  width: 100%;
  padding: 10px 20px;
  border: 0; border-left: 2px solid transparent;
  background: none;
  color: var(--dim);
  font: inherit; font-size: 12px; letter-spacing: 1.2px; text-transform: uppercase;
  text-align: left;
  cursor: pointer;
}
.tab:hover { color: var(--ink); background: rgba(124, 199, 255, 0.04); }
.tab.active {
  color: var(--accent);
  border-left-color: var(--accent);
  background: linear-gradient(90deg, rgba(124, 199, 255, 0.08), rgba(124, 199, 255, 0) 75%);
}
.tab-idx { font-size: 10px; color: var(--faint); }
.tab.active .tab-idx { color: var(--accent); }

.rail-foot { padding: 18px 22px 22px; border-top: 1px solid var(--line); }
.status {
  display: flex; align-items: center; gap: 9px;
  font-size: 10px; letter-spacing: 2px; color: var(--dim);
  margin-bottom: 14px;
}
.led { width: 8px; height: 8px; border-radius: 50%; }
.led-ok { background: var(--accent); box-shadow: 0 0 7px var(--accent); }
.led-busy { background: var(--amber); box-shadow: 0 0 9px var(--amber); }
.led-fault { background: var(--red); box-shadow: 0 0 9px var(--red); }
.clock { margin-top: 12px; font-size: 10px; letter-spacing: 1.5px; color: var(--faint); }

.btn {
  display: inline-block;
  padding: 9px 16px;
  border: 1px solid var(--line-strong);
  background: transparent;
  color: var(--ink);
  font: inherit; font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase;
  cursor: pointer;
}
.btn:hover { background: var(--accent); color: var(--accent-contrast); border-color: var(--accent); }
.btn:disabled { opacity: 0.35; cursor: default; }
.btn:disabled:hover { background: transparent; color: var(--ink); }
.btn-accent { border-color: var(--accent); color: var(--accent); }
.btn-accent:hover { background: var(--accent); color: var(--accent-contrast); }
.reload { width: 100%; padding: 12px 16px; }

/* --- main column ---------------------------------------------------------- */
.main { padding: 48px 56px 80px; min-width: 0; }
.masthead { margin-bottom: 40px; animation: bootIn 0.5s cubic-bezier(0.2, 0.7, 0.3, 1) 0.07s both; }
.mast-kicker {
  font-size: 11px; letter-spacing: 2.5px; text-transform: uppercase;
  color: var(--dim);
}
.mast-title {
  font-family: var(--serif);
  font-weight: 400;
  font-size: 42px;
  line-height: 1.1;
  margin: 10px 0 0;
  color: var(--ink);
}
.mast-title em { font-style: italic; color: var(--accent); }
.error-banner {
  margin-top: 22px;
  padding: 12px 16px;
  border: 1px solid rgba(255, 106, 90, 0.5);
  background: rgba(255, 106, 90, 0.07);
  color: #ffb3ab;
  font-size: 12px;
  letter-spacing: 0.4px;
}

/* --- panels --------------------------------------------------------------- */
.panel {
  border: 1px solid var(--line);
  border-top: 2px solid rgba(124, 199, 255, 0.28);
  background:
    linear-gradient(180deg, rgba(124, 199, 255, 0.02), rgba(124, 199, 255, 0) 42%),
    var(--bg2);
  box-shadow: 0 26px 60px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.03);
  margin-bottom: 28px;
  animation: bootIn 0.55s cubic-bezier(0.2, 0.7, 0.3, 1) both;
}
.main > section.panel:nth-of-type(1) { animation-delay: 0.12s; }
.main > section.panel:nth-of-type(2) { animation-delay: 0.18s; }
.main > section.panel:nth-of-type(3) { animation-delay: 0.24s; }
.main > section.panel:nth-of-type(4) { animation-delay: 0.3s; }
.main > section.panel:nth-of-type(5) { animation-delay: 0.36s; }
.main > section.panel:nth-of-type(6) { animation-delay: 0.42s; }
.panel-head {
  display: flex; align-items: center; gap: 18px;
  padding: 18px 24px;
  border-bottom: 1px solid var(--line);
}
.panel-idx {
  padding: 2px 7px;
  border: 1px solid var(--line-strong);
  font-size: 11px; color: var(--accent);
}
.panel-kicker { font-size: 10px; letter-spacing: 2.5px; text-transform: uppercase; color: var(--dim); }
.panel-title {
  font-family: var(--serif);
  font-style: italic;
  font-weight: 400;
  font-size: 27px;
  line-height: 1.1;
  margin: 3px 0 0;
  color: var(--ink);
}
.panel-meta { margin-left: auto; font-size: 11px; letter-spacing: 1px; color: var(--faint); text-align: right; }
.panel-status {
  padding: 10px 24px;
  border-bottom: 1px solid var(--line);
  font-size: 12px; letter-spacing: 0.5px;
}
.panel-status.busy { color: var(--amber); }
.panel-status.error { color: var(--red); background: rgba(255, 106, 90, 0.06); }
.panel-body { padding: 24px; }

/* --- overview ------------------------------------------------------------- */
.stat-grid { display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; }
.stat {
  grid-column: span 3;
  padding: 16px 18px;
  border: 1px solid var(--line);
  background: rgba(124, 199, 255, 0.015);
}
.stat.hero {
  grid-column: span 6;
  border-color: var(--line-strong);
  background: linear-gradient(160deg, rgba(124, 199, 255, 0.07), rgba(124, 199, 255, 0.015));
}
.stat-label {
  font-size: 10px; letter-spacing: 2px; text-transform: uppercase; color: var(--dim);
}
.stat-value {
  font-family: var(--serif);
  font-size: 34px;
  line-height: 1.15;
  margin-top: 8px;
  color: var(--ink);
}
.stat.hero .stat-value {
  font-size: 64px;
  color: var(--ink);
  text-shadow: 0 0 26px rgba(124, 199, 255, 0.2);
}
.badge-row { margin: 18px 0 0 0; display: flex; gap: 12px; }
.badge {
  padding: 4px 12px;
  border: 1px solid var(--line-strong);
  font-size: 10px; letter-spacing: 2px; text-transform: uppercase;
}
.badge.ok { color: var(--accent); }
.badge.warn { color: var(--amber); border-color: rgba(255, 176, 58, 0.5); }
.ratio-card { margin: 22px 0 0 0; border: 1px solid var(--line); padding: 16px 18px; }
.ratio-bar { display: flex; height: 10px; border: 1px solid var(--line-strong); margin-top: 10px; }
.seg.leaf { background: var(--accent); }
.seg.internal { background: rgba(255, 176, 58, 0.65); }
.ratio-caption { margin-top: 8px; font-size: 10px; letter-spacing: 1.5px; color: var(--faint); }
.warnings {
  margin: 26px 0 0 0;
  border: 1px solid rgba(255, 176, 58, 0.4);
  background: rgba(255, 176, 58, 0.05);
  padding: 14px 18px;
}
.warnings-title { font-size: 10px; letter-spacing: 2.5px; text-transform: uppercase; color: var(--amber); }
.warnings-list { margin: 10px 0 0; padding-left: 18px; font-size: 12px; color: var(--ink); }
.warnings-list li { margin: 4px 0; }

/* --- empty state ---------------------------------------------------------- */
.empty-state { padding: 44px 8px; }
.empty-title {
  font-family: var(--serif);
  font-style: italic;
  font-size: 30px;
  color: var(--accent);
  text-shadow: 0 0 22px rgba(124, 199, 255, 0.18);
}
.empty-note { margin-top: 10px; font-size: 12px; color: var(--dim); max-width: 62ch; }

/* --- tree ----------------------------------------------------------------- */
.tree-row {
  display: flex; align-items: center; gap: 10px;
  width: 100%;
  padding: 4px 10px;
  min-height: 30px;
  border-bottom: 1px solid rgba(124, 199, 255, 0.04);
  color: var(--dim);
  font: inherit; font-size: 12.5px;
  cursor: pointer;
}
.tree-row:hover { background: rgba(124, 199, 255, 0.04); color: var(--ink); }
.tree-row:focus-visible { outline-offset: -2px; }
.twist {
  flex: none;
  width: 18px; height: 18px;
  padding: 0;
  border: 1px solid var(--line);
  background: none;
  color: var(--accent);
  font-size: 9px; line-height: 1;
  cursor: pointer;
}
.twist:hover { background: var(--accent); color: var(--accent-contrast); }
.twist-spacer { flex: none; width: 18px; }
.tree-id { flex: none; min-width: 58px; color: var(--ink); }
.glyph { flex: none; width: 14px; text-align: center; }
.glyph.internal { color: var(--dim); }
.glyph.leaf { color: var(--faint); }
.arity-chip {
  flex: none;
  padding: 0 7px;
  border: 1px solid var(--line);
  font-size: 10px; color: var(--dim);
}
.faith-chip {
  flex: none;
  padding: 0 7px;
  border: 1px solid var(--line);
  font-size: 10px; letter-spacing: 0.5px;
}
.faith-high { color: var(--accent); border-color: var(--line-strong); }
.faith-mid { color: var(--amber); border-color: rgba(255, 176, 58, 0.45); }
.faith-low { color: var(--red); border-color: rgba(255, 106, 90, 0.5); }
.faith-unknown { color: var(--faint); border-color: var(--line); }
.tree-text {
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  min-width: 0;
}
.tree-text.full { white-space: pre-wrap; word-break: break-word; }

/* --- node ----------------------------------------------------------------- */
.node-controls { display: flex; align-items: center; gap: 14px; padding: 18px 24px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
.field {
  padding: 8px 12px;
  border: 1px solid var(--line);
  background: #070a0e;
  color: var(--ink);
  font: inherit; font-size: 12.5px;
}
.field:focus { border-color: var(--accent); outline: none; }
select.field { text-transform: uppercase; letter-spacing: 0.5px; }
.controls-label { font-size: 10px; letter-spacing: 2px; text-transform: uppercase; color: var(--dim); }
.controls { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }
.node-card { border: 1px solid var(--line); padding: 16px 18px; margin-bottom: 14px; }
.card-label { font-size: 10px; letter-spacing: 2.5px; text-transform: uppercase; color: var(--dim); margin-bottom: 10px; }
.card-caption { margin-top: 10px; font-size: 10.5px; letter-spacing: 0.8px; color: var(--faint); }
.node-text {
  white-space: pre-wrap; word-break: break-word;
  margin: 0;
  padding: 14px;
  max-height: 240px; overflow: auto;
  border: 1px solid var(--line);
  background: #070a0e;
  font: inherit; font-size: 12.5px; color: var(--ink);
}
.node-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 18px; margin-top: 4px; }
.spec {
  display: grid; grid-template-columns: 150px minmax(0, 1fr);
  padding: 7px 0;
  border-bottom: 1px solid rgba(124, 199, 255, 0.05);
  font-size: 12.5px;
}
.spec-key { color: var(--faint); }
.spec-val { min-width: 0; overflow-wrap: anywhere; }
.chip-btn {
  padding: 1px 9px;
  margin-right: 7px;
  border: 1px solid var(--line-strong);
  background: none;
  color: var(--ink);
  font: inherit; font-size: 12px;
  cursor: pointer;
}
.chip-btn:hover { background: var(--accent); color: var(--accent-contrast); }
.spec-val-peek { display: flex; align-items: center; flex-wrap: wrap; }
.peek-btn {
  flex: none;
  margin-left: auto;
  padding: 1px 9px;
  border: 1px solid var(--line);
  background: none;
  color: var(--dim);
  font: inherit; font-size: 10px; letter-spacing: 1.2px; text-transform: uppercase;
  cursor: pointer;
}
.peek-btn:hover { color: var(--accent); border-color: var(--line-strong); background: rgba(124, 199, 255, 0.05); }
.peek-btn.open { color: var(--accent); border-color: var(--accent); }
.num-strip { font-size: 11.5px; color: var(--ink); line-height: 1.7; word-break: break-all; }
.num-strip.long { color: var(--dim); }
.sparkline { display: block; width: 100%; height: 72px; }
.spark-grid { stroke: rgba(124, 199, 255, 0.08); stroke-width: 1; }
.spark-poly { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.spark-dot { fill: var(--accent); }

/* --- node preview ---------------------------------------------------------- */
.preview {
  position: fixed; top: 0; right: 0; bottom: 0; z-index: 40;
  width: min(430px, 92vw);
  display: flex; flex-direction: column;
  border-left: 1px solid var(--line-strong);
  background:
    linear-gradient(180deg, rgba(124, 199, 255, 0.03), rgba(124, 199, 255, 0) 34%),
    var(--bg1);
  box-shadow: -30px 0 70px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.03);
  animation: previewIn 0.3s cubic-bezier(0.2, 0.7, 0.3, 1) both;
}
@keyframes previewIn {
  from { opacity: 0; transform: translateX(24px); }
  to { opacity: 1; transform: translateX(0); }
}
.preview-head {
  display: flex; align-items: center; gap: 14px;
  padding: 16px 18px;
  border-bottom: 1px solid var(--line);
}
.preview-kicker { font-size: 10px; letter-spacing: 2.5px; text-transform: uppercase; color: var(--dim); }
.preview-title {
  font-family: var(--serif);
  font-style: italic;
  font-weight: 400;
  font-size: 22px;
  line-height: 1.1;
  margin: 2px 0 0;
  color: var(--ink);
}
.preview-close {
  margin-left: auto;
  width: 30px; height: 30px;
  border: 1px solid var(--line-strong);
  background: none;
  color: var(--dim);
  font: inherit; font-size: 13px;
  cursor: pointer;
}
.preview-close:hover { color: var(--red); border-color: rgba(255, 106, 90, 0.5); }
.preview-status {
  padding: 10px 18px;
  border-bottom: 1px solid var(--line);
  font-size: 12px; letter-spacing: 0.5px;
}
.preview-status.busy { color: var(--amber); }
.preview-status.error { color: var(--red); background: rgba(255, 106, 90, 0.06); }
.preview-body { flex: 1; overflow: auto; padding: 18px; }
.preview-text {
  white-space: pre-wrap; word-break: break-word;
  margin: 0;
  padding: 14px;
  max-height: 42vh; overflow: auto;
  border: 1px solid var(--line);
  background: #070a0e;
  font: inherit; font-size: 12.5px; color: var(--ink);
}
.preview-spec {
  display: grid; grid-template-columns: 130px minmax(0, 1fr);
  padding: 6px 0;
  border-bottom: 1px solid rgba(124, 199, 255, 0.05);
  font-size: 12px;
}
.preview-actions { display: flex; gap: 10px; margin-top: 16px; }
.row-view {
  flex: none;
  padding: 1px 7px;
  border: 1px solid transparent;
  background: none;
  color: var(--faint);
  font: inherit; font-size: 9px; letter-spacing: 1.2px; text-transform: uppercase;
  cursor: pointer;
}
.row-view:hover { color: var(--accent); border-color: var(--line); }

/* --- tables --------------------------------------------------------------- */
.table-wrap { overflow: auto; max-height: 62vh; border: 1px solid var(--line); }
.data-table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 12.5px; }
.data-table th {
  position: sticky; top: 0; z-index: 1;
  background: var(--bg1);
  padding: 9px 10px;
  border-bottom: 1px solid var(--line-strong);
  font-size: 10px; letter-spacing: 1.5px; text-transform: uppercase;
  color: var(--dim);
  text-align: left;
}
.data-table td { padding: 7px 10px; border-bottom: 1px solid rgba(124, 199, 255, 0.035); overflow-wrap: anywhere; vertical-align: top; }
.data-table tbody tr { cursor: pointer; }
.data-table tbody tr:hover { background: rgba(124, 199, 255, 0.04); }
.c-id { width: 64px; }
.c-type { width: 100px; }
.c-num { width: 92px; }
.c-faith { width: 96px; }
.c-depth { width: 66px; }
.c-arity { width: 62px; }
.c-view { width: 56px; }
.c-text { color: var(--dim); }
.th-sort {
  padding: 0;
  border: 0; background: none;
  color: inherit;
  font: inherit; font-size: inherit; letter-spacing: inherit; text-transform: inherit;
  cursor: pointer;
}
.th-sort:hover { color: var(--accent); }

/* --- json ----------------------------------------------------------------- */
.toggle-row { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--dim); cursor: pointer; }
.toggle-row input { accent-color: var(--accent); width: 15px; height: 15px; }
.size-warning {
  margin-bottom: 16px;
  padding: 13px 16px;
  border: 1px solid rgba(255, 176, 58, 0.55);
  background: rgba(255, 176, 58, 0.07);
  color: var(--amber);
  font-size: 12.5px; letter-spacing: 0.4px;
}
.copy-status { font-size: 11px; letter-spacing: 1px; color: var(--accent); }
.json-out {
  white-space: pre-wrap; word-break: break-word;
  margin: 0;
  padding: 16px;
  max-height: 64vh; overflow: auto;
  border: 1px solid var(--line);
  background: #070a0e;
  font: inherit; font-size: 12px; line-height: 1.6;
  color: var(--ink);
}

/* --- the one orchestrated animation ---------------------------------------- */
@keyframes bootIn {
  from { opacity: 0; transform: translateX(-16px); }
  to { opacity: 1; transform: translateX(0); }
}
@media (prefers-reduced-motion: reduce) {
  .rail, .masthead, .panel, .preview { animation: none; }
}
@media (max-width: 900px) {
  .app { grid-template-columns: 1fr; }
  .rail { height: auto; position: static; }
  .tabs { display: flex; flex-wrap: wrap; padding: 10px; }
  .tab { width: auto; border-left: 0; border-bottom: 2px solid transparent; }
  .tab.active { border-bottom-color: var(--accent); background: none; }
  .main { padding: 28px 20px 60px; }
  .node-grid { grid-template-columns: 1fr; }
  .warnings { margin-left: 0; }
}
</style>
</head>
<body>
<div class="app">
  <aside class="rail">
    <div class="brand">
      <div class="brand-kicker">SETR // Lab Instrument</div>
      <div class="brand-mark">Inspect</div>
      <div class="brand-sub">knowledge tree · read-only deck</div>
    </div>
    <nav class="tabs" role="tablist" aria-label="inspection views">
      <button class="tab active" id="tab-overview" role="tab" aria-selected="true"
              aria-controls="panel-overview" data-tab="overview">
        <span class="tab-idx">01</span><span>Overview</span>
      </button>
      <button class="tab" id="tab-tree" role="tab" aria-selected="false"
              aria-controls="panel-tree" data-tab="tree">
        <span class="tab-idx">02</span><span>Tree</span>
      </button>
      <button class="tab" id="tab-node" role="tab" aria-selected="false"
              aria-controls="panel-node" data-tab="node">
        <span class="tab-idx">03</span><span>Node</span>
      </button>
      <button class="tab" id="tab-flat" role="tab" aria-selected="false"
              aria-controls="panel-flat" data-tab="flat">
        <span class="tab-idx">04</span><span>Flat</span>
      </button>
      <button class="tab" id="tab-top" role="tab" aria-selected="false"
              aria-controls="panel-top" data-tab="top">
        <span class="tab-idx">05</span><span>Top</span>
      </button>
      <button class="tab" id="tab-json" role="tab" aria-selected="false"
              aria-controls="panel-json" data-tab="json">
        <span class="tab-idx">06</span><span>JSON</span>
      </button>
    </nav>
    <div class="rail-foot">
      <div class="status">
        <span class="led led-ok" id="led"></span>
        <span id="status-text">READY</span>
      </div>
      <button class="btn btn-accent reload" id="btn-reload">↺ Reload Data</button>
      <div class="clock" id="clock">—</div>
    </div>
  </aside>

  <main class="main">
    <header class="masthead">
      <div class="mast-kicker">setr-inspect · local host · reload refreshes the store</div>
      <h1 class="mast-title">Tree <em>Inspection</em> Deck</h1>
      <div class="error-banner" id="error-banner" hidden></div>
    </header>

    <section class="panel" id="panel-overview" role="tabpanel" aria-labelledby="tab-overview">
      <div class="panel-head">
        <div class="panel-idx">01</div>
        <div>
          <div class="panel-kicker">Tree Health</div>
          <div class="panel-title">Overview</div>
        </div>
        <div class="panel-meta" id="overview-meta">—</div>
      </div>
      <div class="panel-status" id="overview-status" aria-live="polite" hidden></div>
      <div class="panel-body" id="overview-body"></div>
    </section>

    <section class="panel" id="panel-tree" role="tabpanel" aria-labelledby="tab-tree" hidden>
      <div class="panel-head">
        <div class="panel-idx">02</div>
        <div>
          <div class="panel-kicker">Directory Browser</div>
          <div class="panel-title">Tree</div>
        </div>
        <div class="panel-meta">lazy · one level per expand</div>
      </div>
      <div class="node-controls">
        <button class="btn" id="tree-truncate-btn">text: 60 chars</button>
      </div>
      <div class="panel-status" id="tree-status" aria-live="polite" hidden></div>
      <div class="panel-body" id="tree-body"></div>
    </section>

    <section class="panel" id="panel-node" role="tabpanel" aria-labelledby="tab-node" hidden>
      <div class="panel-head">
        <div class="panel-idx">03</div>
        <div>
          <div class="panel-kicker">Single Node</div>
          <div class="panel-title">Node</div>
        </div>
        <div class="panel-meta" id="node-meta">—</div>
      </div>
      <div class="node-controls">
        <label class="controls-label" for="node-id-input">Node id</label>
        <input class="field" id="node-id-input" type="number" min="0" step="1"
               placeholder="e.g. 3" autocomplete="off">
        <button class="btn btn-accent" id="node-fetch-btn">Inspect</button>
      </div>
      <div class="panel-status" id="node-status" aria-live="polite" hidden></div>
      <div class="panel-body" id="node-body">
        <div class="empty-state">
          <div class="empty-title">Inspect a node</div>
          <div class="empty-note">Enter a node id above and press Inspect — or click any node
            in the Tree view. Full text, fidelity sparkline and embedding head are rendered here.</div>
        </div>
      </div>
    </section>

    <section class="panel" id="panel-flat" role="tabpanel" aria-labelledby="tab-flat" hidden>
      <div class="panel-head">
        <div class="panel-idx">04</div>
        <div>
          <div class="panel-kicker">Preorder Listing</div>
          <div class="panel-title">Flat</div>
        </div>
        <div class="panel-meta">click a column header to sort</div>
      </div>
      <div class="node-controls">
        <button class="btn" id="flat-truncate-btn">text: 60 chars</button>
      </div>
      <div class="panel-status" id="flat-status" aria-live="polite" hidden></div>
      <div class="panel-body" id="flat-body"></div>
    </section>

    <section class="panel" id="panel-top" role="tabpanel" aria-labelledby="tab-top" hidden>
      <div class="panel-head">
        <div class="panel-idx">05</div>
        <div>
          <div class="panel-kicker">Ranked Nodes</div>
          <div class="panel-title">Top</div>
        </div>
        <div class="panel-meta" id="top-meta">top 10 by loss</div>
      </div>
      <div class="node-controls">
        <label class="controls-label" for="top-by">By</label>
        <select class="field" id="top-by">
          <option value="loss">loss</option>
          <option value="fidelity">fidelity</option>
          <option value="faithfulness">faithfulness</option>
        </select>
        <label class="controls-label" for="top-n">N</label>
        <input class="field" id="top-n" type="number" min="1" max="1000" step="1" value="10">
        <button class="btn btn-accent" id="top-fetch">Rank</button>
      </div>
      <div class="panel-status" id="top-status" aria-live="polite" hidden></div>
      <div class="panel-body" id="top-body"></div>
    </section>

    <section class="panel" id="panel-json" role="tabpanel" aria-labelledby="tab-json" hidden>
      <div class="panel-head">
        <div class="panel-idx">06</div>
        <div>
          <div class="panel-kicker">Raw Export</div>
          <div class="panel-title">JSON</div>
        </div>
        <div class="panel-meta" id="json-meta">—</div>
      </div>
      <div class="node-controls">
        <label class="toggle-row" for="json-full">
          <input type="checkbox" id="json-full">
          <span>full vectors</span>
        </label>
        <button class="btn" id="json-fetch">Fetch</button>
        <button class="btn" id="json-copy">Copy</button>
        <span class="copy-status" id="json-copy-status"></span>
      </div>
      <div class="panel-status" id="json-status" aria-live="polite" hidden></div>
      <div class="panel-body">
        <div class="size-warning" id="json-size-warning" hidden></div>
        <pre class="json-out" id="json-out">—</pre>
      </div>
    </section>
  </main>

  <aside class="preview" id="preview" aria-label="node preview" hidden>
    <div class="preview-head">
      <div class="panel-idx">PV</div>
      <div>
        <div class="preview-kicker">Node Preview</div>
        <div class="preview-title" id="preview-title">—</div>
      </div>
      <button class="preview-close" id="preview-close" aria-label="close preview">✕</button>
    </div>
    <div class="preview-status" id="preview-status" aria-live="polite" hidden></div>
    <div class="preview-body" id="preview-body"></div>
  </aside>
</div>
<script>
"use strict";

// --- trusted state ----------------------------------------------------------
// All server payloads pass through the parse* boundary below; renderers only
// ever see parsed, typed shapes.
const state = {
  active: "overview",
  stats: null,
  reloading: false,
  tree: { root: null, cache: new Map(), expanded: new Set(), truncate: 60 },
  flat: { truncate: 60, key: "id", asc: true, rows: [] },
  top: { by: "loss", n: 10 },
  node: { id: "" },
  preview: { id: null },
  json: { full: false, payload: null },
};
let nodeRequestSeq = 0; // stale node fetches must not paint over newer ones
let previewRequestSeq = 0; // stale preview fetches must not paint over newer ones
let previewOpener = null; // element to refocus when the preview closes (null = none)

// --- small DOM helpers ------------------------------------------------------
const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function truncateText(text, max) {
  if (max <= 0 || text.length <= max) return text;
  let cut = max;
  // Don't split a UTF-16 surrogate pair (hi 0xD800-0xDBFF followed by lo 0xDC00-0xDFFF) —
  // lone surrogates render as replacement characters.
  if (cut < text.length) {
    const hi = text.charCodeAt(cut - 1);
    const lo = text.charCodeAt(cut);
    if (hi >= 0xD800 && hi <= 0xDBFF && lo >= 0xDC00 && lo <= 0xDFFF) {
      cut -= 1;
    }
  }
  return text.slice(0, cut) + "…";
}

function fmtValue(value) {
  return value.toFixed(4);
}

function fmtFaith(value) {
  return value === null || value === undefined ? "unknown" : value + "%";
}

function faithClass(value) {
  if (value === null || value === undefined) return "faith-unknown";
  if (value >= 75) return "faith-high";
  if (value >= 50) return "faith-mid";
  return "faith-low";
}

// --- parse boundary: untrusted JSON in, trusted shapes out -------------------
function num(value, fallback) {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  return fallback !== undefined ? fallback : 0;
}

function parseStats(raw) {
  const s = raw || {};
  return {
    node_count: num(s.node_count),
    leaf_count: num(s.leaf_count),
    internal_count: num(s.internal_count),
    max_depth: num(s.max_depth),
    max_arity: num(s.max_arity),
    root_id: num(s.root_id),
    loss_baseline: num(s.loss_baseline),
    defaults_in_effect: !!s.defaults_in_effect,
    warnings: Array.isArray(s.warnings) ? s.warnings.filter((w) => typeof w === "string") : [],
  };
}

function parseNode(raw) {
  const n = raw || {};
  const intArr = (v) => (Array.isArray(v) ? v.map((x) => num(x, -1)) : []);
  const floatArr = (v) => (Array.isArray(v) ? v.map((x) => num(x)) : []);
  const faith = typeof n.faithfulness === "number" && Number.isFinite(n.faithfulness) ? n.faithfulness : null;
  return {
    id: num(n.id, -1),
    parent: typeof n.parent === "number" ? n.parent : null,
    depth: num(n.depth),
    type: n.type === "leaf" ? "leaf" : "internal",
    loss: num(n.loss),
    fidelity_norm: num(n.fidelity_norm),
    faithfulness: faith,
    subtree_depth: num(n.subtree_depth),
    arity: num(n.arity),
    text: typeof n.text === "string" ? n.text : "",
    embedding_dim: num(n.embedding_dim),
    child_ids: intArr(n.child_ids),
    fidelity: floatArr(n.fidelity),
    embedding_head: floatArr(n.embedding_head),
    own_embedding: floatArr(n.own_embedding),
  };
}

function parseRow(raw) {
  const r = raw || {};
  const faith = typeof r.faithfulness === "number" && Number.isFinite(r.faithfulness) ? r.faithfulness : null;
  return {
    id: num(r.id, -1),
    type: r.type === "leaf" ? "leaf" : "internal",
    loss: num(r.loss),
    fidelity_norm: num(r.fidelity_norm),
    faithfulness: faith,
    depth: num(r.depth),
    arity: num(r.arity),
    text: typeof r.text === "string" ? r.text : "",
  };
}

function parseChildren(raw) {
  return Array.isArray(raw.children) ? raw.children.map(parseNode) : [];
}

// --- fetch + fail-fast -------------------------------------------------------
async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch (err) {
    body = null;
  }
  if (!res.ok) {
    const message = body && typeof body.error === "string"
      ? body.error
      : "HTTP " + res.status + " " + res.statusText;
    throw new Error(message);
  }
  return body;
}

// --- per-panel status --------------------------------------------------------
function setPanelStatus(panelId, kind, text) {
  const line = $(panelId + "-status");
  if (!line) return;
  line.classList.remove("busy", "error");
  if (kind) line.classList.add(kind);
  line.hidden = !kind;
  line.textContent = kind ? text : "";
}

// Wraps one panel's fetch+render task: shows a loading line, surfaces failures
// inline as a red status line, and clears the line on success.
async function runPanel(panelId, task) {
  setPanelStatus(panelId, "busy", "loading…");
  try {
    await task();
    setPanelStatus(panelId, "", "");
  } catch (err) {
    setPanelStatus(panelId, "error", err instanceof Error ? err.message : String(err));
  }
}

function setLed(kind, text) {
  $("led").className = "led led-" + kind;
  $("status-text").textContent = text;
}

function showError(message) {
  const banner = $("error-banner");
  banner.textContent = message;
  banner.hidden = false;
  setLed("fault", "FAULT");
}

function clearError() {
  const banner = $("error-banner");
  banner.textContent = "";
  banner.hidden = true;
  setLed("ok", "READY");
}

// --- shared render pieces ----------------------------------------------------
function emptyTreePanel(note) {
  const wrap = el("div", "empty-state");
  wrap.appendChild(el("div", "empty-title", "Empty tree"));
  wrap.appendChild(el("div", "empty-note", note + " Populate the store, then press Reload."));
  return wrap;
}

function warningsPanel(list) {
  const wrap = el("div", "warnings");
  wrap.appendChild(el("div", "warnings-title", "Warnings · " + list.length));
  const ul = el("ul", "warnings-list");
  for (const warning of list) ul.appendChild(el("li", "", warning));
  wrap.appendChild(ul);
  return wrap;
}

function badge(text, kind) {
  return el("div", "badge " + kind, text);
}

function statCard(label, value, hero) {
  const card = el("div", "stat" + (hero ? " hero" : ""));
  card.appendChild(el("div", "stat-label", label));
  card.appendChild(el("div", "stat-value", String(value)));
  return card;
}

function chipBtn(id, prefix) {
  const btn = el("button", "chip-btn", (prefix || "") + id);
  btn.type = "button";
  btn.addEventListener("click", () => openNode(id));
  return btn;
}

// --- overview ----------------------------------------------------------------
async function loadOverview() {
  return runPanel("overview", async () => {
    const stats = parseStats(await api("/api/stats"));
    state.stats = stats;
    renderOverview(stats);
  });
}

function renderOverview(stats) {
  const body = $("overview-body");
  clear(body);
  $("overview-meta").textContent =
    stats.node_count + " nodes · " + stats.leaf_count + " leaves";

  if (stats.node_count === 0) {
    body.appendChild(emptyTreePanel("No tree in the store yet."));
    return;
  }

  const grid = el("div", "stat-grid");
  grid.appendChild(statCard("nodes", stats.node_count, true));
  grid.appendChild(statCard("leaves", stats.leaf_count));
  grid.appendChild(statCard("internal", stats.internal_count));
  grid.appendChild(statCard("max depth", stats.max_depth));
  grid.appendChild(statCard("max arity", stats.max_arity));
  grid.appendChild(statCard("root id", stats.root_id));
  grid.appendChild(statCard("loss baseline", fmtValue(stats.loss_baseline)));
  body.appendChild(grid);

  const badgeRow = el("div", "badge-row");
  badgeRow.appendChild(
    badge(
      stats.defaults_in_effect ? "defaults in effect" : "calibrated",
      stats.defaults_in_effect ? "warn" : "ok",
    ),
  );
  body.appendChild(badgeRow);

  const ratioCard = el("div", "ratio-card");
  ratioCard.appendChild(el("div", "card-label", "Leaf / Internal Split"));
  const bar = el("div", "ratio-bar");
  const leafSeg = el("div", "seg leaf");
  const internalSeg = el("div", "seg internal");
  const total = stats.leaf_count + stats.internal_count;
  leafSeg.style.width = total > 0 ? (100 * stats.leaf_count / total).toFixed(1) + "%" : "0%";
  internalSeg.style.width = total > 0 ? (100 * stats.internal_count / total).toFixed(1) + "%" : "0%";
  bar.appendChild(leafSeg);
  bar.appendChild(internalSeg);
  ratioCard.appendChild(bar);
  ratioCard.appendChild(el("div", "ratio-caption",
    stats.leaf_count + " leaves · " + stats.internal_count + " internal"));
  body.appendChild(ratioCard);

  if (stats.warnings.length > 0) body.appendChild(warningsPanel(stats.warnings));
}

// --- tree --------------------------------------------------------------------
async function loadTree() {
  return runPanel("tree", async () => {
    if (!state.stats) state.stats = parseStats(await api("/api/stats"));
    if (state.stats.node_count === 0) {
      clear($("tree-body"));
      $("tree-body").appendChild(emptyTreePanel("No tree in the store yet."));
      return;
    }
    if (!state.tree.root) {
      const rootBody = await api("/api/root");
      state.tree.root = parseNode(rootBody.node);
    }
    renderTree();
  });
}

function renderTree() {
  const body = $("tree-body");
  clear(body);
  $("tree-truncate-btn").textContent = state.tree.truncate === 0 ? "text: full" : "text: 60 chars";
  if (!state.tree.root) return;

  const walk = (node) => {
    body.appendChild(makeTreeRow(node));
    if (node.type === "internal" && state.tree.expanded.has(node.id)) {
      const children = state.tree.cache.get(node.id) || [];
      for (const child of children) walk(child);
    }
  };
  walk(state.tree.root);
}

function makeTreeRow(node) {
  const row = el("div", "tree-row");
  row.setAttribute("role", "button");
  row.tabIndex = 0;
  row.setAttribute("aria-label", node.type === "internal"
    ? "toggle children of node " + node.id
    : "preview node " + node.id);

  row.style.paddingLeft = (10 + node.depth * 18) + "px";

  if (node.type === "internal") {
    const twist = el("button", "twist", state.tree.expanded.has(node.id) ? "▾" : "▸");
    twist.type = "button";
    twist.setAttribute("aria-label", "toggle children of node " + node.id);
    twist.addEventListener("click", (ev) => {
      ev.stopPropagation();
      toggleNodeChildren(node.id);
    });
    row.appendChild(twist);
  } else {
    row.appendChild(el("span", "twist-spacer"));
  }

  row.appendChild(el("span", "tree-id", String(node.id)));
  row.appendChild(el("span", "glyph " + node.type, node.type === "internal" ? "◆" : "○"));
  row.appendChild(el("span", "arity-chip", "a" + node.arity));
  row.appendChild(el("span", "faith-chip " + faithClass(node.faithfulness), fmtFaith(node.faithfulness)));

  const text = el("span", "tree-text", truncateText(node.text, state.tree.truncate) || "—");
  if (state.tree.truncate === 0) text.classList.add("full");
  row.appendChild(text);

  const viewBtn = el("button", "row-view", "view");
  viewBtn.type = "button";
  viewBtn.setAttribute("aria-label", "preview node " + node.id);
  const previewRow = () => openPreview(node.id, viewBtn);
  viewBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    previewRow();
  });
  row.appendChild(viewBtn);

  const activateRow = () => {
    if (node.type === "internal") {
      toggleNodeChildren(node.id);
      return;
    }
    previewRow();
  };
  row.addEventListener("click", activateRow);
  row.addEventListener("keydown", (ev) => {
    if (ev.target !== row) return;
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      activateRow();
    }
  });
  return row;
}

async function toggleNodeChildren(id) {
  if (state.tree.expanded.has(id)) {
    state.tree.expanded.delete(id);
    renderTree();
    return;
  }
  state.tree.expanded.add(id);
  if (!state.tree.cache.has(id)) {
    try {
      const body = await api("/api/node/" + id + "/children");
      state.tree.cache.set(id, parseChildren(body));
    } catch (err) {
      state.tree.expanded.delete(id);
      setPanelStatus("tree", "error", err instanceof Error ? err.message : String(err));
      return;
    }
  }
  renderTree();
}

// --- node --------------------------------------------------------------------
function openNode(id) {
  state.node.id = String(id);
  showTab("node");
}

async function loadNodeOnDemand() {
  if (state.node.id === "") return;
  await inspectNode(state.node.id);
}

async function inspectNode(id) {
  const seq = ++nodeRequestSeq;
  return runPanel("node", async () => {
    const body = await api("/api/node/" + id);
    if (seq !== nodeRequestSeq) return;
    $("node-id-input").value = id;
    $("node-meta").textContent = "id " + id;
    renderNode(parseNode(body.node), null);
  });
}

async function loadFullEmbedding(id) {
  const seq = ++nodeRequestSeq;
  return runPanel("node", async () => {
    const body = await api("/api/node/" + id + "?full=1");
    if (seq !== nodeRequestSeq) return;
    const node = parseNode(body.node);
    $("node-meta").textContent = "id " + id + " · full embedding";
    renderNode(node, node.own_embedding);
  });
}

function renderNode(node, ownEmbedding) {
  const body = $("node-body");
  clear(body);

  const textCard = el("div", "node-card");
  textCard.appendChild(el("div", "card-label", "Text · Full"));
  const pre = el("pre", "node-text");
  pre.textContent = node.text || "(no text)";
  textCard.appendChild(pre);
  body.appendChild(textCard);

  const grid = el("div", "node-grid");
  grid.appendChild(makeSpecList(node, body));
  grid.appendChild(makeNodeVisuals(node, ownEmbedding));
  body.appendChild(grid);
}

function makeSpecList(node, body) {
  const card = el("div", "node-card");
  card.appendChild(el("div", "card-label", "Spec"));
  const addRow = (key, value) => {
    const row = el("div", "spec");
    row.appendChild(el("span", "spec-key", key));
    const cell = el("span", "spec-val");
    if (value instanceof Node) cell.appendChild(value);
    else cell.textContent = String(value);
    row.appendChild(cell);
    card.appendChild(row);
  };
  addRow("id", node.id);
  addRow("type", node.type);
  addRow("depth", node.depth);
  addRow("parent", node.parent === null ? "none" : chipBtn(node.parent, "→ "));
  addRow("loss", fmtValue(node.loss));
  addRow("fidelity_norm", fmtValue(node.fidelity_norm));
  {
    const faithText = fmtFaith(node.faithfulness);
    const span = el("span", "faith-chip " + faithClass(node.faithfulness), faithText);
    addRow("faithfulness", span);
  }
  addRow("subtree_depth", node.subtree_depth);
  addRow("arity", node.arity);
  addRow("embedding_dim", node.embedding_dim);
  if (node.child_ids.length === 0) {
    addRow("child_ids", "none");
  } else {
    const row = el("div", "spec");
    row.appendChild(el("span", "spec-key", "child_ids"));
    const cell = el("span", "spec-val spec-val-peek");
    const chips = el("span", "chip-wrap");
    for (const id of node.child_ids) chips.appendChild(chipBtn(id));
    cell.appendChild(chips);
    cell.appendChild(makeChildrenPeekButton(node, body));
    row.appendChild(cell);
    card.appendChild(row);
  }
  return card;
}

function makeChildrenPeekButton(node, body) {
  const btn = el("button", "peek-btn", "peek (" + node.child_ids.length + ")");
  btn.type = "button";
  btn.setAttribute("aria-label", "show full texts of the children of node " + node.id);
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", "children-peek");
  let panel = null;
  let loading = false;
  btn.addEventListener("click", async () => {
    if (loading) return;
    if (panel !== null) {
      if (panel.isConnected) body.removeChild(panel);
      panel = null;
      btn.classList.remove("open");
      btn.setAttribute("aria-expanded", "false");
      return;
    }
    const seq = nodeRequestSeq; // stale guard: repaint only while this node is current
    loading = true;
    panel = el("div", "node-card");
    panel.id = "children-peek";
    panel.appendChild(el("div", "card-label", "Children · Full texts"));
    const status = el("div", "panel-status busy", "loading children…");
    panel.appendChild(status);
    body.appendChild(panel);
    btn.classList.add("open");
    btn.setAttribute("aria-expanded", "true");
    try {
      const res = await api("/api/node/" + node.id + "/children");
      if (seq !== nodeRequestSeq || !panel.isConnected) return;
      status.remove();
      panel.appendChild(makeDataTable(parseChildren(res), false));
    } catch (err) {
      if (seq !== nodeRequestSeq || !panel.isConnected) return;
      status.classList.remove("busy");
      status.classList.add("error");
      status.textContent = err instanceof Error ? err.message : String(err);
    } finally {
      loading = false;
    }
  });
  return btn;
}

function makeNodeVisuals(node, ownEmbedding) {
  const wrap = el("div", "");

  const sparkCard = el("div", "node-card");
  sparkCard.appendChild(el("div", "card-label", "Fidelity Vector"));
  sparkCard.appendChild(sparkline(node.fidelity));
  sparkCard.appendChild(el("div", "card-caption",
    node.fidelity.length + " values · norm " + fmtValue(node.fidelity_norm)));
  wrap.appendChild(sparkCard);

  const headCard = el("div", "node-card");
  headCard.appendChild(el("div", "card-label", "Embedding Head · " + node.embedding_dim + "D"));
  headCard.appendChild(el("div", "num-strip",
    node.embedding_head.map(fmtValue).join(" ") || "—"));
  wrap.appendChild(headCard);

  const fullCard = el("div", "node-card");
  fullCard.appendChild(el("div", "card-label", "Own Embedding"));
  if (ownEmbedding && ownEmbedding.length > 0) {
    fullCard.appendChild(el("div", "num-strip long", ownEmbedding.map(fmtValue).join(" ")));
    fullCard.appendChild(el("div", "card-caption",
      ownEmbedding.length + " values loaded — large payload"));
  } else if (ownEmbedding && ownEmbedding.length === 0) {
    fullCard.appendChild(el("div", "card-caption", "no embedding stored for this node"));
  } else {
    const loadBtn = el("button", "btn", "Load Full Embedding");
    loadBtn.type = "button";
    loadBtn.addEventListener("click", () => loadFullEmbedding(node.id));
    fullCard.appendChild(loadBtn);
    fullCard.appendChild(el("div", "card-caption",
      "own_embedding may be large — fetched on demand via /api/node/<id>?full=1"));
  }
  wrap.appendChild(fullCard);
  return wrap;
}

function sparkline(values) {
  if (values.length === 0) return el("div", "card-caption", "no fidelity vector");
  const NS = "http://www.w3.org/2000/svg";
  const W = 320;
  const H = 64;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "sparkline");

  for (const fraction of [0.25, 0.5, 0.75]) {
    const grid = document.createElementNS(NS, "line");
    grid.setAttribute("x1", "0");
    grid.setAttribute("y1", String(fraction * H));
    grid.setAttribute("x2", String(W));
    grid.setAttribute("y2", String(fraction * H));
    grid.setAttribute("class", "spark-grid");
    svg.appendChild(grid);
  }

  if (values.length === 1) {
    const dot = document.createElementNS(NS, "circle");
    dot.setAttribute("cx", String(W / 2));
    dot.setAttribute("cy", String(H / 2));
    dot.setAttribute("r", "3");
    dot.setAttribute("class", "spark-dot");
    svg.appendChild(dot);
    return svg;
  }

  const min = Math.min.apply(null, values);
  const max = Math.max.apply(null, values);
  const span = max - min;
  const points = values.map((value, i) => {
    const x = (i / (values.length - 1)) * W;
    const y = span === 0 ? H / 2 : H - 4 - ((value - min) / span) * (H - 8);
    return x.toFixed(1) + "," + y.toFixed(1);
  }).join(" ");
  const poly = document.createElementNS(NS, "polyline");
  poly.setAttribute("points", points);
  poly.setAttribute("class", "spark-poly");
  svg.appendChild(poly);
  return svg;
}

// --- node preview -------------------------------------------------------------
function setPreviewStatus(kind, text) {
  const line = $("preview-status");
  line.classList.remove("busy", "error");
  if (kind) line.classList.add(kind);
  line.hidden = !kind;
  line.textContent = kind ? text : "";
}

function openPreview(id, opener) {
  state.preview.id = String(id);
  previewOpener = opener || null;
  $("preview").hidden = false;
  $("preview-title").textContent = "id " + state.preview.id;
  loadPreview();
}

function closePreview(restoreFocus) {
  if (state.preview.id === null && previewOpener === null) return;
  previewRequestSeq++;
  state.preview.id = null;
  const opener = previewOpener;
  previewOpener = null;
  $("preview").hidden = true;
  clear($("preview-body"));
  setPreviewStatus("", "");
  if (restoreFocus && opener !== null && opener.isConnected) opener.focus();
}

async function loadPreview() {
  const id = state.preview.id;
  if (id === null) return;
  const seq = ++previewRequestSeq;
  clear($("preview-body"));
  setPreviewStatus("busy", "loading…");
  try {
    const body = await api("/api/node/" + id);
    if (seq !== previewRequestSeq) return;
    renderPreviewNode(parseNode(body.node));
    setPreviewStatus("", "");
  } catch (err) {
    if (seq !== previewRequestSeq) return;
    setPreviewStatus("error", err instanceof Error ? err.message : String(err));
  }
}

function renderPreviewNode(node) {
  const body = $("preview-body");
  clear(body);

  const textCard = el("div", "node-card");
  textCard.appendChild(el("div", "card-label", "Text · Full"));
  const pre = el("pre", "preview-text");
  pre.textContent = node.text || "(no text)";
  textCard.appendChild(pre);
  body.appendChild(textCard);

  const specCard = el("div", "node-card");
  specCard.appendChild(el("div", "card-label", "Key Values"));
  const addRow = (key, value) => {
    const row = el("div", "preview-spec");
    row.appendChild(el("span", "spec-key", key));
    const cell = el("span", "spec-val");
    if (value instanceof Node) cell.appendChild(value);
    else cell.textContent = String(value);
    row.appendChild(cell);
    specCard.appendChild(row);
  };
  addRow("id", node.id);
  addRow("type", node.type);
  addRow("loss", fmtValue(node.loss));
  addRow("fidelity_norm", fmtValue(node.fidelity_norm));
  {
    const faithText = fmtFaith(node.faithfulness);
    const span = el("span", "faith-chip " + faithClass(node.faithfulness), faithText);
    addRow("faithfulness", span);
  }
  addRow("depth", node.depth);
  addRow("subtree depth", node.subtree_depth);
  addRow("arity", node.arity);
  addRow("parent", node.parent === null ? "none" : chipBtn(node.parent, "→ "));
  addRow("child ids", node.child_ids.length === 0 ? "none" : node.child_ids.map((id) => chipBtn(id)).reduce((acc, chip) => {
    acc.appendChild(chip);
    return acc;
  }, el("span", "")));
  addRow("embedding dim", node.embedding_dim);
  addRow("embedding head", node.embedding_head.map(fmtValue).join(" ") || "—");
  body.appendChild(specCard);

  const actions = el("div", "preview-actions");
  const openBtn = el("button", "btn btn-accent", "Open in Node view");
  openBtn.type = "button";
  openBtn.addEventListener("click", () => openNode(node.id));
  actions.appendChild(openBtn);
  body.appendChild(actions);
}

// --- flat --------------------------------------------------------------------
const FLAT_COLUMNS = [
  { key: "id", label: "id", cls: "c-id" },
  { key: "type", label: "type", cls: "c-type" },
  { key: "loss", label: "loss", cls: "c-num" },
  { key: "fidelity_norm", label: "fidelity", cls: "c-num" },
  { key: "faithfulness", label: "faith", cls: "c-faith" },
  { key: "depth", label: "depth", cls: "c-depth" },
  { key: "arity", label: "arity", cls: "c-arity" },
  { key: "text", label: "text", cls: "c-text" },
  { key: "view", label: "", cls: "c-view" },
];

async function loadFlat() {
  return runPanel("flat", async () => {
    const body = await api("/api/flat?truncate=" + state.flat.truncate);
    state.flat.rows = (body.rows || []).map(parseRow);
    renderFlat();
  });
}

function renderFlat() {
  const body = $("flat-body");
  clear(body);
  $("flat-truncate-btn").textContent = state.flat.truncate === 0 ? "text: full" : "text: 60 chars";
  if (state.flat.rows.length === 0) {
    body.appendChild(emptyTreePanel("The store has no nodes."));
    return;
  }
  const rows = sortRows(state.flat.rows.slice(), state.flat.key, state.flat.asc);
  body.appendChild(makeDataTable(rows, true));
}

function sortRows(rows, key, asc) {
  // Faithfulness sort asymmetry (intentional): CLI/host top faithfulness is always lowest-first
  // (most unfaithful top, unknown last); the Flat table allows asc/desc toggle (null last either way).
  rows.sort((a, b) => {
    const av = a[key];
    const bv = b[key];
    if (key === "faithfulness") {
      const aNull = av === null || av === undefined;
      const bNull = bv === null || bv === undefined;
      if (aNull !== bNull) return aNull ? 1 : -1;
      if (aNull) return a.id - b.id;
      const cmp = av - bv;
      if (cmp !== 0) return asc ? cmp : -cmp;
      return a.id - b.id;
    }
    const cmp = typeof av === "number" && typeof bv === "number"
      ? av - bv
      : String(av).localeCompare(String(bv));
    return asc ? cmp : -cmp;
  });
  return rows;
}

function makeDataTable(rows, sortable) {
  const table = el("table", "data-table");
  const thead = el("thead");
  const headRow = el("tr");
  for (const col of FLAT_COLUMNS) {
    const th = el("th", col.cls);
    if (sortable && col.key !== "view" && col.key !== "text" && col.key !== "type") {
      const arrow = state.flat.key === col.key ? (state.flat.asc ? " ▲" : " ▼") : "";
      const btn = el("button", "th-sort", col.label + arrow);
      btn.type = "button";
      btn.addEventListener("click", () => {
        if (state.flat.key === col.key) state.flat.asc = !state.flat.asc;
        else {
          state.flat.key = col.key;
          state.flat.asc = true;
        }
        renderFlat();
      });
      th.appendChild(btn);
    } else {
      th.textContent = col.label;
    }
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    tr.appendChild(el("td", "c-id", String(row.id)));
    tr.appendChild(el("td", "c-type", row.type));
    tr.appendChild(el("td", "c-num", fmtValue(row.loss)));
    tr.appendChild(el("td", "c-num", fmtValue(row.fidelity_norm)));
    const faithTd = el("td", "c-faith");
    const faithSpan = el("span", "faith-chip " + faithClass(row.faithfulness), fmtFaith(row.faithfulness));
    faithTd.appendChild(faithSpan);
    tr.appendChild(faithTd);
    tr.appendChild(el("td", "c-depth", String(row.depth)));
    tr.appendChild(el("td", "c-arity", String(row.arity)));
    tr.appendChild(el("td", "c-text", row.text || "—"));
    const viewTd = el("td", "c-view");
    const viewBtn = el("button", "row-view", "view");
    viewBtn.type = "button";
    viewBtn.setAttribute("aria-label", "preview node " + row.id);
    const previewRow = () => openPreview(row.id, viewBtn);
    viewBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      previewRow();
    });
    viewTd.appendChild(viewBtn);
    tr.appendChild(viewTd);
    tr.addEventListener("click", previewRow);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);

  const wrap = el("div", "table-wrap");
  wrap.appendChild(table);
  return wrap;
}

// --- top ---------------------------------------------------------------------
async function loadTop() {
  const bySelect = $("top-by");
  const nInput = $("top-n");
  const allowed = bySelect.value === "fidelity" ? "fidelity" : bySelect.value === "faithfulness" ? "faithfulness" : "loss";
  state.top.by = allowed;
  const parsed = parseInt(nInput.value, 10);
  if (!Number.isFinite(parsed) || parsed < 1) nInput.value = String(state.top.n);
  else state.top.n = parsed;
  return runPanel("top", async () => {
    const body = await api("/api/top?by=" + state.top.by + "&n=" + state.top.n);
    const rows = (body.rows || []).map(parseRow);
    renderTop(rows);
  });
}

function renderTop(rows) {
  const body = $("top-body");
  clear(body);
  $("top-meta").textContent = "top " + state.top.n + " by " + state.top.by;
  if (rows.length === 0) {
    body.appendChild(emptyTreePanel("The store has no nodes."));
    return;
  }
  body.appendChild(makeDataTable(rows, false));
}

// --- json --------------------------------------------------------------------
async function loadJson() {
  state.json.full = $("json-full").checked;
  return runPanel("json", async () => {
    const body = await api("/api/json?full=" + (state.json.full ? 1 : 0));
    state.json.payload = body;
    const meta = body.meta;
    $("json-meta").textContent = meta
      ? (num(meta.node_count) === 0
          ? "empty tree"
          : num(meta.node_count) + " nodes · " + num(meta.leaf_count) + " leaves")
      : "—";
    $("json-out").textContent = JSON.stringify(body, null, 2);
    $("json-copy-status").textContent = "";
  });
}

function updateSizeWarning() {
  const big = state.json.full && state.stats && state.stats.node_count > 1000;
  const warning = $("json-size-warning");
  warning.hidden = !big;
  warning.textContent = big
    ? "! Large payload — full vectors on a store of " + state.stats.node_count +
      " nodes can be several megabytes. Copying and rendering may take a moment."
    : "";
}

async function handleJsonFullChange() {
  state.json.full = $("json-full").checked;
  if (state.json.full && !state.stats) {
    try {
      state.stats = parseStats(await api("/api/stats"));
    } catch (err) {
      // stats stay unknown; the warning simply stays hidden
    }
  }
  updateSizeWarning();
  await loadJson();
}

async function copyJson() {
  const text = state.json.payload
    ? JSON.stringify(state.json.payload, null, 2)
    : $("json-out").textContent;
  const status = $("json-copy-status");
  try {
    await navigator.clipboard.writeText(text);
    status.textContent = "copied";
    return;
  } catch (err) {
    // clipboard API unavailable; fall back to execCommand below
  }
  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    document.body.appendChild(textarea);
    textarea.select();
    document.execCommand("copy");
    document.body.removeChild(textarea);
    status.textContent = "copied";
  } catch (err) {
    status.textContent = "copy failed";
  }
}

// --- tabs & reload -----------------------------------------------------------
const loaders = {
  overview: loadOverview,
  tree: loadTree,
  node: loadNodeOnDemand,
  flat: loadFlat,
  top: loadTop,
  json: loadJson,
};

function showTab(name) {
  closePreview();
  state.active = name;
  for (const tab of Object.keys(loaders)) {
    const on = tab === name;
    const btn = $("tab-" + tab);
    const panel = $("panel-" + tab);
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
    panel.hidden = !on;
  }
  loaders[name]();
}

async function reloadAll() {
  if (state.reloading) return;
  state.reloading = true;
  setLed("busy", "RELOADING");
  const btn = $("btn-reload");
  btn.disabled = true;
  try {
    const res = await fetch("/api/reload", { method: "POST" });
    let body = null;
    try {
      body = await res.json();
    } catch (err) {
      body = null;
    }
    if (!res.ok) {
      const message = body && typeof body.error === "string"
        ? body.error
        : "HTTP " + res.status;
      throw new Error(message);
    }
    clearError();
    await refreshEverything();
  } catch (err) {
    // keep old data; the store is still served as-is
    showError("reload failed: " + (err instanceof Error ? err.message : String(err)));
  } finally {
    state.reloading = false;
    btn.disabled = false;
    if ($("error-banner").hidden) setLed("ok", "READY");
  }
}

async function refreshEverything() {
  state.tree.root = null;
  state.tree.cache.clear();
  state.tree.expanded.clear();
  state.flat.rows = [];
  state.json.payload = null;
  $("json-copy-status").textContent = "";
  await loadOverview();
  if (state.active !== "overview") await loaders[state.active]();
}

// --- boot --------------------------------------------------------------------
function startClock() {
  const tick = () => {
    $("clock").textContent = new Date().toISOString().slice(11, 19) + " UTC";
  };
  tick();
  setInterval(tick, 1000);
}

function bindControls() {
  for (const btn of document.querySelectorAll(".tab")) {
    btn.addEventListener("click", () => showTab(btn.dataset.tab));
  }
  $("btn-reload").addEventListener("click", reloadAll);

  const fetchNodeFromInput = () => {
    const value = $("node-id-input").value.trim();
    if (value !== "") openNode(value);
  };
  $("node-id-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") fetchNodeFromInput();
  });
  $("node-fetch-btn").addEventListener("click", fetchNodeFromInput);

  $("flat-truncate-btn").addEventListener("click", () => {
    state.flat.truncate = state.flat.truncate === 0 ? 60 : 0;
    loadFlat();
  });

  $("tree-truncate-btn").addEventListener("click", () => {
    state.tree.truncate = state.tree.truncate === 0 ? 60 : 0;
    renderTree();
  });

  $("top-fetch").addEventListener("click", loadTop);
  $("top-by").addEventListener("change", loadTop);
  $("top-n").addEventListener("change", loadTop);

  $("json-fetch").addEventListener("click", loadJson);
  $("json-copy").addEventListener("click", copyJson);
  $("json-full").addEventListener("change", handleJsonFullChange);
  $("preview-close").addEventListener("click", () => closePreview(true));
  document.addEventListener("keydown", (ev) => {
    if (state.preview.id === null) return; // preview closed: Escape does nothing
    if (ev.key !== "Escape") return;
    closePreview(true);
  });
}

startClock();
bindControls();
showTab("overview");
</script>
</body>
</html>
)setr_web";

}  // namespace setr::inspect
