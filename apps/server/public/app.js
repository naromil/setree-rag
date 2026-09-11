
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
  chat: { configured: false, sending: false },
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
// Non-JSON (or empty) bodies are not an error here: callers treat a null body
// as "no payload" and build their own HTTP-status message instead.
async function readJsonBody(res) {
  try {
    return await res.json();
  } catch {
    return null;
  }
}
async function api(path, options) {
  const res = await fetch(path, options);
  const body = await readJsonBody(res);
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
  body.appendChild(grid);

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

// Measured cost of one node's full vectors in the JSON dump: ~18.8 KB (each
// of the two vectors is 384 doubles rendered at their shortest round-trip
// decimal length, plus separators and indentation). The server refuses
// ?full=1 above its node cap with 400, so the warning names the cap instead
// of guessing "several megabytes".
const FULL_VECTOR_BYTES_PER_NODE = 19200;
const FULL_VECTOR_NODE_CAP = 2000;

function updateSizeWarning() {
  const nodes = state.stats ? state.stats.node_count : 0;
  const big = state.json.full && nodes > 1000;
  const warning = $("json-size-warning");
  warning.hidden = !big;
  if (!big) {
    warning.textContent = "";
    return;
  }
  if (nodes > FULL_VECTOR_NODE_CAP) {
    warning.textContent = "! Full vectors are unavailable above " + FULL_VECTOR_NODE_CAP +
      " nodes (this store has " + nodes + ") — open a single node for its own vectors.";
    return;
  }
  const megabytes = Math.max(1, Math.round((nodes * FULL_VECTOR_BYTES_PER_NODE) / (1024 * 1024)));
  warning.textContent = "! Large payload — full vectors here are roughly " + megabytes +
    " MB of JSON. Copying and rendering may take a moment.";
}

async function handleJsonFullChange() {
  state.json.full = $("json-full").checked;
  if (state.json.full && !state.stats) {
    try {
      state.stats = parseStats(await api("/api/stats"));
    } catch {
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
  } catch {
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
  } catch {
    status.textContent = "copy failed";
  }
}

// --- chat --------------------------------------------------------------------
let chatLoaded = false; // first activation fetches status; later ones refresh the transcript
let chatConfig = null; // last GET /api/chat/config payload (null when unconfigured)

function parseChatStatus(raw) {
  const s = raw || {};
  return {
    enabled: s.enabled === true,
    configured: s.configured === true,
    connected: s.connected === true,
    tools: Array.isArray(s.tools)
      ? s.tools
        .filter((t) => t && typeof t.name === "string")
        .map((t) => ({
          name: t.name,
          description: typeof t.description === "string" ? t.description : "",
          inputSchema: t.inputSchema && typeof t.inputSchema === "object" ? t.inputSchema : {},
        }))
      : [],
  };
}

function parseChatEvent(raw) {
  const r = raw || {};
  const kinds = ["assistant", "tool_call", "tool_result", "manual_tool_result", "system", "error", "user"];
  return {
    kind: kinds.includes(r.kind) ? r.kind : "system",
    text: typeof r.text === "string" ? r.text : "",
  };
}

function appendChatLine(className, text) {
  const log = $("chat-log");
  const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  log.appendChild(el("div", className, text));
  if (nearBottom) log.scrollTop = log.scrollHeight;
}

function renderChatEvent(ev) {
  if (ev.kind === "assistant") appendChatLine("chat-msg chat-assistant", ev.text);
  else if (ev.kind === "tool_call" || ev.kind === "tool_result" || ev.kind === "manual_tool_result") {
    appendChatLine("chat-msg chat-tool", ev.text);
  } else if (ev.kind === "error") appendChatLine("chat-msg chat-error", ev.text);
  else if (ev.kind === "user") renderChatUser(ev.text);
  else appendChatLine("chat-msg chat-system", ev.text);
}

function renderChatUser(text) {
  appendChatLine("chat-msg chat-user", text);
}
function placeholder_for_type(type) {
  if (type === "boolean") return false;
  if (type === "number" || type === "integer") return 0;
  if (type === "array") return [];
  if (type === "object") return {};
  return "";
}

// Required plus optional JSON template from the served inputSchema (stays
// valid JSON for the Run path's JSON.parse; falls back to {} with no usable
// properties). Required keys come first in schema-required order, then the
// optional keys in schema-properties order: a default-declaring optional key
// uses its default, any other optional key gets a type placeholder so the
// full argument surface stays visible. Drop keys you don't want before Run —
// the server IGNORES unknown extras (the `additionalProperties: false` in a
// schema is documentation; the dispatch layer only checks declared types).
function build_args_template(inputSchema) {
  const schema = inputSchema && typeof inputSchema === "object" ? inputSchema : {};
  const props = schema.properties && typeof schema.properties === "object" && !Array.isArray(schema.properties)
    ? schema.properties
    : {};
  const required = Array.isArray(schema.required)
    ? schema.required.filter((k) => typeof k === "string" && Object.prototype.hasOwnProperty.call(props, k))
    : [];
  const required_set = new Set(required);
  const template = {};
  for (const key of required) {
    const prop = props[key];
    const type = prop && typeof prop === "object" && !Array.isArray(prop) ? prop.type : undefined;
    template[key] = placeholder_for_type(type);
  }
  for (const key of Object.keys(props)) {
    if (required_set.has(key)) continue;
    const prop = props[key];
    if (!prop || typeof prop !== "object" || Array.isArray(prop)) continue;
    const fallback = placeholder_for_type(prop.type);
    template[key] = Object.prototype.hasOwnProperty.call(prop, "default")
      ? json_default_or_fallback(prop.default, fallback)
      : fallback;
  }
  return JSON.stringify(template, null, 2);
}

// Verbatim copy of a schema default when it is a JSON value
// (string/number/boolean/array/object/null); otherwise the type placeholder.
function json_default_or_fallback(def, fallback) {
  if (def === undefined || typeof def === "function" || typeof def === "symbol") return fallback;
  if (typeof def === "number" && !Number.isFinite(def)) return fallback;
  let text;
  try {
    text = JSON.stringify(def);
  } catch {
    return fallback;
  }
  if (text === undefined) return fallback;
  return JSON.parse(text);
}

function fitChatToolArgs() {
  const args = $("chat-tool-args");
  args.style.height = "auto";
  args.style.height = args.scrollHeight + "px";
}

function fillChatToolArgs() {
  const select = $("chat-tool-select");
  const tool = state.chat.tools.find((t) => t.name === select.value);
  $("chat-tool-args").value = build_args_template(tool ? tool.inputSchema : {});
  fitChatToolArgs();
}

function fillChatToolSelect(tools) {
  const select = $("chat-tool-select");
  clear(select);
  for (const t of tools) {
    const opt = el("option");
    opt.value = t.name;
    opt.textContent = t.name;
    opt.title = t.description;
    select.appendChild(opt);
  }
  fillChatToolArgs();
}

function fillChatSettings(cfg) {
  const llm = (cfg && cfg.llm) || {};
  const mcp = (cfg && cfg.mcp) || {};
  const text = (v, fallback) => (typeof v === "string" ? v : fallback);
  const numeric = (v, fallback) => (typeof v === "number" && Number.isFinite(v) ? String(v) : fallback);
  $("chat-cfg-base-url").value = text(llm.baseUrl, "");
  $("chat-cfg-model").value = text(llm.model, "");
  $("chat-cfg-api-key").value = text(llm.apiKey, "");
  $("chat-cfg-temperature").value = numeric(llm.temperature, "0");
  $("chat-cfg-max-tokens").value = numeric(llm.maxTokens, "2048");
  $("chat-cfg-context-window").value = numeric(llm.contextWindow, "32768");
  $("chat-cfg-timeout-s").value = numeric(llm.timeoutS, "600");
  $("chat-cfg-system-prompt").value = text(llm.systemPrompt, "");
  $("chat-cfg-mcp-model").value = text(mcp.model, "");
  $("chat-cfg-mcp-vocab").value = text(mcp.vocab, "");
  $("chat-cfg-mcp-llm-base-url").value = text(mcp.llmBaseUrl, "");
  $("chat-cfg-mcp-llm-model").value = text(mcp.llmModel, "");
  $("chat-cfg-mcp-llm-timeout-s").value = numeric(mcp.llmTimeoutS, "");
  $("chat-cfg-mcp-beta").value = numeric(mcp.beta, "");
  $("chat-cfg-mcp-tau").value = numeric(mcp.tau, "");
  $("chat-cfg-mcp-default-budget").value = numeric(mcp.defaultBudget, "");
  $("chat-cfg-mcp-max-concurrency").value = numeric(mcp.maxConcurrency, "");
  $("chat-cfg-mcp-context-window").value = numeric(mcp.contextWindow, "");
  $("chat-config-error").textContent = "";
}

function showChatSettingsMode() {
  $("chat-meta").textContent = "not configured";
  $("chat-composer").hidden = true;
  $("chat-toolrow").hidden = true;
  $("chat-log").hidden = true;
  fillChatSettings(null);
  $("chat-config-hint").hidden = false;
  $("chat-config-hint").textContent = "chat is not configured — set the chat endpoint, then Save";
  $("chat-settings").hidden = false;
}

async function refreshChatTranscript() {
  const body = await api("/api/chat/transcript");
  const events = body && Array.isArray(body.events) ? body.events : [];
  clear($("chat-log"));
  for (const raw of events) renderChatEvent(parseChatEvent(raw));
}

async function fetchChatIntoView() {
  const status = parseChatStatus(await api("/api/chat/status"));
  state.chat.configured = status.configured;
  state.chat.tools = status.tools;
  if (!status.configured) {
    showChatSettingsMode();
    return;
  }
  try {
    const body = await api("/api/chat/config");
    chatConfig = body && body.config ? body.config : null;
  } catch {
    chatConfig = null;
  }
  fillChatToolSelect(status.tools);
  $("chat-meta").textContent = status.tools.length + " tools · " + (status.connected ? "connected" : "idle");
  $("chat-composer").hidden = false;
  $("chat-toolrow").hidden = false;
  $("chat-log").hidden = false;
  $("chat-settings").hidden = true;
  await refreshChatTranscript();
}

async function loadChat() {
  if (chatLoaded) {
    if (!state.chat.configured) return;
    await runPanel("chat", refreshChatTranscript);
    return;
  }
  chatLoaded = true;
  await runPanel("chat", fetchChatIntoView);
}

async function sendChat() {
  if (state.chat.sending) return;
  const input = $("chat-input");
  const text = input.value.trim();
  if (text === "") return;
  renderChatUser(text);
  input.value = "";
  state.chat.sending = true;
  $("chat-stop").disabled = false;
  setPanelStatus("chat", "busy", "thinking…");
  try {
    const body = await api("/api/chat/turn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const events = body && Array.isArray(body.events) ? body.events : [];
    for (const raw of events) renderChatEvent(parseChatEvent(raw));
  } catch (err) {
    renderChatEvent({ kind: "error", text: err instanceof Error ? err.message : String(err) });
  } finally {
    state.chat.sending = false;
    $("chat-stop").disabled = true;
    setPanelStatus("chat", "", "");
  }
}

async function stopChat() {
  await runPanel("chat", async () => {
    await api("/api/chat/stop", { method: "POST" });
    await refreshChatTranscript();
  });
}

async function resetChat() {
  await runPanel("chat", async () => {
    await api("/api/chat/reset", { method: "POST" });
    clear($("chat-log"));
  });
}

async function runChatTool() {
  const name = $("chat-tool-select").value;
  let args;
  try {
    args = JSON.parse($("chat-tool-args").value);
  } catch (err) {
    renderChatEvent({ kind: "error", text: "invalid JSON arguments: " + (err instanceof Error ? err.message : String(err)) });
    return;
  }
  try {
    const body = await api("/api/chat/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, arguments: args }),
    });
    renderChatEvent(parseChatEvent(body && body.event ? body.event : {}));
  } catch (err) {
    renderChatEvent({ kind: "error", text: err instanceof Error ? err.message : String(err) });
  }
}

function openChatSettings() {
  fillChatSettings(chatConfig);
  if (state.chat.configured) {
    $("chat-config-hint").hidden = true;
  } else {
    $("chat-config-hint").hidden = false;
    $("chat-config-hint").textContent = "chat is not configured — set the chat endpoint, then Save";
  }
  $("chat-settings").hidden = false;
}

async function saveChatSettings() {
  const errLine = $("chat-config-error");
  const readNumber = (id) => {
    const raw = $(id).value;
    if (raw.trim() === "" || Number.isNaN(Number(raw))) {
      errLine.textContent = id + " must be a number";
      return null;
    }
    return Number(raw);
  };
  // Engine numeric fields are OPTIONAL: a blank field is omitted (the CLI
  // flags / engine defaults win); a non-numeric value is an error. null means
  // error (abort), undefined means omit.
  const readOptionalNumber = (id) => {
    const raw = $(id).value;
    if (raw.trim() === "") return undefined;
    const value = Number(raw);
    if (!Number.isFinite(value)) {
      errLine.textContent = id + " must be a number";
      return null;
    }
    return value;
  };
  const temperature = readNumber("chat-cfg-temperature");
  if (temperature === null) return;
  const maxTokens = readNumber("chat-cfg-max-tokens");
  if (maxTokens === null) return;
  const contextWindow = readNumber("chat-cfg-context-window");
  if (contextWindow === null) return;
  const timeoutS = readNumber("chat-cfg-timeout-s");
  if (timeoutS === null) return;
  const apiKeyInput = $("chat-cfg-api-key").value;
  const mcp = {};
  const engineStrings = [
    ["model", "chat-cfg-mcp-model"],
    ["vocab", "chat-cfg-mcp-vocab"],
    ["llmBaseUrl", "chat-cfg-mcp-llm-base-url"],
    ["llmModel", "chat-cfg-mcp-llm-model"],
  ];
  for (const [key, id] of engineStrings) {
    const value = $(id).value;
    if (value !== "") mcp[key] = value;
  }
  const engineNumbers = [
    ["llmTimeoutS", "chat-cfg-mcp-llm-timeout-s"],
    ["beta", "chat-cfg-mcp-beta"],
    ["tau", "chat-cfg-mcp-tau"],
    ["defaultBudget", "chat-cfg-mcp-default-budget"],
    ["maxConcurrency", "chat-cfg-mcp-max-concurrency"],
    ["contextWindow", "chat-cfg-mcp-context-window"],
  ];
  for (const [key, id] of engineNumbers) {
    const value = readOptionalNumber(id);
    if (value === null) return;
    if (value !== undefined) mcp[key] = value;
  }
  const config = {
    llm: {
      baseUrl: $("chat-cfg-base-url").value,
      model: $("chat-cfg-model").value,
      apiKey: apiKeyInput === "" ? "" : apiKeyInput,
      temperature,
      maxTokens,
      contextWindow,
      timeoutS,
      systemPrompt: $("chat-cfg-system-prompt").value,
    },
    mcp,
  };
  let body;
  try {
    body = await api("/api/chat/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    });
  } catch (err) {
    errLine.textContent = err instanceof Error ? err.message : String(err);
    return;
  }
  if (body && body.ok === false) {
    errLine.textContent = typeof body.error === "string" ? body.error : "save failed";
    return;
  }
  errLine.textContent = "";
  $("chat-settings").hidden = true;
  await runPanel("chat", fetchChatIntoView);
  renderChatEvent({ kind: "system", text: "chat reconfigured" });
}

// --- tabs & reload -----------------------------------------------------------
const loaders = {
  overview: loadOverview,
  tree: loadTree,
  node: loadNodeOnDemand,
  flat: loadFlat,
  top: loadTop,
  json: loadJson,
  chat: loadChat,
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
    const body = await readJsonBody(res);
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
  chatLoaded = false;
  clear($("chat-log"));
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
  $("chat-send").addEventListener("click", sendChat);
  $("chat-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      sendChat();
    }
  });
  $("chat-stop").addEventListener("click", stopChat);
  $("chat-reset").addEventListener("click", resetChat);
  $("chat-tool-run").addEventListener("click", runChatTool);
  $("chat-tool-select").addEventListener("change", fillChatToolArgs);
  $("chat-tool-args").addEventListener("input", fitChatToolArgs);
  $("chat-settings-btn").addEventListener("click", openChatSettings);
  $("chat-config-save").addEventListener("click", saveChatSettings);
  $("chat-config-cancel").addEventListener("click", () => {
    if (state.chat.configured) $("chat-settings").hidden = true;
  });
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
