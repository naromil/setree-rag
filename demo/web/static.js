"use strict";
// The web demo has no server: requests to /api/ are answered from the files build.ts recorded.
const demoTrees = { 1: "1-below-the-parent", 2: "2-below-the-group", 3: "3-closest-child" };
const demoAsked = new URLSearchParams(location.search).get("tree");
const demoTree = Object.hasOwn(demoTrees, demoAsked) ? demoAsked : "3";
const demoFetch = window.fetch.bind(window);
const demoFiles = {};

function demoFile(suffix) {
  demoFiles[suffix] ??= demoFetch("data/" + demoTrees[demoTree] + suffix).then((res) => {
    if (!res.ok) throw new Error("the saved tree did not load (HTTP " + res.status + ")");
    return res.json();
  });
  return demoFiles[suffix];
}

async function demoAnswer(path) {
  const url = new URL(path, location.origin);
  if (url.pathname === "/api/top") {
    const all = (await demoFile(".json"))["/api/top?by=" + url.searchParams.get("by")];
    const n = Number(url.searchParams.get("n"));
    return all && n >= 1 ? { ...all, n, rows: all.rows.slice(0, n) } : undefined;
  }
  const full = url.pathname.startsWith("/api/node/") && url.searchParams.get("full") === "1";
  return (await demoFile(full ? ".vectors.json" : ".json"))[path];
}

window.fetch = async (path, options) => {
  if (typeof path !== "string" || !path.startsWith("/api/")) return demoFetch(path, options);
  const body = await demoAnswer(path);
  const node = /^\/api\/node\/([^/?]+)/.exec(path);
  const missing = { error: node ? "unknown node id " + node[1] : "not in the web demo" };
  return new Response(JSON.stringify(body ?? missing), {
    status: body === undefined ? 404 : 200,
    headers: { "content-type": "application/json" },
  });
};

// Called once the viewer has started: open the tree with its first level showing.
async function openDemo() {
  for (const link of document.querySelectorAll("#demo-trees a")) {
    if (link.getAttribute("href") === "?tree=" + demoTree) link.setAttribute("aria-current", "page");
  }
  showTab("tree");
  const { node } = (await demoFile(".json"))["/api/root"];
  await toggleNodeChildren(node.id);
}
