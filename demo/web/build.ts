// Writes the web demo: the viewer of `setr-server host` as plain files, for GitHub Pages.
//
//   bun demo/web/build.ts _site
//
// It starts the real host on each saved tree and records its answers, so the page shows exactly
// what the local viewer shows. static.js answers the page's requests from those records.
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { startHostServer } from "../../apps/server/src/host.ts";
import { loadInspection, type Inspection } from "../../apps/server/src/inspect.ts";
import { loadTree, openReadonly } from "../../apps/server/src/store.ts";

const repo = join(import.meta.dir, "..", "..");
const pub = join(repo, "apps", "server", "public");
const out = process.argv[2] ?? join(repo, "_site");
const trees = ["1-below-the-parent", "2-below-the-group", "3-closest-child"];

const noChat = {
    status: () => ({ enabled: false, configured: false, connected: false, tools: [] }),
    tools: async () => [],
    transcript: () => [],
    turn: async () => [],
    reset: () => {},
    stop: () => {},
    manualTool: async () => {
        throw new Error("no chat in the demo");
    },
    config: () => ({ configured: false as const }),
    saveConfig: async () => ({ ok: false, error: "no chat in the demo" }),
};

mkdirSync(join(out, "data"), { recursive: true });
for (const name of trees) {
    const db = openReadonly(join(repo, "demo", `${name}.db`));
    const inspection: Inspection = loadInspection(loadTree(db), undefined, true);
    db.close();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const host = startHostServer(inspection, { port: 0 }, () => inspection, pub, noChat as any);
    const get = async (path: string): Promise<unknown> => {
        const res = await fetch(new URL(path, host.url));
        if (!res.ok) throw new Error(`${name}: ${path} answered ${res.status}`);
        return res.json();
    };
    const answers: Record<string, unknown> = {};
    const vectors: Record<string, unknown> = {};
    for (const path of [
        "/api/stats",
        "/api/root",
        "/api/flat?truncate=0",
        "/api/flat?truncate=60",
        "/api/json?full=0",
    ]) {
        answers[path] = await get(path);
    }
    for (const by of ["loss", "fidelity", "faithfulness"]) {
        answers[`/api/top?by=${by}`] = await get(`/api/top?by=${by}&n=${inspection.nodeCount}`);
    }
    for (const { id, isLeaf } of inspection.nodes) {
        answers[`/api/node/${id}`] = await get(`/api/node/${id}`);
        if (!isLeaf) answers[`/api/node/${id}/children`] = await get(`/api/node/${id}/children`);
        vectors[`/api/node/${id}?full=1`] = await get(`/api/node/${id}?full=1`);
    }
    host.stop();
    writeFileSync(join(out, "data", `${name}.json`), JSON.stringify(answers));
    writeFileSync(join(out, "data", `${name}.vectors.json`), JSON.stringify(vectors));
}

const swap = (text: string, from: string, to: string): string => {
    if (text.split(from).length !== 2)
        throw new Error(`expected exactly one ${from} in index.html`);
    return text.replace(from, () => to);
};
let html = readFileSync(join(pub, "index.html"), "utf8");
html = swap(
    html,
    '<link rel="stylesheet" href="/styles.css">',
    '<link rel="stylesheet" href="styles.css">\n<link rel="stylesheet" href="static.css">',
);
html = swap(
    html,
    '<script src="/app.js"></script>',
    '<script src="static.js"></script>\n<script src="app.js"></script>\n<script>openDemo();</script>',
);
html = swap(
    html,
    "<title>SETR · Inspect</title>",
    '<title>SETree: three saved trees</title>\n<link rel="icon" href="data:,">',
);
html = swap(
    html,
    '<main class="main">',
    `<main class="main">\n${readFileSync(join(import.meta.dir, "intro.html"), "utf8")}`,
);
writeFileSync(join(out, "index.html"), html);
copyFileSync(join(pub, "app.js"), join(out, "app.js"));
copyFileSync(join(pub, "styles.css"), join(out, "styles.css"));
copyFileSync(join(import.meta.dir, "static.js"), join(out, "static.js"));
copyFileSync(join(import.meta.dir, "static.css"), join(out, "static.css"));
console.log(`wrote ${out}`);
