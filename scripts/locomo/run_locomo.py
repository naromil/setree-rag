#!/usr/bin/env python3
"""Run the LoCoMo QA benchmark against the setr MCP server (route-1 harness).

Builds one setr tree per LoCoMo conversation (turn texts as assertions) via
the MCP server's build tool, then measures retrieval (setr_retrieve) per token
budget and — with --gen — answer generation against an OpenAI-compatible
chat/completions endpoint, scored with the official LoCoMo metrics.

Setup (one time):
    scripts/locomo/fetch_locomo.sh          # downloads locomo10.json
    scripts/locomo/convert.py               # materializes per-conversation inputs
    cmake --build build-release --target setr_engine
                                            # builds the embedded engine lib
                                            # build-release/apps/server/native/
                                            # libsetr-engine.so

The harness speaks newline-delimited JSON-RPC over stdio with the merged
app's `mcp` role (bun apps/server/src/index.ts --db <path> mcp), which embeds
the C++ engine via bun:ffi. The engine lib resolves from the repo's build
trees: build-release/ first, then build/. Debug-tree libs are ASan-instrumented
and unsupported under bun even with LD_PRELOAD (see apps/server/README.md);
the Release lib loads clean. SETR_ENGINE_LIB overrides the paths.

Run (retrieval only):
    scripts/locomo/run_locomo.py --llm-base-url https://... --llm-model M

Run (retrieval + answer generation):
    scripts/locomo/run_locomo.py --llm-base-url ... --llm-model M --gen

Metrics (ports of the official task_eval/evaluation.py + evaluate_qa.py):

  Retrieval, per budget (the setr surface returns budget-bounded context, not
  a ranked top-k list, so the official top-k R@K is approximated as follows):
    hit@budget      — fraction of evidence-bearing QAs whose gold turn
                      (evidence dia_id) is among the retrieved turns
    evidence recall — official RAG recall: per-QA |evidence ∩ retrieved| /
                      |evidence|, averaged (QAs without evidence count 1,
                      exactly like the official code)
    answer recall   — official has_answer(): the gold answer's token sequence
                      appears in the retrieved context (bonus metric)

  Generation (--gen, context retrieved at --gen-budget):
    F1 / EM         — official normalize_answer + Porter-stemmed F1; category 1
                      (multi-hop) uses the official multi-answer f1() that
                      splits on commas; category 3 answers are truncated at
                      the first ';'. EM is a bonus (the official pipeline
                      reports F1 only).
    refusal         — category 5 (adversarial): official binary rule — 1 when
                      the prediction contains "no information available" or
                      "not mentioned", else 0. Those questions have no gold
                      `answer` (only the `adversarial_answer` distractor), so
                      F1/EM are not computed for them.

  Category integers are the DATASET encoding: 1=multi-hop, 2=single-hop,
  3=temporal, 4=open-domain, 5=adversarial (see convert.py's docstring).

The generation prompts are the official ones from task_eval/gpt_utils.py
(QA_PROMPT / QA_PROMPT_CAT_5), with the [setr_id=...] tags stripped from the
retrieved context.

Outputs (--out, default bench-out/locomo/<run-id>):
    <conv_id>.json   per-QA detail rows (retrieval + generation scores)
    summary.json     per-conversation and overall aggregates
    server.log       the MCP server's stderr (diagnostics)

Usage:
    run_locomo.py [--server apps/server/src/index.ts]
                  [--db PATH] [--llm-base-url URL] [--llm-model NAME]
                  [--max-concurrency N] [--context-window N] [--conv ID ...]
                  [--budgets CSV] [--gen] [--gen-budget N] [--max-qa N]
                  [--build-timeout S] [--rpc-timeout S] [--out DIR]
                  [--self-test]
"""

import argparse
import json
import os
import re
import select
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import regex as _regex
    _ALPHA_NUM = r"\p{L}\p{N}\p{M}+"
    _NON_WS = r"[^\p{Z}\p{C}]"
except ImportError:  # pragma: no cover - regex is installed on the dev box
    _regex = None
    _ALPHA_NUM = r"[\w]+"
    _NON_WS = r"[^\s]+"

try:
    from nltk.stem import PorterStemmer
    _stem = PorterStemmer().stem
except ImportError:
    from porter import stem as _stem

REPO_ROOT = Path(__file__).resolve().parents[2]
# The merged app's TS entry — spawned via `bun ... mcp` (the stdio MCP role
# with the embedded engine). Override with --server for a different entry.
DEFAULT_SERVER = REPO_ROOT / "apps/server/src/index.ts"
DEFAULT_CONVERTED = REPO_ROOT / "corpus/locomo/converted"
DEFAULT_OUT_ROOT = REPO_ROOT / "bench-out/locomo"

CATEGORY_NAMES = {1: "multi-hop", 2: "single-hop", 3: "temporal",
                  4: "open-domain", 5: "adversarial"}
TOOL_NAMES = {"retrieve", "trigger_maintain", "insert", "build", "stats",
              "reset", "setr_switch"}

QA_PROMPT = ("Based on the above context, write an answer in the form of a "
             "short phrase for the following question. Answer with exact words "
             "from the context whenever possible.\n\nQuestion: {} Short answer:")
QA_PROMPT_CAT_5 = ("Based on the above context, answer the following "
                   "question.\n\nQuestion: {} Short answer:")

CONTEXT_LINE_RE = re.compile(r"^\[setr_id=\d+, faithfulness[^\]]*\]\s?(.*)$", re.S)
STATS_RE = re.compile(r"^stats: nodes=(\d+) leaves=(\d+)")
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Official metric ports (task_eval/evaluation.py)
# ---------------------------------------------------------------------------

def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _tokenize(text: str, uncased: bool = False) -> list[str]:
    if _regex is not None:
        pattern = _regex.compile(f"({_ALPHA_NUM})|({_NON_WS})",
                                 _regex.IGNORECASE | _regex.UNICODE | _regex.MULTILINE)
        tokens = [m.group() for m in pattern.finditer(text)]
    else:  # pragma: no cover - fallback approximates \p{L}\p{N}\p{M}
        pattern = re.compile(f"({_ALPHA_NUM})|({_NON_WS})",
                             re.IGNORECASE | re.UNICODE | re.MULTILINE)
        tokens = [m.group() for m in pattern.finditer(text)]
    return [t.lower() for t in tokens] if uncased else tokens


def has_answer(answer: str, text: str) -> bool:
    """Official has_answer(): the gold answer's token sequence (NFD, cased
    tokenization with uncased comparison) appears inside text."""
    text_tokens = _tokenize(unicodedata.normalize("NFD", text), uncased=True)
    ans_tokens = _tokenize(unicodedata.normalize("NFD", answer), uncased=True)
    if not ans_tokens:
        return False
    for i in range(len(text_tokens) - len(ans_tokens) + 1):
        if ans_tokens == text_tokens[i:i + len(ans_tokens)]:
            return True
    return False


def normalize_answer(s: str) -> str:
    """Official normalize_answer(): NFD, drop commas, lowercase, drop
    punctuation, drop a/an/the/and, collapse whitespace."""
    # Official order: lower FIRST, then articles — the article regex is
    # case-sensitive, so lowering before it matters ("The" must be dropped).
    s = unicodedata.normalize("NFD", s)
    s = s.replace(",", "")
    s = s.lower()
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    s = "".join(ch for ch in s if ch not in "!\"#$%&'()*+-./:;<=>?@[\\]^_`{|}~")
    return _normalize_ws(s)


def f1_score(prediction: str, ground_truth: str) -> float:
    """Official f1_score(): Porter-stemmed token overlap F1."""
    pred_tokens = [_stem(w) for w in normalize_answer(prediction).split()]
    gt_tokens = [_stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2.0 * precision * recall / (precision + recall)


def f1_multi(prediction: str, ground_truth: str) -> float:
    """Official f1(): split both sides on commas, mean over ground-truth parts
    of the best F1 over prediction parts."""
    predictions = [p.strip() for p in prediction.split(",") if p.strip()]
    ground_truths = [g.strip() for g in ground_truth.split(",") if g.strip()]
    if not predictions or not ground_truths:
        return 0.0
    values = []
    for gt in ground_truths:
        values.append(max(f1_score(p, gt) for p in predictions))
    return sum(values) / len(values)


def exact_match(prediction: str, ground_truth: str) -> float:
    """Official exact_match_score(): set equality of normalized tokens."""
    return 1.0 if set(normalize_answer(prediction).split()) == \
        set(normalize_answer(ground_truth).split()) else 0.0


def score_generation(qa: dict, prediction: str) -> dict:
    """Official per-category QA scoring (eval_question_answering)."""
    cat = qa["category"]
    if cat == 5:
        refused = ("no information available" in prediction.lower() or
                   "not mentioned" in prediction.lower())
        return {"score": 1.0 if refused else 0.0, "f1": None, "em": None,
                "refused": refused}
    answer = qa["answer"]
    if answer is None:
        return {"score": None, "f1": None, "em": None, "refused": None}
    answer = str(answer)
    if cat == 3:  # official: temporal answers truncated at the first ';'
        answer = answer.split(";")[0].strip()
    f1 = f1_multi(prediction, answer) if cat == 1 else f1_score(prediction, answer)
    return {"score": f1, "f1": f1, "em": exact_match(prediction, answer),
            "refused": None}


# ---------------------------------------------------------------------------
# MCP stdio client
# ---------------------------------------------------------------------------

class McpError(Exception):
    pass


class SetrServer:
    def __init__(self, args, db_path: Path, out_dir: Path):
        # The merged app's stdio MCP role: bun apps/server/src/index.ts mcp.
        # All flags below are the role's engine options (same grammar as the
        # deleted binary's); the engine lib path resolves from the repo build
        # trees (build-release/ then build/) unless SETR_ENGINE_LIB is set.
        cmd = ["bun", str(args.server), "mcp", "--db", str(db_path)]
        if args.llm_base_url:
            cmd += ["--llm-base-url", args.llm_base_url]
        if args.llm_model:
            cmd += ["--llm-model", args.llm_model]
        if args.llm_api_key:
            cmd += ["--llm-api-key", args.llm_api_key]
        cmd += ["--max-concurrency", str(args.max_concurrency)]
        if args.llm_timeout:
            cmd += ["--llm-timeout", str(args.llm_timeout)]
        if args.context_window:
            cmd += ["--context-window", str(args.context_window)]
        self.log_path = out_dir / "server.log"
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, encoding="utf-8", bufsize=1,
            cwd=str(REPO_ROOT))
        self._id = 0
        self.rpc_timeout = args.rpc_timeout
        self._log_offset = 0

    def new_worker_errors(self):
        """Return worker '... failed' lines from the server log since the last
        call — lets the runner abort fast when a mutation fails asynchronously
        in the worker (the log is its only failure surface)."""
        self.log.flush()
        with open(self.log_path, "r", encoding="utf-8") as handle:
            handle.seek(self._log_offset)
            lines = handle.readlines()
            self._log_offset = handle.tell()
        return [line.strip() for line in lines if " failed" in line]

    def _read_line(self):
        ready, _, _ = select.select([self.proc.stdout], [], [], self.rpc_timeout)
        if not ready:
            raise McpError(f"no response from server within {self.rpc_timeout}s")
        line = self.proc.stdout.readline()
        if not line:
            raise McpError("server closed its stdout (see server.log)")
        return line

    def rpc(self, method, params=None):
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        response = json.loads(self._read_line())
        if "error" in response:
            error = response["error"]
            raise McpError(f"{method}: JSON-RPC error {error.get('code')}: "
                           f"{error.get('message')}")
        return response["result"]

    def notify(self, method, params=None):
        """Send an id-less notification; the server never answers these."""
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def initialize(self):
        result = self.rpc("initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "setr-locomo-runner", "version": "0.1"},
        })
        self.notify("notifications/initialized")
        listed = self.rpc("tools/list")
        names = {t["name"] for t in listed.get("tools", [])}
        missing = TOOL_NAMES - names
        if missing:
            raise McpError(f"server missing tools: {sorted(missing)}")
        return result

    def tool(self, name, arguments=None):
        result = self.rpc("tools/call", {"name": name,
                                         "arguments": arguments or {}})
        content = result.get("content", [])
        text = content[0]["text"] if content else ""
        if result.get("isError"):
            raise McpError(f"{name}: {text}")
        return text

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


# ---------------------------------------------------------------------------
# Context parsing and turn mapping
# ---------------------------------------------------------------------------

def parse_context(text: str) -> tuple[list[str], str]:
    """Split assemble_context output into (assertion-text lines, full text).
    Lines carry a '[setr_id=N, faithfulness=XX%] ' prefix and depth indentation;
    the prefix is stripped. Internal-node (summary) texts that span multiple
    lines simply never match an assertion and are dropped from the turn map."""
    texts = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = CONTEXT_LINE_RE.match(line)
        if match:
            texts.append(_normalize_ws(match.group(1)))
    return texts, text


class Conversation:
    def __init__(self, conv_id: str, converted: Path):
        self.conv_id = conv_id
        self.dir = converted / conv_id
        self.assertions = json.loads(
            (self.dir / "assertions.json").read_text(encoding="utf-8"))
        self.turns = json.loads(
            (self.dir / "turns.json").read_text(encoding="utf-8"))
        self.qas = json.loads((self.dir / "qa.json").read_text(encoding="utf-8"))
        self.turns_by_assertion: dict[str, set[str]] = {}
        for turn in self.turns:
            for index in turn["assertion_indices"]:
                self.turns_by_assertion.setdefault(
                    self.assertions[index], set()).add(turn["dia_id"])

    def turn_ids(self, assertion_texts: list[str]) -> set[str]:
        found = set()
        for text in assertion_texts:
            found |= self.turns_by_assertion.get(text, set())
        return found


# ---------------------------------------------------------------------------
# LLM answer generation
# ---------------------------------------------------------------------------

def llm_complete(base_url: str, model: str | None, api_key: str | None,
                 prompt: str, timeout_s: int) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {"messages": [{"role": "user", "content": prompt}],
               "temperature": 0}
    if model:
        payload["model"] = model
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "User-Agent": "curl/8.5.0",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        data = json.loads(response.read().decode("utf-8"))
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise McpError(f"LLM response missing content: {str(data)[:200]}") from exc


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_retrieval(rows: list[dict], budget: int) -> dict:
    entries = [r["retrieval"][str(budget)] for r in rows]
    evidence_rows = [e for e in entries if e["n_evidence"] > 0]
    answer_rows = [e for e in entries if e["ans_recall"] is not None]
    return {
        "qas": len(entries),
        "n_evidence": len(evidence_rows),
        "hit": mean([e["hit"] for e in evidence_rows]) if evidence_rows else None,
        "evidence_recall": mean([e["ev_recall"] for e in entries]),
        "answer_recall": mean([e["ans_recall"] for e in answer_rows])
        if answer_rows else None,
        "avg_retrieved_turns": mean([e["n_retrieved"] for e in entries]),
        "avg_matched_turns": mean([e["n_matched"] for e in entries]),
    }


def aggregate_by_category(rows: list[dict], budget: int) -> dict:
    out = {}
    for row in rows:
        entry = row["retrieval"][str(budget)]
        cat = row["qa"]["category"]
        bucket = out.setdefault(cat, {"n": 0, "hits": 0, "ev_recall": [],
                                      "ans_recall": []})
        bucket["n"] += 1
        if entry["n_evidence"] > 0:
            bucket["hits"] += entry["hit"]
        bucket["ev_recall"].append(entry["ev_recall"])
        if entry["ans_recall"] is not None:
            bucket["ans_recall"].append(entry["ans_recall"])
    return {c: {"n": b["n"], "hit": (b["hits"] / b["n"] if b["n"] else None),
                "evidence_recall": mean(b["ev_recall"]),
                "answer_recall": mean(b["ans_recall"]) if b["ans_recall"] else None}
            for c, b in out.items()}


def aggregate_generation(rows: list[dict]) -> dict:
    scored = [r["gen"] for r in rows if r.get("gen") and r["gen"].get("f1") is not None]
    refused = [r["gen"] for r in rows if r.get("gen") and r["gen"].get("refused") is not None]
    by_cat = {}
    for row in rows:
        gen = row.get("gen")
        if not gen or gen["f1"] is None:
            continue
        cat = row["qa"]["category"]
        by_cat.setdefault(cat, []).append(gen)
    return {
        "qas": sum(1 for r in rows if r.get("gen") is not None),
        "f1_mean": mean([g["f1"] for g in scored]) if scored else None,
        "em_mean": mean([g["em"] for g in scored if g["em"] is not None])
        if any(g["em"] is not None for g in scored) else None,
        "refusal_rate": mean([g["score"] for g in refused]) if refused else None,
        "by_category": {c: {"n": len(gs),
                            "f1_mean": mean([g["f1"] for g in gs]),
                            "em_mean": mean([g["em"] for g in gs
                                             if g["em"] is not None])}
                        for c, gs in sorted(by_cat.items())},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def self_test() -> bool:
    ok = True
    from porter import self_test as porter_self_test
    ok = porter_self_test() and ok
    checks = [
        (normalize_answer("Hello, World!") == "hello world", "normalize_answer"),
        (normalize_answer("The cat and the dog.") == "cat dog", "articles"),
        (f1_score("cats", "cat") == 1.0, "f1 stemmed overlap"),
        (f1_score("totally different", "cat") == 0.0, "f1 no overlap"),
        (f1_multi("a, b", "a; b") > 0.99, "f1_multi"),
        (has_answer("7 May 2023", "On 7 May 2023 Caroline went."), "has_answer"),
        (not has_answer("no such phrase", "On 7 May 2023 Caroline went."),
         "has_answer negative"),
        (score_generation({"category": 5, "answer": None},
                          "I'm sorry, but there is no information available")
         ["score"] == 1.0, "adversarial refusal"),
        (score_generation({"category": 5, "answer": None}, "self-care")
         ["score"] == 0.0, "adversarial non-refusal"),
        (abs(score_generation({"category": 2, "answer": "Paris"},
                              "She went to Paris")["f1"] - 0.4) < 1e-9,
         "f1 partial overlap"),
        (score_generation({"category": 2, "answer": "Paris"},
                          "Paris")["f1"] == 1.0, "f1 exact"),
    ]
    for passed, name in checks:
        if not passed:
            print(f"self-test FAIL: {name}")
            ok = False
    return ok


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--db", type=Path, default=None,
                        help="SQLite db for the server (default: <out>/setr.db)")
    parser.add_argument("--llm-base-url", default=os.environ.get("SETR_LLM_BASE_URL", ""),
                        help="OpenAI-compatible base URL (default: "
                             "$SETR_LLM_BASE_URL; REQUIRED — build needs the LLM)")
    parser.add_argument("--llm-model", default=os.environ.get("SETR_LLM_MODEL", ""))
    parser.add_argument("--llm-api-key", default=os.environ.get("SETR_LLM_API_KEY", ""),
                        help="default: env SETR_LLM_API_KEY (server and "
                             "generation both read it)")
    parser.add_argument("--llm-timeout", type=int, default=600,
                        help="per LLM call timeout for generation, seconds "
                             "(the model is a reasoning model with long "
                             "contexts; 120s was too tight)")
    parser.add_argument("--max-concurrency", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=0,
                        help="server --context-window (0 = unbounded)")
    parser.add_argument("--converted-dir", type=Path, default=DEFAULT_CONVERTED)
    parser.add_argument("--conv", action="append", default=[],
                        help="conversations to evaluate (default: all in manifest)")
    parser.add_argument("--budgets", default="256,512,1024,2048,4096",
                        help="comma-separated retrieve token budgets")
    parser.add_argument("--gen", action="store_true",
                        help="also generate answers and score F1/EM/refusal")
    parser.add_argument("--gen-budget", type=int, default=4096,
                        help="budget for the generation context (default: 4096)")
    parser.add_argument("--max-qa", type=int, default=0,
                        help="evaluate at most this many QAs per conversation (0 = all)")
    parser.add_argument("--no-build", action="store_true",
                        help="skip reset+build and evaluate against the tree "
                             "already in --db (must have exactly this "
                             "conversation's assertions)")
    parser.add_argument("--build-timeout", type=int, default=1800,
                        help="max seconds to wait for a build to finish")
    parser.add_argument("--rpc-timeout", type=int, default=60,
                        help="max seconds to wait for a protocol response")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true",
                        help="run the metric/porter self-tests and exit")
    return parser.parse_args()


def run_conversation(server: SetrServer, conv: Conversation, args, out_dir: Path):
    if args.no_build:
        stats = server.tool("stats")
        match = STATS_RE.match(stats)
        if not match or int(match.group(2)) != len(conv.assertions):
            raise McpError(f"{conv.conv_id}: --no-build but the tree in --db has "
                           f"{match.group(2) if match else '?'} leaves, expected "
                           f"{len(conv.assertions)}")
        print(f"[{conv.conv_id}] reusing existing tree: {stats}")
    else:
        print(f"[{conv.conv_id}] build {len(conv.assertions)} assertions...")
        text = server.tool("reset")
        if not text.startswith("reset"):
            raise McpError(f"unexpected reset ack: {text[:120]}")
        text = server.tool("build", {"assertions": conv.assertions})
        if not text.startswith("build"):
            raise McpError(f"unexpected build ack: {text[:120]}")

        deadline = time.time() + args.build_timeout
        built = False
        while time.time() < deadline:
            worker_errors = server.new_worker_errors()
            if worker_errors:
                raise McpError(f"{conv.conv_id}: worker failed: {worker_errors[-1]}")
            stats = server.tool("stats")
            match = STATS_RE.match(stats)
            if match and int(match.group(2)) == len(conv.assertions):
                built = True
                break
            time.sleep(1.0)
        if not built:
            raise McpError(f"{conv.conv_id}: build did not finish within "
                           f"{args.build_timeout}s (last stats: {stats})")
        print(f"[{conv.conv_id}] tree ready: {stats}")

    qas = conv.qas[:args.max_qa] if args.max_qa else conv.qas
    rows = []
    for i, qa in enumerate(qas):
        retrieval = {}
        context_texts = {}
        for budget in args.budgets:
            text = server.tool("retrieve",
                                  {"prompt": qa["question"], "budget": budget})
            assertion_texts, full_text = parse_context(text)
            retrieved = conv.turn_ids(assertion_texts)
            context_texts[budget] = full_text
            evidence = qa["evidence"]
            found = [e for e in evidence if e in retrieved]
            retrieval[str(budget)] = {
                "hit": 1.0 if found else 0.0,
                "ev_recall": (len(found) / len(evidence) if evidence else 1.0),
                "ans_recall": (1.0 if has_answer(str(qa["answer"]),
                                                 full_text) else 0.0)
                if qa["answer"] else None,
                "n_evidence": len(evidence),
                "n_retrieved": len(retrieved),
                "n_matched": len(assertion_texts),
            }
        row = {"qa": qa, "retrieval": retrieval}
        if args.gen:
            context = context_texts[args.gen_budget]
            texts, _ = parse_context(context)
            prompt_context = "\n".join(texts)
            prompt = (QA_PROMPT_CAT_5 if qa["category"] == 5 else QA_PROMPT).format(
                qa["question"])
            try:
                prediction = llm_complete(args.llm_base_url, args.llm_model,
                                          args.llm_api_key or None,
                                          f"{prompt_context}\n\n{prompt}",
                                          args.llm_timeout)
                row["gen"] = {"prediction": prediction,
                              **score_generation(qa, prediction)}
            except Exception as exc:
                # One failed generation must not abort the whole benchmark.
                row["gen"] = {"prediction": None, "error": str(exc)}
        rows.append(row)
        if (i + 1) % 10 == 0 or i + 1 == len(qas):
            print(f"[{conv.conv_id}] {i + 1}/{len(qas)} QAs", flush=True)
    return rows


def main() -> int:
    args = parse_args()
    if args.self_test:
        return 0 if self_test() else 1
    if not args.llm_base_url:
        print("error: --llm-base-url required (or set SETR_LLM_BASE_URL): "
              "setr_build needs the Target LLM", file=sys.stderr)
        return 1
    if not args.server.exists():
        print(f"error: server binary not found: {args.server} "
              f"(build first: cmake --build build)", file=sys.stderr)
        return 1

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or DEFAULT_OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    args.budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    if not args.budgets:
        print("error: --budgets must be a non-empty comma-separated list",
              file=sys.stderr)
        return 1
    if args.gen and args.gen_budget not in args.budgets:
        args.budgets = sorted(set(args.budgets) | {args.gen_budget})

    manifest_path = args.converted_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"error: {manifest_path} missing — run "
              f"scripts/locomo/fetch_locomo.sh && scripts/locomo/convert.py first",
              file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    conv_ids = args.conv or list(manifest)
    missing = [c for c in conv_ids if c not in manifest]
    if missing:
        print(f"error: unknown conversations {missing}; manifest has "
              f"{list(manifest)}", file=sys.stderr)
        return 1

    db_path = args.db or out_dir / "setr.db"
    print(f"out: {out_dir}")
    print(f"server: {args.server}\nllm: {args.llm_base_url} "
          f"model={args.llm_model or '(endpoint default)'}\n"
          f"budgets: {args.budgets}"
          f"{', gen budget ' + str(args.gen_budget) if args.gen else ''}")
    start = time.time()
    server = SetrServer(args, db_path, out_dir)
    try:
        server.initialize()
        print(f"server ready: {server.tool('stats', {})}")
        results = {}
        for conv_id in conv_ids:
            conv = Conversation(conv_id, args.converted_dir)
            rows = run_conversation(server, conv, args, out_dir)
            (out_dir / f"{conv_id}.json").write_text(
                json.dumps(rows, indent=1), encoding="utf-8")
            summary = {
                "turns": len(conv.turns),
                "assertions": len(conv.assertions),
                "qas_evaluated": len(rows),
                "retrieval": {str(b): aggregate_retrieval(rows, b)
                              for b in args.budgets},
                "retrieval_by_category": {str(b): aggregate_by_category(rows, b)
                                          for b in args.budgets},
                "generation": aggregate_generation(rows) if args.gen else None,
            }
            results[conv_id] = summary
            print_summary(conv_id, summary, args.gen_budget if args.gen else None)
    finally:
        server.close()

    overall = {}
    for metric_key in ("hit", "evidence_recall", "answer_recall"):
        for b in args.budgets:
            vals = [results[c]["retrieval"][str(b)][metric_key]
                    for c in results if results[c]["retrieval"][str(b)].get(metric_key) is not None]
            if vals:
                overall.setdefault("retrieval", {})[str(b)] = {
                    **overall.setdefault("retrieval", {}).get(str(b), {}),
                    metric_key: mean(vals)}
    if args.gen:
        f1s = [results[c]["generation"]["f1_mean"] for c in results
               if results[c]["generation"] and results[c]["generation"].get("f1_mean") is not None]
        overall["generation"] = {"f1_mean": mean(f1s) if f1s else None}
    payload = {
        "run": {"id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(),
                "server": str(args.server), "llm_base_url": args.llm_base_url,
                "llm_model": args.llm_model or None, "budgets": args.budgets,
                "gen": args.gen, "gen_budget": args.gen_budget},
        "overall": overall,
        "conversations": results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nsummary -> {out_dir / 'summary.json'} "
          f"(total {time.time() - start:.1f}s)")
    return 0


def print_summary(conv_id: str, summary: dict, gen_budget=None) -> None:
    print(f"\n== {conv_id} ==")
    print(f"{'budget':>7} {'hit':>7} {'ev-recall':>10} {'ans-recall':>11} "
          f"{'avg-turns':>10}")
    for b, agg in summary["retrieval"].items():
        fmt = lambda v: "  n/a" if v is None else f"{v:7.3f}"
        print(f"{b:>7} {fmt(agg['hit'])} {fmt(agg['evidence_recall'])} "
              f"{fmt(agg['answer_recall'])} "
              f"{agg['avg_retrieved_turns']:10.1f}")
    gen = summary.get("generation")
    if gen:
        label = f" (budget {gen_budget})" if gen_budget else ""
        print(f"generation{label}: f1={gen['f1_mean']:.3f}"
              if gen["f1_mean"] is not None else f"generation{label}: f1=n/a")
        if gen["by_category"]:
            for cat, g in gen["by_category"].items():
                print(f"  {CATEGORY_NAMES.get(cat, cat)}: "
                      f"n={g['n']} f1={g['f1_mean']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
