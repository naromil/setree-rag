#!/usr/bin/env python3
"""Convert the LoCoMo dataset (locomo10.json) into per-conversation setr inputs.

The route-1 harness (run_locomo.py) builds one setr tree per LoCoMo
conversation from its dialog turns (each turn becomes one assertion, or one
assertion per sentence when --max-chars splits long turns), then evaluates the
QA annotations against it. This script materializes the inputs.

Outputs (under --out, default corpus/locomo/converted):
    <conv_id>/assertions.json  — list of assertion strings (whitespace-
                                 normalized; one per turn or per sentence)
    <conv_id>/turns.json       — [{dia_id, session, speaker, text,
                                   assertion_indices}]
    <conv_id>/qa.json          — [{question, answer, category, evidence}]
    manifest.json              — {conv_id: {turns, assertions, qas}}

Category integers are the DATASET encoding: 1=multi-hop, 2=single-hop,
3=temporal, 4=open-domain, 5=adversarial. This matches the official
task_eval/evaluation.py treatment (category 1 is scored with the multi-answer
f1()) and the data itself: 95% of category-1 questions cite evidence across
multiple sessions (avg 2.68) vs 1.1 sessions for category 2. The paper's
section 4.1 lists the categories in a different display order.

Usage:
    convert.py [--input corpus/locomo/locomo10.json]
               [--out corpus/locomo/converted]
               [--max-chars N]   split turns longer than N chars on sentence
                                 boundaries (0 = keep whole turns; default 0)
               [--conv ID ...]   convert only these conversations
"""

import argparse
import json
import re
import sys
from pathlib import Path

_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")

CATEGORY_NAMES = {1: "multi-hop", 2: "single-hop", 3: "temporal",
                  4: "open-domain", 5: "adversarial"}


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def split_long(text: str, max_chars: int) -> list[str]:
    """Split text into pieces of at most max_chars chars on sentence
    boundaries, then on word boundaries for pieces that are still too long.
    A single over-long word is kept whole."""
    pieces = _SENT_SPLIT_RE.split(text)
    out: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > max_chars:
            out.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}".strip() if cur else piece
    if cur:
        out.append(cur)
    final: list[str] = []
    for piece in out:
        if len(piece) <= max_chars:
            final.append(piece)
            continue
        words = piece.split()
        cur = ""
        for word in words:
            if cur and len(cur) + 1 + len(word) > max_chars:
                final.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip() if cur else word
        if cur:
            final.append(cur)
    return final


def convert_sample(sample: dict, max_chars: int) -> dict:
    conv = sample["conversation"]
    sessions = []
    for key, value in conv.items():
        m = _SESSION_KEY_RE.match(key)
        if m:
            sessions.append((int(m.group(1)), value))
    sessions.sort()

    assertions: list[str] = []
    turns = []
    for session_no, turn_list in sessions:
        for turn in turn_list:
            text = normalize_ws(turn["text"])
            parts = split_long(text, max_chars) if max_chars > 0 else [text]
            start = len(assertions)
            assertions.extend(parts)
            turns.append({
                "dia_id": turn["dia_id"],
                "session": session_no,
                "speaker": turn["speaker"],
                "text": turn["text"],
                "assertion_indices": list(range(start, len(assertions))),
            })

    dia_ids = {t["dia_id"] for t in turns}
    qas = []
    unresolved = 0
    for qa in sample["qa"]:
        evidence = [e for e in qa.get("evidence", []) if e]
        missing = [e for e in evidence if e not in dia_ids]
        unresolved += len(missing)
        # 444 of the 446 adversarial (category 5) questions carry no gold
        # `answer` — only `adversarial_answer`, the plausible distractor the
        # model is expected to refuse. `answer` is null for those; the scorer
        # applies the official refusal rule instead of F1.
        qas.append({
            "question": qa["question"],
            "answer": qa.get("answer"),
            "category": qa["category"],
            "evidence": evidence,
            "adversarial_answer": qa.get("adversarial_answer"),
        })

    return {
        "conv_id": sample["sample_id"],
        "assertions": assertions,
        "turns": turns,
        "qas": qas,
        "unresolved_evidence": unresolved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="corpus/locomo/locomo10.json")
    parser.add_argument("--out", default="corpus/locomo/converted")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="split turns longer than N chars on sentence "
                             "boundaries (0 = keep whole turns)")
    parser.add_argument("--conv", action="append", default=[],
                        help="convert only this conversation (repeatable)")
    args = parser.parse_args()

    samples = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    print(f"{'conv':<12} {'turns':>6} {'assertions':>10} {'qas':>5}  "
          f"{'per-category qas':<46} unresolved-evidence")
    for sample in samples:
        conv_id = sample["sample_id"]
        if args.conv and conv_id not in args.conv:
            continue
        result = convert_sample(sample, args.max_chars)
        conv_dir = out_dir / conv_id
        conv_dir.mkdir(parents=True, exist_ok=True)
        (conv_dir / "assertions.json").write_text(
            json.dumps(result["assertions"]), encoding="utf-8")
        (conv_dir / "turns.json").write_text(
            json.dumps(result["turns"]), encoding="utf-8")
        (conv_dir / "qa.json").write_text(
            json.dumps(result["qas"]), encoding="utf-8")

        counts = {}
        for qa in result["qas"]:
            counts[qa["category"]] = counts.get(qa["category"], 0) + 1
        cat_str = " ".join(
            f"{CATEGORY_NAMES.get(c, c)}={counts.get(c, 0)}"
            for c in sorted(counts))
        print(f"{conv_id:<12} {len(result['turns']):>6} "
              f"{len(result['assertions']):>10} {len(result['qas']):>5}  "
              f"{cat_str:<46} {result['unresolved_evidence']}")
        manifest[conv_id] = {
            "turns": len(result["turns"]),
            "assertions": len(result["assertions"]),
            "qas": len(result["qas"]),
        }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nmanifest -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    sys.exit(main())
