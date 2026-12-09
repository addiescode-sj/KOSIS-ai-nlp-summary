"""T3-130: turns of a QA log export (markdown, one '### time · request id · turn N · ...' block per turn) as JSONL.

Each line: the request id, the question (and input_question, the question the calculation read, when the agent wrote
one), the outcome, the tables the calculation read, whether it was a multi-table answer, the facts of answer_detail
(id, labels, period, value, unit, derivation; a fact cut off by the export is marked "cut") and the QA feedback
(👍 / 👎 and its text) when there is one. Reads only the markdown given; no table, no data file.

    python scripts/extract_rate_turns.py qa1209-full-1.md ... qa1209-full-10.md -o plans/T3-130-turns.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HEADER = re.compile(r"^### (?P<time>[^·]+?) · (?P<rid>[0-9a-f]{8,}) · turn (?P<turn>\d+)")
FACT_SPLIT = re.compile(r";\s+(?=f\d+[\s=])")
FACT = re.compile(r"^(?P<id>f\d+)(?P<head>[^=]*)=(?P<rest>.*)$")
NUMBER = re.compile(r"^(?P<value>[-+]?(?:\d[\d,]*)?\.?\d+(?:[eE][-+]?\d+)?)(?P<tail>.*)$")
CUT = "�"


def parse_fact(text: str) -> dict | None:
    """'f1 a·b 2023=0.552명' / 'f3=2.06배 (f1 / f2)' -> a dict; None when no value can be read."""
    m = FACT.match(text.strip())
    if not m:
        return None
    head, rest = m.group("head").strip(), m.group("rest").strip()
    labels, period = [], None
    if head:
        body, _, last = head.rpartition(" ")
        if body and re.fullmatch(r"\d{4}(?:\.?\d{1,2})?|\d{4}\s*\S*", last):
            head, period = body, last
        labels = [x for x in head.split("·") if x]
    derivation = None
    d = re.search(r"\s\((?P<d>[^()]*(?:\([^()]*\)[^()]*)*)\)\s*$", rest)
    if d:
        derivation, rest = d.group("d"), rest[:d.start()].strip()
    n = NUMBER.match(rest)
    value, unit = (float(n.group("value").replace(",", "")), n.group("tail").strip() or None) if n else (None, None)
    return {"id": m.group("id"), "labels": labels, "period": period, "value": value, "unit": unit,
            "derivation": derivation, "cut": CUT in text}


def parse_facts(line: str) -> list[dict]:
    """The facts listed; '…(+N)' (facts the export left out) is dropped, the turn keeps N as facts_more."""
    body = line.split("answer_detail facts:", 1)[1]
    body = re.split(r" · origin ", body, maxsplit=1)[0]
    body = re.sub(r";?\s*…\s*\(\+\d+\)\s*$", "", body.strip())
    out = []
    for piece in FACT_SPLIT.split(body.strip()):
        fact = parse_fact(piece)
        if fact is not None:
            out.append(fact)
    return out


def blocks(text: str):
    current: list[str] = []
    for line in text.splitlines():
        if HEADER.match(line):
            if current:
                yield current
            current = [line]
        elif current:
            current.append(line)
    if current:
        yield current


def turn_of(lines: list[str], source: str) -> dict:
    h = HEADER.match(lines[0])
    turn = {"request_id": h.group("rid"), "time": h.group("time").strip(), "turn": int(h.group("turn")), "file": source,
            "question": None, "input_question": None, "outcome": None, "reason": None, "picked": None,
            "table_keys": [], "plan_tables": None, "facts": [], "answer": None, "feedback": None, "feedback_text": None}
    for line in lines[1:]:
        if line.startswith("- 질문:"):
            turn["question"] = line.split(":", 1)[1].strip()
        elif line.startswith("- input_question:"):
            turn["input_question"] = line.split(":", 1)[1].strip()
        elif line.startswith("- outcome "):
            m = re.match(r"- outcome (\S+) · reason (\S+).*?picked (\S+)", line)
            if m:
                turn["outcome"], turn["reason"], turn["picked"] = m.group(1), m.group(2), m.group(3)
            else:
                turn["outcome"] = line.split()[2]
        elif line.startswith("- 답:"):
            turn["answer"] = line.split(":", 1)[1].strip()
        elif line.startswith("- answer_detail facts:"):
            turn["facts"] = parse_facts(line)
            more = re.search(r"…\s*\(\+(\d+)\)", line)
            turn["facts_more"] = int(more.group(1)) if more else 0
        elif line.startswith("- summarize_stat:"):
            m = re.search(r'"table_keys":\s*\[([^\]]*)\]', line)
            if m:
                turn["table_keys"] = re.findall(r'"([^"]+)"', m.group(1))
            m = re.search(r'"default_applied":\s*\[([^\]]*)\]', line)
            turn["default_applied"] = re.findall(r'"([^"]+)"', m.group(1)) if m else []
        elif line.startswith("- plan_tables:"):
            turn["plan_tables"] = line.split(":", 1)[1].strip()
        elif line.startswith("- 피드백:"):
            rest = line.split(":", 1)[1].strip()
            turn["feedback"] = "up" if rest.startswith("👍") else ("down" if rest.startswith("👎") else None)
            turn["feedback_text"] = rest[:300]
    turn["multi_table"] = len(turn["table_keys"]) > 1
    return turn


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)
    turns = []
    for path in args.logs:
        for lines in blocks(path.read_text(encoding="utf-8", errors="replace")):
            turns.append(turn_of(lines, path.name))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    answered = sum(1 for t in turns if t["outcome"] == "answered")
    print(f"{len(turns)} turns ({answered} answered) from {len(args.logs)} files -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
