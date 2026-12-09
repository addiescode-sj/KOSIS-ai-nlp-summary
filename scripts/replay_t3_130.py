"""T3-130: the rate gate (kosis_chat/analyze/rate_gate.py verdict, the graph's rule) over logged answered turns.

Reads the JSONL of scripts/extract_rate_turns.py and prints, for every answered turn whose question has a rate cue
(rate_gate.cue_words: the question alone, no table, so it fires at least as often as the graph's reading), the verdict
on its facts, then the totals: turns with a cue, refused, and how many of the refused QA marked 👍 (a false positive).

The log lists the answer's facts, not which of them are main: every listed fact is read (the graph reads main only),
and it has no measure_kind nor the categories' names (axes); so the replay may pass an answer the graph refuses (a
rate in a context fact, not in main) and refuse one the graph passes (a ratio measure kind, a split by a category).
Its count of refusals is not an upper bound of the graph's. A multi-table answer is listed apart: the graph does not
gate it (PlanPolicy.rate_gate).

    python scripts/replay_t3_130.py plans/T3-130-turns.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kosis_chat.analyze import rate_gate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("turns", type=Path)
    args = ap.parse_args(argv)
    turns = [json.loads(line) for line in args.turns.read_text(encoding="utf-8").splitlines() if line.strip()]
    answered = [t for t in turns if t.get("outcome") == "answered"]
    rows = []
    for t in answered:
        question = t.get("input_question") or t.get("question") or ""
        cues = rate_gate.cue_words(question)
        if not cues:
            continue
        listed = t.get("facts") or []
        facts = [f for f in listed if f.get("value") is not None]
        defaulted = set(t.get("default_applied") or [])
        said = rate_gate.verdict(cues, facts, question=question, defaulted=defaulted, context=listed) or "no_facts"
        if said == rate_gate.PASSED:  # why it passed, for the reader
            by_id = {f.get("id"): f for f in listed}
            if any(rate_gate.gives_rate(f, by_id) for f in facts):
                said = "passed:rate"
            elif any((f.get("unit") or "").strip() in rate_gate.UNKNOWN_UNITS for f in facts):
                said = "passed:unit_unknown"
            elif rate_gate.count_asked(question):
                said = "passed:count_asked"
            else:
                said = "passed:split"
        rows.append((t, question, cues, said))
    print(f"answered turns: {len(answered)}, with a rate cue: {len(rows)}")
    for t, question, cues, said in rows:
        units = sorted({f.get("unit") or "?" for f in t.get("facts") or [] if f.get("value") is not None})
        where = "multi" if t.get("multi_table") else "single"
        print(f"  {t['request_id'][:8]} {where:6} {said:20} qa={t.get('feedback') or '-':4} units={','.join(units)} | {question}")
    single = [r for r in rows if not r[0].get("multi_table")]
    refused = [r for r in single if r[3] == rate_gate.REFUSED]
    refused_multi = [r for r in rows if r[0].get("multi_table") and r[3] == rate_gate.REFUSED]
    false_pos = [r for r in refused if r[0].get("feedback") == "up"]
    print(f"\nsingle-table with a cue: {len(single)}, refused: {len(refused)}, of them QA 👍 (false positive): {len(false_pos)}, "
          f"QA 👎: {sum(1 for r in refused if r[0].get('feedback') == 'down')}")
    for r in refused:
        print(f"  refused {r[0]['request_id']} qa={r[0].get('feedback') or '-'} | {r[1]}")
    print(f"multi-table with a cue: {len(rows) - len(single)} (the whole answer is not gated; "
          f"the rule would refuse {len(refused_multi)})")
    for r in refused_multi:
        print(f"  multi would refuse {r[0]['request_id']} qa={r[0].get('feedback') or '-'} | {r[1]}")
    for r in false_pos:
        print(f"  FALSE POSITIVE {r[0]['request_id']} | {r[1]} | {r[0].get('feedback_text')}")
    return 1 if false_pos else 0


if __name__ == "__main__":
    raise SystemExit(main())
