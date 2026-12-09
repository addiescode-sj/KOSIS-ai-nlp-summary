"""T3-128 offline replay: the failed answer checks saved in logs, settled again by analyze/check_claims.py.

Two steps, no model call:

    # 1. collect every failed check (reason, kind, the plan it judged, the table) from saved records
    python -X utf8 scripts/replay_t3_128.py extract --out plans/T3-128-checks.jsonl <files...>
        files: e1 JSONL runs (rows with "spans") and QA markdown dumps that hold span JSON ("check.reason": ...)

    # 2. settle each one; with --data the plan is computed again on the local tables (KOSIS_WORKSPACE/data) to get
    #    the ranking, without it only the claims a reason makes are counted
    python -X utf8 scripts/replay_t3_128.py replay plans/T3-128-checks.jsonl [--data] [--expect plans/T3-128-expect.json]

--expect: {"<record id>": "refuted" | "kept"}: the verdict a record must get (kept = anything but refuted). The run
prints every record, the totals, FAIL lines for records that miss their expectation and CHECK lines for refuted records
nobody expected; exit code 1 on any FAIL or CHECK.
Pass rule (plans/T3-128.md): no refuted record except the ones expected refuted, and every expected refuted one is.
--rank-totals on: rank as production does when STAT_RANK_TOTALS=on (default off, PlanPolicy's default).

Limits: a span's plan.body is written without default values (no "op") and cut at 1500 characters; the op is put back
from each step's own fields, and a cut body is reported "unreadable" (counted, never refuted). The body read is the
last plan.body before the failed check, as the span log keeps it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

_REASON = re.compile(r'"check\.ok":\s*"false",\s*"check\.kind":\s*"(?P<kind>[^"]*)",\s*"check\.reason":\s*"(?P<reason>(?:[^"\\]|\\.)*)"')
_BODY = re.compile(r'"plan\.body":\s*"(?P<body>(?:[^"\\]|\\.)*)"')
_KEY = re.compile(r'"table_key":\s*"(?P<key>[^"]+)"')
_QUESTION = re.compile(r'"question":\s*"(?P<q>(?:[^"\\]|\\.)*)"')
_REQUEST = re.compile(r"운영 DB:\s*(?P<id>[0-9a-f]{8,})")


def _unescape(text: str) -> str:
    return json.loads(f'"{text}"')


def _from_jsonl(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        answer = row.get("answer") or {}
        query = answer.get("query") or {}
        source = answer.get("source") or {}
        key = row.get("table_key") or (f"{source['org_id']}_{source['tbl_id']}" if source.get("tbl_id") else None)
        body = None
        for i, span in enumerate(row.get("spans") or []):
            a = span.get("attributes") or {}
            if "plan.body" in a:
                body = a["plan.body"]
            if span.get("name") == "analyze.plan_check" and a.get("check.ok") == "false":
                out.append({"id": f"{row.get('qid', n)}#{i}", "source": path.name, "question": query.get("question"),
                            "table_key": key, "kind": a.get("check.kind"),
                            "reason": a.get("check.reason", ""), "plan_body": body,
                            "plan_v3": None if body else query.get("plan")})
    return out


def _from_markdown(path: Path) -> list[dict]:
    """Failed checks in a QA dump: each with the plan body, table key, question and request id written before it."""
    text = path.read_text(encoding="utf-8")
    marks = sorted([(m.start(), "body", _unescape(m.group("body"))) for m in _BODY.finditer(text)]
                   + [(m.start(), "key", m.group("key")) for m in _KEY.finditer(text)]
                   + [(m.start(), "question", _unescape(m.group("q"))) for m in _QUESTION.finditer(text)]
                   + [(m.start(), "request", m.group("id")) for m in _REQUEST.finditer(text)])
    out = []
    for m in _REASON.finditer(text):
        seen = {}
        for at, what, value in marks:
            if at > m.start():
                break
            seen[what] = value
            if what == "request":  # a new record: what came before belongs to another one
                seen = {"request": value}
        out.append({"id": f"{seen.get('request', path.stem)[:8]}@{m.start()}", "source": path.name,
                    "question": seen.get("question"), "table_key": seen.get("key"), "kind": m.group("kind"),
                    "reason": _unescape(m.group("reason")), "plan_body": seen.get("body"), "plan_v3": None})
    return out


def extract(files: list[Path], out: Path) -> None:
    rows, seen = [], set()
    for path in files:
        found = _from_jsonl(path) if path.suffix == ".jsonl" else _from_markdown(path)
        for row in found:
            key = (row["question"], row["reason"], row["plan_body"])
            if key not in seen:  # the same failure copied into two dumps counts once
                seen.add(key)
                rows.append(row)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} failed checks -> {out}")


def _op(step: dict) -> dict:
    """A step written without its default "op" (exclude_defaults), with the op its own fields name."""
    step = dict(step)
    if "op" not in step:
        step["op"] = ("map" if "body" in step else "rank" if "pick" in step else "find" if "cmp" in step
                      else "combine" if "a" in step and "b" in step else "aggregate" if "fn" in step else "select")
    if step["op"] == "map":
        step["body"] = [_op(s) for s in step.get("body") or []]
    return step


def restored(body: str) -> dict:
    """The plan of a span's plan.body, with every step's op put back."""
    plan = json.loads(body)
    plan["steps"] = [_op(s) for s in plan.get("steps") or []]
    return plan


def _ranking(row: dict, rank_totals: bool = False):
    """(every ranking the record's plan makes, the names that are totals or hold others), computed on the local table
    (None: no plan or no table)."""
    from kosis_chat.adapters.parquet import load_table
    from kosis_chat.analyze import write
    from kosis_chat.api import table_path
    from kosis_chat.compute import build
    from kosis_chat.compute.engine import compute
    from kosis_chat.schemas.resources import load_resources

    from kosis_ai.schemas import PlanV3  # isort: skip

    from kosis_chat.analyze import check_claims

    if not row.get("table_key") or not (row.get("plan_body") or row.get("plan_v3")):
        return None
    res = load_resources(load_table(table_path(row["table_key"])))
    if row.get("plan_body"):
        plan = PlanV3.model_validate(restored(row["plan_body"]))
        placed = write.place(row.get("question") or "", plan, res.table, res.index, rank_totals=rank_totals)
        ranks = [] if placed.computed is None else placed.computed.ranks
    else:
        ranks = compute(res.table, build.written(PlanV3.model_validate(row["plan_v3"]))).ranks
    long = [r for r in ranks if len(r) >= 2]
    upper = check_claims.uppers(res.index, long[0]) if len(long) == 1 else frozenset()
    return ranks, upper


def replay(path: Path, data: bool, expect_path: Path | None, rank_totals: bool = False) -> int:
    from kosis_chat.analyze import check_claims

    expect = json.loads(expect_path.read_text(encoding="utf-8")) if expect_path else {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    totals, fails = Counter(), []
    for row in rows:
        if row.get("kind") not in check_claims.KINDS:
            verdict, why = "skipped", f"kind {row.get('kind')}"
        elif not data:
            cues = bool(re.search(r"아닌|아니라|아니고|보다", row["reason"]))
            verdict, why = ("claim_words" if cues else "no_claim_words"), "no data"
        else:
            upper, unreadable = frozenset(), False
            try:
                found = _ranking(row, rank_totals)
            except json.JSONDecodeError:  # a body cut at 1500 characters
                found, why, unreadable = None, "body cut", True
            except Exception as exc:  # noqa: BLE001  a record that cannot be computed is reported, not fatal
                found, why, unreadable = None, f"{type(exc).__name__}: {exc}"[:80], True
            else:
                why = ""
            ranks, upper = found if found else ([], frozenset())
            ranks = [r for r in ranks if len(r) >= 2]
            if unreadable:
                verdict = "unreadable"
            elif len(ranks) != 1:
                verdict, why = "none", f"ranks:{len(ranks)}"
            else:
                got = check_claims.judge(row["reason"], ranks[0], upper)
                verdict, why = got.verdict, got.why
        totals[verdict] += 1
        wanted = expect.get(row["id"])
        if data and wanted is not None and (wanted == "refuted") != (verdict == "refuted"):
            fails.append(f"FAIL {row['id']}: expected {wanted}, got {verdict}")
        if data and wanted is None and verdict == "refuted":
            fails.append(f"CHECK {row['id']}: refuted without an expectation (read it: was the first answer right?)")
        print(f"{verdict:12} {row['id']:22} {row.get('kind') or '':8} {why:16} {row['reason'][:90]}")
    print("totals:", dict(totals))
    for line in fails:
        print(line)
    missing = [k for k in expect if k not in {r["id"] for r in rows}]
    for k in missing:
        print(f"FAIL {k}: expected record not in the file")
    return 1 if fails or missing else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("files", type=Path, nargs="+")
    rp = sub.add_parser("replay")
    rp.add_argument("path", type=Path)
    rp.add_argument("--data", action="store_true")
    rp.add_argument("--expect", type=Path)
    rp.add_argument("--rank-totals", choices=["off", "on"], default="off")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.files, args.out)
        return
    sys.exit(replay(args.path, args.data, args.expect, args.rank_totals == "on"))


if __name__ == "__main__":
    main()
