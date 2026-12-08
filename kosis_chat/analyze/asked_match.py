"""T3-120 R2/R7 (PlanPolicy.check_asked): what the question asks, as the checker wrote it, against the plan's blocks.

The checker (analyze/plan_check.py, CheckReplyAsked) writes what the question asks before its verdict: operations from a
closed set, the answer's shape, the whole of a share and the amounts the answer needs. Code then looks for a block of
the plan that computes each operation, among the blocks the answer is made of (those show reaches, map bodies
included). An operation is compared only when the question's own words ask for it (the cues below, words of the
language, not of any table): what the checker adds of its own is kept, not held against the plan.

A cue inside a name of the table is not a question's ask (12/8, Fable review): "평균 임금", "합계출산율", "최고기온" name
what is read, not an operation; a cue is counted only when the words around it are not a name of the table.
metrics (12/8): the measures the checker says the question asks; one the table holds that no cell the answer read
carries is a measure left out (a question of two measures answered with one).

R5: a share or a multiple whose two sides are the same cell is no share. R6: a share asked and answered by neither a
calculation (combine share / ratio / per / index, a ranking of shares) nor a cell in % is a share not computed.

cell_confirmed: a failed check of kind "cell" is taken as "the table lacks what the answer needs" only when a name the
checker says the answer needs is found nowhere in the table's names (its name, its categories, their labels), once the
general words of a whole (전체, 총, 계 ...) are taken off. Nothing here writes or reads a number of the table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from kosis_chat.shared.labels import squash
from kosis_chat.shared.patterns import (
    ASKS_GAP,
    ASKS_RATIO,
    MULTI_SHARE,
    RANK_WORDS,
    RANKING,
    RATE_OF_CHANGE,
    SHARE_ASKED,
    TOTAL_AMOUNT,
)

# words that ask for an operation (T3-120: kept here, not in shared/, whose files are part of the index code)
_SUM = re.compile(r"합치|합하|합해|합산|더하|더한|더해|총합|모두\s*합|합계(?![가-힣])")
_AVG = re.compile(r"평균")
_FIRST = re.compile(r"처음|최초|첫\s*(?:해|번째\s*해|시점)|언제부터")
_LAST = re.compile(r"마지막으로|마지막\s*(?:해|시점)|언제까지")
_RATIO_WORD = re.compile(r"몇\s*배|배수|배(?:나|정도|가량|야|인|이|로)")

# the words that ask for each operation. diff: a difference asked by name only ("A보다 많아" compares, it asks for no
# difference to be computed, 12/8 review)
CUE_PATTERNS = {
    "sum": (_SUM, TOTAL_AMOUNT),
    "avg": (_AVG,),
    "diff": (ASKS_GAP,),
    "change_rate": (RATE_OF_CHANGE,),
    "ratio": (_RATIO_WORD,),
    "share": (SHARE_ASKED, MULTI_SHARE, ASKS_RATIO),
    "rank": (RANK_WORDS, RANKING),
    "find_first": (_FIRST,),
    "find_last": (_LAST,),
}
_WORD = re.compile(r"[가-힣A-Za-z0-9]+")


def _in_name(question: str, start: int, end: int, cue: str, names) -> bool:
    """Is the cue at question[start:end] part of a name of the table? The word holding it, with the word before or
    the start of the word after joined to it (a space in the question, none in the label: "합계 출산율"), is looked for
    in the squashed names; only a stretch longer than the cue counts (a category named just "평균" says nothing)."""
    words = [(m.start(), m.end(), m.group()) for m in _WORD.finditer(question)]
    at = next((i for i, (s, e, _) in enumerate(words) if s <= start < e), None)
    if at is None or not names:
        return False
    word = words[at][2]
    end = min(end, words[at][1]) - words[at][0]  # where the cue ends inside its word
    heads = [word[:j] for j in range(end, len(word) + 1)]  # the word, or a front of it holding the cue ("평균값|은")
    tries = list(heads)
    if at > 0:
        before = words[at - 1][2]
        tries += [before[-k:] + h for k in range(1, len(before) + 1) for h in heads]
    if at + 1 < len(words):
        after = words[at + 1][2]
        tries += [word + after[:k] for k in range(1, len(after) + 1)]
    return any(len(t) > len(cue) and any(t in n for n in names) for t in tries)


def cued(op: str, question: str, names=()) -> bool:
    """Do the question's own words ask for this operation (a cue not inside a name of the table)?"""
    for pattern in CUE_PATTERNS.get(op, ()):
        for m in pattern.finditer(question):
            if not _in_name(question, m.start(), m.end(), m.group().strip(), names):
                return True
    return False


# kept for callers that test a question alone (no names: every cue counts)
CUES = {op: (lambda q, op=op: cued(op, q)) for op in CUE_PATTERNS}
# what each operation is called in a sentence code writes (a hint, a refusal)
OP_NAMES = {"sum": "합", "avg": "평균", "diff": "차이", "change_rate": "증감률", "ratio": "배수", "share": "비율",
            "rank": "순위", "find_first": "처음 만족한 시점 찾기", "find_last": "마지막으로 만족한 시점 찾기"}
_SHARE_FNS = ("share", "ratio", "per", "index")
_FACT_ID = re.compile(r"\bf\d+\b")
_WHOLE_WORDS = re.compile(r"전체|총|합계|모든|모두|전부|(?<![가-힣])계(?![가-힣])")


@dataclass
class Match:
    """What the comparison found. missing: the operations asked (and cued) that no block of the answer computes;
    same_cell: a share / multiple of a cell over itself (R5); unsupported: operations the checker wrote that the
    question's words do not ask (kept, not compared)."""

    missing: list[str] = field(default_factory=list)
    same_cell: bool = False
    unsupported: list[str] = field(default_factory=list)
    metrics_missing: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return bool(self.missing) or self.same_cell or bool(self.metrics_missing)

    def record(self) -> dict:
        return {"missing": self.missing, "same_cell": self.same_cell, "unsupported": self.unsupported,
                "metrics_missing": self.metrics_missing}


def answer_blocks(plan) -> list:
    """The blocks the answer is made of: those show names and every block they read, map bodies included."""
    steps = {s.id: s for s in getattr(plan, "steps", [])}
    seen: dict[str, object] = {}
    todo = list(getattr(plan, "show", []))
    while todo:
        sid = todo.pop()
        if sid in seen or sid not in steps:
            continue
        step = seen[sid] = steps[sid]
        todo += step.inputs()
    out = []
    for step in seen.values():
        out.append(step)
        out += list(getattr(step, "body", []) or [])
    return out


def _has(blocks, op: str, fns: tuple[str, ...] = ()) -> bool:
    return any(getattr(b, "op", None) == op and (not fns or getattr(b, "fn", None) in fns) for b in blocks)


def _percent_cell(facts) -> bool:
    """A cell read in % (a share the table holds already: 구성비, 비율)."""
    return any(f.source_ref and "%" in (f.unit or "") for f in facts)


def _computes(op: str, blocks, facts, answer: str | None) -> bool:
    if op == "sum":  # or a total the table holds, read on purpose (a select of a total: the sum made by the table)
        return (_has(blocks, "aggregate", ("sum",)) or _has(blocks, "combine", ("sum",))
                or _reads_total_only(blocks))
    if op == "avg":
        return _has(blocks, "aggregate", ("avg",)) or _has(blocks, "combine", ("avg_change",))
    if op == "diff":
        return _has(blocks, "combine", ("diff", "pp_diff"))
    if op == "change_rate":
        return _has(blocks, "combine", ("pct_change", "cagr", "avg_change"))
    if op == "ratio":
        return _has(blocks, "combine", ("ratio", "index"))
    if op == "share":
        ranked_shares = any(getattr(b, "op", None) == "rank" and getattr(b, "totals", None) for b in blocks)
        return _has(blocks, "combine", _SHARE_FNS) or ranked_shares or _percent_cell(facts)
    if op == "rank":
        return _has(blocks, "rank")
    if op in ("find_first", "find_last"):
        which = "first" if op == "find_first" else "last"
        if any(getattr(b, "op", None) == "find" and getattr(b, "which", None) in (which, "all") for b in blocks):
            return True
        return answer == "period" and _has(blocks, "rank")  # "언제 가장 많았나": a ranking over periods
    return True  # lookup, trend: any plan reads values


def _reads_total(block) -> bool:
    if getattr(block, "op", None) != "select":
        return False
    specs = [getattr(block, "item", None), *(getattr(block, "dims", None) or {}).values()]
    return any(getattr(s, "total", False) for s in specs if s is not None)


def _several(block) -> bool:
    """Does a select pick several members of a category (listed codes, every child, several cells)?"""
    specs = [getattr(block, "item", None), *(getattr(block, "dims", None) or {}).values()]
    return len(getattr(block, "cells", None) or []) > 1 or any(
        len(getattr(s, "codes", None) or []) > 1 or getattr(s, "children_of", None) is not None
        for s in specs if s is not None)


def _reads_total_only(blocks) -> bool:
    """The sum made by the table: the answer is one select of a total cell, and it picks no several members whose
    sum the question asks ("서울과 부산을 합하면" with 성별 at its total is not summed, 12/8 review)."""
    selects = [b for b in blocks if getattr(b, "op", None) == "select"]
    return len(selects) == 1 and _reads_total(selects[0]) and not _several(selects[0])


def _read_names(facts) -> list[str]:
    """The squashed names of every cell read (its labels): what a measure asked is looked for in."""
    out = []
    for f in facts:
        if f.source_ref:
            out += [squash(str(v)) for v in (f.dims or {}).values()]
    return [n for n in out if n]


def _metrics_missing(metrics, facts, names) -> list[str]:
    """The measures asked that the table holds (a word of it in a name of the table) and no cell read carries. One the
    table does not hold is left to the cell check (cell_confirmed); with no names of the table nothing is compared."""
    labels = getattr(names, "labels", names)  # held = a label of the table, not its name or a category's name
    if not metrics or not labels:
        return []
    cells = [f for f in facts if f.source_ref]
    if not cells or any("항목" not in (f.dims or {}) for f in cells):
        return []  # a cell read without its item label (engine: show_item off) says nothing of the measure read
    read = _read_names(facts)
    out = []
    for metric in dict.fromkeys(metrics):
        words = _words(metric)
        if words and any(_found(w, labels) for w in words) and not any(_found(w, read) for w in words):
            out.append(metric)
    return out


def _same_cell(facts) -> bool:
    """R5: a share or a multiple computed of one cell over itself (both sides read the same source cell)."""
    by_id = {f.id: f for f in facts}
    for f in facts:
        if not f.derivation or "/" not in f.derivation:
            continue
        ids = [i for i in _FACT_ID.findall(f.derivation) if i in by_id]
        refs = [by_id[i].source_ref for i in ids if by_id[i].source_ref]
        if len(refs) >= 2 and len(set(refs)) == 1:
            return True
    return False


def match(question: str, asked: dict | None, plan, facts, names=()) -> Match:
    """What was asked (CheckReplyAsked.asked, as a dict) against the plan computed and its facts. names: the table's
    names, squashed (table_names): a cue inside one is not an ask, and the measures asked are looked for in them."""
    out = Match()
    if not asked:
        return out
    blocks = answer_blocks(plan)
    facts = list(facts)
    answer = asked.get("answer")
    for op in dict.fromkeys(asked.get("ops") or []):
        if op not in CUE_PATTERNS:  # lookup, trend: nothing to compare
            continue
        if not cued(op, question, names):
            out.unsupported.append(op)
            continue
        if not _computes(op, blocks, facts, answer):
            out.missing.append(op)
    if any(op in ("share", "ratio") for op in asked.get("ops") or []) and _same_cell(facts):
        out.same_cell = True
    out.metrics_missing = _metrics_missing(asked.get("metrics") or [], facts, names)
    return out


def reason(found: Match) -> str:
    """The reason code writes for a comparison that failed (no number, no name of the table)."""
    if found.missing:
        return f"질문이 묻는 계산({', '.join(OP_NAMES.get(op, op) for op in found.missing)})이 계획에 없습니다."
    if found.metrics_missing:
        return f"질문이 묻는 지표({', '.join(found.metrics_missing)})를 읽은 칸이 없습니다."
    return "비율·배수의 분자와 분모가 같은 칸입니다."


# ---------------------------------------------------------------- cell: the table lacks what the answer needs


# operation words, taken off only at the end of a word (Fable review 12/8: "종합병원" keeps 종합)
_OP_WORDS = re.compile(r"(?:비율|비중|구성비|퍼센트|백분율|합계|평균|증감률|증가율|감소율|차이|격차|순위|수)$")
_PLACE_END = re.compile(r"(?<=[가-힣]{2})[시도군구]$")  # "서울시" is looked for as 서울 too


def _words(name: str) -> list[str]:
    """The words of a name that could be a name of the table: not the words of a whole, not the words of an operation,
    two letters or more."""
    words = re.findall(r"[가-힣A-Za-z0-9]+", _WHOLE_WORDS.sub(" ", name or ""))
    return [w for w in (_OP_WORDS.sub("", w) for w in words) if len(w) >= 2]


def _found(word: str, names: list[str]) -> bool:
    short = _PLACE_END.sub("", word)
    return any(word in n or short in n for n in names)


class Names(list):
    """The table's names (a list), with .labels = its labels only (what a measure asked is looked for in)."""

    labels: list[str]


def joined(lists) -> Names:
    """Several tables' names as one Names (labels kept)."""
    lists = list(lists)
    out = Names(n for names in lists for n in names)
    out.labels = [n for names in lists for n in getattr(names, "labels", names)]
    return out


def table_names(index, table_name: str = "") -> Names:
    """Every name of the table, squashed: its name, its categories' names and every label."""
    names, labels = [squash(table_name or "")], []
    for axis_name, axis in index.axes.items():
        names.append(squash(axis_name))
        labels += [squash(label) for label in axis.labels.values()]
    out = Names(n for n in names + labels if n)
    out.labels = [n for n in labels if n]
    return out


def missing_names(asked: dict | None, index, table_name: str = "") -> list[str]:
    """The names the checker says the answer needs (needs, whole) of which no word is in any name of the table, once the
    words of a whole and of an operation are taken off ("전체 인구" looks for 인구, "고령인구 비율" for 고령인구). A name
    left with no word of two letters says too little: not counted. Conservative: one word found keeps the name, and
    [] unless every name counted is lacking (Fable review 12/8: one name the checker wrote in other words is no proof)."""
    if not asked:
        return []
    names = table_names(index, table_name)
    wanted = [*(asked.get("needs") or []), *([asked["whole"]] if asked.get("whole") else [])]
    counted = [(name, words) for name in dict.fromkeys(wanted) if (words := _words(name))]
    out = [name for name, words in counted if not any(_found(w, names) for w in words)]
    return out if counted and len(out) == len(counted) else []


def cell_confirmed(kind: str | None, asked: dict | None, index, table_name: str = "") -> list[str]:
    """The names the table lacks when a failed check of kind cell is confirmed by code; [] when it is not."""
    return missing_names(asked, index, table_name) if kind == "cell" else []


__all__ = ["CUES", "CUE_PATTERNS", "OP_NAMES", "Match", "answer_blocks", "cell_confirmed", "cued", "match",
           "missing_names", "reason", "table_names"]
