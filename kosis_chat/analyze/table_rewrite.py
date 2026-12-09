"""analyze-rewrite-v1 (T3-104, PlanPolicy.table_rewrite "on"): a question the rules could not place, rewritten once in
the chosen table's own names with its calculation steps spelled out, for the rules to read again.

The rules match names by their letters, so a question that says a thing in other words ("남자" for '남편') or says a
group the table splits ("3명 이상" for '3~5명' and '6명 이상') leaves the plan unresolved. Only then, one model call
gets the question and the table's names (categories, items, periods, units) and returns the question in those names,
each name in single quotes, the steps of its calculation one by one.

The reply is used only when code finds nothing wrong with it (check): every quoted name is a name of the table, every
number of the question is still said, and no number is new unless it is part of a quoted name. No number of the table is
read or written here; the rules read the sentence and code computes. Whether the reread plan is used is decided by the
caller (graph/adapters.py): only when the rules place it.

T3-116: the model is told [오늘] (PlanPolicy.today) and writes a year said from today ("작년", "3년 전") as the year it
comes to (not a word only compared with: "작년 대비"); that year is no new number for check. With a date, a rewrite whose
periods begin and end in years the rules read, the question writes or its words said from today come to is not lost for
its periods (lost): the rules read "작년" beside another year as the year before that one.
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

from pydantic import BaseModel

from kosis_chat.analyze import prompts
from kosis_chat.judge.question import TableIndex, asked_periods, compared_with, own_names, squash, today_hits
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_OK
from kosis_chat.schemas.resources import LLMKeyMissing
from kosis_chat.schemas.state import LLMCall

from kosis_ai.schemas import SelectStep  # isort: skip

PROMPT_FILE = "analyze-rewrite-v1.md"
VERSION = prompts.version(PROMPT_FILE)
SYSTEM_PROMPT = prompts.load(PROMPT_FILE)
SPAN = "analyze.llm_rewrite"
MAX_TOKENS = 320
SHOWN = 60  # names listed per category
LONGER = 3  # a rewrite may be at most this many times the question's length (plus SLACK characters)
SLACK = 160

# words of the language (a range's direction, what is measured, a period's grain), not of any table
KEPT_WORDS = ("이상", "이하", "초과", "미만", "비율", "비중", "증감률", "증가율", "감소율", "평균", "월", "분기")

_NUM = re.compile(r"\d+(?:\.\d+)?")
_QUOTED = re.compile(r"'([^']+)'")


class RewriteReply(BaseModel):
    question: str | None = None


def menu(index: TableIndex, name: str) -> str:
    """'[표] name | 분류: axis: label, ... / ... | 시점: first~last (n개) | 단위: ...' for the model."""
    axes = " / ".join(f"{axis}: {', '.join(v.strip() for v in list(a.labels.values())[:SHOWN])}"
                      for axis, a in index.axes.items())
    periods = index.periods
    span = f"{periods[0]}~{periods[-1]} ({len(periods)}개)" if periods else ""
    units = f" | 단위: {', '.join(index.units[:4])}" if index.units else ""
    return f"[표] {name} | 분류: {axes} | 시점: {span}{units}"


def _names(index: TableIndex) -> set[str]:
    """Every name a quote may hold: the categories' labels and the categories' own names, squashed."""
    out = {squash(axis) for axis in index.axes}
    for a in index.axes.values():
        out |= {squash(label) for label in a.labels.values()}
    return {n for n in out if n}


def today_words(question: str | None, today: date | None, index: TableIndex | None = None) -> list[tuple[re.Match, int]]:
    """T3-116: the question's words said from today that the rewrite writes as years (SYSTEM_PROMPT rule 4), each with
    its year: judge/question.py today_hits (not inside a name of the table, not "작년 동월") less a word only compared
    with ("작년 대비", "3년 전보다": compared_with), which the rewrite keeps. None without a date."""
    if today is None or not question:
        return []
    names = own_names(index, tuple(sorted(_names(index)))) if index is not None else []
    return [(m, year) for m, year in today_hits(question, today, names) if not compared_with(question, m)]


def check(question: str, rewritten: str, index: TableIndex, today: date | None = None) -> list[str]:
    """What is wrong with the rewrite ([]: nothing). Code only: no model is asked. today (T3-116): the year a word of the
    question said from today comes to (today_words) is no new number, and the N of that "N년 전" may be gone with it."""
    text = rewritten.strip()
    if not text:
        return ["empty"]
    if squash(text) == squash(question):
        return ["unchanged"]
    if len(text) > LONGER * len(question) + SLACK:
        return ["too_long"]
    problems = []
    names = _names(index)
    quoted = _QUOTED.findall(text)
    if not quoted:
        problems.append("no_name")  # nothing was put in the table's names
    problems += [f"not_a_name:{q}" for q in quoted if squash(q) not in names]
    asked = _NUM.findall(question)
    said = _NUM.findall(text)
    words = today_words(question, today, index)
    years = {str(year) for _, year in words}
    kept = question  # the question less each "N년 전" written as its year: its N may be gone, no other N
    for m, _ in reversed(words):
        if m.lastgroup == "n":
            kept = f"{kept[:m.start()]} {kept[m.end():]}"
    problems += [f"number_dropped:{n}" for n in dict.fromkeys(_NUM.findall(kept)) if n not in said]
    in_names = {n for q in quoted for n in _NUM.findall(q)}
    problems += [f"number_new:{n}" for n in dict.fromkeys(said)
                 if n not in asked and n not in in_names and n not in years]
    # what the question measures and in which direction it bounds a range must still be said (in a name or outside)
    problems += [f"word_dropped:{w}" for w in KEPT_WORDS if w in question and w not in text]
    return problems


TOTALS = ("계", "합계", "전체", "총계", "소계")


def _narrows(index, axis: str, codes) -> bool:
    """Does reading `codes` on `axis` narrow the question (not the axis's only name, not its total)?"""
    if index is None or axis not in index.axes:
        return True
    labels = index.axes[axis].labels
    if len(labels) <= 1:
        return False
    return not all(squash(labels.get(c, "")) in TOTALS for c in codes)


def _periods_explained(before, after, question: str | None, today: date | None, index) -> bool:
    """T3-116: with a date, do the rewrite's periods begin and end in years the rules read, the question writes or its
    words said from today come to (today_words)?"""
    if today is None or not question or not after.periods:
        return False
    asked = asked_periods(question)
    known = {p[:4] for p in [*before.periods, *asked.singles, *(p for r in asked.ranges for p in r)]}
    known |= {str(year) for _, year in today_words(question, today, index)}
    years = [p[:4] for p in after.periods]
    return {min(years), max(years)} <= known


def lost(before, after, *, settled: bool = False, index=None, question: str | None = None,
         today: date | None = None) -> list[str]:
    """What the plan of the question asked had read and the plan of a rewrite no longer has ([]: nothing): a rewrite may
    settle what the rules left open, never change what they read (a category's codes, the periods, the kind of
    question, the category ranked over).

    question, today (T3-116): the question asked and the date the rewrite was told. Other periods are not lost when the
    rewrite's begin and end in years the rules read, the question writes or its words said from today come to
    (_periods_explained; "작년 대비" is no such word, nor anything without a date)."""
    out = [f"codes:{axis}" for axis, codes in before.codes.items() if codes and after.codes.get(axis) != codes]
    if settled:  # T3-112 "always": the rules had placed the question; a rewrite may not add a condition it never asked
        out += [f"added:{axis}" for axis, codes in after.codes.items()
                if codes and not before.codes.get(axis) and _narrows(index, axis, codes)]
    if (before.periods and list(after.periods) != list(before.periods)
            and not _periods_explained(before, after, question, today, index)):
        out.append("periods")
    if before.type is not None and after.type != before.type:
        out.append("type")
    if before.over is not None and "over" not in before.unresolved and after.over != before.over:
        out.append("over")
    return out


def reference_cell(built) -> tuple[str, ...] | None:
    """T3-129: the cells of the compared target a built compare reads as its reference (Built.reference: 0 or 1 into its
    two selects "x" and "y"), None when it names none. Cells (source_ref) are the table's, whatever words read them."""
    at = getattr(built, "reference", None)
    if at not in (0, 1):
        return None
    cells = {s.id: tuple(s.cells) for s in built.plan.steps if isinstance(s, SelectStep)}
    pair = (cells.get("x"), cells.get("y"))
    return pair[at] if all(pair) else None


def _fns(built) -> set[str]:
    return {s.fn for s in built.plan.steps if getattr(s, "op", None) == "combine"} if built is not None else set()


def reference_lost(before, after) -> bool:
    """T3-129 (PlanPolicy.ratio_dir "level"): the question's own plan (before, a Built or None) compares against a
    reference and the rewrite's plan (after) reads none or another one: a rewrite that put the names in quotes with
    their units ("'A(건)'과 'B(건)'의 비율", "'A(건)' 대비") loses which value divides, whatever words it kept. And a
    level the question's plan computes (fn index, a percent of the reference) that the rewrite's plan does not: one
    question is not answered in % or in 배 by the words of its rewrite."""
    ref = reference_cell(before)
    if ref is not None and reference_cell(after) != ref:
        return True
    return "index" in _fns(before) and "index" not in _fns(after)


def user_message(question: str, index: TableIndex, name: str, today: date | None = None) -> str:
    """The table's names, [오늘] (T3-116: "정해지지 않음" without a date) and the question."""
    said = today.isoformat() if today is not None else "정해지지 않음"
    return f"{menu(index, name)}\n\n[오늘] {said}\n\n[질문]\n{question}"


def ask(question: str, index: TableIndex, name: str, llm: ModelAccess, *, called: bool = False,
        today: date | None = None) -> tuple[str | None, LLMCall | None, dict]:
    """(the rewritten question or None, the call or None, what happened): one model call, never two. today (T3-116,
    PlanPolicy.today): what a period said from today is counted from."""
    user = user_message(question, index, name, today)
    try:
        result, call = llm.ask(SPAN, SYSTEM_PROMPT, user, RewriteReply, called=called, max_tokens=MAX_TOKENS)
    except LLMKeyMissing:
        return None, None, {"status": "no_key"}
    if result.status != STATUS_OK:
        return None, call, {"status": result.status}
    sentence = (result.value.question or "").strip()
    problems = check(question, sentence, index, today)
    meta = {"status": "ok" if not problems else "rejected", "sentence": sentence}
    if problems:
        meta["problems"] = problems
        return None, call, meta
    return sentence, call, meta


__all__ = ["MAX_TOKENS", "PROMPT_FILE", "SPAN", "SYSTEM_PROMPT", "VERSION", "RewriteReply", "ask", "check", "menu",
           "reference_cell", "reference_lost", "today_words", "user_message"]
