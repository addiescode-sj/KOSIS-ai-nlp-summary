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
"""

from __future__ import annotations

import re
from dataclasses import replace

from pydantic import BaseModel

from kosis_chat.analyze import prompts
from kosis_chat.judge.question import TableIndex, squash
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_OK
from kosis_chat.schemas.resources import LLMKeyMissing
from kosis_chat.schemas.state import LLMCall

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


def check(question: str, rewritten: str, index: TableIndex) -> list[str]:
    """What is wrong with the rewrite ([]: nothing). Code only: no model is asked."""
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
    problems += [f"number_dropped:{n}" for n in dict.fromkeys(asked) if n not in said]
    in_names = {n for q in quoted for n in _NUM.findall(q)}
    problems += [f"number_new:{n}" for n in dict.fromkeys(said) if n not in asked and n not in in_names]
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


def lost(before, after, *, settled: bool = False, index=None) -> list[str]:
    """What the plan of the question asked had read and the plan of a rewrite no longer has ([]: nothing): a rewrite may
    settle what the rules left open, never change what they read (a category's codes, the periods, the kind of
    question, the category ranked over)."""
    out = [f"codes:{axis}" for axis, codes in before.codes.items() if codes and after.codes.get(axis) != codes]
    if settled:  # T3-112 "always": the rules had placed the question; a rewrite may not add a condition it never asked
        out += [f"added:{axis}" for axis, codes in after.codes.items()
                if codes and not before.codes.get(axis) and _narrows(index, axis, codes)]
    if before.periods and list(after.periods) != list(before.periods):
        out.append("periods")
    if before.type is not None and after.type != before.type:
        out.append("type")
    if before.over is not None and "over" not in before.unresolved and after.over != before.over:
        out.append("over")
    return out


def ask(question: str, index: TableIndex, name: str, llm: ModelAccess, *, called: bool = False
        ) -> tuple[str | None, LLMCall | None, dict]:
    """(the rewritten question or None, the call or None, what happened): one model call, never two."""
    user = f"{menu(index, name)}\n\n[질문]\n{question}"
    try:
        result, call = llm.ask(SPAN, SYSTEM_PROMPT, user, RewriteReply, called=called, max_tokens=MAX_TOKENS)
    except LLMKeyMissing:
        return None, None, {"status": "no_key"}
    if result.status != STATUS_OK:
        return None, call, {"status": result.status}
    sentence = (result.value.question or "").strip()
    problems = check(question, sentence, index)
    meta = {"status": "ok" if not problems else "rejected", "sentence": sentence}
    if problems:
        meta["problems"] = problems
        return None, call, meta
    return sentence, call, meta


__all__ = ["MAX_TOKENS", "PROMPT_FILE", "SPAN", "SYSTEM_PROMPT", "VERSION", "RewriteReply", "ask", "check", "menu"]
