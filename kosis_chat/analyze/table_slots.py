"""analyze-slots-v1 (T3-104 1A, PlanPolicy.table_rewrite "slot" | "both"): the words the rules could not read, each
matched by the model to names of the table chosen from a numbered list, and written into the question by code.

Where analyze/table_rewrite.py lets the model write the sentence, here the model only chooses: for every unread word a
number of the list (a category's value or item, or a period), several numbers for a word that says several (a span of
years, "3명 이상"), or 0 when nothing of the table says it. Code puts the chosen names in place of the word: a name in
single quotes, a period as the table writes it ("2019년", "2019년 3월"), several joined with 과/와. So every name is a
name of the table and every new number is one of its periods or in one of its names; analyze/table_rewrite.check reads
the sentence as for a written rewrite. A unit the table does not have stays unread (0): the rules refuse as before.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import RootModel

from kosis_chat.analyze import confidence, pick, prompts, table_rewrite
from kosis_chat.analyze.schemas import Plan
from kosis_chat.judge.question import TableIndex, is_total
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_OK
from kosis_chat.schemas.resources import LLMKeyMissing
from kosis_chat.schemas.state import LLMCall

PROMPT_FILE = "analyze-slots-v1.md"
VERSION = prompts.version(PROMPT_FILE)
SYSTEM_PROMPT = prompts.load(PROMPT_FILE)
SPAN = "analyze.llm_slots"
MAX_TOKENS = 160
WORDS = 6  # unread words asked about at most
NAMES = 60  # names listed per category
PERIODS = 60  # the latest periods listed

_NUM = re.compile(r"\d+")


class SlotsReply(RootModel[dict[str, Any]]):
    pass


def unread_words(question: str, index: TableIndex, plan: Plan) -> list[str]:
    """The question's words the rules could not read: what the grade leaves unexplained (pick.leftover_of) and what
    Plan.unresolved names after a colon ("질문에서 읽지 못한 말: 남자, 여자"); only words said in the question."""
    words = pick.leftover_of(confidence.grade_plan(question, index, plan), index, plan)
    for left in plan.unresolved:
        if ":" in left:
            words += [w.strip() for w in left.split(":", 1)[1].split(",")]
    return [w for w in dict.fromkeys(words) if w and w in question][:WORDS]


def _period_text(period: str) -> str:
    digits = re.sub(r"\D", "", period)
    if len(digits) == 6:
        return f"{digits[:4]}년 {int(digits[4:])}월"
    if len(digits) == 4:
        return f"{digits}년"
    return period


def options(index: TableIndex) -> dict[int, tuple[str, str]]:
    """number -> (kind "name" | "period", the text written into the question): every category's values and the items
    (no total), then the latest periods."""
    out: dict[int, tuple[str, str]] = {}
    for axis in index.axes.values():
        for label in [v.strip() for v in axis.labels.values() if v.strip() and not is_total(v)][:NAMES]:
            out[len(out) + 1] = ("name", label)
    for period in index.periods[-PERIODS:]:
        out[len(out) + 1] = ("period", _period_text(period))
    return out


def user_message(question: str, index: TableIndex, name: str, words: list[str],
                 offered: dict[int, tuple[str, str]]) -> str:
    by_axis = []
    numbers = {text: n for n, (kind, text) in offered.items() if kind == "name"}
    for axis_name, axis in index.axes.items():
        shown = [f"{numbers[v.strip()]}={v.strip()}" for v in axis.labels.values() if v.strip() in numbers]
        if shown:
            by_axis.append(f"{axis_name}: " + ", ".join(dict.fromkeys(shown)))
    periods = ", ".join(f"{n}={text}" for n, (kind, text) in offered.items() if kind == "period")
    units = f"\n단위: {', '.join(index.units[:4])}" if index.units else ""
    return (f"[표] {name}\n" + "\n".join(by_axis) + f"\n시점: {periods}{units}\n\n[질문]\n{question}\n\n[읽지 못한 말]\n"
            + "\n".join(words))


def _chosen(value: Any, offered: dict[int, tuple[str, str]]) -> list[tuple[str, str]] | None:
    """The chosen entries of one word's answer ([] for 0), None when the answer is not numbers of the list."""
    values = value if isinstance(value, list) else [value]
    out = []
    for v in values:
        try:
            n = int(v)
        except (TypeError, ValueError):
            return None
        if n == 0:
            continue
        if n not in offered:
            return None
        out.append(offered[n])
    kinds = {kind for kind, _ in out}
    return out if len(kinds) <= 1 else None  # a word is names or periods, never both


def _and(text: str) -> str:
    """과 after a final consonant (and after a digit or a letter that is no Hangul), 와 after a vowel."""
    last = text.strip("'")[-1:]
    if "가" <= last <= "힣":
        return "과" if (ord(last) - 0xAC00) % 28 else "와"
    return "과"


def _joined(texts: list[str]) -> str:
    """'A', 'A과 B', 'A, B과 C' (the particle by the sound before it)."""
    if len(texts) == 1:
        return texts[0]
    head = ", ".join(texts[:-1])
    return f"{head}{_and(texts[-2])} {texts[-1]}"


def written(question: str, reply: dict[str, Any], words: list[str], offered: dict[int, tuple[str, str]]
            ) -> tuple[str | None, set[str], dict]:
    """(the question with the chosen names in place of the words, the numbers the periods brought, what happened)."""
    sentence, brought, placed, bad = question, set(), {}, []
    for word in words:
        if word not in reply:
            continue
        chosen = _chosen(reply[word], offered)
        if chosen is None:
            bad.append(word)
            continue
        if not chosen or word not in sentence:
            continue
        texts = [f"'{t}'" if kind == "name" else t for kind, t in chosen]
        brought |= {n for kind, t in chosen if kind == "period" for n in _NUM.findall(t)}
        sentence = sentence.replace(word, _joined(texts), 1)
        placed[word] = [t for _, t in chosen]
    meta = {"placed": placed} | ({"bad": bad} if bad else {})
    return (sentence if placed else None), brought, meta


def ask(question: str, index: TableIndex, name: str, plan: Plan, llm: ModelAccess, *, called: bool = False
        ) -> tuple[str | None, LLMCall | None, dict]:
    """(the question in the table's names or None, the call or None, what happened): at most one model call, none when
    no word is left unread."""
    words = unread_words(question, index, plan)
    if not words:
        return None, None, {"status": "no_words"}
    offered = options(index)
    user = user_message(question, index, name, words, offered)
    try:
        result, call = llm.ask(SPAN, SYSTEM_PROMPT, user, SlotsReply, called=called, max_tokens=MAX_TOKENS)
    except LLMKeyMissing:
        return None, None, {"status": "no_key", "words": words}
    if result.status != STATUS_OK:
        return None, call, {"status": result.status, "words": words}
    sentence, brought, meta = written(question, result.value.root, words, offered)
    meta = {"words": words, **meta}
    if sentence is None:
        return None, call, meta | {"status": "nothing_placed"}
    problems = [p for p in table_rewrite.check(question, sentence, index)
                if not (p.startswith("number_new:") and p.split(":", 1)[1] in brought) and p != "no_name"]
    meta |= {"sentence": sentence}
    if problems:
        return None, call, meta | {"status": "rejected", "problems": problems}
    return sentence, call, meta | {"status": "ok"}


__all__ = ["MAX_TOKENS", "PROMPT_FILE", "SPAN", "SYSTEM_PROMPT", "VERSION", "ask", "options", "unread_words", "written"]
