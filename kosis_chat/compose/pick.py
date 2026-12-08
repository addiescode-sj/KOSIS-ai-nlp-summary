"""answer-pick-v1 (T3-117, PlanPolicy.answer_pick): before the sentence is written, the model picks which of the main
facts the sentence must say (cite_ids) and the one number the question asks for (key).

main holds every fact of the plan's show blocks: what a calculation answers and what it was computed from. compose
was told to cite all of them ([반드시 인용]) and verify sent a sentence that left one out to the template. Here the
model reads the question and code-written cards of the main facts and picks by number; it writes no number.

  cards     one card per main fact with a value: a cell's period and names, a computed fact's kind and the cards
            (or names) it was computed from, and its value as the sentence would show it;
  needed    the model is asked only when main has two or more facts with a value and at least one computed fact
            (a lookup or a list says all it read), and no more than MAX_CARDS of them (a long series is left as main:
            a small model drops numbers from a long list, and what it drops would no longer be checked);
  checked   the reply's numbers are cards, answer is not empty, key is in answer; two floors read the plan's structure
            only (no question word): main has a computed fact -> answer has one; every ranked place in main is cited.
            A place left out is added; anything else that fails gives None (cite_ids = main, as before).

Facts of main without a value (a symbol) are cited as before. The checker (plan_check), charts, the table grid,
templates and caveats keep main.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from kosis_chat.compose import prompts
from kosis_chat.compute import Computed
from kosis_chat.shared.labels import fact_label
from kosis_chat.shared.numbers import derived_kind, direction, format_fact, is_change
from kosis_chat.shared.patterns import FACT_ID
from kosis_chat.shared.periods import period_text
from kosis_chat.shared.rank_n import place_keys

from kosis_ai.schemas import Fact  # isort: skip

PROMPT_FILE = "answer-pick-v1.md"
VERSION = prompts.version(PROMPT_FILE)
SYSTEM_PROMPT = prompts.load(PROMPT_FILE)
SPAN = "answer_pick"
MAX_TOKENS = 160  # the reply: two keys and a short list of numbers
MAX_CARDS = 12  # more facts than this: no call, main as before
MAX_INPUTS = 4  # a computed fact's inputs named on its card; the rest are counted ("외 n개")
_PLAIN_DIFF = re.compile(r"\(?\s*f\d+\s*-\s*f\d+\s*\)?")  # derived_kind's last guess ("차이") holds only for this


class PickReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer: list[int] = Field(default_factory=list)  # empty: checked() says "empty" (no format retry for it)
    key: int


@dataclass(frozen=True)
class Picked:
    """What the pick decided. cite_ids: the facts the sentence must cite (main order); key: the number asked for."""

    cite_ids: list[str]
    key: str | None
    added: list[str] = field(default_factory=list)  # ranked places the floor added


def _kind(fact: Fact) -> str:
    kind = derived_kind(fact)
    if kind == "차이" and not _PLAIN_DIFF.fullmatch(fact.derivation or ""):
        return "계산한 값"  # a formula derived_kind does not know: no kind rather than a wrong one
    return kind


def _cell(fact: Fact) -> str:
    return " ".join(x for x in (period_text(fact.period) if fact.period else "", fact_label(fact, skip_totals=False)) if x)


def candidates(computed: Computed) -> list[Fact]:
    """The main facts the model may pick: those with a value, in main order."""
    by_id = {f.id: f for f in computed.result.facts}
    return [by_id[i] for i in dict.fromkeys(computed.main) if i in by_id and by_id[i].value is not None]


def cards(facts: list[Fact], computed: Computed) -> list[str]:
    """'[n] <what> = <value>' per fact. A computed fact names its inputs by their card number when they are cards,
    else by their names (a computed input by its kind), so the model can tell what it is without the sentence."""
    number = {f.id: n for n, f in enumerate(facts, 1)}
    by_id = {f.id: f for f in computed.result.facts}

    def inputs_of(fact: Fact, depth: int) -> str:
        ids = list(dict.fromkeys(FACT_ID.findall(fact.derivation or "")))
        named = [name(i, depth) for i in ids[:MAX_INPUTS]]
        if len(ids) > MAX_INPUTS:
            named.append(f"외 {len(ids) - MAX_INPUTS}개")
        return "와 ".join(named)

    def name(fid: str, depth: int = 0) -> str:
        if fid in number:
            return f"[{number[fid]}]"
        inner = by_id.get(fid)
        if inner is None:
            return fid
        if not inner.derivation:
            return _cell(inner)
        # a computed input outside the cards: its kind and, one level down, what it was computed from
        return f"{_kind(inner)}({inputs_of(inner, depth + 1)})" if depth == 0 else _kind(inner)

    out = []
    for n, fact in enumerate(facts, 1):
        if fact.derivation:
            inputs = FACT_ID.findall(fact.derivation)
            what = f"{_kind(fact)}({inputs_of(fact, 0)})" if inputs else _kind(fact)
            if fact.period and not inputs:
                what = f"{period_text(fact.period)} {what}"
        else:
            what = _cell(fact)
        way = f" ({direction(fact)})" if is_change(fact) else ""
        note = f" — {fact.note}" if fact.note else ""
        out.append(f"[{n}] {what} = {format_fact(fact)}{way}{note}")
    return out


def needed(facts: list[Fact]) -> bool:
    return 2 <= len(facts) <= MAX_CARDS and any(f.derivation for f in facts)


def user_prompt(question: str, card_lines: list[str]) -> str:
    return f"[질문]\n{question}\n\n[숫자 목록]\n" + "\n".join(card_lines)


def checked(reply: PickReply, facts: list[Fact], computed: Computed) -> tuple[Picked | None, str]:
    """(the pick, "") when it stands, else (None, why). Numbers are 1-based card numbers."""
    n = len(facts)
    numbers = list(dict.fromkeys(reply.answer))
    if not numbers:
        return None, "empty"
    if any(not 1 <= i <= n for i in [*numbers, reply.key]):
        return None, "out_of_range"
    if reply.key not in numbers:
        return None, "key_not_in_answer"
    chosen = {facts[i - 1].id for i in numbers}
    if any(f.derivation for f in facts) and not any(facts[i - 1].derivation for i in numbers):
        return None, "no_computed"  # floor 1: a plan that computed something says what it computed
    main = set(computed.main)
    places = [computed.picked[k] for k in place_keys(computed.picked) if computed.picked.get(k) in main]
    added = [p for p in places if p not in chosen]  # floor 2: a ranking's places are all said (RANK_RULE)
    chosen |= set(added)
    by_id = {f.id: f for f in computed.result.facts}
    no_value = {i for i in main if i in by_id and by_id[i].value is None}  # symbols: cited as before
    cite = [i for i in dict.fromkeys(computed.main) if i in chosen or i in no_value]
    return Picked(cite_ids=cite, key=facts[reply.key - 1].id, added=added), ""
