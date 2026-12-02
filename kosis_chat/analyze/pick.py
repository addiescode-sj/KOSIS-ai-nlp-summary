"""analyze-pick-v1 (T3-83, T3-86): the question's words the rules could not read, paired with names of the table.

The rules match a name by its letters, so what is said in another form of the words ("찾아본" for '찾아보았음', "재봉사"
for '재봉공', "안 한" for '없음') leaves a category at its total, a ranking over the wrong category or an item unchosen.
Given the question's words nothing accounts for (leftover, from analyze/confidence.py), this module

  candidates  lists the names the words may mean, the closest first: the values of each category left at its total, the
              categories a ranking may be over (RANK_KEY) and the items (ITEM_AXIS) when the rules left those open;
  sure        takes the values code alone can decide (one label of the same root, the same side of a negation);
  user_message, parse_reply
              ask the model for the rest: a number per word, 0 for none (at most one call, pick_values);
  apply       checks every pair again and writes the ones that stand into the plan;
  rewrite     the question with the paired words put in the table's own names, for the rules to read again;
  reread      the plan read from that sentence, when it says what the pairs say and nothing else changed.

A pair that does not stand, a call that fails and a reply of the wrong form leave the plan as it was, and every word
left without a pair stays in `signals`: a condition is in the plan or is said to be unread. No number of the table is
read or written here. No label, category or question is known by name: the word lists below are facts of the language
(negation, endings, joining words). A share and a question that leaves a part out are never touched: there a word may
say what is left out or what the whole is, not a value of another category.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

from pydantic import ConfigDict, Field, RootModel, SkipValidation

from kosis_chat.analyze import confidence, prompts, rules
from kosis_chat.analyze.rules import PERIOD_AXIS
from kosis_chat.analyze.schemas import Confidence, Plan, Signal
from kosis_chat.judge.question import ITEM_AXIS, TableIndex, is_total, squash, total_stem
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_FORMAT_ERROR, STATUS_OK, LLMClient, LLMResult
from kosis_chat.llm.structured import extract_json
from kosis_chat.schemas.resources import LLMKeyMissing
from kosis_chat.schemas.state import LLMCall
from kosis_chat.shared.boundary import BoundaryModel
from kosis_chat.shared.labels import NATION_AXIS, SEX_NAMES, TEN_GROUP, interval_bounds
from kosis_chat.shared.patterns import BOTH_SEXES, EXCLUDE, candidate_nouns

PROMPT_FILE = "analyze-pick-v1.md"
VERSION = prompts.version(PROMPT_FILE)
SYSTEM_PROMPT = prompts.load(PROMPT_FILE)
SPAN = "analyze.llm_pick"
LIMIT = 20  # names listed per section: all of one that has no more than this, else the closest ones
MAX_TOKENS = 128  # the reply's cap: one number per word
LONG_LABEL = 40  # a label of this many characters or more is not written into the sentence (nor one with a comma)
COMMON_FROM = 4  # a word in more than half of a category's labels tells none of them apart (of this many labels or more)
PATTERNS_KEPT = frozenset({"shr", "excl", "plan"})  # plan shapes not touched: what is the whole depends on every category
RANK_KEY = "순위"  # the section of the categories a ranking may be over (a key of candidates(), not a category)

Kind = Literal["value", "rank", "item"]
KINDS: tuple[Kind, ...] = ("value", "rank", "item")  # what may be picked (PlanPolicy.cond_fill "values": the values only)


class Choice(BoundaryModel):
    """One name offered (a label; of the rank section a category). words: the unread words it shares a stem with; score:
    how much it shares (0: none); same: a shared stem is the whole root of both words and the label says nothing else
    the question does not; agrees: it is on the question's side of a negation; joined: a shared word is one of two said
    side by side; ranked: a shared word names what the question ranks."""

    model_config = ConfigDict(frozen=True)

    code: str
    label: str
    words: SkipValidation[tuple[str, ...]] = ()
    score: int = 0
    same: bool = False
    agrees: bool = True
    joined: bool = False
    ranked: bool = False


class AxisChoices(BoundaryModel):
    """One section offered: the values of a category left at its total, the categories a ranking may be over, or the
    items; the closest first. total: the code the plan leaves a category at ("" for the other sections). over: the
    category the plan ranks now. left: names not offered."""

    model_config = ConfigDict(frozen=True)

    axis: str
    kind: Kind = "value"
    total: str = ""
    choices: SkipValidation[tuple[Choice, ...]] = ()
    over: bool = False
    left: int = 0


class Pair(BoundaryModel):
    """Words of the question (_Word.text; () when a section was chosen without one) and the name chosen for them: the
    section (a category, RANK_KEY or ITEM_AXIS) and its code (a category's name for RANK_KEY)."""

    model_config = ConfigDict(frozen=True)

    key: str
    code: str
    words: SkipValidation[tuple[str, ...]] = ()
    by: Literal["code", "model"] = "model"


class Picked(BoundaryModel):
    """A pair written into the plan. kind "value" | "item": codes[axis] = [code]; "rank": over = axis (code and label are
    its name). phrases: the words as the question writes them; written: they are the table's name in `sentence`."""

    model_config = ConfigDict(frozen=True)

    axis: str
    code: str
    label: str
    by: Literal["code", "model"]
    kind: Kind = "value"
    words: SkipValidation[tuple[str, ...]] = ()
    phrases: SkipValidation[tuple[str, ...]] = ()
    written: bool = False


class Applied(BoundaryModel):
    """apply()'s outcome. refused: section -> why its pair was not written (REASONS); signals: the words still unread, as
    the signal confidence.doubt_texts says (at most one, of kind "condition"); left_open: the sections other than values
    (RANK_KEY, ITEM_AXIS) the rules left open that no pair settled; sentence: the question with the paired words in the
    table's names (rewrite), None when there is none. refused_words: of the unread words, the ones of a refused pair;
    negated: of them, the ones the question negates ("결혼을 안 한"); ranked: the words that name what the question ranks (no
    condition, so never said as one)."""

    plan: SkipValidation[Plan]
    picked: SkipValidation[tuple[Picked, ...]] = ()
    refused: SkipValidation[dict[str, str]] = Field(default_factory=dict)
    refused_words: SkipValidation[tuple[str, ...]] = ()
    negated: SkipValidation[tuple[str, ...]] = ()
    ranked: SkipValidation[tuple[str, ...]] = ()
    signals: SkipValidation[tuple[Signal, ...]] = ()
    left_open: SkipValidation[tuple[str, ...]] = ()
    sentence: str | None = None


class PickOut(Applied):
    """pick_values()'s outcome. route "picked": plan holds what was paired (build it again); "kept": plan is the one
    given. calls: the model call made (none, or one); meta: the decision_metadata entry "pick" ({} when there was nothing
    to read, so the record of such a question does not change)."""

    calls: SkipValidation[list[LLMCall]] = Field(default_factory=list)
    meta: SkipValidation[dict[str, Any]] = Field(default_factory=dict)
    route: Literal["picked", "kept"] = "kept"


REASONS = ("fixed", "unknown", "negation", "several", "range", "unsupported", "elsewhere", "common")


# ---------------------------------------------------------------- words: stems

_TOKEN = re.compile(r"[0-9A-Za-z가-힣]+")
_NOT_HANGUL = re.compile(r"[^가-힣]+")
_PARTICLE = re.compile(r"(?<=[가-힣]{2})(?:으로부터|로부터|에서는|에서의|에서|에게|으로|까지|부터|이랑|하고|보다|처럼|마다|이나|"
                       r"은|는|이|가|을|를|의|에|도|만|와|과|랑|로|나)$")
# Endings of a verb and of its noun form, and the helping verb 보다 ("찾아보았음", "찾아본", "찾아보지"): cut off while
# two characters are left, so the forms of one verb meet at one root.
_ENDING = re.compile(r"(?:하였음|하였던|했었던|했음|했던|하는|하던|하여|하고|하지|하|한|함|할|해|되었음|됐음|되는|되던|된|됨|될|"
                     r"았었음|었었음|았음|었음|였음|았던|었던|였던|음|던|는|은|지|봤음|봤던|본|볼|봄|보는|보던|보)$")
_JOINING_VOWEL = re.compile(r"(?<=[가-힣]{2})[아어]$")  # what is left of "찾아보-" without its helping verb
# A suffix for a person or a job, and the one of a describing noun ("재봉사" / "재봉공", "경제적"): cut off once. The
# doers are the ones that name one job by another suffix; the rest may change what is meant ('생산직', '생산자').
_SUFFIX = re.compile(r"(?<=[가-힣]{2})[사자공원인직생가적]$")
_DOERS = "사자공원가"
_GENERIC = frozenset({"사람", "사람들", "경우", "인원", "분들", "이들", "해당", "대상", "응답", "응답자",
                      "다른", "이런", "그런", "저런"})
_BOUND_NOUN = re.compile(r"^[곳것분이수때중데해](?:은|는|이|가|을|를|의|에|도|만|로|과|와|에서)?$")  # "곳은": says nothing by itself
_ASKING = re.compile(r"^(?:뭐|뭘|뭔|누구|누가)")  # beside confidence._FUNCTION
_HOW_MANY = re.compile(r"몇\s*$")  # before a counting word ("몇 명이야")
_LIST = re.compile(r"[,·/;∙ㆍ]|\s및\s|\s또는\s")  # a label that names several things side by side
_OTHERS = re.compile(r"기타|그\s*외|그\s*밖|이외|제외|(?<![가-힣])외(?![가-힣])")  # a label of what is left over


# ponytail: a pure function of one word (a str, not a table object), bounded; words repeat across tables.
@lru_cache(maxsize=32768)
def _parts(word: str) -> tuple[str, str]:
    """(root, the suffix cut off it or '')."""
    text = _PARTICLE.sub("", _NOT_HANGUL.sub("", word))
    if len(text) < 2:
        return "", ""
    while True:
        cut = _ENDING.sub("", text)
        if cut == text or len(cut) < 2:
            break
        text = cut
    text = _JOINING_VOWEL.sub("", text) if len(text) > 2 else text
    cut = _SUFFIX.sub("", text)
    return cut, text[len(cut):]


def root(word: str) -> str:
    """The part of a word its forms share: particles, verb endings and one person suffix cut off, two characters or
    more kept. '' when the word has fewer than two Hangul characters."""
    return _parts(word)[0]


def _same(word: str, token: str) -> bool:
    """Two words of one root whose suffixes are the same, or both name who does it ("재봉사", '재봉공'); a word with a
    suffix beside one without ('배관공' for "배관") may mean another thing."""
    (a, x), (b, y) = _parts(word), _parts(token)
    return a == b and (x == y or bool(x and y and x in _DOERS and y in _DOERS))


@dataclass(frozen=True)
class _Overlap:
    length: int
    at_word: int  # where the shared piece starts in the word's root
    at_token: int
    same: bool  # two forms of one word (_same)


# ponytail: a pure function of two words (str), bounded; called for every word pair of a question and a label.
@lru_cache(maxsize=65536)
def _overlap(word: str, token: str) -> _Overlap | None:
    """What two words share: a common start of two characters or more that is at least half of the word's root, or one
    root inside the other. None when they share nothing."""
    a, b = root(word), root(token)
    if not a or not b:
        return None
    n, same = 0, _same(word, token)
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    found = [_Overlap(n, 0, 0, same)] if n >= 2 and 2 * n >= len(a) else []
    if a in b:
        found.append(_Overlap(len(a), 0, b.find(a), same))
    elif b in a:
        found.append(_Overlap(len(b), a.find(b), 0, False))
    return max(found, key=lambda o: o.length, default=None)


# ---------------------------------------------------------------- words: negation

_NEG_ADVERB = re.compile(r"^(?:전혀|거의|아무|아무것|아무런|아예|결코|별로|아직|한번)도?$")  # said beside a negation
_LIGHT = re.compile(r"^(?:하|한|했|해|할|함|되|된|됐|됨)")  # a light verb: the noun before it carries the meaning
_LIGHT_STEM = re.compile(r"^(?:하|되)지(?:는|도|를)?$")
_AFTER = re.compile(r"^(?:않|못하|못한|못했|못함|아닌|아님|아니(?!면))")  # negates the word before it
_JOINED = re.compile(r"^(?:안|못)(?:하|한|했|해|할|함|되|된|됐|됨)")
_LEAVES_OUT = re.compile(r"^(?:제외|이외)")
_NO_NEGATION = re.compile(r"(?:상관|관계|틀림|끊임|빠짐)없|못지않")  # no negation of what is said
_REGARDLESS = frozenset({"상관이", "관계가", "상관", "관계"})
_PREFIXES = "미비무불"  # a negating prefix ('미취업', '비임금근로자'), read as one only beside the word it negates
_NOT_PREFIXED = frozenset({"미만", "미만인", "비율", "비중"})


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int
    negated: bool = False
    marker: bool = False  # a negating word itself ('없음', '않은', '안')
    since: int = 0  # negated: where the words that say so start and end in the text, this one's included
    until: int = 0


# ponytail: a pure function of one text (a question or a label, str), bounded; not keyed by a table.
@lru_cache(maxsize=4096)
def _tokens(text: str) -> tuple[_Token, ...]:
    """The words of a question or a label, each with whether the text negates it: by a word before it ("안 찾은"),
    after it ("찾지 않은", "수입이 없는", "수입을 전혀 안 한") or inside it ("찾지않음")."""
    out = [_Token(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]

    def before(i: int) -> int | None:
        j = i - 1
        while j >= 0 and _NEG_ADVERB.match(out[j].text):
            j -= 1
        return j if j >= 0 else None

    def negate(i: int | None, by: int, first: int | None = None) -> None:
        if i is not None:
            since = out[i if first is None else min(i, first)].start
            out[i] = replace(out[i], negated=True, since=since, until=out[by].end)

    def mark(i: int) -> None:
        out[i] = replace(out[i], marker=True)

    for i, token in enumerate(tuple(out)):
        t = token.text
        if t in ("안", "못"):
            if i + 1 < len(out):
                mark(i)
                negate(i + 1, i + 1, first=i)
                if _LIGHT.match(out[i + 1].text):
                    mark(i + 1)
                    negate(before(i), i + 1)
        elif _AFTER.match(t) or _LEAVES_OUT.match(t):
            mark(i)
            j = before(i)
            negate(j, i)
            if j is not None and _LIGHT_STEM.match(out[j].text):
                mark(j)
                negate(before(j), i)
        elif "없" in t and not _NO_NEGATION.search(t):
            j = before(i)
            if t.startswith("없"):
                if j is not None and out[j].text in _REGARDLESS:
                    continue
                mark(i)
                negate(j, i)
            else:
                negate(i, i)
        elif _JOINED.match(t):
            mark(i)
            negate(before(i), i)
        elif ("않" in t or "지못" in t) and not _NO_NEGATION.search(t):
            negate(i, i)
    return tuple(out)


def _content(tokens: Iterable[_Token]) -> list[_Token]:
    """The words that say something: no negating word, no adverb beside one, no word for people or cases in general."""
    return [t for t in tokens if not t.marker and not _NEG_ADVERB.match(t.text)
            and _PARTICLE.sub("", t.text) not in _GENERIC]


def _says_not(text: str) -> bool:
    """The text negates something, in a word of its own (no prefix)."""
    return any(t.negated or t.marker for t in _tokens(text))


def _negations(text: str) -> int:
    """How many times the text negates something."""
    return len({t.until for t in _tokens(text) if t.negated}) or int(_says_not(text))


def _maybe_not(label: str) -> bool:
    """A word of the label may carry a negating prefix ('미혼', '무직')."""
    return any(len(t.text) >= 2 and t.text[0] in _PREFIXES and t.text not in _NOT_PREFIXED for t in _tokens(label))


def _pair_agrees(said: _Token, named: _Token, shared: _Overlap) -> bool:
    """A question's word and a label's word of one stem are on the same side: both negated, or neither. A prefix on
    one of them alone ("임금근로자" beside '비임금근로자') negates that one."""
    q = said.negated != (shared.at_word == 1 and said.text[0] in _PREFIXES)
    n = named.negated != (shared.at_token == 1 and named.text[0] in _PREFIXES)
    return q == n


def _agrees(question: str, label: str, words: Sequence[_Word], axis_says_not: bool) -> bool:
    """The label is on the question's side of a negation.

    Words of one stem must be on the same side. A negated word of the label the question has no word for needs a
    question that negates something. A label that negates nothing is not for a question whose only unread words are
    negated (or are not this label's) when the category has a label that does negate ('있음' for "없는")."""
    said = _content(_tokens(question))
    named = _tokens(label)
    unpaired = False  # a negation of the label no word of the question stands for
    for token in named:
        if token.marker:
            continue
        pairs = [(q, o) for q in said if (o := _overlap(q.text, token.text)) is not None]
        if pairs and not any(_pair_agrees(q, token, o) for q, o in pairs):
            return False
        unpaired = unpaired or (token.negated and not pairs)
    only_marker = any(t.marker for t in named) and not any(t.negated for t in named)  # '없음', '아니오'
    if (unpaired or only_marker) and not _says_not(question):
        return False
    negated = [w for w in words if w.negated]
    if negated and axis_says_not and not _says_not(label) and not _maybe_not(label):
        content = [t.text for t in named if not t.marker]
        return any(_overlap(w.text, t) for w in words for t in content if not w.negated)
    return True


# ---------------------------------------------------------------- the words to read


@dataclass(frozen=True)
class _Word:
    text: str  # squashed
    negated: bool = False
    joined: bool = False  # said side by side with another unread word ("재봉사와 목수")
    phrase: str = ""  # as the question says it, its negating word included
    extra: bool = False  # a word the rules account for, offered as a key only: not unread when it has no pair
    ranked: bool = False  # names what the question ranks


_AND = re.compile(r"(?:와|과|랑|이랑|하고|나|이나)$")
_AND_WORD = frozenset({"및", "또는", "혹은", "그리고"})
_AND_MARK = re.compile(r"^\s*[,·/&]\s*$")


_MULTIPLE = re.compile(r"^(?:십억|백만|천만|억|조|만|천|백|십)(?=[가-힣])")  # of a unit ('천명')


def _measure_word(word: str, index: TableIndex, plan: Plan) -> bool:
    """The word names what the plan measures already: it is a part of every item the plan may read (the ones it names,
    else all of them: a word that tells items apart is no such word), or their one unit, or how many of it ("건수", 건).
    The table's title is confidence.unexplained_words' own check."""
    items = index.axes[ITEM_AXIS].labels if ITEM_AXIS in index.axes else {}
    codes = [c for c in plan.codes.get(ITEM_AXIS, []) if c in items] or list(items)
    names = [squash(items[c]) for c in codes]
    units = {unit for c in codes for unit, _ in index.measures.get((ITEM_AXIS, c), ()) if unit} or set(index.units)
    forms = {f for unit in units for f in (squash(unit), _MULTIPLE.sub("", squash(unit)))}
    return (bool(names) and all(word in n for n in names)) or (
        len(units) == 1 and (word in forms or word.removesuffix("수") in forms))


def _sexes_word(word: str, index: TableIndex, plan: Plan) -> bool:
    """The word says both sexes in one ("남녀", shared BOTH_SEXES) and the plan names both (as rules._unsaid reads it)."""
    both = BOTH_SEXES.search(plan.question)
    return both is not None and word in squash(both.group(0)) and any(
        len(codes) >= 2 and {squash(index.axes[n].labels[c]) for c in codes} <= set(SEX_NAMES)
        for n, codes in plan.codes.items() if n in index.axes and set(codes) <= set(index.axes[n].labels))


def _period_word(word: str, plan: Plan) -> bool:
    """The word is what is left of a year or a month the plan reads, without its number ("2020년부터" -> "년부터"): the
    counting word with a particle (rules._COUNTED, as rules._unsaid reads it). A period it does not read stays."""
    if not (word[0] in "년월" and (rules._COUNTED.match(word) or _PARTICLE.sub("", "기간" + word[1:]) == "기간")):
        return False
    said = [int(m.group(1)) for m in re.finditer(rf"(\d+)\s*{re.escape(word)}", plan.question)]
    periods = [re.sub(r"\D", "", p) for p in (*plan.periods, *(p for group in plan.groups for p in group))]
    read = {int(p[:4]) if word[0] == "년" else int(p[4:6]) for p in periods if len(p) >= (4 if word[0] == "년" else 6)}
    return bool(said) and set(said) <= read


def leftover_of(graded: Confidence, index: TableIndex | None = None, plan: Plan | None = None) -> list[str]:
    """The words of a graded plan (confidence.grade_plan) to look for: the ones nothing accounts for, the ones of a
    describing clause no label was found for, and a kind of category's words the plan left at its total. With the plan
    and its table: not one nothing accounts for that says what the plan has read already, its measure, both sexes
    or a period (no condition, so not worth a call)."""
    words = list(graded.unexplained)
    if index is not None and plan is not None:
        words = [w for w in words if not (_measure_word(w, index, plan) or _sexes_word(w, index, plan) or _period_word(w, plan))]
    for signal in graded.signals:
        if signal.kind == "condition" or (signal.code == "S1" and signal.kind.endswith("_defaulted")):
            words += signal.words
    return list(dict.fromkeys(words))


def _bare(text: str) -> str:
    return _PARTICLE.sub("", _NOT_HANGUL.sub("", text))


def _says_something(token: _Token) -> bool:
    """A word of two characters or more that is no word a question is asked with, no bound noun and no negating word."""
    word = _bare(token.text)
    return (len(word) >= 2 and not token.marker and word not in _GENERIC and not _BOUND_NOUN.match(token.text)
            and not _NEG_ADVERB.match(token.text) and not _ASKING.match(word) and not confidence._FUNCTION.match(word))


def _negated_unread(question: str, index: TableIndex, plan: Plan) -> list[str]:
    """The words the question negates that no code of the plan stands for: a negation no rule read ("수입을 안 한",
    where 수입 alone is a word of the table and so counts as explained)."""
    chosen = [t for name, codes in plan.codes.items() if name in index.axes
              for c in codes if c in index.axes[name].labels for t in _tokens(index.axes[name].labels[c])]
    out = []
    for token in _content(_tokens(question)):
        if not token.negated or not _says_something(token):
            continue
        read = [(t, o) for t in chosen if not t.marker and (o := _overlap(token.text, t.text)) is not None]
        if not any(_pair_agrees(token, t, o) for t, o in read):
            out.append(_bare(token.text))
    return out


def _ranked_phrases(question: str) -> list[list[_Token]]:
    """The head of each noun phrase a ranking question names its candidates by (shared candidate_nouns): its word a
    particle closes, else its last one ("가장 많은 이동 규모는" -> 규모는). None of a word for anything ("것은", "곳은")."""
    tokens = _tokens(question)
    out = []
    for noun in candidate_nouns(question):
        i = next((i for i, t in enumerate(tokens) if squash(question[t.start:]).startswith(noun)), None)
        head: _Token | None = None
        for token in tokens[i: i + 3] if i is not None else ():
            if not _says_something(token):
                break
            head = token
            if _PARTICLE.search(token.text):
                break
        if head is not None and [head] not in out:
            out.append([head])
    return out


def _named_phrases(question: str, names: Iterable[str]) -> list[list[_Token]]:
    """Runs of words side by side that share a stem with one name ("이동 규모" with '이동규모별')."""
    tokens = _tokens(question)
    out = []
    for name in names:
        stem = _stem(name)
        run: list[_Token] = []
        for token in (*tokens, None):
            if token is not None and _says_something(token) and _overlap(token.text, stem) is not None:
                run.append(token)
                continue
            if run and run not in out:
                out.append(run)
            run = []
    return out


def _words(question: str, index: TableIndex, plan: Plan, leftover: Iterable[str],
           ranked: Iterable[list[_Token]] = (), extra: Iterable[_Token] = ()) -> list[_Word]:
    """The words to read: the leftover ones (no adverb of a negation, no word for people in general) and the negated
    ones no code stands for, each with how the question says it, in question order. ranked: phrases that name a
    category, one word each (in place of the leftover words in them); extra: other words that may be a key."""
    tokens = _tokens(question)
    said = [*leftover, *_negated_unread(question, index, plan)]
    texts = list(dict.fromkeys(w for w in (_NOT_HANGUL.sub("", s) for s in said)
                               if root(w) and w not in _GENERIC and not _NEG_ADVERB.match(w) and not _ASKING.match(w)))
    at = {w: i for w in texts for i, t in reversed(list(enumerate(tokens))) if w in _NOT_HANGUL.sub("", t.text)}
    texts = [w for w in texts if w not in at or not (
        tokens[at[w]].marker or _BOUND_NOUN.match(tokens[at[w]].text) or _HOW_MANY.search(question[:tokens[at[w]].start]))]
    places = {at[w] for w in texts if w in at}

    def joins(i: int, j: int) -> bool:
        between = question[tokens[i].end: tokens[j].start]
        return bool(_AND.search(tokens[i].text) and j == i + 1 or _AND_MARK.match(between)
                    or (j == i + 2 and tokens[i + 1].text in _AND_WORD))

    out: list[tuple[int, _Word]] = []
    taken: set[int] = set()
    for run in ranked:
        where = [tokens.index(t) for t in run]
        if taken & set(where):
            continue
        taken |= set(where)
        bare = _PARTICLE.sub("", run[-1].text)
        phrase = question[run[0].start: run[-1].start + len(bare)]
        out.append((where[0], _Word(squash(phrase), any(t.negated for t in run), phrase=phrase,
                                    extra=not places & set(where), ranked=True)))
    for w in texts:
        i = at.get(w)
        if i is None:
            out.append((len(tokens), _Word(w, phrase=w)))
            continue
        if i in taken:
            continue
        taken.add(i)
        token = tokens[i]
        joined = any(joins(*sorted((i, j))) for j in places if 0 < abs(i - j) <= 2)
        phrase = question[token.since: token.until] if token.negated else w
        out.append((i, _Word(w, token.negated, joined, phrase)))
    for token in extra:
        i = tokens.index(token)
        if i not in taken:
            taken.add(i)
            bare = _PARTICLE.sub("", token.text)
            out.append((i, _Word(squash(bare), token.negated, phrase=bare, extra=True)))
    return [w for _, w in sorted(out, key=lambda pair: pair[0])]


# ---------------------------------------------------------------- the names to choose from


def _touched(question: str, plan: Plan) -> bool:
    """The plan is one whose categories may be narrowed (the module's docstring)."""
    if plan.type == "extreme":
        if rules.SHARE_WORDS.search(question):
            return False
    elif plan.type not in ("value", "trend", "compare") or plan.over is not None:
        return False
    return not plan.pairs and plan.pattern not in PATTERNS_KEPT and not EXCLUDE.search(question)


def open_axes(plan: Plan, index: TableIndex, *, over_too: bool = False) -> dict[str, str]:
    """The categories the plan leaves at their total, each with the total's code: none a rule named a code of, ranks
    over (unless over_too), adds up (a ten group) or gave a default other than the total. The items too, when they have
    a total."""
    out = {}
    for name, axis in index.axes.items():
        total = rules._total(index, name)
        if total is None or len(axis.labels) < 2 or plan.codes.get(name) or name == plan.group:
            continue
        if name == plan.over and not over_too:
            continue
        if any(name in pair for pair in plan.pairs) or rules._defaulted(plan, axis) not in (None, total):
            continue
        out[name] = total
    return out


def _stem(name: str) -> str:
    """A category's name without its brackets and 별 ('이동규모별' -> '이동규모')."""
    stem = squash(re.sub(r"\([^)]*\)", "", name))
    return stem[:-1] if stem.endswith("별") else stem


_REGION_SAID = re.compile(r"어디|지역|시\s*도(?!하|해)|시\s*군|자치구|행정구역|(?<![가-힣])곳|권역|도시")
_NATION_SAID = re.compile(r"나라|국가")


def _ranks_named(question: str, index: TableIndex, name: str) -> bool:
    """The question names the category a ranking is over: its stem, a candidate noun that names it, or a word for
    places when it is one of regions or nations."""
    stem = _stem(name)
    if len(stem) >= 2 and stem in squash(question):
        return True
    if index.axes[name].regional and _REGION_SAID.search(question):
        return True
    if NATION_AXIS.search(name) and _NATION_SAID.search(question):
        return True
    return any(rules._names_axis(noun, name) for noun in candidate_nouns(question))


def rank_axes(question: str, index: TableIndex, plan: Plan, leftover: Iterable[str] = ()) -> list[str]:
    """The categories a ranking may be over when the rules' choice is open: none was chosen, or the one chosen is not
    named in the question while another is, or while a word of it is one nothing accounts for (it may name another).
    [] when it is settled: no ranking, a period ranked, the candidates named one by one, or only one category to rank."""
    if plan.type != "extreme" or plan.candidates or plan.over == PERIOD_AXIS:
        return []
    out = [n for n in index.axes if n != ITEM_AXIS and not plan.codes.get(n) and n != plan.group
           and len(rules._pool(index, n)) >= 2]
    if plan.over is None or "over" in plan.unresolved:
        return out
    if plan.over not in out or len(out) < 2 or _ranks_named(question, index, plan.over):
        return []
    others = [n for n in out if n != plan.over]
    said = any(_ranks_named(question, index, n) for n in others) or bool(_named_phrases(question, others))
    return out if said or _words(question, index, plan, leftover) else []


def open_items(plan: Plan, index: TableIndex) -> list[str]:
    """The items to choose one of: all of them when the plan names none and they have no total, or the ones the rules
    narrowed them to and left open (Plan.unresolved). [] when the item is settled (the judge's default too) or ranked over."""
    if ITEM_AXIS not in index.axes or len(index.axes[ITEM_AXIS].labels) < 2 or plan.over == ITEM_AXIS:
        return []
    named = plan.codes.get(ITEM_AXIS, [])
    left = any(u.split(":")[0].strip() == ITEM_AXIS for u in plan.unresolved)
    if len(named) == 1 or (named and not left):
        return []
    if named:
        return list(named)
    settled = rules._total(index, ITEM_AXIS) is not None or rules._defaulted(plan, index.axes[ITEM_AXIS]) is not None
    return [] if settled else list(index.axes[ITEM_AXIS].labels)


def _labels(index: TableIndex, name: str, total: str) -> list[str]:
    """The codes a category offers: no total, and only what is measured as the total is (a pick must not change what
    the answer counts). Of the items, only ones with the one measure the total has."""
    axis = index.axes[name]
    whole = index.measures.get((name, total), set())
    out = []
    for code, label in axis.labels.items():
        core = squash(label)
        if code == total or not core or core == "소계" or (is_total(label) and total_stem(label) is None):
            continue
        measured = index.measures.get((name, code), set())
        if name == ITEM_AXIS and (len(whole) != 1 or measured != whole):
            continue
        if whole and measured and not whole & measured:
            continue
        out.append(code)
    return out


def _places(index: TableIndex, name: str) -> bool:
    """The category is one of regions or nations."""
    return (index.axes[name].regional or bool(NATION_AXIS.search(name))
            or name in confidence.axis_kinds(index)["region"])


def _unsaid_numbers(label: str, question: str) -> bool:
    return bool(set(re.findall(r"\d+", label)) - set(re.findall(r"\d+", question)))


def _plain(label: str, hits: set[str], said: list[_Token], question: str) -> bool:
    """The part of the label the words hit says nothing else: every other word of it is one the question says too."""
    if _OTHERS.search(label) or _unsaid_numbers(label, question):
        return False
    for part in _LIST.split(label):
        texts = [t for t in _tokens(part) if not t.marker]
        if any(t.text in hits for t in texts):
            return all(t.text in hits or any(_overlap(q.text, t.text) for q in said) for t in texts)
    return False


def _scored(question: str, names: Mapping[str, str], words: Sequence[_Word]) -> tuple[list[Choice], set[str]]:
    """(every name (code -> label) with what the words share with it, in table order; the words that tell the names
    apart no more than their total does: "common" below). Of more than LIMIT names, only the ones that share
    something."""
    said = _content(_tokens(question))
    shared: dict[str, dict[str, tuple[str, _Overlap]]] = {}  # code -> word -> (the label's word, what they share)
    for code, label in names.items():
        for w in words:
            best = max(((t.text, o) for t in _tokens(label) if not t.marker
                        and (o := _overlap(w.text, t.text)) is not None),
                       key=lambda hit: (hit[1].length, hit[1].same), default=None)
            if best is not None:
                shared.setdefault(code, {})[w.text] = best
    axis_says_not = any(_says_not(label) for label in names.values())
    agrees = {c: _agrees(question, label, words, axis_says_not) for c, label in names.items()
              if len(names) <= LIMIT or c in shared or _near(label, words)}
    # common: a word shared by every label on the question's side, or by more than half of a category of some size
    count = Counter(w for hits in shared.values() for w in hits)
    side = [c for c in agrees if agrees[c]]
    common = {w for w, n in count.items() if (len(names) >= COMMON_FROM and 2 * n > len(names))
              or (len(names) <= LIMIT and len(side) > 1 and all(w in shared.get(c, {}) for c in side))}
    joined = {w.text for w in words if w.joined}
    ranked = {w.text for w in words if w.ranked}
    out = []
    for code in agrees:
        label = names[code].strip()
        hits = {w: hit for w, hit in shared.get(code, {}).items() if w not in common}
        same = {token for token, o in hits.values() if o.same}
        out.append(Choice(
            code=code, label=label, words=tuple(w.text for w in words if w.text in hits),
            score=sum(o.length + o.same for _, o in hits.values()),
            same=bool(same) and _plain(label, same, said, question),
            agrees=agrees[code],
            joined=any(w in joined for w in hits),
            ranked=any(w in ranked for w in hits)))
    return out, common


def _near(label: str, words: Sequence[_Word]) -> int:
    """How many pairs of characters the label shares with the words (to fill up a long category's list)."""
    text = squash(label)
    pairs = {w.text[i:i + 2] for w in words for i in range(len(w.text) - 1)}
    return sum(p in text for p in pairs)


@dataclass(frozen=True)
class _Section:
    """One section before it is cut to what is offered: every name with its score, and how many names it has."""

    key: str
    kind: Kind
    total: str
    choices: list[Choice]
    common: set[str]
    size: int
    places: bool = False
    over: bool = False


@dataclass(frozen=True)
class _Reading:
    words: list[_Word]
    sections: dict[str, _Section]


def _read(question: str, index: TableIndex, plan: Plan, leftover: Iterable[str],
          kinds: Collection[Kind] = KINDS) -> _Reading:
    """The words of the question to read and the sections of the table's names for them. kinds: the sections wanted; a
    word that names what is ranked is known as one (never a value) even when the ranking's section is not."""
    leftover = list(leftover)
    if not _touched(question, plan):
        return _Reading(_words(question, index, plan, leftover), {})
    ranks, items = rank_axes(question, index, plan, leftover), open_items(plan, index) if "item" in kinds else []
    rank_wanted = bool(ranks) and "rank" in kinds
    item_labels = {c: index.axes[ITEM_AXIS].labels[c] for c in items}
    phrases = [*_named_phrases(question, ranks), *_ranked_phrases(question)] if ranks else []
    extra = [t for t in _tokens(question) if _says_something(t)
             and any(_overlap(t.text, n.text) for label in item_labels.values() for n in _tokens(label))]
    words = _words(question, index, plan, leftover, phrases, extra)
    unread = [w for w in words if not w.extra]
    sections: dict[str, _Section] = {}
    if unread and "value" in kinds:
        for name, total in open_axes(plan, index, over_too=rank_wanted).items():
            names = {c: index.axes[name].labels[c] for c in _labels(index, name, total)}
            choices, common = _scored(question, names, unread)
            sections[name] = _Section(name, "value", total, choices, common, len(names), _places(index, name),
                                      name == plan.over)
    if rank_wanted and RANK_KEY not in index.axes:
        choices = [Choice(code=n, label=n, words=tuple(w.text for w in words if _overlap(w.text, _stem(n))),
                          score=max((o.length for w in words if (o := _overlap(w.text, _stem(n)))), default=0))
                   for n in ranks]
        sections[RANK_KEY] = _Section(RANK_KEY, "rank", "", choices, set(), len(ranks))
    if items:
        choices, common = _scored(question, item_labels, words)
        sections[ITEM_AXIS] = _Section(ITEM_AXIS, "item", "", choices, common, len(items))
    return _Reading(words, sections)


def _offer(reading: _Reading) -> dict[str, AxisChoices]:
    out: dict[str, AxisChoices] = {}
    for key, s in reading.sections.items():
        # sorted is stable: the table's order within
        listed = sorted(s.choices, key=lambda c: (-c.score, not c.agrees, -_near(c.label, reading.words)))[:LIMIT]
        if s.places and s.kind == "value":  # a place is named, not described: only labels a word shares a stem with
            listed = [c for c in listed if c.score]
        if listed:
            out[key] = AxisChoices(axis=key, kind=s.kind, total=s.total, choices=tuple(listed), over=s.over,
                                   left=s.size - len(listed))
    return out


def candidates(question: str, index: TableIndex, plan: Plan, leftover: Iterable[str], *,
               kinds: Collection[Kind] = KINDS) -> dict[str, AxisChoices]:
    """What the question's unread words may mean, by section, the closest names first: for each category the plan leaves
    at its total its values (when there is a word to read), the categories the ranking may be over (RANK_KEY), the items
    (ITEM_AXIS). All of a section of LIMIT names or fewer, else the LIMIT closest (none close: the section is left out).
    {} when there is nothing to choose or the plan is one that is not touched. Plan.unresolved is read: give a plan the
    rules could not place with what they could not decide."""
    return _offer(_read(question, index, plan, leftover, kinds))


def sure(found: Mapping[str, AxisChoices]) -> dict[str, str]:
    """Category -> code of what code alone decides: the one label of its category that shares a stem with the words on
    the question's side, by a whole root and with nothing else said; its words are not close to another section's names,
    not said side by side with another word and not what the question ranks. Values only."""
    out = {}
    for name, axis in found.items():
        hits = [c for c in axis.choices if c.score and c.agrees]
        if axis.kind != "value" or axis.over or len(hits) != 1 or not hits[0].same or hits[0].joined or hits[0].ranked:
            continue
        elsewhere = {w for other, a in found.items() if other != name for c in a.choices for w in c.words}
        if not elsewhere & set(hits[0].words):
            out[name] = hits[0].code
    return out


# ---------------------------------------------------------------- the model's choice


def _names(index: TableIndex, name: str, codes: Sequence[str]) -> list[str]:
    """The labels; one the category has more than once is told apart by its parent's name."""
    if name not in index.axes:  # the rank section: the categories' own names
        return list(codes)
    axis = index.axes[name]
    same = Counter(squash(label) for label in axis.labels.values())
    out = []
    for code in codes:
        label, parent = axis.labels[code].strip(), axis.parents.get(code)
        out.append(f"{axis.labels[parent].strip()} > {label}" if parent in axis.labels and same[squash(label)] > 1 else label)
    return out


def numbered(found: Mapping[str, AxisChoices]) -> dict[int, tuple[str, Choice]]:
    """Number -> (section, name): one running number over the sections, values first, then the ranking, the items."""
    order = sorted(found, key=lambda k: ("value", "rank", "item").index(found[k].kind))
    return dict(enumerate(((key, choice) for key in order for choice in found[key].choices), start=1))


_HEADS: dict[str, str] = {"value": "[값] (합계로 둔 분류)", "rank": "[순위 축]", "item": "[항목]"}


def user_message(question: str, index: TableIndex, plan: Plan, found: Mapping[str, AxisChoices],
                 words: Sequence[str]) -> str:
    """The user message: the question, what is settled, the words to pair and the numbered names of each section."""
    settled = "; ".join(f"{n}: {', '.join(_names(index, n, [c for c in cs if c in index.axes[n].labels]))}"
                        for n, cs in plan.codes.items() if cs and n in index.axes and n not in found)
    ranked = "" if RANK_KEY in found or plan.over is None else f", 순위 축={plan.over}"
    blocks: dict[str, list[str]] = {}
    by_key: dict[str, list[tuple[int, Choice]]] = {}
    for number, (key, choice) in numbered(found).items():
        by_key.setdefault(key, []).append((number, choice))
    for key, listed in by_key.items():
        names = _names(index, key, [c.code for _, c in listed])
        line = " | ".join(f"{number}={name}" for (number, _), name in zip(listed, names))
        line += f" (외 {found[key].left}개 생략)" if found[key].left else ""
        blocks.setdefault(found[key].kind, []).append(f"- {key}: {line}" if found[key].kind == "value" else f"- {line}")
    return (f"[질문]\n{question}\n\n[표]\n{index.table.meta.tbl_nm}\n\n"
            f"[이미 정해진 것]\n유형={plan.type or '미정'}{ranked}, 분류={settled or '없음'}\n\n"
            "[짝지을 말]\n" + (", ".join(f"'{w}'" for w in words) or "없음") + "\n\n"
            + "\n\n".join(_HEADS[kind] + "\n" + "\n".join(lines) for kind, lines in blocks.items()))


class PickReply(RootModel[dict[str, Any]]):
    """The reply as it came: any JSON object (parse_reply reads it). Never refused, so no format retry is asked."""


def _number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and re.fullmatch(r"\s*\d{1,3}\s*", value):
        return int(value)
    return value if isinstance(value, int) else None


def parse_reply(reply: Mapping[str, Any], found: Mapping[str, AxisChoices], words: Mapping[str, str]
                ) -> tuple[list[Pair], tuple[str, ...], str | None]:
    """(the pairs, the words and sections answered 0, why nothing was taken). words: how a word was shown -> its text.

    A key that is no word shown (nor, for a section it has, RANK_KEY or ITEM_AXIS), a number out of range and a value
    that is no number are left out. A reply that names one key twice, or several numbers for one, is ambiguous: nothing
    of it is taken."""
    keys = {squash(text): text for text in words.values()} | {squash(shown): text for shown, text in words.items()}
    sections = {key for key in (RANK_KEY, ITEM_AXIS) if key in found and found[key].kind != "value"}
    numbers = numbered(found)
    chosen: dict[tuple[str, str], list[str]] = {}
    none: list[str] = []
    seen: set[str] = set()
    for key, value in reply.items():
        form = squash(str(key))
        word = keys.get(form)
        section = form if word is None and form in sections else None
        if word is None and section is None:
            continue
        name = word or section
        if name in seen or (isinstance(value, (list, tuple, dict)) and len(value) > 1):
            return [], (), "ambiguous"
        seen.add(name)
        number = _number(value)
        if number == 0:
            none.append(name)
        elif number in numbers and (section is None or numbers[number][0] == section):
            target = numbers[number]
            chosen.setdefault((target[0], target[1].code), []).extend([word] if word else [])
    return [Pair(key=key, code=code, words=tuple(ws)) for (key, code), ws in chosen.items()], tuple(none), None


class _OneReply(LLMClient):
    """The client, for a reply that is not asked for again: text that is no JSON object ends the call as a format
    error, where ask_structured would ask once more."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.name = inner.name

    def record_event(self, event: dict[str, Any]) -> None:
        self.inner.record_event(event)

    def limited(self, max_tokens: int) -> LLMClient:
        return _OneReply(self.inner.limited(max_tokens))

    def generate(self, system: str, user: str) -> LLMResult:
        result = self.inner.generate(system, user)
        if result.status != STATUS_OK:
            return result
        try:
            extract_json(result.text)
        except (ValueError, RecursionError) as exc:
            return replace(result, status=STATUS_FORMAT_ERROR, error=f"format: {exc}")
        return result


def ask(question: str, index: TableIndex, plan: Plan, found: Mapping[str, AxisChoices], words: Mapping[str, str],
        llm: ModelAccess, *, called: bool = False, log_chars: int = 0,
        ) -> tuple[list[Pair], tuple[str, ...], LLMCall | None, str]:
    """(the pairs, what was answered 0, the call, its status): one model call, never two. Nothing is paired when the
    call fails, the reply is no JSON object or is ambiguous, or no client can be made (no key: the call is then None).
    log_chars (PlanPolicy.fill_log): how much of the message and of the reply the call's span keeps; 0: none."""
    once = replace(llm, client=lambda: _OneReply(llm.client()))
    user = user_message(question, index, plan, found, list(words))
    try:
        result, call = once.ask(SPAN, SYSTEM_PROMPT, user, PickReply,
                                called=called, max_tokens=MAX_TOKENS, sections=len(found), words=len(words))
    except LLMKeyMissing:
        return [], (), None, "no_key"
    if log_chars:
        said = {"pick.user": user[:log_chars], "pick.output": "\n---\n".join(call.raw)[:log_chars]}
        call = call.model_copy(update={"attributes": {**call.attributes, **said}})
    if result.status != STATUS_OK:
        return [], (), call, result.status
    pairs, none, problem = parse_reply(result.value.root, found, words)
    return pairs, none, call, problem or STATUS_OK


# ---------------------------------------------------------------- the checks, and the plan


def _kin(index: TableIndex, name: str, a: str, b: str) -> bool:
    axis = index.axes[name]
    return a in axis.ancestors(b) or b in axis.ancestors(a)


_SCALE = re.compile(r"\d+\s*(?:세|살)|\d.*(?:이상|이하|미만|초과)")


def _part_of_range(label: str, question: str) -> bool:
    """The label is a step of a numbered scale and the question says a range of it (30대, 65세 이상, 청년) that this
    one step is not: the range is several steps to add up."""
    bounds = interval_bounds(label)
    if not (bounds or _SCALE.search(label)) or not _unsaid_numbers(label, question):
        return False
    tens = [int(m.group(1)) for m in TEN_GROUP.finditer(question)]
    if bounds and any(bounds[:2] == (t, t + 9) for t in tens):
        return False
    return bool(tens or confidence._BOUND.search(question) or confidence._AGE_WORD.search(question))


def _refusal(question: str, index: TableIndex, reading: _Reading, pair: Pair) -> str | None:
    """Why a pair may not be written (REASONS), None when it stands."""
    section = reading.sections[pair.key]
    choice = next((c for c in section.choices if c.code == pair.code), None)
    if choice is None:
        return "unknown"
    said = [w for w in reading.words if w.text in pair.words]
    negative = section.kind != "rank" and (_says_not(choice.label) or _maybe_not(choice.label))
    if not choice.agrees or (any(w.negated for w in said) and not negative):
        return "negation"
    if any(w.joined for w in said) or choice.joined:
        return "several"
    mine = [w for w in said if w.text in choice.words]
    if section.kind != "rank":
        if any(w.ranked and w not in mine for w in said):
            return "elsewhere"  # what is ranked is no value ("어떤 비자")
    elif any(w.ranked for w in reading.words) and not all(w.ranked for w in said):
        return "elsewhere"  # nor is a condition's word what is ranked, when another word says that
    if section.kind == "rank":
        length = max((o.length for w in mine if (o := _overlap(w.text, _stem(choice.code)))), default=0)
        rivals = [o.length for w in said for c in section.choices if c is not choice
                  if (o := _overlap(w.text, _stem(c.code)))]
        return "several" if rivals and max(rivals) >= length else None
    rivals = [c for c in section.choices if c.code != pair.code and c.agrees and c.score and c.score >= choice.score
              and not _kin(index, pair.key, c.code, pair.code)]
    if rivals:
        return "several"
    if said and not mine:
        if all(w.text in section.common for w in said):  # every label shares them: the total says as much
            return "common"
        # a word close to another category's label is not one of this category without a stem of it
        if any(w.text in c.words and c.agrees for w in said for key, other in reading.sections.items()
               if key != pair.key and other.kind == "value" for c in other.choices):
            return "elsewhere"
    if section.kind == "value":
        if _part_of_range(choice.label, question):
            return "range"
        if section.places and not choice.score:  # a word for several places ("수도권") is no one of them
            return "unsupported"
    return None


def apply(plan: Plan, pairs: Iterable[Pair], index: TableIndex, leftover: Iterable[str] = (), *,
          kinds: Collection[Kind] = KINDS) -> Applied:
    """The plan with the pairs that stand, the question rewritten with them, and the words still unread.

    Each pair is checked again here, whoever made it: the section is still open, the name is one it offers, it is on the
    question's side of a negation, no other name is as close and no other word is said beside it (several values to add
    or to compare), a range is not narrowed to one of its steps, a place is said by its name, and a word close to one
    category's label is not taken for another's. Two names for one section are both refused, and so is a value of the
    category that is ranked. A rank pair sets Plan.over (the rules' candidates and "over" among the unresolved go), an
    item pair the item's code (its entry among the unresolved goes). signals: every unread word without a standing
    pair."""
    question = plan.question
    leftover = list(leftover)
    reading = _read(question, index, plan, leftover, kinds)
    pairs = list(pairs)
    refused: dict[str, str] = {}
    names_per_key = Counter(p.key for p in {(p.key, p.code): p for p in pairs}.values())
    stands: list[Pair] = []
    for pair in pairs:
        if pair.key not in reading.sections:
            refused[pair.key] = "fixed" if pair.key in index.axes or pair.key == RANK_KEY else "unknown"
        elif names_per_key[pair.key] > 1:
            refused[pair.key] = "several"
        elif pair.key == RANK_KEY and not pair.words and plan.over is not None and "over" not in plan.unresolved:
            refused[pair.key] = "unsupported"  # no word of the question stands for changing what the rules rank
        elif (reason := _refusal(question, index, reading, pair)) is not None:
            refused[pair.key] = reason
        else:
            stands.append(pair)
    over = next((p.code for p in stands if p.key == RANK_KEY), plan.over)
    for pair in stands:
        if pair.key == over:  # the ranked category keeps every candidate
            refused[pair.key] = "fixed"
    stands = [p for p in stands if p.key not in refused]
    by_text = {w.text: w for w in reading.words}
    picked = []
    for pair in stands:
        section = reading.sections[pair.key]
        choice = next(c for c in section.choices if c.code == pair.code)
        axis = pair.code if section.kind == "rank" else pair.key
        picked.append(Picked(axis=axis, code=pair.code, label=choice.label, by=pair.by, kind=section.kind, words=pair.words,
                             phrases=tuple(by_text[w].phrase for w in pair.words if w in by_text)))
    # read: the words of a pair, and the ones the name written says too ("근로자" beside "봉급" for '임금근로자')
    read = {w for p in picked for w in p.words}
    read |= {w.text for p in picked if p.kind != "rank" for w in reading.words for t in _tokens(p.label)
             if not t.marker and not w.joined and _overlap(w.text, t.text) is not None}
    unread = tuple(dict.fromkeys(w.phrase for w in reading.words if not w.extra and w.text not in read))
    signals = (Signal(code="S2", kind="condition", grade="suspect", words=unread),) if unread else ()
    left_open = tuple(k for k, s in reading.sections.items() if s.kind != "value" and k not in {p.key for p in stands})
    ranked = tuple(x for w in reading.words if w.ranked for x in dict.fromkeys((w.text, w.phrase)))
    bad = {w for pair in pairs if pair.key in refused for w in pair.words} - read
    refused_words = tuple(dict.fromkeys(w.phrase for w in reading.words if w.text in bad and not w.extra and not w.ranked))
    negated = tuple(dict.fromkeys(w.phrase for w in reading.words
                                  if w.negated and w.text not in read and not w.extra and not w.ranked))
    kept = {"refused": refused, "refused_words": refused_words, "negated": negated, "ranked": ranked, "signals": signals}
    if not picked:
        return Applied(plan=plan, left_open=left_open, **kept)
    codes = dict(plan.codes)
    said = dict(plan.said)
    update: dict[str, Any] = {}
    unresolved = list(plan.unresolved)
    for p in picked:
        if p.kind == "rank":
            unresolved = [u for u in unresolved if u != "over"]
            if p.axis != plan.over:
                update |= {"over": p.axis, "candidates": []}
        else:
            codes[p.axis] = [p.code]
            if p.kind == "item":
                unresolved = [u for u in unresolved if u.split(":")[0].strip() != ITEM_AXIS]
    for p in picked:
        # Plan.said is read by the code alone: not written when another category's code is spelled the same
        if p.words and not any(p.code in cs for n, cs in codes.items() if n != p.axis):
            said[p.code] = list(dict.fromkeys([*said.get(p.code, []), *p.words, *(squash(x) for x in p.phrases)]))
    sentence, written = _rewritten(question, picked)
    new = plan.model_copy(update=update | {"codes": codes, "said": said, "unresolved": unresolved})
    if RANK_KEY in left_open:  # the ranking was open for a word that a value or an item now accounts for
        still = [w for w in leftover if _NOT_HANGUL.sub("", w) not in read]
        if not rank_axes(question, index, new, still):
            left_open = tuple(k for k in left_open if k != RANK_KEY)
    return Applied(plan=new, left_open=left_open, sentence=sentence, **kept,
                   picked=tuple(p.model_copy(update={"written": p in written}) for p in picked))


def unread(done: Applied) -> tuple[str, ...]:
    """The words of `signals` that done.plan does not account for: not what it leaves out itself ("요리사를 제외한" of a
    plan that computes the rest: the words say a negation, so they are not among the ones read as a code's)."""
    words = tuple(dict.fromkeys(w for s in done.signals for w in s.words))
    return tuple(w for w in words if not EXCLUDE.search(w)) if done.plan.pattern == "excl" else words


def read_words(done: Applied, words: Iterable[str]) -> list[str]:
    """Of the words that were to be read (PickOut.meta["pick"]["words"]), squashed, the ones a pair or the name written
    says, with how the question writes them: what a grade of done.plan need not look for."""
    left = [squash(w) for s in done.signals for w in s.words]
    said = [w for w in words if not any(w in x for x in left)]
    return list(dict.fromkeys([*said, *(squash(x) for p in done.picked for x in (*p.words, *p.phrases))]))


def doubts(done: Applied, graded: Confidence, *, every: bool = False) -> list[str]:
    """The sentences of care (confidence.doubt_texts) for the conditions the plan does not hold: the signals of `graded`
    (the grade of done.plan) that say one, a describing clause (S2 condition) or a kind of category left at its total (S1
    _defaulted), and the words no signal says of a refused pair or of a negation without a pair ("결혼을 안 한"). Another
    unread word is no condition by itself (it goes to the model's own plan as a hint only), and neither is what is ranked. every (PlanPolicy.confidence not
    "off"): the other signals are said too, as without a pick."""
    ranked = {squash(w) for w in done.ranked}
    left = []
    for s in graded.signals:
        if s.kind == "condition":
            words = tuple(w for w in s.words if squash(w) not in ranked)
            left += [s.model_copy(update={"words": words})] if words else []
        elif every or (s.code == "S1" and s.kind.endswith("_defaulted")):
            left.append(s)
    flagged = {squash(w) for s in graded.signals for w in s.words}
    words = tuple(w for w in dict.fromkeys((*done.refused_words, *done.negated))
                  if w in unread(done) and not any(f in squash(w) or squash(w) in f for f in flagged))
    left += [Signal(code="S2", kind="condition", grade="suspect", words=words)] if words else []
    return confidence.doubt_texts(Confidence(grade="suspect", signals=tuple(left)))


# ---------------------------------------------------------------- the question in the table's names

_BETWEEN = re.compile(r"^(?:으로|에서|이나|은|는|이|가|을|를|의|에|도|로)?\s*$")  # between two words of one pair


def _spans(question: str, phrases: Sequence[str]) -> list[tuple[int, int]] | None:
    """Where the question writes each phrase, from the start of a word; None when one is not there exactly once."""
    out = []
    for phrase in phrases:
        found = [m.start() for m in re.finditer(rf"(?<![0-9A-Za-z가-힣]){re.escape(phrase)}", question)] if phrase else []
        if len(found) != 1:
            return None
        out.append((found[0], found[0] + len(phrase)))
    return sorted(out)


def _rewritten(question: str, pairs: Iterable[Picked]) -> tuple[str | None, list[Picked]]:
    """(the sentence, the pairs written into it); (None, []) when nothing can be written or a check fails."""
    edits: list[tuple[int, int, str]] = []
    written = []
    for p in pairs:
        if len(p.label) >= LONG_LABEL or "," in p.label or not p.phrases:
            continue  # written into the plan as a code only
        spans = _spans(question, p.phrases)
        if spans is None:
            return None, []
        start, end = spans[0]
        for a, b in spans[1:]:
            if b <= end or not _BETWEEN.match(question[end:a]):
                break  # words apart: the name stands for the first of them, the others stay
            end = b
        edits.append((start, end, p.label))
        written.append(p)
    edits.sort()
    if not edits or any(a[1] > b[0] for a, b in zip(edits, edits[1:])):
        return None, []
    out, at = [], 0
    for start, end, label in edits:
        out += [question[at:start], label]
        at = end
    sentence = "".join(out) + question[at:]
    same = (re.findall(r"\d+", sentence) == re.findall(r"\d+", question)
            and confidence._REGION_WORD.findall(sentence) == confidence._REGION_WORD.findall(question)
            and _negations(sentence) == _negations(question))
    return (sentence, written) if same and sentence != question else (None, [])


def rewrite(question: str, pairs: Iterable[Picked], index: TableIndex) -> str | None:
    """The question with each pair's words written as the table's name (a label, or the category's name for a ranking);
    every other character is the question's. None when a word is not in the question exactly once, when the numbers,
    the places or the negations would differ, or when nothing can be written. A long label and one with a comma are not
    written (LONG_LABEL): their pair stays a code of the plan. index: the pairs must be names of its table."""
    pairs = list(pairs)
    for p in pairs:
        if p.axis not in index.axes or (p.kind != "rank" and index.axes[p.axis].labels.get(p.code, "").strip() != p.label):
            return None
    return _rewritten(question, pairs)[0]


def reread(done: Applied, again: Plan) -> Plan | None:
    """The rules' plan of done.sentence (again), with the pairs that were not written into it, when it stands for
    done.plan: the same type, shape, periods and ranking, and the same codes of every category (so the names were read
    as the pairs say, and nothing the rules had settled was lost or added). None otherwise: done.plan answers then."""
    plan = done.plan
    codes = dict(again.codes)
    over, candidates, unresolved = again.over, again.candidates, list(again.unresolved)
    for p in done.picked:
        if p.written:
            continue
        if p.kind == "rank":
            over, candidates = p.axis, []
            unresolved = [u for u in unresolved if u != "over"]
        else:
            codes.setdefault(p.axis, [p.code])
            unresolved = [u for u in unresolved if u.split(":")[0].strip() != p.axis]
    keys = ("type", "pick", "pattern", "groups", "periods", "missing_years", "pairs", "group")
    if any(getattr(again, k) != getattr(plan, k) for k in keys) or over != plan.over or candidates != plan.candidates:
        return None
    if {n: set(cs) for n, cs in codes.items() if cs} != {n: set(cs) for n, cs in plan.codes.items() if cs}:
        return None
    if set(unresolved) - set(plan.unresolved):
        return None
    return again.model_copy(update={"codes": codes, "over": over, "candidates": candidates, "unresolved": unresolved,
                                    "said": {**again.said, **plan.said}})


# ---------------------------------------------------------------- the step


def pick_values(question: str, index: TableIndex, plan: Plan, leftover: Iterable[str], llm: ModelAccess | None, *,
                called: bool = False, kinds: Collection[Kind] = KINDS, log_chars: int = 0,
                made: list[LLMCall] | None = None) -> PickOut:
    """candidates, sure, the model for the rest (at most one call; none with llm None, or when code decided every
    word), apply. plan.question is the question (a plan of another question is an error of the caller); plan.unresolved
    holds what the rules could not decide. kinds: what may be picked. made: the call is added to it as soon as it is
    made, so a caller has it when a later line here fails.

    Side effects: the model call through llm. Nothing else; the plan given is not changed."""
    if plan.question != question:
        raise ValueError("the plan is of another question")
    leftover = list(leftover)
    reading = _read(question, index, plan, leftover, kinds)
    found = _offer(reading)
    if not found and not any(not w.extra for w in reading.words):
        return PickOut(plan=plan)
    by_code = [Pair(key=n, code=code, by="code", words=next(c.words for c in found[n].choices if c.code == code))
               for n, code in sure(found).items()]
    settled = {w for p in by_code for w in p.words}
    asked = {n: a for n, a in found.items() if n not in {p.key for p in by_code}}
    rest = [w for w in reading.words if w.text not in settled]
    if set(kinds) == {"value"}:  # what is ranked is no value (_refusal): shown only when a value offered shares its stem
        shared = {w for a in found.values() for c in a.choices for w in c.words}
        rest = [w for w in rest if not w.extra and (not w.ranked or w.text in shared)]
    pairs: list[Pair] = []
    none: tuple[str, ...] = ()
    calls: list[LLMCall] = []
    status = None
    if asked and llm is not None and (any(not w.extra for w in rest) or any(a.kind != "value" for a in asked.values())):
        pairs, none, call, status = ask(question, index, plan, asked, {w.phrase: w.text for w in rest}, llm, called=called,
                                        log_chars=log_chars)
        calls += [call] if call is not None else []
        if made is not None:
            made += calls
    done = apply(plan, [*by_code, *pairs], index, leftover, kinds=kinds)
    if calls:
        calls[0] = calls[0].model_copy(update={"attributes": {
            **calls[0].attributes, "picked": sum(p.by == "model" for p in done.picked), "refused": len(done.refused)}})
    meta: dict[str, Any] = {"words": [w.text for w in reading.words if not w.extra], "axes": list(found)}
    meta |= {"status": status} if status is not None else {}
    numbers = {(key, choice.code): n for n, (key, choice) in numbered(asked).items()}
    labels = {(key, choice.code): choice.label for key, a in found.items() for choice in a.choices}
    said = [{"words": list(p.words), "axis": p.key, "code": p.code, "label": labels[(p.key, p.code)], "by": p.by}
            | ({"number": numbers[(p.key, p.code)]} if p.by == "model" else {}) for p in [*by_code, *pairs]]
    meta |= {"pairs": said} if said else {}  # every pair as it came, the refused ones too
    meta |= {"picked": [p.model_dump(mode="json") for p in done.picked]} if done.picked else {}
    meta |= {"refused": done.refused} if done.refused else {}
    meta |= {"none": list(none)} if none else {}
    meta |= {"left_open": list(done.left_open)} if done.left_open else {}
    meta |= {"sentence": done.sentence} if done.sentence else {}
    return PickOut(**{name: getattr(done, name) for name in Applied.model_fields}, calls=calls, meta={"pick": meta},
                   route="picked" if done.picked else "kept")


__all__ = ["KINDS", "LIMIT", "LONG_LABEL", "MAX_TOKENS", "PROMPT_FILE", "RANK_KEY", "REASONS", "SPAN", "SYSTEM_PROMPT", "VERSION",
           "Applied", "AxisChoices", "Choice", "Pair", "PickOut", "PickReply", "Picked", "apply", "ask", "candidates",
           "doubts", "leftover_of", "numbered", "open_axes", "open_items", "parse_reply", "pick_values", "rank_axes",
           "read_words", "reread", "rewrite", "root", "sure", "unread", "user_message"]
