"""T3-128 (PlanPolicy.check_claims): a failed check whose reason claims a place or an order among the answer's own
ranked candidates is compared with the ranking code computed.

The checker is told not to judge the table's numbers (analyze/plan_check.py), yet it sometimes fails a ranking on a
claim about them ("the third is B, not A"). Code holds every candidate's value (Computed.ranks), so such a claim can be
settled without the model. A wrong answer must never pass because of this, so the reading is narrow:

- refuted: the reason is made only of such claims (every clause is a claim the values contradict, or says again
  which candidate the answer picked), each claim names two candidates of the ranking, neither is a total, and the
  direction it is counted in is said (많/높/크/적/낮/작, 가장, 최저 ...) and is the direction the ranking was made in.
  The caller passes the check (check.final "pass:claim_refuted").
- confirmed: a claim agrees with the values. The failure stands.
- unverified: anything else in the reason (another fault named beside the claim, a name that is not a candidate, a
  total, a tie, no direction word, a negated or hedged claim, a place past the ranking). The failure stands, recorded.
- none: the reason makes no claim on two candidates. The failure stands.

Two forms are read: "<ordinal> … <direction> … <A>(이/가) 아닌|아니라|아니고 <B>" (a place; B right after the
negation) and "<A>(이/가/은/는) <B>보다 (더) 많/크/높/적/작/낮" (an order, not followed by a negation). Parentheses are
dropped first ("(또는 다른 지역)" is a hedge, not a claim). No table, place or sentence is named here: the names come
from the ranking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kosis_chat.prepare.index import is_total

# the kinds of a failed check this applies to (shape, condition, period, missing_step and ratio_direction are about
# what was computed, not about the values: left as they are)
KINDS = frozenset({"cell", "formula", "other"})

REFUTED, CONFIRMED, UNVERIFIED, NONE = "refuted", "confirmed", "unverified", "none"

_PAREN = re.compile(r"\([^()]*\)")
_WORDS = {"첫": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}
_ORDINAL = re.compile(r"(?P<digit>\d+)\s*(?:번\s*째|위)|(?P<word>첫|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:번\s*)?째"
                      r"|(?P<top>가장|제일|최다|최고|최대)|(?P<bottom>최저|최소|최하위)")
_MORE = re.compile(r"많|높|크|큰|상위")
_LESS = re.compile(r"적|낮|작|하위")
_NEGATION = re.compile(r"\s*(?:이|가|은|는)?\s*아(?:닌|니라|니고|니며)\s+")
_PARTICLE = re.compile(r"\s*(?:이|가|은|는)\s*")
_THAN = re.compile(r"\s*보다\s*(?:더\s*)?(?P<word>많|크|높|적|작|낮)")
_DENIED = re.compile(r"^[가-힣]{0,3}\s*(?:지\s*(?:않|못)|않|없)")  # "많지 않다", "크지 못한"
# a clause ends at a mark or after a joining ending (…고, …며, …는데/인데, …지만; not the claim's own "아니고")
_CLAUSE = re.compile(r"[.!?;,]|(?<=[고며데만])(?<!아니고)(?<!아니며)\s+")
# a clause that only says again which candidate the answer picked ("3번째로 A를 선택하여 순위를 잘못 매김")
_RESTATED = re.compile(r"선택|골랐|고른|골라|매김|매겼|매긴|답했|제시|꼽")
_HEDGES = re.compile(r"아닌지|일\s*수|가능성|확인")
NEAR = 2  # characters allowed between the negation and the name after it (spaces only)


@dataclass(frozen=True)
class Verdict:
    verdict: str  # refuted | confirmed | unverified | none
    claims: int = 0  # claims read in the reason
    why: str = ""  # one word for the record

    def record(self) -> dict:
        return {"verdict": self.verdict, "claims": self.claims, "why": self.why}


@dataclass(frozen=True)
class _Mention:
    start: int
    end: int
    label: str


def candidates(ranking: list[dict]) -> list[tuple[str, float]] | None:
    """(label, value) of each candidate, in the ranking's order, or None when they cannot be named by one category
    (the dims that differ between candidates are not exactly one, a value is missing, fewer than two)."""
    if len(ranking) < 2:
        return None
    dims = [dict(r.get("dims") or {}) for r in ranking]
    keys = {k for d in dims for k in d}
    varying = [k for k in sorted(keys) if len({d.get(k) for d in dims}) > 1]
    if len(varying) != 1:
        return None
    out = []
    for d, r in zip(dims, ranking):
        label, value = d.get(varying[0]), r.get("value")
        if not label or not isinstance(value, (int, float)):
            return None
        out.append((str(label), float(value)))
    if len({label for label, _ in out}) != len(out):
        return None
    return out


def _aliases(label: str) -> list[str]:
    bare = _PAREN.sub("", label).strip()
    return [a for a in dict.fromkeys([label, bare]) if len(a) >= 2]


def mentions(text: str, labels: list[str]) -> list[_Mention]:
    """The candidates' names in the text, longest first, never overlapping, in text order."""
    found: list[_Mention] = []
    names = sorted(((a, label) for label in labels for a in _aliases(label)), key=lambda p: -len(p[0]))
    for alias, label in names:
        for m in re.finditer(re.escape(alias), text):
            if all(m.end() <= f.start or m.start() >= f.end for f in found):
                found.append(_Mention(m.start(), m.end(), label))
    return sorted(found, key=lambda f: f.start)


def _clean(reason: str) -> str:
    text, before = reason, None
    while text != before:
        before, text = text, _PAREN.sub("", text)
    return text


def _direction(text: str) -> str | None:
    """max / min from the words between an ordinal and the name it places (None: no word, or both)."""
    more, less = _MORE.search(text), _LESS.search(text)
    if more and not less:
        return "max"
    if less and not more:
        return "min"
    return None


def _clauses(text: str) -> list[tuple[int, int]]:
    """(start, end) of each clause with some text in it."""
    out, start = [], 0
    for m in _CLAUSE.finditer(text):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    return [(s, e) for s, e in out if text[s:e].strip()]


def uppers(index, ranking: list[dict]) -> frozenset[str]:
    """The candidates' names that are a total or hold other names of their category (a subtotal, a region over
    others), read from the table's index: a claim naming one is not settled (its place says nothing of the parts)."""
    keys = {k for r in ranking for k in (r.get("dims") or {})}
    out: set[str] = set()
    for key in keys:
        axis = getattr(index, "axes", {}).get(key) if index is not None else None
        if axis is None:
            continue
        held = {p for p in axis.parents.values() if p is not None}
        out |= {label for code, label in axis.labels.items() if code in held or is_total(label)}
    return frozenset(out)


def _upper(label: str, upper: frozenset[str]) -> bool:
    return label in upper or is_total(label)


def judge(reason: str, ranking: list[dict], upper: frozenset[str] = frozenset()) -> Verdict:
    """The verdict on the claims of a failed check's reason, against one computed ranking (Computed.ranks entry:
    {"dims", "value", ...} best first). upper: names that are totals or hold other names (uppers())."""
    named = candidates(ranking)
    if named is None:
        return Verdict(NONE, 0, "no_ranking")
    text = _clean(reason or "")
    labels = [label for label, _ in named]
    value = dict(named)
    found = mentions(text, labels)
    made = "max" if named[0][1] >= named[-1][1] else "min"  # the order the ranking was made in
    verdicts: list[str] = []
    claimed: set[int] = set()  # the clauses that hold a claim
    clauses = _clauses(text)

    def clause_of(at: int) -> int:
        return next(i for i, (s, e) in enumerate(clauses) if s <= at <= e) if clauses else 0

    for i, a in enumerate(found):
        negation = _NEGATION.match(text, a.end)
        if negation:
            after = [m for m in found[i + 1:] if negation.end() <= m.start <= negation.end() + NEAR]
            place = _place_claim(text, a, clauses[clause_of(a.start)][0] if clauses else 0)
            claimed.add(clause_of(a.start))
            if not after or place is None:
                verdicts.append(UNVERIFIED)
                continue
            n, direction = place
            verdicts.append(_settle_place(named, value, made, n, direction, a.label, after[0].label, upper))
            continue
        if i + 1 < len(found):
            b = found[i + 1]
            particle = _PARTICLE.fullmatch(text, a.end, b.start)
            than = _THAN.match(text, b.end)
            if particle and than:
                claimed.add(clause_of(a.start))
                if _DENIED.match(text[than.end():than.end() + 8]):
                    verdicts.append(UNVERIFIED)
                    continue
                more = than.group("word") in ("많", "크", "높")
                verdicts.append(_settle_order(value, a.label, b.label, more, upper))
    if not verdicts:
        return Verdict(NONE, 0, "no_claim")
    if CONFIRMED in verdicts:
        return Verdict(CONFIRMED, len(verdicts), "agrees")
    if not all(v == REFUTED for v in verdicts):
        return Verdict(UNVERIFIED, len(verdicts), "unsettled")
    if _HEDGES.search(text):
        return Verdict(UNVERIFIED, len(verdicts), "hedged")
    # every other clause must only say again what the answer picked: another fault beside the claim keeps the failure
    for n, (s, e) in enumerate(clauses):
        if n in claimed:
            continue
        part = text[s:e]
        if not (_RESTATED.search(part) and mentions(part, labels)) and not _RESTATED.fullmatch(part.strip()):
            return Verdict(UNVERIFIED, len(verdicts), "other_clause")
    return Verdict(REFUTED, len(verdicts), "contradicted")


def _place_claim(text: str, a: _Mention, start: int) -> tuple[int, str | None] | None:
    """(place, direction) of a place claim on name a, read in a's clause; None when the clause has no ordinal."""
    ordinals = list(_ORDINAL.finditer(text, start, a.start))
    if not ordinals:
        return None
    o = ordinals[-1]
    between = text[o.end():a.start]
    if o.group("digit"):
        return int(o.group("digit")), _direction(between)
    if o.group("word"):
        return _WORDS[o.group("word")], _direction(between)
    if o.group("bottom"):
        return 1, "min"
    return 1, _direction(between)  # 가장 많은 / 가장 적은: the word after it says which end


def _settle_place(named, value: dict, made: str, n: int, direction: str | None, a: str, b: str,
                  upper: frozenset[str] = frozenset()) -> str:
    """'the n-th (in direction) is b, not a'. Only in the direction the ranking was made in, said in words."""
    if direction is None or direction != made or n < 1 or n > len(named) or _upper(a, upper) or _upper(b, upper):
        return UNVERIFIED
    order = [label for label, _ in named]  # the ranking's own order, best first in its direction
    values = [v for _, v in named]
    if value[a] == value[b] or values.count(values[n - 1]) > 1:  # a tie: places are not fixed
        return UNVERIFIED
    if order[n - 1] == b:
        return CONFIRMED
    if order[n - 1] == a:
        return REFUTED
    return UNVERIFIED


def _settle_order(value: dict, a: str, b: str, more: bool, upper: frozenset[str] = frozenset()) -> str:
    """'a is more (or less) than b'."""
    if value[a] == value[b] or _upper(a, upper) or _upper(b, upper):
        return UNVERIFIED
    return CONFIRMED if (value[a] > value[b]) == more else REFUTED


__all__ = ["CONFIRMED", "KINDS", "NONE", "REFUTED", "UNVERIFIED", "Verdict", "candidates", "judge", "mentions", "uppers"]
