"""T3-112 (PlanPolicy.plan_check): whether a computed answer answers the question, judged by one model call.

The checker sees what a reader of the answer would need to judge it: the question as asked, the question rewritten in
the table's names (T3-104, when there is one), the plan (its kind and what it reads), the facts it read and computed
(labels, period, value, unit, derivation) and the table's names (the categories with the codes read, the names nearest
to the question and the totals; the periods; the units). It writes no number: a verdict (ok), a kind and a reason. The
reason goes to the model's own plan as a hint and onto the span, never into the answer (Caveat text is code's: DOUBT).

A check that cannot be made (no key, a failed call, a reply that does not parse, any error) passes: a fault here costs
no answer (the caller records it).

12/7 prompt audit: a cell of another scope (wider, narrower, part of what was asked, only similar) fails even when it
is the nearest the table has; the checker sees today's date (or that "작년" means the table's latest period), the
answer's facts apart from the context facts, and only a table rewrite that was used. What it says goes to the model's
plan under its own heading (REVIEW_HEAD in analyze/write.py), not among the conditions the rules could not read.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Literal

from pydantic import BaseModel

from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_OK
from kosis_chat.schemas.resources import LLMKeyMissing
from kosis_chat.schemas.state import LLMCall

SPAN = "analyze.plan_check"
MAX_TOKENS = 800  # T3-116: was 400 (a reply cut short did not parse: the check passed)
PLAN_CHARS = 1800  # the plan as written, cut (a long plan is mostly its codes)
FACTS_SHOWN = 40  # facts listed (a ranking or a series can read many cells)
# the caveat said when the first answer is given after its check and the model's plan both failed (no number in it)
DOUBT = "계산 방식이 질문과 맞는지 자동 검사에서 확인되지 않았습니다. 값을 해석할 때 유의해 주세요."

Kind = Literal["cell", "condition", "period", "shape", "ratio_direction", "missing_step", "formula", "other"]

SYSTEM_PROMPT = """당신은 통계 답변 검사기입니다. 코드가 [표]에서 값을 읽고 계산한 결과가 사용자의 [질문]에 맞게 답하는지 판정합니다.
숫자를 새로 계산하거나 쓰지 않습니다. 값이 맞는지(표의 숫자 자체)는 보지 않고, 질문이 묻는 것을 읽었고 질문이 묻는 계산을 했는지만 봅니다.

보는 것
- cell: 질문이 묻는 대상·항목과 다른 칸을 읽음(다른 지역, 다른 항목, 합계 대신 일부 등)
- condition: 질문의 조건(성별, 연령, 제외, 범위 등)을 빠뜨리거나 다른 값으로 읽음
- period: 질문이 말한 시점과 다른 시점을 읽음
- shape: 답의 모양이 질문과 다름(비율·비중을 묻는데 값만 읽음, 비교를 묻는데 순위로 답함, 순위를 다른 분류로 매김 등)
- ratio_direction: 비율·배수의 분자와 분모가 뒤바뀜
- missing_step: 마지막 계산(차이, 비교, 합, 증감률 등)이 빠짐
- formula: 계산식이 질문이 묻는 계산과 다름
- other: 그 밖에 질문에 답하지 못함

이름이 다를 때
- 뜻이 같고 이름만 다른 것은 문제가 아닙니다: 행정구역의 정식 이름(서울 → 서울특별시), 같은 뜻의 통계 용어(아기 수 → 출생아 수), 부부를 세는 표의 남편·아내(남자·여자와 같은 뜻), 띄어쓰기·표현·단위 표기 차이.
- [표의 말로 다시 쓴 질문]은 계산이 읽은 문장으로, 참고만 합니다. 판정은 [질문]에 대해 합니다.
- 뜻의 범위가 다른 칸은 문제입니다(cell 또는 condition): 질문보다 넓은 칸(하위 항목을 물었는데 상위 합계), 질문보다 좁은 칸(전체 가구를 물었는데 1인 가구만), 일부만 담은 칸(20대를 물었는데 20~24세만), 뜻이 비슷하기만 한 칸. 표에 질문의 범위와 같은 칸이 없어서 가장 가까운 칸을 읽었더라도 문제입니다.

시점
- [오늘]이 있으면 "올해·작년·N년 전"은 그 날짜 기준 연도입니다. [오늘]이 "정해지지 않음"이면 "올해·작년"은 표의 최신 시점 기준으로 읽은 것이 맞습니다.
- 질문이 시점을 말하지 않았으면 표의 최신 시점을 읽은 것이 맞습니다.

읽은 값
- (답)은 답으로 내는 값, (참고)는 답 옆에 함께 보이는 값(다른 가정, 더 최근 시점 등)입니다. 판정은 (답)으로 합니다. (참고) 값의 시점·칸은 문제로 보지 않습니다.

판정
- 위 문제가 분명할 때만 ok=false로 합니다. 확실하지 않으면 ok=true로 합니다.
- reason에는 무엇이 질문과 다른지 한 문장으로 쓰고, 숫자 값은 쓰지 않습니다(이름·시점은 써도 됩니다).

출력: 설명 없이 JSON 객체 하나 {"ok": true 또는 false, "kind": "위 종류 하나 또는 null", "reason": "한 문장"}"""


class CheckReply(BaseModel):
    ok: bool = True
    kind: Kind | None = None
    reason: str = ""


# T3-120 R2/R7 (PlanPolicy.check_asked): what the question asks, written by the checker before its verdict. A closed set
# of operations: code compares them with the blocks that make the answer (analyze/asked_match.py); no number is written.
Op = Literal["lookup", "sum", "avg", "diff", "change_rate", "ratio", "share", "rank", "find_first", "find_last", "trend"]
Shape = Literal["value", "period", "category", "list", "percent", "multiple"]


class Asked(BaseModel):
    ops: list[Op] = []
    answer: Shape | None = None
    n: int | None = None  # how many places a ranking asks for
    whole: str | None = None  # the whole of a share, as the question names it
    needs: list[str] = []  # the amounts the answer needs, as the question names them
    metrics: list[str] = []  # the measures the question asks, as it names them (12/8)


class CheckReplyAsked(BaseModel):
    """CheckReply with what was asked first (a class of its own: the schema is part of the prompt, so the checker's
    prompt with check_asked "off" stays as it was)."""
    asked: Asked = Asked()
    ok: bool = True
    kind: Kind | None = None
    reason: str = ""

    def verdict(self) -> CheckReply:
        return CheckReply(ok=self.ok, kind=self.kind, reason=self.reason)


ASKED_PROMPT = SYSTEM_PROMPT.replace(
    "출력: 설명 없이 JSON 객체 하나 {\"ok\": true 또는 false, \"kind\": \"위 종류 하나 또는 null\", \"reason\": \"한 문장\"}",
    """먼저 asked에 질문이 묻는 것을 적고, 그다음 판정합니다.
- ops: 질문이 묻는 계산(여럿이면 모두). lookup(값 하나 읽기), sum(여러 값의 합), avg(평균), diff(차이), change_rate(증감률),
  ratio(두 값의 배수), share(전체에 대한 비율·비중·퍼센트), rank(순위·상위·가장), find_first(조건을 처음 만족한 시점·대상),
  find_last(조건을 마지막으로 만족한 시점·대상), trend(여러 시점의 흐름)
- answer: 답의 모양. value(값), period(시점), category(대상 이름), list(여러 값), percent(퍼센트), multiple(배수)
- n: 순위가 몇 곳을 묻는지(없으면 null). whole: 비율의 전체(분모)를 질문의 말로(없으면 null). needs: 답에 필요한 양을 질문의 말로.
- metrics: 질문이 묻는 지표(값의 이름)를 질문의 말로. 지표가 여럿이면 모두.
- 숫자 값은 쓰지 않습니다.

출력: 설명 없이 JSON 객체 하나 {"asked": {"ops": [...], "answer": "...", "n": null, "whole": null, "needs": [...], "metrics": [...]}, "ok": true 또는 false, "kind": "위 종류 하나 또는 null", "reason": "한 문장"}""")


def facts_text(facts, main: list[str] | None = None) -> str:
    """One line per fact: id, labels, period, value and unit, and how it was computed. main (Computed.main): the facts
    the answer gives are listed first and marked (답), the others (참고), so a cut list keeps the answer's facts and a
    context fact's period is not read as the answer's. None: no marks (per_table / chain facts)."""
    facts = list(facts)
    if main is not None:
        first = set(main)
        facts = [f for f in facts if f.id in first] + [f for f in facts if f.id not in first]
    lines = []
    for f in facts[:FACTS_SHOWN]:
        labels = ", ".join(f"{k}={v}" for k, v in (f.dims or {}).items())
        value = f.raw if f.value is None else f.value
        how = f" = {f.derivation}" if f.derivation else ""
        note = f" ({f.note})" if f.note else ""
        role = "" if main is None else ("(답) " if f.id in first else "(참고) ")
        lines.append(f"- {role}{f.id}: [{labels}] {f.period or ''} {value}{f.unit or ''}{how}{note}".replace("  ", " "))
    more = len(facts) - FACTS_SHOWN
    if more > 0:
        lines.append(f"- … 그 밖에 {more}개")
    return "\n".join(lines) or "(없음)"


def plan_text(kind: str | None, plan) -> str:
    """The plan's kind and what it reads, as the model of the plan wrote it or as the rules built it (cut)."""
    try:
        body = plan.model_dump(mode="json", exclude_none=True) if hasattr(plan, "model_dump") else plan
        written = json.dumps(body, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001  a plan that does not dump is shown by its repr
        written = repr(plan)
    return f"유형: {kind or '값'}\n{written[:PLAN_CHARS]}"


def user_prompt(question: str, *, plan: str, facts: str, table: str, rewrite: str | None = None,
                today: date | None = None) -> str:
    """today (PlanPolicy.today, STAT_TODAY): the date "작년" was counted from; None = the table's latest period."""
    said = f"\n\n[표의 말로 다시 쓴 질문]\n{rewrite}" if rewrite and rewrite.strip() != question.strip() else ""
    day = today.isoformat() if today is not None else "정해지지 않음(올해·작년은 표의 최신 시점 기준)"
    return (f"[오늘] {day}\n\n[질문]\n{question}{said}\n\n[계획]\n{plan}\n\n[읽은 값과 계산]\n{facts}"
            f"\n\n[표]\n{table}")


def check(question: str, *, plan: str, facts: str, table: str, llm: ModelAccess, rewrite: str | None = None,
          today: date | None = None, called: bool = False, span: str = SPAN,
          asked: bool = False) -> tuple[CheckReply | None, LLMCall | None, dict]:
    """(the verdict or None when no check could be made, the call or None, what happened). None passes.
    asked (T3-120, PlanPolicy.check_asked not "off"): the checker writes what the question asks first (ASKED_PROMPT,
    CheckReplyAsked); it is in meta["asked"] and on the span (check.asked), the verdict is returned as a CheckReply."""
    user = user_prompt(question, plan=plan, facts=facts, table=table, rewrite=rewrite, today=today)
    system, schema = (ASKED_PROMPT, CheckReplyAsked) if asked else (SYSTEM_PROMPT, CheckReply)
    try:
        result, call = llm.ask(span, system, user, schema, called=called, max_tokens=MAX_TOKENS)
    except LLMKeyMissing:
        return None, None, {"status": "no_key"}
    except Exception as exc:  # noqa: BLE001  recorded, never raised
        return None, None, {"status": "error", "error": type(exc).__name__}
    if result.status != STATUS_OK:
        return None, call, {"status": result.status}
    reply = result.value.verdict() if asked else result.value
    meta = {"status": "ok", "ok": reply.ok, "kind": reply.kind, "reason": reply.reason[:300]}
    attributes = {"check.ok": str(reply.ok).lower(), "check.kind": reply.kind or "", "check.reason": reply.reason[:300]}
    if asked:
        meta["asked"] = result.value.asked.model_dump()
        attributes["check.asked"] = json.dumps(meta["asked"], ensure_ascii=False)[:600]
    return reply, call.model_copy(update={"attributes": {**call.attributes, **attributes}}), meta


def hint(reply: CheckReply) -> str:
    """What the model that writes its own plan is told of a failed check."""
    return f"[검사] 앞서 계산한 답이 질문과 맞지 않았습니다({reply.kind or 'other'}): {reply.reason} 질문이 묻는 칸과 계산으로 계획을 다시 세웁니다."


def match_hint(missing: list[str]) -> str:
    """T3-120: what code found missing when it compared what was asked with the plan (asked_match), for the replan."""
    return f"[대조] 질문이 묻는 계산 중 계획에 없는 것: {', '.join(missing)}. 그 계산을 하는 블록을 넣고 show에 넣습니다."


def refusal_hint(reason: str, message: str | None) -> str:
    """What the model is told when the rules' plan was refused by the calculation (T3-112)."""
    return f"[계산 거절] 규칙이 세운 계획을 계산이 거절했습니다({reason}): {message or ''} 표의 분류·단위에 맞게 계획을 세웁니다."


__all__ = ["ASKED_PROMPT", "DOUBT", "MAX_TOKENS", "SPAN", "SYSTEM_PROMPT", "Asked", "CheckReply", "CheckReplyAsked",
           "check", "facts_text", "hint", "match_hint", "plan_text", "refusal_hint", "user_prompt"]
