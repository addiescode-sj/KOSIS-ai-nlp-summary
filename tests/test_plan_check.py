"""T3-112 (PlanPolicy.plan_check): a computed answer checked by one model call, the model's own plan once when it fails.

The tables are made up (가상 데이터), held in memory, and the model is a mock that answers by the prompt it is sent.
What must hold: "off" is the behaviour before it (no check call, the same answer); "shadow" checks and changes nothing;
"on" with a passing check keeps the answer; a failing check gets the model's plan, used when its own check passes and
otherwise the first answer with a fixed caveat; a check that cannot be made passes; a rules' plan refused for its
classes is planned once by the model, a missing value is not.
"""

from __future__ import annotations

import json

import pytest

from kosis_chat.analyze import plan_check, write
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import PlanPolicy
from test_pick import CERT, TRADE, table

COOK = "2031년 요리사는 몇 명이야?"
OK = json.dumps({"ok": True, "kind": None, "reason": ""}, ensure_ascii=False)
BAD = json.dumps({"ok": False, "kind": "cell", "reason": "요리사 대신 다른 직종을 읽었습니다."}, ensure_ascii=False)
# the model's own plan: the vet (수의사, code 03) of 2031, all certificates
VET = json.dumps({"steps": [{"id": "v", "op": "select", "item": {"codes": ["T1"]},
                             "dims": {"희망직종별": {"codes": ["03"]}, "인증유무별": {"codes": ["00"]}},
                             "periods": {"kind": "list", "periods": ["2031"]}}],
                  "show": ["v"], "present": "value"}, ensure_ascii=False)


def ask(*checks, plan=VET, question=COOK, **policy):
    """(the answer, the client): the check replies in order (the last one repeated), the model's plan, a sentence."""
    replies = list(checks)

    def say(system, user):
        if system == plan_check.SYSTEM_PROMPT:
            return replies.pop(0) if len(replies) > 1 else replies[0]
        if system == write.SYSTEM_PROMPT:
            return plan
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    bot = StatPipeline(table(TRADE, CERT), client=client, org_id="101",
                       policy=PlanPolicy(fallback="refuse", **policy))
    return bot.ask(question), client


def sent(client, system):
    return [user for s, user in client.calls if s == system]


def cell(answer):
    return answer.stat_answer.result.facts[0].source_ref


def notes(answer):
    return [c.text for c in answer.stat_answer.caveats]


def test_off_is_the_behaviour_before_it():
    off, client = ask(BAD)
    assert not sent(client, plan_check.SYSTEM_PROMPT) and plan_check.DOUBT not in notes(off)
    assert "plan_check" not in off.decision_metadata


def test_shadow_checks_and_changes_nothing():
    off, _ = ask(BAD)
    shadow, client = ask(BAD, plan_check="shadow")
    assert len(sent(client, plan_check.SYSTEM_PROMPT)) == 1 and not sent(client, write.SYSTEM_PROMPT)
    assert shadow.stat_answer.result == off.stat_answer.result
    assert shadow.decision_metadata["plan_check"]["ok"] is False


def test_a_passing_check_keeps_the_answer():
    off, _ = ask(OK)
    on, client = ask(OK, plan_check="on")
    assert len(sent(client, plan_check.SYSTEM_PROMPT)) == 1 and not sent(client, write.SYSTEM_PROMPT)
    assert on.stat_answer.result == off.stat_answer.result and plan_check.DOUBT not in notes(on)


def test_the_check_sees_the_question_the_facts_and_the_table():
    _, client = ask(OK, plan_check="on")
    user = sent(client, plan_check.SYSTEM_PROMPT)[0]
    assert COOK in user and "[읽은 값과 계산]" in user and "요리사" in user and "[시점]" in user


def test_a_failing_check_gets_the_model_plan_when_its_check_passes():
    first, _ = ask(OK)
    on, client = ask(BAD, OK, plan_check="on")
    assert len(sent(client, plan_check.SYSTEM_PROMPT)) == 2 and len(sent(client, write.SYSTEM_PROMPT)) == 1
    assert "[검사]" in sent(client, write.SYSTEM_PROMPT)[0]  # the reason goes to the model's plan as a hint
    assert cell(on) != cell(first) and "|03|" in cell(on)
    assert on.decision_metadata["route"] == "check+llm_plan" and plan_check.DOUBT not in notes(on)


def test_both_failing_keep_the_first_answer_with_a_caveat():
    first, _ = ask(OK)
    on, client = ask(BAD, BAD, plan_check="on")
    assert len(sent(client, plan_check.SYSTEM_PROMPT)) == 2
    assert cell(on) == cell(first) and plan_check.DOUBT in notes(on)
    assert on.decision_metadata["route"].endswith("+check_kept")
    assert not any(ch.isdigit() for ch in plan_check.DOUBT)  # a caveat names no number


def test_a_model_plan_that_does_not_place_keeps_the_first_answer():
    first, _ = ask(OK)
    on, _ = ask(BAD, plan="계획 없음", plan_check="on")
    assert cell(on) == cell(first) and plan_check.DOUBT in notes(on)


def test_a_check_that_cannot_be_made_passes():
    off, _ = ask(OK)
    on, client = ask("검사할 수 없는 답", plan_check="on")
    assert on.stat_answer.result == off.stat_answer.result and not sent(client, write.SYSTEM_PROMPT)
    assert plan_check.DOUBT not in notes(on)


def test_a_fault_while_the_check_is_written_passes(monkeypatch):
    # 12/7 review: only the model call was guarded; a fault building the check's text cost the answer
    off, _ = ask(OK)

    def broken(*args, **kwargs):
        raise ValueError("no text")

    monkeypatch.setattr(plan_check, "facts_text", broken)
    on, client = ask(BAD, plan_check="on")
    assert on.stat_answer.result == off.stat_answer.result and not sent(client, plan_check.SYSTEM_PROMPT)
    assert on.decision_metadata["plan_check"]["status"] == "error"


def test_check_reply_parsing_and_hint():
    client = MockClient(lambda system, user: BAD)
    reply, call, meta = plan_check.check(COOK, plan="p", facts="f", table="t",
                                         llm=ModelAccess(client=lambda: client, model_name=lambda: "mock"))
    assert reply.ok is False and reply.kind == "cell" and call.attributes["check.ok"] == "false"
    assert meta["status"] == "ok" and "[검사]" in plan_check.hint(reply)


@pytest.mark.parametrize("mode, expected", [("off", "off"), ("always", "on"), ("on", "on")])
def test_parts_of_a_chain_are_not_checked(mode, expected):
    from kosis_chat.pipeline import _part_policy

    part = _part_policy(PlanPolicy(plan_check="on", table_rewrite=mode))
    assert part.plan_check == "off" and part.table_rewrite == expected


def test_the_policy_records_the_switch():
    assert PlanPolicy().plan_check == "off" and PlanPolicy(plan_check="shadow").record()["plan_check"] == "shadow"
    assert "plan_shape" not in PlanPolicy.model_fields  # T3-112: removed (T3-95)


def test_always_rewrite_is_shown_to_the_check():
    """T3-112 table_rewrite "always": a question the rules read whole is rewritten too; the checker sees the rewrite."""
    from kosis_chat.analyze import table_rewrite

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": "2031년 '요리사'의 '응답자 수'"}, ensure_ascii=False)
        if system == plan_check.SYSTEM_PROMPT:
            return OK
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    bot = StatPipeline(table(TRADE, CERT), client=client, org_id="101",
                       policy=PlanPolicy(fallback="refuse", plan_check="on", table_rewrite="always"))
    answer = bot.ask(COOK)
    assert len(sent(client, table_rewrite.SYSTEM_PROMPT)) == 1
    assert "[표의 말로 다시 쓴 질문]" in sent(client, plan_check.SYSTEM_PROMPT)[0]
    assert answer.stat_answer.outcome == "answered"


# 12/7 prompt audit (the owner chose items 5, 6 and the three input fixes)

def test_a_cell_of_another_scope_fails_even_as_the_nearest_name():
    """Item 5: the rule no longer lets "the nearest name" pass; a wider, narrower or partial cell is a problem."""
    prompt = plan_check.SYSTEM_PROMPT
    assert "가장 가까운 이름을 읽은 것" not in prompt
    assert "1인 가구" in prompt and "20~24세" in prompt and "가장 가까운 칸을 읽었더라도 문제" in prompt
    # 12/7 review: the rewrite prompt's own example (남자 → '남편' in a table of couples) is not a failure here
    assert "부부를 세는 표의 남편·아내" in prompt and "판정은 [질문]에 대해" in prompt
    assert "서울특별시" in prompt  # a name that only differs is still fine


def test_the_checker_sees_today_or_that_it_is_not_set():
    from datetime import date

    said = plan_check.user_prompt(COOK, plan="p", facts="f", table="t", today=date(2031, 6, 1))
    assert said.startswith("[오늘] 2031-06-01")
    assert "정해지지 않음" in plan_check.user_prompt(COOK, plan="p", facts="f", table="t")
    _, client = ask(OK, plan_check="on", today=date(2032, 1, 2))
    assert "[오늘] 2032-01-02" in sent(client, plan_check.SYSTEM_PROMPT)[0]


def test_the_answer_facts_come_first_and_are_marked():
    from types import SimpleNamespace as F

    facts = [F(id=i, dims={"x": i}, period="2031", value=1, raw=None, unit="", derivation=None, note=None)
             for i in ("f1", "f2", "f3")]
    text = plan_check.facts_text(facts, main=["f3"])
    assert text.splitlines()[0].startswith("- (답) f3") and "(참고) f1" in text
    assert "(답)" not in plan_check.facts_text(facts)  # per_table / chain facts carry no marks
    _, client = ask(OK, plan_check="on")
    assert "(답) " in sent(client, plan_check.SYSTEM_PROMPT)[0]


def test_what_a_check_said_has_its_own_heading_in_the_model_plan():
    block = write.hints_block(["남자", plan_check.hint(plan_check.CheckReply(ok=False, kind="cell", reason="r"))])
    head, review = block.split(write.REVIEW_HEAD)
    assert write.HINTS_HEAD in head and "- 남자" in head and "[검사]" in review and "[검사]" not in head
    assert write.HINTS_HEAD not in write.hints_block([plan_check.refusal_hint("unit_mismatch", "m")])
    _, client = ask(BAD, OK, plan_check="on")
    assert write.REVIEW_HEAD in sent(client, write.SYSTEM_PROMPT)[0]


def test_a_rewrite_that_was_not_used_is_not_shown_to_the_checker():
    """Item 6: a table rewrite the rules' reading rejects (lost: another job) is not the question the checker sees."""
    from kosis_chat.analyze import table_rewrite

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": "2031년 '수의사'의 '응답자 수'"}, ensure_ascii=False)
        if system == plan_check.SYSTEM_PROMPT:
            return OK
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    bot = StatPipeline(table(TRADE, CERT), client=client, org_id="101",
                       policy=PlanPolicy(fallback="refuse", plan_check="on", table_rewrite="always"))
    answer = bot.ask(COOK)
    assert len(sent(client, table_rewrite.SYSTEM_PROMPT)) == 1
    assert "[표의 말로 다시 쓴 질문]" not in sent(client, plan_check.SYSTEM_PROMPT)[0]
    assert "|03|" not in cell(answer)  # the rules' reading (요리사) answers
