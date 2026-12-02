"""T3-91 (PlanPolicy.json_plan): the model's own plan sees the names nearest to the question and is checked by code against
the question, where it is asked for today ("fallback"), right after the judge ("first"), or beside the answer ("shadow").

The tables are made up (가상 데이터), held in memory, and the model is a mock. What must hold: off is the behaviour before
it; shadow changes no answer, no span name and no call count; a plan that leaves a condition of the question at its whole
is no answer, and "first" then refuses instead of falling back to the rules or the chatbot.
"""

from __future__ import annotations

import json

import pytest

from kosis_chat.analyze import fill, plan_guard, rules, write
from kosis_chat.analyze.node import step_plan_write_llm
from kosis_chat.analyze.rules import rule_plan
from kosis_chat.analyze.schemas import Plan, PlanWriteIn
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import PlanPolicy, load_resources
from test_pick import CRAFTS, REGION, SEX, labels, table

HOME = ("가구 구성별", labels("합계", "부부", "부부와 자녀", "조부모"))
PEOPLE = {"items": (("T1", "가구 수"),), "units": {"T1": "가구"}}
ASKED = "2031년 서울 부부 가구는 몇 가구야?"  # the rules place it
OPEN = "2031년 서울과 부산과 강원 가구 비교해줘"  # three targets: the rules leave it open


def select(region="01", home="01", year="2031", step="p"):
    return {"id": step, "op": "select", "item": {"codes": ["T1"]},
            "dims": {"시도별": {"codes": [region]}, "가구 구성별": {"codes": [home]}},
            "periods": {"kind": "list", "periods": [year]}}


def plan_of(*steps, present="value"):
    return json.dumps({"steps": list(steps), "show": [s["id"] for s in steps], "present": present}, ensure_ascii=False)


RIGHT, WHOLE, OTHER = plan_of(select()), plan_of(select(home="00")), plan_of(select(home="02"))


def ask(question=ASKED, plans=(RIGHT,), filled="쓸 수 없는 답", **policy):
    """(the answer, the messages sent for a plan, how often the fill was asked)."""
    left = list(plans)
    sent, fills = [], []

    def say(system, user):
        if system == write.SYSTEM_PROMPT:
            sent.append(user)
            return left.pop(0) if left else "계획 없음"
        if system == fill.SYSTEM_PROMPT:
            fills.append(user)
            return filled
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    bot = StatPipeline(table(REGION, HOME, **PEOPLE), client=MockClient(say), org_id="101", policy=PlanPolicy(**policy))
    return bot.ask(question), sent, fills


def names(answer):
    return [s["name"] for s in answer.decision_metadata["spans"]]


def rules_span(answer):
    return next(s["attributes"] for s in answer.decision_metadata["spans"] if s["name"] == "analyze.rules")


# ---------------------------------------------------------------- the menu


def test_a_long_category_shows_the_names_nearest_to_the_question():
    res = load_resources(table(REGION, CRAFTS))
    question = "2031년 서울 목각공 응답자 수는?"
    empty = Plan(question=question, type=None, codes={}, periods=[])
    line = next(x for x in write.menu_near(question, res.index, empty).split("\n") if x.startswith("- 업종별"))
    n = len(res.index.axes["업종별"].labels)
    assert line.count("=") == fill.MENU_LIMIT and line.endswith(f"(외 {n - fill.MENU_LIMIT}개 생략)")
    assert "목각공" in line and line.index("전체") < line.index("목각공") < line.index("가상업종")
    short = next(x for x in write.menu_near(question, res.index, empty).split("\n") if x.startswith("- 시도별"))
    assert short == "- 시도별: 00=전국, 01=서울특별시, 02=부산광역시, 03=강원도"


def test_the_message_before_it_is_kept_without_near_and_blank():
    res = load_resources(table(REGION, HOME, **PEOPLE))
    rule = rule_plan(ASKED, res.index)
    before = write.user_prompt(ASKED, res.index, rule, layout="v4")
    assert "[규칙으로 찾은 것]" in before and write.menu(res.index, rule) in before
    blank = write.user_prompt(ASKED, res.index, rule, hints=["힌트"], layout="v4", near=True, blank=True)
    assert "[규칙으로 찾은 것]" not in blank and "힌트" not in blank and ASKED in blank


# ---------------------------------------------------------------- the checks


def read(question, **codes):
    return Plan(question=question, type="value", codes=codes, periods=["2031"])


@pytest.mark.parametrize("home, hard, soft", [(["01"], 0, 0), (["00"], 1, 0), ([], 1, 0), (["02"], 0, 1)])
def test_a_name_the_question_says_is_not_left_at_its_whole(home, hard, soft):
    res = load_resources(table(REGION, HOME, **PEOPLE))
    found = plan_guard.guard(ASKED, res.index, rule_plan(ASKED, res.index), read(ASKED, 시도별=["01"], **{"가구 구성별": home}))
    assert (len(found.hard), len(found.soft)) == (hard, soft)


def test_a_kind_of_category_no_label_matched_is_not_left_at_its_whole():
    res = load_resources(table(REGION, SEX))
    question = "2031년 수도권 남자 응답자 수는?"
    found = plan_guard.guard(question, res.index, rule_plan(question, res.index), read(question, 시도별=["00"], 성별=["1"]))
    assert len(found.hard) == 1 and "수도권" in found.hard[0]


def test_the_wholes_of_the_other_categories_are_no_conditions():
    res = load_resources(table(REGION, HOME, **PEOPLE))
    question = "2031년 서울 가구는 몇 가구야?"
    plan = read(question, 시도별=["01"], **{"가구 구성별": ["00"]})
    assert plan_guard.without_wholes(plan, res.index).codes == {"시도별": ["01"]}
    assert plan_guard.guard(question, res.index, rule_plan(question, res.index), plan).hard == []


def written(replies, **kw):
    res = load_resources(table(REGION, HOME, **PEOPLE))
    client = MockClient(list(replies))
    out = step_plan_write_llm(PlanWriteIn(question=ASKED, rule=rule_plan(ASKED, res.index), **kw), res,
                              llm=ModelAccess(client=lambda: client, model_name=lambda: "mock"))
    return out, client


def value(out):
    facts = {f.id: f for f in out.placed.computed.result.facts}
    return facts[out.placed.computed.main[0]].source_ref


def test_without_guard_a_plan_is_taken_as_it_computes():
    out, client = written([WHOLE])
    assert out.route == "placed" and len(client.calls) == 1 and out.doubts == []


@pytest.mark.parametrize("replies, route, calls", [
    ([RIGHT], "placed", 1), ([WHOLE, RIGHT], "placed", 2), ([WHOLE, WHOLE], "failed", 2),
    ([OTHER, OTHER], "placed", 2),  # another code than the rules': said back once, then taken
    ([OTHER, WHOLE], "placed", 2),  # the first one stands: it leaves no condition out
])
def test_a_condition_left_out_is_said_back_and_never_answered(replies, route, calls):
    out, client = written(replies, guard=True)
    assert out.route == route and len(client.calls) == calls
    if route == "placed":
        assert value(out).split("|")[1:3] == ["01", "01" if RIGHT in replies else "02"]
    assert all("guard.hard" in c.attributes for c in out.calls)


def test_what_is_said_back_names_the_condition():
    _, client = written([WHOLE, RIGHT], guard=True)
    assert "부부" in client.calls[1][1].split("[이전 계획의 문제]")[1]


# ---------------------------------------------------------------- off, shadow, fallback, first


def test_off_is_the_behaviour_before():
    answer, sent, fills = ask()
    assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["route"] == "rules"
    assert sent == [] and not any(k.startswith("shadow.") for k in rules_span(answer))


@pytest.mark.parametrize("question, plans", [(ASKED, (OTHER,)), (OPEN, ("계획 없음",) * 6)])
def test_shadow_changes_no_answer_no_span_and_no_count(question, plans):
    off, _, _ = ask(question, plans=(), fallback="refuse")
    shadow, sent, _ = ask(question, plans=plans, fallback="refuse", json_plan="shadow")
    assert shadow.stat_answer == off.stat_answer and names(shadow) == names(off)
    assert shadow.attempts == off.attempts and shadow.usage == off.usage
    assert sent and "[규칙으로 찾은 것]" not in sent[0]
    assert rules_span(shadow)["shadow.route"] in ("placed", "failed")


def test_shadow_keeps_what_the_plan_would_have_read():
    shadow, _, _ = ask(plans=(RIGHT,), json_plan="shadow")
    kept = rules_span(shadow)
    assert kept["shadow.route"] == "placed" and kept["shadow.calls"] == 1 and "2031" in kept["shadow.cells"]
    assert kept["shadow.rules_guard"] == "hard=0 soft=0"


def test_a_fault_of_the_shadow_costs_no_answer(monkeypatch):
    from kosis_chat.graph import adapters

    def broken(*args, **kwargs):
        raise RuntimeError("no server")

    monkeypatch.setattr(adapters, "step_plan_write_llm", broken)
    answer, _, _ = ask(json_plan="shadow")
    assert answer.stat_answer.outcome == "answered" and rules_span(answer)["shadow.error"] == "RuntimeError"


def test_fallback_asks_the_model_only_where_it_is_asked_today():
    answer, sent, _ = ask(json_plan="fallback")
    assert answer.decision_metadata["route"] == "rules" and sent == []
    _, off_sent, off_fills = ask(OPEN, plans=(RIGHT, RIGHT), fallback="refuse")
    answer, sent, fills = ask(OPEN, plans=(RIGHT, RIGHT), fallback="refuse", json_plan="fallback")
    assert len(off_sent) == 1 and len(sent) == 2  # one of the three targets: said back, then refused
    assert len(fills) == len(off_fills)
    assert "[규칙으로 찾은 것]" in sent[0] and answer.stat_answer.outcome == "refused"


def test_first_asks_the_model_at_once_with_nothing_of_the_rules():
    answer, sent, fills = ask(json_plan="first")
    assert answer.stat_answer.outcome == "answered" and len(sent) == 1 and fills == []
    assert "[규칙으로 찾은 것]" not in sent[0] and rules_span(answer)["rules_route"] == "built"
    assert answer.stat_answer.numbers_origin == "code"


@pytest.mark.parametrize("plans", [(WHOLE, WHOLE), ("계획 없음",) * 4])
def test_first_refuses_instead_of_the_rules_or_the_chatbot(plans):
    answer, _, fills = ask(plans=plans, json_plan="first")  # fallback="chatbot" is the default
    assert answer.stat_answer.outcome == "refused" and fills == [] and "fallback_chatbot" not in names(answer)


def test_the_names_can_be_measured_without_the_checks():
    answer, sent, _ = ask(plans=(WHOLE,), json_plan="first", json_checks="off")
    assert answer.stat_answer.outcome == "answered" and len(sent) == 1


def test_the_whole_is_read_by_the_rules_own_total():
    res = load_resources(table(REGION, HOME, **PEOPLE))
    assert rules._total(res.index, "시도별") == "00"
