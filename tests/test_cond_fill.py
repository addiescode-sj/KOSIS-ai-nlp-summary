"""T3-86 (PlanPolicy.cond_fill): the pick of analyze/pick.py wired after the rules, on the one-table graph.

The tables are made up (가상 데이터), held in memory, and the model is a mock. What must hold: off is the behaviour before
it; an adopted plan answers the question asked and is graded as its answer; a plan that cannot be built, a failed call
and an exception leave the rules' plan; a condition no pair settled is said with the answer (and an unread word that is
none is not); the fill's path stays; the model's own plan is asked only for what the pick left open.
"""

from __future__ import annotations

import json
import re
from datetime import date

import pytest

from kosis_chat.analyze import fill, pick, rules, write
from kosis_chat.analyze.node import step_plan_pick, step_plan_rules
from kosis_chat.analyze.schemas import Confidence, PlanPickIn, PlanRulesIn
from kosis_chat.judge.node import step_judge
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import STATUS_TIMEOUT, LLMResult, MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import PlanPolicy, load_resources
from test_pick import AGE, CERT, JOB, MOVES, REGION, SEX, STAY, TRADE, WED, table

MODES = ("values", "full")
SEWS = "2031년 재봉사는 몇 명이야?"  # code pairs 재봉사 with '재봉공'
WHO = "2031년 옷을 만드는 사람은 몇 명이야?"  # only a model can say which job that is
SEA = "2031년 바다를 건너온 사람은 몇 명이야?"  # no name of the table says it: words nothing explains
LIVES = "2031년 바다에 사는 사람은 몇 명이야?"  # a describing clause no name of the table says: a condition
VISA = "2031년 응답자가 가장 많은 비자는?"  # 비자 is no word of the table: the rules rank 시도별
LEFT = "2031년 서울에서 빠져나간 건수는?"  # the rules cannot say which item
NO_NAME = json.dumps({"옷을": 0, "만드": 0})


def numbered(**pairs):
    """A pick reply made from the message: word -> the name offered it is paired with ("" : 0)."""
    def reply(user):
        offered = {name.strip(): n for n, name in re.findall(r"(\d+)=([^|\n]+?)(?= \||\n|$| \(외)", user)}
        return json.dumps({word: int(offered[name]) if name else 0 for word, name in pairs.items()}, ensure_ascii=False)
    return reply


def ask(question, *axes, pick_reply="{}", plan="계획 없음", filled="쓸 수 없는 답", cond_fill="full", items=None, units=None,
        **policy):
    """(the answer, the client) of a question; the model's replies by the prompt it was sent."""
    def say(system, user):
        if system == pick.SYSTEM_PROMPT:
            return pick_reply(user) if callable(pick_reply) else pick_reply
        if system == write.SYSTEM_PROMPT:
            return plan
        if system == fill.SYSTEM_PROMPT:
            return filled
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    policy = PlanPolicy(cond_fill=cond_fill, fallback="refuse", **policy)
    made = table(*axes, units=units, **({"items": items} if items else {}))
    bot = StatPipeline(made, client=client, org_id="101", policy=policy)
    return bot.ask(question), client


def spans(answer):
    return [s["name"] for s in answer.decision_metadata["spans"]]


def span(answer, name="analyze.rules"):
    return next(s for s in answer.decision_metadata["spans"] if s["name"] == name)["attributes"]


def cell(answer):
    """The codes of the first cell the answer reads."""
    return answer.stat_answer.result.facts[0].source_ref


def notes(answer):
    return [c.text for c in answer.stat_answer.caveats]


def sent(client, system):
    return [user for s, user in client.calls if s == system]


def stepped(question, *axes, mode="full", reply="{}", build=None, **kw):
    """step_plan_pick on the rules' plan of a question: (its output, the rules' output, the client)."""
    res = load_resources(table(*axes))
    default = step_judge(JudgeIn(question=question), res).verdict.default_applied
    ruled = step_plan_rules(PlanRulesIn(question=question, default_applied=default, **kw), res)
    client = MockClient([reply(None) if callable(reply) else reply])
    inp = PlanPickIn(rule=ruled.rule, built=ruled.built, unresolved=ruled.unresolved or [], mode=mode,
                     default_applied=default, **kw)
    out = step_plan_pick(inp, res, llm=ModelAccess(lambda: client, lambda: "mock"), **({"build": build} if build else {}))
    return out, ruled, client


# ---------------------------------------------------------------- off


@pytest.mark.parametrize("question, axes", [(SEWS, (TRADE, CERT)), (SEA, (STAY, CERT)), (VISA, (STAY, REGION))])
def test_off_is_the_behaviour_before_it(question, axes):
    answer, client = ask(question, *axes, cond_fill="off")
    assert set(span(answer)) == {"type"} and "pick" not in answer.decision_metadata
    assert answer.decision_metadata["route"] == "rules" and notes(answer) == []
    assert spans(answer) == ["judge", "analyze.rules", "compute", "compose", "verify"]
    assert not sent(client, pick.SYSTEM_PROMPT)


@pytest.mark.parametrize("mode", MODES)
def test_a_question_the_rules_read_whole_is_not_changed(mode):
    off, _ = ask("2031년 요리사는 몇 명이야?", TRADE, CERT, cond_fill="off")
    on, client = ask("2031년 요리사는 몇 명이야?", TRADE, CERT, cond_fill=mode)
    assert "pick" not in on.decision_metadata and on.decision_metadata["route"] == "rules"
    assert on.stat_answer == off.stat_answer and not sent(client, pick.SYSTEM_PROMPT)
    assert set(span(on)) == {"type", "cond_fill", "confidence"}


COUPLES = {"items": (("T1", "남편"), ("T2", "아내")), "units": {"T1": "건", "T2": "건"}}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("conf", ["off", "model_wide"])
@pytest.mark.parametrize("question, axes, kw", [
    ("2031년 서울 남편과 아내 건수 비교", (REGION, CERT), COUPLES), ("2031년 서울 남녀 비교", (REGION, SEX, CERT), {}),
    ("서울 남편 건수 2030년부터 2031년까지 추이", (REGION, CERT), COUPLES),
])
def test_a_word_that_is_no_condition_costs_no_call(mode, conf, question, axes, kw):
    off, before = ask(question, *axes, cond_fill="off", **kw)
    on, after = ask(question, *axes, cond_fill=mode, confidence=conf, **kw)
    assert not sent(before, pick.SYSTEM_PROMPT) and not sent(after, pick.SYSTEM_PROMPT) and len(after.calls) == len(before.calls)
    assert on.decision_metadata["route"] == "rules" and "pick" not in on.decision_metadata
    assert on.stat_answer == off.stat_answer


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("question, words", [
    ("2031년 대구 남편과 아내 건수 비교", ["대구"]), ("2031년 수도권 남편과 아내 건수 비교", ["수도권"]),
    ("2031년 서울 남편과 아내 이혼 건수 비교", ["이혼"]), ("2031년 서울 초혼 남편과 아내 비교", ["초혼"]),
])
def test_a_condition_costs_one_call(mode, question, words):
    off, before = ask(question, REGION, CERT, cond_fill="off", **COUPLES)
    on, after = ask(question, REGION, CERT, cond_fill=mode, **COUPLES)
    assert not sent(before, pick.SYSTEM_PROMPT) and len(sent(after, pick.SYSTEM_PROMPT)) == 1
    assert len(after.calls) == len(before.calls) + 1 and on.decision_metadata["pick"]["words"] == words


# ---------------------------------------------------------------- values, full


@pytest.mark.parametrize("mode, basis", [("values", "codes"), ("full", "sentence")])
def test_code_pairs_a_value_without_a_call(mode, basis):
    answer, client = ask(SEWS, TRADE, CERT, cond_fill=mode)
    assert cell(answer) == "T1|01|00|2031" and notes(answer) == []
    assert answer.decision_metadata["route"] == "rules+pick" and answer.decision_metadata["pick"]["basis"] == basis
    assert ("sentence" in answer.decision_metadata["pick"]) == (mode == "full")
    assert not sent(client, pick.SYSTEM_PROMPT) and "analyze.llm_pick" not in spans(answer)
    assert answer.stat_answer.query.question == SEWS  # the question asked, not the sentence the rules read again
    assert answer.stat_answer.query.filters == {"희망직종별": "재봉공"}


@pytest.mark.parametrize("mode", MODES)
def test_the_model_pairs_a_value_in_one_call(mode):
    answer, client = ask(WHO, JOB, CERT, cond_fill=mode, pick_reply='{"옷을": 1, "만드": 1}', fill_log="on")
    assert cell(answer) == "T1|01|00|2031" and notes(answer) == []
    assert len(sent(client, pick.SYSTEM_PROMPT)) == 1
    assert spans(answer) == ["judge", "analyze.rules", "analyze.llm_pick", "compute", "compose", "verify"]
    assert answer.decision_metadata["pick"]["basis"] == "codes"  # a label with a comma is not written into the sentence
    seen = span(answer)
    assert seen["pick.words"] == "옷을, 만드" and seen["pick.status"] == "ok"
    assert seen["pick.pairs"] == "옷을+만드=직업별/#1 의복제조공,재봉공,가구내장공(01) model"
    assert all(isinstance(v, (str, int)) for k, v in seen.items() if k.startswith("pick."))  # every exporter keeps it
    assert answer.attempts == 2  # the pick and the sentence


def test_full_settles_the_ranked_category_and_values_does_not():
    reply = numbered(비자="체류자격별")
    full, client = ask(VISA, STAY, REGION, pick_reply=reply)
    assert full.stat_answer.query.over == {"체류자격별": []} and full.decision_metadata["route"] == "rules+pick"
    assert full.stat_answer.query.question == VISA and len(sent(client, pick.SYSTEM_PROMPT)) == 1
    values, client = ask(VISA, STAY, REGION, pick_reply=reply, cond_fill="values")
    assert values.stat_answer.query.over == {"시도별": []}  # as the rules had it
    assert not sent(client, pick.SYSTEM_PROMPT)  # what is ranked is no value: nothing to ask
    for conf in ("off", "note"):
        values, _ = ask(VISA, STAY, REGION, cond_fill="values", confidence=conf)
        assert notes(values) == []  # nor is it a condition


def test_full_settles_an_item_the_rules_left_open():
    answer, client = ask(LEFT, REGION, items=MOVES, pick_reply=numbered(빠져나간="전출 건수"))
    assert cell(answer) == "A2|01|2031" and answer.decision_metadata["route"] == "rules+pick"
    assert "unresolved" not in answer.decision_metadata and "unresolved" not in span(answer)
    assert not sent(client, fill.SYSTEM_PROMPT)


def test_the_message_and_the_reply_are_kept_only_when_asked():
    for log, kept in (("off", False), ("on", True)):
        answer, _ = ask(WHO, JOB, CERT, pick_reply=NO_NAME, fill_log=log)
        attributes = span(answer, "analyze.llm_pick")
        assert ("pick.user" in attributes) == kept and ("pick.output" in attributes) == kept
    assert "[짝지을 말]" in attributes["pick.user"] and attributes["pick.output"] == NO_NAME


FROM_THE_QUESTION = {"pick.words", "pick.pairs", "pick.none", "pick.sentence", "pick.skipped"}


@pytest.mark.parametrize("question, axes, kw", [
    (SEWS, (TRADE, CERT), {}), (WHO, (JOB, CERT), {"pick_reply": '{"옷을": 1, "만드": 0}'}),
    (LEFT, (REGION,), {"items": MOVES, "cond_fill": "values"}),
    ("2031년 20대 재봉사는 몇 명이야?", (TRADE, AGE), {"group_sum": "on"}),
])
def test_no_word_of_the_question_is_on_a_span_that_is_not_logged(question, axes, kw):
    off, _ = ask(question, *axes, **kw)
    on, _ = ask(question, *axes, fill_log="on", **kw)
    assert not FROM_THE_QUESTION & set(span(off)) and FROM_THE_QUESTION & set(span(on))
    assert set(span(off)) - {"unresolved"} <= {"type", "cond_fill", "confidence", "signals", "opened", "pick.status", "pick.basis",
                                               "pick.axes", "pick.refused", "pick.left_open"}
    assert "unresolved" not in span(off) or span(off)["unresolved"] == off.decision_metadata["unresolved"]
    assert "pick" in off.decision_metadata


# ---------------------------------------------------------------- the plan adopted, and the ways back


def refuses(when):
    """build_plan, with Unresolved raised for a plan `when` says."""
    def build(plan, index, table):
        if when(plan):
            raise rules.Unresolved(["셀 선택"])
        return rules.build_plan(plan, index, table)
    return build


def test_the_sentence_is_read_again_and_its_plan_answers():
    out, ruled, _ = stepped(SEWS, TRADE, CERT)
    assert out.route == "picked" and out.meta["pick"]["basis"] == "sentence" and out.plan.question == SEWS
    assert out.plan.codes == {"희망직종별": ["01"]} and ruled.rule.codes == {}  # the rules' plan is not changed


def test_a_sentence_that_does_not_stand_leaves_the_codes(monkeypatch):
    monkeypatch.setattr(pick, "reread", lambda done, again: None)
    out, _, _ = stepped(SEWS, TRADE, CERT)
    assert out.route == "picked" and out.meta["pick"]["basis"] == "codes" and out.plan.codes == {"희망직종별": ["01"]}


def test_a_sentence_whose_plan_is_not_built_leaves_the_codes():
    seen = []

    def first(plan):
        seen.append(plan.question)
        return len(seen) == 1

    out, _, _ = stepped(SEWS, TRADE, CERT, build=refuses(first))
    assert out.route == "picked" and out.meta["pick"]["basis"] == "codes"
    assert seen == [SEWS, SEWS]  # the sentence's plan too is built as a plan of the question asked


def test_a_plan_that_is_not_built_leaves_the_rules_plan_and_says_the_word():
    out, ruled, _ = stepped(SEWS, TRADE, CERT, build=refuses(lambda plan: bool(plan.codes)))
    assert out.route == "kept" and out.plan is ruled.rule and out.built is ruled.built
    assert out.meta["pick"]["basis"] == "rules" and out.done.refused_words == ("재봉사",)
    assert len(pick.doubts(out.done, Confidence(grade="confirmed"))) == 1


def test_an_exception_of_the_build_is_recorded_and_the_rules_plan_goes_on():
    def broken(plan, index, table):
        raise IndexError("no cell")

    out, ruled, _ = stepped(SEWS, TRADE, CERT, build=broken)
    assert out.route == "kept" and out.built is ruled.built and out.meta["pick"]["error"] == "IndexError"
    assert [w for s in out.done.signals for w in s.words] == ["재봉사"]


def test_an_exception_of_the_pick_does_not_cost_the_answer(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(pick, "pick_values", broken)
    answer, _ = ask(SEWS, TRADE, CERT)
    assert answer.stat_answer.outcome == "answered" and cell(answer) == "T1|00|00|2031" and notes(answer) == []
    assert answer.decision_metadata["pick"] == {"error": "ValueError"} and span(answer)["pick.error"] == "ValueError"
    answer, _ = ask(SEWS, TRADE, CERT, confidence="note")
    assert any("'재봉사'" in text for text in notes(answer))  # the grade still says it


def test_a_call_made_before_an_exception_is_still_recorded(monkeypatch):
    def broken(*args, **kwargs):
        raise KeyError("broken")

    monkeypatch.setattr(pick, "apply", broken)
    answer, _ = ask(WHO, JOB, CERT, pick_reply='{"옷을": 1}')
    assert "analyze.llm_pick" in spans(answer) and answer.attempts == 2
    assert answer.decision_metadata["pick"] == {"error": "KeyError"} and answer.stat_answer.outcome == "answered"


@pytest.mark.parametrize("reply, status", [(LLMResult("", STATUS_TIMEOUT), "timeout"), ("없음", "format_error"),
                                           ('{"바다": [1, 2]}', "ambiguous")])
def test_a_failed_call_leaves_the_rules_plan_and_says_the_condition(reply, status):
    answer, client = ask(LIVES, STAY, CERT, pick_reply=reply)
    assert cell(answer) == "T1|00|00|2031" and len(sent(client, pick.SYSTEM_PROMPT)) == 1
    assert answer.decision_metadata["pick"]["status"] == status
    assert any("'바다', '사는'" in text for text in notes(answer))


# ---------------------------------------------------------------- a word without a pair


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("conf", ["off", "note", "model"])
def test_a_condition_without_a_pair_is_said_with_the_answer(mode, conf):
    answer, client = ask(LIVES, STAY, CERT, cond_fill=mode, confidence=conf)
    assert notes(answer) == ["질문의 조건('바다', '사는')은 표의 분류에서 찾지 못해 반영하지 못했습니다."]
    assert bool(sent(client, write.SYSTEM_PROMPT)) == (conf == "model")  # "model": the model's plan first, as before
    assert "참고: 질문의 조건('바다', '사는')" in answer.stat_answer.text


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("conf", ["off", "note", "model"])
def test_a_word_nothing_explains_is_not_said_as_a_condition(mode, conf):
    answer, client = ask(SEA, STAY, CERT, cond_fill=mode, confidence=conf)
    assert notes(answer) == [] and answer.decision_metadata["route"] == "rules" and not sent(client, write.SYSTEM_PROMPT)
    assert answer.decision_metadata["pick"]["words"] == ["바다", "건너온"]  # it is recorded


@pytest.mark.parametrize("mode", MODES)
def test_a_negation_without_a_pair_is_said_with_the_answer(mode):
    answer, _ = ask("2031년 결혼을 안 한 사람은 몇 명이야?", WED, cond_fill=mode)
    assert cell(answer) == "T1|00|2031"
    assert notes(answer) == ["질문의 조건('결혼을 안 한')은 표의 분류에서 찾지 못해 반영하지 못했습니다."]


def test_a_region_left_at_its_total_is_said():
    answer, _ = ask("2031년 수도권 사람은 몇 명이야?", REGION, CERT)
    assert notes(answer) == ["질문의 지역 조건('수도권')을 표의 분류에서 찾지 못해 시도별 전체 기준으로 답했습니다."]


def test_the_other_doubts_are_said_only_when_the_policy_says_doubts():
    for conf, said in (("off", False), ("note", True)):
        answer, _ = ask("올해 재봉사는 몇 명이야?", TRADE, CERT, cond_fill="values", confidence=conf)
        assert cell(answer) == "T1|01|00|2031" and any("'올해'" in text for text in notes(answer)) == said


def test_the_words_beside_a_pair_are_recorded():
    answer, _ = ask(WHO, JOB, CERT, pick_reply='{"옷을": 1, "만드": 0}')
    assert cell(answer) == "T1|01|00|2031" and answer.decision_metadata["pick"]["none"] == ["만드"]


def test_a_refused_pair_is_recorded_and_its_words_are_said():
    answer, _ = ask("2031년 재봉사와 목수는 몇 명이야?", JOB, CERT, pick_reply=numbered(재봉사="의복제조공,재봉공,가구내장공"))
    assert cell(answer) == "T1|00|00|2031" and span(answer)["pick.refused"] == "직업별=several"  # one of two values
    assert "picked" not in answer.decision_metadata["pick"]
    assert notes(answer) == ["질문의 조건('재봉사')은 표의 분류에서 찾지 못해 반영하지 못했습니다."]


def test_a_part_left_out_is_not_touched_and_only_the_unread_word_is_said():
    answer, client = ask("2031년 요리사를 제외한 재봉사는 몇 명이야?", TRADE, REGION)
    assert not sent(client, pick.SYSTEM_PROMPT) and answer.stat_answer.outcome == "answered"
    assert any("'재봉사'" in text for text in notes(answer))
    assert not any("제외한" in text for text in notes(answer))  # the plan does leave them out


# ---------------------------------------------------------------- what is left open goes to the model's own plan


PLAN = json.dumps({"steps": [
    {"id": "m", "op": "map", "axis": "체류자격별", "codes": ["01", "02", "03"], "body": [
        {"id": "a", "op": "select", "item": {"codes": ["T1"]}, "dims": {"체류자격별": {"codes": ["*"]}},
         "periods": {"kind": "list", "periods": ["2031"]}}], "result": "a"},
    {"id": "r", "op": "rank", "of": "m", "pick": "max"}], "show": ["r"], "present": "extreme"}, ensure_ascii=False)


def test_a_ranking_left_open_goes_to_the_models_plan_and_back():
    answer, client = ask(VISA, STAY, REGION, pick_reply="{}")
    plans = sent(client, write.SYSTEM_PROMPT)
    assert plans and write.HINTS_HEAD in plans[0] and "순위를 매길 분류" in plans[0] and "'비자'" in plans[0]
    assert answer.decision_metadata["route"] == "rules+cond" and answer.stat_answer.outcome == "answered"
    assert len(notes(answer)) == 1 and "'시도별' 기준" in notes(answer)[0]
    assert answer.decision_metadata["pick"]["left_open"] == [pick.RANK_KEY]


def test_a_ranking_chosen_without_a_word_is_refused_and_left_open():
    answer, client = ask(VISA, STAY, REGION, pick_reply=numbered(순위="체류자격별"))
    assert answer.decision_metadata["pick"]["refused"] == {pick.RANK_KEY: "unsupported"}
    assert answer.decision_metadata["route"] == "rules+cond" and sent(client, write.SYSTEM_PROMPT)


def test_a_ranking_open_for_a_word_that_is_a_value_is_answered():
    answer, client = ask("2031년 재봉사가 가장 많은 것은?", TRADE, REGION, STAY)
    assert answer.decision_metadata["route"] == "rules+pick" and not sent(client, write.SYSTEM_PROMPT) and notes(answer) == []


def test_the_models_plan_replaces_a_ranking_left_open():
    answer, _ = ask(VISA, STAY, REGION, pick_reply="{}", plan=PLAN, rank_totals="on")
    assert answer.decision_metadata["route"] == "llm_plan" and answer.stat_answer.outcome == "answered"
    assert not any("'비자'" in text or "규칙이 고른" in text for text in notes(answer))  # the rules' doubts are not said
    assert cell(answer).startswith("T1|0") and answer.stat_answer.query.over == {"체류자격별": []}


@pytest.mark.parametrize("filled, route", [(json.dumps({"codes": {"항목": ["A2"]}}), "llm_fill"), ("x", "llm_plan+failed")])
def test_what_the_rules_left_open_goes_to_the_fill_as_before(filled, route):
    off, _ = ask(LEFT, REGION, items=MOVES, cond_fill="off", filled=filled)
    on, client = ask(LEFT, REGION, items=MOVES, filled=filled)
    assert on.decision_metadata["route"] == off.decision_metadata["route"] == route
    assert [n for n in spans(on) if n != "analyze.llm_pick"] == spans(off) and "analyze.llm_pick" in spans(on)
    assert on.decision_metadata["unresolved"] == off.decision_metadata["unresolved"] == ["항목"]
    assert on.stat_answer == off.stat_answer and sent(client, fill.SYSTEM_PROMPT)


@pytest.mark.parametrize("mode", MODES)
def test_a_target_that_is_missing_is_not_looked_for(mode):
    answer, client = ask("2031년 재봉사의 차이는?", TRADE, REGION, cond_fill=mode)
    assert answer.decision_metadata["pick"] == {"skipped": ["비교할 두 대상"]} and not sent(client, pick.SYSTEM_PROMPT)
    assert sent(client, fill.SYSTEM_PROMPT)  # the fill is next, as before


def test_values_does_not_call_for_what_a_value_cannot_settle():
    answer, client = ask(LEFT, REGION, items=MOVES, cond_fill="values", filled=json.dumps({"codes": {"항목": ["A2"]}}))
    assert not sent(client, pick.SYSTEM_PROMPT) and answer.decision_metadata["pick"] == {"skipped": ["항목"]}
    assert answer.decision_metadata["route"] == "llm_fill" and cell(answer) == "A2|01|2031"


# ---------------------------------------------------------------- with confidence "model" / "model_wide"


def test_a_settled_word_is_not_asked_about_again():
    for conf in ("model", "model_wide"):
        before, client = ask(SEWS, TRADE, CERT, cond_fill="off", confidence=conf)
        assert sent(client, write.SYSTEM_PROMPT)  # without the pick the model's plan is asked
        after, client = ask(SEWS, TRADE, CERT, confidence=conf)
        assert not sent(client, write.SYSTEM_PROMPT) and after.decision_metadata["route"] == "rules+pick"
        assert cell(before) == "T1|00|00|2031" and cell(after) == "T1|01|00|2031"


def test_model_wide_asks_for_the_words_still_unread():
    answer, client = ask(SEA, STAY, CERT, confidence="model_wide")
    assert spans(answer)[2:4] == ["analyze.llm_pick", "analyze.llm_plan"]
    assert "'바다', '건너온'" in sent(client, write.SYSTEM_PROMPT)[0]
    assert answer.decision_metadata["route"] == "rules+open" and notes(answer) == []  # it failed: the rules answer


def test_a_suspect_plan_the_pick_did_not_settle_goes_to_the_models_plan():
    answer, client = ask("2031년 수도권 재봉사는 몇 명이야?", TRADE, REGION, confidence="model")
    assert answer.decision_metadata["route"] == "rules+suspect" and "'수도권'" in sent(client, write.SYSTEM_PROMPT)[0]
    assert cell(answer) == "T1|01|00|2031" and any("수도권" in text for text in notes(answer))  # the pick stays


# ---------------------------------------------------------------- with group_sum, rank_totals, today


def test_a_group_of_ages_with_a_word_the_rules_could_not_read():
    question = "2031년 20대 재봉사는 몇 명이야?"
    off, ruled, _ = stepped(question, TRADE, AGE, mode="values", group_sum=True)
    assert ruled.unresolved and ruled.unresolved[0].startswith(rules.UNSAID)
    assert off.route == "kept" and off.meta["pick"]["skipped"] == ruled.unresolved  # as before: the model's plan is next
    out, _, _ = stepped(question, TRADE, AGE, group_sum=True)
    assert out.route == "picked" and out.meta["pick"]["basis"] == "sentence" and out.plan.unresolved == []
    assert out.plan.codes == {"희망직종별": ["01"], "연령별": ["01", "02"]} and out.plan.pattern == "sum"


def test_a_code_spelled_as_another_categorys_is_not_said_to_be_unread():
    """'01' is a code of both categories, so Plan.said does not hold 재봉사: the grade is still told that it was read."""
    for conf in ("off", "model_wide"):
        answer, client = ask("2031년 20대 재봉사는 몇 명이야?", TRADE, AGE, group_sum="on", confidence=conf)
        assert answer.decision_metadata["route"] == "rules+pick" and notes(answer) == []
        assert span(answer)["confidence"] == "confirmed" and not sent(client, write.SYSTEM_PROMPT)


def test_a_ranking_without_totals_keeps_its_switch():
    out, ruled, _ = stepped("2031년 재봉사가 가장 많은 시도는?", TRADE, REGION, rank_totals=True)
    assert out.route == "picked" and out.plan.rank_totals and out.plan.over == ruled.rule.over == "시도별"
    assert out.plan.codes == {"희망직종별": ["01"]}


@pytest.mark.parametrize("mode", MODES)
def test_a_year_said_from_today_is_read_the_same_way(mode):
    answer, _ = ask("작년 재봉사는 몇 명이야?", TRADE, CERT, cond_fill=mode, today=date(2031, 6, 1))
    assert cell(answer) == "T1|01|00|2030" and notes(answer) == []
    assert answer.decision_metadata["route"] == "rules+pick"
