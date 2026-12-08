"""T3-116 pieces 0-2: the plan prompt tells the model of blocks the engine already had (cagr, avg_change, find), the table
rewrite is told [오늘] and its periods are not held to the rules' reading of a question said from today, and the replan
after a failed check is not shown the rules' reading (blank) and lists the nearest names (near). Made-up tables only."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from typing import get_args

import pytest

from conftest import write_table
from kosis_chat.analyze import multi, plan_check, rules, table_rewrite, write
from kosis_chat.analyze.rules import Plan
from kosis_chat.analyze.schemas import PlanMultiOut, PlanWriteOut
from kosis_chat.answer.template import template_parts
from kosis_chat.answer.verify import verify
from kosis_chat.data.loader import load_table
from kosis_chat.data.preprocessing import clean
from kosis_chat.graph import adapters
from kosis_chat.graph import multi as multi_graph
from kosis_chat.judge.question import build_index
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import MockClient
from kosis_chat.schemas.resources import PlanPolicy

from kosis_ai.schemas import CombineFn, PlanV3  # isort: skip
from test_table_rewrite import index as rewrite_index  # isort: skip
from test_table_rewrite import table as rewrite_table  # isort: skip


# ---------------------------------------------------------------- piece 0: the plan prompt and the model's plan


def test_plan_prompts_tell_the_model_of_cagr_avg_change_and_find():
    for prompt in (write.SYSTEM_PROMPT, multi.SYSTEM_PROMPT):
        assert '"fn": "cagr", "years"' in prompt and "avg_change" in prompt
        assert '"op": "find"' in prompt and "which" in prompt and "first" in prompt
    assert "cagr" in write.CHECK_RULES  # the v3/v4 layouts' list of what each calculation is


def test_every_combine_fn_has_a_word():
    # a combine the model writes without a note is named by FN_WORDS (normalized): avg_change had no word (KeyError)
    assert set(get_args(CombineFn)) <= set(write.FN_WORDS)


SHIPS = {"2018": 1200, "2019": 1150, "2020": 1100, "2021": 1000, "2022": 980, "2023": 950, "2024": 900, "2025": 850}


@pytest.fixture
def ships(tmp_path):
    rows = [{"period": p, "item_id": "T1", "item_name": "가상 등록 선박 수", "unit": "척", "dim1_name": "항구별",
             "dim1_code": code, "dim1_label": label, "value_raw": str(v * k), "value": v * k}
            for p, v in SHIPS.items() for code, label, k in (("00", "전체", 1), ("01", "가상항", 0.5))]
    path = write_table(tmp_path / "data", "FAKE_SHIP", rows, {
        "survey_name": "가상 해운 조사", "organization": "가상 기관", "table_name": "가상 항구별 등록 선박",
        "period": "년 (2018 ~ 2025)", "url": "https://example.invalid/fake-ship"})
    table = clean(load_table(path))
    return table, build_index(table)


def _select(sid, periods):
    return {"id": sid, "op": "select", "item": {"codes": ["T1"]}, "dims": {"항구별": {"codes": ["00"]}}, "periods": periods}


def test_a_models_cagr_plan_is_computed_by_the_engine(ships):
    table, index = ships
    plan = PlanV3.model_validate(json.loads(json.dumps({"steps": [
        _select("y1", {"kind": "list", "periods": ["2020"]}), _select("y2", {"kind": "list", "periods": ["2025"]}),
        {"id": "g", "op": "combine", "a": "y2", "b": "y1", "fn": "cagr", "years": 5},
        {"id": "h", "op": "combine", "a": "y2", "b": "y1", "fn": "avg_change", "years": 5}],
        "show": ["y1", "y2", "g", "h"], "present": "trend"})))
    placed = write.place("2020년과 2025년 사이 등록 선박 수의 연평균 증감률은?", plan, table, index)
    assert placed.problems == []
    facts = {f.id: f for f in placed.computed.result.facts}
    g, h = (facts[i] for i in placed.computed.main[2:])
    assert g.unit == "%" and g.value == round(((850 / 1100) ** (1 / 5) - 1) * 100, 2)
    assert h.value == -50.0 and h.derivation.endswith("/ 5")
    assert placed.plan.step("g").note == "연평균 증감률" and placed.plan.step("h").note == "연평균 증감"


def test_a_models_find_plan_answers_the_first_period_under_a_threshold(ships):
    table, index = ships
    plan = PlanV3.model_validate({"steps": [
        _select("s", {"kind": "range", "start": "2018", "end": "2025"}),
        {"id": "f", "op": "find", "of": "s", "cmp": "<", "value": 1000, "which": "first"}],
        "show": ["f"], "present": "value"})
    placed = write.place("등록 선박 수가 1,000척 아래로 처음 줄어든 해는?", plan, table, index)
    assert placed.problems == []
    facts = {f.id: f for f in placed.computed.result.facts}
    found = [facts[i] for i in placed.computed.main]
    assert [(f.period, f.value) for f in found] == [("2022", 980.0)]  # 2021 is 1,000: not under it
    parts = template_parts("value", placed.computed)  # the answer says the period it found
    assert verify(parts, placed.computed) == [] and "2022년" in "".join(getattr(p, "text", "") for p in parts)
    last = plan.model_copy(update={"steps": [plan.steps[0], plan.steps[1].model_copy(update={"which": "all"})]})
    every = write.place("등록 선박 수가 1,000척 아래인 해는?", last, table, index)
    assert [facts_of.period for facts_of in every.computed.result.facts if facts_of.id in every.computed.main] == [
        "2022", "2023", "2024", "2025"]


# ---------------------------------------------------------------- piece 1: the table rewrite and [오늘]


RELATIVE = "작년 3명 이상 가구 비율을 남자 여자로 비교해줘"
WRITTEN_OUT = "2031년 '남편'과 '아내'의 3명 이상 가구 비율 차이"


def _rewrite(reply, today):
    client = MockClient([json.dumps({"question": reply}, ensure_ascii=False)])
    out = table_rewrite.ask(RELATIVE, rewrite_index(), "가상 표", ModelAccess(lambda: client, lambda: "mock"), today=today)
    return out, client.calls[0][1]


def test_the_rewrite_prompt_carries_today():
    (sentence, _, meta), user = _rewrite(WRITTEN_OUT, date(2032, 2, 1))
    assert "[오늘] 2032-02-01" in user and user.index("[오늘]") < user.index("[질문]")
    assert sentence == WRITTEN_OUT and meta["status"] == "ok"  # 작년 written as 2031: no new number
    (sentence, _, meta), user = _rewrite(WRITTEN_OUT, None)
    assert "[오늘] 정해지지 않음" in user
    assert sentence is None and "number_new:2031" in meta["problems"]  # no date: the year is the model's own


def test_a_year_other_than_todays_reading_is_still_new():
    problems = table_rewrite.check(RELATIVE, WRITTEN_OUT.replace("2031", "2030"), rewrite_index(), date(2032, 2, 1))
    assert "number_new:2030" in problems


def test_the_number_of_n_years_ago_may_go_with_its_word():
    question = "2년 전 3명 이상 가구 비율을 남자 여자로 비교해줘"
    rewrite = "2030년 '남편'과 '아내'의 3명 이상 가구 비율 차이"
    assert table_rewrite.check(question, rewrite, rewrite_index(), date(2032, 2, 1)) == []
    assert "number_dropped:2" in table_rewrite.check(question, rewrite, rewrite_index())


def test_only_that_words_own_number_may_go():
    # "3년 전" written as 2029 lets its 3 go; the 3 of "3명 이상" must still be said
    question = "3년 전 3명 이상 가구 비율을 남자 여자로 비교해줘"
    kept = "2029년 '남편'과 '아내'의 3명 이상 가구 비율 차이"
    assert table_rewrite.check(question, kept, rewrite_index(), date(2032, 2, 1)) == []
    dropped = "2029년 '남편'과 '아내'의 여러 명 가구 비율 차이"
    assert "number_dropped:3" in table_rewrite.check(question, dropped, rewrite_index(), date(2032, 2, 1))


@pytest.mark.parametrize("question", [
    "작년 대비 3명 이상 가구 비율을 남자 여자로 비교해줘",  # only what is compared with: kept as it is
    "작년보다 3명 이상 가구 비율이 남자 여자로 어때",
    "작년 동월 3명 이상 가구 비율을 남자 여자로 비교해줘",  # the year of an implied period
])
def test_a_compared_or_implied_year_is_not_written_from_today(question):
    rewrite = "2031년 '남편'과 '아내'의 3명 이상 가구 비율 차이"
    assert "number_new:2031" in table_rewrite.check(question, rewrite, rewrite_index(), date(2032, 2, 1))


def test_a_word_inside_the_tables_names_is_not_said_from_today(tmp_path):
    rows = [{"period": p, "item_id": "T1", "item_name": "가상 이동 인구", "unit": "명", "dim1_name": "거주지별",
             "dim1_code": code, "dim1_label": label, "value_raw": "10", "value": 10.0}
            for p in ("2030", "2031") for code, label in (("00", "현 거주지"), ("01", "1년 전 거주지"))]
    table = clean(load_table(write_table(tmp_path / "data", "FAKE_MOVE", rows, {
        "survey_name": "가상 이동 조사", "organization": "가상 기관", "table_name": "가상 거주지별 이동",
        "period": "년", "url": "https://example.invalid/fake-move"})))
    index = build_index(table)
    today = date(2032, 2, 1)
    # every label of the table counts as its name (wider than judge/question.py _from_today, which takes the labels
    # the question names): a word that may be a label's is no year said from today
    assert table_rewrite.today_words("1년 전 거주지의 가상 이동 인구", today, index) == []
    assert table_rewrite.today_words("1년 전 가상 이동 인구", today, index) == []
    assert [year for _, year in table_rewrite.today_words("1년 전 가구 비율", today, rewrite_index())] == [2031]


def test_the_rewrite_prompt_says_relative_years_are_written_from_today():
    assert "[오늘]" in table_rewrite.SYSTEM_PROMPT and "정해지지 않음" in table_rewrite.SYSTEM_PROMPT
    assert "작년 대비" in table_rewrite.SYSTEM_PROMPT  # a comparison word stays as it is


def _plans():
    idx = rewrite_index()
    read = lambda q: rules.rule_plan(q, idx, group_sum=True, group_chain=True)  # noqa: E731
    return (read("2030년 '남편'의 3명 이상 가구 비율"), read("2031년 '남편'의 3명 이상 가구 비율"),
            read("2031년 '아내'의 3명 이상 가구 비율"))


TODAY = date(2032, 2, 1)


def _read(periods):
    return Plan(question="q", type="trend", codes={"가구주성별": ["01"]}, periods=list(periods))


def test_periods_are_lost_without_a_date():
    before, later, _ = _plans()
    assert "periods" in table_rewrite.lost(before, later, question="작년 남편의 3명 이상 가구 비율")
    assert "periods" in table_rewrite.lost(before, later)


def test_periods_the_question_and_today_account_for_are_the_rewrites():
    before, later, other = _plans()
    assert "periods" not in table_rewrite.lost(before, later, question="작년 남편의 3명 이상 가구 비율", today=TODAY)
    # a range from a year the question writes to a year said from today (the rules read 2028·2029)
    assert "periods" not in table_rewrite.lost(_read(["2028", "2029"]), _read(["2029", "2030", "2031"]),
                                               question="2029년부터 작년까지 남편의 가구 비율", today=TODAY)
    # the other checks are unchanged
    assert "codes:가구주성별" in table_rewrite.lost(before, other, question="작년 남편의 3명 이상 가구 비율", today=TODAY)


@pytest.mark.parametrize(("question", "before", "after"), [
    ("2030년 남편의 3명 이상 가구 비율", ["2030"], ["2031"]),  # no word said from today
    ("작년 대비 남편의 가구 비율 증감", ["2030"], ["2031"]),  # only what is compared with
    ("2031년 전년 대비 남편의 가구 비율 증감", ["2030", "2031"], ["2029", "2030", "2031"]),  # "전년" is not from today
    ("2029년부터 작년까지 남편의 가구 비율", ["2028", "2029"], ["2029", "2030"]),  # ends in a year nobody said
])
def test_periods_nothing_accounts_for_are_still_lost(question, before, after):
    assert "periods" in table_rewrite.lost(_read(before), _read(after), question=question, today=TODAY)


def test_the_graph_tells_the_rewrite_today_and_lost_the_question_asked(monkeypatch):
    from kosis_chat.analyze import fill, pick, table_slots
    from kosis_chat.pipeline import StatPipeline

    seen = []
    real = table_rewrite.lost

    def lost(*args, **kwargs):
        seen.append(kwargs.get("question"))
        return real(*args, **kwargs)

    monkeypatch.setattr(table_rewrite, "lost", lost)

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": WRITTEN_OUT}, ensure_ascii=False)
        if system == table_slots.SYSTEM_PROMPT or system == pick.SYSTEM_PROMPT:
            return "{}"
        if system in (write.SYSTEM_PROMPT, fill.SYSTEM_PROMPT):
            return "계획 없음"
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    policy = PlanPolicy(cond_fill="full", fallback="refuse", group_sum="chain", ask_shape="on", table_rewrite="on",
                        today=date(2032, 2, 1))
    answer = StatPipeline(rewrite_table(), client=client, org_id="101", policy=policy).ask(RELATIVE)
    users = [user for system, user in client.calls if system == table_rewrite.SYSTEM_PROMPT]
    assert len(users) == 1 and "[오늘] 2032-02-01" in users[0]
    assert answer.decision_metadata["rewrite"]["on"]["used"] is True
    assert seen == [RELATIVE]  # lost is told the question asked, not the rewrite
    assert {50.0, 40.0, 10.0} <= {f.value for f in answer.stat_answer.result.facts}


def _lost_calls(monkeypatch) -> list[dict]:
    seen: list[dict] = []
    real = table_rewrite.lost

    def lost(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(table_rewrite, "lost", lost)
    return seen


def test_the_slots_were_told_no_date_and_get_no_period_exemption(monkeypatch):
    from kosis_chat.analyze import fill, pick, table_slots
    from kosis_chat.pipeline import StatPipeline

    seen = _lost_calls(monkeypatch)
    n = {text: k for k, (_, text) in table_slots.options(rewrite_index()).items()}

    def say(system, user):
        if system == table_slots.SYSTEM_PROMPT:
            return json.dumps({"남자": n["남편"], "여자": n["아내"]})
        if system == pick.SYSTEM_PROMPT:
            return "{}"
        if system in (write.SYSTEM_PROMPT, fill.SYSTEM_PROMPT):
            return "계획 없음"
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    policy = PlanPolicy(cond_fill="full", fallback="refuse", group_sum="chain", ask_shape="on", table_rewrite="slot",
                        today=TODAY)
    answer = StatPipeline(rewrite_table(), client=MockClient(say), org_id="101", policy=policy).ask(RELATIVE)
    assert answer.decision_metadata["rewrite"]["slot"]["used"] is True
    assert seen and all(k["question"] is None and k["today"] is None for k in seen)


# Q1 shape (12/7 server, T3-116): "YYYY년부터 작년까지 … 한 해 평균 몇 %씩" — the rules read "작년" beside a year of its own as
# the year before it (YYYY-1·YYYY); the rewrite, told [오늘], writes the years out. A made-up table and question.
LIGHT_ASKED = "2012년부터 작년까지 전국 등대 수는 한 해 평균 몇 %씩 변했어?"
LIGHT_WRITTEN = "2012년부터 2016년까지 '전국' '등대 수'는 한 해 평균 몇 %씩 변했어?"


def _lights(tmp_path, last: int):
    rows = [{"period": str(year), "item_id": "T1", "item_name": "등대 수", "unit": "개", "dim1_name": "지역별",
             "dim1_code": code, "dim1_label": label, "value_raw": str((400 - 10 * n) * k), "value": (400 - 10 * n) * k}
            for n, year in enumerate(range(2010, last + 1)) for code, label, k in (("00", "전국", 1.0), ("01", "가상도", 0.25))]
    return clean(load_table(write_table(tmp_path / "data", "FAKE_LIGHT", rows, {
        "survey_name": "가상 해양 조사", "organization": "가상 기관", "table_name": "가상 지역별 등대 수",
        "period": "년", "url": "https://example.invalid/fake-light"})))


def _asked_with_rewrite(table, mode: str):
    from kosis_chat.analyze import fill, pick, table_slots
    from kosis_chat.pipeline import StatPipeline

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": LIGHT_WRITTEN}, ensure_ascii=False)
        if system in (table_slots.SYSTEM_PROMPT, pick.SYSTEM_PROMPT):
            return "{}"
        if system in (write.SYSTEM_PROMPT, fill.SYSTEM_PROMPT):
            return "계획 없음"
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    policy = PlanPolicy(table_rewrite=mode, today=date(2017, 3, 1))
    return StatPipeline(table, client=MockClient(say), org_id="101", policy=policy).ask(LIGHT_ASKED)


def _cagr(answer):
    facts = answer.stat_answer.result.facts
    cells = sorted(f.period for f in facts if f.period)
    rate = next(f for f in facts if f.derivation and "**" in f.derivation)
    return cells, rate


def test_a_rewrite_told_today_answers_the_years_asked(tmp_path):
    table = _lights(tmp_path, 2016)
    before = _asked_with_rewrite(table, "off")
    assert _cagr(before)[0] == ["2011", "2012"]  # as on the server: the year before 2012, one year of change
    answer = _asked_with_rewrite(table, "always")
    assert answer.decision_metadata["rewrite"]["on"]["used"] is True
    cells, rate = _cagr(answer)
    assert cells == ["2012", "2016"] and rate.derivation.endswith("** (1 / 4) - 1) * 100")
    assert rate.value == round(((340 / 380) ** (1 / 4) - 1) * 100, 2)
    assert answer.stat_answer.query.question == LIGHT_ASKED  # the answer is for the question asked


def test_a_table_without_last_year_keeps_the_rules_reading(tmp_path):
    # reported, not fixed (T3-116 review): the rewrite reads 2012~2015 (the table ends there), 2015 is no year the
    # question, its words said from today or the rules account for, so the rewrite is lost and the rules' 2011·2012 stands
    answer = _asked_with_rewrite(_lights(tmp_path, 2015), "always")
    meta = answer.decision_metadata["rewrite"]["on"]
    assert meta["used"] is False and meta["lost"] == ["periods"]
    assert _cagr(answer)[0] == ["2011", "2012"]


# ---------------------------------------------------------------- piece 2: the replan after a failed check


def _state(**more):
    rule = Plan(question="q", type="value", codes={"항목": ["T1"]}, periods=["2020"])
    base = dict(step_route="ok", hints=["가상 조건"], rule=rule, plan=rule, question="2020년 가상 값은?", doubts=[],
                meta={"route": "rules"}, records=[], built=SimpleNamespace(plan=None), refusal=None,
                computed=SimpleNamespace(result=SimpleNamespace(facts=[]), main=[]))
    return SimpleNamespace(**(base | more))


def test_the_replan_is_blank_and_near_whatever_json_plan_is(monkeypatch):
    failed = plan_check.CheckReply(ok=False, kind="shape", reason="값을 나열함.")
    monkeypatch.setattr(adapters, "_checked", lambda *a, **k: (failed, {"status": "ok"}))
    seen = []

    def written(inp, res, *, llm):
        seen.append(inp)
        return PlanWriteOut(route="failed")

    monkeypatch.setattr(adapters, "step_plan_write_llm", written)
    for json_plan in ("off", "fallback"):
        runtime = SimpleNamespace(context=adapters.StatContext(llm=None, policy=PlanPolicy(plan_check="on", json_plan=json_plan)))
        out = adapters.plan_check_node(SimpleNamespace())(_state(), runtime)
        assert out["doubts"] == [plan_check.DOUBT]  # the replan failed: the first answer stands, as before
    assert [(i.blank, i.near) for i in seen] == [(True, True), (True, True)]
    assert all(plan_check.hint(failed) in i.hints for i in seen)


def test_the_replan_after_a_calculations_refusal_still_shows_the_rules_reading(monkeypatch):
    seen = []

    def written(inp, res, *, llm):
        seen.append(inp)
        return PlanWriteOut(route="failed")

    monkeypatch.setattr(adapters, "step_plan_write_llm", written)
    refusal = SimpleNamespace(reason="class_mismatch", message="분류가 맞지 않음")
    for json_plan in ("off", "fallback"):
        runtime = SimpleNamespace(context=adapters.StatContext(llm=None, policy=PlanPolicy(plan_check="on", json_plan=json_plan)))
        out = adapters.plan_check_node(SimpleNamespace())(_state(step_route="replan", refusal=refusal), runtime)
        assert out["step_route"] == "refused"
    assert [(i.blank, i.near) for i in seen] == [(False, False), (False, True)]  # as before T3-116
    assert all("가상 조건" in i.hints and i.hints[-1].startswith("[계산 거절]") for i in seen)


def test_a_blank_prompt_keeps_what_the_check_said(ships):
    _, index = ships
    rule = Plan(question="q", type="trend", codes={"항구별": ["01"]}, periods=["2019", "2020"])
    hints = [plan_check.hint(plan_check.CheckReply(ok=False, kind="period", reason="다른 기간을 읽음.")), "가상 조건"]
    user = write.user_prompt("2020년 가상 값은?", index, rule, hints=hints, layout="v4", near=True, blank=True)
    assert write.REVIEW_HEAD in user and "다른 기간을 읽음." in user
    assert "가상 조건" not in user and "[규칙으로 찾은 것]" not in user and "2019" not in user.split("[질문]")[1]


def test_the_multi_table_replan_lists_the_nearest_names(monkeypatch):
    failed = plan_check.CheckReply(ok=False, kind="shape", reason="값을 나열함.")
    monkeypatch.setattr(multi_graph.plan_check, "check", lambda *a, **k: (failed, None, {"status": "ok"}))
    monkeypatch.setattr(multi_graph, "tables_text", lambda question, res: "")
    seen = []

    def written(inp, res, *, llm):
        seen.append(inp)
        return PlanMultiOut(route="failed")

    monkeypatch.setattr(multi_graph, "step_plan_multi_llm", written)
    runtime = SimpleNamespace(context=adapters.StatContext(llm=None, policy=PlanPolicy(plan_check="on")))
    out = multi_graph.plan_check_node(SimpleNamespace())(_state(), runtime)
    assert out["doubts"] == [plan_check.DOUBT] and [i.names for i in seen] == [True]


def test_the_checker_may_write_a_longer_reply():
    assert plan_check.MAX_TOKENS == 800


# ---------------------------------------------------------------- the code-written sentence of a computed number


def _listed_text(placed):
    from kosis_chat.render.text import render_parts

    parts = template_parts("trend", placed.computed)
    assert verify(parts, placed.computed) == []
    return render_parts(parts, placed.computed.result)


def test_a_negative_cagr_has_one_minus_and_an_average_change_is_no_multiple(ships):
    table, index = ships
    plan = PlanV3.model_validate({"steps": [
        _select("y1", {"kind": "list", "periods": ["2020"]}), _select("y2", {"kind": "list", "periods": ["2025"]}),
        {"id": "g", "op": "combine", "a": "y2", "b": "y1", "fn": "cagr", "years": 5},
        {"id": "h", "op": "combine", "a": "y2", "b": "y1", "fn": "avg_change", "years": 5}],
        "show": ["y1", "y2", "g", "h"], "present": "trend"})
    text = _listed_text(write.place("2020년과 2025년 사이 등록 선박 수의 연평균 증감률은?", plan, table, index))
    assert "연평균 증감률 -5.03%" in text and "--" not in text  # was '증감률 --5.03%' (the server's '--10.73%')
    assert "연평균 증감 -50.00척" in text and "배수" not in text  # an average is read to two decimals


def test_a_negative_change_still_gets_its_minus_once(ships):
    table, index = ships
    plan = PlanV3.model_validate({"steps": [
        _select("y1", {"kind": "list", "periods": ["2020"]}), _select("y2", {"kind": "list", "periods": ["2025"]}),
        {"id": "g", "op": "combine", "a": "y2", "b": "y1", "fn": "pct_change"},
        {"id": "d", "op": "combine", "a": "y2", "b": "y1", "fn": "diff"}],
        "show": ["y1", "y2", "g", "d"], "present": "trend"})
    text = _listed_text(write.place("2020년과 2025년 사이 등록 선박 수의 증감률은?", plan, table, index))
    assert "증감률 -22.73%" in text and "차이 -250척" in text and "--" not in text


@pytest.mark.parametrize(("derivation", "kind"), [("((f2 / f1) ** (1 / 5) - 1) * 100", "연평균 증감률"),
                                                  ("(f2 - f1) / 5", "연평균 증감"), ("(f1 + f2) / 2", "평균"),
                                                  ("(f2 / f1 - 1) * 100", "증감률"), ("f1 / f2", "배수")])
def test_derived_kind_names_the_yearly_averages(derivation, kind):
    from kosis_chat.shared.numbers import derived_kind

    from kosis_ai.schemas import Fact  # isort: skip

    assert derived_kind(Fact(id="f3", value=-1.0, derivation=derivation, round=2)) == kind
