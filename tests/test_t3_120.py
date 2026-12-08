"""T3-120: what a failed check leads to (R1, PlanPolicy.check_fail), what was asked against the plan (R2/R7,
check_asked), the records of a replan and a rewrite (R0, check_log), years outside 19xx·20xx (R3, year_wide) and the
sentence of a projection (P2, proj_note).

The tables are made up (가상 데이터), held in memory, and the model is a mock that answers by the prompt it is sent.
What must hold: every switch "off" is the behaviour of T3-112 (the same prompts, no new span, the first answer with
plan_check.DOUBT); a cell the table lacks, confirmed by code, is refused without a replan; a failed check the replan
does not mend is refused by its kind with "on" and only recorded with "shadow"; a refusal of the graph is not covered
by the per_table / chain answer with DOUBT.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from kosis_chat.analyze import asked_match, plan_check, write
from kosis_chat.analyze.schemas import PlanMultiOut
from kosis_chat.graph import adapters, check_handling
from kosis_chat.graph import multi as multi_graph
from kosis_chat.judge import question as judge_question
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline, _check_refused
from kosis_chat.render import text as render_text
from kosis_chat.schemas.resources import PlanPolicy
from test_pick import CERT, TRADE, table

from kosis_ai.schemas import Fact  # isort: skip

COOK = "2031년 요리사는 몇 명이야?"
OK = json.dumps({"ok": True, "kind": None, "reason": ""}, ensure_ascii=False)
BAD = json.dumps({"ok": False, "kind": "cell", "reason": "다른 직종을 읽었습니다."}, ensure_ascii=False)
CONDITION = json.dumps({"ok": False, "kind": "condition", "reason": "조건이 다릅니다."}, ensure_ascii=False)


def asked(ok: bool, kind: str | None, needs: list[str], ops=("lookup",)) -> str:
    return json.dumps({"asked": {"ops": list(ops), "answer": "value", "n": None, "whole": None, "needs": needs},
                       "ok": ok, "kind": kind, "reason": "" if ok else "필요한 값이 없습니다."}, ensure_ascii=False)


ASKED_OK = asked(True, None, ["요리사"])
ASKED_LACKING = asked(False, "cell", ["가상직종"])  # a name no category of the table holds
VET = json.dumps({"steps": [{"id": "v", "op": "select", "item": {"codes": ["T1"]},
                             "dims": {"희망직종별": {"codes": ["03"]}, "인증유무별": {"codes": ["00"]}},
                             "periods": {"kind": "list", "periods": ["2031"]}}],
                  "show": ["v"], "present": "value"}, ensure_ascii=False)
CHECKERS = (plan_check.SYSTEM_PROMPT, plan_check.ASKED_PROMPT)


def ask(*checks, plan=VET, question=COOK, **policy):
    """(the answer, the client): the check replies in order (the last one repeated), the model's plan, a sentence."""
    replies = list(checks)

    def say(system, user):
        if system in CHECKERS:
            return replies.pop(0) if len(replies) > 1 else replies[0]
        if system == write.SYSTEM_PROMPT:
            return plan
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    bot = StatPipeline(table(TRADE, CERT), client=client, org_id="101",
                       policy=PlanPolicy(fallback="refuse", plan_check="on", **policy))
    return bot.ask(question), client


def sent(client, system):
    return [user for s, user in client.calls if s == system]


def spans(answer, name):
    return [s for s in answer.decision_metadata.get("spans", []) if s["name"] == name]


def final(answer):
    found = spans(answer, check_handling.SPAN)
    return found[0]["attributes"]["check.final"] if found else None


def notes(answer):
    return [c.text for c in answer.stat_answer.caveats]


# ---------------------------------------------------------------- off: as T3-112


def test_the_switches_are_off_by_default_and_recorded():
    policy = PlanPolicy()
    assert (policy.check_log, policy.year_wide, policy.proj_note, policy.check_fail, policy.check_asked) == \
        ("off", "off", "off", "off", "off")
    record = PlanPolicy(check_fail="shadow", check_asked="on").record()
    assert record["check_fail"] == "shadow" and record["check_asked"] == "on" and record["check_log"] == "off"


def test_off_keeps_the_t3_112_prompts_spans_and_answer():
    answer, client = ask(BAD, BAD)
    assert len(sent(client, plan_check.SYSTEM_PROMPT)) == 2 and not sent(client, plan_check.ASKED_PROMPT)
    assert plan_check.DOUBT in notes(answer) and answer.decision_metadata["route"].endswith("+check_kept")
    assert final(answer) is None  # no step span of T3-120
    assert not any(k.startswith(("plan.", "check.asked", "check.match"))
                   for s in answer.decision_metadata["spans"] for k in s["attributes"])


def test_check_fail_needs_plan_check_on():
    assert check_handling.handling(PlanPolicy(check_fail="on")) == "off"
    assert check_handling.handling(PlanPolicy(check_fail="on", plan_check="shadow")) == "off"
    assert check_handling.handling(PlanPolicy(check_fail="on", plan_check="on")) == "on"


# ---------------------------------------------------------------- R1: a failed check by its kind


def test_a_cell_the_table_lacks_is_refused_without_a_replan():
    answer, client = ask(ASKED_LACKING, check_fail="on", check_asked="shadow")
    stat = answer.stat_answer
    assert stat.outcome == "refused" and stat.refusal.reason == "no_item" and "가상직종" in stat.refusal.message
    assert not sent(client, write.SYSTEM_PROMPT) and final(answer) == "refused:cell_lacking"
    assert answer.decision_metadata["route"].endswith("+check_refused")
    assert not any(ch.isdigit() for ch in stat.refusal.message)  # code's words, no number


def test_a_cell_the_table_holds_is_not_refused_at_once():
    """요리사 is a name of the table: the failed check goes to the model's plan as any other (no cell refusal)."""
    answer, client = ask(asked(False, "cell", ["요리사"]), asked(False, "cell", ["요리사"]),
                         check_fail="on", check_asked="shadow")
    assert len(sent(client, write.SYSTEM_PROMPT)) == 1
    assert answer.stat_answer.refusal.reason == "out_of_scope"  # not mended: a calculation not made


def test_shadow_records_what_it_would_refuse_and_answers_as_before():
    off, _ = ask(ASKED_LACKING, ASKED_LACKING, check_asked="shadow")
    shadow, client = ask(ASKED_LACKING, ASKED_LACKING, check_fail="shadow", check_asked="shadow")
    assert shadow.stat_answer.result == off.stat_answer.result and plan_check.DOUBT in notes(shadow)
    assert len(sent(client, write.SYSTEM_PROMPT)) == 1  # the replan as before
    assert final(shadow) == "would_refuse:cell_lacking"


def test_a_failed_check_the_replan_does_not_mend_is_a_calculation_refusal():
    answer, _ = ask(BAD, BAD, check_fail="on")
    refusal = answer.stat_answer.refusal
    assert answer.stat_answer.outcome == "refused" and refusal.reason == "out_of_scope"
    # the main repo's calculation refusal (answer_checks.CALC_REFUSAL): the turn ends there
    assert refusal.message == check_handling.READ_MESSAGE  # a cell read wrongly, not a calculation (12/8 r1)
    assert final(answer) == "refused:cell" and plan_check.DOUBT not in notes(answer)  # a kind=cell code did not confirm


def test_a_condition_keeps_the_first_answer_with_its_caveat():
    answer, _ = ask(CONDITION, CONDITION, check_fail="on")
    assert answer.stat_answer.outcome == "answered" and plan_check.DOUBT in notes(answer)
    assert final(answer) == "kept_doubt"


def test_a_mended_plan_answers_as_before():
    answer, _ = ask(BAD, OK, check_fail="on")
    assert answer.decision_metadata["route"] == "check+llm_plan" and final(answer) == "adopted"
    assert "|03|" in answer.stat_answer.result.facts[0].source_ref


def test_a_passing_check_is_recorded_as_pass():
    answer, _ = ask(OK, check_fail="on")
    assert answer.stat_answer.outcome == "answered" and final(answer) == "pass"


def test_a_refusal_of_the_period_names_what_the_table_has():
    refusal = check_handling.refusal("period", {}, SimpleNamespace(periods=["2020", "2031"]))
    assert refusal.reason == "no_period" and refusal.available == "2020~2031"


def test_a_calculation_refusal_names_the_operations_asked():
    meta = {"asked": {"ops": ["lookup", "sum"]}, "match": {"missing": ["sum"]}}
    refusal = check_handling.refusal("missing_step", meta, None)
    assert refusal.reason == "out_of_scope" and refusal.message.startswith("'합'")
    assert check_handling.refusal("condition", meta, None) is None and check_handling.refusal("other", {}, None) is None


def test_the_graph_refusal_is_not_covered_by_the_part_answer():
    refused = SimpleNamespace(decision_metadata={"route": "rules+check_refused"})
    assert _check_refused(refused)
    assert not _check_refused(SimpleNamespace(decision_metadata={"route": "rules+check_kept"}))
    assert not _check_refused(None)


# ---------------------------------------------------------------- R1 several tables


def _multi_state():
    return SimpleNamespace(step_route="ok", question="가상 질문", plan=SimpleNamespace(type=None), doubts=[],
                           meta={"route": "llm_plan_multi"}, records=[], built=SimpleNamespace(plan=None),
                           computed=SimpleNamespace(result=SimpleNamespace(facts=[]), main=[]))


def _multi_res():
    index = SimpleNamespace(periods=["2020", "2024"], axes={})
    one = SimpleNamespace(index=index, table=SimpleNamespace(meta=SimpleNamespace(tbl_nm="가상 표")))
    return SimpleNamespace(tables=[one, one])


def test_several_tables_refuse_by_kind_to_answer_final(monkeypatch):
    failed = plan_check.CheckReply(ok=False, kind="missing_step", reason="합이 없음.")
    monkeypatch.setattr(multi_graph.plan_check, "check", lambda *a, **k: (failed, None, {"status": "ok"}))
    monkeypatch.setattr(multi_graph, "tables_text", lambda question, res: "")
    monkeypatch.setattr(multi_graph, "step_plan_multi_llm", lambda inp, res, *, llm: PlanMultiOut(route="failed"))
    for check_fail, route in (("off", "ok"), ("shadow", "ok"), ("on", "refused")):
        policy = PlanPolicy(plan_check="on", check_fail=check_fail)
        runtime = SimpleNamespace(context=adapters.StatContext(llm=None, policy=policy))
        out = multi_graph.plan_check_node(_multi_res())(_multi_state(), runtime)
        assert out["step_route"] == route
        if route == "refused":
            assert out["refusal"].reason == "out_of_scope" and out["meta"]["route"].endswith("+check_refused")
        else:
            assert out["doubts"] == [plan_check.DOUBT]


def test_a_replan_whose_call_failed_refuses_nothing(monkeypatch):
    """Fable review 12/8: a timeout or an API error of the replan mends nothing: the first answer with DOUBT, as before."""
    failed = plan_check.CheckReply(ok=False, kind="missing_step", reason="합이 없음.")
    monkeypatch.setattr(multi_graph.plan_check, "check", lambda *a, **k: (failed, None, {"status": "ok"}))
    monkeypatch.setattr(multi_graph, "tables_text", lambda question, res: "")
    monkeypatch.setattr(multi_graph, "step_plan_multi_llm",
                        lambda inp, res, *, llm: PlanMultiOut(route="failed", meta={"plan_status": "timeout"}))
    policy = PlanPolicy(plan_check="on", check_fail="on")
    runtime = SimpleNamespace(context=adapters.StatContext(llm=None, policy=policy))
    out = multi_graph.plan_check_node(_multi_res())(_multi_state(), runtime)
    assert out["step_route"] == "ok" and out["doubts"] == [plan_check.DOUBT]
    assert out["records"][-1].attributes["check.final"] == "kept_doubt"


def test_several_tables_lack_a_name_only_when_no_table_holds_it():
    reply = plan_check.CheckReply(ok=False, kind="cell", reason="r")
    meta = {"asked": {"needs": ["가상직종"]}}
    lacking = SimpleNamespace(index=SimpleNamespace(axes={}), table=SimpleNamespace(meta=SimpleNamespace(tbl_nm="가상 표")))
    holding = SimpleNamespace(index=SimpleNamespace(axes={}), table=SimpleNamespace(meta=SimpleNamespace(tbl_nm="가상직종 표")))
    assert multi_graph._lacking(reply, meta, SimpleNamespace(tables=[lacking, lacking])) == ["가상직종"]
    assert multi_graph._lacking(reply, meta, SimpleNamespace(tables=[lacking, holding])) == []


# ---------------------------------------------------------------- R2/R7: what was asked against the plan


def test_check_asked_shadow_writes_what_was_asked_and_changes_nothing():
    off, _ = ask(OK)
    shadow, client = ask(ASKED_OK, check_asked="shadow")
    assert len(sent(client, plan_check.ASKED_PROMPT)) == 1 and not sent(client, plan_check.SYSTEM_PROMPT)
    assert shadow.stat_answer.result == off.stat_answer.result
    assert "요리사" in spans(shadow, plan_check.SPAN)[0]["attributes"]["check.asked"]
    assert "match" in shadow.decision_metadata["plan_check"]


def _step(sid, op, inputs=(), **more):
    return SimpleNamespace(id=sid, op=op, inputs=lambda: list(inputs), **more)


def _plan(*steps, show):
    return SimpleNamespace(steps=list(steps), show=list(show))


def test_an_operation_is_compared_only_when_the_question_asks_it():
    plan = _plan(_step("a", "select"), _step("b", "select"), show=["a", "b"])
    said = {"ops": ["sum"], "answer": "value"}
    assert asked_match.match("가상 A와 B를 합하면?", said, plan, []).missing == ["sum"]
    found = asked_match.match("가상 A와 B는?", said, plan, [])
    assert found.missing == [] and found.unsupported == ["sum"] and not found.failed
    summed = _plan(_step("a", "select"), _step("s", "aggregate", ["a"], fn="sum"), show=["s"])
    assert asked_match.match("가상 A와 B를 합하면?", said, summed, []).missing == []


def test_a_block_that_does_not_reach_the_answer_does_not_count():
    plan = _plan(_step("a", "select"), _step("s", "aggregate", ["a"], fn="sum"), show=["a"])
    assert asked_match.match("가상 값을 합하면?", {"ops": ["sum"]}, plan, []).missing == ["sum"]


def test_a_share_of_a_cell_over_itself_fails():
    facts = [Fact(id="f1", value=10.0, source_ref="X|T1|01|2024", unit="명", period="2024"),
             Fact(id="f2", value=10.0, source_ref="X|T1|01|2024", unit="명", period="2024"),
             Fact(id="f3", value=100.0, unit="%", derivation="f1 / f2 * 100", round=1)]
    plan = _plan(_step("a", "select"), _step("c", "combine", ["a"], fn="share"), show=["c"])
    found = asked_match.match("가상 값의 비율은?", {"ops": ["share"]}, plan, facts)
    assert found.same_cell and found.failed and found.missing == []


def test_a_share_read_from_a_cell_in_percent_is_computed():
    facts = [Fact(id="f1", value=12.5, source_ref="X|T1|01|2024", unit="%", period="2024")]
    plan = _plan(_step("a", "select"), show=["a"])
    assert asked_match.match("가상 값의 비율은?", {"ops": ["share"]}, plan, facts).missing == []
    assert asked_match.match("가상 값의 비율은?", {"ops": ["share"]}, plan, []).missing == ["share"]


def test_on_fails_a_passed_check_by_the_comparison_and_shadow_does_not():
    plan = _plan(_step("a", "select"), show=["a"])
    meta = {"status": "ok", "asked": {"ops": ["sum"]}}
    passed = plan_check.CheckReply(ok=True)
    reply, out = check_handling.combined(passed, meta, "가상 값을 합하면?", plan, [], "on")
    assert reply.ok is False and reply.kind == "missing_step" and out["by"] == "match"
    reply, out = check_handling.combined(passed, meta, "가상 값을 합하면?", plan, [], "shadow")
    assert reply.ok is True and out["match"]["missing"] == ["sum"]
    assert check_handling.combined(None, meta, "q", plan, [], "on") == (None, meta)  # no check: it passes
    failed = plan_check.CheckReply(ok=False, kind="missing_step", reason="r")
    assert "[대조]" in check_handling.hints(failed, out, "on")[-1]
    assert check_handling.hints(failed, out, "shadow") == [plan_check.hint(failed)]  # shadow: the replan as before


def test_the_asked_prompt_is_the_checker_prompt_with_what_was_asked():
    assert plan_check.ASKED_PROMPT != plan_check.SYSTEM_PROMPT and '"asked"' in plan_check.ASKED_PROMPT
    assert '"asked"' not in plan_check.SYSTEM_PROMPT


def test_names_of_a_whole_or_an_operation_are_not_looked_for():
    index = SimpleNamespace(axes={"직종별": SimpleNamespace(labels={"01": "요리사"})})
    assert asked_match.missing_names({"needs": ["전체 요리사 비율"]}, index, "가상 표") == []
    assert asked_match.missing_names({"needs": ["가상직종 수"], "whole": "전체"}, index, "가상 표") == ["가상직종 수"]
    assert asked_match.cell_confirmed("formula", {"needs": ["가상직종"]}, index) == []
    assert asked_match.missing_names({"needs": ["가상직종", "요리사"]}, index, "가상 표") == []  # not every name lacks
    assert asked_match._words("종합병원 수") == ["종합병원"]  # an operation word only at a word's end
    places = SimpleNamespace(axes={"행정구역별": SimpleNamespace(labels={"11": "서울특별시"})})
    assert asked_match.missing_names({"needs": ["서울시 인구"]}, places, "인구 표") == []


# ---------------------------------------------------------------- R0: records


def test_check_log_keeps_the_replan_and_why_it_was_not_used():
    answer, _ = ask(BAD, BAD, check_log="on")
    plan_span = spans(answer, "analyze.llm_plan")[0]["attributes"]
    assert '"steps"' in plan_span["plan.body"] and plan_span["plan.placed"] is True
    result = spans(answer, check_handling.SPAN)[0]["attributes"]
    assert result["check.final"] == "kept_doubt" and result["replan.why"] == "second_check_failed"
    assert result["replan.route"] == "placed" and result["replan.adopted"] is False


def test_without_check_log_the_replan_keeps_no_plan_on_its_span():
    answer, _ = ask(BAD, BAD, check_fail="shadow")
    assert "plan.body" not in spans(answer, "analyze.llm_plan")[0]["attributes"]
    assert set(spans(answer, check_handling.SPAN)[0]["attributes"]) == {"check.final"}


# ---------------------------------------------------------------- R3 / P2


def test_a_year_outside_19xx_20xx_is_read_only_with_year_wide():
    assert judge_question.asked_periods("2100년 가상 값은?").singles == ()
    with judge_question.year_wide(True):
        assert judge_question.asked_periods("2100년 가상 값은?").singles == ("2100",)
        assert judge_question.asked_periods("2100년생 가상 인구는?").singles == ()  # a cohort
        assert judge_question.asked_periods("가상 값 2100명").singles == ()  # a count
        assert judge_question.asked_periods("2024년 가상 값은?").singles == ("2024",)  # as before
        assert judge_question.asked_periods("2100년 대구 가상 값은?").singles == ("2100",)  # 대구 is no decade
        assert judge_question.asked_periods("2100년대 가상 값은?").singles == ()
    assert not judge_question.year_wide_on()


def test_a_projection_says_both_defaults_only_with_proj_note():
    applied = {"period": "latest (2072)", "시나리오별": "중위 추계"}
    before = render_text.default_sentence(applied)
    assert "가장 최근 시점인 2072년" in before
    with render_text.proj_note(True):
        said = render_text.default_sentence(applied)
        assert said == "질문에 시점과 시나리오별이(가) 없어 2072년 중위 추계값으로 답합니다."
        assert "저위 추계값" in render_text.default_sentence({"period": "latest (2072)", "가정별": "저위"})
        # no scenario: a table of counts says its latest period as before
        assert "가장 최근 시점인 2024년" in render_text.default_sentence({"period": "latest (2024)"})
    assert render_text.default_sentence(applied) == before
    with render_text.proj_note(True, 2080):  # a latest period not after this year was counted: as before
        assert render_text.default_sentence(applied) == before


# ---------------------------------------------------------------- R2/R7 (2차): cue words inside names, totals, measures


def test_a_cue_inside_a_name_of_the_table_is_not_an_ask():
    names = [asked_match.squash("가상합계지수"), asked_match.squash("가상 평균값")]
    assert asked_match.cued("sum", "2023년 가상합계 지수는?")  # no names: every cue counts
    assert not asked_match.cued("sum", "2023년 가상합계 지수는?", names)
    assert not asked_match.cued("avg", "가상 평균값은?", names)
    assert asked_match.cued("sum", "가상합계 지수를 모두 합하면?", names)  # the ask outside the name still counts
    assert not asked_match.cued("diff", "가상 A가 B보다 많아?")  # a comparison asks for no difference


def test_a_short_name_equal_to_the_cue_does_not_hide_it():
    assert asked_match.cued("avg", "가상 값의 평균은?", ["평균"])  # a category named just "평균" says nothing


def test_reading_a_total_cell_counts_as_a_sum():
    total = SimpleNamespace(total=True)
    plan = _plan(_step("a", "select", item=total, dims={}), show=["a"])
    assert asked_match.match("가상 값을 모두 합하면?", {"ops": ["sum"]}, plan, []).missing == []
    plain = _plan(_step("a", "select", item=SimpleNamespace(total=False), dims={}), show=["a"])
    assert asked_match.match("가상 값을 모두 합하면?", {"ops": ["sum"]}, plain, []).missing == ["sum"]


def _read(label: str) -> Fact:
    return Fact(id="f1", value=1.0, source_ref="X|T1|01|2024", unit="명", period="2024", dims={"항목": label})


def test_a_measure_the_table_holds_and_the_plan_did_not_read_is_missing():
    names = [asked_match.squash(n) for n in ("가상출생수", "가상사망수")]
    plan = _plan(_step("a", "select"), show=["a"])
    said = {"ops": ["lookup"], "metrics": ["가상출생수", "가상사망수"]}
    found = asked_match.match("가상출생수와 가상사망수는?", said, plan, [_read("가상출생수")], names)
    assert found.metrics_missing == ["가상사망수"] and found.failed
    assert asked_match.match("q", said, plan, [_read("가상출생수"), _read("가상사망수")], names).metrics_missing == []
    # a measure the table does not hold is left to the cell check; no names: nothing compared
    assert asked_match.match("q", {"metrics": ["가상혼인수"]}, plan, [_read("가상출생수")], names).metrics_missing == []
    assert asked_match.match("q", said, plan, [_read("가상출생수")]).metrics_missing == []


def test_a_missing_measure_fails_the_check_as_a_cell_and_hints_it():
    names = [asked_match.squash(n) for n in ("가상출생수", "가상사망수")]
    plan = _plan(_step("a", "select"), show=["a"])
    meta = {"status": "ok", "asked": {"ops": ["lookup"], "metrics": ["가상출생수", "가상사망수"]}}
    reply, out = check_handling.combined(plan_check.CheckReply(ok=True), meta, "가상출생수와 가상사망수는?", plan,
                                         [_read("가상출생수")], "on", names)
    assert reply.ok is False and reply.kind == "cell" and out["match"]["metrics_missing"] == ["가상사망수"]
    assert "지표 '가상사망수' 읽기" in check_handling.hints(reply, out, "on")[-1]


def test_a_cell_read_without_its_item_label_is_not_compared():
    names = [asked_match.squash(n) for n in ("가상출생수", "가상사망수")]
    plan = _plan(_step("a", "select"), show=["a"])
    bare = Fact(id="f1", value=1.0, source_ref="X|T1|01|2024", unit="명", period="2024", dims={"성별": "계"})
    said = {"metrics": ["가상사망수"]}
    assert asked_match.match("q", said, plan, [bare], names).metrics_missing == []


def test_a_measure_found_only_in_the_table_name_is_not_held():
    index = SimpleNamespace(axes={"항목": SimpleNamespace(labels={"1": "계", "2": "가상종합"})})
    names = asked_match.table_names(index, "가상병상수")
    plan = _plan(_step("a", "select"), show=["a"])
    found = asked_match.match("가상병상수는?", {"metrics": ["가상병상수"]}, plan, [_read("계")], names)
    assert found.metrics_missing == [] and "가상병상수" in names and names.labels == ["계", "가상종합"]
    both = asked_match.joined([names, asked_match.table_names(index, "가상다른표")])
    assert both.labels == ["계", "가상종합", "계", "가상종합"]


def test_a_total_read_with_several_members_is_not_a_sum():
    several = SimpleNamespace(total=False, codes=["11", "21"], children_of=None)
    plan = _plan(_step("a", "select", item=SimpleNamespace(total=True, codes=[], children_of=None),
                       dims={"시도": several}), show=["a"])
    assert asked_match.match("가상 A와 B를 합하면?", {"ops": ["sum"]}, plan, []).missing == ["sum"]
    two = _plan(_step("a", "select", item=SimpleNamespace(total=True, codes=[], children_of=None), dims={}),
                _step("b", "select"), show=["a", "b"])
    assert asked_match.match("가상 값을 모두 합하면?", {"ops": ["sum"]}, two, []).missing == ["sum"]


# ---------------------------------------------------------------- 2차 덤·R8: a wide range, the answer model's line, subtotals


def test_two_wide_years_joined_are_a_range_only_with_year_wide():
    for said in ("2050~2100년 가상 값", "2050년부터 2100년까지 가상 값", "1890-1910년 가상 값"):
        with judge_question.year_wide(True):
            on = judge_question.asked_periods(said)
        assert on.ranges and not on.singles, said
        assert not judge_question.asked_periods(said).ranges, said  # off: as before
    with judge_question.year_wide(True):
        assert judge_question.asked_periods("2020~2024년 가상 값").ranges == (("2020", "2024"),)  # read as before
        assert judge_question.asked_periods("2100년 가상 값").singles == ("2100",)


def test_the_answer_model_is_told_to_say_a_projection_as_the_sentence_does():
    applied = {"period": "latest (2072)", "가정별": "중위"}
    assert render_text.projection_caution(applied) is None  # off: nothing added
    with render_text.proj_note(True, 2026):
        line = render_text.projection_caution(applied)
        assert "2072년 중위 추계값" in line and "가장 최근" in line
        assert render_text.projection_caution({"period": "latest (2024)"}) is None
    with render_text.proj_note(True, 2080):
        assert render_text.projection_caution(applied) is None


_STEMS = {"1": "가상인구A(천명): 계(15~64세)", "2": "가상인구A(천명): 15~24세", "3": "- 구성비(%): 15~24세",
          "4": "가상인구B(천명): 65세+", "5": "가상인구B(천명): 70세+"}


def test_a_stemmed_total_beside_other_stems_is_a_subtotal_only_with_subtotal_fix():
    from kosis_chat.judge import subtotal

    axis = SimpleNamespace(labels=_STEMS, has_total=True)
    assert subtotal.has_total(axis) and subtotal.axis_total(_STEMS["1"], axis)  # off: as before
    with subtotal.subtotal_fix(True):
        assert not subtotal.has_total(axis) and not subtotal.axis_total(_STEMS["1"], axis)


def test_other_totals_are_read_as_before_with_subtotal_fix():
    from kosis_chat.judge import subtotal

    kept = [{"1": "가상 남편의 연령별: 계", "2": "15 - 19세", "3": "20 - 24세"},  # a stem with no other stem: a total
            {"1": "가상인구A(천명): 계(15~64세)", "2": "가상인구A(천명): 15~24세"},  # one stem only
            {"1": "계", "2": "가상가구_계", "3": "가상가구_1인"},
            {"1": "가상가구_계", "2": "가상주택_계", "3": "가상주택_아파트"}]
    with subtotal.subtotal_fix(True):
        for labels in kept:
            axis = SimpleNamespace(labels=labels, has_total=True)
            assert subtotal.has_total(axis), labels
            assert [subtotal.axis_total(lab, axis) for lab in labels.values()] == \
                   [judge_question.is_total(lab) for lab in labels.values()], labels


def test_the_rules_leave_a_category_with_only_subtotals_open():
    from kosis_chat.analyze import rules
    from kosis_chat.judge import subtotal

    axis = SimpleNamespace(name="가상인구종류별", labels=_STEMS, parents={c: None for c in _STEMS}, has_total=True)
    index = SimpleNamespace(axes={"가상인구종류별": axis})
    assert rules._total(index, "가상인구종류별") == "1"
    with subtotal.subtotal_fix(True):
        assert rules._total(index, "가상인구종류별") is None


def test_a_ratio_row_under_one_stem_does_not_make_its_total_a_subtotal():
    from kosis_chat.judge import subtotal

    one = {"1": "가상인구A(천명): 계(15~64세)", "2": "가상인구A(천명): 15~24세", "3": "- 구성비(%): 15~24세"}
    with subtotal.subtotal_fix(True):
        assert subtotal.has_total(SimpleNamespace(labels=one, has_total=True))


def test_compute_does_not_default_a_category_to_a_subtotal():
    from kosis_chat.compute import resolve
    from kosis_chat.judge import subtotal

    axis = SimpleNamespace(name="가상인구종류별", labels=_STEMS, parents={c: None for c in _STEMS}, depth=lambda c: 0)
    assert resolve._totals(axis) == ["1"]
    with subtotal.subtotal_fix(True):
        assert resolve._totals(axis) == []


def test_numbers_that_are_not_years_are_not_a_wide_range():
    with judge_question.year_wide(True):
        assert judge_question.asked_periods("가상 값 1000부터 2000까지").ranges == ()
