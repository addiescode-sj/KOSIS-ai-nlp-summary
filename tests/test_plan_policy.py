"""T1-34 P1-b (PlanPolicy): the grade of the rules' plan on the service graph, the caveat of a suspect plan, the model's
plan for it, the refusal in place of the fallback chatbot, and the plan prompts' two layouts.

The tables are made up (가상 데이터) and the model is a mock. The default policy must change nothing: every other test
of the pipeline runs with it.
"""

from __future__ import annotations

import json

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze import confidence, multi, write
from kosis_chat.analyze.schemas import Confidence, Plan, Signal
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import LLMConfig, PlanPolicy, load_resources

YEARS = ("2020", "2021", "2022")
REGIONS = (("00", "전국"), ("11", "서울특별시"), ("26", "부산광역시"), ("41", "경기도"))
SEXES = (("0", "계"), ("1", "남자"), ("2", "여자"))
SUSPECT = "2021년 수도권 인구는 몇 명이야?"  # "수도권" is no label: the rules answer with the total of 시도별


def people():
    out = []
    for y, year in enumerate(YEARS):
        for r, (rc, rl) in enumerate(REGIONS):
            for s, (sc, sl) in enumerate(SEXES):
                v = 1000 * (r + 1) + 100 * s + 7 * y
                out.append({"period": year, "item_id": "T1", "item_name": "인구수", "unit": "명",
                            "dim1_name": "시도별", "dim1_code": rc, "dim1_label": rl,
                            "dim2_name": "성별", "dim2_code": sc, "dim2_label": sl, "value_raw": str(v), "value": v})
    return out


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    folder = tmp_path_factory.mktemp("plan_policy") / "data"
    catalog = {"survey_name": "가상 인구총조사", "organization": "가상 기관", "table_name": "가상 시도별 성별 인구",
               "period": "년", "url": "https://example.invalid/t"}
    return load_table(write_table(folder, "FAKE34_POLICY", people(), catalog))


def sentence(system: str, user: str) -> str:
    """A compose reply that cites the first fact; anything else the mock is asked gets a reply no step can use."""
    return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False) if system not in PLAN_PROMPTS else "계획 없음"


PLAN_PROMPTS = (write.SYSTEM_PROMPT,)


def bot(table, policy=None, client=None):
    return StatPipeline(table, client=client or MockClient(sentence), org_id="101", policy=policy)


def rules_span(answer):
    return next(s for s in answer.decision_metadata["spans"] if s["name"] == "analyze.rules")


# ---------------------------------------------------------------- the policy object


def test_the_default_policy_is_the_old_behaviour_and_is_hashable():
    assert PlanPolicy() == PlanPolicy(confidence="off", fallback="chatbot", plan_layout="v1", plan_llm=None)
    policy = PlanPolicy(confidence="model", plan_llm=LLMConfig(api_key="secret-key", model="m", provider="mock"))
    assert hash(policy) == hash(policy.model_copy())
    assert "secret-key" not in json.dumps(policy.record())


def test_the_record_holds_every_switch():
    """T3-79 added the fill's switches and group_sum, T3-86 cond_fill, T3-87 ask_kind, T3-100 conf_gate; each default is the
    behaviour before it."""
    assert PlanPolicy().record() == {
        "confidence": "off", "fallback": "chatbot", "plan_layout": "v1", "plan_llm": None,
        "group_sum": "off", "fill_log": "off", "today": None, "rank_totals": "off",
        "cond_fill": "off", "ask_kind": "off",
        "json_plan": "off", "json_checks": "on", "conf_gate": "off", "multi_names": "off", "multi_mode": "plan", "single_mode": "plan", "ask_shape": "off",
        "table_rewrite": "off", "region_short": "off", "period_cap": "off", "rank_n": "off", "unit_label": "off",
        "plan_check": "off", "answer_pick": "off",
        "check_log": "off", "year_wide": "off", "proj_note": "off", "check_fail": "off", "check_asked": "off",
        "subtotal_fix": "off", "check_claims": "off", "ratio_dir": "off", "rate_gate": "off"}
    assert set(PlanPolicy.model_fields) == set(PlanPolicy().record())


# ---------------------------------------------------------------- what a suspect plan says


def graded():
    return Confidence(grade="suspect", signals=(
        Signal(code="S1", kind="region_defaulted", grade="suspect", axis="시도별", words=("수도권",)),
        Signal(code="S1", kind="age_absent", grade="suspect", words=("20대",)),
        Signal(code="S2", kind="bound_unused", grade="suspect", words=("3명이상",)),
        Signal(code="S3", kind="relative_year", grade="suspect", words=("올해",))))


def test_caveat_texts_name_no_number():
    texts = confidence.doubt_texts(graded())
    assert len(texts) == 4 and "'수도권'" in texts[0] and "시도별 전체 기준" in texts[0]
    assert not any(ch.isdigit() for text in texts for ch in text)  # "20대" is said as the age condition


def test_hints_are_the_conditions_only():
    hints = confidence.hints(graded())
    assert len(hints) == 3 and "'20대'" in hints[1] and not any("올해" in h for h in hints)  # S3 is not a hint


# ---------------------------------------------------------------- the one-table graph


def test_off_does_not_grade(table):
    answer = bot(table).ask(SUSPECT)
    assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["route"] == "rules"
    assert "confidence" not in rules_span(answer)["attributes"]
    assert not any("수도권" in c.text for c in answer.stat_answer.caveats)


def test_note_says_what_the_rules_could_not_read(table):
    answer = bot(table, PlanPolicy(confidence="note")).ask(SUSPECT)
    stat = answer.stat_answer
    assert stat.outcome == "answered" and answer.decision_metadata["route"] == "rules"
    assert rules_span(answer)["attributes"]["confidence"] == "suspect"
    assert "region_defaulted" in rules_span(answer)["attributes"]["signals"]
    assert any(c.kind == "default_applied" and "수도권" in c.text for c in stat.caveats)
    assert "수도권" in stat.text  # shown as a '참고:' line


def test_note_leaves_a_confirmed_plan_alone(table):
    answer = bot(table, PlanPolicy(confidence="note")).ask("2021년 서울 남자 인구는 몇 명이야?")
    assert rules_span(answer)["attributes"]["confidence"] == "confirmed"
    assert not any(c.kind == "default_applied" for c in answer.stat_answer.caveats)


def test_model_gets_the_hints_and_the_rules_answer_when_it_fails(table):
    client = MockClient(sentence)
    answer = bot(table, PlanPolicy(confidence="model"), client).ask(SUSPECT)
    stat = answer.stat_answer
    plans = [user for system, user in client.calls if system == write.SYSTEM_PROMPT]
    assert plans and write.HINTS_HEAD in plans[0] and "'수도권'" in plans[0]
    assert stat.outcome == "answered" and answer.decision_metadata["route"] == "rules+suspect"
    assert any("수도권" in c.text for c in stat.caveats)


def test_model_plan_replaces_a_suspect_plan(table):
    plan = json.dumps({"steps": [{"id": "a", "op": "select", "item": {"codes": ["T1"]},
                                  "dims": {"시도별": {"codes": ["11"]}}, "periods": {"kind": "list", "periods": ["2021"]}}],
                       "show": ["a"], "present": "value"})
    client = MockClient(lambda system, user: plan if system == write.SYSTEM_PROMPT else sentence(system, user))
    answer = bot(table, PlanPolicy(confidence="model"), client).ask(SUSPECT)
    stat = answer.stat_answer
    assert stat.outcome == "answered" and answer.decision_metadata["route"] == "llm_plan"
    assert any(f.source_ref and "|11|" in f.source_ref for f in stat.result.facts)
    assert not any("수도권" in c.text for c in stat.caveats)  # the rules' doubts are not said about the model's plan


def test_refuse_in_place_of_the_fallback_chatbot(pop_path):
    """"2023년 남자는?" on the made-up population table: the rules cannot settle the item, the mock fills and plans
    nothing usable. The default policy sends it to the chatbot (tests/test_pipeline.py); "refuse" answers a refusal."""
    client = MockClient(lambda system, user: "쓸 수 없는 답")
    answer = bot(load_table(pop_path), PlanPolicy(fallback="refuse"), client).ask("2023년 남자는?")
    assert answer.stat_answer is not None and answer.stat_answer.outcome == "refused"
    assert answer.decision_metadata["route"] == "llm_plan+failed"


# ---------------------------------------------------------------- the plan prompts' layouts


def test_plan_prompt_layouts(table):
    res = load_resources(table)
    rule = Plan(SUSPECT, "value", {}, ["2021"])
    old = write.user_prompt(SUSPECT, res.index, rule)
    assert old.startswith("[질문]") and old.endswith(write.EXAMPLES) and write.HINTS_HEAD not in old
    new = write.user_prompt(SUSPECT, res.index, rule, hints=["'수도권': 지역 조건."], layout="v2")
    assert new.startswith(write.EXAMPLES_HEAD) and new.endswith(write.QUESTION_TAIL)
    # the table's own heading: the line before the examples also says "[분류 목록]" (EXAMPLES_HEAD), so find it after them
    menu = new.index("[분류 목록] (항목은", new.index(write.EXAMPLES))
    assert new.index(write.EXAMPLES) < menu < new.index(write.HINTS_HEAD) < new.index("[질문]")
    assert multi.user_prompt.__defaults__ == ("v1", False, None)  # T3-99: names off by default; T3-112: no hints
