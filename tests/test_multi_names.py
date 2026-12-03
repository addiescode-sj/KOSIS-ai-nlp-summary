"""T3-99: the multi-table plan (graph/multi.py, analyze/multi.py) on made-up tables (가상 데이터).

D0: why a multi-table plan was not answered is kept on its plan spans (refusal_kind, the problems), nothing else changes.
D1 (PlanPolicy.multi_names "on"): a code a table does not have is said back with that table's nearest names, and the
prompt shows a long category's names nearest to the question; "off" keeps the prompt and the problems as before.
"""

import json

from conftest import write_table
from kosis_chat.analyze import multi
from kosis_chat.data.loader import load_table
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import MultiStatPipeline
from kosis_chat.schemas.resources import PlanPolicy

from test_multi_compute import CATALOG, rows  # isort: skip

import pytest  # isort: skip


def jobs_rows(base):
    """A table with a long category (70 job names, one of them '등대 유리 닦이')."""
    jobs = [("000", "계")] + [(f"{i:03d}", f"일반 직무 {i}") for i in range(1, 70)] + [("900", "등대 유리 닦이")]
    out = []
    for p_no, period in enumerate(("2023", "2024")):
        for j_no, (code, label) in enumerate(jobs):
            out.append({"period": period, "item_id": "T1", "item_name": "종사자수", "unit": "명",
                        "dim1_name": "직무별", "dim1_code": code, "dim1_label": label,
                        "value_raw": str(base + j_no + p_no), "value": base + j_no + p_no})
    return out


@pytest.fixture
def tables(tmp_path):
    folder = tmp_path / "data"
    out = {"FAKE_BIRTH": load_table(write_table(folder, "FAKE_BIRTH", rows("T1", "출생아수", "명", 1000),
                                                CATALOG | {"table_name": "가상 출생"})),
           "FAKE_JOBS": load_table(write_table(folder, "FAKE_JOBS", jobs_rows(100), CATALOG | {"table_name": "가상 직무별 종사자"}))}
    return out


def scripted(*plans):
    queue = [json.dumps(p, ensure_ascii=False) for p in plans]
    seen = []

    def reply(system, user):
        if system == multi.SYSTEM_PROMPT:
            seen.append(user)
            return queue.pop(0)
        return "no json"
    client = MockClient(reply)
    client.seen = seen
    return client


BAD = {"steps": [{"id": "a", "op": "select", "table": "A", "item": {"codes": ["T1"]},
                  "dims": {"행정구역별": {"codes": ["11"]}}, "periods": {"kind": "list", "periods": ["2024"]}},
                 {"id": "b", "op": "select", "table": "B", "item": {"codes": ["T1"]},
                  "dims": {"직무별": {"codes": ["유리 닦기"]}}, "periods": {"kind": "list", "periods": ["2024"]}},
                 {"id": "r", "op": "combine", "a": "b", "b": "a", "fn": "ratio"}],
       "show": ["a", "b", "r"], "present": "compare"}


def ask(tables, policy, *plans):
    client = scripted(*plans)
    pipe = MultiStatPipeline([tables["FAKE_BIRTH"], tables["FAKE_JOBS"]], client=client, org_ids=["101", "101"],
                             policy=policy)
    return pipe.ask("2024년 서울 출생아 대비 등대 유리 닦기 종사자 비율"), client


def plan_spans(answer):
    return [s for s in answer.decision_metadata["spans"] if s.get("name", "").startswith("analyze.llm_plan")]


def test_d0_a_plan_that_never_places_is_recorded_as_plan_failed_and_answered_as_before(tables):
    answer, _ = ask(tables, PlanPolicy(), BAD, BAD)
    stat = answer.stat_answer
    assert stat.outcome == "refused" and stat.refusal.reason == "class_mismatch"  # as before T3-99
    assert answer.decision_metadata["refusal_kind"] == "plan_failed"
    attrs = plan_spans(answer)[-1]["attributes"]
    assert attrs["refusal_kind"] == "plan_failed" and "유리 닦기" in attrs["plan_retry_problems"]


def test_d0_a_placed_plan_records_nothing(tables):
    good = json.loads(json.dumps(BAD))
    good["steps"][1]["dims"]["직무별"]["codes"] = ["900"]
    answer, _ = ask(tables, PlanPolicy(), good)
    assert answer.stat_answer.outcome == "answered"
    assert "refusal_kind" not in answer.decision_metadata
    assert all("refusal_kind" not in s["attributes"] for s in plan_spans(answer))


def test_d1_off_says_the_problem_as_before_and_on_adds_the_nearest_names(tables):
    _, client = ask(tables, PlanPolicy(), BAD, BAD)
    assert "가까운 값" not in client.seen[1]
    answer, client = ask(tables, PlanPolicy(multi_names="on"), BAD, BAD)
    assert "표 B의 직무별에서 '유리 닦기'에 가까운 값: 900=등대 유리 닦이" in client.seen[1]
    assert answer.decision_metadata["refusal_kind"] == "plan_failed"


def test_d1_the_retry_with_a_near_name_is_answered(tables):
    good = json.loads(json.dumps(BAD))
    good["steps"][1]["dims"]["직무별"]["codes"] = ["900"]
    answer, _ = ask(tables, PlanPolicy(multi_names="on"), BAD, good)
    stat = answer.stat_answer
    assert stat.outcome == "answered"
    assert any((f.source_ref or "").startswith("FAKE_JOBS|") and "|900|" in f.source_ref for f in stat.result.facts)


def test_d1_on_shows_a_long_category_s_names_nearest_to_the_question(tables):
    _, off = ask(tables, PlanPolicy(), BAD, BAD)
    _, on = ask(tables, PlanPolicy(multi_names="on"), BAD, BAD)
    assert "900=등대 유리 닦이" not in off.seen[0]  # 71 names: the menu shows the top level only
    assert "900=등대 유리 닦이" in on.seen[0]


def test_the_policy_default_and_record():
    assert PlanPolicy().multi_names == "off" and PlanPolicy(multi_names="on").record()["multi_names"] == "on"
