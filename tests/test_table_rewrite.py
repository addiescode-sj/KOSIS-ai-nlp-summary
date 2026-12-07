"""T3-104 (PlanPolicy.table_rewrite): the question rewritten in the table's names, the code's checks of the rewrite and
the one model call. The table is made up (no real table's names)."""

from __future__ import annotations

import json
from itertools import product

import pytest

from kosis_chat.analyze import rules, table_rewrite, table_slots
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import MockClient
from kosis_chat.prepare.index import index_of
from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta
from kosis_chat.schemas.resources import PlanPolicy


def labels(*names):
    return tuple((f"{i:02d}", name) for i, name in enumerate(names))


HEAD = ("가구주성별", labels("계", "남편", "아내"))
SIZE = ("가구원수별", labels("계", "1~2명", "3~5명", "6명 이상"))


# a composition in % (the parts of every head add up to 계 = 100): 3명 이상 = '3~5명' + '6명 이상'
SHARE = {("남편", "3~5명"): 35.0, ("남편", "6명 이상"): 15.0, ("아내", "3~5명"): 30.0, ("아내", "6명 이상"): 10.0}


def table():
    cells = []
    names = [HEAD[0], SIZE[0]]
    for year, *row in product(("2030", "2031"), HEAD[1], SIZE[1]):
        head, size = row[0][1], row[1][1]
        value = 100.0 if size == "계" else SHARE.get((head, size), 100.0 - sum(
            v for (h, _), v in SHARE.items() if h == head) if head != "계" else 50.0 if size == "1~2명" else 25.0)
        cells.append(Cell(
            "가구 비율", {n: label for n, (_, label) in zip(names, row)}, year, str(value), "%",
            "|".join(("T1", *(code for code, _ in row), year)), {n: code for n, (code, _) in zip(names, row)}, "T1",
            "ok", value, value, "ok"))
    meta = TableMeta("FAKE102", "가상 등대지기 가구 비율", "가상 조사", "가상 기관", "Y", "https://example.invalid/t",
                     "2031-01-01", "parquet", "0")
    return TableInput(meta, tuple(cells))


def index():
    return index_of(table())


QUESTION = "2030년 3명 이상 가구 비율을 남자 여자로 비교해줘"
GOOD = "2030년 '남편'과 '아내'의 3명 이상 가구 비율 차이"


def test_a_rewrite_in_the_tables_names_passes():
    assert table_rewrite.check(QUESTION, GOOD, index()) == []


@pytest.mark.parametrize("rewrite, problem", [
    ("", "empty"),
    (QUESTION, "unchanged"),
    ("2030년 남편과 아내의 3명 이상 가구 비율 차이", "no_name"),
    ("2030년 '남성'의 '3~5명' 비율과 '아내'의 '3~5명' 비율의 차이", "not_a_name:남성"),
    ("'남편'의 '3~5명' 비율과 '아내'의 '3~5명' 비율의 차이", "number_dropped:2030"),
    ("2031년과 2030년 '남편'의 '3~5명' 비율", "number_new:2031"),
    ("2030년 '남편'의 '3~5명' 값과 '아내'의 '3~5명' 값의 차이", "word_dropped:비율"),
])
def test_what_code_finds_wrong(rewrite, problem):
    assert problem in table_rewrite.check(QUESTION, rewrite, index())


def test_the_menu_lists_the_tables_names_and_periods():
    text = table_rewrite.menu(index(), "가상 표")
    assert "남편" in text and "6명 이상" in text and "2030~2031" in text and "%" in text


def test_one_call_and_a_rejected_reply_is_not_used():
    client = MockClient(['{"question": "2030년 \'남성\' 비율"}'])
    sentence, call, meta = table_rewrite.ask(QUESTION, index(), "가상 표", ModelAccess(lambda: client, lambda: "mock"))
    assert sentence is None and meta["status"] == "rejected" and call is not None


def test_a_sound_reply_is_returned():
    client = MockClient(['{"question": "' + GOOD.replace("'", "\\'").replace("\\'", "'") + '"}'])
    sentence, _, meta = table_rewrite.ask(QUESTION, index(), "가상 표", ModelAccess(lambda: client, lambda: "mock"))
    assert sentence == GOOD and meta["status"] == "ok"


def test_the_rules_read_the_rewrite_in_the_tables_names():
    idx = index()
    plan = rules.rule_plan(GOOD, idx, group_sum=True, group_chain=True)
    assert set(plan.codes.get("가구주성별", [])) == {"01", "02"}


def test_off_by_default():
    assert PlanPolicy().table_rewrite == "off"
    assert PlanPolicy().record()["table_rewrite"] == "off"


# ---------------------------------------------------------------- on the one-table graph


def answered(rewrite_reply, *, on="on", slots_reply="{}"):
    """(the answer, the client) of QUESTION with the rewrite's reply; the other prompts get replies that place nothing."""
    from kosis_chat.analyze import fill, pick, write
    from kosis_chat.pipeline import StatPipeline

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return rewrite_reply
        if system == table_slots.SYSTEM_PROMPT:
            return slots_reply
        if system == pick.SYSTEM_PROMPT:
            return "{}"
        if system in (write.SYSTEM_PROMPT, fill.SYSTEM_PROMPT):
            return "계획 없음"
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    client = MockClient(say)
    policy = PlanPolicy(cond_fill="full", fallback="refuse", group_sum="chain", ask_shape="on", table_rewrite=on)
    return StatPipeline(table(), client=client, org_id="101", policy=policy).ask(QUESTION), client


def test_off_asks_no_rewrite():
    answer, client = answered(json.dumps({"question": GOOD}, ensure_ascii=False), on="off")
    assert all(system != table_rewrite.SYSTEM_PROMPT for system, _ in client.calls)
    assert "rewrite" not in answer.decision_metadata


def test_a_sound_rewrite_is_planned_by_the_rules_and_computed_by_code():
    answer, _ = answered(json.dumps({"question": GOOD}, ensure_ascii=False))
    assert answer.decision_metadata["rewrite"]["on"]["used"] is True
    values = {f.value for f in answer.stat_answer.result.facts}
    assert {50.0, 40.0, 10.0} <= values  # 35+15, 30+10, their difference: read and computed by code


def test_a_rewrite_code_rejects_leaves_the_route_of_before():
    answer, _ = answered(json.dumps({"question": "2030년 '남성'과 '여성'의 3명 이상 가구 비율 차이"}, ensure_ascii=False))
    meta = answer.decision_metadata["rewrite"]["on"]
    assert meta["used"] is False and meta["status"] == "rejected"

def test_slot_picks_names_and_code_writes_them():
    offered = table_slots.options(index())
    n = {text: k for k, (_, text) in offered.items()}
    answer, client = answered("{}", on="slot", slots_reply=json.dumps({"남자": n["남편"], "여자": n["아내"]}))
    assert answer.decision_metadata["rewrite"]["slot"]["used"] is True
    assert all(system != table_rewrite.SYSTEM_PROMPT for system, _ in client.calls)
    assert {50.0, 40.0, 10.0} <= {f.value for f in answer.stat_answer.result.facts}


def test_both_writes_the_sentence_when_the_slots_place_nothing():
    answer, _ = answered(json.dumps({"question": GOOD}, ensure_ascii=False), on="both",
                         slots_reply=json.dumps({"남자": 0, "여자": 0}))
    tried = answer.decision_metadata["rewrite"]
    assert tried["slot"]["used"] is False and tried["on"]["used"] is True

def test_a_rewrite_that_changes_what_the_rules_read_is_lost():
    idx = index()
    before = rules.rule_plan("2030년 '남편'의 3명 이상 가구 비율", idx, group_sum=True, group_chain=True)
    same = rules.rule_plan("2030년 '남편'의 3명 이상 가구 비율", idx, group_sum=True, group_chain=True)
    other = rules.rule_plan("2030년 '아내'의 3명 이상 가구 비율", idx, group_sum=True, group_chain=True)
    later = rules.rule_plan("2031년 '남편'의 3명 이상 가구 비율", idx, group_sum=True, group_chain=True)
    assert table_rewrite.lost(before, same) == []
    assert "codes:가구주성별" in table_rewrite.lost(before, other)
    assert "periods" in table_rewrite.lost(before, later)


def test_a_rewrite_may_not_add_a_condition_to_a_question_the_rules_had_placed():
    # 12/7 review: "always" rewrites placed questions too; a newly read category is lost there, allowed when unresolved
    idx = index()
    before = rules.rule_plan("2030년 3명 이상 가구 비율", idx, group_sum=True, group_chain=True)
    added = rules.rule_plan("2030년 '남편'의 3명 이상 가구 비율", idx, group_sum=True, group_chain=True)
    assert not before.codes.get("가구주성별") and added.codes.get("가구주성별")
    assert "added:가구주성별" in table_rewrite.lost(before, added, settled=True)
    assert not any(x.startswith("added:") for x in table_rewrite.lost(before, added))