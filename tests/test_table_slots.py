"""T3-104 1A (PlanPolicy.table_rewrite "slot"): unread words matched to numbered names of the table and written into the
question by code. The table is made up (test_table_rewrite.table)."""

from __future__ import annotations

import json

from kosis_chat.analyze import rules, table_slots
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import MockClient
from kosis_chat.prepare.index import index_of
from test_table_rewrite import QUESTION, table


def setup():
    t = table()
    idx = index_of(t)
    plan = rules.rule_plan(QUESTION, idx, group_sum=True, group_chain=True, ask_shape=True)
    try:
        rules.build_plan(plan, idx, t)
    except rules.Unresolved as exc:
        plan = plan.model_copy(update={"unresolved": exc.what})
    return idx, plan


def number(offered, text):
    return next(n for n, (_, t) in offered.items() if t == text)


def test_the_unread_words_are_the_ones_the_rules_could_not_read():
    idx, plan = setup()
    assert {"남자", "여자"} <= set(table_slots.unread_words(QUESTION, idx, plan))


def test_the_list_has_names_without_totals_and_periods():
    offered = table_slots.options(index_of(table()))
    texts = [t for _, t in offered.values()]
    assert "남편" in texts and "6명 이상" in texts and "2030년" in texts and "계" not in texts


def test_code_writes_the_chosen_names_and_periods():
    offered = table_slots.options(index_of(table()))
    reply = {"남자": number(offered, "남편"), "여자": number(offered, "아내")}
    sentence, brought, meta = table_slots.written(QUESTION, reply, ["남자", "여자"], offered)
    assert sentence == "2030년 3명 이상 가구 비율을 '남편' '아내'로 비교해줘" and not brought
    years = [number(offered, "2030년"), number(offered, "2031년")]
    sentence, brought, _ = table_slots.written("그때 비율", {"그때": years}, ["그때"], offered)
    assert sentence == "2030년과 2031년 비율" and brought == {"2030", "2031"}


def test_a_number_off_the_list_or_names_mixed_with_periods_place_nothing():
    offered = table_slots.options(index_of(table()))
    for value in (999, "남편", [number(offered, "남편"), number(offered, "2030년")]):
        sentence, _, meta = table_slots.written(QUESTION, {"남자": value}, ["남자"], offered)
        assert sentence is None and meta["bad"] == ["남자"]
    assert table_slots.written(QUESTION, {"남자": 0}, ["남자"], offered)[0] is None


def test_one_call_and_its_sentence_is_read_by_the_rules():
    idx, plan = setup()
    offered = table_slots.options(idx)
    reply = json.dumps({"남자": number(offered, "남편"), "여자": number(offered, "아내")}, ensure_ascii=False)
    client = MockClient([reply])
    sentence, call, meta = table_slots.ask(QUESTION, idx, "가상 표", plan, ModelAccess(lambda: client, lambda: "mock"))
    assert meta["status"] == "ok" and call is not None and len(client.calls) == 1
    again = rules.rule_plan(sentence, idx, group_sum=True, group_chain=True, ask_shape=True)
    rules.build_plan(again, idx, table())  # placed: 3명 이상 summed per head, then compared
