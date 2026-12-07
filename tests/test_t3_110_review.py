"""T3-110 R5 (PlanPolicy.unit_label): units as before when off; when on, two-item units only in the 1B81A23 form,
"per" units in parentheses, and a repeated unit dropped only after a number."""

from kosis_chat.render.text import _without_repeated_unit
from kosis_chat.shared.numbers import display_unit, unit_label

RATE_ONLY = ("가임여자 1명당 명 해당 연령 여자인구 1천 명당 명", "해당연령 여자인구 1천명당 명", "해당연령 천명당 건",
             "(합계출산율) 가임여자 1명당 명 (연령별 출산율) 해당 연령 여자인구 1천 명당 명")


def test_off_keeps_units_as_they_were():
    assert display_unit(230028, "명 가임여자 1명당 명") == "명 가임여자 1명당 명"
    assert display_unit(4.5, "천명당") == "천명당"
    assert _without_repeated_unit("서울은 47천명", "명으로") == "명으로"


def test_on_two_item_unit_only_in_count_plus_rate_form():
    with unit_label(True):
        assert display_unit(230028, "명 가임여자 1명당 명") == "명"
        assert display_unit(0.72, "명 가임여자 1명당 명") == "(가임여자 1명당 명)"
        # rate-only strings stay one unit (were split into "18가임여자", "22해당연령" before the PR #33 review)
        for unit in RATE_ONLY:
            assert display_unit(18, unit) == f"({unit})"
        assert display_unit(4.5, "천명당") == "(천명당)"  # not "4.5천명당입니다"
        assert display_unit(100, "명") == "명"


def test_on_repeated_unit_dropped_only_after_a_number():
    with unit_label(True):
        assert _without_repeated_unit("서울은 47천명", "명으로") == "으로"
        assert _without_repeated_unit("운명", "명이다") == "명이다"
