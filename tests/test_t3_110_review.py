"""PR #33 review: two-item units only in the 1B81A23 form, a repeated unit only after a number."""

from kosis_chat.render.text import _without_repeated_unit
from kosis_chat.shared.numbers import display_unit


def test_two_item_unit_only_in_count_plus_rate_form():
    assert display_unit(230028, "명 가임여자 1명당 명") == "명"
    assert display_unit(0.72, "명 가임여자 1명당 명") == "(가임여자 1명당 명)"
    # rate-only strings are one unit (were split into "18가임여자", "22해당연령")
    for unit in ("가임여자 1명당 명 해당 연령 여자인구 1천 명당 명", "해당연령 여자인구 1천명당 명", "해당연령 천명당 건",
                 "(합계출산율) 가임여자 1명당 명 (연령별 출산율) 해당 연령 여자인구 1천 명당 명"):
        assert display_unit(18, unit) == unit
    assert display_unit(5.0, "천명당") == "천명당"  # unchanged, no parentheses


def test_repeated_unit_dropped_only_after_a_number():
    assert _without_repeated_unit("서울은 47천명", "명으로") == "으로"
    assert _without_repeated_unit("운명", "명이다") == "명이다"
