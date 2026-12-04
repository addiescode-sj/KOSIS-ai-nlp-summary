"""T3-106 (PlanPolicy.region_short): places said without 시/군/구, read from the table's own names, and the pick among
places of one name. The table and its places are made up."""

from __future__ import annotations

from kosis_chat.analyze import plan_guard, rules, write
from kosis_chat.judge.question import match_labels, parse, region_short
from kosis_chat.judge.rules import resolve
from kosis_chat.prepare.index import index_of
from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta

AXIS = "행정구역(시군구)별"
YEARS = ("2020", "2021", "2022", "2023", "2024", "2025")
# code -> (name, periods with a value)
PLACES = {
    "00": ("전국", YEARS),
    "51": ("가람도", YEARS), "51110": ("솔내시", YEARS), "51715": ("솔내군", ("2020",)),
    "46": ("바다도", YEARS), "46170": ("새들시", YEARS), "46820": ("높은군", YEARS),
    "12": ("바다통합특별시", ("202501", "202502")), "12170": ("새들시", ("202501", "202502")),
    "29": ("하늘광역시", YEARS),
    "41": ("들판도", YEARS), "41610": ("하늘시", YEARS),
    "47": ("산골도", YEARS), "47820": ("높은군", YEARS), "47830": ("노령군", YEARS),
}
ITEMS = (("T20", "총인구수"), ("T21", "노령자 인구수"))


def table() -> TableInput:
    cells = []
    for code, (name, periods) in PLACES.items():
        for n, period in enumerate(periods):
            for item_code, item in ITEMS:
                value = float(1000 * len(code) + n)
                cells.append(Cell(item, {AXIS: name}, period, str(value), "명", "|".join((item_code, code, period)),
                                  {AXIS: code}, item_code, "ok", value, value))
    meta = TableMeta("FAKE106", "가상 행정구역별 인구수", "가상 조사", "가상 기관", "Y", "https://example.invalid/t",
                     "2026-01-01", "parquet", "0")
    return TableInput(meta, tuple(cells))


IDX = index_of(table())


def places(question: str, on: bool = True) -> set[str]:
    with region_short(on):
        return resolve(IDX, parse(IDX, question)).codes.get(AXIS, set())


def ambiguous(question: str) -> list:
    with region_short(True):
        return resolve(IDX, parse(IDX, question)).ambiguous


def test_a_place_said_without_its_unit_is_found():
    assert places("2025년 솔내 인구수") == {"51110"}  # 솔내군 has no 2025 value
    assert places("2025년 솔내 인구수", on=False) == set()


def test_of_one_name_the_place_with_values_in_the_asked_period():
    assert places("2025년 새들 인구수") == {"46170"}  # 12170 has months only
    assert places("2020년 솔내군 인구수") == {"51715"}  # said with its unit: as before
    assert places("솔내 인구수") == {"51110"}  # no period: the latest values


def test_a_top_level_place_keeps_its_short_name_unless_a_region_above_is_said():
    assert places("2025년 하늘 인구수") == {"29"}
    assert places("2025년 들판 하늘 인구수") == {"41610"}
    assert places("2025년 하늘시 인구수") == {"41610"}  # said with 시: the city, as before


def test_a_short_name_inside_a_word_or_another_name_is_no_place():
    with region_short(True):
        assert not any(m.short for m in match_labels(IDX, "2025년 노령자 인구수"))  # 노령 is in '노령자 인구수'
        assert not any(m.short for m in match_labels(IDX, "2025년 솔내시장 인구수"))  # followed by Hangul, no particle
        assert {m.code for m in match_labels(IDX, "2025년 솔내와 새들의 인구수") if m.short} >= {"51110", "46170"}


def test_one_name_in_two_regions_with_values_alike_is_asked_back():
    found = ambiguous("2025년 높은 인구수")
    assert found and {"46820", "47820"} <= places("2025년 높은 인구수")
    assert places("2025년 산골 높은 인구수") == {"47820"}


def test_the_rules_read_two_places_and_the_menu_shows_them():
    with region_short(True):
        plan = rules.rule_plan("2025년 솔내와 새들 인구수 비교", IDX)
        assert set(plan.codes[AXIS]) == {"51110", "46170"}
        assert "51110=솔내시" in write.menu(IDX, plan) and "46170=" in write.menu(IDX, plan)


def test_reading_the_region_above_a_named_place_is_refused_by_the_checks():
    question = "2025년 솔내와 새들 인구수 비교"
    with region_short(True):
        ruled = rules.rule_plan(question, IDX)
        read = ruled.model_copy(update={"codes": {**ruled.codes, AXIS: ["51", "46"]}})
        assert any("상위 지역" in h for h in plan_guard.guard(question, IDX, ruled, read).hard)
    with region_short(False):
        ruled = rules.rule_plan(question, IDX)
        read = ruled.model_copy(update={"codes": {**ruled.codes, AXIS: ["51", "46"]}})
        assert not any("상위 지역" in h for h in plan_guard.guard(question, IDX, ruled, read).hard)


def test_off_reads_as_before():
    for question in ("2025년 솔내와 새들 인구수 비교", "2025년 하늘 인구수", "2025년 새들시 인구수", "솔내 인구수"):
        with region_short(False):
            before = [m.model_dump() for m in match_labels(IDX, question)]
        assert before == [m.model_dump() for m in match_labels(IDX, question)]  # the default is off
        assert not any(m["short"] for m in before)
