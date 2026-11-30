"""T3-73: the unit an answer states for a cell (prepare.index.answer_measure), never the unit column text as it is.

Before T3-73 the engine fell back to the unit column when the T1-05 rules found no unit, and 69 of the 2,364 provided
tables answered with text that is not a unit: '12,866명 가임여자 1명당 명' (a comma-joined metadata unit),
'15,559관사,사택 등' (a fragment of the item name). Made-up tables only; the table metadata unit is monkeypatched.
"""

from __future__ import annotations

import pytest

from kosis_chat.compute import engine
from kosis_chat.prepare import index
from kosis_chat.prepare.index import answer_measure
from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta

from kosis_ai import units  # isort: skip


def _meta(tbl_id: str) -> TableMeta:
    return TableMeta(tbl_id=tbl_id, tbl_nm="가상 표", survey_nm="가상 조사", org_nm="가상 기관", period_type="Y",
                     source_url="", fetched_at="2026-11-30", input_format="parquet", file_sha256="x")


def _cell(item: str, unit: str, code: str = "T1", region: str = "서울특별시", raw: str = "100") -> Cell:
    return Cell(item=item, dims={"행정구역별": region}, period_raw="2023", value_raw=raw, unit=unit,
                source_ref=f"X|{code}|11|2023", dim_codes={"행정구역별": "11"}, item_code=code, value_kind="ok",
                source_value=float(raw), unit_source="given" if unit else "unknown")


def _table(tbl_id: str, *cells: Cell) -> TableInput:
    return TableInput(meta=_meta(tbl_id), cells=cells)


@pytest.fixture
def meta_unit(monkeypatch):
    """Set the table metadata unit (unitNmKor) the answer path reads."""
    def set_unit(value: str | None) -> None:
        monkeypatch.setattr(index, "_metadata_unit", lambda tbl_id: value)
    return set_unit


def test_unit_column_aliases_and_rate_units_are_known():
    assert units.known_unit("건수") == "건"
    assert units.known_unit("만달러") == "만달러"  # a real unit the engine used to take from the unit column
    assert units.known_unit("해당연령 여자인구 1천명당 명") == "해당연령 여자인구 1천명당 명"
    assert units.known_unit("명 가임여자 1명당 명") is None  # the joined text stays unknown
    assert units.measure_kind("X", "해당 연령 여자인구 1천 명당 명", "20-24세", []) == "ratio"  # never summed
    assert units.override_unit("출생건수") is None  # the alias is for the unit column, not for names


def test_a_comma_joined_metadata_unit_gives_each_item_its_own_unit(meta_unit):
    meta_unit("명, 가임여자 1명당 명")
    joined = "명 가임여자 1명당 명"
    table = _table("DT_1B81A23", _cell("출생아수", joined), _cell("합계출산율", joined, code="T2"))
    births, tfr = table.cells
    assert answer_measure(table, births) == ("명", "count_flow")
    assert answer_measure(table, tfr)[0] == "명"  # the T1-05 name rule, as before
    rates = _table("DT_1B81A21", _cell("25-29세", "가임여자 1명당 명 해당 연령 여자인구 1천 명당 명"))
    assert answer_measure(rates, rates.cells[0]) == ("해당 연령 여자인구 1천 명당 명", "ratio")


def test_a_fake_unit_takes_the_table_metadata_unit_when_the_table_has_no_other(meta_unit):
    meta_unit("가구")
    table = _table("FAKE_HOUSE", _cell("아파트-전세(월세없음)", "월세없음"), _cell("무상(관사,사택 등)", "관사,사택 등", code="T2"))
    assert [answer_measure(table, c)[0] for c in table.cells] == ["가구", "가구"]


def test_no_metadata_unit_for_a_table_that_mixes_units_or_for_rates(meta_unit):
    meta_unit("가구")
    mixed = _table("FAKE_MIXED", _cell("내국인(6세이상)", "6세이상"), _cell("인구(명)", "", code="T2"))
    assert answer_measure(mixed, mixed.cells[0]) == (None, None)  # 인구(명) resolves to 명, not 가구
    rate = _table("FAKE_RATE", _cell("자가 비율(월세없음)", "월세없음"))
    assert answer_measure(rate, rate.cells[0])[0] is None  # a rate never borrows a count unit
    meta_unit(None)
    bare = _table("FAKE_BARE", _cell("인구(내국인)", "내국인"))
    assert answer_measure(bare, bare.cells[0])[0] is None  # no metadata unit: no unit, not '내국인'


def test_an_empty_unit_column_is_left_as_it_was(meta_unit):
    meta_unit("가구")
    table = _table("FAKE_EMPTY", _cell("가구", ""))
    assert answer_measure(table, table.cells[0]) == index.cell_measure(table, table.cells[0])


def test_the_engine_never_states_the_unit_column_text(meta_unit):
    meta_unit(None)
    table = _table("FAKE_BARE", _cell("인구(내국인)", "내국인", raw="22353"))
    read = engine._read(table, table.cells[0].source_ref)
    assert read.value == 22353 and read.unit is None
