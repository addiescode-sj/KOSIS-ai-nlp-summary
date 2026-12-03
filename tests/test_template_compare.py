"""12/2: the code-written sentence of a comparison reads the roles from the derivations. A ratio asked alone ("몇 배",
no difference) was read as the difference and named the reference as the subject. Made-up facts (가상 데이터)."""

from __future__ import annotations

import pytest

from kosis_ai.schemas import Fact
from kosis_chat.compose.template import _compare


def cell(fid, label, value):
    return Fact(id=fid, value=value, unit="명", period="2022", dims={"섬별": label}, source_ref=f"DT_FAKE|T1|{fid}|2022")


def text(parts):
    return "".join(getattr(p, "text", None) or f"<{p.fact_id}>" for p in parts)


A, B = cell("f1", "가람섬", 300), cell("f2", "나래섬", 600)


@pytest.mark.parametrize("top, bottom, subject, reference", [("f2", "f1", "나래섬", "가람섬"), ("f1", "f2", "가람섬", "나래섬")])
def test_a_ratio_alone_names_its_numerator_as_the_subject(top, bottom, subject, reference):
    ratio = Fact(id="f3", value=2.0, unit="배", derivation=f"{top} / {bottom}", round=1)
    said = text(_compare([A, B, ratio], None))
    assert f"{subject}은 {reference}의 <f3>" in said or f"{subject}는 {reference}의 <f3>" in said
    assert "많습니다" not in said and "적습니다" not in said  # no difference was computed


@pytest.mark.parametrize("top, bottom, subject, reference", [("f2", "f1", "나래섬", "가람섬"), ("f1", "f2", "가람섬", "나래섬")])
def test_a_difference_and_its_ratio_keep_one_subject(top, bottom, subject, reference):
    diff = Fact(id="f3", value=300, unit="명", derivation=f"{top} - {bottom}", round=0)
    ratio = Fact(id="f4", value=2.0, unit="배", derivation=f"{top} / {bottom}", round=1)
    said = text(_compare([A, B, diff, ratio], None))
    assert said.split("입니다. ")[1].startswith(f"{subject}") and f"({reference}의 <f4>)" in said


def test_two_values_with_nothing_computed_are_listed():
    assert text(_compare([A, B], None)) == "2022년 값은 가람섬 <f1>, 나래섬 <f2>입니다."
