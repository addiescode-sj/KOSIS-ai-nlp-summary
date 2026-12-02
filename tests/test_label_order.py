"""A label's forms of one length are tried in one order whatever the process's hash seed (match_labels)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from kosis_chat.judge.question import match_labels
from kosis_chat.schemas.resources import load_resources
from test_pick import REGION, SEX, table

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ["2031년 여성 참여자 수는?", "2031년 여성 야간반 참여자가 가장 많은 시도는?", "2031년 참여자 중 여성 수는?",
             "2031년 여자 참여자 수는?"]
SCRIPT = """
import sys
sys.path[:0] = {paths!r}
from test_label_order import sexes
print(sexes({question!r}))
"""


def sexes(question):
    res = load_resources(table(REGION, SEX, items=(("T1", "참여자수"),)))
    return [m.code for m in match_labels(res.index, question) if m.axis == SEX[0]]


@pytest.mark.parametrize("question", QUESTIONS)
@pytest.mark.parametrize("seed", ["0", "1", "5"])
def test_the_sex_said_is_read_with_every_hash_seed(question, seed):
    paths = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", SCRIPT.format(paths=paths, question=question)],
                          env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout.strip() == "['02']"


def test_a_sex_inside_another_word_is_not_said():
    assert sexes("2031년 참여자 수는?") == []
