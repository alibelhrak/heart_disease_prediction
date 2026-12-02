"""
Unit tests for api.main.echo, api.main.row_identifier and
src.features.hr_age_ratio on inputs between 0 and 1.

Written because of mutation testing (tools/mutation.py): these functions
were only exercised indirectly, through the system tests, and 11 mutants of
them survived the fast suite — e.g. `return None` instead of the id, or
`and` instead of `or` in the blank-id check. Each test below kills at least
one of those mutants.
"""
import json
import math

import numpy as np
import pytest

from api.main import echo, row_identifier
from src import features as F

NAN = float("nan")


@pytest.mark.parametrize("value", [NAN, math.inf, -math.inf, np.float64("nan"), np.float32("inf")])
def test_echo_non_finite_becomes_null(value):
    assert echo(value) is None


@pytest.mark.parametrize("value, expected", [
    (1.5, 1.5), (0.0, 0.0), (-2.0, -2.0), ("Male", "Male"), (None, None), (7, 7),
])
def test_echo_keeps_ordinary_values(value, expected):
    assert echo(value) == expected


@pytest.mark.parametrize("value, expected", [(np.int64(3), 3), (np.float64(2.5), 2.5),
                                             (np.bool_(True), True)])
def test_echo_turns_numpy_scalars_into_json_types(value, expected):
    out = echo(value)
    assert out == expected and type(out) is type(expected)
    json.dumps(out)


@pytest.mark.parametrize("row, idx, expected", [
    ({"id": 7}, 0, 7),
    ({"id": 7.0}, 0, 7),             # float but not NaN: the id, not the row number
    ({"id": "12"}, 3, 12),
    ({}, 4, 5),                      # no id column: 1-based row number
    ({"id": None}, 0, 1),
    ({"id": NAN}, 2, 3),             # blank cell
])
def test_row_identifier(row, idx, expected):
    assert row_identifier(row, idx) == expected


@pytest.mark.parametrize("age, expected", [(1, 150.0), (0.5, 300.0)])
def test_hr_age_ratio_for_ages_up_to_one(age, expected):
    """The guard is age > 0, not age > 1: small positive ages are divided."""
    assert F.hr_age_ratio(150, age) == pytest.approx(expected)


def test_has_extra_cells():
    from api.main import has_extra_cells
    assert has_extra_cells(b"age\n50,1\n")
    assert not has_extra_cells(b"age,sex\n50,Male,\n")          # trailing comma: blank extra
    assert not has_extra_cells(b"age\n50\n")


def test_has_extra_cells_does_not_crash_on_a_huge_cell():
    """Regression: the system test test_hostile_file_*[200k-digit-number]
    caught a 500 — csv's 131072-character field limit raised inside the check."""
    from api.main import has_extra_cells
    assert has_extra_cells(b"age\n" + b"1" * 200_000 + b"\n") is False
