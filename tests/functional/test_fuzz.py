"""
Fuzzing the two API entry points with Hypothesis.

Unlike the property tests (valid inputs → correct output), these feed inputs
built to be wrong: random bytes, CSVs whose cells are random text, numbers or
nothing, and JSON bodies of random shape. The oracle is the robustness rule
SYS-7: the API answers 200 or 4xx, in JSON, and never crashes. The TestClient
re-raises any server exception, so a crash fails the test with the trace.

Grammar-based generation gets past the first parser check: random bytes are
almost always "Could not parse CSV"; a CSV with the right header and random
cells reaches validation and scoring.
"""
import csv
import io
import math

from hypothesis import HealthCheck, given, settings, strategies as st

from src import features as F

FUZZ = settings(max_examples=150, deadline=None,
                suppress_health_check=[HealthCheck.function_scoped_fixture])
COLUMNS = ["id", "age", "sex", "dataset", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalch", "exang", "oldpeak", "slope", "ca", "thal"]

numbers = st.one_of(st.integers(-10**20, 10**20), st.floats(allow_nan=True, allow_infinity=True))
near_valid = st.sampled_from([v for vals in F.CATEGORIES.values() for v in vals]
                             + ["", " ", "NaN", "inf", "-0", "1e999", "TRUE", "None", "null"])
cell = st.one_of(numbers.map(str), near_valid, st.text(max_size=20))


def assert_robust(response):
    assert response.status_code < 500
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    if response.status_code == 200 and "results" in body:
        for r in body["results"]:
            assert 0 <= r["probability_disease"] <= 1
            assert r["risk_level"] in ("High", "Medium", "Low")
    return body


@FUZZ
@given(st.binary(max_size=2000))
def test_csv_endpoint_random_bytes(service, content):
    assert_robust(service.post("/predict/csv", files={"file": ("p.csv", content)}))


@FUZZ
@given(columns=st.lists(st.sampled_from(COLUMNS + ["", "x", "age "]), min_size=1, max_size=16),
       rows=st.lists(st.lists(cell, min_size=0, max_size=18), max_size=6))
def test_csv_endpoint_structured_garbage(service, columns, rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(columns)
    writer.writerows(rows)
    assert_robust(service.post("/predict/csv", files={"file": ("p.csv", buf.getvalue())}))


@FUZZ
@given(st.fixed_dictionaries({c: cell for c in COLUMNS}))
def test_csv_endpoint_one_full_row_of_random_cells(service, row):
    """Every column present, so every value reaches validation; whatever
    happens the row is either scored or reported — never lost."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerow(row)
    body = service.post("/predict/csv", files={"file": ("p.csv", buf.getvalue())})
    body = assert_robust(body)
    if body.get("results") is not None:
        assert len(body["results"]) + len(body["errors"]) <= 1


json_values = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False, allow_infinity=False),
              st.text(max_size=15), near_valid),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner, max_size=3),
    max_leaves=6)


@FUZZ
@given(st.dictionaries(st.sampled_from(COLUMNS[1:] + ["admin", "num"]), json_values, max_size=10))
def test_patient_endpoint_random_json(service, body):
    response = service.post("/predict", json=body)
    result = assert_robust(response)
    assert response.status_code in (200, 422)
    if response.status_code == 422:
        assert result["detail"]


@FUZZ
@given(st.sampled_from(["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]),
       st.sampled_from(["1e309", "-1e309", "NaN", "Infinity", "-Infinity", "1e-400", "-0.0"]))
def test_patient_endpoint_non_finite_numbers(service, field, literal):
    """Finding F5: these literals are legal for Python's JSON parser; the
    error response must still be valid JSON."""
    base = '{"age": 50, "sex": "Male", "cp": "asymptomatic"'
    text = base + "}" if field == "age" else base + f', "{field}": {literal}' + "}"
    if field == "age":
        text = '{"age": ' + literal + ', "sex": "Male", "cp": "asymptomatic"}'
    response = service.post("/predict", content=text, headers={"content-type": "application/json"})
    assert_robust(response)
    value = float(literal)
    lo, hi = F.NUMERIC_RANGES[field]
    expected = 200 if math.isfinite(value) and lo <= value <= hi else 422
    assert response.status_code == expected


# ── Regression tests for finding F6, found by test_csv_endpoint_structured_garbage ──
def test_f6_trailing_comma_on_every_row(service):
    """Before the fix pandas made the first column the index, shifting every
    value one column left (age='Male', cp=290); the row numbers then no
    longer matched the validator's, and a row of garbage was SCORED (High
    risk) instead of reported."""
    content = "id,age,sex,cp,chol\n1,63,Male,asymptomatic,290,\n2,41,Female,non-anginal,200,\n"
    body = service.post("/predict/csv", files={"file": ("p.csv", content)}).json()
    assert body["errors"] == []
    assert [(r["id"], r["age"], r["sex"], r["chol"]) for r in body["results"]] == \
        [(1, 63, "Male", 290), (2, 41, "Female", 200)]


def test_f6_more_cells_than_header(service):
    """Before the fix: HTTP 500 (the extra leading cells became a
    MultiIndex). Now the extra cells are ignored and the user is told."""
    body = service.post("/predict/csv", files={"file": ("p.csv", "age\n50,0,0\n")})
    assert body.status_code == 200
    assert body.json()["total_patients"] == 1
    assert any("more cells than the header" in w for w in body.json()["warnings"])
