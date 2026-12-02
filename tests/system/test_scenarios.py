"""
Week 11 — functional system tests: end-to-end scenarios.

Use case "score a file of patients", from the clinician's side:

  Flow                       | What happens                                      | Test
  ---------------------------+---------------------------------------------------+---------------------------------------------
  Main success               | upload → results page → export                    | test_upload_review_and_export
  Alt: blank cells           | file has blank cells, like the real data          | test_file_with_blank_cells_is_scored (F1)
  Alt: invalid rows          | bad rows skipped and listed, the rest scored      | test_invalid_rows_are_listed_and_not_scored
  Alt: missing column        | warning shown, patients still scored              | test_missing_column_gives_a_warning
  Alt: wrong file / model    | refused on the upload page, nothing stored        | test_refused_uploads_store_nothing

Every check goes through the web UI or the HTTP API of the running system.
"""
import io
import csv

import pytest

from tests.conftest import make_raw_df
from tests.harness import parse_results, patient_count
from tests.system.conftest import to_csv

BANDS = [(0.70, "High"), (0.40, "Medium"), (0.0, "Low")]


def expected_band(p: float) -> str:
    return next(label for cut, label in BANDS if p >= cut)


@pytest.mark.parametrize("model", ["champion", "LogisticRegression", "RandomForest", "XGBoost"])
def test_upload_review_and_export(system, patients_csv, model):
    """SYS-1, SYS-2, SYS-5: the main success scenario, for every model."""
    user = system.browser()
    assert "<form" in user.get("/").text

    page = user.upload(patients_csv(n=12, seed=3), model=model)
    assert page.url.endswith("/results")
    assert patient_count(page.text) == 12
    shown = parse_results(page.text)
    assert len(shown) == 12
    for row in shown:
        assert row["prediction"] in (0, 1)
        assert row["probability_disease"] + row["probability_no_disease"] == pytest.approx(1)
        assert row["risk_level"] == expected_band(row["probability_disease"])
    if model != "champion":
        assert {row["model_used"] for row in shown} == {model}

    exported = user.export()
    assert [int(r["id"]) for r in exported] == [r["id"] for r in shown]
    assert [float(r["probability_disease"]) for r in exported] == \
        [r["probability_disease"] for r in shown]
    assert [r["risk_level"] for r in exported] == [r["risk_level"] for r in shown]


def test_page_and_api_agree(system, patients_csv):
    """SYS-1, SYS-6: what the page shows is what the API computes."""
    content = patients_csv(n=6, seed=4)
    user = system.browser()
    shown = parse_results(user.upload(content, model="XGBoost").text)
    direct = system.post_csv(content, model="XGBoost").json()["results"]
    assert [(r["id"], r["probability_disease"]) for r in shown] == \
        [(r["id"], r["probability_disease"]) for r in direct]


def test_file_with_blank_cells_is_scored(system):
    """SYS-3, SYS-7 — finding F1. Blank age/chol/... cells are allowed and
    imputed, but the API echoed them back as NaN, which JSON cannot carry:
    the whole upload failed with HTTP 500 and the page said "Prediction
    failed: HTTP 500". The project's own 920-row dataset triggered it."""
    df = make_raw_df(n=5, seed=5, missing=False).drop(columns=["num"])
    df["chol"] = df["chol"].astype(object)
    df.loc[1, "chol"] = None
    df.loc[2, "age"] = None

    response = system.post_csv(to_csv(df))
    assert response.status_code == 200, response.text[:200]
    body = response.json()
    assert body["total_patients"] == 5 and body["errors"] == []
    assert body["results"][1]["chol"] is None          # blank stays blank, as JSON null

    user = system.browser()
    page = user.upload(to_csv(df))
    assert patient_count(page.text) == 5, page.text[:300]


def test_invalid_rows_are_listed_and_not_scored(system):
    """SYS-3: one bad row does not stop the others from being scored."""
    df = make_raw_df(n=4, seed=6, missing=False).drop(columns=["num"])
    df.loc[1, "age"] = 450
    df["sex"] = df["sex"].astype(object)
    df.loc[3, "sex"] = "Mael"
    user = system.browser()
    page = user.upload(to_csv(df)).text
    assert patient_count(page) == 2
    assert "Row 2: age: 450 is outside the allowed range" in page
    assert "Row 4: sex: &#39;Mael&#39; is not one of Male, Female" in page
    assert sorted(r["id"] for r in parse_results(page)) == [int(df.loc[0, "id"]),
                                                            int(df.loc[2, "id"])]


def test_missing_column_gives_a_warning(system):
    """SYS-3: a missing expected column is a warning, not a failure."""
    df = make_raw_df(n=3, seed=7, missing=False).drop(columns=["num", "chol"])
    page = system.browser().upload(to_csv(df)).text
    assert patient_count(page) == 3
    assert "Column &#39;chol&#39; is missing" in page


@pytest.mark.parametrize("filename, content, model, message", [
    ("notes.txt", b"age\n50\n", "champion", "Only CSV files are accepted."),
    ("p.csv", b"name,weight\nA,80\n", "champion", "CSV has none of the expected columns"),
    ("p.csv", b"age,sex,cp\n50,Male,asymptomatic\n", "SVM", "Unknown model"),
], ids=["not-csv", "no-usable-columns", "unknown-model"])
def test_refused_uploads_store_nothing(system, filename, content, model, message):
    """SYS-4: refused on the upload page; /results still has nothing to show."""
    user = system.browser()
    page = user.upload(content, filename=filename, model=model)
    assert page.status_code == 200 and message in page.text
    assert user.get("/results", allow_redirects=False).status_code == 302


def test_single_patient_json_api(system):
    """SYS-2, SYS-6: another program scores one patient."""
    response = system.post_patient({"age": 63, "sex": "male", "cp": "asymptomatic",
                                    "chol": 290, "thalch": 120, "oldpeak": 2.5})
    assert response.status_code == 200
    body = response.json()
    assert body["risk_level"] == expected_band(body["probability_disease"])
    assert body["input"]["sex"] == "Male"

    rejected = system.post_patient({"age": 450, "sex": "Male", "cp": "asymptomatic"})
    assert rejected.status_code == 422
    assert "age" in rejected.text


def test_models_endpoint_lists_every_model(system):
    """SYS-1, SYS-6: the model list the UI offers comes from the API."""
    body = system.browser().get("/api/models").json()
    assert set(body["available"]) == {"LogisticRegression", "RandomForest", "XGBoost"}
    assert body["champion"] in body["available"]


def test_export_is_a_valid_csv_with_the_documented_columns(system, patients_csv):
    """SYS-5: the download opens in a spreadsheet: header + one row per patient."""
    user = system.browser()
    user.upload(patients_csv(n=4, seed=8))
    text = user.get("/export").text
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0][:3] == ["id", "age", "sex"] and "risk_level" in rows[0]
    assert len(rows) == 5
