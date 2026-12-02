"""
Metamorphic testing of POST /predict/csv.

A model's prediction for one patient has no independent oracle: nobody knows
the "right" probability. Instead each test changes the input in a way whose
effect on the output IS known (a metamorphic relation, MR) and checks that
relation between the two outputs.

  MR   Change to the file                         Expected relation
  ---  -----------------------------------------  ---------------------------------------
  MR1  shuffle the rows                           same result per patient id
  MR2  every row twice                            every patient twice, same results
  MR3  score each patient alone (POST /predict)   same probability as in the batch
  MR4  add an unknown column                      same results (+ nothing breaks)
  MR5  change case/spacing of categories          same results ("male", " MALE ")
  MR6  reorder the columns                        same results
  MR7  drop a column vs leave it blank            same results (both use the default)
  MR8  change the patient id                      same result (id is not a feature)
  MR9  score a subset of the rows                 same results for those rows
  MR10 every model, same file                     same patients, each with a valid band
"""
import pandas as pd
import pytest

from tests.conftest import make_raw_df

MODELS = ["LogisticRegression", "RandomForest", "XGBoost"]


@pytest.fixture(scope="module")
def source():
    """30 patients with blanks, like real data."""
    return make_raw_df(n=30, seed=11, missing=True).drop(columns=["num"])


def score(service, df, model="XGBoost") -> dict:
    response = service.post("/predict/csv", data={"model_name": model},
                            files={"file": ("p.csv", df.to_csv(index=False))})
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert body["errors"] == [], body["errors"]
    return body


def by_id(body) -> dict:
    return {r["id"]: (r["prediction"], r["probability_disease"], r["risk_level"])
            for r in body["results"]}


def test_mr1_row_order_does_not_matter(service, source):
    shuffled = source.sample(frac=1, random_state=3)
    assert by_id(score(service, shuffled)) == by_id(score(service, source))


def test_mr2_duplicated_rows_give_duplicated_results(service, source):
    original = score(service, source)
    doubled = score(service, pd.concat([source, source]))
    assert doubled["total_patients"] == 2 * original["total_patients"]
    assert doubled["disease_count"] == 2 * original["disease_count"]
    first, second = doubled["results"][:30], doubled["results"][30:]
    assert [r["probability_disease"] for r in first] == [r["probability_disease"] for r in second]


def test_mr3_batch_equals_one_at_a_time(service, source):
    batch = by_id(score(service, source))
    for _, row in source.head(8).iterrows():
        patient = {k: v for k, v in row.items() if pd.notna(v) and k != "id"}
        single = service.post("/predict", json=patient, params={"model_name": "XGBoost"}).json()
        assert single["probability_disease"] == batch[int(row["id"])][1]


def test_mr4_unknown_column_is_ignored(service, source):
    extra = source.assign(notes="seen by Dr. X", weight_kg=80)
    assert by_id(score(service, extra)) == by_id(score(service, source))


def test_mr5_category_spelling_does_not_matter(service, source):
    variant = source.copy()
    for col in ("sex", "cp", "restecg", "slope", "thal", "dataset"):
        variant[col] = variant[col].map(lambda v: f"  {v.upper()} " if isinstance(v, str) else v)
    assert by_id(score(service, variant)) == by_id(score(service, source))


def test_mr6_column_order_does_not_matter(service, source):
    reordered = source[list(reversed(source.columns))]
    assert by_id(score(service, reordered)) == by_id(score(service, source))


@pytest.mark.parametrize("column", ["trestbps", "chol", "thalch", "oldpeak", "ca",
                                    "fbs", "exang", "restecg", "slope", "thal", "dataset"])
def test_mr7_missing_column_equals_blank_column(service, source, column):
    blank = source.assign(**{column: None})
    dropped = source.drop(columns=[column])
    assert by_id(score(service, dropped)) == by_id(score(service, blank))


def test_mr8_patient_id_is_not_a_feature(service, source):
    renumbered = source.assign(id=source["id"] + 1000)
    before = [v for _, v in sorted(by_id(score(service, source)).items())]
    after = [v for _, v in sorted(by_id(score(service, renumbered)).items())]
    assert before == after


def test_mr9_other_rows_do_not_change_a_patients_result(service, source):
    whole = by_id(score(service, source))
    part = by_id(score(service, source.iloc[5:12]))
    assert part == {k: whole[k] for k in part}


@pytest.mark.parametrize("model", MODELS)
def test_mr10_every_model_scores_the_same_patients(service, source, model):
    body = score(service, source, model)
    assert set(by_id(body)) == set(by_id(score(service, source)))
    assert body["high_risk_count"] == sum(r["risk_level"] == "High" for r in body["results"])
