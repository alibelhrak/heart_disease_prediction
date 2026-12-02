"""
Pairwise (all-pairs) combinatorial testing of the categorical inputs.

  Parameter  Values                                              Count
  ---------  --------------------------------------------------  -----
  sex        Male, Female                                           2
  dataset    Cleveland, Hungarian, Switzerland, VA Long Beach       4
  cp         typical angina, atypical angina, non-anginal, asym.    4
  restecg    normal, st-t abnormality, lv hypertrophy, (blank)      4
  slope      upsloping, flat, downsloping, (blank)                  4
  thal       normal, fixed defect, reversable defect, (blank)       4
  fbs        True, False, (blank)                                   3
  exang      True, False, (blank)                                   3
  model      LogisticRegression, RandomForest, XGBoost              3

All combinations: 2·4·4·4·4·4·3·3·3 = 55,296 requests. Most faults come from
one value or an interaction of two, so instead every PAIR of values is
covered at least once (allpairspy) — a few dozen requests.

Oracle for each combination: both endpoints answer 200, the JSON and CSV
endpoints give the same probability, and the risk level matches the cut-offs.
"""
import itertools
import math

import pandas as pd
import pytest
from allpairspy import AllPairs

from src import features as F

BLANK = None
PARAMETERS = {
    "sex":     F.SEX_VALS,
    "dataset": F.DATASET_VALS,
    "cp":      F.CP_VALS,
    "restecg": F.RESTECG_VALS + [BLANK],
    "slope":   F.SLOPE_VALS + [BLANK],
    "thal":    F.THAL_VALS + [BLANK],
    "fbs":     [True, False, BLANK],
    "exang":   [True, False, BLANK],
    "model":   ["LogisticRegression", "RandomForest", "XGBoost"],
}
NAMES = list(PARAMETERS)
CASES = [dict(zip(NAMES, values)) for values in AllPairs(list(PARAMETERS.values()))]
CUTS = [(0.70, "High"), (0.40, "Medium"), (0.0, "Low")]


def case_id(case):
    return "-".join(str(case[n])[:4] for n in NAMES)


def test_every_pair_of_values_is_covered():
    """The generated set really is all-pairs, and far smaller than all combinations."""
    for (i, a), (j, b) in itertools.combinations(enumerate(NAMES), 2):
        needed = set(itertools.product(PARAMETERS[a], PARAMETERS[b]))
        seen = {(c[a], c[b]) for c in CASES}
        assert needed <= seen, (a, b, needed - seen)
    total = math.prod(len(v) for v in PARAMETERS.values())
    print(f"\npairwise: {len(CASES)} cases instead of {total}")
    assert len(CASES) < 40 < total


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_combination(service, case):
    patient = {"age": 57, "trestbps": 135, "chol": 245, "thalch": 140, "oldpeak": 1.2, "ca": 1}
    patient.update({k: v for k, v in case.items() if k != "model" and v is not BLANK})

    single = service.post("/predict", json=patient, params={"model_name": case["model"]})
    assert single.status_code == 200, single.text
    body = single.json()
    assert body["model_used"] == case["model"]
    p = body["probability_disease"]
    assert 0 <= p <= 1
    assert body["risk_level"] == next(label for cut, label in CUTS if p >= cut)

    row = {**patient, **{k: "" for k, v in case.items() if k != "model" and v is BLANK}}
    batch = service.post("/predict/csv", data={"model_name": case["model"]},
                         files={"file": ("p.csv", pd.DataFrame([row]).to_csv(index=False))})
    assert batch.status_code == 200, batch.text
    assert batch.json()["errors"] == []
    assert batch.json()["results"][0]["probability_disease"] == p
