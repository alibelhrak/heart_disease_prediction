"""
Known defects that are deliberately NOT fixed yet (design review,
docs/testing/design_review.md). Each is written as the test that will pass
once it is fixed, and marked xfail(strict=True):

  * while the defect exists the test fails → reported as "xfail", CI is green;
  * the day someone fixes it, the test passes → strict turns that into a
    FAILURE ("XPASS(strict)"), so the marker must be removed and the defect
    closed in the table — a fix cannot go unnoticed.
"""
import importlib

import pytest
import requests



@pytest.mark.xfail(strict=True, raises=AssertionError, reason="R-5 open: /api/models invents a model list when the backend is down")
def test_model_list_is_not_invented_when_backend_is_down(flask_client, flask_app, requests_mock):
    requests_mock.get(f"{flask_app.FASTAPI_URL}/models", exc=requests.ConnectionError)
    response = flask_client.get("/api/models")
    assert response.status_code == 503
    assert response.get_json().get("available") == []


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="R-6 open: FLASK_SECRET_KEY falls back to a constant in the source")
def test_session_secret_is_not_a_published_constant(monkeypatch):
    monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
    import frontend.app as fe
    fresh = importlib.reload(fe)
    try:
        assert fresh.app.secret_key != "heart-mlops-secret-2024"
    finally:
        importlib.reload(fe)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="R-10 open: /predict/csv echoes the raw spelling, not the value used")
def test_results_show_the_category_the_model_used(api_client):
    content = b"age,sex,cp\n50,  mALE ,ASYMPTOMATIC\n"
    row = api_client.post("/predict/csv", files={"file": ("p.csv", content)}).json()["results"][0]
    assert (row["sex"], row["cp"]) == ("Male", "asymptomatic")
