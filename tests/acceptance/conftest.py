"""
Step definitions for the Gherkin features in features/ (pytest-bdd).

Each step talks to the real, running system through tests/harness.py:
a browser session for the clinician, plain HTTP for the integrator and the
operator. State passes between steps in `ctx`, one dict per scenario.
"""
import json

import pytest
import requests
from pytest_bdd import given, parsers, then, when

from tests.conftest import make_raw_df
from tests.harness import RunningSystem, parse_results, patient_count

CUTS = [(0.70, "High"), (0.40, "Medium"), (0.0, "Low")]


@pytest.fixture
def ctx():
    return {}


# ── Given ──────────────────────────────────────────────────────────────────────
@given("the heart disease service is running")
def service_running(ctx, system):
    ctx["system"] = system
    ctx["user"] = system.browser()


@given("a fresh deployment of the service")
def fresh_deployment(ctx, start_system):
    ctx["system"] = start_system()
    ctx["user"] = ctx["system"].browser()


@given("a deployment with no model files")
def no_model_files(ctx, pipeline_artifacts, tmp_path):
    empty = type(pipeline_artifacts)(model_dir=tmp_path / "no-models",
                                     proc_dir=pipeline_artifacts.proc_dir)
    ctx["system"] = RunningSystem(tmp_path / "sys", empty)


@given(parsers.parse("a CSV file with {n:d} patients"))
def csv_file(ctx, n):
    df = make_raw_df(n=n, seed=n, missing=False).drop(columns=["num"])
    ctx["df"] = df.astype(object)
    ctx["filename"] = "patients.csv"


@given(parsers.parse('patient {k:d} has "{column}" set to "{value}"'))
def set_cell(ctx, k, column, value):
    ctx["df"].loc[k - 1, column] = value


@given(parsers.parse('patient {k:d} has a blank "{column}"'))
def blank_cell(ctx, k, column):
    ctx["df"].loc[k - 1, column] = None


@given(parsers.parse('a file called "{filename}"'))
def other_file(ctx, filename):
    ctx["content"] = b"some notes, not patients\n"
    ctx["filename"] = filename


@given(parsers.parse('I have uploaded it choosing the "{model}" model'))
def uploaded(ctx, model):
    upload(ctx, model)


# ── When ───────────────────────────────────────────────────────────────────────
def content_of(ctx) -> bytes:
    if "df" in ctx:
        return ctx["df"].to_csv(index=False).encode()
    return ctx["content"]


@when(parsers.parse('I upload it choosing the "{model}" model'))
def upload(ctx, model):
    ctx["page"] = ctx["user"].upload(content_of(ctx), filename=ctx["filename"], model=model)


@when("I download the results")
def download(ctx):
    ctx["export"] = ctx["user"].export()


@when(parsers.parse("my program sends the patient {patient}"))
def send_patient(ctx, patient):
    ctx["response"] = requests.post(f"{ctx['system'].api_url}/predict",
                                    json=json.loads(patient), timeout=10)


@when("I check the web health endpoint")
def check_health(ctx):
    ctx["health"] = requests.get(f"{ctx['system'].web_url}/health", timeout=5).json()


@when("the API process stops")
def api_stops(ctx):
    ctx["system"].api.stop()


@when("the API process is started again")
def api_starts(ctx):
    ctx["system"].api.start()


@when("the API process is started")
def api_launch(ctx):
    ctx["system"].api.launch()
    try:
        ctx["exit_code"] = ctx["system"].api.wait_exit(timeout=30)
    finally:
        ctx["system"].api.stop()


# ── Then ───────────────────────────────────────────────────────────────────────
@then(parsers.parse("I see the results page for {n:d} patients"))
def results_for(ctx, n):
    page = ctx["page"]
    assert page.url.endswith("/results"), page.text[:300]
    assert patient_count(page.text) == n
    assert len(parse_results(page.text)) == n


@then("every patient has a risk level that matches the documented cut-offs")
def risk_levels(ctx):
    for row in parse_results(ctx["page"].text):
        expected = next(label for cut, label in CUTS if row["probability_disease"] >= cut)
        assert row["risk_level"] == expected


@then(parsers.parse('every patient was scored by "{model}"'))
def scored_by(ctx, model):
    assert {r["model_used"] for r in parse_results(ctx["page"].text)} == {model}


@then(parsers.parse('I see the message "{message}"'))
def see_message(ctx, message):
    assert message in ctx["page"].text


@then(parsers.parse('I am on the upload page with the message "{message}"'))
def on_upload_page(ctx, message):
    assert "<form" in ctx["page"].text and message in ctx["page"].text
    assert ctx["user"].get("/results", allow_redirects=False).status_code == 302


@then(parsers.parse("the download has {n:d} patients"))
def download_rows(ctx, n):
    assert len(ctx["export"]) == n


@then("the downloaded risk levels are the ones on the results page")
def download_matches(ctx):
    shown = {r["id"]: r["risk_level"] for r in ctx["user"].results()}
    assert {int(r["id"]): r["risk_level"] for r in ctx["export"]} == shown


@then(parsers.parse("it receives status {status:d}"))
def status(ctx, status):
    assert ctx["response"].status_code == status, ctx["response"].text[:300]


@then("the answer has a prediction, a probability and a matching risk level")
def answer(ctx):
    body = ctx["response"].json()
    assert body["prediction"] in (0, 1)
    expected = next(label for cut, label in CUTS if body["probability_disease"] >= cut)
    assert body["risk_level"] == expected


@then(parsers.parse('the reason names the field "{field}"'))
def reason_names(ctx, field):
    locations = [d["loc"] for d in ctx["response"].json()["detail"]]
    assert any(field in loc for loc in locations), locations


@then(parsers.parse('it reports flask "{flask}" and fastapi "{fastapi}"'))
def health_is(ctx, flask, fastapi):
    assert ctx["health"] == {"flask": flask, "fastapi": fastapi}


@then(parsers.parse('the web health endpoint reports fastapi "{state}"'))
def health_fastapi(ctx, state):
    assert requests.get(f"{ctx['system'].web_url}/health", timeout=5).json()["fastapi"] == state


@then(parsers.parse('an upload shows "{message}"'))
def upload_shows(ctx, message):
    page = ctx["user"].upload(make_raw_df(n=2, missing=False).drop(columns=["num"])
                              .to_csv(index=False).encode())
    assert message in page.text


@then("an upload shows the results page")
def upload_works(ctx):
    page = ctx["user"].upload(make_raw_df(n=2, missing=False).drop(columns=["num"])
                              .to_csv(index=False).encode())
    assert page.url.endswith("/results")


@then(parsers.parse('the page "{path}" does not exist'))
def no_page(ctx, path):
    assert requests.get(f"{ctx['system'].web_url}{path}", timeout=5).status_code == 404


@then(parsers.parse('it exits with an error that names "{name}"'))
def exits_with(ctx, name):
    assert ctx["exit_code"] != 0
    assert name in ctx["system"].api.log_tail(80)
