"""
W13 — provider side of the contract: the real FastAPI app (with real, small
trained models) honours every interaction in contracts/frontend-api.json.
"""
import pytest

from tests.contract.conftest import CONTRACT, mismatches


@pytest.mark.parametrize("interaction", CONTRACT["interactions"], ids=lambda i: i["id"])
def test_provider_honours_the_contract(api_client, interaction):
    request, expected = interaction["request"], interaction["response"]
    if request["method"] == "GET":
        response = api_client.get(request["path"])
    else:
        response = api_client.post(request["path"], data=request["form"],
                                   files={"file": ("p.csv", request["file"].encode(), "text/csv")})

    assert response.status_code == expected["status"], response.text[:300]
    body = response.json()
    problems = mismatches(expected["body"], body, expected.get("nullable", ()),
                          expected.get("values"))
    assert not problems, "\n".join(problems)
    if "detail" in expected["body"]:
        assert expected["body"]["detail"] in body["detail"]


def test_c1_really_exercises_nulls_errors_and_warnings(api_client):
    """The C-1 request was chosen so that the provider's answer contains a
    skipped row, a warning and blank (null) fields — otherwise the type
    checks above would pass vacuously on empty lists."""
    request = CONTRACT["interactions"][0]["request"]
    body = api_client.post(request["path"], data=request["form"],
                           files={"file": ("p.csv", request["file"].encode(), "text/csv")}).json()
    assert body["errors"] and body["warnings"]
    assert any(r["trestbps"] is None and r["chol"] is None for r in body["results"])


def test_checker_catches_a_breaking_change():
    """The checker itself: removing or retyping a promised field is caught."""
    example = CONTRACT["interactions"][0]["response"]["body"]
    broken = {**example, "results": [{**example["results"][0], "risk_level": 2}]}
    del broken["errors"]
    problems = mismatches(example, broken)
    assert "errors: missing" in problems
    assert any(p.startswith("results[].risk_level: expected string") for p in problems)
