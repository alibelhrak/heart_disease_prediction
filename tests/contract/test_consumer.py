"""
W13 — consumer side of the contract: the Flask frontend works with ANY
backend that honours contracts/frontend-api.json.

A stub HTTP server answers exactly the contract's example responses (no real
FastAPI, no models); the frontend is driven through its test client. If the
frontend starts reading a field the contract does not promise, the last test
fails — the contract must be updated (and the provider re-verified) first.
"""
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.contract.conftest import INTERACTIONS, with_nulls

ROOT = Path(__file__).resolve().parents[2]


class Stub:
    """A real HTTP server that plays the provider from the contract."""

    def __init__(self):
        self.responses = {}           # (method, path) -> (status, body)
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("content-length") or 0)
                self.rfile.read(length)
                status, body = stub.responses.get((self.command, self.path),
                                                  (404, {"detail": "not in contract"}))
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _answer

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def play(self, interaction_id, body=None):
        i = INTERACTIONS[interaction_id]
        self.responses[(i["request"]["method"], i["request"]["path"])] = (
            i["response"]["status"], body if body is not None else i["response"]["body"])


@pytest.fixture
def provider_stub(flask_app, monkeypatch):
    stub = Stub()
    monkeypatch.setattr(flask_app, "FASTAPI_URL", stub.url)
    yield stub
    stub.server.shutdown()


def post(client, model="champion"):
    return client.post("/predict", data={"file": (io.BytesIO(b"age\n50\n"), "p.csv"),
                                         "model": model},
                       content_type="multipart/form-data", follow_redirects=True)


@pytest.mark.parametrize("nulls", [False, True], ids=["example", "nullable-fields-null"])
def test_results_page_and_export_from_contract_response(provider_stub, flask_client, nulls):
    """C-1: the page and the CSV export render the contract's response —
    including when every nullable field is null (blank cells, finding F1)."""
    c1 = INTERACTIONS["C-1"]["response"]
    body = with_nulls(c1["body"], c1["nullable"]) if nulls else c1["body"]
    provider_stub.play("C-1", body)

    page = post(flask_client)
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "· 2 patients" in html
    assert "Row 2: age: 450 is outside the allowed range" in html
    assert "Column &#39;chol&#39; is missing" in html

    export = flask_client.get("/export").get_data(as_text=True).splitlines()
    assert len(export) == 2 and export[1].startswith("1,")
    if nulls:
        assert export[1].startswith("1,,,,,,,,,1,")       # nulls exported as blanks


@pytest.mark.parametrize("interaction_id", ["C-2", "C-3"])
def test_refusals_show_the_providers_reason(provider_stub, flask_client, interaction_id):
    """C-2, C-3: the frontend shows the provider's `detail` on the upload page."""
    provider_stub.play(interaction_id)
    html = post(flask_client).get_data(as_text=True)
    detail = INTERACTIONS[interaction_id]["response"]["body"]["detail"]
    assert "<form" in html and detail.replace("'", "&#39;") in html


def test_health_and_model_list(provider_stub, flask_client):
    """C-4, C-5"""
    provider_stub.play("C-4")
    provider_stub.play("C-5")
    assert flask_client.get("/health").get_json() == {"flask": "ok", "fastapi": "ok"}
    assert flask_client.get("/api/models").get_json() == INTERACTIONS["C-5"]["response"]["body"]


def fields_the_frontend_reads(flask_app) -> dict:
    """Top-level (`data.X`) and per-patient (`r.X`, EXPORT_COLS) fields the
    frontend's code and templates use."""
    html = (ROOT / "frontend" / "templates" / "results.html").read_text()
    return {
        "top": set(re.findall(r"\bdata\.([a-z_]+)", html)),
        "row": set(re.findall(r"\br\.([a-z_]+)", html)) | set(flask_app.EXPORT_COLS),
        "error": set(re.findall(r"\be\.([a-z_]+)", html)),
    }


def test_contract_covers_every_field_the_frontend_reads(flask_app):
    """Guards the contract itself: a field read by the frontend but not in
    the contract would never be verified against the provider."""
    body = INTERACTIONS["C-1"]["response"]["body"]
    used = fields_the_frontend_reads(flask_app)
    assert used["top"] <= set(body), used["top"] - set(body)
    assert used["row"] <= set(body["results"][0]), used["row"] - set(body["results"][0])
    assert used["error"] <= set(body["errors"][0]), used["error"] - set(body["errors"][0])
