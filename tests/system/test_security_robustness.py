"""
Week 11 — security and robustness: sending what the documentation does not
suggest, the way an attacker (or a confused user) would.

SYS-7: whatever arrives, the web app answers with a page and the API with
JSON — never a 5xx, a stack trace or a debugger.
"""
import pytest
import requests

LEAKS = ("Traceback", "Werkzeug Debugger", "Internal Server Error", 'File "/')

HOSTILE_FILES = [
    pytest.param(b"", id="empty-file"),
    pytest.param(b"\xff\xfe\x00\x81binary\x00", id="binary-bytes"),
    pytest.param(b"age,sex,cp\n" + b"1" * 200_000 + b",Male,asymptomatic\n", id="200k-digit-number"),
    pytest.param(b"age,sex,cp\n1e999,Male,asymptomatic\n", id="infinite-age"),
    pytest.param(b"age,age,sex\n50,60,Male\n", id="duplicate-column"),
    pytest.param(b'age,sex,cp\n50,"<script>alert(1)</script>",asymptomatic\n', id="html-in-cell"),
    pytest.param(b"age,sex,cp\n50,Male;DROP TABLE x,asymptomatic\n", id="sql-like-cell"),
    pytest.param(b"id,age,sex,cp\n9" + b"9" * 40 + b",50,Male,asymptomatic\n", id="huge-id"),
    pytest.param(b'"unterminated,quote\n1,2\n', id="broken-quoting"),
    pytest.param(b"age;sex;cp\n50;Male;asymptomatic\n", id="semicolon-separated"),
]


@pytest.mark.parametrize("content", HOSTILE_FILES)
def test_hostile_file_through_the_web_ui(system, content):
    """SYS-7: the user always gets a page — results or the upload page with a
    message — and never an error page."""
    page = system.browser().upload(content)
    assert page.status_code == 200, page.text[:300]
    assert not any(leak in page.text for leak in LEAKS), page.text[:300]


@pytest.mark.parametrize("content", HOSTILE_FILES)
def test_hostile_file_straight_to_the_api(system, content):
    """SYS-7: the API answers 200 or 4xx, always in JSON."""
    response = system.post_csv(content)
    assert response.status_code < 500, response.text[:300]
    assert response.headers["content-type"].startswith("application/json")
    response.json()


@pytest.mark.parametrize("body", [
    pytest.param([], id="list-body"),
    pytest.param({"age": "fifty", "sex": "Male", "cp": "asymptomatic"}, id="age-text"),
    pytest.param({"age": 50, "sex": {"$ne": 1}, "cp": "asymptomatic"}, id="object-sex"),
    pytest.param('{"age": 1e309, "sex": "Male", "cp": "asymptomatic"}', id="age-overflow"),
    pytest.param({"age": 50, "sex": "Male", "cp": "asymptomatic", "admin": True}, id="extra-field"),
    pytest.param({"age": 50, "sex": "Male", "cp": "asymptomatic", "ca": 10**30}, id="huge-ca"),
])
def test_hostile_json_patient(system, body):
    """SYS-6, SYS-7: rejected with 422 in JSON, with a reason. A str body is
    sent as raw JSON text (1e309 parses to infinity, which requests refuses
    to serialise itself)."""
    if isinstance(body, str):
        response = requests.post(f"{system.api_url}/predict", data=body, timeout=10,
                                 headers={"content-type": "application/json"})
    else:
        response = requests.post(f"{system.api_url}/predict", json=body, timeout=10)
    assert response.status_code == 422, response.text[:300]
    assert response.json()["detail"]


def test_html_in_a_cell_is_shown_as_text_not_run(system):
    """SYS-7: a value echoed back in an error message is escaped (no XSS)."""
    page = system.browser().upload(
        b'age,sex,cp\n50,"<script>alert(1)</script>",asymptomatic\n').text
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_unknown_routes_and_methods(system):
    """SYS-7: no framework error pages with internals."""
    for response in (requests.get(f"{system.web_url}/admin", timeout=5),
                     requests.get(f"{system.web_url}/predict", timeout=5),
                     requests.delete(f"{system.api_url}/predict/csv", timeout=5)):
        assert response.status_code in (404, 405)
        assert not any(leak in response.text for leak in LEAKS)


def test_debugger_console_is_not_reachable(system):
    """NFR-6 — finding F3. start.sh and the Docker image ran Flask with
    debug=True on 0.0.0.0, which serves the Werkzeug interactive debugger:
    GET /console answered 200 with a PIN prompt, one PIN away from running
    any Python code on the server."""
    response = requests.get(f"{system.web_url}/console", timeout=5)
    assert response.status_code == 404
    assert "Werkzeug" not in response.text


def test_upload_size_limit(start_system):
    """NFR-5 — finding F4. There was no limit at all: any size was read into
    memory and forwarded. A 2 MB limit (set through MAX_UPLOAD_MB) makes the
    test small; the default is 10 MB."""
    system = start_system(web_env={"MAX_UPLOAD_MB": "2"})
    user = system.browser()
    too_big = b"age,sex,cp\n" + b"50,Male,asymptomatic\n" * 120_000      # ~2.5 MB
    page = user.upload(too_big)
    assert page.status_code == 413
    assert "too large" in page.text and "2 MB" in page.text
    assert "<form" in page.text                    # the upload page, ready to retry

    fits = b"age,sex,cp\n" + b"50,Male,asymptomatic\n" * 1000
    assert user.upload(fits).url.endswith("/results")
