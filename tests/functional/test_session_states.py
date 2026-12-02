"""
State transition testing of one user's session in the Flask frontend.

States (what the server holds for this browser):

  NONE     no result id in the session
  RESULTS  a stored result with at least one patient
  EMPTY    a stored result with no patients (every row was invalid)
  GONE     the session has a result id, but the store no longer has it
           (evicted by other users, or the web app restarted)

Events and expected outputs (the state table). "—" means the state is unchanged.

  Event ↓ State →   | NONE           | RESULTS          | EMPTY            | GONE
  ------------------+----------------+------------------+------------------+---------------
  upload_ok         | RESULTS/page   | RESULTS/page     | RESULTS/page     | RESULTS/page
  upload_empty      | EMPTY/page     | EMPTY/page       | EMPTY/page       | EMPTY/page
  upload_refused    | —/upload_error | —/upload_error   | —/upload_error   | —/upload_error
  backend_rejects   | —/upload_error | —/upload_error   | —/upload_error   | —/upload_error
  view_results      | —/upload_page  | —/results_page   | —/results_page   | —/upload_page
  export            | —/upload_page  | —/csv            | —/results_page   | —/upload_page
  evict             | —              | GONE             | GONE             | —

A refused upload keeps the previous results (it never reaches the store).

Coverage:
  * 0-switch: every (state, event) cell above → test_every_transition
  * 1-switch: every pair of consecutive events from every state → test_every_event_pair
  * random long walks: Hypothesis RuleBasedStateMachine → TestSessionMachine
Invariant checked after every step: one browser never holds more than one
entry in RESULT_STORE (replacing a result frees the old one).
"""
import io
import itertools

import pytest
import requests_mock as rm
from hypothesis import HealthCheck, settings
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from tests.conftest import fake_prediction_payload

STATES = ("NONE", "RESULTS", "EMPTY", "GONE")
EVENTS = ("upload_ok", "upload_empty", "upload_refused", "backend_rejects",
          "view_results", "export", "evict")


class Model:
    """The oracle: what the state table says should happen."""

    def __init__(self):
        self.state = "NONE"

    def step(self, event):
        s = self.state
        if event == "upload_ok":
            self.state = "RESULTS"
            return "results_page"
        if event == "upload_empty":
            self.state = "EMPTY"
            return "results_page"
        if event in ("upload_refused", "backend_rejects"):
            return "upload_error"
        if event == "view_results":
            return "results_page" if s in ("RESULTS", "EMPTY") else "upload_page"
        if event == "export":
            return {"RESULTS": "csv", "EMPTY": "results_page"}.get(s, "upload_page")
        if event == "evict":
            if s in ("RESULTS", "EMPTY"):
                self.state = "GONE"
            return None
        raise ValueError(event)


class Session:
    """The real system: one browser against the Flask app, FastAPI stubbed."""

    def __init__(self, fe, client, mock):
        self.fe, self.client, self.mock = fe, client, mock
        self.url = f"{fe.FASTAPI_URL}/predict/csv"

    def upload(self, filename="p.csv"):
        return self.client.post("/predict", data={"file": (io.BytesIO(b"age\n50\n"), filename),
                                                  "model": "champion"},
                                content_type="multipart/form-data", follow_redirects=True)

    def step(self, event):
        if event == "upload_ok":
            self.mock.post(self.url, json=fake_prediction_payload(3))
            return observe(self.upload())
        if event == "upload_empty":
            self.mock.post(self.url, json=fake_prediction_payload(0))
            return observe(self.upload())
        if event == "upload_refused":
            return observe(self.upload("notes.txt"))
        if event == "backend_rejects":
            self.mock.post(self.url, status_code=400, json={"detail": "Unknown model"})
            return observe(self.upload())
        if event == "view_results":
            return observe(self.client.get("/results", follow_redirects=True))
        if event == "export":
            return observe(self.client.get("/export", follow_redirects=True))
        if event == "evict":
            self.fe.RESULT_STORE.clear()
            return None
        raise ValueError(event)


def observe(response) -> str:
    """Classify a response as one of the outputs in the state table."""
    assert response.status_code == 200
    if response.mimetype == "text/csv":
        return "csv"
    html = response.get_data(as_text=True)
    if "ALL_RESULTS" in html:
        return "results_page"
    assert "<form" in html
    return "upload_error" if 'class="error-box"' in html else "upload_page"


def drive_to(state, session, model):
    """Shortest event sequence from NONE to `state`."""
    path = {"NONE": [], "RESULTS": ["upload_ok"], "EMPTY": ["upload_empty"],
            "GONE": ["upload_ok", "evict"]}[state]
    for event in path:
        assert session.step(event) == model.step(event)
    assert model.state == state


def check_invariant(fe):
    assert len(fe.RESULT_STORE) <= 1


@pytest.fixture
def session(flask_app, flask_client, fastapi_stub):
    return Session(flask_app, flask_client, fastapi_stub)


@pytest.mark.parametrize("state, event", list(itertools.product(STATES, EVENTS)))
def test_every_transition(session, state, event):
    """0-switch coverage: all 4 × 7 = 28 cells of the state table."""
    model = Model()
    drive_to(state, session, model)
    assert session.step(event) == model.step(event), (state, event)
    check_invariant(session.fe)


@pytest.mark.parametrize("state", STATES)
def test_every_event_pair(flask_app, state):
    """1-switch coverage: from every state, every pair of consecutive events
    (4 × 7 × 7 = 196 paths). A fresh browser for each path."""
    failures = []
    for first, second in itertools.product(EVENTS, EVENTS):
        flask_app.RESULT_STORE.clear()
        with rm.Mocker() as mock:
            session, model = Session(flask_app, flask_app.app.test_client(), mock), Model()
            drive_to(state, session, model)
            for event in (first, second):
                actual, expected = session.step(event), model.step(event)
                if actual != expected:
                    failures.append(f"{state} → {first} → {second}: {event} gave {actual}, "
                                    f"expected {expected}")
                    break
            check_invariant(flask_app)
    assert not failures, "\n".join(failures)


def test_refused_upload_keeps_previous_results(session):
    """The one cell of the table that is easy to get wrong: a refused upload
    must not throw away what the user already had."""
    session.step("upload_ok")
    before = session.client.get("/results").get_data(as_text=True)
    assert session.step("upload_refused") == "upload_error"
    assert session.client.get("/results").get_data(as_text=True) == before


def test_forged_result_id_is_treated_as_gone(flask_app, flask_client):
    """A sneak path: a session cookie naming a result id that was never
    stored (or someone else's guess) behaves like GONE, not like an error."""
    with flask_client.session_transaction() as s:
        s["result_id"] = "00000000-0000-0000-0000-000000000000"
    assert observe(flask_client.get("/results", follow_redirects=True)) == "upload_page"
    assert observe(flask_client.get("/export", follow_redirects=True)) == "upload_page"


class SessionMachine(RuleBasedStateMachine):
    """Random walks through the state table, compared with the model."""

    def __init__(self):
        super().__init__()
        import frontend.app as fe
        fe.RESULT_STORE.clear()
        fe.app.config.update(TESTING=True)
        self.mock = rm.Mocker()
        self.mock.start()
        self.session = Session(fe, fe.app.test_client(), self.mock)
        self.model = Model()

    def teardown(self):
        self.mock.stop()
        self.session.fe.RESULT_STORE.clear()

    def _step(self, event):
        assert self.session.step(event) == self.model.step(event), (self.model.state, event)

    @rule()
    def upload_ok(self):
        self._step("upload_ok")

    @rule()
    def upload_empty(self):
        self._step("upload_empty")

    @rule()
    def upload_refused(self):
        self._step("upload_refused")

    @rule()
    def backend_rejects(self):
        self._step("backend_rejects")

    @rule()
    def view_results(self):
        self._step("view_results")

    @rule()
    def export(self):
        self._step("export")

    @rule()
    def evict(self):
        self._step("evict")

    @invariant()
    def one_entry_per_browser(self):
        check_invariant(self.session.fe)


TestSessionMachine = SessionMachine.TestCase
TestSessionMachine.settings = settings(max_examples=40, stateful_step_count=12, deadline=None,
                                       suppress_health_check=list(HealthCheck))
