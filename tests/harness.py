"""
Week 11 — system-test harness (a pytest plugin, loaded by tests/conftest.py).

Starts the application the way start.sh and the Docker image do: the FastAPI
backend (`uvicorn api.main:app`) and the Flask frontend (`python
frontend/app.py`) as two separate OS processes, each on a free port, using the
model artifacts of this test session's pipeline run. Tests talk to them only
over HTTP, the way a browser or another program would.

  * Readiness is decided by polling the health endpoints, never by a fixed sleep.
  * Each process writes its output to a log file in the test's tmp directory.
    When a test fails, the tail of both logs is printed with the failure.
  * The test controls only the environment around the system (which artifacts,
    which ports, starting and stopping processes); it never imports the
    application or reads its memory.
"""
import csv
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def base_env() -> dict:
    env = dict(os.environ)
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("FLASK_DEBUG", None)
    return env


class Service:
    """One OS process of the system under test."""

    def __init__(self, name, argv, env, port, health_path, log_path):
        self.name, self.argv, self.env = name, argv, env
        self.port, self.health_path, self.log_path = port, health_path, Path(log_path)
        self.proc = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def launch(self):
        with open(self.log_path, "ab") as log:
            # Own process group, so stop() also ends any child it spawns
            self.proc = subprocess.Popen(self.argv, cwd=ROOT, env=self.env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        return self

    def wait_ready(self, timeout: float = 30.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                pytest.fail(f"{self.name} exited with code {self.proc.returncode} "
                            f"before it was ready; log {self.log_path}:\n{self.log_tail()}")
            try:
                if requests.get(self.url + self.health_path, timeout=1).status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.1)
        self.stop()
        pytest.fail(f"{self.name} not ready after {timeout}s; log:\n{self.log_tail()}")

    def start(self):
        return self.launch().wait_ready()

    def wait_exit(self, timeout: float = 30.0) -> int:
        return self.proc.wait(timeout=timeout)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.running():
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)

    def log_tail(self, lines: int = 40) -> str:
        if not self.log_path.exists():
            return "(no log)"
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])


class Browser:
    """One person using the web UI. The requests.Session keeps their cookie,
    so two Browser objects are two different users."""

    def __init__(self, web_url: str):
        self.base = web_url
        self.http = requests.Session()

    def get(self, path, **kw):
        kw.setdefault("timeout", 30)
        return self.http.get(self.base + path, **kw)

    def upload(self, content: bytes, filename="patients.csv", model="champion",
               follow=True):
        return self.http.post(self.base + "/predict",
                              files={"file": (filename, content, "text/csv")},
                              data={"model": model}, allow_redirects=follow, timeout=120)

    # what the user sees on the results page
    def results_page(self) -> str:
        return self.get("/results").text

    def results(self) -> list:
        return parse_results(self.results_page())

    def export(self) -> list:
        resp = self.get("/export")
        assert resp.headers["Content-Type"].startswith("text/csv"), resp.text[:300]
        return list(csv.DictReader(io.StringIO(resp.text)))


def parse_results(html: str) -> list:
    """The patient rows the results page renders (its ALL_RESULTS data)."""
    match = re.search(r"const ALL_RESULTS = (.*?);\n", html)
    assert match, "results page has no patient table:\n" + html[:500]
    return json.loads(match.group(1))


def patient_count(html: str):
    match = re.search(r"(\d+) patients", html)
    return int(match.group(1)) if match else None


class RunningSystem:
    """The FastAPI backend and the Flask frontend, as deployed by start.sh."""

    def __init__(self, workdir: Path, artifacts, web_env=None, api_env=None):
        workdir.mkdir(parents=True, exist_ok=True)
        self.workdir = workdir
        api_port, web_port = free_port(), free_port()
        env_api = {**base_env(), "HEART_MODEL_DIR": str(artifacts.model_dir),
                   "HEART_PROC_DIR": str(artifacts.proc_dir), **(api_env or {})}
        env_web = {**base_env(), "FASTAPI_URL": f"http://127.0.0.1:{api_port}",
                   "WEB_HOST": "127.0.0.1", "WEB_PORT": str(web_port), **(web_env or {})}
        self.api = Service("api", [PY, "-m", "uvicorn", "api.main:app",
                                   "--host", "127.0.0.1", "--port", str(api_port)],
                           env_api, api_port, "/", workdir / "api.log")
        self.web = Service("web", [PY, "frontend/app.py"], env_web, web_port,
                           "/health", workdir / "web.log")

    def start(self):
        self.api.start()
        self.web.start()
        return self

    def stop(self):
        self.web.stop()
        self.api.stop()

    @property
    def api_url(self):
        return self.api.url

    @property
    def web_url(self):
        return self.web.url

    def browser(self) -> Browser:
        return Browser(self.web_url)

    def post_csv(self, content: bytes, model="champion"):
        return requests.post(f"{self.api_url}/predict/csv",
                             files={"file": ("patients.csv", content, "text/csv")},
                             data={"model_name": model}, timeout=120)

    def post_patient(self, patient, model=None):
        params = {"model_name": model} if model else None
        return requests.post(f"{self.api_url}/predict", json=patient, params=params,
                             timeout=30)

    def logs(self) -> str:
        return (f"--- api log ({self.api.log_path}) ---\n{self.api.log_tail()}\n"
                f"--- web log ({self.web.log_path}) ---\n{self.web.log_tail()}")


# ── fixtures ───────────────────────────────────────────────────────────────────
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)


def _print_logs_on_failure(request, systems):
    rep = getattr(request.node, "rep_call", None)
    if rep is not None and rep.failed:
        for system in systems:
            print(system.logs())


@pytest.fixture
def start_system(pipeline_artifacts, tmp_path, request):
    """Factory: start_system(**env) starts a fresh system for this test only.
    Use it for tests that stop, restart or reconfigure the system."""
    started = []

    def start(web_env=None, api_env=None, artifacts=None, launch=True):
        system = RunningSystem(tmp_path / f"system{len(started)}",
                               artifacts or pipeline_artifacts, web_env, api_env)
        started.append(system)
        return system.start() if launch else system

    yield start
    _print_logs_on_failure(request, started)
    for system in started:
        system.stop()


@pytest.fixture(scope="session")
def shared_system(pipeline_artifacts, tmp_path_factory):
    """One running system for tests that only read from it. Each test uses its
    own Browser (its own session cookie), so tests cannot see each other's
    results; tests that change the system use start_system instead."""
    system = RunningSystem(tmp_path_factory.mktemp("shared_system"), pipeline_artifacts)
    system.start()
    yield system
    system.stop()


@pytest.fixture
def system(shared_system, request):
    yield shared_system
    _print_logs_on_failure(request, [shared_system])
