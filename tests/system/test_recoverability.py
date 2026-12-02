"""
Week 11 — recoverability and operability: outages, restarts and start-up.

Each test here stops or restarts part of the system, so each starts its own
(start_system) instead of using the shared one.
"""
import sys
import time

import requests

from tests.harness import RunningSystem, parse_results


def test_backend_outage_and_recovery(start_system, patients_csv):
    """NFR-3, NFR-4: while the API is down the user gets a clear message and
    the web health check says so (quickly, with 200); once the API is back,
    uploads work again without restarting the web app."""
    system = start_system()
    user = system.browser()

    system.api.stop()
    page = user.upload(patients_csv(n=3))
    assert page.status_code == 200
    assert "Cannot reach FastAPI backend" in page.text
    started = time.perf_counter()
    health = requests.get(f"{system.web_url}/health", timeout=5)
    assert (health.status_code, health.json()) == (200, {"flask": "ok", "fastapi": "unreachable"})
    assert time.perf_counter() - started < 1.0

    system.api.start()                                   # same port, web app untouched
    assert user.upload(patients_csv(n=3)).url.endswith("/results")
    assert requests.get(f"{system.web_url}/health", timeout=5).json()["fastapi"] == "ok"


def test_predictions_survive_an_api_restart(start_system, patients_csv):
    """SYS-9: the API reloads the same models from disk after a restart."""
    system = start_system()
    content = patients_csv(n=8, seed=9)
    before = system.post_csv(content).json()["results"]
    system.api.stop()
    system.api.start()
    after = system.post_csv(content).json()["results"]
    assert [(r["id"], r["probability_disease"]) for r in before] == \
        [(r["id"], r["probability_disease"]) for r in after]


def test_web_restart_loses_results_gracefully(start_system, patients_csv):
    """Results are kept in the web app's memory (a documented design choice:
    they are too large for a cookie). After a restart they are gone; the user
    is sent back to the upload page, not shown an error."""
    system = start_system()
    user = system.browser()
    user.upload(patients_csv(n=3))
    system.web.stop()
    system.web.start()
    for path in ("/results", "/export"):
        response = user.get(path)
        assert response.status_code == 200 and response.url.endswith("/")
        assert "<form" in response.text


def test_api_refuses_to_start_without_model_artifacts(pipeline_artifacts, tmp_path):
    """NFR-7: a deployment without models fails at start-up, loudly, instead
    of starting and failing every request later."""
    empty = type(pipeline_artifacts)(model_dir=tmp_path / "no-models",
                                     proc_dir=pipeline_artifacts.proc_dir)
    system = RunningSystem(tmp_path / "sys", empty)
    system.api.launch()
    try:
        assert system.api.wait_exit(timeout=30) != 0
    finally:
        system.api.stop()
    assert "champion_info.json" in system.api.log_tail(80)


def test_web_starts_in_production_mode(start_system):
    """NFR-6, F3: one process (no debug reloader child) and debug off."""
    system = start_system()
    assert "Debug mode: off" in system.web.log_tail(80)


def test_start_script_brings_up_both_services(pipeline_artifacts, tmp_path):
    """OAT: start.sh — the Docker image's entry point — starts both services
    on the configured ports and they talk to each other."""
    from tests.harness import Service, base_env, free_port
    api_port, web_port = free_port(), free_port()
    env = {**base_env(), "API_PORT": str(api_port), "WEB_PORT": str(web_port),
           "PYTHON": sys.executable,
           "HEART_MODEL_DIR": str(pipeline_artifacts.model_dir),
           "HEART_PROC_DIR": str(pipeline_artifacts.proc_dir)}
    script = Service("start.sh", ["bash", "start.sh"], env, web_port, "/health",
                     tmp_path / "start.log").start()
    try:
        assert requests.get(f"http://127.0.0.1:{web_port}/health",
                            timeout=5).json() == {"flask": "ok", "fastapi": "ok"}
        assert requests.get(f"http://127.0.0.1:{api_port}/", timeout=5).json()["status"] == "ok"
    finally:
        script.stop()
    time.sleep(0.5)
    for port in (api_port, web_port):          # nothing left running
        try:
            requests.get(f"http://127.0.0.1:{port}/", timeout=1)
            raise AssertionError(f"something still listens on {port} after stop")
        except requests.ConnectionError:
            pass


def test_evicted_results_send_the_user_back_to_upload(start_system, patients_csv):
    """SYS-8 with a small store (MAX_STORED_RESULTS=3): the oldest results
    are evicted, the user gets the upload page back, nobody sees someone else's."""
    system = start_system(web_env={"MAX_STORED_RESULTS": "3"})
    users = [system.browser() for _ in range(4)]
    for i, user in enumerate(users):
        user.upload(patients_csv(n=2, seed=i), filename=f"u{i}.csv")
    assert users[0].get("/results").url.endswith("/")          # evicted
    for i, user in enumerate(users[1:], start=1):
        page = user.results_page()
        assert f"u{i}.csv" in page and len(parse_results(page)) == 2
