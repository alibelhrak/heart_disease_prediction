"""
Week 11 — non-functional system tests: many users at once, and response time.

Concurrency tests force the overlap they look for: every simulated user waits
at a threading.Barrier and all of them send their request at the same moment.
Timing budgets come from the requirements (NFR-1..3) with wide headroom, so
they fail for a real regression, not for a busy laptop.
"""
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from tests.harness import parse_results, patient_count

USERS = 10


def all_at_once(n, action):
    """Run action(i) in n threads released together. Returns [(result, seconds)]."""
    start_line = threading.Barrier(n)

    def run(i):
        start_line.wait()
        started = time.perf_counter()
        result = action(i)
        return result, time.perf_counter() - started

    with ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(run, range(n)))


def test_ten_users_at_once_each_see_their_own_results(system, patients_csv):
    """SYS-8, NFR-1: 10 users upload different files at the same moment; each
    results page shows that user's own patients, within 5 s."""
    files = [patients_csv(n=50, seed=100 + i) for i in range(USERS)]
    users = [system.browser() for _ in range(USERS)]

    def upload(i):
        page = users[i].upload(files[i], filename=f"clinic{i}.csv")
        return page.text

    outcomes = all_at_once(USERS, upload)
    seconds = sorted(t for _, t in outcomes)
    print(f"\nNFR-1 latency: median {statistics.median(seconds):.2f}s, max {seconds[-1]:.2f}s")

    for i, (page, _) in enumerate(outcomes):
        assert f"clinic{i}.csv" in page
        assert patient_count(page) == 50
    # Afterwards, each user still sees their own file — no session mix-up
    for i, user in enumerate(users):
        assert f"clinic{i}.csv" in user.results_page()
    assert seconds[-1] < 5.0


def test_same_file_from_many_users_gives_identical_predictions(system, patients_csv):
    """SYS-9 under concurrency: scoring is not affected by other requests."""
    content = patients_csv(n=20, seed=7)
    users = [system.browser() for _ in range(USERS)]
    outcomes = all_at_once(USERS, lambda i: parse_results(users[i].upload(content).text))
    first = [(r["id"], r["probability_disease"]) for r in outcomes[0][0]]
    for rows, _ in outcomes[1:]:
        assert [(r["id"], r["probability_disease"]) for r in rows] == first


def test_project_sized_file_is_scored_in_time(system, dataset_920):
    """NFR-2: the 920-patient dataset is scored within 10 s (through the UI)."""
    started = time.perf_counter()
    page = system.browser().upload(dataset_920, filename="heart_disease_uci.csv").text
    elapsed = time.perf_counter() - started
    print(f"\nNFR-2: 920 patients in {elapsed:.2f}s")
    assert patient_count(page) == 920, page[:300]
    assert elapsed < 10.0


def test_health_answers_quickly_while_a_large_file_is_scored(system, dataset_920):
    """NFR-3 — finding F2. POST /predict/csv was an `async def` doing seconds
    of CPU work on the event loop, so every other request — including the
    health check a load balancer uses — waited for it (2.3 s measured for a
    2,760-row file). Health must answer within 1 s regardless."""
    big = dataset_920 + b"\n".join(dataset_920.split(b"\n")[1:]) * 2   # ~2,760 rows
    upload = threading.Thread(target=system.post_csv, args=(big,))
    upload.start()
    time.sleep(0.3)                     # let the scoring start
    worst = 0.0
    while upload.is_alive():
        started = time.perf_counter()
        assert requests.get(f"{system.api_url}/", timeout=10).status_code == 200
        worst = max(worst, time.perf_counter() - started)
        time.sleep(0.1)
    upload.join()
    print(f"\nNFR-3: slowest health check during scoring {worst:.2f}s")
    assert worst < 1.0
