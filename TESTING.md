# Testing

## Running the tests

```bash
pip install -r requirements-dev.txt
python pipeline.py                       # every stage, cheapest first (what CI runs)
python pipeline.py --until contract      # skip the slower system/acceptance stages
pytest                                   # all tests, plain
pytest -m unit                           # one level: unit, dataflow, functional,
                                         # integration, contract, system, acceptance
pytest -m "not slow"                     # skip the end-to-end pipeline tests
pytest -n auto                           # in parallel (pytest-xdist)
pytest --cov --cov-branch --cov-report=term-missing   # with branch coverage
```

Each test is marked with its level automatically from its folder
(`tests/conftest.py`); the `guard` stage of `pipeline.py` fails if a test sits
outside every level, so no test can silently drop out of CI.

### The pipeline (`pipeline.py`, W13)

| Stage | Runs | Fails when |
|---|---|---|
| guard | `pytest --collect-only -m "not (<levels>)"` | a test has no level |
| static | `pylint --errors-only` on src, api, frontend, scripts, tools | undefined names, bad calls, ... |
| unit → integration | `pytest -m <level>` with coverage collected across stages | a test fails; after integration, coverage < 85 % |
| contract | consumer + provider tests of `contracts/frontend-api.json` | either side breaks the contract |
| system, acceptance | through `tools/rerun.py` (failed tests rerun twice) | a test fails on every attempt |

The pipeline stops at the first failing stage. JUnit reports go to
`reports/junit-<stage>.xml`. `python pipeline.py --sabotage <stage>` copies
the repository to a temporary folder, plants one fault meant for that stage
(an untagged test, an undefined name, a failing assertion) and checks that
exactly that stage catches it.

CI: `.github/workflows/tests.yml` runs guard → contract on Python 3.11
and 3.12, then system + acceptance, then (on `main` and manual runs only)
mutation testing with a minimum score of 90 %. It runs on every push to a
branch, and from the Actions tab. `.github/workflows/pipeline.yaml` calls it on
`main` and on pull requests, before training and the Docker build. The Docker smoke test polls the health
endpoints instead of sleeping, and checks the debugger console is absent.

### Tools

| Tool | Purpose |
|---|---|
| `tools/mutation.py` | Mutation testing (ROR, LCR, AOR, UOI, NEG, CRP, RVR) in throwaway copies of the repo. `--suite` takes any pytest selection, e.g. to score an AI-generated test suite against the same mutants. Equivalent mutants are listed with the reason and not scored. |
| `tools/rerun.py` | Reruns failed tests; a test that passes on rerun is reported as **flaky** (and fails the run with `--fail-on-flaky`). |
| `tools/complexity.py` | Cyclomatic complexity per function (see `docs/testing/cfg_analysis.md`). |
| `tools/traceability.py` | Requirement → test matrix (see `docs/testing/system_test_plan.md`). |

Mutation score of the default targets (validation, features, response
helpers, result store): first run **86.9 %** (93/107). The 14 survivors led to
`tests/unit/test_response_helpers.py` (11 killed) and 3 documented
equivalent mutants; now **100 %** of the non-equivalent mutants are killed.

### Test documents (`docs/testing/`)

| Document | Contents |
|---|---|
| `system_requirements.md` | SYS-1..9 and NFR-1..7 — the test basis for system tests |
| `system_test_plan.md` | Scope, approach, environment, entry/exit criteria, traceability matrix, risks, findings F1–F6 |
| `user_stories.md` | US-1..5 with acceptance criteria and three-amigos questions |
| `design_review.md` | Integration points IP-1..9 and review findings R-1..13 |
| `cfg_analysis.md` | Control-flow graphs, V(G), basis paths |

The suite never reads models or data from the repository. A small synthetic
dataset is pushed through the real `preprocess → train` pipeline once per
session inside a pytest temporary directory (`pipeline_artifacts` fixture in
`tests/conftest.py`), and every test that needs a scaler, feature list or
model uses those artifacts. The FastAPI backend is stubbed with
`requests-mock` for the Flask unit tests; `test_flask_fastapi_live.py` instead
starts the real FastAPI app in a uvicorn server on a free local port.
`test_model_quality.py` trains with the real `params.yaml` grids on the
920-row dataset from `data/raw/generate.py` (about 20 seconds, once per session).

## Layout

```
tests/
├── conftest.py                          shared fixtures (tmp_path artifacts, clients, stubs)
├── unit/
│   ├── test_preprocess_branches.py      impute, encode, engineer          (W5, Ali)
│   ├── test_compute_metrics.py          compute_metrics                   (W5, Ali)
│   ├── test_api_helpers.py              safe_float, ohe, preprocess_row   (W5, Mohaned)
│   ├── test_flask_error_paths.py        Flask /predict error paths        (W5, Mohaned)
│   └── test_features.py                 src/features.py                   (W7, Ali)
├── dataflow/
│   ├── test_defuse_scaler_features.py   scaler + feature list def-use     (W6, Ali)
│   ├── test_train_params.py             params.yaml → train()             (W6, Ali)
│   └── test_defuse_result_store.py      RESULT_STORE def-use + leaks      (W6, Mohaned)
├── integration/
│   ├── test_api_endpoints.py            api/ coverage gaps                (W7, Mohaned)
│   ├── test_flask_routes.py             frontend/ coverage gaps           (W7, Mohaned)
│   ├── test_pipeline_contract.py        preprocess → train → API contract (W9, Ali)
│   ├── test_model_quality.py            quality on the 920-row dataset,
│   │                                    determinism of the pipeline       (W9, Ali)
│   ├── test_csv_validation.py           CSV validation layer + results UI (W9, Mohaned)
│   └── test_flask_fastapi_live.py       Flask ↔ real FastAPI over HTTP    (W9, Mohaned)
├── unit/  (additions)
│   ├── test_basis_paths.py              basis path testing, V(G) checked against the code
│   └── test_response_helpers.py         echo, row_identifier — written from mutation survivors
├── integration/  (additions)
│   └── test_known_defects.py            open review findings R-5, R-6, R-10 as strict xfail
├── contract/                            consumer-driven contract (contracts/frontend-api.json)
│   ├── test_consumer.py                 Flask against a stub HTTP server playing the contract
│   └── test_provider.py                 real FastAPI replays every interaction
├── system/                              real processes over HTTP (tests/harness.py)        (W11)
│   ├── test_scenarios.py                use-case flows: main + alternatives
│   ├── test_concurrency_performance.py  10 users at once, NFR-1..3 response times
│   ├── test_security_robustness.py      hostile files/JSON, XSS, debugger, upload limit
│   ├── test_recoverability.py           API outage/restart, web restart, start.sh, no models
│   └── test_traceability.py             every requirement has a test, no dangling IDs
├── acceptance/                          user stories as Gherkin (pytest-bdd)              (W11)
│   ├── features/*.feature               US-1..5, incl. operational acceptance (US-5)
│   ├── conftest.py                      step definitions
│   └── test_export_plain.py             US-3 in plain pytest, for comparison
└── functional/
    ├── test_session_states.py           state transitions of a user session: 0-switch,
    │                                    1-switch, Hypothesis state machine
    ├── test_pairwise.py                 all-pairs of 9 categorical inputs (29 of 55,296)
    ├── test_metamorphic.py              10 metamorphic relations of /predict/csv
    ├── test_fuzz.py                     Hypothesis fuzzing of both endpoints (found F6)
    ├── test_f1_gate_bva.py              BVA of the CI F1 gate (0.70)      (W8, Ali)
    ├── test_properties.py               Hypothesis properties; training
    │                                    vs serving consistency            (W8, Ali)
    ├── test_categorical_ep.py           EP of categorical/boolean inputs  (W8, Mohaned)
    ├── test_risk_bva.py                 BVA of risk cut-offs 0.40 / 0.70  (W8, Mohaned)
    ├── test_decision_tables.py          Flask /predict + API /predict/csv (W8, Mohaned)
    └── test_predict_json.py             JSON POST /predict: EP + BVA      (W8, Mohaned)
```

## Defects found by the tests

| Defect | Location | Detected by | Fix |
|---|---|---|---|
| Training/serving skew: API computed `age_group` as `(age-30)//10`, training used bins (0,45], (45,55], (55,65], (65,120] — ages such as 40, 50, 60 got a different feature value at inference | `api/main.py` | `test_api_preprocess_row_matches_training_pipeline`, `test_age_group_parity_at_bin_edges` | Shared `src/features.py` |
| Missing categorical values (NaN) encoded as all-zero vectors in the API instead of a default category | `api/main.py` | `test_preprocess_row_nan_categorical_uses_default` | `cat_or_default()` |
| `RESULT_STORE` grew without bound (memory leak) | `frontend/app.py` | `test_store_is_bounded_across_sessions`, `test_second_predict_replaces_first_in_same_session` | Bounded `OrderedDict`, one entry per session |
| `/export` left a temp file on disk per download | `frontend/app.py` | `test_export_creates_no_temp_files` | Stream CSV from memory |
| Results page crashed (ZeroDivisionError) when every row failed | `results.html` | `test_results_page_with_zero_patients_does_not_crash` | Guard division |
| Training ignored `params.yaml` | `src/train.py` | `test_train_passes_params_to_every_grid` | `load_params()` + `build_grids()` |
| MLflow ≥ 3 refused to log RandomForest (default skops format) | `src/train.py` | `pipeline_artifacts` fixture | `serialization_format="cloudpickle"` |
| `safe_float("nan")` / `safe_float("inf")` returned NaN / inf, so a CSV cell containing the text `nan` made the row's feature vector non-finite and the row failed | `api/main.py` | `test_safe_float_always_finite` (Hypothesis) | Check `math.isfinite` after conversion |
| Categories were case-sensitive: `"male"`, `"FEMALE"`, `"Asymptomatic"` were silently encoded as all zeros (neither category) | `api/main.py` | `test_v2_case_and_whitespace_variants` | `features.canonical_category()` |
| A blank `id` cell made `int(NaN)` fail, so the whole patient was dropped into `errors` | `api/main.py` | `test_blank_id_cell_still_scored` | `row_identifier()` falls back to the row number |
| Invalid CSV values (unknown category such as `Mael`, age 450, cholesterol `high`) were silently replaced by defaults and the patient was scored anyway | `api/main.py` | `test_invalid_rows_are_reported_not_scored` | `api/validation.py`: invalid rows go to `errors`, missing columns to `warnings` |
| Skipped rows were never shown in the web UI | `results.html` | `test_results_page_lists_skipped_rows_and_warnings` | Notices block on the results page |
| When FastAPI rejected a request, Flask showed only "400 Client Error" and dropped the backend's reason | `frontend/app.py` | `test_backend_rejection_is_reported` (live), `test_backend_error_detail_is_shown` | `backend_error()` shows FastAPI's `detail` |
| The F1 gate was a top-level script and could not be tested | `scripts/check_threshold.py` | `test_f1_gate_bva.py` | `passes()` + `main()` |
| ROC-AUC with single-class labels raised or returned NaN depending on scikit-learn version | `src/train.py` | `test_single_class_ground_truth_gives_nan_auc` | Explicit branch |
| **F1** — a blank numeric cell (e.g. `chol`) was echoed back as NaN; JSON cannot carry NaN, so the whole upload failed with HTTP 500. The project's own 920-row dataset triggered it | `api/main.py` | `test_file_with_blank_cells_is_scored` (system) | `echo()` turns NaN/inf into `null` |
| **F2** — `async def predict_csv` did seconds of CPU work on the event loop; the health check waited 2.3 s | `api/main.py` | `test_health_answers_quickly_while_a_large_file_is_scored` (system) | plain `def` → threadpool |
| **F3** — Flask ran with `debug=True` on 0.0.0.0: `/console` served the Werkzeug debugger | `frontend/app.py` | `test_debugger_console_is_not_reachable` (system) | debug only with `FLASK_DEBUG=1` |
| **F4** — no upload size limit | `frontend/app.py` | `test_upload_size_limit` (system) | `MAX_UPLOAD_MB` (default 10) + 413 page |
| **F5** — `{"age": 1e309}` was rejected, but the 422 echoed `inf` and crashed into a 500 | `api/main.py` | `test_hostile_json_patient[age-overflow]` (system) | JSON-safe validation handler |
| **F6** — a trailing comma on every row shifted every column one place left; a garbage row was scored as High risk instead of reported; extra cells gave a 500 | `api/main.py` | Hypothesis fuzzing, `test_csv_endpoint_structured_garbage` | `read_csv(index_col=False)` + positional index |
| `start.sh` ignored port settings and needed `python`/`uvicorn` on `PATH` | `start.sh` | `test_start_script_brings_up_both_services` (system) | `API_PORT`, `WEB_PORT`, `PYTHON` |
| Regression introduced while fixing F6: the extra-cells check hit csv's 128 kB field limit → 500 | `api/main.py` | `test_hostile_file_*[200k-digit-number]` (system, via `pipeline.py`) | catch `csv.Error` |

Open findings from the design review (R-5 invented model list, R-6 constant
secret key, R-10 raw category spelling echoed) are pinned as strict-xfail
tests in `tests/integration/test_known_defects.py`: CI stays green while they
are open and turns red the moment one is fixed without removing its marker.

## Techniques from the course readings that are not applied, and why

| Technique | Decision |
|---|---|
| AI-assisted test generation / evaluation | Not automated here: it needs the team's own prompts and a model. The comparison it calls for is supported: generate a suite, then score it with `python tools/mutation.py --suite <its path>` against the same mutants as the hand-written tests. |
| Search-based test generation (Pynguin) | Not used: Hypothesis already covers automatic input generation here (properties, fuzzing, a state machine). Pynguin's generated tests assert the code's *current* behaviour (regression oracles), so they could not have found F1–F6. If the team wants to try it, `tools/mutation.py --suite` can score its output against the hand-written tests. |
| Chaos engineering | Only its single-host part is applied: killing and restarting the API and web processes (`test_recoverability.py`, US-5). Network faults, latency injection and multi-node failure need the Kubernetes deployment, which is out of scope for the test environment. |
