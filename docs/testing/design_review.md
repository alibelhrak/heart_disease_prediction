# Design and API review: integration points and findings

A static review of how the parts of the system connect. It was done before
writing the system, contract and acceptance tests, and was used to decide
what those tests must cover. Integration points are numbered **IP-n** and
review findings **R-n**. Defects confirmed by running tests are **F-n**
(see the [test plan](system_test_plan.md)).

## Architecture

```
 clinician's browser ──IP-1──► Flask frontend ──IP-2/IP-3──► FastAPI backend ◄──IP-4── integrator
   (form, cookie)            (frontend/app.py)              (api/main.py)
                                                                 │ IP-5 (files on disk at start-up)
 params.yaml ─IP-7─► src/train.py ◄─IP-6─ src/preprocess.py ─────┘
                         │ IP-9: champion_info.json → scripts/check_threshold.py (CI gate)
 start.sh / Docker ─IP-8─► starts both processes (ports, env)
```

## Integration points

| IP | Between | Interface | What can go wrong | Tested by |
|---|---|---|---|---|
| IP-1 | Browser ↔ Flask | multipart form `file`, `model`; session cookie `result_id` | size, file type, session mix-ups, stale session | system: scenarios, security, concurrency; functional: `test_session_states.py` |
| IP-2 | Flask ↔ FastAPI `POST /predict/csv` | multipart in; JSON out (`results[]`, `errors[]`, `warnings[]`, `detail` on 4xx) | fields renamed or removed, nulls, error shape | contract: `contracts/frontend-api.json` (C-1..C-3) |
| IP-3 | Flask ↔ FastAPI `GET /`, `GET /models` | JSON | backend down or slow | contract C-4, C-5; system: recoverability |
| IP-4 | Integrator ↔ FastAPI `POST /predict` | JSON validated by `PatientIn` | 422 shape, non-finite numbers | functional: `test_predict_json.py`, `test_fuzz.py`; acceptance US-4 |
| IP-5 | FastAPI ↔ artifacts | `champion_info.json`, `*.joblib`, `scaler.joblib`, `feature_names.json`; paths from `HEART_MODEL_DIR` / `HEART_PROC_DIR` | missing or stale files, training/serving skew | integration: `test_pipeline_contract.py`; system: NFR-7 |
| IP-6 | preprocess ↔ train | processed CSVs, scaler | column order | integration: `test_pipeline_contract.py` |
| IP-7 | params.yaml ↔ train | YAML grids | parameters ignored | dataflow: `test_train_params.py` |
| IP-8 | start.sh ↔ processes | `API_PORT`, `WEB_PORT`, `FASTAPI_URL`, `PYTHON` | wrong port, orphan processes | system: `test_start_script_brings_up_both_services`; CI smoke test |
| IP-9 | train ↔ CI gate | `metrics.f1` in `champion_info.json` | gate reads the wrong key | functional: `test_f1_gate_bva.py` |

## Findings

Severity: **H** wrong clinical output or security exposure. **M** a failure the user sees, or an operability problem. **L** quality or maintainability.

| R | Finding | Sev | Status |
|---|---|---|---|
| R-1 | The Flask ↔ FastAPI response format (IP-2) was implicit: the fields the template reads were not written down anywhere, so a rename in the API would only show up as a blank column in the browser. | M | **Fixed**: consumer-driven contract plus provider verification, and a test that the contract covers every field the frontend reads |
| R-2 | The API echoes raw cell values back to the client (IP-2). Values that are valid in pandas (NaN, inf) are not valid JSON. | H | **Fixed**: this was confirmed as F1 (blank cell → 500) and F5 (inf in a 422 → 500); `echo()` and the validation handler now make values JSON-safe |
| R-3 | `validate_frame` (V(G)=13) and `predict_csv` (V(G)=12) exceed McCabe's threshold of 10 ([cfg_analysis.md](cfg_analysis.md)). | L | Open: refactor recommended. F1, F2 and F6 were all in `predict_csv` |
| R-4 | Two row-numbering schemes: `validate_frame` numbers rows by position, `predict_csv` by DataFrame label. They agree only while the index is 0..n−1. | H | **Fixed**: confirmed as F6 (a trailing comma shifted the columns, and a garbage row was scored as High risk); `index_col=False` plus `reset_index` |
| R-5 | `/api/models` returns a hard-coded model list, with the champion "XGBoost", when the backend is unreachable. The UI then offers models that may not exist. | L | Open: strict xfail `test_model_list_is_not_invented_when_backend_is_down` |
| R-6 | `FLASK_SECRET_KEY` falls back to a constant that is visible in the source, so anyone can sign a session cookie. Today the cookie holds only a random UUID, which limits the impact. | M | Open: strict xfail `test_session_secret_is_not_a_published_constant` |
| R-7 | The API allows CORS from `*`. Any web page can call it from a visitor's browser. There is no authentication, so nothing extra is exposed today. | L | Open: restrict the allowed origins to the frontend when deploying |
| R-8 | Production runs the Flask development server (`python frontend/app.py`) with `debug=True`. That exposes the Werkzeug console and uses a single-process reloader. | H | **Fixed (debug)**: confirmed as F3; debug is now on only with `FLASK_DEBUG=1`. Running gunicorn is still recommended |
| R-9 | Uploads have no size limit at any IP. | M | **Fixed**: confirmed as F4; `MAX_UPLOAD_MB` (default 10) and a 413 page |
| R-10 | `/predict/csv` echoes the raw spelling of categories (`"  mALE "`). The model uses the canonical value ("Male"), and `/predict` echoes the canonical one. | L | Open: strict xfail `test_results_show_the_category_the_model_used` |
| R-11 | `async def predict_csv` does seconds of CPU work on the event loop (IP-3 health is blocked). | M | **Fixed**: confirmed as F2; now a plain `def`, run in the threadpool |
| R-12 | `start.sh` hard-codes the ports and `python`/`uvicorn` on `PATH`. CI used `sleep 20` before its smoke test. | L | **Fixed**: environment-driven ports; CI now polls health |
| R-13 | A file with more cells per row than header columns: pandas drops the extra cells. | L | **Fixed**: the user now gets a warning. Detected without `warnings.catch_warnings`, which is process-wide and not safe in the threadpool |

## Review checklist used

- Each IP: are the format, its errors and its timeouts written down? Is there a test on both sides?
- Each value crossing an IP: can it be null, NaN, huge, or a different type? Who validates it?
- Each piece of state (session, `RESULT_STORE`, model files): who creates it, who deletes it, and what happens after a restart?
- Each process: how is it started and configured, what happens when it is killed, and does it run safely when deployed?
