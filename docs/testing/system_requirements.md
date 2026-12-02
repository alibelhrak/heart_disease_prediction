# System requirements

Test basis for the system tests in `tests/system/` (Week 11). Every system
test names the requirement(s) it checks in its docstring; the traceability
matrix is in [system_test_plan.md](system_test_plan.md).

The requirements describe the system the way its users, operators and other
programs meet it — the web UI, the two HTTP APIs, start-up — not its classes
or files.

## Functional

| ID | Requirement |
|---|---|
| SYS-1 | A clinician can upload a CSV of patients (UCI schema) in the web UI, choose LogisticRegression, RandomForest, XGBoost or the champion, and see every patient's prediction, probability of disease and risk level. |
| SYS-2 | Risk level: **High** if P(disease) ≥ 0.70, **Medium** if 0.40 ≤ P < 0.70, **Low** otherwise. |
| SYS-3 | A row with an invalid value is not scored; the results page lists each skipped row with its reason. Blank cells are allowed and imputed. A missing expected column produces a warning; the other columns are still used. |
| SYS-4 | A file that is not a `.csv`, a CSV with none of the expected columns, and an unknown model are refused with a message on the upload page; no results are stored. |
| SYS-5 | The clinician can download the results as a CSV containing the same patients, probabilities and risk levels as the page. |
| SYS-6 | Other programs can score one patient with `POST /predict` (JSON) and a file with `POST /predict/csv`; invalid input gets a 4xx response that says why. |
| SYS-7 | Whatever a request contains, neither service answers with a 5xx, a stack trace or a debugger page: the web app answers with a page, the API with JSON. |
| SYS-8 | Each user sees only their own results. |
| SYS-9 | The same file and model give the same predictions, also after the API is restarted. |

## Non-functional

| ID | Characteristic (ISO/IEC 25010) | Requirement |
|---|---|---|
| NFR-1 | Performance efficiency | 10 users uploading a 50-patient file at the same moment each get their results page within **5 s**. |
| NFR-2 | Performance efficiency | A 920-patient file (the size of the project's dataset) is scored within **10 s**. |
| NFR-3 | Reliability / operability | The API's `GET /` and the web app's `GET /health` answer 200 within **1 s** — also while a large file is being scored, and while the API is down (the web health check then reports `"fastapi": "unreachable"`). |
| NFR-4 | Reliability (recoverability) | While the API is down, the user gets a clear message on the upload page. When the API is back, uploads work again **without restarting the web app**. |
| NFR-5 | Security | Uploads larger than `MAX_UPLOAD_MB` (default **10 MB**) are refused with HTTP 413 and a message on the upload page. |
| NFR-6 | Security | Debug mode is off unless `FLASK_DEBUG=1` is set explicitly; the Werkzeug debugger and its `/console` are never reachable in a deployment. |
| NFR-7 | Operability | If model artifacts are missing, the API refuses to start (non-zero exit) and its log names the missing file. |

## Where the thresholds came from

NFR-1, NFR-2 and NFR-5 are **proposed** values, set by the team from the
project's dataset size (920 rows, about 80 kB) with wide headroom. They were
not given by a stakeholder and should be confirmed with whoever plays the
product owner. NFR-5 and NFR-6 did not exist before system testing: they were
added because of findings F3 and F4 (see the test plan), which is the
reading's point that system testing finds missing requirements, not only
defects.
