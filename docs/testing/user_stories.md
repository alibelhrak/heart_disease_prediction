# User stories and acceptance criteria (W11.2)

Acceptance tests check that the system does what its **users** need, in the
users' own words. Each story below has acceptance criteria (AC), concrete
examples, and the questions raised in a "three amigos" session (product owner,
developer, tester) about it. The examples are the Gherkin scenarios in
[tests/acceptance/features/](../../tests/acceptance/features/), which run
against the real, running system (the same harness as the system tests).

Users:

- **Clinician**: uploads a file of patients, reads the risk of each one, downloads the results.
- **Integrator**: another program that scores one patient at a time through the JSON API.
- **Operator**: deploys and monitors the service.

Questions marked **to confirm** have no answer yet. The tests encode the
current behaviour so that any change to it is a deliberate one.

---

## US-1: Score a file of patients
> As a **clinician**, I want to upload a CSV of my patients and see each
> one's risk of heart disease, so that I can decide whom to refer first.

| AC | Criterion | Requirement |
|----|-----------|-------------|
| AC-1.1 | Every valid patient in the file appears on the results page | SYS-1 |
| AC-1.2 | Each patient has a risk level: High (≥ 0.70), Medium (≥ 0.40) or Low | SYS-2 |
| AC-1.3 | The clinician can choose the model; the default is the champion | SYS-1 |

Feature file: `score_patients.feature`

Three amigos:
- *PO:* "Do clinicians understand 'probability 0.43'?" → The page shows the risk level and an interpretation sentence next to it. **To confirm** with users whether the number itself should be shown.
- *Tester:* "What if two models disagree?" → Only one model is used per upload, and the page names it (AC-1.3).
- *Dev:* "Are the 0.70 and 0.40 cut-offs clinical or arbitrary?" → **To confirm** with a clinician. They are in one place (`risk_label`) and covered by BVA tests.

## US-2: Problems in the file do not stop the rest
> As a **clinician**, I want rows with mistakes to be pointed out while the
> rest are still scored, so that one typo does not cost me the whole file.

| AC | Criterion | Requirement |
|----|-----------|-------------|
| AC-2.1 | A row with an impossible value is skipped and listed with its row number and reason | SYS-3 |
| AC-2.2 | Blank cells are filled in (imputed), not rejected | SYS-3 |
| AC-2.3 | A file that is not a CSV is refused on the upload page | SYS-4 |

Feature file: `bad_rows.feature`

Three amigos:
- *Tester:* "Row numbers start where?" → At 1 for the first patient, i.e. the header is not counted. This matches what a spreadsheet shows minus the header row. **To confirm** with users, since a spreadsheet shows the first patient as row 2.
- *PO:* "Should imputed values be marked?" → Not today. **To confirm**, and log it as a possible story US-6.

## US-3: Take the results away
> As a **clinician**, I want to download the results as a CSV, so that I can
> keep them with the patient records.

| AC | Criterion | Requirement |
|----|-----------|-------------|
| AC-3.1 | The download has one row per scored patient | SYS-5 |
| AC-3.2 | The downloaded risk levels are the ones shown on screen | SYS-5 |

Feature file: `export.feature`. The same story is also written as plain
pytest in `test_export_plain.py`, so the two styles can be compared.

## US-4: Score one patient from another program
> As an **integrator**, I want to send one patient as JSON and get the
> prediction back, so that our record system can show the risk inline.

| AC | Criterion | Requirement |
|----|-----------|-------------|
| AC-4.1 | A valid patient gets 200 with a prediction, probability and risk level | SYS-6 |
| AC-4.2 | An invalid patient gets 422 with a reason that names the field | SYS-6 |

Feature file: `json_api.feature`

## US-5: Run the service (operational acceptance)
> As an **operator**, I want the service to report its health, survive a
> backend restart and refuse to run unsafely, so that I can run it in
> production.

| AC | Criterion | Requirement |
|----|-----------|-------------|
| AC-5.1 | The web health endpoint reports both services | NFR-3 |
| AC-5.2 | While the API is down the user gets a clear message; once it is back, uploads work again without a restart | NFR-4 |
| AC-5.3 | The debugger console is not reachable | NFR-6 |
| AC-5.4 | Without model files the API refuses to start and says what is missing | NFR-7 |

Feature file: `operations.feature`

---

## Definition of done for a story
1. Every AC has at least one passing scenario.
2. The scenario runs against the running system (no mocks).
3. The "to confirm" questions are recorded, either answered or carried to the backlog.
