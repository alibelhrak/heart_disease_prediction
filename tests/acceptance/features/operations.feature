Feature: Run the service in production (US-5, operational acceptance)
  As an operator
  I want the service to report its health, survive a backend restart and refuse to run unsafely
  So that I can run it in production

  Scenario: Health covers both services (AC-5.1)
    Given the heart disease service is running
    When I check the web health endpoint
    Then it reports flask "ok" and fastapi "ok"

  Scenario: A backend outage is visible and recoverable (AC-5.2)
    Given a fresh deployment of the service
    When the API process stops
    Then the web health endpoint reports fastapi "unreachable"
    And an upload shows "Cannot reach FastAPI backend"
    When the API process is started again
    Then an upload shows the results page

  Scenario: The debugger console is not exposed (AC-5.3)
    Given the heart disease service is running
    Then the page "/console" does not exist

  Scenario: Without model files the API refuses to start (AC-5.4)
    Given a deployment with no model files
    When the API process is started
    Then it exits with an error that names "champion_info.json"
