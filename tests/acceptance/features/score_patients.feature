Feature: Score a file of patients (US-1)
  As a clinician
  I want to upload a CSV of my patients and see each one's risk of heart disease
  So that I can decide whom to refer first

  Background:
    Given the heart disease service is running

  Scenario: Every patient in the file is scored (AC-1.1, AC-1.2)
    Given a CSV file with 5 patients
    When I upload it choosing the "champion" model
    Then I see the results page for 5 patients
    And every patient has a risk level that matches the documented cut-offs

  Scenario Outline: The clinician chooses the model (AC-1.3)
    Given a CSV file with 3 patients
    When I upload it choosing the "<model>" model
    Then I see the results page for 3 patients
    And every patient was scored by "<model>"

    Examples:
      | model              |
      | LogisticRegression |
      | RandomForest       |
      | XGBoost            |
