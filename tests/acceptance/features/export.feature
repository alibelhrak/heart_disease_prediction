Feature: Take the results away (US-3)
  As a clinician
  I want to download the results as a CSV
  So that I can keep them with the patient records

  Scenario: The download matches the screen (AC-3.1, AC-3.2)
    Given the heart disease service is running
    And a CSV file with 4 patients
    And I have uploaded it choosing the "champion" model
    When I download the results
    Then the download has 4 patients
    And the downloaded risk levels are the ones on the results page
