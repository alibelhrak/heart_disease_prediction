Feature: Problems in the file do not stop the rest (US-2)
  As a clinician
  I want rows with mistakes pointed out while the rest are still scored
  So that one typo does not cost me the whole file

  Background:
    Given the heart disease service is running

  Scenario: A row with an impossible age is listed, the others are scored (AC-2.1)
    Given a CSV file with 4 patients
    And patient 2 has "age" set to "450"
    When I upload it choosing the "champion" model
    Then I see the results page for 3 patients
    And I see the message "Row 2: age: 450 is outside the allowed range"

  Scenario Outline: Blank cells are filled in, not rejected (AC-2.2)
    Given a CSV file with 3 patients
    And patient 1 has a blank "<column>"
    When I upload it choosing the "champion" model
    Then I see the results page for 3 patients

    Examples:
      | column   |
      | chol     |
      | trestbps |
      | thal     |
      | fbs      |

  Scenario: A file that is not a CSV is refused (AC-2.3)
    Given a file called "notes.txt"
    When I upload it choosing the "champion" model
    Then I am on the upload page with the message "Only CSV files are accepted."
