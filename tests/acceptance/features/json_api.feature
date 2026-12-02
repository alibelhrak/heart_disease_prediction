Feature: Score one patient from another program (US-4)
  As an integrator
  I want to send one patient as JSON and get the prediction back
  So that our record system can show the risk inline

  Background:
    Given the heart disease service is running

  Scenario: A valid patient is scored (AC-4.1)
    When my program sends the patient {"age": 63, "sex": "Male", "cp": "asymptomatic", "chol": 290}
    Then it receives status 200
    And the answer has a prediction, a probability and a matching risk level

  Scenario Outline: An invalid patient is refused with a reason (AC-4.2)
    When my program sends the patient <patient>
    Then it receives status 422
    And the reason names the field "<field>"

    Examples:
      | patient                                                | field |
      | {"age": 450, "sex": "Male", "cp": "asymptomatic"}      | age   |
      | {"age": 50, "sex": "Mael", "cp": "asymptomatic"}       | sex   |
      | {"age": 50, "cp": "asymptomatic"}                      | sex   |
      | {"age": 50, "sex": "Male", "cp": "typical angina", "ca": 9} | ca |
