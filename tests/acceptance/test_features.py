"""Week 11.2 — acceptance tests: every scenario in features/*.feature.
Step definitions are in conftest.py; the stories are in
docs/testing/user_stories.md."""
from pytest_bdd import scenarios

scenarios("features")
