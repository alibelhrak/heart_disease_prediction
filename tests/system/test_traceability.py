"""
Week 11 — traceability (test basis ↔ tests). No running system needed.
Every requirement is checked by at least one system test, every ID a test
mentions exists, and every user-story AC has a scenario.
"""
import re
from pathlib import Path

from tools import traceability as T


def test_every_requirement_is_tested():
    table = T.matrix()
    untested = [r for r in T.requirements() if not table.get(r)]
    assert not untested, f"requirements with no test: {untested}"


def test_every_requirement_has_a_system_test():
    table = T.matrix()
    missing = [r for r in T.requirements() if not any("::" in t for t in table.get(r, []))]
    assert not missing, missing


def test_tests_name_only_existing_requirements():
    dangling = T.referenced_ids() - set(T.requirements())
    assert not dangling, f"tests refer to undefined requirements: {dangling}"


def test_every_acceptance_criterion_has_a_scenario():
    acs = set(T.ac_to_requirements())
    features = (T.ROOT / "tests" / "acceptance" / "features").glob("*.feature")
    covered = {ac for f in features for ac in T.AC.findall(f.read_text())}
    assert acs <= covered, acs - covered
