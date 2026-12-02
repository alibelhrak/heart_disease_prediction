"""
Basis path testing (McCabe structured testing).

For each function: V(G) is computed from the code (tools/complexity.py) and
must equal the number in docs/testing/cfg_analysis.md, where its control-flow
graph and decisions are drawn. Then one test per basis path: a set of V(G)
linearly independent paths through the graph, each one flipping one decision
of a baseline path. A path that cannot be executed is listed as INFEASIBLE,
with the reason, so the count still adds up.

If someone adds a branch, test_complexity_matches_the_analysis fails until
the analysis and the path list are updated.
"""
import math

import pytest

import frontend.app as fe
from api import validation as V
from src import features as F
from tools.complexity import of as complexity

NAN = float("nan")

# function -> (V(G), [(path id, decisions taken, input, expected output)])
BASIS = {
    V.check_number: (7, [
        ("N1 baseline", "parses, finite, not int col, ranged, in range", ("age", "50"), None),
        ("N2 flip parse", "float() raises", ("age", "abc"), "age: 'abc' is not a number"),
        ("N3 flip finite", "not finite", ("age", "inf"), "age: 'inf' is not a finite number"),
        ("N4 int col, whole", "int col and whole", ("ca", "2"), None),
        ("N5 flip whole", "int col and not whole", ("ca", "1.5"), "ca: 1.5 is not a whole number"),
        ("N6 flip ranged", "id: int col, whole, no range", ("id", "1e12"), None),
        ("N7 flip in range", "out of range", ("age", "450"),
         "age: 450 is outside the allowed range 1–120"),
    ]),
    V.check_bool: (4, [
        ("K1 baseline", "not str, hashable, known", ("fbs", True), None),
        ("K2 flip str", "str is stripped", ("fbs", " true "), None),
        ("K3 flip hashable", "unhashable → except", ("fbs", [1]), "fbs: '[1]' is not true/false"),
        ("K4 flip known", "hashable, unknown", ("fbs", "maybe"), "fbs: 'maybe' is not true/false"),
    ]),
    V.check_row: (5, [
        ("R1 baseline", "loop; col absent", ({},), []),
        ("R2 flip present", "present but blank", ({"age": " "},), []),
        ("R3 flip blank", "present, value ok", ({"age": 50},), []),
        ("R4 flip msg", "present, value bad", ({"age": 450},),
         ["age: 450 is outside the allowed range 1–120"]),
        ("R5 zero iterations", "INFEASIBLE: CHECKS is a non-empty module constant", None, None),
    ]),
    F.canonical_category: (6, [
        ("C1 baseline", "not None, not float, match on 1st", ("sex", "Male"), "Male"),
        ("C2 flip None", "val is None", ("sex", None), None),
        ("C3 flip float+nan", "float and NaN", ("sex", NAN), None),
        ("C4 flip nan", "float, not NaN → loop, no match", ("sex", 1.5), None),
        ("C5 flip 1st match", "no match, then match", ("sex", " female "), "Female"),
        ("C6 flip loop exit", "str, loop ends without match", ("sex", "Mael"), None),
    ]),
}


@pytest.mark.parametrize("func", list(BASIS) + [fe.store_result], ids=lambda f: f.__name__)
def test_complexity_matches_the_analysis(func):
    expected = BASIS[func][0] if func in BASIS else 3
    assert complexity(func) == expected


@pytest.mark.parametrize("func", list(BASIS), ids=lambda f: f.__name__)
def test_one_path_per_unit_of_complexity(func):
    cc, paths = BASIS[func]
    assert len(paths) == cc
    assert len({p[0] for p in paths}) == cc


PATHS = [pytest.param(func, args, expected, id=f"{func.__name__}:{pid}",
                      marks=[pytest.mark.skip(reason=why)] if args is None else [])
         for func, (_, paths) in BASIS.items()
         for pid, why, args, expected in paths]


@pytest.mark.parametrize("func, args, expected", PATHS)
def test_basis_path(func, args, expected):
    assert func(*args) == expected


# ── store_result (frontend/app.py), V(G) = 3: needs a request context ─────────
@pytest.fixture
def store(flask_app, monkeypatch):
    monkeypatch.setattr(flask_app, "MAX_STORED_RESULTS", 2)
    with flask_app.app.test_request_context():
        yield flask_app


def test_store_path_s1_baseline_new_session_no_eviction(store):
    """no old id; store under the limit → loop not entered"""
    rid = store.store_result({"n": 1})
    assert list(store.RESULT_STORE) == [rid]


def test_store_path_s2_flip_old_id_is_replaced(store):
    """old id present → popped before storing the new one"""
    first = store.store_result({"n": 1})
    second = store.store_result({"n": 2})
    assert list(store.RESULT_STORE) == [second] and first != second


def test_store_path_s3_flip_eviction_loop(store):
    """store over the limit → oldest evicted (loop body runs)"""
    store.RESULT_STORE.update({"a": {}, "b": {}})
    rid = store.store_result({"n": 3})
    assert list(store.RESULT_STORE) == ["b", rid]
