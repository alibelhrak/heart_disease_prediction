# Control-flow graphs, cyclomatic complexity and basis paths

Tests: [tests/unit/test_basis_paths.py](../../tests/unit/test_basis_paths.py).
Tool: [tools/complexity.py](../../tools/complexity.py) computes V(G) from the code. The tests
check that its result equals the numbers on this page, so this page cannot
silently drift away from the code.

## Method

1. Draw the control-flow graph (CFG) with one node per simple condition. A
   compound condition `a and b` becomes two decision nodes.
2. Compute the cyclomatic complexity three ways. They must agree:
   - V(G) = E − N + 2 (edges, nodes)
   - V(G) = number of decisions + 1
   - V(G) = number of regions in the planar graph
3. Choose a **basis set**: V(G) linearly independent paths. Start with a
   baseline path, then build each further path by flipping exactly one
   decision of a path already chosen.
4. Write one test per path. If a path cannot be executed, record it as
   **infeasible** with the reason, so the count still adds up.

## 1. `check_number(col, val)`: api/validation.py, V(G) = 7

```
          (1) x = float(val)
           |  \ ValueError/TypeError
           |   (2) return "not a number" ─────────────────────┐
          (3) isfinite(x)?                                     │
           | \ no                                              │
           |  (4) return "not a finite number" ───────────────┤
          (5) col in INTEGER_COLS?                             │
           | yes \                                             │
           |     (6) x != int(x)?                              │
           |      | yes \                                      │
           | no   |  no  (7) return "not a whole number" ─────┤
          (8) col in NUMERIC_RANGES?  ◄──┘                     │
           | yes \ no                                          │
          (9) lo <= x <= hi?  \                                │
           | no \  yes          \                              │
          (10) return "outside"  (11) return None ────────────┤
              └──────────────────────────────────────────► (12) exit
```

- N = 12 nodes, E = 17 edges, so V(G) = 17 − 12 + 2 = **7**.
- Decisions: (1) except, (3), (5), (6), (8), (9) = 6, plus 1 = **7**.

| Path | Flips | Input | Expected |
|---|---|---|---|
| N1 baseline | none: 1→3→5→8→9→11 | `age="50"` | None |
| N2 | (1) raises | `age="abc"` | not a number |
| N3 | (3) not finite | `age="inf"` | not a finite number |
| N4 | (5) int column, (6) whole | `ca="2"` | None |
| N5 | (6) not whole | `ca="1.5"` | not a whole number |
| N6 | (8) no range | `id="1e12"` | None |
| N7 | (9) out of range | `age="450"` | outside the allowed range |

## 2. `check_bool(col, val)`: api/validation.py, V(G) = 4

Decisions: ternary `isinstance(val, str)`, `except TypeError`, `if not known`.

| Path | Flips | Input | Expected |
|---|---|---|---|
| K1 baseline | not str, hashable, known | `True` | None |
| K2 | str (stripped) | `" true "` | None |
| K3 | unhashable, so the except branch runs | `[1]` | not true/false |
| K4 | unknown | `"maybe"` | not true/false |

## 3. `check_row(row)`: api/validation.py, V(G) = 5

Decisions: `for`, `col in row`, `and not _blank(val)`, `if msg`.

| Path | Flips | Input | Expected |
|---|---|---|---|
| R1 baseline | column absent | `{}` | `[]` |
| R2 | present but blank | `{"age": " "}` | `[]` |
| R3 | present and valid | `{"age": 50}` | `[]` |
| R4 | present and invalid | `{"age": 450}` | one message |
| R5 | loop runs zero times | **infeasible** | `CHECKS` is a non-empty module constant |

R5 is a typical infeasible path. The graph has an edge for "the loop body
never runs", but no input can take it.

## 4. `canonical_category(col, val)`: src/features.py, V(G) = 6

Decisions: `val is None`, `or isinstance(val, float)`, `and isnan`, `for`, `if v.casefold() == key`.

| Path | Flips | Input | Expected |
|---|---|---|---|
| C1 baseline | matches on the 1st category | `"Male"` | `"Male"` |
| C2 | None | `None` | None |
| C3 | float and NaN | `nan` | None |
| C4 | float, not NaN, so it loops with no match | `1.5` | None |
| C5 | no match, then a match | `" female "` | `"Female"` |
| C6 | str, loop ends with no match | `"Mael"` | None |

## 5. `store_result(entry)`: frontend/app.py, V(G) = 3

Decisions: `if old_id is not None`, `while len(...) > MAX`.

| Path | Flips | Situation | Expected |
|---|---|---|---|
| S1 baseline | no old id, under the limit | new session | stored, nothing evicted |
| S2 | old id present | second upload | old entry replaced |
| S3 | over the limit | store full | oldest evicted |

## Complexity of the whole code base

Command: `python tools/complexity.py api/*.py src/*.py frontend/app.py`

| V(G) | Function | Risk (McCabe) | Action |
|---|---|---|---|
| 13 | `validate_frame` (api/validation.py) | > 10: complex | Review finding R-3: split the file-level checks from the row loop |
| 12 | `predict_csv` (api/main.py) | > 10: complex | R-3: move response building into a function. The F6 bug lived here |
| 8 | `impute` (src/preprocess.py), `predict` (frontend/app.py) | moderate | covered by the W5 branch tests |
| ≤ 7 | everything else | simple | |

The two functions above 10 are where this course's tests found the most
defects: F1, F2 and F6 were all in `predict_csv`. That fits the usual rule
that complexity predicts where faults are.
