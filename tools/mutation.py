"""
Mutation testing: how good are the tests at catching bugs?

Each mutant is a copy of the code with ONE small, deliberate bug — the kind
a programmer makes (>= written as >, `and` as `or`, an off-by-one constant,
a forgotten `not`, a missing return value). The test suite runs against each
mutant: if some test fails the mutant is KILLED; if every test still passes
it SURVIVED, which means no test checks that piece of behaviour.

    mutation score = killed / (killed + survived)

The mutants are made in throwaway copies of the project (never in the
working tree), several at a time.

Operators
  ROR  relational operator     <  <=  >  >=  ==  !=  in  not in  is  is not
  LCR  logical connector       and ↔ or
  AOR  arithmetic operator     + ↔ -    * ↔ /
  UOI  unary operator removed  not x → x
  NEG  condition negated       if c → if not c
  CRP  constant replaced       n → n+1 (int), x → x+0.01 (float), True ↔ False
  RVR  return value replaced   return x → return None

Usage
  python tools/mutation.py                                     # default targets and suite
  python tools/mutation.py --target api/validation.py:check_number,check_bool
  python tools/mutation.py --suite "tests/unit/test_basis_paths.py"   # any pytest selection,
                                                               # e.g. an AI-generated suite
  python tools/mutation.py --min-score 80                      # exit 1 below 80 %
"""
import argparse
import ast
import copy
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = [
    "api/validation.py:check_number,check_bool,check_row,validate_frame",
    "src/features.py:canonical_category,age_group,hr_age_ratio",
    "api/main.py:risk_label,safe_float,row_identifier,echo",
    "frontend/app.py:store_result,backend_error",
]
DEFAULT_SUITE = ("tests/unit tests/integration/test_csv_validation.py "
                 "tests/functional/test_risk_bva.py tests/functional/test_categorical_ep.py")
# Equivalent mutants: no input can tell them apart from the original, so no
# test can kill them. Each was checked by hand; they are reported but left
# out of the score. Key: (file, function, operator, description, occurrence).
EQUIVALENT = {
    ("src/features.py", "canonical_category", "LCR", "or → and", 1):
        "None and NaN then fall through to the loop, which finds no category "
        "named 'none'/'nan' and returns None — the same result",
    ("src/features.py", "hr_age_ratio", "ROR", "> → >=", 2):
        "inner np.where(age > 0, age, 1.0): for age == 0 the outer np.where "
        "discards the quotient anyway",
    ("src/features.py", "hr_age_ratio", "CRP", "1.0 → 1.01", 1):
        "the fallback divisor is only used where the outer np.where returns 0.0",
}
COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "mlruns", "models", "processed",
                                     "*.pdf", "*.gif", ".dvc", "htmlcov", ".pytest_cache")

SWAP = {ast.Lt: [ast.LtE, ast.GtE], ast.LtE: [ast.Lt, ast.Gt], ast.Gt: [ast.GtE, ast.LtE],
        ast.GtE: [ast.Gt, ast.Lt], ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq],
        ast.In: [ast.NotIn], ast.NotIn: [ast.In], ast.Is: [ast.IsNot], ast.IsNot: [ast.Is],
        ast.And: [ast.Or], ast.Or: [ast.And], ast.Add: [ast.Sub], ast.Sub: [ast.Add],
        ast.Mult: [ast.Div], ast.Div: [ast.Mult]}
SYMBOL = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
          ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not", ast.And: "and",
          ast.Or: "or", ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


@dataclass
class Mutant:
    file: str
    function: str
    line: int
    operator: str
    description: str
    source: str = ""
    outcome: str = ""            # killed / survived / timeout / equivalent
    occurrence: int = 1          # n-th mutant with this description in the function
    seconds: float = 0.0


def mutation_points(func: ast.FunctionDef):
    """Yield (node, field-path, replacement, operator, description) for one function."""
    for node in ast.walk(func):
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                for new in SWAP.get(type(op), []):
                    yield node, ("ops", i), new(), "ROR", f"{SYMBOL[type(op)]} → {SYMBOL[new]}"
        elif isinstance(node, ast.BoolOp):
            for new in SWAP[type(node.op)]:
                yield node, ("op", None), new(), "LCR", f"{SYMBOL[type(node.op)]} → {SYMBOL[new]}"
        elif isinstance(node, ast.BinOp) and type(node.op) in SWAP:
            for new in SWAP[type(node.op)]:
                yield node, ("op", None), new(), "AOR", f"{SYMBOL[type(node.op)]} → {SYMBOL[new]}"
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            yield node, ("unwrap", None), None, "UOI", "not x → x"
        elif isinstance(node, (ast.If, ast.While)):
            yield node, ("negate", None), None, "NEG", f"{type(node).__name__.lower()} c → not c"
        elif isinstance(node, ast.Constant) and not isinstance(node.value, str):
            v = node.value
            if isinstance(v, bool):
                yield node, ("value", None), not v, "CRP", f"{v} → {not v}"
            elif isinstance(v, int):
                yield node, ("value", None), v + 1, "CRP", f"{v} → {v + 1}"
            elif isinstance(v, float):
                yield node, ("value", None), round(v + 0.01, 6), "CRP", f"{v} → {v + 0.01:g}"
        elif isinstance(node, ast.Return) and node.value is not None and \
                not (isinstance(node.value, ast.Constant) and node.value.value is None):
            yield node, ("return_none", None), None, "RVR", "return x → return None"


class Apply(ast.NodeTransformer):
    """Apply the k-th mutation point of the target function (on a deep copy)."""

    def __init__(self, target_node, field, replacement):
        self.target, self.field, self.replacement = target_node, field, replacement

    def visit(self, node):
        if node is self.target:
            kind, index = self.field
            if kind == "ops":
                node.ops[index] = self.replacement
            elif kind == "op":
                node.op = self.replacement
            elif kind == "value":
                node.value = self.replacement
            elif kind == "unwrap":
                return node.operand
            elif kind == "negate":
                node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
            elif kind == "return_none":
                node.value = ast.Constant(value=None)
            return node
        return self.generic_visit(node)


def make_mutants(targets) -> list:
    mutants = []
    for spec in targets:
        path, _, names = spec.partition(":")
        wanted = set(filter(None, names.split(",")))
        tree = ast.parse((ROOT / path).read_text())
        for func in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                     and (not wanted or n.name in wanted)]:
            if func.name in wanted:
                wanted.discard(func.name)
            seen = {}
            for k, (node, field, new, op, desc) in enumerate(mutation_points(func)):
                seen[(op, desc)] = seen.get((op, desc), 0) + 1
                mutated = copy.deepcopy(tree)
                # find the same node in the copy: same position in a fresh walk
                twin = [n for n in ast.walk(mutated)][[n for n in ast.walk(tree)].index(node)]
                Apply(twin, field, new).visit(mutated)
                ast.fix_missing_locations(mutated)
                mutants.append(Mutant(path, func.name, node.lineno, op, desc, ast.unparse(mutated),
                                      occurrence=seen[(op, desc)]))
        if wanted:
            sys.exit(f"{path}: no function named {sorted(wanted)}")
    return mutants


def run_suite(workdir: Path, suite: str, timeout: float) -> str:
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
           "-p", "no:randomly", *suite.split()]
    try:
        result = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    if result.returncode == 0:
        return "survived"
    if result.returncode in (1,):         # tests failed
        return "killed"
    return "error"                        # collection error, crash: also detected


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", action="append", help="file.py[:func1,func2] (repeatable)")
    ap.add_argument("--suite", default=DEFAULT_SUITE, help="pytest arguments selecting the tests")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--min-score", type=float, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N mutants (smoke run)")
    args = ap.parse_args(argv)

    mutants = make_mutants(args.target or DEFAULT_TARGETS)
    if args.limit:
        mutants = mutants[:args.limit]
    equivalent = [m for m in mutants
                  if (m.file, m.function, m.operator, m.description, m.occurrence) in EQUIVALENT]
    mutants = [m for m in mutants if m not in equivalent]
    print(f"{len(mutants)} mutants, suite: {args.suite}, {args.workers} workers")

    with tempfile.TemporaryDirectory(prefix="mutation-") as tmp:
        copies = Queue()
        for i in range(args.workers):
            dest = Path(tmp) / f"w{i}"
            shutil.copytree(ROOT, dest, ignore=COPY_IGNORE)
            copies.put(dest)

        baseline = copies.get()
        started = time.perf_counter()
        if run_suite(baseline, args.suite, args.timeout) != "survived":
            print("The suite does not pass on the unmutated code; fix that first.")
            return 2
        print(f"baseline passes in {time.perf_counter() - started:.1f}s")
        copies.put(baseline)

        def run(m: Mutant):
            workdir = copies.get()
            target = workdir / m.file
            original = target.read_text()
            try:
                target.write_text(m.source)
                t = time.perf_counter()
                m.outcome = run_suite(workdir, args.suite, args.timeout)
                m.seconds = time.perf_counter() - t
            finally:
                target.write_text(original)
                copies.put(workdir)
            mark = {"killed": ".", "error": "E", "timeout": "T"}.get(m.outcome, "S")
            print(mark, end="", flush=True)
            return m

        with ThreadPoolExecutor(args.workers) as pool:
            done = list(pool.map(run, mutants))

    killed = [m for m in done if m.outcome in ("killed", "error", "timeout")]
    survived = [m for m in done if m.outcome == "survived"]
    score = 100 * len(killed) / len(done) if done else 100.0
    print(f"\n\nmutation score: {score:.1f}%  ({len(killed)} killed, {len(survived)} survived)")
    by_function = {}
    for m in done:
        k, n = by_function.get((m.file, m.function), (0, 0))
        by_function[(m.file, m.function)] = (k + (m in killed), n + 1)
    for (file, func), (k, n) in sorted(by_function.items()):
        print(f"  {100 * k / n:5.1f}%  {k:3d}/{n:<3d} {file}:{func}")
    for m in equivalent:
        reason = EQUIVALENT[(m.file, m.function, m.operator, m.description, m.occurrence)]
        print(f"  equivalent, not scored: {m.file}:{m.line} {m.function} {m.description} — {reason}")
    if survived:
        print("\nsurvivors (behaviour no test checks — or an equivalent mutant):")
        for m in survived:
            print(f"  {m.file}:{m.line}  {m.function}  {m.operator}  {m.description}")
    return 0 if score >= args.min_score else 1


if __name__ == "__main__":
    sys.exit(main())
