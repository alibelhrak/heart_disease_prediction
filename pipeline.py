"""
The test pipeline: every stage, cheapest first, stopping at the first failure.

  stage        what                                                 cost
  -----------  ---------------------------------------------------  ------
  guard        every test belongs to a level (no test escapes CI)    < 1 s
  static       pylint --errors-only on all code                      ~ 5 s
  unit         pytest -m unit                                        ~ 5 s
  dataflow     pytest -m dataflow                                    ~ 5 s
  functional   pytest -m functional                                  ~ 25 s
  integration  pytest -m integration, then the coverage gate         ~ 40 s
  contract     pytest -m contract (consumer + provider)              ~ 10 s
  system       pytest -m system   (real processes; flaky reruns)     ~ 30 s
  acceptance   pytest -m acceptance (Gherkin; flaky reruns)          ~ 15 s

A cheap stage that fails stops the expensive ones from running: a typo found
by pylint never waits for the system tests. Coverage is collected across the
in-process stages and gated after integration. Each stage writes a JUnit
report to reports/junit-<stage>.xml.

    python pipeline.py                         # all stages
    python pipeline.py --until contract        # up to and including contract
    python pipeline.py --only system,acceptance
    python pipeline.py --parallel              # pytest-xdist for in-process stages
    python pipeline.py --sabotage unit         # prove a stage catches a failure
                                               # (in a throwaway copy of the repo)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEVELS = ["unit", "dataflow", "functional", "integration", "contract", "system", "acceptance"]
STAGES = ["guard", "static"] + LEVELS
COVERAGE_GATE = 85
IN_PROCESS = {"unit", "dataflow", "functional", "integration"}
RERUN = {"system", "acceptance"}           # real processes and timing: may be flaky

# One deliberately broken thing per stage, for --sabotage
SABOTAGE = {
    "guard": ("tests/test_sabotage_no_level.py", "def test_outside_every_level():\n    pass\n"),
    "static": ("src/sabotage.py", "def f():\n    return undefined_name\n"),
    **{level: (f"tests/{level}/test_sabotage.py",
               "def test_deliberately_broken():\n    assert 1 + 1 == 3\n") for level in LEVELS},
}


def pytest_cmd(*args) -> list:
    return [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args]


def stage_commands(stage: str, root: Path, parallel: bool) -> list:
    reports = root / "reports"
    junit = f"--junitxml={reports}/junit-{stage}.xml"
    if stage == "guard":
        # Collect the tests that carry no level marker. There must be none.
        expr = " or ".join(LEVELS)
        return [[sys.executable, "-c",
                 "import subprocess, sys\n"
                 f"r = subprocess.run({pytest_cmd('--collect-only', '-q', '-m', f'not ({expr})')!r},"
                 " capture_output=True, text=True)\n"
                 "ids = [l for l in r.stdout.splitlines() if '::' in l]\n"
                 "print('\\n'.join(ids) or 'every test belongs to a level')\n"
                 "sys.exit(1 if ids or r.returncode not in (0, 5) else 0)"]]
    if stage == "static":
        return [[sys.executable, "-m", "pylint", "--errors-only", "--disable=import-error",
                 "src", "api", "frontend", "scripts", "tools", "pipeline.py"]]
    args = ["-m", stage, junit]
    if stage in IN_PROCESS:
        args += ["--cov", "--cov-branch", "--cov-report="]
        if stage != "unit":
            args.append("--cov-append")
        if parallel:
            args += ["-n", "auto"]
    if stage in RERUN:
        cmds = [[sys.executable, "tools/rerun.py", "--reruns", "2",
                 "--junit", f"{reports}/junit-{stage}.xml", "--", "-p", "no:cacheprovider", "-m", stage]]
    else:
        cmds = [pytest_cmd(*args)]
    if stage == "integration":
        cmds.append([sys.executable, "-m", "coverage", "report", f"--fail-under={COVERAGE_GATE}",
                     "--skip-covered", "--sort=cover"])
    return cmds


def run_stages(stages, root: Path, parallel: bool):
    """Run the stages in order. Returns the name of the stage that failed, or None."""
    (root / "reports").mkdir(exist_ok=True)
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    results = []
    failed = None
    for stage in stages:
        print(f"\n━━ {stage} " + "━" * (60 - len(stage)), flush=True)
        started = time.perf_counter()
        ok = all(subprocess.call(cmd, cwd=root, env=env) == 0
                 for cmd in stage_commands(stage, root, parallel))
        results.append((stage, ok, time.perf_counter() - started))
        if not ok:
            failed = stage
            break

    print("\n stage        result    time")
    for stage, ok, seconds in results:
        print(f" {stage:12s} {'pass' if ok else 'FAIL':8s} {seconds:6.1f}s")
    for stage in stages[len(results):]:
        print(f" {stage:12s} skipped  (an earlier stage failed)")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("| stage | result | time |\n|---|---|---|\n")
            f.writelines(f"| {s} | {'✅' if ok else '❌'} | {t:.1f}s |\n" for s, ok, t in results)
    return failed


def sabotage(stage: str, stages: list, parallel: bool) -> int:
    """Run the pipeline in a copy of the repo with one deliberate fault for
    `stage`. Passes if that stage — and no earlier one — fails."""
    with tempfile.TemporaryDirectory(prefix="sabotage-") as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "mlruns", "*.pdf", "*.gif", "htmlcov", "reports"))
        path, content = SABOTAGE[stage]
        (copy / path).write_text(content)
        failed = run_stages(stages[:stages.index(stage) + 1], copy, parallel)
    print(f"\nsabotage of '{stage}': " +
          ("caught by that stage" if failed == stage else f"NOT caught as expected (failed: {failed})"))
    return 0 if failed == stage else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated stages")
    ap.add_argument("--until", choices=STAGES)
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--sabotage", choices=STAGES)
    args = ap.parse_args(argv)

    stages = STAGES
    if args.until:
        stages = STAGES[:STAGES.index(args.until) + 1]
    if args.only:
        wanted = args.only.split(",")
        unknown = set(wanted) - set(STAGES)
        if unknown:
            ap.error(f"unknown stage(s): {sorted(unknown)}")
        stages = [s for s in STAGES if s in wanted]
    if args.sabotage:
        return sabotage(args.sabotage, STAGES, args.parallel)
    return 1 if run_stages(stages, ROOT, args.parallel) else 0


if __name__ == "__main__":
    sys.exit(main())
