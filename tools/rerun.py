"""
Run pytest; rerun only the tests that failed; tell flaky from broken.

    python tools/rerun.py [--reruns 2] [--junit reports/junit.xml] [--fail-on-flaky] -- <pytest args>

  * every test passes the first time          → exit 0
  * a failed test passes when rerun           → FLAKY: reported (and listed in
                                                 the GitHub job summary), exit 0
                                                 unless --fail-on-flaky
  * a test fails on every attempt             → FAILED, exit 1

A flaky test is a defect in the test (or a race in the code) — it must be
fixed, not silently retried. That is why the reruns are reported by name
instead of hidden inside a "passed".
"""
import argparse
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def failed_tests(junit: Path) -> list:
    """Node ids of failed/errored tests in a JUnit XML report."""
    failed = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            path = case.get("file") or case.get("classname", "").replace(".", "/") + ".py"
            failed.append(nodeid(case.get("classname", ""), case.get("name", ""), path))
    return failed


def nodeid(classname: str, name: str, file_hint: str) -> str:
    """Rebuild a pytest node id from JUnit's classname (dotted) and name."""
    parts = classname.split(".")
    # longest prefix of the dotted classname that is a .py file is the module
    for cut in range(len(parts), 0, -1):
        candidate = Path(*parts[:cut]).with_suffix(".py")
        if candidate.exists():
            return "::".join([str(candidate), *parts[cut:], name])
    return f"{file_hint}::{name}"


def rerun_options(pytest_args: list) -> list:
    """The original arguments without test paths (the failed node ids replace
    them) and without xdist's -n (a handful of tests run serially)."""
    kept, skip_next = [], False
    for arg in pytest_args:
        if skip_next:
            skip_next = False
        elif arg in ("-n", "--numprocesses"):
            skip_next = True
        elif arg.startswith("--numprocesses=") or (arg.startswith("-n") and not arg.startswith("--")):
            pass
        elif not arg.startswith("-") and Path(arg.split("::")[0]).exists():
            pass
        else:
            kept.append(arg)
    return kept


def run(pytest_args: list, junit: Path) -> int:
    junit.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pytest", *pytest_args, f"--junitxml={junit}"]
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def summary(lines: list):
    print("\n".join(lines))
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reruns", type=int, default=2)
    ap.add_argument("--junit", type=Path, default=Path("reports/junit.xml"))
    ap.add_argument("--fail-on-flaky", action="store_true")
    ap.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    pytest_args = [a for a in args.pytest_args if a != "--"]

    code = run(pytest_args, args.junit)
    if code == 0:
        return 0
    if code not in (1,) or not args.junit.exists():      # usage/collection error: no rerun
        return code

    failing = failed_tests(args.junit)
    first_failures = list(failing)
    for attempt in range(1, args.reruns + 1):
        if not failing:
            break
        print(f"\nrerun {attempt}/{args.reruns}: {len(failing)} test(s)")
        rerun_junit = args.junit.with_name(f"{args.junit.stem}-rerun{attempt}.xml")
        run([*rerun_options(pytest_args), *failing], rerun_junit)
        failing = failed_tests(rerun_junit) if rerun_junit.exists() else failing

    flaky = [t for t in first_failures if t not in failing]
    lines = []
    if flaky:
        lines += ["### Flaky tests (failed, then passed on rerun)", *[f"- `{t}`" for t in flaky]]
    if failing:
        lines += ["### Failed on every attempt", *[f"- `{t}`" for t in failing]]
    summary(lines)
    if failing:
        return 1
    return 1 if (flaky and args.fail_on_flaky) else 0


if __name__ == "__main__":
    sys.exit(main())
