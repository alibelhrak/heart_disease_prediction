"""
Requirement traceability: which tests check which requirement.

Requirement IDs (SYS-n, NFR-n) are defined in docs/testing/system_requirements.md.
A test traces to a requirement by naming its ID in its docstring (system
tests) or in the feature/scenario text via the user story's AC (acceptance
tests; docs/testing/user_stories.md maps each AC to a requirement).

    python tools/traceability.py            # print the matrix as markdown
"""
import ast
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ_DOC = ROOT / "docs" / "testing" / "system_requirements.md"
STORIES = ROOT / "docs" / "testing" / "user_stories.md"
ID = re.compile(r"\b((?:SYS|NFR)-\d+)\b")
AC = re.compile(r"\b(AC-\d+\.\d+)\b")


def requirements() -> list:
    """IDs defined in the requirements table (first cell of a row)."""
    return re.findall(r"^\| ((?:SYS|NFR)-\d+) \|", REQ_DOC.read_text(), flags=re.M)


def ac_to_requirements() -> dict:
    mapping = {}
    for line in STORIES.read_text().splitlines():
        ac = re.match(r"\| (AC-\d+\.\d+) \|", line)
        if ac:
            mapping[ac.group(1)] = ID.findall(line)
    return mapping


def system_tests():
    """(test id, ids named in its docstring) for tests/system/*.py."""
    for path in sorted((ROOT / "tests" / "system").glob("test_*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                yield f"{path.stem}::{node.name}", set(ID.findall(ast.get_docstring(node) or ""))


def acceptance_scenarios(ac_map):
    for path in sorted((ROOT / "tests" / "acceptance" / "features").glob("*.feature")):
        for line in path.read_text().splitlines():
            if line.strip().startswith(("Scenario:", "Scenario Outline:")):
                ids = {r for ac in AC.findall(line) for r in ac_map.get(ac, [])}
                yield f"{path.name}: {line.split(':', 1)[1].strip()}", ids


def matrix() -> dict:
    table = defaultdict(list)
    ac_map = ac_to_requirements()
    for test, ids in [*system_tests(), *acceptance_scenarios(ac_map)]:
        for req in ids:
            table[req].append(test)
    return table


def referenced_ids() -> set:
    found = set()
    for path in [*(ROOT / "tests").rglob("*.py"), *(ROOT / "tests").rglob("*.feature")]:
        found |= set(ID.findall(path.read_text()))
    return found


if __name__ == "__main__":
    table = matrix()
    print("| Requirement | System tests | Acceptance scenarios |")
    print("|---|---|---|")
    for req in requirements():
        tests = table.get(req, [])
        sys_tests = sorted({t.split("::")[1] for t in tests if "::" in t})
        acc = sorted({t for t in tests if "::" not in t})
        print(f"| {req} | {', '.join(f'`{t}`' for t in sys_tests) or '—'} | "
              f"{len(acc)} scenario(s) |")
