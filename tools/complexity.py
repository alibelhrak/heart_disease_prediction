"""
McCabe cyclomatic complexity, counted from the AST.

    V(G) = 1 + number of decisions

Counted as one decision each: if / elif, for, while, except handler, the
conditional expression (a if c else b), every `and` / `or` operand after the
first, and every `for` / `if` inside a comprehension. (This is the counting
radon uses; it equals E − N + 2 on the control-flow graph drawn with one
node per simple condition.)

Usage:  python tools/complexity.py api/validation.py src/features.py ...
        prints every function, highest complexity first.
"""
import ast
import sys
from pathlib import Path


def complexity(node: ast.AST) -> int:
    decisions = 0
    for sub in ast.walk(node):
        if isinstance(sub, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp,
                            ast.ExceptHandler)):
            decisions += 1
        elif isinstance(sub, ast.BoolOp):
            decisions += len(sub.values) - 1
        elif isinstance(sub, ast.comprehension):
            decisions += 1 + len(sub.ifs)
        elif isinstance(sub, ast.match_case):
            decisions += 1
    return 1 + decisions


def functions(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node.lineno, complexity(node)


def of(func) -> int:
    """Complexity of a live function object (used by the tests)."""
    import inspect
    import textwrap
    return complexity(ast.parse(textwrap.dedent(inspect.getsource(func))).body[0])


if __name__ == "__main__":
    rows = [(cc, f"{p}:{line}", name) for p in map(Path, sys.argv[1:])
            for name, line, cc in functions(p)]
    for cc, where, name in sorted(rows, reverse=True):
        print(f"{cc:3d}  {name:28s} {where}")
