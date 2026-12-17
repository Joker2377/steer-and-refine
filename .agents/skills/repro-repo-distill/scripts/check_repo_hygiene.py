from __future__ import annotations

import argparse
import ast
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path


def _is_excluded(path: Path, repo: Path, excludes: set[str]) -> bool:
    rel_parts = path.relative_to(repo).parts
    return any(part in excludes for part in rel_parts)


def _check_comments_and_docstrings(py_files: list[Path], repo: Path) -> list[str]:
    issues: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(repo)
        with py_file.open("rb") as f:
            for tok in tokenize.tokenize(f.readline):
                if tok.type == tokenize.COMMENT:
                    issues.append(f"{rel}:{tok.start[0]} contains comment")
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node) is not None:
                    issues.append(f"{rel} contains docstring in {type(node).__name__}")
    return issues


def _check_pyproject(repo: Path) -> list[str]:
    pp = repo / "pyproject.toml"
    if not pp.is_file():
        return ["Missing pyproject.toml"]
    try:
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid pyproject.toml: {exc}"]
    if "project" not in data or "dependencies" not in data["project"]:
        return ["pyproject.toml missing [project].dependencies"]
    return []


def _check_cli_help(repo: Path) -> list[str]:
    issues: list[str] = []
    for script in sorted(repo.glob("*.py")):
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            issues.append(f"{script.name} --help exited {proc.returncode}: {proc.stderr.strip()}")
    return issues


def _check_caches(repo: Path) -> list[str]:
    caches = list(repo.rglob("__pycache__"))
    return [f"Leftover cache directory: {c.relative_to(repo)}" for c in caches]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--exclude", nargs="*", default=[".agents"])
    parser.add_argument("--no-comments", action="store_true")
    parser.add_argument("--skip-cli-help", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    excludes = set(args.exclude) | {".git", ".venv", "__pycache__"}
    py_files = [
        p for p in sorted(repo.rglob("*.py")) if not _is_excluded(p, repo, excludes)
    ]

    issues: list[str] = []
    if not (repo / "README.md").is_file():
        issues.append("Missing README.md")
    issues.extend(_check_pyproject(repo))
    issues.extend(_check_caches(repo))
    if args.no_comments:
        issues.extend(_check_comments_and_docstrings(py_files, repo))
    if not args.skip_cli_help:
        issues.extend(_check_cli_help(repo))

    if issues:
        for item in issues:
            print(f"[FAIL] {item}")
        return 1

    print(f"[PASS] {repo.name}: {len(py_files)} Python files checked, 0 issues")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
