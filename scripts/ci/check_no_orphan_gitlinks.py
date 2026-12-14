#!/usr/bin/env python3
"""CI gate: fail if git index contains uninitialized or orphaned submodule gitlinks (mode 160000)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_gitlinks(repo_root: Path = REPO_ROOT) -> list[tuple[str, str]]:
    """Return ``(sha, path)`` for every mode ``160000`` gitlink in the git index."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--stage"],
        capture_output=True,
        text=True,
        check=True,
    )
    hits: list[tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("160000 "):
            continue
        meta, _, path = line.partition("\t")
        parts = meta.split()
        sha = parts[1] if len(parts) > 1 else "unknown"
        hits.append((sha, path))
    return hits


def main() -> int:
    """Reject uninitialized or orphaned 160000 submodule gitlink entries."""
    gitlinks = find_gitlinks()
    if not gitlinks:
        print("OK: zero mode-160000 submodule gitlink entries present.")
        return 0

    gitmodules_path = REPO_ROOT / ".gitmodules"
    if not gitmodules_path.is_file():
        for sha, path in gitlinks:
            print(
                f"FAIL: orphan gitlink {path} ({sha}) with missing .gitmodules",
                file=sys.stderr,
            )
        return 1

    gitmodules_text = gitmodules_path.read_text(encoding="utf-8")
    errors: list[str] = []
    for sha, path in gitlinks:
        if f"path = {path}" not in gitmodules_text:
            errors.append(f"orphan gitlink {path} ({sha}) missing from .gitmodules")
            continue
        checkout = REPO_ROOT / path
        if not checkout.is_dir() or not any(checkout.iterdir()):
            errors.append(f"uninitialized submodule gitlink {path} ({sha}); empty dir blocks sdist/uv")

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print(f"OK: {len(gitlinks)} tracked submodule(s) declared and initialized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
