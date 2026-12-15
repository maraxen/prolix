#!/usr/bin/env python3
"""Deterministic, size-balanced pytest file sharding for CI VM matrices.

Partitions ``tests/**/test_*.py`` across ``--total-shards`` using greedy
Longest-Processing-Time-first (LPT) bin packing by file byte size with
deterministic POSIX-path tie-breaking, then invokes ``python -m pytest``
on the selected shard. Pure Python stdlib (no ``pyproject.toml`` changes).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def discover_test_files(tests_dir: Path, repo_root: Path | None = None) -> list[Path]:
    """Return all ``test_*.py`` files under ``tests_dir`` sorted by POSIX path."""
    if not tests_dir.is_dir():
        raise FileNotFoundError(f"Tests directory does not exist: {tests_dir}")
    anchor = repo_root if repo_root is not None else tests_dir.parent
    files = [
        p
        for p in tests_dir.rglob("test_*.py")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    files.sort(key=lambda p: p.relative_to(anchor).as_posix())
    return files


def partition_test_files(
    test_files: list[Path],
    total_shards: int,
    repo_root: Path | None = None,
) -> list[list[Path]]:
    """Deterministically partition ``test_files`` into ``total_shards`` disjoint shards.

    Uses greedy LPT bin packing by file size in bytes (descending), breaking
    size ties lexicographically by relative POSIX path and assigning each file
    to the shard with the smallest ``(total_bytes, file_count, shard_index)``.
    Each shard's returned list is sorted lexicographically by path.
    """
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")

    if not test_files:
        return [[] for _ in range(total_shards)]

    def _rel_key(path: Path) -> str:
        if repo_root is not None:
            try:
                return path.relative_to(repo_root).as_posix()
            except ValueError:
                pass
        return path.as_posix()

    weighted = [
        (max(path.stat().st_size, 1), _rel_key(path), path)
        for path in test_files
    ]
    weighted.sort(key=lambda item: (-item[0], item[1]))

    shard_bytes = [0] * total_shards
    shard_lists: list[list[Path]] = [[] for _ in range(total_shards)]

    for size_bytes, _, path in weighted:
        target = min(
            range(total_shards),
            key=lambda idx: (shard_bytes[idx], len(shard_lists[idx]), idx),
        )
        shard_bytes[target] += size_bytes
        shard_lists[target].append(path)

    for shard_list in shard_lists:
        shard_list.sort(key=_rel_key)

    return shard_lists


def select_shard(
    tests_dir: Path,
    shard: int,
    total_shards: int,
    repo_root: Path | None = None,
) -> tuple[list[Path], int]:
    """Return ``(selected_files, total_discovered_count)`` for 1-indexed ``shard``."""
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")
    if shard < 1 or shard > total_shards:
        raise ValueError(f"shard must be in [1, {total_shards}], got {shard}")

    all_files = discover_test_files(tests_dir, repo_root=repo_root)
    shards = partition_test_files(all_files, total_shards, repo_root=repo_root)
    return shards[shard - 1], len(all_files)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a deterministic shard of pytest test files.",
    )
    parser.add_argument(
        "--shard",
        type=int,
        default=int(os.environ.get("SHARD_INDEX", "0")) or None,
        required=False,
        help="1-indexed shard number (or SHARD_INDEX env var).",
    )
    parser.add_argument(
        "--total-shards",
        type=int,
        default=int(os.environ.get("TOTAL_SHARDS", "0")) or None,
        required=False,
        help="Total number of shards (or TOTAL_SHARDS env var).",
    )
    parser.add_argument(
        "--tests-dir",
        type=Path,
        default=REPO_ROOT / "tests",
        help="Root directory containing test_*.py files (default: <repo>/tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected test files and exit without running pytest.",
    )
    parser.add_argument(
        "pytest_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to pytest (prefix with `--`).",
    )
    args = parser.parse_args(argv)
    if args.shard is None or args.total_shards is None:
        parser.error("--shard and --total-shards (or SHARD_INDEX/TOTAL_SHARDS) are required.")
    if args.pytest_args and args.pytest_args[0] == "--":
        args.pytest_args = args.pytest_args[1:]
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _parse_args(argv)
    tests_dir = args.tests_dir.resolve()
    repo_root = REPO_ROOT if tests_dir == (REPO_ROOT / "tests").resolve() else tests_dir.parent

    selected, total_count = select_shard(
        tests_dir=tests_dir,
        shard=args.shard,
        total_shards=args.total_shards,
        repo_root=repo_root,
    )
    selected_rel = [p.relative_to(repo_root).as_posix() for p in selected]
    shard_bytes = sum(p.stat().st_size for p in selected)

    print(
        f"[pytest-shard {args.shard}/{args.total_shards}] "
        f"selected {len(selected_rel)}/{total_count} test files ({shard_bytes:,} bytes):",
        flush=True,
    )
    for rel in selected_rel:
        print(f"  - {rel}", flush=True)

    if not selected_rel:
        print(f"[pytest-shard {args.shard}/{args.total_shards}] no test files assigned; exiting 0.")
        return 0

    if args.dry_run:
        return 0

    cmd = [sys.executable, "-m", "pytest", *args.pytest_args, *selected_rel]
    print(f"[pytest-shard {args.shard}/{args.total_shards}] running: {' '.join(cmd[:6])} ...", flush=True)
    proc = subprocess.run(cmd, cwd=repo_root, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
