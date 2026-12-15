"""Tests for deterministic CI pytest sharding (scripts/ci/run_pytest_shard.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci import run_pytest_shard

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_partition_synthetic_files_exhaustive_disjoint_and_deterministic(tmp_path: Path):
    """Partitioning synthetic test files covers every file exactly once."""
    files: list[Path] = []
    for idx in range(25):
        sub = tmp_path / (f"pkg_{idx % 3}" if idx % 2 == 0 else "")
        sub.mkdir(parents=True, exist_ok=True)
        p = sub / f"test_mod_{idx:02d}.py"
        p.write_text("x" * ((idx + 1) * 137), encoding="utf-8")
        files.append(p)

    for total_shards in (1, 3, 6, 10):
        shards_a = run_pytest_shard.partition_test_files(files, total_shards, repo_root=tmp_path)
        shards_b = run_pytest_shard.partition_test_files(files, total_shards, repo_root=tmp_path)
        assert shards_a == shards_b
        assert len(shards_a) == total_shards

        seen: list[Path] = []
        for shard in shards_a:
            seen.extend(shard)

        assert len(seen) == len(files), "Duplicate or missing files across shards"
        assert set(seen) == set(files), "Shard union does not match full file set"


def test_partition_synthetic_balances_heavy_files(tmp_path: Path):
    """Largest files are spread across distinct shards via LPT packing."""
    heavy = []
    for idx in range(6):
        p = tmp_path / f"test_heavy_{idx}.py"
        p.write_text("a" * (10_000 - idx * 100), encoding="utf-8")
        heavy.append(p)
    light = []
    for idx in range(6):
        p = tmp_path / f"test_light_{idx}.py"
        p.write_text("b" * 100, encoding="utf-8")
        light.append(p)

    shards = run_pytest_shard.partition_test_files(heavy + light, 6, repo_root=tmp_path)
    for shard in shards:
        heavy_in_shard = [p for p in shard if p.name.startswith("test_heavy_")]
        assert len(heavy_in_shard) == 1


def test_repo_tests_full_coverage_and_zero_overlap():
    """All repository tests/**/test_*.py are covered once across 6 and 12 shards."""
    tests_dir = REPO_ROOT / "tests"
    all_files = run_pytest_shard.discover_test_files(tests_dir, repo_root=REPO_ROOT)
    assert len(all_files) > 0
    timings_path = REPO_ROOT / "scripts" / "ci" / "test_timings.json"
    timings = run_pytest_shard.load_timings(timings_path) if timings_path.is_file() else None

    for n_shards in (6, 12):
        collected: list[Path] = []
        for shard_idx in range(1, n_shards + 1):
            selected, total = run_pytest_shard.select_shard(
                tests_dir=tests_dir,
                shard=shard_idx,
                total_shards=n_shards,
                repo_root=REPO_ROOT,
                timings=timings,
            )
            assert total == len(all_files)
            assert len(selected) > 0, f"Shard {shard_idx}/{n_shards} is unexpectedly empty"
            collected.extend(selected)

        assert len(collected) == len(all_files), f"Overlap or gap detected across {n_shards} shards"
        assert set(collected) == set(all_files), (
            f"Union of {n_shards} shards differs from discovered tests"
        )


def test_duration_weighted_lpt_separates_slow_small_files_and_falls_back(tmp_path: Path):
    """Duration weights separate slow small files even if larger fast files exist."""
    slow_a = tmp_path / "test_slow_tiny_a.py"
    slow_b = tmp_path / "test_slow_tiny_b.py"
    fast_big = tmp_path / "test_fast_big.py"
    unrecorded = tmp_path / "test_new_unrecorded.py"
    slow_a.write_text("x = 1\n", encoding="utf-8")
    slow_b.write_text("y = 2\n", encoding="utf-8")
    fast_big.write_text("z = 3\n" * 500, encoding="utf-8")
    unrecorded.write_text("w = 4\n", encoding="utf-8")

    timings = {
        "test_slow_tiny_a.py": 120.0,
        "test_slow_tiny_b.py": 110.0,
        "test_fast_big.py": 1.0,
    }
    shards = run_pytest_shard.partition_test_files(
        [slow_a, slow_b, fast_big, unrecorded],
        total_shards=2,
        repo_root=tmp_path,
        timings=timings,
    )
    shard_names = [{p.name for p in s} for s in shards]
    assert any("test_slow_tiny_a.py" in s and "test_slow_tiny_b.py" not in s for s in shard_names)
    assert sum(len(s) for s in shards) == 4


def test_checked_in_timings_json_valid():
    """Checked-in scripts/ci/test_timings.json parses cleanly with positive weights."""
    timings_path = REPO_ROOT / "scripts" / "ci" / "test_timings.json"
    if not timings_path.is_file():
        pytest.skip("test_timings.json not present")
    timings = run_pytest_shard.load_timings(timings_path)
    assert len(timings) > 0
    assert all(v > 0.0 for v in timings.values())


@pytest.mark.parametrize(
    ("shard", "total_shards"),
    [(0, 6), (7, 6), (1, 0), (-1, 6)],
)
def test_select_shard_rejects_invalid_bounds(shard: int, total_shards: int):
    """Out-of-range shard or total_shards raises ValueError."""
    with pytest.raises(ValueError):
        run_pytest_shard.select_shard(
            tests_dir=REPO_ROOT / "tests",
            shard=shard,
            total_shards=total_shards,
            repo_root=REPO_ROOT,
        )


def test_cli_dry_run_prints_selection(capsys: pytest.CaptureFixture[str]):
    """--dry-run exits 0 and prints shard summary without invoking pytest."""
    rc = run_pytest_shard.main(
        ["--shard", "1", "--total-shards", "6", "--dry-run", "--", "-k", "dummy"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[pytest-shard 1/6]" in out
