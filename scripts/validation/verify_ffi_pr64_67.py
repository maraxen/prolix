#!/usr/bin/env python3
"""Gate checker for the CUDA FFI code merged in PRs 64 (spme_cuda.cu) and 67 (warp_nonbonded.cu).

Steps:
  1. Build the FFI shared library with ``scripts/build_ffi_cuda.py``; the full nvcc
     output (including ``ptxas -v`` spill report) is kept in ``build.log``.
  2. Probe in a fresh subprocess whether the FFI libraries actually load on GPU.
     Without this, the Pallas fallback would make the tests pass without touching
     the CUDA code.
  3. Run the FFI test files (FFI_TEST_FILES) with the FFI env on and ``addopts``
     overridden (so pytest-json-report does not write ``tmp/pytest.json``), turning
     the FFI fallback RuntimeWarnings into errors. Then run FLAGS_OFF_TESTS in a
     second call with PROLIX_FFI_* removed. Both junit XMLs are written.
  4. Parse and merge the junit XMLs and write a JSON summary. Exit 1 on any gate failure.

Gates:
  build_ok, ffi_loaded, pytest_rc == 0, pytest_rc_flags_off == 0, junit files present,
  n_failed == 0, ffi_skips == 0, n_passed > 0,
  sin2_12step_passed (the 12-step sin^2 test is present and passed).

Run from the repository root:
  uv run --no-sync python scripts/validation/verify_ffi_pr64_67.py --out OUT.json --log-dir DIR
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger("verify_ffi_pr64_67")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

FFI_TEST_FILES: tuple[str, ...] = (
    "tests/physics/test_applied_force_sin2_parity.py",
    "tests/physics/test_ffi_spme.py",
    "tests/test_ffi_cache_hygiene.py",
    "tests/physics/test_lever4_soa_wiring.py",
    # The original four files (above) never reach the PR 67 Coulomb-only kernel. test_decoupled_rc_elec_4018.py
    # runs every evaluation with interpret=True, so it does NOT reach CUDA; it is kept as a
    # Pallas-side check of the decoupled cutoff. The Coulomb-only FFI path (cutoff_elec < cutoff,
    # split tiles) is covered by tests/physics/test_ffi_warp_coulomb_only_split.py.
    "tests/physics/test_decoupled_rc_elec_4018.py",
    "tests/physics/test_ffi_warp_nonbonded.py",
    "tests/physics/test_ffi_warp_coulomb_only_split.py",
)

# These two tests set no FFI env and compare at 1e-6 (FFI vs Pallas float32 is not held to that
# tolerance). They run in a second pytest call with PROLIX_FFI_* unset, and their junit results
# are merged into the first.
FLAGS_OFF_TESTS: tuple[str, ...] = (
    "tests/physics/test_ffi_warp_nonbonded.py::test_cpu_fallback_with_env_enabled",
    "tests/physics/test_ffi_warp_nonbonded.py::test_pair_chunk_mask_bit4_has_excl_packing",
)
FFI_ENV_VARS: tuple[str, ...] = ("PROLIX_FFI_NONBONDED", "PROLIX_FFI_SPME")

SIN2_12STEP_NAME = "test_sin2_12step_constraint_group_tiled_and_nl_parity"

# Skip reasons matching this pattern count as FFI-related skips.
FFI_SKIP_RE = re.compile(r"ffi|_prolix_ffi_cuda|PROLIX_FFI|Requires CUDA GPU", re.IGNORECASE)

# Turns the silent-fallback RuntimeWarnings from prolix.ffi into hard errors.
FALLBACK_WARNING_FILTERS: tuple[str, ...] = (
    "error:PROLIX_FFI_NONBONDED is enabled:RuntimeWarning",
    "error:PROLIX_FFI_SPME is enabled:RuntimeWarning",
)

PROBE_CODE = (
    "import json, jax\n"
    "from prolix.ffi.nonbonded import ffi_available\n"
    "from prolix.ffi.spme import ffi_spme_available\n"
    "print(json.dumps({'backend': jax.default_backend(),\n"
    "                  'nonbonded': bool(ffi_available()),\n"
    "                  'spme': bool(ffi_spme_available())}))\n"
)

SPILL_RE = re.compile(r"(\d+)\s+bytes spill (?:stores|loads)")


def run_build(log_path: Path) -> tuple[bool, int, dict]:
    """Run scripts/build_ffi_cuda.py, keeping full output (incl. ptxas -v) in log_path."""
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_ffi_cuda.py")],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    log_path.write_text(proc.stdout)
    ptxas_lines = [ln for ln in proc.stdout.splitlines() if "ptxas" in ln.lower()]
    spill_vals = [int(m.group(1)) for ln in proc.stdout.splitlines() for m in SPILL_RE.finditer(ln)]
    spill = {
        "ptxas_report_lines": len(ptxas_lines),
        "spill_entries": len(spill_vals),
        "spill_bytes_total": int(sum(spill_vals)),
        "spill_bytes_max": int(max(spill_vals)) if spill_vals else 0,
    }
    logger.info("build rc=%d log=%s spill=%s", proc.returncode, log_path, spill)
    return proc.returncode == 0, proc.returncode, spill


def probe_ffi(log_path: Path) -> dict:
    """Check in a fresh process that both FFI libraries load with FFI env enabled."""
    env = dict(os.environ)
    env["PROLIX_FFI_NONBONDED"] = "1"
    env["PROLIX_FFI_SPME"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", PROBE_CODE],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    log_path.write_text(proc.stdout)
    if proc.returncode != 0:
        logger.error("FFI probe failed rc=%d; see %s", proc.returncode, log_path)
        return {"backend": None, "nonbonded": False, "spme": False, "probe_rc": proc.returncode}
    last = proc.stdout.strip().splitlines()[-1]
    info = json.loads(last)
    info["probe_rc"] = proc.returncode
    return info


def run_pytest(junit_path: Path, log_path: Path) -> int:
    """Run the FFI test files with the FFI env on; addopts is overridden so tmp/pytest.json is not written."""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-rs",
        "-v",
        "--tb=short",
        f"--junitxml={junit_path}",
        *[arg for f in FALLBACK_WARNING_FILTERS for arg in ("-W", f)],
        *[arg for node in FLAGS_OFF_TESTS for arg in ("--deselect", node)],
        *FFI_TEST_FILES,
    ]
    with log_path.open("w") as fh:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
    logger.info("pytest rc=%d junit=%s log=%s", proc.returncode, junit_path, log_path)
    return proc.returncode


def run_pytest_flags_off(junit_path: Path, log_path: Path) -> int:
    """Run the FLAGS_OFF_TESTS with PROLIX_FFI_* removed from the environment."""
    env = {k: v for k, v in os.environ.items() if k not in FFI_ENV_VARS}
    # test_cpu_fallback_with_env_enabled sets PROLIX_FFI_NONBONDED itself, so force the CPU
    # backend: what it asserts is the CPU fallback, not FFI-vs-Pallas parity on GPU.
    env["JAX_PLATFORMS"] = "cpu"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-rs",
        "-v",
        "--tb=short",
        f"--junitxml={junit_path}",
        *FLAGS_OFF_TESTS,
    ]
    with log_path.open("w") as fh:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
    logger.info("pytest flags-off rc=%d junit=%s log=%s", proc.returncode, junit_path, log_path)
    return proc.returncode


def parse_junit(junit_paths: list[Path]) -> dict:
    """Count passed / failed / skipped testcases across the junit files and collect FFI-related skips."""
    out = {
        "n_tests": 0,
        "n_passed": 0,
        "n_failed": 0,
        "n_skipped": 0,
        "ffi_skips": 0,
        "failed_ids": [],
        "ffi_skip_ids": [],
        "sin2_12step_passed": False,
        "sin2_12step_present": False,
        "junit_files_present": all(p.is_file() for p in junit_paths),
    }
    for junit_path in junit_paths:
        if not junit_path.is_file():
            logger.error("junit XML missing: %s", junit_path)
            continue
        _merge_junit_file(junit_path, out)
    return out


def _merge_junit_file(junit_path: Path, out: dict) -> None:
    """Accumulate one junit XML into the summary dict."""
    root = ET.parse(junit_path).getroot()
    for case in root.iter("testcase"):
        out["n_tests"] += 1
        node_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        name = case.get("name", "")
        failed = case.find("failure") is not None or case.find("error") is not None
        skipped_el = case.find("skipped")
        if failed:
            out["n_failed"] += 1
            out["failed_ids"].append(node_id)
        elif skipped_el is not None:
            out["n_skipped"] += 1
            reason = (skipped_el.get("message") or "") + " " + (skipped_el.text or "")
            if FFI_SKIP_RE.search(reason):
                out["ffi_skips"] += 1
                out["ffi_skip_ids"].append({"id": node_id, "reason": reason.strip()[:300]})
        else:
            out["n_passed"] += 1
        if name == SIN2_12STEP_NAME:
            out["sin2_12step_present"] = True
            out["sin2_12step_passed"] = not failed and skipped_el is None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="JSON summary path")
    parser.add_argument("--log-dir", required=True, type=Path, help="directory for build/probe/pytest logs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    build_ok, build_rc, spill = run_build(args.log_dir / "build.log")
    summary: dict = {
        "build_ok": build_ok,
        "build_rc": build_rc,
        **spill,
        "ffi_loaded": False,
        "pytest_rc": None,
        "pytest_rc_flags_off": None,
        "n_tests": 0,
        "n_passed": 0,
        "n_failed": 0,
        "n_skipped": 0,
        "ffi_skips": 0,
        "failed_ids": [],
        "ffi_skip_ids": [],
        "sin2_12step_present": False,
        "sin2_12step_passed": False,
    }

    if build_ok:
        probe = probe_ffi(args.log_dir / "probe.log")
        summary["probe"] = probe
        summary["ffi_loaded"] = bool(
            probe.get("backend") == "gpu" and probe.get("nonbonded") and probe.get("spme")
        )
        junit_main = args.log_dir / "junit.xml"
        junit_off = args.log_dir / "junit_flags_off.xml"
        summary["pytest_rc"] = run_pytest(junit_main, args.log_dir / "pytest.log")
        summary["pytest_rc_flags_off"] = run_pytest_flags_off(junit_off, args.log_dir / "pytest_flags_off.log")
        summary.update(parse_junit([junit_main, junit_off]))
    else:
        logger.error("build failed; skipping FFI probe and tests (see build.log)")

    gates = {
        "build_ok": build_ok,
        "ffi_loaded": summary["ffi_loaded"],
        "pytest_rc_zero": summary["pytest_rc"] == 0,
        "pytest_rc_flags_off_zero": summary["pytest_rc_flags_off"] == 0,
        "junit_files_present": bool(summary.get("junit_files_present", False)),
        "no_failures": summary["n_failed"] == 0,
        "no_ffi_skips": summary["ffi_skips"] == 0,
        "has_passes": summary["n_passed"] > 0,
        "sin2_12step_passed": summary["sin2_12step_passed"],
    }
    summary["gates"] = gates
    summary["gate_pass"] = all(gates.values())

    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    logger.info("gate_pass=%s gates=%s", summary["gate_pass"], gates)
    return 0 if summary["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
