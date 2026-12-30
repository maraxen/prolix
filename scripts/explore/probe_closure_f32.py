"""float32 closure residual |E_total - sum(terms)| for 1vii, before the parity ladder runs.

Prints only the residual and the dtype, no engine comparison, so it cannot preview an outcome.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "validation"))
sys.path.insert(0, str(REPO / "scripts" / "experiments"))

from _parity_adapters import inputs_from_record, run_prolix32_subprocess  # noqa: E402
from _parity_ladder import CLOSURE_TOL_F32_KCAL, energy_forces  # noqa: E402
from parity_ladder_1vii import _terms  # noqa: E402

log = logging.getLogger("probe_closure_f32")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for path in args.gold:
        rec = json.loads(path.read_text())
        grid = int(rec["pme_grid_points"])
        out = run_prolix32_subprocess(inputs_from_record(rec, grid))
        total = float(out["E32_total"])
        summed = energy_forces({"P32": _terms(out, "32")}, "P32")[0]
        log.info(
            "grid=%d dtype=%s residual_kcal=%.5f tol=%.3f total_kcal=%.3f",
            grid,
            out["production_dtype"],
            abs(total - summed),
            CLOSURE_TOL_F32_KCAL,
            total,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
