"""Metrics, gates and verdicts of the parity ladder (spec 261223 FR-1, FR-2, FR-4, FR-6, FR-7).

Pure NumPy: no JAX, OpenMM or prolix. A *sample* is one configuration on one grid: a dict mapping
an engine tag to ``{term: (energy, forces)}``.

========  ==========================================================
tag       meaning
========  ==========================================================
P32       Prolix float32 term kernels
P32T      Prolix float32 production total, ``{"total": (E, F)}``
P64       Prolix float64 term kernels
O         OpenMM Reference terms
OT        OpenMM Reference full system, ``{"total": (E, F)}``
M4, M5    NumPy reference at matched settings, spline order 4 / 5
X         NumPy exact reference
========  ==========================================================

``P`` in a row name means P32 (production), as the spec gates against O and X with float32.

Decision D-15: a limit with no measured basis is recorded and reported but does not gate
(``gated=False``). No limit's number is changed by that.

Self-test::

    python3 scripts/validation/_parity_ladder.py
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger("_parity_ladder")

TERMS = ("lj_direct", "coulomb_direct", "reciprocal", "exceptions")
KT_300K = 0.596
# Term-miss criteria of the localisation steps (float64); not gates.
TERM_MISS_KCAL = {"lj_direct": 1e-4, "coulomb_direct": 1e-4, "reciprocal": 0.02,
                  "exceptions": 0.01}  # fmt: skip
TERM_MISS_FORCE = 1e-6
SD_MISS_KCAL = 0.02
SAME_AMOUNT_REL = 0.1
# Differences between the two protocols that the spec declares (step 1).
DECLARED_DIFFERENCES = ("reference_engine", "pme_order", "precision", "platform")
ALPHA_REL_TOL = 1e-9
# Step 2.
REBUILD_TOL_KCAL = 0.01
CLOSURE_TOL_F32_KCAL = 0.05
CLOSURE_TOL_OPENMM_KCAL = 0.01
FD_TOL = 1e-5
NOT_DIAGNOSED = ("measurement_invalid", "reference_suspect", "unresolved")
CLASSES = ("water", "ion", "solute")


@dataclass(frozen=True)
class Row:
    """One metric. ``a`` is judged against ``b``."""

    name: str
    kind: str  # energy | frel | fmax
    a: str
    b: str
    limit: float
    gated: bool
    term: str | None = None
    atoms: str = "all"  # all | solute


def _rows() -> tuple[Row, ...]:
    energy = [
        Row("E_total_P_O", "energy", "P32T", "OT", KT_300K, True),
        Row("E_total_P_X", "energy", "P32T", "X", KT_300K, True),
        Row("E_total_O_X", "energy", "OT", "X", KT_300K, True),
        Row("E_total_P32_M4", "energy", "P32T", "M4", 0.2, True),
        Row("E_total_P64_M4", "energy", "P64", "M4", 0.02, True),
        Row("E_total_O_M5", "energy", "OT", "M5", 0.02, True),
        Row("E_reciprocal_P32_M4", "energy", "P32", "M4", 0.2, True, "reciprocal"),
        Row("E_reciprocal_P64_M4", "energy", "P64", "M4", 0.02, True, "reciprocal"),
        Row("E_reciprocal_O_M5", "energy", "O", "M5", 0.02, True, "reciprocal"),
        Row("E_lj_direct_P32_M4", "energy", "P32", "M4", 0.1, True, "lj_direct"),
        Row("E_coulomb_direct_P32_M4", "energy", "P32", "M4", 0.1, True, "coulomb_direct"),
        Row("E_lj_direct_P64_M4", "energy", "P64", "M4", 1e-4, False, "lj_direct"),
        Row("E_coulomb_direct_P64_M4", "energy", "P64", "M4", 1e-4, False, "coulomb_direct"),
        Row("E_exceptions_P32_M4", "energy", "P32", "M4", 0.01, True, "exceptions"),
        Row("E_exceptions_O_M5", "energy", "O", "M5", 0.01, True, "exceptions"),
    ]
    force = [
        Row("Frel_P_O", "frel", "P32T", "OT", 5e-4, True),
        Row("Frel_P_X", "frel", "P32T", "X", 5e-4, True),
        Row("Frel_O_X", "frel", "OT", "X", 5e-4, True),
        Row("Frel_impl_P32_M4", "frel", "P32T", "M4", 1e-4, False),
        Row("Frel_impl_P64_M4", "frel", "P64", "M4", 1e-6, False),
        Row("Frel_impl_O_M5", "frel", "OT", "M5", 1e-6, False),
        Row("Frel_solute_P_O", "frel", "P32T", "OT", 5e-4, True, atoms="solute"),
        Row("Frel_solute_P_X", "frel", "P32T", "X", 5e-4, True, atoms="solute"),
        Row("Fmax_solute_P_O", "fmax", "P32T", "OT", 0.15, True, atoms="solute"),
        Row("Fmax_solute_P_X", "fmax", "P32T", "X", 0.15, True, atoms="solute"),
        Row("Fmax_all_P_O", "fmax", "P32T", "OT", 0.30, False),
        Row("Fmax_all_P_X", "fmax", "P32T", "X", 0.30, False),
    ]
    return (*energy, *force)


STATIC_ROWS = _rows()
FRAME_FORCE_ROWS = (
    Row("frame_Frel_worst_P_O", "frel", "P32T", "OT", 5e-4, True),
    Row("frame_Frel_worst_P_X", "frel", "P32T", "X", 5e-4, True),
    Row("frame_Frel_worst_O_X", "frel", "OT", "X", 5e-4, True),
    Row("frame_Frel_impl_worst_P64_M4", "frel", "P64", "M4", 1e-6, False),
    Row("frame_Frel_impl_worst_O_M5", "frel", "OT", "M5", 1e-6, False),
)
SD_ROW = "frame_sd_dE_upper95"
N_FRAMES = 20
SD_LIMIT = 0.298
GATED_ROWS = tuple(r.name for r in (*STATIC_ROWS, *FRAME_FORCE_ROWS) if r.gated)


# --------------------------------------------------------------------------- basic metrics
def energy_forces(sample: dict, tag: str, term: str | None = None):
    """(E, F) of one tag: one term, or the total (production total when the tag has one)."""
    terms = sample[tag]
    if term is not None:
        return terms[term]
    if "total" in terms:
        return terms["total"]
    return sum(terms[t][0] for t in TERMS), sum(terms[t][1] for t in TERMS)


def rel_l2(diff: np.ndarray, ref_forces: np.ndarray) -> float:
    return float(np.sqrt(np.sum(diff**2) / np.sum(ref_forces**2)))


def row_value(row: Row, sample: dict, classes: dict) -> float:
    ea, fa = energy_forces(sample, row.a, row.term)
    eb, fb = energy_forces(sample, row.b, row.term)
    if row.kind == "energy":
        return float(ea - eb)
    mask = np.ones(len(fb), dtype=bool) if row.atoms == "all" else classes[row.atoms]
    if not mask.any():
        return math.nan  # no such atoms: not measured
    if row.kind == "frel":
        return rel_l2((fa - fb)[mask], fb[mask])
    return float(np.max(np.abs((fa - fb)[mask])))


def gate_record(name: str, value: float | None, limit: float | None, gated: bool) -> dict:
    """value, limit, margin used and status of one row."""
    if value is None or not math.isfinite(value):
        status, value, margin = "not_measured", None, None
    else:
        margin = None if limit is None else abs(value) / limit
        if not gated:
            status = "report"
        else:
            status = "pass" if limit is not None and abs(value) <= limit else "fail"
    return {"row": name, "value": value, "limit": limit, "gated": gated,
            "margin_used": margin, "status": status}  # fmt: skip


def evaluate_rows(rows: tuple[Row, ...], sample: dict | None, classes: dict) -> dict[str, dict]:
    """A row whose engines are missing is ``not_measured``, never a pass."""
    out = {}
    for row in rows:
        value = None
        if sample is not None and row.a in sample and row.b in sample:
            value = row_value(row, sample, classes)
        out[row.name] = gate_record(row.name, value, row.limit, row.gated)
    return out


# --------------------------------------------------------------------------- report-only
def force_distribution(fa: np.ndarray, fb: np.ndarray, classes: dict) -> dict:
    """Per-atom error norm quantiles by class, force scale bias and angle between vectors."""
    diff = fa - fb
    norm = np.linalg.norm(diff, axis=-1)
    na, nb = np.linalg.norm(fa, axis=-1), np.linalg.norm(fb, axis=-1)
    ok = (na > 0) & (nb > 0)
    cos = np.clip(np.sum(fa * fb, axis=-1)[ok] / (na[ok] * nb[ok]), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos))

    def quantiles(x: np.ndarray) -> dict:
        p50, p90, p99 = np.percentile(x, [50, 90, 99])
        return {"p50": float(p50), "p90": float(p90), "p99": float(p99), "max": float(x.max())}

    return {
        "norm_by_class": {
            c: quantiles(norm[..., classes[c]].ravel()) for c in CLASSES if classes[c].any()
        },
        "scale_bias": float(np.sum(diff * fb) / np.sum(fb * fb)),
        "angle_deg": quantiles(angle),
    }


def chi2_quantile(p: float, df: int) -> float:
    """Chi-square quantile by bisection on the series of the regularised lower gamma."""
    a = df / 2.0

    def cdf(x: float) -> float:
        z = x / 2.0
        term = total = 1.0 / a
        for n in range(1, 2000):
            term *= z / (a + n)
            total += term
            if term < total * 1e-16:
                break
        return total * math.exp(a * math.log(z) - z - math.lgamma(a))

    lo, hi = 1e-9, 4.0 * df + 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return 0.5 * (lo + hi)


def sd_upper95(values: np.ndarray) -> float:
    """One-sided 95% upper bound of the SD, assuming independent Gaussian samples."""
    k = len(values)
    return float(np.std(values, ddof=1) * math.sqrt((k - 1) / chi2_quantile(0.05, k - 1)))


def kish_fraction(delta_e: np.ndarray, kt: float = KT_300K) -> float:
    logw = -(delta_e - delta_e.mean()) / kt
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / np.sum(w * w) / len(w))


def frame_metrics(samples: list[dict] | None, classes: dict) -> tuple[dict, dict, dict]:
    """(rows, report-only values, worst frame index per force row). No frames: not measured."""
    rows: dict[str, dict] = {}
    worst: dict[str, int] = {}
    if not samples or len(samples) < 2:
        for row in FRAME_FORCE_ROWS:
            rows[row.name] = gate_record(row.name, None, row.limit, row.gated)
        rows[SD_ROW] = gate_record(SD_ROW, None, SD_LIMIT, False)
        return rows, {}, worst

    for row in FRAME_FORCE_ROWS:
        values = [
            row_value(row, s, classes) if row.a in s and row.b in s else math.nan for s in samples
        ]
        # A single unmeasured frame leaves the worst frame unknown.
        complete = all(math.isfinite(v) for v in values)
        rows[row.name] = gate_record(row.name, max(values) if complete else None,
                                     row.limit, row.gated)  # fmt: skip
        if complete:
            worst[row.name] = int(np.argmax(values))

    def series(a: str, b: str, term: str | None = None) -> np.ndarray | None:
        if not all(a in s and b in s for s in samples):
            return None
        return np.array(
            [energy_forces(s, a, term)[0] - energy_forces(s, b, term)[0] for s in samples]
        )

    report: dict = {"n_frames": len(samples), "note": "upper bound assumes independent frames"}
    delta = series("P32T", "OT")
    upper = None if delta is None else sd_upper95(delta)
    rows[SD_ROW] = gate_record(SD_ROW, upper, SD_LIMIT, False)
    if delta is not None:
        report["dE_mean_kcal"] = float(delta.mean())
        report["dE_sd_kcal"] = float(delta.std(ddof=1))
        report["kish_fraction"] = kish_fraction(delta)
    for a, b in (("P32T", "M4"), ("OT", "M5"), ("M4", "X"), ("M5", "X")):
        s = series(a, b)
        if s is not None:
            report[f"sd_{a}_{b}_kcal"] = float(s.std(ddof=1))
    for a, b in (("P64", "M4"), ("O", "M5")):
        for term in TERMS:
            s = series(a, b, term)
            if s is not None:
                report[f"sd_{a}_{b}_{term}_kcal"] = float(s.std(ddof=1))
    for a, b in (("P32T", "X"), ("OT", "X"), ("P32T", "OT")):
        if all(a in s and b in s for s in samples):
            fa = np.stack([energy_forces(s, a)[1] for s in samples])
            fb = np.stack([energy_forces(s, b)[1] for s in samples])
            report[f"force_{a}_{b}"] = force_distribution(fa, fb, classes)
    return rows, report, worst


def pressure_bar(e_minus: float, e_plus: float, v_minus: float, v_plus: float) -> float:
    """-dE/dV by central difference, in bar (energies kcal/mol, volumes A^3)."""
    return -(e_plus - e_minus) / (v_plus - v_minus) * 69476.95


# --------------------------------------------------------------------------- localisation
@dataclass(frozen=True)
class Evidence:
    """What the localisation steps found for one failed row."""

    protocol_ok: bool = True
    measurement_ok: bool = True
    reference_ok: bool = True
    both_miss_same: bool = False
    precision: bool = False
    p_misses_m: bool = False
    o_misses_m: bool = False
    against_x_or_engine: bool = False
    reciprocal_part: float = 0.0
    coulomb_part: float = 0.0


def verdict(ev: Evidence) -> str:  # noqa: PLR0911 - one return per listed verdict
    """Closed verdict list, first that applies."""
    if not ev.protocol_ok:
        return "protocol_mismatch"
    if not ev.measurement_ok:
        return "measurement_invalid"
    if not ev.reference_ok or ev.both_miss_same:
        return "reference_suspect"
    if ev.precision:
        return "precision"
    if ev.p_misses_m:
        return "prolix_defect"
    if ev.o_misses_m:
        return "openmm_disagrees"
    if ev.against_x_or_engine:
        if ev.reciprocal_part > ev.coulomb_part:
            return "discretisation"
        if ev.coulomb_part > ev.reciprocal_part:
            return "truncation"
    return "unresolved"


def undeclared_differences(diffs: dict) -> dict:
    """Drop the declared protocol differences from a ``diff_baseline_parity`` result."""
    out = {}
    for key, (a, b) in diffs.items():
        if key.removeprefix("extra.") in DECLARED_DIFFERENCES:
            continue
        if key == "pme_alpha_inv_a" and a is not None and b is not None:
            if abs(a - b) <= ALPHA_REL_TOL * abs(a):
                continue
        out[key] = (a, b)
    return out


def measurement_checks(
    sample: dict,
    *,
    rebuild_delta: float | None,
    nl_missing_pairs: int | None,
    fd_relative_error: float | None,
    production_dtype: str | None,
    static: bool,
) -> dict[str, bool]:
    """Step 2. A check that could not be made is False, except FD and rebuild on frames."""

    def closure(total_tag: str, term_tag: str, tol: float) -> bool:
        if total_tag not in sample or term_tag not in sample:
            return False
        return abs(sample[total_tag]["total"][0] - energy_forces(sample, term_tag)[0]) <= tol

    checks = {
        "closure_prolix": closure("P32T", "P32", CLOSURE_TOL_F32_KCAL),
        "closure_openmm": closure("OT", "O", CLOSURE_TOL_OPENMM_KCAL),
        "nl_pairs": nl_missing_pairs == 0,
        "production_float32": production_dtype == "float32",
    }
    if static:
        checks["openmm_rebuild"] = (
            rebuild_delta is not None and abs(rebuild_delta) <= REBUILD_TOL_KCAL
        )
        checks["finite_difference"] = (
            fd_relative_error is not None and fd_relative_error <= FD_TOL
        )
    return checks


def gather_evidence(
    row: Row,
    sample: dict,
    classes: dict,
    *,
    protocol_ok: bool,
    measurement_ok: bool,
    reference_ok: bool,
    use_force: bool = True,
) -> Evidence:
    """Steps 3 and 4 for one failed row."""
    base = {"protocol_ok": protocol_ok, "measurement_ok": measurement_ok,
            "reference_ok": reference_ok}  # fmt: skip
    if not (protocol_ok and measurement_ok and reference_ok):
        return Evidence(**base)

    precision = False
    if row.a in ("P32", "P32T") and "P64" in sample:
        twin = Row(row.name, row.kind, "P64", row.b, row.limit, row.gated, row.term, row.atoms)
        precision = abs(row_value(twin, sample, classes)) <= row.limit

    n_atoms = len(energy_forces(sample, row.b, row.term)[1])
    mask = np.ones(n_atoms, dtype=bool) if row.atoms == "all" else classes[row.atoms]
    if row.kind == "fmax":
        diff = energy_forces(sample, row.a)[1] - energy_forces(sample, row.b)[1]
        offending = mask & (np.abs(diff).max(axis=1) > row.limit)
        mask = offending if offending.any() else mask

    def misses(engine: str, matched: str, term: str) -> tuple[bool, float]:
        e, f = sample[engine][term]
        em, fm = sample[matched][term]
        miss = abs(e - em) > TERM_MISS_KCAL[term]
        if use_force:
            total_rms = float(np.sqrt(np.mean(energy_forces(sample, matched)[1][mask] ** 2)))
            term_rms = float(np.sqrt(np.mean((f - fm)[mask] ** 2)))
            miss = miss or term_rms > TERM_MISS_FORCE * total_rms
        return miss, e - em

    scored = {}
    for name, engine, matched in (("P", "P64", "M4"), ("O", "O", "M5")):
        if engine in sample and matched in sample:
            scored[name] = {t: misses(engine, matched, t) for t in TERMS}

    both_same = False
    if len(scored) == 2:
        for term in TERMS:
            (pm, dp), (om, do) = scored["P"][term], scored["O"][term]
            energy_miss = min(abs(dp), abs(do)) > TERM_MISS_KCAL[term]
            if pm and om and energy_miss and dp * do > 0:
                both_same |= abs(dp - do) <= SAME_AMOUNT_REL * max(abs(dp), abs(do))

    involved = [n for n, prefix in (("P", "P"), ("O", "O")) if prefix in (row.a[0], row.b[0])]
    engine_miss = {n: n in involved and any(m for m, _ in scored.get(n, {}).values())
                   for n in ("P", "O")}  # fmt: skip
    against = row.b == "X" or {row.a[0], row.b[0]} == {"P", "O"}

    parts = dict.fromkeys(("reciprocal", "coulomb_direct"), 0.0)
    if against and "X" in sample:
        for name in involved:
            matched = "M4" if name == "P" else "M5"
            if matched not in sample:
                continue  # a failed unit; its rows are already not measured
            for term in parts:
                e, f = sample[matched][term]
                ex, fx = sample["X"][term]
                if row.kind == "energy":
                    parts[term] += abs(e - ex)
                else:
                    parts[term] += float(np.sqrt(np.mean((f - fx)[mask] ** 2)))
    return Evidence(
        **base,
        both_miss_same=both_same,
        precision=precision,
        p_misses_m=engine_miss["P"],
        o_misses_m=engine_miss["O"],
        against_x_or_engine=against,
        reciprocal_part=parts["reciprocal"],
        coulomb_part=parts["coulomb_direct"],
    )


def run_outcome(
    rows: dict[str, dict],
    verdicts: dict[str, str],
    *,
    controls_ok: bool,
    measurement_ok: bool,
    reference_ok: bool,
    protocol_ok: bool,
    n_frames: int,
) -> str:
    """``pass`` | ``diagnosed`` | ``fail`` (spec "Localisation"; a failed control is ``fail``)."""
    measured = all(
        name in rows and rows[name]["status"] in ("pass", "fail") for name in GATED_ROWS
    )
    if not (measured and controls_ok and measurement_ok and reference_ok):
        return "fail"
    failed = [n for n, r in rows.items() if r["status"] == "fail"]
    if not failed:
        return "pass" if protocol_ok and n_frames == N_FRAMES else "fail"
    if all(verdicts.get(n) not in (None, *NOT_DIAGNOSED) for n in failed):
        return "diagnosed"
    return "fail"


# --------------------------------------------------------------------------- self-test
def toy_sample(faults: dict | None = None, n: int = 12, seed: int = 7) -> tuple[dict, dict]:
    """Agreeing engines with optional injected faults ``{(tag, term): (dE, force scale)}``."""
    rng = np.random.default_rng(seed)
    base = {t: (-1000.0 * (i + 1), rng.normal(size=(n, 3))) for i, t in enumerate(TERMS)}
    sample = {tag: dict(base) for tag in ("P32", "P64", "O", "M4", "M5", "X")}
    for (tag, term), (de, scale) in (faults or {}).items():
        e, f = sample[tag][term]
        noise = np.random.default_rng(seed + 1).normal(size=f.shape)
        sample[tag][term] = (e + de, f + scale * noise)
    for tag, total_tag in (("P32", "P32T"), ("O", "OT")):
        sample[total_tag] = {"total": energy_forces(sample, tag)}
    index = np.arange(n)
    classes = {"solute": index < 4, "water": (index >= 4) & (index < 10), "ion": index >= 10}
    return sample, classes


def judge(row_name: str, sample: dict, classes: dict, **kwargs) -> str:
    (row,) = [r for r in (*STATIC_ROWS, *FRAME_FORCE_ROWS) if r.name == row_name]
    flags = {"protocol_ok": True, "measurement_ok": True, "reference_ok": True, **kwargs}
    return verdict(gather_evidence(row, sample, classes, **flags))


def self_test() -> list[str]:
    """Injected-fault checks; returns the names that failed."""
    bad: list[str] = []

    def check(name: str, ok: bool) -> None:
        if not ok:
            bad.append(name)

    clean, classes = toy_sample()
    rows = evaluate_rows(STATIC_ROWS, clean, classes)
    check("clean passes", all(r["status"] in ("pass", "report") for r in rows.values()))

    recip_x = {("X", "reciprocal"): (5.0, 0.1)}
    s, c = toy_sample(recip_x)
    check("discretisation", judge("E_total_P_X", s, c) == "discretisation")
    s, c = toy_sample({("X", "coulomb_direct"): (5.0, 0.1)})
    check("truncation", judge("E_total_P_X", s, c) == "truncation")
    s, c = toy_sample({("P32", "reciprocal"): (3.0, 0.0), ("P64", "reciprocal"): (3.0, 0.0)})
    check("prolix_defect", judge("E_total_P_O", s, c) == "prolix_defect")
    s, c = toy_sample({("O", "reciprocal"): (3.0, 0.0)})
    check("openmm_disagrees", judge("E_total_P_O", s, c) == "openmm_disagrees")
    s, c = toy_sample({("P32", "reciprocal"): (3.0, 0.0)})
    check("precision", judge("E_total_P_O", s, c) == "precision")
    both = {(t, "reciprocal"): (3.0, 0.0) for t in ("P32", "P64", "O")}
    s, c = toy_sample(both)
    check("both miss M", judge("E_total_P_X", s, c) == "reference_suspect")
    check("reference control", judge("E_total_P_O", s, c, reference_ok=False)
          == "reference_suspect")  # fmt: skip
    check("measurement first", judge("E_total_P_O", s, c, measurement_ok=False,
          reference_ok=False) == "measurement_invalid")  # fmt: skip
    check("protocol first", judge("E_total_P_O", s, c, protocol_ok=False,
          measurement_ok=False) == "protocol_mismatch")  # fmt: skip
    check("unresolved", judge("E_total_P64_M4", *toy_sample()) == "unresolved")
    s, c = toy_sample({("P32", "lj_direct"): (0.0, 0.5), ("P64", "lj_direct"): (0.0, 0.5)})
    check("force fault", judge("Frel_P_O", s, c) == "prolix_defect")
    s, c = toy_sample({("O", "reciprocal"): (0.0, 0.5)})
    check("energy-only control ignores forces",
          judge("E_total_O_X", s, c, use_force=False) == "unresolved")
    check("force term scored", judge("E_total_O_X", s, c) == "openmm_disagrees")  # fmt: skip

    rows = {**evaluate_rows(STATIC_ROWS, clean, classes),
            **frame_metrics([clean, clean], classes)[0]}  # fmt: skip
    ok: dict[str, Any] = {"controls_ok": True, "measurement_ok": True, "reference_ok": True,
          "protocol_ok": True, "n_frames": N_FRAMES}  # fmt: skip
    check("outcome pass", run_outcome(rows, {}, **ok) == "pass")
    no_frames = {**evaluate_rows(STATIC_ROWS, clean, classes), **frame_metrics(None, classes)[0]}
    check("unmeasured is fail", run_outcome(no_frames, {}, **ok) == "fail")
    check("missing row is fail", run_outcome({}, {}, **ok) == "fail")
    check("control is fail", run_outcome(rows, {}, **{**ok, "controls_ok": False}) == "fail")
    bad_inputs: tuple[dict[str, Any], ...] = (
        {"reference_ok": False}, {"protocol_ok": False}, {"n_frames": 2},
    )  # fmt: skip
    for change in bad_inputs:
        check(f"no pass with {change}", run_outcome(rows, {}, **{**ok, **change}) == "fail")
    failed = {**rows, "E_total_P_O": gate_record("E_total_P_O", 8.6, KT_300K, True)}
    check("diagnosed", run_outcome(failed, {"E_total_P_O": "discretisation"}, **ok) == "diagnosed")
    check("no matched unit", judge("E_total_P_O", {k: v for k, v in s.items() if k != "M4"}, c)
          != "")  # fmt: skip
    check("unresolved is fail", run_outcome(failed, {"E_total_P_O": "unresolved"}, **ok) == "fail")
    check("report never fails", gate_record("x", 9.0, 1.0, False)["status"] == "report")
    check("nan not measured", gate_record("x", math.nan, 1.0, True)["status"] == "not_measured")
    check("chi2", abs(chi2_quantile(0.05, 19) - 10.117) < 1e-3)
    check("kish uniform", abs(kish_fraction(np.zeros(5)) - 1.0) < 1e-12)
    check("declared diffs", undeclared_differences(
        {"pme_order": (4, 5), "extra.platform": ("cpu", "Reference"),
         "pme_alpha_inv_a": (0.34, 0.34 * (1 + 1e-12)), "cutoff_a": (9.0, 10.0)}
    ) == {"cutoff_a": (9.0, 10.0)})  # fmt: skip
    return bad


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = self_test()
    log.info("failed checks: %s; gated rows: %d", failures or "none", len(GATED_ROWS))
    raise SystemExit(1 if failures else 0)
