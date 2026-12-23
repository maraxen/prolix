"""Statistics for Tier C engine comparisons: autocorrelation, build-level equivalence, eps_0.

Spec: ``.praxia/docs/specs/261222_tier-c-statistics-tooling.md``. NumPy and SciPy only; this
module must import without JAX, OpenMM, pymbar or prolix, so ``kT`` and the Coulomb constant
are arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import fft, stats

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

MIN_BUILDS = 6
MIN_FRAMES_PER_G = 20

_MIN_SERIES_FRAMES = 4
_MAX_NET_WATER_CHARGE = 1e-4  # e
_MAX_OH_DISTANCE = 2.0  # A
_COULOMB_KCAL_A = 332.06371329919216  # kcal A / (mol e^2)
_COULOMB_REL_TOL = 1e-3
_KT_RANGE = (0.19, 2.0)  # kcal/mol, about 96 K to 1000 K
_CONTRASTS = ("difference", "log_ratio")


# ---------------------------------------------------------------------------
# Statistical inefficiency (FR-1)
# ---------------------------------------------------------------------------


def _autocov_sums(centred: np.ndarray) -> np.ndarray:
    """Return ``sum_t x_t x_{t+k}`` along the last axis for ``k < T`` (zero-padded FFT)."""
    n_frames = centred.shape[-1]
    n_fft = fft.next_fast_len(2 * n_frames, real=True)
    spectrum = fft.rfft(centred, n=n_fft, axis=-1)
    power = spectrum.real**2 + spectrum.imag**2
    return fft.irfft(power, n=n_fft, axis=-1)[..., :n_frames]


def _geyer(cov: np.ndarray) -> np.ndarray:
    """``g`` from autocovariances ``(..., K)`` by Geyer's initial monotone sequence."""
    n = cov.shape[-1] // 2 * 2
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = cov[..., :n] / cov[..., :1]
    pairs = rho[..., 0::2] + rho[..., 1::2]
    positive = np.logical_and.accumulate(pairs > 0, axis=-1)
    monotone = np.minimum.accumulate(pairs, axis=-1)
    g = 2.0 * np.sum(np.where(positive, monotone, 0.0), axis=-1) - 1.0
    return np.maximum(g, 1.0)


def statistical_inefficiency(x: np.ndarray) -> np.ndarray:
    """Statistical inefficiency ``g = 1 + 2 sum_k rho_k`` of series ``(..., T)``.

    Returns an array of shape ``(...)``, clipped to at least 1, so ``N_eff = T / g``.
    Raises ``ValueError`` on non-finite input, ``T < 4`` or a zero-variance series.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] < _MIN_SERIES_FRAMES:
        msg = f"a series needs at least {_MIN_SERIES_FRAMES} frames, got shape {x.shape}"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "series contains non-finite values"
        raise ValueError(msg)
    if np.any(x.max(axis=-1) == x.min(axis=-1)):
        msg = "series has zero variance"
        raise ValueError(msg)
    g = _geyer(_autocov_sums(x - x.mean(axis=-1, keepdims=True)) / x.shape[-1])
    if not np.isfinite(g).all():
        msg = "statistical inefficiency is not finite"
        raise ValueError(msg)
    return g


@dataclass(frozen=True)
class _Autocov:
    """Per-trajectory autocovariance sums of ``C`` channels over ``J`` trajectories."""

    sums: np.ndarray  # (C, J, max T)
    lengths: np.ndarray  # (J,)
    constant: np.ndarray  # (C, J) bool

    def pooled_g(self, members: np.ndarray) -> np.ndarray:
        """Pooled ``g`` per channel over ``members``; NaN where all of them are constant."""
        lengths = self.lengths[members]
        cov = self.sums[:, members, : lengths.min()].sum(axis=1) / lengths.sum()
        return np.where(self.constant[:, members].all(axis=1), np.nan, _geyer(cov))


def _trajectory_autocov(trajectories: Sequence[np.ndarray]) -> _Autocov:
    """Autocovariance sums for trajectories of shape ``(C, T_j)``, each about its own mean."""
    lengths = np.array([t.shape[-1] for t in trajectories])
    if lengths.min() < _MIN_SERIES_FRAMES:
        msg = f"every trajectory needs at least {_MIN_SERIES_FRAMES} frames"
        raise ValueError(msg)
    n_channels = trajectories[0].shape[0]
    padded = np.zeros((n_channels, len(trajectories), lengths.max()))
    constant = np.zeros((n_channels, len(trajectories)), dtype=bool)
    for j, traj in enumerate(trajectories):
        constant[:, j] = traj.max(axis=-1) == traj.min(axis=-1)
        centred = traj - traj.mean(axis=-1, keepdims=True)
        padded[:, j, : lengths[j]] = np.where(constant[:, j, None], 0.0, centred)
    return _Autocov(_autocov_sums(padded), lengths, constant)


def pooled_statistical_inefficiency(series: Sequence[np.ndarray]) -> float:
    """One ``g`` for a list of 1-D trajectories of possibly unequal length.

    Each trajectory is centred on its own mean. Raises ``ValueError`` if every trajectory
    is constant, any is shorter than 4 frames or any value is non-finite.
    """
    arrays = [np.asarray(s, dtype=np.float64) for s in series]
    if not arrays or any(a.ndim != 1 for a in arrays):
        msg = "series must be a non-empty list of 1-D trajectories"
        raise ValueError(msg)
    if not all(np.isfinite(a).all() for a in arrays):
        msg = "series contains non-finite values"
        raise ValueError(msg)
    autocov = _trajectory_autocov([a[None, :] for a in arrays])
    g = float(autocov.pooled_g(np.arange(len(arrays)))[0])
    if not np.isfinite(g):
        msg = "every trajectory is constant, or g is not finite"
        raise ValueError(msg)
    return g


# ---------------------------------------------------------------------------
# Build-level equivalence (FR-3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EquivalenceResult:
    """Outcome of a paired, build-level comparison (``contrast`` of test against ref)."""

    verdict: str
    estimate: float
    ci90: tuple[float, float]
    ci95: tuple[float, float]
    se: float
    ref_value: float
    test_value: float
    per_build_ref: np.ndarray
    per_build_test: np.ndarray
    n_builds: int
    g: float
    per_build_g: np.ndarray
    between_build_sd: float
    within_build_se: np.ndarray
    min_provable_margin: float
    mde_difference: float
    reasons: tuple[str, ...]


def _mean_from_sums(sums: np.ndarray) -> np.ndarray:
    """Mean from sufficient statistics ``(..., 2) = (n, sum x)``."""
    return sums[..., 1] / sums[..., 0]


def _contrast(ref: np.ndarray, test: np.ndarray, contrast: str) -> np.ndarray:
    if contrast == "difference":
        return test - ref
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(test / ref)


def _compare_sums(
    ref_sums: np.ndarray,
    test_sums: np.ndarray,
    *,
    estimator: Callable[[np.ndarray], np.ndarray],
    contrast: str,
    margin: float,
    g: float = 1.0,
    min_length: int | None = None,
    per_build_g: np.ndarray | None = None,
    within_build_se: np.ndarray | None = None,
) -> EquivalenceResult:
    """Compare two engines from per-build sufficient statistics ``(K, m)``.

    ``estimator`` maps sums ``(..., m)`` to values ``(...)``. ``min_length`` is the shortest
    contiguous trajectory; ``None`` skips the frame floor.
    """
    if contrast not in _CONTRASTS:
        msg = f"contrast must be one of {_CONTRASTS}, got {contrast!r}"
        raise ValueError(msg)
    if not (np.isfinite(margin) and margin > 0):
        msg = f"margin must be finite and positive, got {margin}"
        raise ValueError(msg)
    ref_sums = np.asarray(ref_sums, dtype=np.float64)
    test_sums = np.asarray(test_sums, dtype=np.float64)
    if ref_sums.ndim != 2 or ref_sums.shape != test_sums.shape or ref_sums.shape[0] < 1:
        msg = f"sums must both be (K, m) with K >= 1, got {ref_sums.shape} and {test_sums.shape}"
        raise ValueError(msg)
    if not (np.isfinite(ref_sums).all() and np.isfinite(test_sums).all() and np.isfinite(g)):
        msg = "non-finite sums or g"
        raise ValueError(msg)

    n_builds = ref_sums.shape[0]
    ref_total = ref_sums.sum(axis=0)
    test_total = test_sums.sum(axis=0)
    ref_value = float(estimator(ref_total))
    test_value = float(estimator(test_total))
    theta = float(_contrast(ref_value, test_value, contrast))
    if not np.isfinite(theta):
        msg = f"estimate is not finite (ref {ref_value}, test {test_value})"
        raise ValueError(msg)

    per_ref = np.asarray(estimator(ref_sums), dtype=np.float64)
    per_test = np.asarray(estimator(test_sums), dtype=np.float64)

    se = between = min_margin = mde = np.nan
    ci90 = ci95 = (np.nan, np.nan)
    if n_builds >= 2:
        loo = _contrast(
            estimator(ref_total - ref_sums), estimator(test_total - test_sums), contrast
        )
        se = float(np.sqrt((n_builds - 1) / n_builds * np.sum((loo - loo.mean()) ** 2)))
        if not np.isfinite(se):
            msg = "jackknife standard error is not finite"
            raise ValueError(msg)
        t80, t90, t95, t975 = stats.t.ppf([0.80, 0.90, 0.95, 0.975], n_builds - 1)
        ci90 = (float(theta - t95 * se), float(theta + t95 * se))
        ci95 = (float(theta - t975 * se), float(theta + t975 * se))
        between = float(np.std(_contrast(per_ref, per_test, contrast), ddof=1))
        min_margin = float((t95 + t90) * se)
        mde = float((t975 + t80) * se)
        if contrast == "log_ratio":
            min_margin = float(np.expm1(min_margin))
            mde = float(np.expm1(mde))

    reasons: list[str] = []
    if n_builds < MIN_BUILDS:
        reasons.append(f"{n_builds} builds is fewer than {MIN_BUILDS}")
    if min_length is not None and min_length < MIN_FRAMES_PER_G * g:
        reasons.append(
            f"shortest trajectory has {min_length} frames, fewer than "
            f"{MIN_FRAMES_PER_G} * g = {MIN_FRAMES_PER_G * g:.1f}"
        )
    limit = float(margin if contrast == "difference" else np.log1p(margin))
    if reasons:
        verdict = "descriptive_only"
    elif ci90[0] > -limit and ci90[1] < limit:
        verdict = "equivalent"
        reasons.append(f"90% interval is inside +/-{limit:.6g}")
    elif ci90[0] > limit or ci90[1] < -limit:
        verdict = "different"
        reasons.append(f"90% interval is outside +/-{limit:.6g}")
    else:
        verdict = "inconclusive"
        reasons.append(f"90% interval straddles +/-{limit:.6g}")

    unknown = np.full((2, n_builds), np.nan)
    return EquivalenceResult(
        verdict=verdict,
        estimate=theta,
        ci90=ci90,
        ci95=ci95,
        se=se,
        ref_value=ref_value,
        test_value=test_value,
        per_build_ref=per_ref,
        per_build_test=per_test,
        n_builds=n_builds,
        g=float(g),
        per_build_g=unknown if per_build_g is None else per_build_g,
        between_build_sd=between,
        within_build_se=unknown if within_build_se is None else within_build_se,
        min_provable_margin=min_margin,
        mde_difference=mde,
        reasons=tuple(reasons),
    )


def _paired_build_ids(ref: Mapping, *others: Mapping) -> list:
    ids = list(ref)
    if not ids or any(set(other) != set(ref) for other in others):
        msg = "build ids must be non-empty and identical across all inputs"
        raise ValueError(msg)
    return ids


def _engine_g(trajectories_by_build: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """``g`` over builds of ``(C, S, T)`` channel series.

    Returns the pooled ``g`` per channel ``(C,)``, the per-build ``g`` maximised over
    channels ``(K,)`` (NaN for a constant build) and the shortest trajectory length.
    """
    trajectories = [b[:, s] for b in trajectories_by_build for s in range(b.shape[1])]
    owner = np.repeat(
        np.arange(len(trajectories_by_build)), [b.shape[1] for b in trajectories_by_build]
    )
    autocov = _trajectory_autocov(trajectories)
    pooled = autocov.pooled_g(np.arange(len(trajectories)))
    if not np.isfinite(pooled).all():
        msg = "a series is constant in every trajectory, or g is not finite"
        raise ValueError(msg)
    per_build = np.array(
        [
            np.fmax.reduce(autocov.pooled_g(np.flatnonzero(owner == k)))
            for k in range(len(trajectories_by_build))
        ]
    )
    return pooled, per_build, int(autocov.lengths.min())


def _scalar_builds(data: Mapping, ids: list) -> list[np.ndarray]:
    builds = []
    for build_id in ids:
        arr = np.asarray(data[build_id], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] < 1:
            msg = f"build {build_id!r}: series must be (T,) or (S, T), got {arr.shape}"
            raise ValueError(msg)
        if not np.isfinite(arr).all():
            msg = f"build {build_id!r}: series contains non-finite values"
            raise ValueError(msg)
        builds.append(arr)
    return builds


def compare_means(
    ref: Mapping, test: Mapping, *, contrast: str, margin: float
) -> EquivalenceResult:
    """Paired build-level comparison of the means of a scalar observable.

    ``ref`` and ``test`` map build id to ``(T,)`` or ``(S, T)`` series.
    """
    ids = _paired_build_ids(ref, test)
    engines = [_scalar_builds(ref, ids), _scalar_builds(test, ids)]
    summaries = [_engine_g([arr[None] for arr in builds]) for builds in engines]
    g = max(float(pooled.max()) for pooled, _, _ in summaries)
    sums = [np.array([[arr.size, arr.sum()] for arr in builds]) for builds in engines]
    within = np.array(
        [[np.sqrt(arr.var() * g / arr.size) for arr in builds] for builds in engines]
    )
    return _compare_sums(
        sums[0],
        sums[1],
        estimator=_mean_from_sums,
        contrast=contrast,
        margin=margin,
        g=g,
        min_length=min(length for _, _, length in summaries),
        per_build_g=np.array([per_build for _, per_build, _ in summaries]),
        within_build_se=within,
    )


# ---------------------------------------------------------------------------
# Static dielectric constant from dipoles (FR-4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DielectricEquivalenceResult(EquivalenceResult):
    """``EquivalenceResult`` for eps_0; the per-engine arrays are ordered (ref, test)."""

    n_eff: np.ndarray  # (2,) total frames / g
    mean_m_sq_ratio: np.ndarray  # (2,) |<M>|^2 / <|M|^2>


def _check_water_topology(
    n_atoms: int, charges: np.ndarray, water_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(charges (N,), indices (W, 3))`` of a pure water box, oxygen first."""
    charges = np.asarray(charges, dtype=np.float64)
    indices = np.asarray(water_indices)
    if indices.ndim != 2 or indices.shape[1] != 3 or not np.issubdtype(indices.dtype, np.integer):
        msg = f"water_indices must be integers of shape (W, 3), got {indices.shape}"
        raise ValueError(msg)
    if 3 * indices.shape[0] != n_atoms or not np.array_equal(
        np.sort(indices, axis=None), np.arange(n_atoms)
    ):
        msg = f"not a pure water box: {indices.shape[0]} waters do not cover {n_atoms} atoms once"
        raise ValueError(msg)
    if charges.shape != (n_atoms,) or not np.isfinite(charges).all():
        msg = f"charges must be finite with shape ({n_atoms},), got {charges.shape}"
        raise ValueError(msg)
    if np.any(np.abs(charges[indices].sum(axis=1)) > _MAX_NET_WATER_CHARGE):
        msg = "a water molecule has a net charge"
        raise ValueError(msg)
    if np.any(charges[indices[:, 0]] >= 0):
        msg = "the first index of every water must be the (negative) oxygen"
        raise ValueError(msg)
    return charges, indices


def water_box_dipoles(
    positions: np.ndarray,
    charges: np.ndarray,
    water_indices: np.ndarray,
    box: np.ndarray,
    *,
    chunk_frames: int = 256,
) -> np.ndarray:
    """Box dipole ``(T, 3)`` in e A of a pure water box, summed over whole molecules.

    ``positions`` is ``(T, N, 3)`` in A and ``box`` an orthorhombic ``(3,)`` or ``(T, 3)``.
    Each hydrogen is placed by its minimum-image displacement from its own oxygen, so
    atom-wrapped and molecule-whole input give the same result.
    """
    positions = np.asarray(positions)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        msg = f"positions must be (T, N, 3), got {positions.shape}"
        raise ValueError(msg)
    charges, indices = _check_water_topology(positions.shape[1], charges, water_indices)
    n_frames = positions.shape[0]
    box = np.asarray(box, dtype=np.float64)
    if box.shape not in ((3,), (n_frames, 3)):
        msg = f"box must be orthorhombic with shape (3,) or (T, 3), got {box.shape}"
        raise ValueError(msg)
    if not (np.isfinite(box).all() and np.all(box > 0)):
        msg = "box lengths must be finite and positive (orthorhombic)"
        raise ValueError(msg)
    box = np.broadcast_to(box, (n_frames, 3))

    out = np.empty((n_frames, 3))
    for start in range(0, n_frames, chunk_frames):
        chunk = slice(start, start + chunk_frames)
        pos = np.asarray(positions[chunk], dtype=np.float64)
        if not np.isfinite(pos).all():
            msg = "positions contain non-finite values"
            raise ValueError(msg)
        edges = box[chunk][:, None, None, :]
        delta = pos[:, indices[:, 1:]] - pos[:, indices[:, :1]]  # (t, W, 2, 3)
        delta -= edges * np.round(delta / edges)
        if np.any(np.sum(delta * delta, axis=-1) > _MAX_OH_DISTANCE**2):
            msg = f"an O-H distance exceeds {_MAX_OH_DISTANCE} A"
            raise ValueError(msg)
        out[chunk] = np.einsum("wh,twhd->td", charges[indices[:, 1:]], delta)
    return out


def _check_physical_constants(kT: float, coulomb_constant: float) -> None:
    """Refuse constants in the wrong units.

    A kT that is too large, or a Coulomb constant that is too small, drives both engines'
    eps towards 1 and their log ratio towards 0, which would read as ``equivalent``.
    """
    if not _KT_RANGE[0] <= kT <= _KT_RANGE[1]:
        msg = f"kT must be in kcal/mol within {_KT_RANGE}, got {kT} (a temperature in K?)"
        raise ValueError(msg)
    if not abs(coulomb_constant / _COULOMB_KCAL_A - 1.0) <= _COULOMB_REL_TOL:
        msg = (
            f"coulomb_constant must be {_COULOMB_KCAL_A} kcal A/(mol e^2), "
            f"got {coulomb_constant}"
        )
        raise ValueError(msg)


def dipole_sums(M: np.ndarray, volume: np.ndarray | float) -> np.ndarray:
    """Sufficient statistics ``(..., 6) = (n, sum Mx, sum My, sum Mz, sum |M|^2, sum V)``.

    ``M`` is ``(..., T, 3)`` and ``volume`` broadcasts to ``(..., T)``.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim < 2 or M.shape[-1] != 3:
        msg = f"M must be (..., T, 3), got {M.shape}"
        raise ValueError(msg)
    volume = np.broadcast_to(np.asarray(volume, dtype=np.float64), M.shape[:-1])
    if not (np.isfinite(M).all() and np.isfinite(volume).all()):
        msg = "dipoles or volumes contain non-finite values"
        raise ValueError(msg)
    n = np.full(M.shape[:-2], M.shape[-2], dtype=np.float64)
    total_m = M.sum(axis=-2)
    total_m_sq = np.sum(M * M, axis=(-1, -2))
    return np.concatenate(
        [n[..., None], total_m, total_m_sq[..., None], volume.sum(axis=-1)[..., None]], axis=-1
    )


def dielectric_from_sums(sums: np.ndarray, *, kT: float, coulomb_constant: float) -> np.ndarray:
    """``eps = 1 + 4 pi C (<|M|^2> - |<M>|^2) / (3 <V> kT)`` from :func:`dipole_sums`.

    ``C`` is in kcal A/(mol e^2), ``kT`` in kcal/mol, ``M`` in e A and ``V`` in A^3
    (conducting boundary conditions).
    """
    sums = np.asarray(sums, dtype=np.float64)
    if not (np.isfinite(sums).all() and np.isfinite(kT) and np.isfinite(coulomb_constant)):
        msg = "non-finite dipole sums or constants"
        raise ValueError(msg)
    if kT <= 0 or coulomb_constant <= 0:
        msg = f"kT and coulomb_constant must be positive, got {kT} and {coulomb_constant}"
        raise ValueError(msg)
    n = sums[..., 0]
    mean_m = sums[..., 1:4] / n[..., None]
    variance = sums[..., 4] / n - np.sum(mean_m * mean_m, axis=-1)
    mean_volume = sums[..., 5] / n
    return 1.0 + 4.0 * np.pi * coulomb_constant * variance / (3.0 * mean_volume * kT)


def _dipole_builds(M_by_build: Mapping, volume_by_build: Mapping, ids: list) -> list[tuple]:
    """Validate and return ``(M (S, T, 3), V (S, T))`` per build."""
    builds = []
    for build_id in ids:
        M = np.asarray(M_by_build[build_id], dtype=np.float64)
        if M.ndim == 2:
            M = M[None]
        if M.ndim != 3 or M.shape[0] < 1 or M.shape[-1] != 3:
            msg = f"build {build_id!r}: M must be (T, 3) or (S, T, 3), got {M.shape}"
            raise ValueError(msg)
        volume = np.asarray(volume_by_build[build_id], dtype=np.float64)
        if volume.shape not in ((), M.shape[1:2], M.shape[:2]):
            msg = f"build {build_id!r}: volume must be a scalar, (T,) or (S, T), got {volume.shape}"
            raise ValueError(msg)
        if not (np.isfinite(M).all() and np.isfinite(volume).all() and np.all(volume > 0)):
            msg = f"build {build_id!r}: non-finite dipoles or volumes, or volume <= 0"
            raise ValueError(msg)
        builds.append((M, np.broadcast_to(volume, M.shape[:2])))
    return builds


@dataclass(frozen=True)
class _DielectricEngine:
    """One engine's per-build sufficient statistics and correlation diagnostics."""

    sums: np.ndarray  # (K, 6)
    g: float  # largest pooled g over Mx, My, Mz, |M|^2
    per_build_g: np.ndarray  # (K,)
    min_length: int
    n_frames: int
    mean_m_sq_ratio: float


def _dielectric_engine(builds: list[tuple]) -> _DielectricEngine:
    channels = [
        np.concatenate([np.moveaxis(M, -1, 0), np.sum(M * M, axis=-1)[None]]) for M, _ in builds
    ]
    pooled, per_build, min_length = _engine_g(channels)
    sums = np.stack([dipole_sums(M, V).sum(axis=0) for M, V in builds])
    total = sums.sum(axis=0)
    mean_m = total[1:4] / total[0]
    return _DielectricEngine(
        sums=sums,
        g=float(pooled.max()),
        per_build_g=per_build,
        min_length=min_length,
        n_frames=int(total[0]),
        mean_m_sq_ratio=float(mean_m @ mean_m / (total[4] / total[0])),
    )


def _dielectric_within_se(
    builds: list[tuple], g: float, *, kT: float, coulomb_constant: float
) -> np.ndarray:
    out = []
    for M, V in builds:
        flat = M.reshape(-1, 3)
        fluct = np.sum((flat - flat.mean(axis=0)) ** 2, axis=-1)
        prefactor = 4.0 * np.pi * coulomb_constant / (3.0 * V.mean() * kT)
        out.append(prefactor * fluct.std() * np.sqrt(g / fluct.size))
    return np.array(out)


def compare_dielectric(
    M_ref: Mapping,
    M_test: Mapping,
    *,
    volume_ref: Mapping,
    volume_test: Mapping,
    kT: float,
    coulomb_constant: float,
    margin: float,
) -> DielectricEquivalenceResult:
    """Paired build-level comparison of eps_0 as ``ln(eps_test / eps_ref)``.

    ``M_ref`` / ``M_test`` map build id to ``(T, 3)`` or ``(S, T, 3)`` dipoles in e A; each
    volume maps build id to a scalar, ``(T,)`` or ``(S, T)`` in A^3. ``kT`` (kcal/mol) and
    ``coulomb_constant`` outside their physical ranges raise ``ValueError``.
    """
    _check_physical_constants(kT, coulomb_constant)
    ids = _paired_build_ids(M_ref, M_test, volume_ref, volume_test)
    builds = [_dipole_builds(M_ref, volume_ref, ids), _dipole_builds(M_test, volume_test, ids)]
    engines = [_dielectric_engine(b) for b in builds]
    g = max(e.g for e in engines)

    def estimator(sums: np.ndarray) -> np.ndarray:
        return dielectric_from_sums(sums, kT=kT, coulomb_constant=coulomb_constant)

    result = _compare_sums(
        engines[0].sums,
        engines[1].sums,
        estimator=estimator,
        contrast="log_ratio",
        margin=margin,
        g=g,
        min_length=min(e.min_length for e in engines),
        per_build_g=np.array([e.per_build_g for e in engines]),
        within_build_se=np.array(
            [_dielectric_within_se(b, g, kT=kT, coulomb_constant=coulomb_constant) for b in builds]
        ),
    )
    return DielectricEquivalenceResult(
        **vars(result),
        n_eff=np.array([e.n_frames / g for e in engines]),
        mean_m_sq_ratio=np.array([e.mean_m_sq_ratio for e in engines]),
    )
