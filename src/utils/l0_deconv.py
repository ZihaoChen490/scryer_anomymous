"""
Optional wrapper around FastLZeroSpikeInference (Jewell et al.) for per-trace L0 deconv.

Build the native extension from https://github.com/jewellsean/FastLZeroSpikeInference
(`cd python && ./make.sh`), then add the `python` directory to PYTHONPATH or set
environment variable FASTLZERO_PYTHON to that directory.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import median_filter

_fast_mod: Optional[Any] = None
_import_error: Optional[BaseException] = None


def _get_fast_module():
    global _fast_mod, _import_error
    if _fast_mod is not None:
        return _fast_mod
    if _import_error is not None:
        return None
    extra = os.environ.get("FASTLZERO_PYTHON", "").strip()
    if extra and os.path.isdir(extra) and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        from FastLZeroSpikeInference import fast as fast_mod

        _fast_mod = fast_mod
        return _fast_mod
    except BaseException as exc:
        _import_error = exc
        logging.warning(
            "FastLZeroSpikeInference not available (%s). Set FASTLZERO_PYTHON to the "
            "repo's `python` folder after running ./make.sh. See "
            "https://github.com/jewellsean/FastLZeroSpikeInference",
            exc,
        )
        return None


def l0_available() -> bool:
    return _get_fast_module() is not None


def _largest_odd_at_most(n: int) -> int:
    if n <= 0:
        return 1
    return n if n % 2 == 1 else n - 1


def allen_halflife_ms_from_genotype(genotype: str) -> float:
    g = (genotype or "").strip()
    if not g:
        return 315.0
    if "Cux2" in g and "Ai93" in g:
        return 239.0
    if "Emx1" in g and "Ai96" in g:
        return 436.0
    if "tetO" in g and "6s" in g:
        return 348.0
    if ("Ai94" in g) or ("Ai162" in g):
        return 649.0
    if "Emx1" in g and "Ai93" in g:
        return 315.0
    if "Ai93" in g:
        return 315.0
    warnings.warn(
        "Unknown genotype for Allen L0 halflife; using 315 ms (Allen default).",
        stacklevel=2,
    )
    return 315.0


def allen_gamma_from_halflife(halflife_ms: float, sample_rate_hz: float) -> float:
    hz = float(sample_rate_hz) if sample_rate_hz and sample_rate_hz > 0 else 30.0
    hl = float(halflife_ms) if halflife_ms and halflife_ms > 0 else 315.0
    return float(np.exp(-np.log(2) * 1000.0 / (hl * hz)))


def _allen_robust_std(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return float("nan")
    mad = float(np.median(np.abs(x - np.median(x))))
    return float(1.4826 * mad)


def _allen_noise_std(x: np.ndarray, filt_length: int = 31) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0 or np.any(np.isnan(x)):
        return float("nan")
    T = int(x.shape[0])
    fl = max(3, min(filt_length, _largest_odd_at_most(T)))
    if fl > T:
        fl = _largest_odd_at_most(T)
    if fl < 3:
        return float(np.std(x))
    x = x - median_filter(x, size=fl, mode="constant")
    x = x[x < 1.5 * np.abs(x.min())]
    if x.size == 0:
        return float("nan")
    rstd = _allen_robust_std(x)
    if not np.isfinite(rstd) or rstd <= 0:
        return float("nan")
    x = x[np.abs(x) < 2.5 * rstd]
    if x.size == 0:
        return float(rstd)
    return _allen_robust_std(x)


def allen_preprocess_dff_1d(
    corrected_fluorescence_1d: np.ndarray,
    median_filter_1: int = 5401,
    median_filter_2: int = 101,
) -> tuple[np.ndarray, float]:
    dff = np.copy(np.asarray(corrected_fluorescence_1d, dtype=np.float64).reshape(-1))
    T = dff.shape[0]
    if T < 5:
        sig = float(np.std(dff))
        if not np.isfinite(sig) or sig <= 0:
            sig = 1e-6
        return dff, sig
    mf1 = min(int(median_filter_1), _largest_odd_at_most(T))
    mf2 = min(int(median_filter_2), _largest_odd_at_most(T))
    mf1 = max(3, mf1)
    mf2 = max(3, mf2)
    sigma_f = _allen_noise_std(dff)
    if not np.isfinite(sigma_f) or sigma_f <= 0:
        sigma_f = 1e-6
    tf = median_filter(dff, size=mf1, mode="constant")
    dff -= tf
    denom = np.maximum(tf, sigma_f)
    dff /= denom
    sigma_dff = _allen_noise_std(dff)
    if not np.isfinite(sigma_dff) or sigma_dff <= 0:
        sigma_dff = 1e-6
    tf2 = median_filter(dff, size=mf2, mode="constant")
    tf2 = np.minimum(tf2, 2.5 * sigma_dff)
    dff -= tf2
    return dff, float(sigma_dff)


def _finite_float64_1d(a: np.ndarray) -> np.ndarray:
    """Replace non-finite entries so median / L0 never see NaN or inf (not magnitude clipping)."""
    out = np.asarray(a, dtype=np.float64).reshape(-1)
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _fit_to_spike_mag_vector(fit: Any, T: int) -> Optional[np.ndarray]:
    if not isinstance(fit, dict):
        return None
    pm = fit.get("pos_spike_mag")
    if pm is None:
        fast = _get_fast_module()
        if fast is not None:
            try:
                fit2 = fast.estimate_calcium(fit)
                if isinstance(fit2, dict):
                    fit = fit2
                    pm = fit.get("pos_spike_mag")
            except BaseException:
                pm = None
    if pm is None:
        return None
    pm = np.asarray(pm, dtype=np.float64).reshape(-1)
    if pm.size == T:
        return pm
    out = np.zeros(T, dtype=np.float64)
    spikes = np.asarray(fit.get("spikes", []), dtype=np.int64).reshape(-1)
    if spikes.size == 0:
        return out
    nsp = int(spikes.shape[0])
    for i in range(nsp):
        idx = int(spikes[i]) - 1
        if 0 <= idx < T:
            v = float(max(0.0, float(pm[i]) if i < pm.size else 0.0))
            if v > out[idx]:
                out[idx] = v
    return out


def _l0_arfpop_or_estimate(
    fast: Any,
    dff: np.ndarray,
    gamma: float,
    lam: float,
    constrain: bool,
    library_eps: float,
) -> Optional[dict]:
    """
    Wrap Jewell ``estimate_spikes`` (ARFPOP). The upstream API requires ``penalty > 0``;
    Allen-style bisection starts at ``lambda = 0``, which must not be passed through
    verbatim or the C++ DP can emit ``inf`` costs / ``BAD MIN ENV`` and abort.
    """
    y = np.ascontiguousarray(dff, dtype=np.float64)
    penalty = float(lam)
    if not np.isfinite(penalty) or penalty <= 0.0:
        penalty = float(np.finfo(np.float64).tiny)
    try:
        r = fast.estimate_spikes(
            y, float(gamma), penalty, bool(constrain), True, float(library_eps)
        )
    except BaseException as exc:
        logging.debug("L0 estimate_spikes failed: %s", exc)
        return None
    return r if isinstance(r, dict) else None


def _allen_bisection_spike_mag(
    fast: Any,
    dff: np.ndarray,
    gamma: float,
    noise_std: float,
    *,
    event_min_size: float,
    L0_constrain: bool,
    library_eps: float,
    max_its: int = 100,
    lam_eps: float = 1e-4,
    meta_out: Optional[Dict[str, Any]] = None,
) -> Optional[np.ndarray]:
    n = float(noise_std)
    if not np.isfinite(n) or n <= 0:
        n = 1e-6
    T = int(dff.shape[0])
    left = 0.0
    right = 1.0
    it_expand = 0
    while it_expand <= 20:
        it_expand += 1
        fit_r = _l0_arfpop_or_estimate(fast, dff, gamma, right, L0_constrain, library_eps)
        mag_r = _fit_to_spike_mag_vector(fit_r, T) if fit_r is not None else None
        if mag_r is None:
            return None
        nz_right = mag_r > 0
        if np.sum(nz_right) == 0:
            break
        right *= 2.0
    bracket_hi = float(right)
    if meta_out is not None:
        meta_out["lambda_bracket_hi"] = bracket_hi
        meta_out["event_min_size"] = float(event_min_size)
    it = 0
    while it <= max_its:
        it += 1
        if (right - left) < lam_eps:
            break
        mid = left + (right - left) / 2.0
        fit_l = _l0_arfpop_or_estimate(fast, dff, gamma, left, L0_constrain, library_eps)
        tmp_left = _fit_to_spike_mag_vector(fit_l, T)
        if tmp_left is None:
            return None
        nz_left = tmp_left > 0
        num_small_events_left = int(np.sum(tmp_left[nz_left] < n * event_min_size))
        if num_small_events_left == 0:
            if meta_out is not None:
                meta_out["lambda_penalty"] = float(left)
                meta_out["bisection_iters"] = int(it)
            return tmp_left.astype(np.float32, copy=False)
        fit_m = _l0_arfpop_or_estimate(fast, dff, gamma, mid, L0_constrain, library_eps)
        fit_rr = _l0_arfpop_or_estimate(
            fast, dff, gamma, right, L0_constrain, library_eps
        )
        tmp_mid = _fit_to_spike_mag_vector(fit_m, T)
        tmp_rr_m = _fit_to_spike_mag_vector(fit_rr, T)
        if tmp_mid is None or tmp_rr_m is None:
            break
        nz_mid = tmp_mid > 0
        nz_rr = tmp_rr_m > 0
        nem_mid = (
            int(np.sum(tmp_mid[nz_mid] < n * event_min_size))
            if np.sum(nz_mid) > 0
            else -(10**9)
        )
        if np.sign(nem_mid) == np.sign(num_small_events_left):
            left = mid
        else:
            right = mid
    fit_final = _l0_arfpop_or_estimate(fast, dff, gamma, left, L0_constrain, library_eps)
    out = _fit_to_spike_mag_vector(fit_final, T)
    if meta_out is not None and out is not None:
        meta_out["lambda_penalty"] = float(left)
        meta_out["bisection_iters"] = int(it)
    return out.astype(np.float32, copy=False) if out is not None else None


def l0_allen_style_dense_spike_amplitudes(
    normalized_trace_1d: np.ndarray,
    mu_1d: Optional[np.ndarray] = None,
    std_1d: Optional[np.ndarray] = None,
    channel_index: int = 0,
    *,
    sample_rate_hz: float,
    genotype: Optional[str] = None,
    halflife_ms: Optional[float] = None,
    event_min_size: float = 2.0,
    L0_constrain: bool = False,
    library_eps: float = 1e-4,
    return_meta: bool = False,
) -> Union[Optional[np.ndarray], Tuple[Optional[np.ndarray], Dict[str, Any]]]:
    """
    Allen-style L0 spike inference for a **short, already z-scored** trace.

    Allen's `dF/F + L0` pipeline is designed for full-session **raw** fluorescence
    (~50k+ samples). On a short prediction window (e.g. 96 samples) the Allen
    median-filter detrend collapses (``mode="constant"`` zero pad dominates the
    kernel) and the dF/F division blows up, which then makes the FastLZero DP emit
    ``inf`` / ``BAD MIN ENV``. We therefore **skip ``allen_preprocess_dff_1d``** on
    this short-window path and run L0 directly on the z-scored input, with:

      * ``gamma`` from genotype / halflife + sample rate (unchanged from Allen),
      * ``sigma`` from a robust local MAD estimate (~1 by construction since input
        is z-scored), and
      * Allen-style bisection on ``lambda`` enforcing
        ``no spikes smaller than event_min_size * sigma``.

    ``mu_1d`` / ``std_1d`` / ``channel_index`` are kept for backward compatibility
    with callers that used to inverse-z to raw fluorescence; they are **unused**
    here and may be ``None``.

    If ``return_meta`` is True, returns ``(dense, meta)`` where ``meta`` includes
    ``gamma``, ``halflife_ms``, ``sigma_dff`` (robust noise on z-scored input), and
    on success ``lambda_penalty`` / ``lambda_bracket_hi`` from bisection.
    """
    del mu_1d, std_1d  # retained in signature for back-compat; unused on short path
    meta: Dict[str, Any] = {}
    fast = _get_fast_module()
    if fast is None:
        return (None, meta) if return_meta else None
    y = _finite_float64_1d(normalized_trace_1d)
    T = int(y.shape[0])
    if T < 5:
        return (None, meta) if return_meta else None
    sigma = _allen_robust_std(y)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    hl = (
        float(halflife_ms)
        if halflife_ms is not None and float(halflife_ms) > 0
        else allen_halflife_ms_from_genotype(genotype or "")
    )
    gamma = allen_gamma_from_halflife(hl, sample_rate_hz)
    meta.update(
        {
            "halflife_ms": float(hl),
            "gamma": float(gamma),
            "sigma_dff": float(sigma),
            "sample_rate_hz": float(sample_rate_hz),
            "channel_index": int(channel_index),
        }
    )
    dense = _allen_bisection_spike_mag(
        fast,
        y,
        gamma,
        sigma,
        event_min_size=event_min_size,
        L0_constrain=L0_constrain,
        library_eps=library_eps,
        meta_out=meta if return_meta else None,
    )
    if return_meta:
        return dense, meta
    return dense


def l0_dense_spike_amplitudes(
    fluorescence_1d: np.ndarray,
    *,
    gam: float,
    penalty: float,
    constraint: bool = False,
    eps: float = 1e-4,
) -> Optional[np.ndarray]:
    """
    Run L0 AR(1) deconv on a 1D fluorescence trace; return a length-T vector of
    nonnegative spike amplitudes (zeros where no spike), comparable in spirit to
    stored ophys ``spike_amplitudes`` rasters.

    Returns None if the native library is not installed or the fit fails.
    """
    fast = _get_fast_module()
    if fast is None:
        return None
    y = np.asarray(fluorescence_1d, dtype=float)
    if y.ndim != 1:
        raise ValueError(f"expected 1D trace, got shape {y.shape}")
    if y.shape[0] < 3:
        return np.zeros_like(y, dtype=np.float32)
    try:
        fit = fast.estimate_spikes(
            y, float(gam), float(penalty), bool(constraint), True, float(eps)
        )
    except BaseException as exc:
        logging.debug("L0 estimate_spikes failed: %s", exc)
        return None
    if not isinstance(fit, dict):
        return None
    dat = np.asarray(fit.get("dat"), dtype=float).reshape(-1)
    T = dat.shape[0]
    out = np.zeros(T, dtype=np.float64)
    spikes = np.asarray(fit.get("spikes", []), dtype=np.int64).reshape(-1)
    mag = fit.get("pos_spike_mag", None)
    if mag is None:
        try:
            fit = fast.estimate_calcium(fit)
            mag = fit.get("pos_spike_mag", None)
        except BaseException:
            mag = None
    if mag is None:
        return None
    mag = np.asarray(mag, dtype=np.float64).reshape(-1)
    n = min(len(spikes), len(mag))
    for i in range(n):
        idx = int(spikes[i]) - 1
        if 0 <= idx < T:
            v = float(max(0.0, mag[i]))
            if v > out[idx]:
                out[idx] = v
    return out.astype(np.float32, copy=False)
