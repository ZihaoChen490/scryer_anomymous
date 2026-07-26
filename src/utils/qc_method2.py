import numpy as np


def method2_qc_flags_np(
    forecast: np.ndarray,
    baseline_context: np.ndarray,
    *,
    baseline_k: int = 6,
    bin1_max: float = 0.4,
    bin2_max: float = 1.2,
    bin1_k: float = 4.5,
    bin2_k: float = 3.5,
    small_var_max: float = 0.1,
    small_peak_min: float = 1.5,
):
    """
    Method2 QC used by mice train/eval:
      1) classify active channel by variance-bin + peak rule
      2) decay check by comparing baseline peak vs forecast peak
      3) good = active and not decay

    Args:
      forecast: 1D forecast sequence [pred_len]
      baseline_context: 1D context sequence used for baseline peak
    """
    series = np.asarray(forecast, dtype=np.float32).reshape(-1)
    baseline = np.asarray(baseline_context, dtype=np.float32).reshape(-1)
    if series.size == 0:
        return False, False, False

    v = float(np.var(series))
    sigma = float(np.sqrt(max(v, 1e-12)))
    p_peak = float(np.max(series)) if series.size else 0.0

    bin0 = v < small_var_max
    bin1 = v < bin1_max
    bin2 = (v >= bin1_max) and (v < bin2_max)
    bin3 = v >= bin2_max
    is_active = bool(
        (bin0 and (p_peak >= small_peak_min))
        or ((not bin0) and bin1 and (p_peak >= (bin1_k * sigma)))
        or (bin2 and (p_peak >= (bin2_k * sigma)))
        or bin3
    )
    if not is_active:
        return False, False, False

    k = max(1, min(int(baseline_k), int(baseline.size))) if baseline.size else 0
    baseline_tail = baseline[-k:] if k > 0 else baseline
    head = series[:2] if series.size >= 2 else series
    baseline_block = (
        np.concatenate([baseline_tail, head]) if head.size else baseline_tail
    )
    b_peak = float(np.max(baseline_block)) if baseline_block.size else 0.0
    is_decay = bool(b_peak > p_peak)
    is_good = bool(is_active and (not is_decay))
    return is_good, is_active, is_decay


def method2_qc_good_np(
    forecast: np.ndarray,
    baseline_context: np.ndarray,
    **kwargs,
) -> bool:
    return bool(method2_qc_flags_np(forecast, baseline_context, **kwargs)[0])


def zfish_event_qc_np(
    forecast: np.ndarray,
    baseline_context: "np.ndarray | None" = None,
    *,
    fallback_k: float = 1.5,
    gam: float = 0.95,
    penalty: float = 1.0,
    constraint: bool = False,
    baseline_k: int = 6,
) -> "tuple[bool, int]":
    """
    Event-based QC for zebrafish spike — no three-bin logic.

    Primary: L0 AR(1) deconv via FastLZeroSpikeInference (if installed).
    Fallback: peak > fallback_k * sigma on the forecast window.

    Decay filter (same logic as mice method2):
      build baseline_block = last baseline_k frames of context + first 2 frames of forecast.
      if max(baseline_block) > forecast_peak → the event already peaked in context → decay → negative.

    Returns (is_good, peak_idx).  is_good = is_event and not is_decay.
    """
    trace = np.asarray(forecast, dtype=np.float64).reshape(-1)
    if trace.size == 0:
        return False, -1

    is_event = False
    peak_idx = int(np.argmax(trace)) if trace.size else 0

    try:
        from src.utils.l0_deconv import l0_available, l0_dense_spike_amplitudes
        if l0_available() and trace.size >= 3:
            amps = l0_dense_spike_amplitudes(
                trace, gam=gam, penalty=penalty, constraint=constraint
            )
            if amps is not None:
                is_event = bool(np.any(amps > 0))
                peak_idx = int(np.argmax(amps)) if is_event else int(np.argmax(trace))
    except ImportError:
        pass

    if not is_event:
        # Fallback: peak > fallback_k * sigma
        sigma = float(np.std(trace)) + 1e-6
        peak_idx = int(np.argmax(trace))
        is_event = bool(float(trace[peak_idx]) > fallback_k * sigma)

    if not is_event:
        return False, peak_idx

    # Decay filter: event peaked in context window, forecast is just residual decay
    if baseline_context is not None:
        ctx = np.asarray(baseline_context, dtype=np.float64).reshape(-1)
        k = max(1, min(int(baseline_k), int(ctx.size))) if ctx.size > 0 else 0
        ctx_tail = ctx[-k:] if k > 0 else ctx
        head = trace[:2] if trace.size >= 2 else trace
        baseline_block = np.concatenate([ctx_tail, head]) if head.size else ctx_tail
        b_peak = float(np.max(baseline_block)) if baseline_block.size else 0.0
        f_peak = float(trace[peak_idx])
        if b_peak > f_peak:
            return False, peak_idx  # decay → negative

    return True, peak_idx
