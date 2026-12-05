#!/usr/bin/env python3
"""Pure-NumPy audio matching & mastering utilities for Stage 4 & Stage 5.

Provides ITU-R BS.1770 integrated LUFS metering, lookahead peak limiting,
sound-end detection, 1/3-octave long-term spectrum & match EQ, and
Schroeder backward-integration RT60 estimation — with zero dependencies
beyond NumPy (optional `pyloudnorm` used if installed).
"""

from __future__ import annotations

import numpy as np

# Standard IEC 1/3-octave center frequencies from 31.5 Hz to 16 kHz
ONE_THIRD_OCT_BANDS_HZ = np.array(
    [
        31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
        200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0,
        1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
        8000.0, 10000.0, 12500.0, 16000.0,
    ],
    dtype=np.float64,
)


def ensure_2d(x: np.ndarray) -> np.ndarray:
    """Ensure audio array is float64 with shape (N, C)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    return arr


def _bs1770_k_weight_mag(freqs: np.ndarray) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting magnitude response (Stage 1 pre-filter shelf * Stage 2 RLB HPF).

    Uses exact analog prototype poles/zeros evaluated at s = j*2*pi*f so it is
    sample-rate independent and matches BS.1770 within <0.05 dB at 997 Hz.
    """
    w = 2.0 * np.pi * freqs
    s = 1j * w

    # Stage 1: high-frequency shelf (+3.99984385397 dB @ 1681.974450955533 Hz, Q=0.7071752369554196)
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    w0_1 = 2.0 * np.pi * 1681.974450955533
    q1 = 0.7071752369554196
    h1 = (vh * (s ** 2) + (vb * w0_1 / q1) * s + (w0_1 ** 2)) / (
        (s ** 2) + (w0_1 / q1) * s + (w0_1 ** 2)
    )

    # Stage 2: RLB 2nd-order high-pass (f0 = 38.13547087602444 Hz, Q = 0.5003270373238773)
    w0_2 = 2.0 * np.pi * 38.13547087602444
    q2 = 0.5003270373238773
    h2 = (s ** 2) / ((s ** 2) + (w0_2 / q2) * s + (w0_2 ** 2))

    return np.abs(h1 * h2)


def integrated_lufs(x: np.ndarray, sr: int) -> float:
    """Compute ITU-R BS.1770 integrated loudness (LUFS) for mono or multi-channel audio."""
    arr = ensure_2d(x)
    n_samples, n_ch = arr.shape
    if n_samples == 0 or float(np.max(np.abs(arr))) < 1e-12:
        return -70.0

    # Optional fast-path via pyloudnorm when installed and signal >= 0.4s
    if n_samples >= int(round(0.45 * sr)):
        try:
            import pyloudnorm as pyln  # type: ignore

            meter = pyln.Meter(sr)
            val = float(meter.integrated_loudness(arr if n_ch > 1 else arr[:, 0]))
            if np.isfinite(val):
                return val
        except Exception:
            pass

    # Pure-NumPy zero-phase frequency-domain BS.1770 K-weighting
    n_fft = 1 << (n_samples - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    k_mag = _bs1770_k_weight_mag(freqs)

    y = np.empty_like(arr)
    for ch in range(n_ch):
        sp = np.fft.rfft(arr[:, ch], n=n_fft)
        y[:, ch] = np.fft.irfft(sp * k_mag, n=n_fft)[:n_samples]

    block_len = max(1, int(round(0.400 * sr)))
    hop_len = max(1, int(round(0.100 * sr)))

    if n_samples < block_len:
        ch_pow = np.sum(np.mean(y ** 2, axis=0))
        return float(-0.691 + 10.0 * np.log10(max(ch_pow, 1e-12)))

    n_blocks = 1 + (n_samples - block_len) // hop_len
    # Compute cumulative channel power for O(N) block mean squares
    sq_sum = np.sum(y ** 2, axis=1)
    csum = np.concatenate(([0.0], np.cumsum(sq_sum)))
    starts = np.arange(n_blocks) * hop_len
    block_z = (csum[starts + block_len] - csum[starts]) / float(block_len)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_z, 1e-12))

    # Stage 1 absolute gate (-70 LUFS)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -70.0
    z_abs_mean = float(np.mean(block_z[abs_mask]))
    rel_thresh = -0.691 + 10.0 * np.log10(max(z_abs_mean, 1e-12)) - 10.0

    # Stage 2 relative gate (-10 LU)
    rel_mask = abs_mask & (block_lufs > rel_thresh)
    if not np.any(rel_mask):
        return float(-0.691 + 10.0 * np.log10(max(z_abs_mean, 1e-12)))
    z_final = float(np.mean(block_z[rel_mask]))
    return float(-0.691 + 10.0 * np.log10(max(z_final, 1e-12)))


def _sliding_max_1d(arr: np.ndarray, win: int) -> np.ndarray:
    """O(N) vectorized sliding-window maximum (forward lookahead of length `win`)."""
    n = len(arr)
    if win <= 1 or n == 0:
        return arr.copy()
    win = min(win, n)
    pad = (win - (n % win)) % win
    padded = np.pad(arr, (0, pad), mode="constant", constant_values=-np.inf)
    blocks = padded.reshape(-1, win)
    prefix = np.maximum.accumulate(blocks, axis=1)
    suffix = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1]
    out = np.empty(n, dtype=np.float64)
    # For index i, window [i, i + win - 1]: max(suffix[i], prefix[i + win - 1])
    suf_flat = suffix.ravel()
    pre_flat = prefix.ravel()
    # First n - win + 1 positions have full lookahead
    valid = n - win + 1
    out[:valid] = np.maximum(suf_flat[:valid], pre_flat[win - 1 : win - 1 + valid])
    if valid < n:
        # Tail positions: suffix up to end of array
        tail = np.maximum.accumulate(arr[valid:][::-1])[::-1]
        out[valid:] = tail
    return out


def apply_peak_limiter(
    x: np.ndarray,
    sr: int,
    ceiling_db: float = -1.0,
    attack_ms: float = 5.0,
    release_ms: float = 80.0,
    return_stats: bool = False,
    return_details: bool = False,
):
    """Transparent lookahead peak limiter that only reduces gain on transient overs.

    Preserves whole-track loudness instead of scaling the entire file down to a single spike.
    """
    was_1d = np.asarray(x).ndim == 1
    arr = ensure_2d(x)
    n_samples = arr.shape[0]
    if n_samples == 0:
        out = arr[:, 0] if was_1d else arr
        if return_details:
            return out, 0.0, 0.0, []
        return (out, 0.0) if return_stats else out

    ceiling = 10.0 ** (ceiling_db / 20.0)
    inst_peak = np.max(np.abs(arr), axis=1)
    if float(np.max(inst_peak)) <= ceiling:
        out = arr[:, 0].copy() if was_1d else arr.copy()
        if return_details:
            return out, 0.0, 0.0, []
        return (out, 0.0) if return_stats else out

    att_samp = max(1, int(round(attack_ms * 1e-3 * sr)))
    # Forward lookahead peak envelope
    la_peak = _sliding_max_1d(inst_peak, att_samp)
    g_target = np.minimum(1.0, ceiling / np.maximum(la_peak, 1e-12))

    # Downsampled release smoothing (2 ms hop) to avoid per-sample Python loops while staying smooth
    hop = max(1, int(round(0.002 * sr)))
    n_frames = (n_samples + hop - 1) // hop
    pad_len = n_frames * hop - n_samples
    g_frames = np.min(np.pad(g_target, (0, pad_len), mode="edge").reshape(n_frames, hop), axis=1)

    alpha_rel = float(np.exp(-hop / max(1.0, release_ms * 1e-3 * sr)))
    g_env_f = np.empty(n_frames, dtype=np.float64)
    cur = 1.0
    for i in range(n_frames):
        gt = float(g_frames[i])
        if gt < cur:
            cur = gt
        else:
            cur = alpha_rel * cur + (1.0 - alpha_rel) * gt
        g_env_f[i] = cur

    # Linearly upsample frame gain envelope & enforce strict hard ceiling on exact samples
    frame_centers = np.arange(n_frames, dtype=np.float64) * hop
    sample_idx = np.arange(n_samples, dtype=np.float64)
    g_smooth = np.interp(sample_idx, frame_centers, g_env_f)
    g_final = np.minimum(g_smooth, g_target)

    # Smooth attack ramp on g_final with unity-padded moving average (no 6.02 dB edge zero-pad artifact)
    if att_samp > 1:
        k = np.ones(att_samp, dtype=np.float64) / float(att_samp)
        pad_left = (att_samp - 1) // 2
        pad_right = att_samp - 1 - pad_left
        g_padded = np.pad(g_final, (pad_left, pad_right), mode="constant", constant_values=1.0)
        g_ramp = np.convolve(g_padded, k, mode="valid")
        g_final = np.minimum(g_ramp, np.minimum(1.0, ceiling / np.maximum(inst_peak, 1e-12)))

    out_2d = arr * g_final[:, None]
    gr_db_arr = -20.0 * np.log10(np.maximum(g_final, 1e-6))
    max_gr_db = float(np.max(gr_db_arr))
    out = out_2d[:, 0] if was_1d else out_2d
    if return_details:
        active_pct = float(100.0 * np.mean(gr_db_arr > 1.0))
        top_events = _extract_top_gr_events(gr_db_arr, sr, top_k=5, min_sep_sec=0.25)
        return out, max_gr_db, active_pct, top_events
    return (out, max_gr_db) if return_stats else out


def detect_sound_end(x: np.ndarray, sr: int, floor_db: float = -60.0) -> float:
    """Detect end of audible sound (seconds) using 50 ms stereo RMS frames."""
    arr = ensure_2d(x)
    n_samples = arr.shape[0]
    dur_s = n_samples / float(sr)
    if n_samples == 0:
        return 0.0

    frame_len = max(1, int(round(0.050 * sr)))
    n_frames = n_samples // frame_len
    if n_frames == 0:
        return dur_s

    trimmed = arr[: n_frames * frame_len].reshape(n_frames, frame_len, arr.shape[1])
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=(1, 2)))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))

    max_db = float(np.max(frame_db))
    if max_db < -95.0:
        return 0.0

    # Estimate noise floor from quietest ~0.5 s of frames (not 10% of song, which may be pp music)
    n_quiet = max(1, min(10, n_frames // 20))
    noise_floor_db = min(float(np.median(np.sort(frame_db)[:n_quiet])), max_db - 18.0)
    thresh_db = max(max_db + floor_db, noise_floor_db + 6.0)

    active = np.where(frame_db >= thresh_db)[0]
    if len(active) == 0:
        return dur_s
    last_idx = int(active[-1])
    return min(dur_s, (last_idx + 1) * (frame_len / float(sr)))


def long_term_spectrum_db(x: np.ndarray, sr: int, n_fft: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel-power-averaged Welch long-term spectrum aggregated to 1/3-octave bands (dB)."""
    arr = ensure_2d(x)
    n_samples, n_ch = arr.shape
    bands = ONE_THIRD_OCT_BANDS_HZ[ONE_THIRD_OCT_BANDS_HZ < 0.48 * sr]
    if n_samples < 64:
        return bands.copy(), np.full(len(bands), -120.0, dtype=np.float64)

    eff_fft = min(n_fft, n_samples)
    hop = max(1, eff_fft // 2)
    win = np.hanning(eff_fft)
    win_norm = float(np.sum(win ** 2)) + 1e-12

    n_frames = max(1, 1 + (n_samples - eff_fft) // hop)
    psd_acc = np.zeros(eff_fft // 2 + 1, dtype=np.float64)
    for idx in range(n_frames):
        s0 = idx * hop
        seg = arr[s0 : s0 + eff_fft]
        if len(seg) < eff_fft:
            seg = np.pad(seg, ((0, eff_fft - len(seg)), (0, 0)), mode="constant")
        frame_p = np.zeros_like(psd_acc)
        for ch in range(n_ch):
            sp = np.fft.rfft(seg[:, ch] * win, n=eff_fft)
            frame_p += (np.abs(sp) ** 2) / win_norm
        psd_acc += frame_p / float(n_ch)
    psd_mean = psd_acc / float(n_frames)

    freqs = np.fft.rfftfreq(eff_fft, 1.0 / float(sr))
    half_bw_ratio = 2.0 ** (1.0 / 6.0)
    band_db = np.full(len(bands), -120.0, dtype=np.float64)
    for i, fc in enumerate(bands):
        f_lo = fc / half_bw_ratio
        f_hi = fc * half_bw_ratio
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if np.any(mask):
            band_db[i] = 10.0 * float(np.log10(max(float(np.mean(psd_mean[mask])), 1e-18)))
    return bands.copy(), band_db


def design_match_eq(
    orig_db: np.ndarray,
    rend_db: np.ndarray,
    band_freqs: np.ndarray | None = None,
    strength: float = 0.7,
    max_boost_db: float = 3.0,
    max_cut_db: float = 24.0,
) -> np.ndarray:
    """Design smooth 1/3-octave match EQ gains (dB) aligned on 200-1000 Hz midrange."""
    o = np.asarray(orig_db, dtype=np.float64)
    r = np.asarray(rend_db, dtype=np.float64)
    n = len(o)
    if n == 0:
        return np.array([], dtype=np.float64)

    if band_freqs is not None and len(band_freqs) == n:
        bf = np.asarray(band_freqs, dtype=np.float64)
        mid_mask = (bf >= 200.0) & (bf <= 1000.0)
    else:
        bf = ONE_THIRD_OCT_BANDS_HZ[:n]
        mid_mask = (bf >= 200.0) & (bf <= 1000.0)

    diff = o - r
    if np.any(mid_mask):
        diff = diff - float(np.mean(diff[mid_mask]))

    raw_gains = np.clip(diff * float(strength), -float(max_cut_db), float(max_boost_db))
    if n >= 3:
        padded = np.pad(raw_gains, (1, 1), mode="edge")
        smoothed = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
    else:
        smoothed = raw_gains
    return np.clip(smoothed, -float(max_cut_db), float(max_boost_db))


def apply_eq_fft(
    x: np.ndarray,
    sr: int,
    band_freqs: np.ndarray,
    gains_db: np.ndarray,
) -> np.ndarray:
    """Apply zero-phase match EQ per channel by log-frequency interpolation in FFT domain."""
    was_1d = np.asarray(x).ndim == 1
    arr = ensure_2d(x)
    n_samples, n_ch = arr.shape
    if n_samples == 0 or len(band_freqs) == 0:
        return arr[:, 0].copy() if was_1d else arr.copy()

    # Symmetric zero-padding prevents circular wrap-around of the non-causal zero-phase EQ
    # kernel (which otherwise leaks track-ending tail energy back into t=0.0s).
    pad = min(n_samples, max(2048, int(round(0.25 * float(sr)))))
    padded_len = n_samples + 2 * pad
    n_fft = 1 << (padded_len - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    log_bands = np.log2(np.maximum(np.asarray(band_freqs, dtype=np.float64), 1.0))
    log_freqs = np.log2(np.maximum(freqs, 1.0))
    interp_db = np.interp(log_freqs, log_bands, np.asarray(gains_db, dtype=np.float64))
    interp_db[0] = 0.0  # preserve DC
    gain_lin = 10.0 ** (interp_db / 20.0)

    out = np.empty_like(arr)
    for ch in range(n_ch):
        padded = np.pad(arr[:, ch], (pad, pad), mode="constant")
        sp = np.fft.rfft(padded, n=n_fft)
        out[:, ch] = np.fft.irfft(sp * gain_lin, n=n_fft)[pad : pad + n_samples]
    return out[:, 0] if was_1d else out


def estimate_decay_rate(
    x: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    band: tuple[float, float] = (400.0, 1500.0),
    min_len: float = 1.0,
) -> tuple[float, float] | None:
    """Estimate reverb tail decay rate (dB/s) and R^2 via Schroeder backward integration.

    Returns `(slope_db_per_sec, r2)` where `slope_db_per_sec < 0`, or `None` if
    the tail is shorter than `min_len` s or linear fit R^2 < 0.8.
    """
    if (t_end - t_start) < min_len:
        return None
    arr = ensure_2d(x)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(arr.shape[0], int(round(t_end * sr)))
    seg = arr[i0:i1]
    if seg.shape[0] < int(round(min_len * sr)):
        return None

    # Bandpass filter in frequency domain per channel
    n_seg, n_ch = seg.shape
    n_fft = 1 << (n_seg - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    bp_mask = ((freqs >= band[0]) & (freqs <= band[1])).astype(np.float64)

    bp = np.empty_like(seg)
    for ch in range(n_ch):
        sp = np.fft.rfft(seg[:, ch], n=n_fft)
        bp[:, ch] = np.fft.irfft(sp * bp_mask, n=n_fft)[:n_seg]

    # 10 ms frames for short release windows (min_len < 1.0s), 20 ms frames for longer tails
    frame_sec = 0.010 if min_len < 1.0 else 0.020
    frame_len = max(1, int(round(frame_sec * sr)))
    n_frames = n_seg // frame_len
    if n_frames < max(8, int(round(min_len / frame_sec)) - 2):
        return None
    frames = bp[: n_frames * frame_len].reshape(n_frames, frame_len, n_ch)
    frame_e = np.sum(frames ** 2, axis=(1, 2))
    edc = np.cumsum(frame_e[::-1])[::-1]
    if edc[0] <= 1e-18:
        return None
    edc_db = 10.0 * np.log10(np.maximum(edc / edc[0], 1e-12))
    times = np.arange(n_frames, dtype=np.float64) * (frame_len / float(sr))

    # Linear fit on -5 dB to -25 dB decay region
    fit_mask = (edc_db <= -5.0) & (edc_db >= -25.0)
    if int(np.sum(fit_mask)) < 5:
        return None
    t_fit = times[fit_mask]
    y_fit = edc_db[fit_mask]
    t_mean = float(np.mean(t_fit))
    y_mean = float(np.mean(y_fit))
    denom = float(np.sum((t_fit - t_mean) ** 2))
    if denom <= 1e-12:
        return None
    slope = float(np.sum((t_fit - t_mean) * (y_fit - y_mean)) / denom)
    if slope >= -0.1:
        return None
    y_pred = y_mean + slope * (t_fit - t_mean)
    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - y_mean) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
    if r2 < 0.8:
        return None
    return float(slope), float(r2)


def _extract_top_gr_events(
    gr_db_arr: np.ndarray,
    sr: int,
    top_k: int = 5,
    min_sep_sec: float = 0.25,
) -> list[dict]:
    """Return top `top_k` gain-reduction peaks separated by at least `min_sep_sec`."""
    if len(gr_db_arr) == 0 or float(np.max(gr_db_arr)) <= 0.1:
        return []
    # Downsample to 20 ms max-pooled frames for fast peak extraction
    hop = max(1, int(round(0.020 * sr)))
    n_f = len(gr_db_arr) // hop
    if n_f == 0:
        idx = int(np.argmax(gr_db_arr))
        return [{"time_sec": round(idx / float(sr), 3), "gr_db": round(float(gr_db_arr[idx]), 2)}]
    f_max = np.max(gr_db_arr[: n_f * hop].reshape(n_f, hop), axis=1)
    order = np.argsort(f_max)[::-1]
    events: list[dict] = []
    min_sep_f = max(1, int(round(min_sep_sec / 0.020)))
    chosen_f: list[int] = []
    for fi in order:
        if float(f_max[fi]) <= 0.1:
            break
        if any(abs(int(fi) - c) < min_sep_f for c in chosen_f):
            continue
        chosen_f.append(int(fi))
        s0 = int(fi) * hop
        s1 = min(len(gr_db_arr), s0 + hop)
        exact_i = s0 + int(np.argmax(gr_db_arr[s0:s1]))
        events.append({"time_sec": round(exact_i / float(sr), 3), "gr_db": round(float(gr_db_arr[exact_i]), 2)})
        if len(events) >= top_k:
            break
    return events


def _normalize_cc64_events(cc64_events, rate: int = 48000) -> list[tuple[float, int]]:
    """Normalize CC64 events from either `(t_sec, val)` tuples or Stage-4 controller dicts."""
    out: list[tuple[float, int]] = []
    for ev in cc64_events or ():
        if isinstance(ev, dict):
            if int(ev.get("controller", 64)) != 64:
                continue
            t_s = float(ev["sample"]) / float(rate) if "sample" in ev else float(ev.get("time_sec", 0.0))
            out.append((t_s, int(ev.get("value", 0))))
        elif len(ev) >= 2:
            out.append((float(ev[0]), int(ev[1])))
    out.sort(key=lambda x: x[0])
    return out


def compute_cc64_down_ratio(cc64_events, total_dur_sec: float, rate: int = 48000) -> float:
    """Compute fraction of `total_dur_sec` during which CC64 sustain pedal is pressed (>= 64)."""
    if total_dur_sec <= 1e-3:
        return 0.0
    evs = _normalize_cc64_events(cc64_events, rate=rate)
    if not evs:
        return 0.0
    down_t: float | None = None
    total_down = 0.0
    for t_s, val in evs:
        t_c = max(0.0, min(total_dur_sec, t_s))
        if val >= 64:
            if down_t is None:
                down_t = t_c
        else:
            if down_t is not None:
                total_down += max(0.0, t_c - down_t)
                down_t = None
    if down_t is not None:
        total_down += max(0.0, total_dur_sec - down_t)
    return float(np.clip(total_down / total_dur_sec, 0.0, 1.0))


def find_clean_release_windows(
    notes,
    cc64_events,
    min_gap: float = 0.5,
    rate: int = 48000,
) -> list[tuple[float, float]]:
    """Find clean pedal-release windows `(t, t + gap)` where strings are damped and room tail rings.

    Conditions at CC64 release timestamp `t` (value < 64):
      1. No note is still held past `t` (`st <= t + 0.015` and `et > t + 0.015`).
      2. No new note onset and no new CC64 press (>= 64) occurs within `[t, t + min_gap]`.
    """
    evs = _normalize_cc64_events(cc64_events, rate=rate)
    if not evs:
        return []
    note_spans = [(float(n["st"]), float(n["et"])) for n in notes]
    note_onsets = sorted(st for st, _ in note_spans)
    press_times = sorted(t for t, v in evs if v >= 64)

    windows: list[tuple[float, float]] = []
    was_down = False
    for t_rel, val in evs:
        if val >= 64:
            was_down = True
            continue
        if not was_down:
            continue
        was_down = False

        # Check all sounding notes have already released by t_rel
        still_held = any((st <= t_rel + 0.015) and (et > t_rel + 0.015) for st, et in note_spans)
        if still_held:
            continue

        # Find next note onset and next pedal press strictly after t_rel
        nxt_note = next((st for st in note_onsets if st > t_rel + 0.015), None)
        nxt_press = next((tp for tp in press_times if tp > t_rel + 0.015), None)
        candidates = [x for x in (nxt_note, nxt_press) if x is not None]
        if candidates:
            t_next = min(candidates)
            gap = t_next - t_rel
        else:
            gap = 3.0
        if gap >= min_gap:
            windows.append((t_rel, t_rel + min(gap, 4.0)))
    return windows


def estimate_room_rt60(
    orig: np.ndarray,
    dry: np.ndarray,
    sr: int,
    windows: list[tuple[float, float]],
    band: tuple[float, float] = (300.0, 2000.0),
    sr_orig: int | None = None,
) -> float | None:
    """Estimate pure room RT60 from clean pedal-release windows where orig decays >30% slower than dry.

    Requires at least 3 valid windows (both R^2 >= 0.8 and |D_o| < 0.7 * |D_d|); otherwise returns None.
    """
    if len(windows) < 3:
        return None
    sro = int(sr_orig) if sr_orig is not None else int(sr)
    rt60_vals: list[float] = []
    for t0, t1 in windows:
        res_o = estimate_decay_rate(orig, sro, t0, t1, band=band, min_len=0.5)
        res_d = estimate_decay_rate(dry, sr, t0, t1, band=band, min_len=0.5)
        if res_o is None or res_d is None:
            continue
        d_o, _ = res_o
        d_d, _ = res_d
        if abs(d_o) < 0.7 * abs(d_d):
            rt60_vals.append(60.0 / abs(d_o))
    if len(rt60_vals) < 3:
        return None
    return float(np.median(rt60_vals))


def estimate_rt60_ending_diff(
    orig: np.ndarray,
    dry: np.ndarray,
    sr_orig: int,
    sr_dry: int,
    t_start: float,
    t_end: float,
    band: tuple[float, float] = (400.0, 1500.0),
) -> tuple[float, str, float | None, float | None]:
    """Fallback RT60 estimator comparing orig vs dry decay rate on the ending chord.

    Returns `(rt60_used, rt60_source, rt60_est, decay_rate_orig_db_s)`.
    If |D_o| < 0.7 * |D_d|, uses 60/|D_o| clipped to [1.2, 3.5]; otherwise dry tail is already
    long enough and returns rt60_used=1.5 (`source='ending_diff'`).
    """
    res_o = estimate_decay_rate(orig, sr_orig, t_start, t_end, band=band, min_len=1.0)
    res_d = estimate_decay_rate(dry, sr_dry, t_start, t_end, band=band, min_len=1.0)
    if res_o is not None and res_d is not None:
        d_o, _ = res_o
        d_d, _ = res_d
        rt_est = 60.0 / abs(d_o)
        if abs(d_o) < 0.7 * abs(d_d):
            return float(np.clip(rt_est, 1.2, 3.5)), "ending_diff", float(rt_est), float(d_o)
        return 1.5, "ending_diff", float(rt_est), float(d_o)
    if res_o is not None:
        d_o, _ = res_o
        rt_est = 60.0 / abs(d_o)
        return float(np.clip(rt_est, 1.2, 3.5)), "ending_diff", float(rt_est), float(d_o)
    return 2.0, "default", None, None


def _bandpass_2d(sig: np.ndarray, sr: int, band: tuple[float, float]) -> np.ndarray:
    arr = ensure_2d(sig)
    n_s, n_ch = arr.shape
    if n_s == 0:
        return arr.copy()
    n_fft = 1 << (n_s - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    mask = ((freqs >= band[0]) & (freqs <= band[1])).astype(np.float64)
    out = np.empty_like(arr)
    for ch in range(n_ch):
        out[:, ch] = np.fft.irfft(np.fft.rfft(arr[:, ch], n=n_fft) * mask, n=n_fft)[:n_s]
    return out


def select_c50_onsets(
    notes,
    cc64_events,
    sig: np.ndarray,
    sr: int,
    n_max: int = 30,
    rate: int = 48000,
    min_onsets: int = 8,
) -> list[float]:
    """Select isolated onset clusters with >= 12 dB pre-onset contrast for C50 clarity measurement.

    Prioritizes pedal-up onsets; returns empty list if fewer than `min_onsets` qualify.
    """
    if not notes or len(sig) == 0:
        return []
    arr = ensure_2d(sig)
    dur_s = arr.shape[0] / float(sr)
    pow_sum = np.sum(arr ** 2, axis=1)

    # Cluster notes within 35 ms
    onsets_sorted = sorted(float(n["st"]) for n in notes)
    clusters: list[float] = []
    for t_s in onsets_sorted:
        if not clusters or (t_s - clusters[-1]) > 0.035:
            clusters.append(t_s)

    evs = _normalize_cc64_events(cc64_events, rate=rate)

    def _is_pedal_down(t_q: float) -> bool:
        down = False
        for t_e, val in evs:
            if t_e > t_q:
                break
            down = val >= 64
        return down

    up_cands: list[float] = []
    down_cands: list[float] = []
    for idx, tc in enumerate(clusters):
        if tc < 0.12 or tc + 0.36 > dur_s:
            continue
        if idx > 0 and (tc - clusters[idx - 1]) < 0.40:
            continue
        if idx + 1 < len(clusters) and (clusters[idx + 1] - tc) < 0.35:
            continue

        i_pre0 = max(0, int(round((tc - 0.100) * sr)))
        i_pre1 = max(i_pre0 + 1, int(round(tc * sr)))
        i_ear1 = min(len(pow_sum), int(round((tc + 0.050) * sr)))
        e_pre = float(np.mean(pow_sum[i_pre0:i_pre1]))
        e_ear = float(np.mean(pow_sum[i_pre1:i_ear1])) if i_ear1 > i_pre1 else 0.0
        if e_ear <= 1e-12:
            continue
        contrast_db = 10.0 * float(np.log10(e_ear / max(e_pre, 1e-18)))
        if contrast_db < 12.0:
            continue
        if _is_pedal_down(tc):
            down_cands.append(tc)
        else:
            up_cands.append(tc)

    selected = (up_cands + down_cands)[:n_max]
    if len(selected) < min_onsets:
        return []
    return selected


def c50_db(
    sig: np.ndarray,
    sr: int,
    onsets: list[float],
    band: tuple[float, float] = (200.0, 2000.0),
) -> float:
    """Compute median C50-like clarity ratio: 10*log10(E[0, 50ms] / E[100, 350ms]) in `band`."""
    if not onsets or len(sig) == 0:
        return 0.0
    bp = _bandpass_2d(sig, sr, band)
    pow_sum = np.sum(bp ** 2, axis=1)
    vals: list[float] = []
    n_s = len(pow_sum)
    for tc in onsets:
        i0 = max(0, int(round(tc * sr)))
        i_50 = min(n_s, int(round((tc + 0.050) * sr)))
        i_100 = min(n_s, int(round((tc + 0.100) * sr)))
        i_350 = min(n_s, int(round((tc + 0.350) * sr)))
        if i_50 <= i0 or i_350 <= i_100:
            continue
        e_early = float(np.sum(pow_sum[i0:i_50]))
        e_late = float(np.sum(pow_sum[i_100:i_350]))
        vals.append(10.0 * float(np.log10(max(e_early, 1e-18) / max(e_late, 1e-18))))
    return float(np.median(vals)) if vals else 0.0


def search_optimal_wet_mix(
    dry_sig: np.ndarray,
    wet_sig: np.ndarray,
    sr: int,
    onsets: list[float],
    c50_orig_db: float,
    cc64_down_ratio: float = 0.0,
    pedal_style: str = "legato_harmonic",
    band: tuple[float, float] = (200.0, 2000.0),
) -> tuple[float, float, float]:
    """Closed-loop search over w in [0.04, 0.24] (step 0.01) matching C50 to `c50_orig_db`.

    Returns `(best_w, c50_dry_db, c50_render_db)`.
    """
    dry_2d = ensure_2d(dry_sig)
    wet_2d = ensure_2d(wet_sig)
    n_min = min(dry_2d.shape[0], wet_2d.shape[0])
    dry_2d = dry_2d[:n_min]
    wet_2d = wet_2d[:n_min]

    if not onsets:
        w_fb = 0.06 if pedal_style == "dry_articulated" else 0.14
        return w_fb, 0.0, 0.0

    # Bandpass dry & wet ONCE so evaluating all candidate w values is O(len(onsets))
    dry_bp = _bandpass_2d(dry_2d, sr, band)
    wet_bp = _bandpass_2d(wet_2d, sr, band)

    def _c50_from_bp(bp: np.ndarray) -> float:
        p = np.sum(bp ** 2, axis=1)
        vals = []
        for tc in onsets:
            i0 = max(0, int(round(tc * sr)))
            i_50 = min(n_min, int(round((tc + 0.050) * sr)))
            i_100 = min(n_min, int(round((tc + 0.100) * sr)))
            i_350 = min(n_min, int(round((tc + 0.350) * sr)))
            if i_50 <= i0 or i_350 <= i_100:
                continue
            vals.append(10.0 * float(np.log10(max(float(np.sum(p[i0:i_50])), 1e-18) / max(float(np.sum(p[i_100:i_350])), 1e-18))))
        return float(np.median(vals)) if vals else 0.0

    c50_dry = _c50_from_bp(dry_bp)
    if pedal_style == "dry_articulated" or c50_dry <= c50_orig_db:
        w_fixed = 0.06
        dg = float(np.sqrt(max(0.0, 1.0 - w_fixed * w_fixed)))
        c50_fixed = _c50_from_bp(dg * dry_bp + w_fixed * wet_bp)
        return w_fixed, c50_dry, c50_fixed

    w_max = 0.20 if cc64_down_ratio > 0.70 else 0.24
    best_w = 0.04
    best_c50 = c50_dry
    best_err = float("inf")
    w_steps = np.round(np.arange(0.04, w_max + 1e-9, 0.01), 2)
    for w_val in w_steps:
        w = float(w_val)
        dg = float(np.sqrt(max(0.0, 1.0 - w * w)))
        c_val = _c50_from_bp(dg * dry_bp + w * wet_bp)
        err = abs(c_val - c50_orig_db)
        if err < best_err:
            best_err = err
            best_w = w
            best_c50 = c_val
    return best_w, c50_dry, best_c50


def spectral_rolloff_hz(band_freqs: np.ndarray, band_db: np.ndarray, pct: float = 0.95) -> float:
    """Compute frequency (Hz) below which `pct` of spectral power lies from 1/3-oct bands."""
    bf = np.asarray(band_freqs, dtype=np.float64)
    p = 10.0 ** (np.asarray(band_db, dtype=np.float64) / 10.0)
    tot = float(np.sum(p))
    if len(bf) == 0 or tot <= 1e-18:
        return 2600.0
    cdf = np.cumsum(p) / tot
    idx = int(np.searchsorted(cdf, pct))
    return float(bf[min(idx, len(bf) - 1)])


def spectral_centroid_hz(x: np.ndarray, sr: int, n_fft: int = 4096) -> float:
    """Compute median frame spectral centroid (Hz) across active audio frames."""
    arr = ensure_2d(x)
    n_s, n_ch = arr.shape
    if n_s < 256:
        return 0.0
    eff = min(n_fft, n_s)
    hop = max(1, eff // 2)
    win = np.hanning(eff)
    freqs = np.fft.rfftfreq(eff, 1.0 / float(sr))
    n_f = max(1, 1 + (n_s - eff) // hop)
    centroids: list[float] = []
    frame_e: list[float] = []
    for i in range(n_f):
        s0 = i * hop
        seg = arr[s0 : s0 + eff]
        if len(seg) < eff:
            seg = np.pad(seg, ((0, eff - len(seg)), (0, 0)), mode="constant")
        mag_acc = np.zeros(eff // 2 + 1, dtype=np.float64)
        for ch in range(n_ch):
            mag_acc += np.abs(np.fft.rfft(seg[:, ch] * win, n=eff)) ** 2
        mag = np.sqrt(mag_acc / float(n_ch))
        e = float(np.sum(mag))
        frame_e.append(e)
        if e > 1e-9:
            centroids.append(float(np.sum(freqs * mag) / e))
        else:
            centroids.append(0.0)
    if not frame_e:
        return 0.0
    e_arr = np.asarray(frame_e, dtype=np.float64)
    c_arr = np.asarray(centroids, dtype=np.float64)
    active = e_arr >= (0.05 * float(np.max(e_arr)))
    return float(np.median(c_arr[active])) if np.any(active) else float(np.median(c_arr))


def bar_rms_correlation(
    orig: np.ndarray,
    sr_orig: int,
    rend: np.ndarray,
    sr_rend: int,
    tempo_map,
    max_bar: int,
) -> float:
    """Compute Pearson correlation of per-bar stereo RMS (dB) between orig and rend."""
    o_2d = ensure_2d(orig)
    r_2d = ensure_2d(rend)
    o_vals: list[float] = []
    r_vals: list[float] = []
    for m in range(0, max_bar + 1):
        t0, t1 = tempo_map.bar_bounds_sec(m)
        t0 = max(0.0, float(t0))
        t1 = float(t1)
        if t1 <= t0 + 0.05:
            continue
        oi0, oi1 = int(t0 * sr_orig), min(o_2d.shape[0], int(t1 * sr_orig))
        ri0, ri1 = int(t0 * sr_rend), min(r_2d.shape[0], int(t1 * sr_rend))
        if oi1 <= oi0 or ri1 <= ri0:
            continue
        o_db = 10.0 * float(np.log10(max(float(np.mean(o_2d[oi0:oi1] ** 2)), 1e-12)))
        r_db = 10.0 * float(np.log10(max(float(np.mean(r_2d[ri0:ri1] ** 2)), 1e-12)))
        if o_db > -65.0 and r_db > -65.0:
            o_vals.append(o_db)
            r_vals.append(r_db)
    if len(o_vals) < 3:
        return 0.0
    c = np.corrcoef(o_vals, r_vals)[0, 1]
    return float(c) if np.isfinite(c) else 0.0
