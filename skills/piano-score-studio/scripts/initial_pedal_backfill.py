"""Stage 4 acoustic-gated Initial Sustain Pedal Backfill (PR #43)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _compute_cc64_down_ratio_local(
    cc64_events: Sequence[tuple[float, int]],
    total_dur_sec: float,
) -> float:
    """Fraction of total duration during which CC64 >= 64."""
    if not cc64_events or total_dur_sec <= 1e-6:
        return 0.0
    down_sec = 0.0
    is_down = False
    down_start = 0.0
    for t, val in cc64_events:
        t_c = max(0.0, min(float(total_dur_sec), float(t)))
        if val >= 64 and not is_down:
            is_down = True
            down_start = t_c
        elif val < 64 and is_down:
            down_sec += max(0.0, t_c - down_start)
            is_down = False
    if is_down:
        down_sec += max(0.0, float(total_dur_sec) - down_start)
    return float(down_sec / max(float(total_dur_sec), 1e-6))


def backfill_initial_sustain_pedal(
    notes: Sequence[dict],
    real_pedals: list[dict],
    orig_audio: np.ndarray,
    sr_orig: int,
    orig_dur_sec: float,
    rate: int = 48000,
    min_cc64_down_ratio: float = 0.25,
    min_delay_sec: float = 0.15,
    max_delay_sec: float = 4.0,
    min_pre_release_margin_sec: float = 0.03,
    post_delay_sec: float = 0.12,
    post_max_offset_sec: float = 0.60,
    max_decay_db: float = 14.0,
    min_snr_db: float = 6.0,
    harmony_change_decay_db: float = 18.0,
    backfill_lead_sec: float = 0.015,
) -> tuple[float, int]:
    """Backfill a missed opening CC64=127 when audio confirms sustained intro resonance.

    Neural piano transcribers (e.g. TransKun) occasionally miss the very first sustain
    pedal press on a quiet arpeggiated intro, emitting the first CC64=127 0.2-2.0s after
    the opening bass/chord tones have already released. Existing re-pedal catch logic only
    handles CC64=0 -> 127 transitions and leaves notes before the first CC64=127 dry.

    Uses stereo non-cancelling power spectrum `0.5 * (|FFT(L)|^2 + |FFT(R)|^2)` so wide or
    out-of-phase stereo recordings never suffer mono cancellation. Walks backward from the
    first CC64=127 with a harmony-consistency guard so dry staccato intros or prior harmony
    changes are never muddied.

    Mutates `real_pedals` in place. Returns `(backfilled_sec, backfill_notes_count)`.
    """
    if not notes or not real_pedals or orig_audio is None or len(orig_audio) == 0 or sr_orig <= 0:
        return 0.0, 0

    cc64_indices = [
        i for i, c in enumerate(real_pedals)
        if int(c.get("controller", 64)) == 64
    ]
    if not cc64_indices:
        return 0.0, 0
    cc64_indices.sort(key=lambda i: int(real_pedals[i]["sample"]))

    cc64_pairs = [
        (float(real_pedals[i]["sample"]) / float(rate), int(real_pedals[i]["value"]))
        for i in cc64_indices
    ]
    eff_dur = max(float(orig_dur_sec), len(orig_audio) / float(sr_orig), 1e-3)
    down_ratio = _compute_cc64_down_ratio_local(cc64_pairs, eff_dur)
    if down_ratio < float(min_cc64_down_ratio):
        return 0.0, 0

    first_down_idx: int | None = None
    t_first_pedal = 0.0
    first_channel = 1
    for i in cc64_indices:
        if int(real_pedals[i]["value"]) >= 64:
            first_down_idx = i
            t_first_pedal = float(real_pedals[i]["sample"]) / float(rate)
            first_channel = int(real_pedals[i].get("channel", 1))
            break
    if first_down_idx is None:
        return 0.0, 0

    t_first_note = min(float(n["st"]) for n in notes)
    delay_sec = t_first_pedal - t_first_note
    if delay_sec < float(min_delay_sec) or delay_sec > float(max_delay_sec):
        return 0.0, 0

    s_pre = [
        n for n in notes
        if (t_first_note - 1e-6) <= float(n["st"]) < t_first_pedal
        and float(n["et"]) < (t_first_pedal - float(min_pre_release_margin_sec))
    ]
    if not s_pre:
        return 0.0, 0
    s_pre.sort(key=lambda x: (float(x["st"]), int(x["pitch"])))

    arr = np.asarray(orig_audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples, n_ch = arr.shape
    n_fft = 16384
    fs = np.fft.rfftfreq(n_fft, 1.0 / float(sr_orig))

    def _stereo_f0_db_and_snr(t0: float, t1: float, pitch: int) -> tuple[float, float] | None:
        i0 = max(0, int(round(t0 * sr_orig)))
        i1 = min(n_samples, int(round(t1 * sr_orig)))
        if i1 - i0 < 64:
            return None
        seg = arr[i0:i1]
        n_s = seg.shape[0]
        w = np.hanning(n_s)
        denom = float(n_s * n_s) + 1e-18
        pwr = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for c in range(n_ch):
            spec = np.fft.rfft(seg[:, c] * w, n=n_fft)
            pwr += (spec.real * spec.real + spec.imag * spec.imag) / denom
        pwr /= float(n_ch)

        f0 = 440.0 * (2.0 ** ((int(pitch) - 69) / 12.0))
        if f0 >= float(sr_orig) * 0.45:
            return None
        bw = max(f0 * 0.03, 5.0)
        sig_m = (fs >= f0 - bw) & (fs <= f0 + bw)
        bg_m = (fs >= max(20.0, f0 - 5.0 * bw)) & (fs <= f0 + 5.0 * bw) & (~sig_m)
        if not np.any(sig_m) or not np.any(bg_m):
            return None
        pk = float(np.max(pwr[sig_m])) + 1e-18
        bg = float(np.median(pwr[bg_m])) + 1e-18
        return 10.0 * float(np.log10(pk)), 10.0 * float(np.log10(pk / bg))

    # Evaluate each candidate in reverse chronological order (from t_first_pedal backward)
    # so harmony changes cleanly bound how far back we extend the initial sustain pedal.
    verified_resonant: list[dict] = []
    verified_bass_anchors: list[dict] = []

    for n in reversed(s_pre):
        t_on = float(n["st"])
        t_off = float(n["et"])
        pitch = int(n["pitch"])

        on_end = min(t_off, t_on + 0.15)
        if on_end - t_on < 0.04:
            on_end = min(t_first_pedal, t_on + 0.10)
        on_res = _stereo_f0_db_and_snr(t_on, on_end, pitch)
        if on_res is None:
            continue
        e_on, snr_on = on_res
        if snr_on < float(min_snr_db):
            continue

        post_start = t_off + float(post_delay_sec)
        post_end = min(t_first_pedal, t_off + float(post_max_offset_sec))
        if post_end - post_start < 0.045:
            post_end = min(eff_dur, post_start + 0.08)
        post_res = _stereo_f0_db_and_snr(post_start, post_end, pitch)
        if post_res is None:
            continue
        e_post, snr_post = post_res

        if (e_post - e_on) < -float(max_decay_db) or snr_post < float(min_snr_db):
            continue

        # Harmony-consistency guard: do not cross back over a harmony change where an earlier
        # note died out (> harmony_change_decay_db drop) once a later bass/low anchor struck,
        # or where two low notes form a semitone clash across a pedal change.
        harmony_break = False
        for later_n in verified_bass_anchors:
            later_st = float(later_n["st"])
            later_p = int(later_n["pitch"])
            if later_st <= t_on + 0.15:
                continue
            if (pitch % 12) == (later_p % 12):
                continue
            chk_start = later_st + 0.10
            chk_end = min(t_first_pedal, later_st + 0.45)
            if chk_end - chk_start < 0.045:
                chk_end = min(eff_dur, chk_start + 0.10)
            chk_res = _stereo_f0_db_and_snr(chk_start, chk_end, pitch)
            if chk_res is not None:
                e_after, snr_after = chk_res
                if (e_after - e_on) < -float(harmony_change_decay_db) or snr_after < (float(min_snr_db) * 0.5):
                    harmony_break = True
                    break
                if pitch <= 60 and later_p <= 60 and abs(pitch - later_p) == 1 and (e_after - e_on) < -12.0:
                    harmony_break = True
                    break
        if harmony_break:
            continue

        verified_resonant.append(n)
        if pitch <= 67:
            verified_bass_anchors.append(n)

    if not verified_resonant:
        return 0.0, 0

    has_low_mid_anchor = any(int(n["pitch"]) <= 67 for n in verified_resonant)
    frac_resonant = len(verified_resonant) / float(len(s_pre))
    if not (has_low_mid_anchor or frac_resonant >= 0.5):
        return 0.0, 0

    t_earliest_on = min(float(n["st"]) for n in verified_resonant)
    t_backfill = max(0.0, t_earliest_on - float(backfill_lead_sec))
    if t_backfill >= t_first_pedal - 0.05:
        return 0.0, 0

    backfill_sample = max(0, int(round(t_backfill * rate)))
    first_pedal_sample = int(real_pedals[first_down_idx]["sample"])

    # Remove redundant first CC64=127 and any intermediate CC64 events inside [t_backfill, t_first_pedal]
    kept: list[dict] = []
    for i, ev in enumerate(real_pedals):
        if int(ev.get("controller", 64)) == 64:
            samp = int(ev["sample"])
            if i == first_down_idx or (backfill_sample <= samp <= first_pedal_sample):
                continue
        kept.append(ev)
    kept.append(
        {
            "sample": backfill_sample,
            "channel": first_channel,
            "controller": 64,
            "value": 127,
        }
    )
    kept.sort(key=lambda c: int(c["sample"]))
    real_pedals[:] = kept

    backfilled_sec = round(t_first_pedal - t_backfill, 4)
    backfill_notes = sum(
        1 for n in notes
        if (t_backfill - 0.02) <= float(n["st"]) < t_first_pedal
    )
    return backfilled_sec, backfill_notes
