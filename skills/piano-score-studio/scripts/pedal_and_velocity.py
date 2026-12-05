#!/usr/bin/env python3
"""v3.0 Phase 3 — Chroma-Flux Dynamic Pedaling & TransKun Real Velocity Fusion.

Replaces blind per-bar CC64=127 pedaling and purely acoustic-envelope velocity estimation with:
  1. Style-aware, chroma-flux-driven sustain pedaling:
       - dry_articulated (Baroque):    No blind sustain pedal (CC64=0 only)
       - rhythmic_half_pedal (Jazz):   Half-pedal (CC64=68) on harmonic changes only
       - legato_harmonic (Pop Ballad): Full syncopated pedal changes on bar & mid-bar chord changes
       - romantic_rubato (Classical):  Sensitive chroma-flux syncopated pedal changes
  2. TransKun v2 real MIDI velocity fusion:
       - Matches engraved MusicXML notes to nearest TransKun performance-MIDI notes (pitch + time)
       - Blends real TransKun touch velocity with Stage 4 acoustic-calibrated velocity
       - Automatically skips blending if source MIDI has flat placeholder velocities (e.g. MuScriptor)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _chroma_vector(pitches: Sequence[int]) -> np.ndarray:
    v = np.zeros(12, dtype=np.float64)
    for p in pitches:
        v[int(p) % 12] += 1.0
    norm = float(np.linalg.norm(v))
    if norm > 1e-12:
        v /= norm
    return v


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    return max(0.0, min(1.0, 1.0 - sim))


def compute_dynamic_pedal_events(
    notes: Sequence[dict],
    tempo_map,
    max_bar: int,
    rate: int,
    pedal_style: str = "legato_harmonic",
    beats_per_bar: int = 4,
    beat_type: int = 4,
    release_t: float | None = None,
) -> list[dict]:
    """Generate style-aware, chroma-flux-driven CC64 sustain pedal controller events."""
    _, t_end = tempo_map.bar_bounds_sec(max(1, max_bar))
    if pedal_style == "dry_articulated":
        # Baroque / Bach: clean dry articulation, zero sustain pedal wash
        return [{"sample": 0, "channel": 1, "controller": 64, "value": 0}]

    if pedal_style == "rhythmic_half_pedal":
        pedal_depth = 68
        flux_thresh = 0.48
        always_on_bar = False
    elif pedal_style == "romantic_rubato":
        pedal_depth = 127
        flux_thresh = 0.36
        always_on_bar = True
    else:  # legato_harmonic (default)
        pedal_depth = 127
        flux_thresh = 0.42
        always_on_bar = True

    # Group notes into beat buckets per bar to detect harmonic changes via chroma flux
    bar_q = beats_per_bar * (4.0 / beat_type)
    n_sub = max(1, int(round(bar_q)))  # quarter-note harmonic check steps per bar
    controllers: list[dict] = []
    prev_chroma = np.zeros(12, dtype=np.float64)
    pedal_is_down = False

    start_bar = 0 if any(int(n.get("measure", 1)) == 0 for n in notes) else 1
    for m in range(start_bar, max_bar + 1):
        tb_raw, te = tempo_map.bar_bounds_sec(m)
        tb = max(0.0, tb_raw) if m == 0 else tb_raw
        bar_dur = max(0.05, te - tb)
        step_dur = bar_dur / float(n_sub)

        for k in range(n_sub):
            t0 = tb + k * step_dur
            t1 = t0 + step_dur
            step_notes = [n for n in notes if (t0 - 0.03) <= float(n["st"]) < (t1 - 0.02)]
            if not step_notes:
                continue
            cur_chroma = _chroma_vector([int(n["pitch"]) for n in step_notes])
            flux = _cosine_distance(prev_chroma, cur_chroma) if float(prev_chroma.sum()) > 0 else 1.0

            is_bar_start = (k == 0)
            should_change = (is_bar_start and always_on_bar) or (flux >= flux_thresh)

            if should_change:
                if pedal_is_down or is_bar_start:
                    controllers.append(
                        {"sample": max(0, int(round((t0 - 0.018) * rate))), "channel": 1, "controller": 64, "value": 0}
                    )
                # Slightly reduce depth on very dense low-register clusters to avoid bass mud
                low_count = sum(1 for n in step_notes if int(n["pitch"]) < 52)
                depth = min(pedal_depth, 96) if (low_count >= 3 and pedal_depth > 96) else pedal_depth
                controllers.append(
                    {"sample": max(0, int(round((t0 + 0.028) * rate))), "channel": 1, "controller": 64, "value": depth}
                )
                pedal_is_down = True
                prev_chroma = cur_chroma
            else:
                # Blend sustained chroma smoothly
                prev_chroma = _chroma_vector(
                    [int(n["pitch"]) for n in step_notes]
                ) if float(prev_chroma.sum()) <= 0 else (0.7 * prev_chroma + 0.3 * cur_chroma)

    final_rel = max(t_end + 0.10, float(release_t)) if release_t is not None else (t_end + 0.10)
    controllers.append({"sample": max(0, int(round(final_rel * rate))), "channel": 1, "controller": 64, "value": 0})
    return controllers


def read_midi_pedal_events(midi_path: Path, rate: int = 48000) -> list[dict]:
    """Read real CC64 sustain pedal events from a performance MIDI (e.g. TransKun score_raw.mid).

    Returns an empty list if the source MIDI contains no active sustain pedal presses (value >= 32).
    """
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    cur_t = 0.0
    cur_tempo = 500000
    events: list[dict] = []
    has_press = False
    for msg in mido.merge_tracks(mid.tracks):
        cur_t += mido.tick2second(msg.time, tpb, cur_tempo)
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "control_change" and msg.control == 64:
            val = int(msg.value)
            if val >= 32:
                has_press = True
            events.append(
                {
                    "sample": max(0, int(round(cur_t * rate))),
                    "channel": 1,
                    "controller": 64,
                    "value": val,
                }
            )
    return events if has_press else []


def _is_rapid_trill_note(
    notes: Sequence[dict],
    target_idx: int,
    trill_window_sec: float = 0.130,
    context_window_sec: float = 0.220,
    max_interval: int = 2,
) -> bool:
    """Return True if notes[target_idx] belongs to a rapid same-staff 1-2 semitone trill/alternation."""
    n = notes[target_idx]
    st = float(n["st"])
    pitch = int(n["pitch"])
    staff = int(n.get("staff", 1))
    has_close_step = False
    ctx_nbrs = 0
    for idx, other in enumerate(notes):
        if idx == target_idx:
            continue
        if int(other.get("staff", 1)) != staff:
            continue
        dt = abs(float(other["st"]) - st)
        if dt <= 0.015 or dt > float(context_window_sec):
            continue
        dp = abs(int(other["pitch"]) - pitch)
        if dp <= int(max_interval):
            ctx_nbrs += 1
            if 1 <= dp <= int(max_interval) and dt <= float(trill_window_sec):
                has_close_step = True
    return has_close_step and ctx_nbrs >= 2


def stabilize_repedal_sustain_catch(
    notes: Sequence[dict],
    real_pedals: list[dict],
    rate: int = 48000,
    max_repedal_gap_sec: float = 0.35,
    min_clear_sec: float = 0.045,
    catch_margin_sec: float = 0.05,
    pre_gap_window_sec: float = 0.05,
) -> tuple[int, int]:
    """Prevent neural-transcribed CC64 re-pedal gaps from choking accented downbeat notes.

    Neural piano transcribers (e.g. Transkun) frequently predict 100-250ms CC64-UP->DOWN
    re-pedal windows alongside short 40-100ms key-hold durations on downbeat chords. When a
    note releases before CC64=127 arrives, the sampler's damper immediately cuts its sustain
    tail. For short re-pedal gaps (<= max_repedal_gap_sec):
      1. Tighten overly wide syncopated re-pedal gaps once new downbeat notes have struck,
         preserving at least min_clear_sec (45ms) to clear prior harmony cleanly.
      2. Extend starved notes attacking in [t_up - pre_gap_window_sec, t_down] so their
         note_off crosses t_down + catch_margin_sec (capped before any same-pitch re-attack).

    Mutates `notes` and `real_pedals` in place. Returns `(extended_notes, trimmed_gaps)`.
    """
    if not notes or len(real_pedals) < 2:
        return 0, 0
    cc64_indices = [
        i for i, c in enumerate(real_pedals)
        if int(c.get("controller", 64)) == 64
    ]
    if len(cc64_indices) < 2:
        return 0, 0
    cc64_indices.sort(key=lambda i: int(real_pedals[i]["sample"]))

    # Extract UP (<64) -> DOWN (>=64) re-pedal gaps
    gaps: list[tuple[int, float, int, float]] = []
    up_idx: int | None = None
    up_t: float = 0.0
    for idx in cc64_indices:
        val = int(real_pedals[idx]["value"])
        t = float(real_pedals[idx]["sample"]) / float(rate)
        if val < 64:
            if up_idx is None:
                up_idx = idx
                up_t = t
        else:
            if up_idx is not None:
                if 0.0 < (t - up_t) <= float(max_repedal_gap_sec):
                    gaps.append((up_idx, up_t, idx, t))
                up_idx = None
    if not gaps:
        return 0, 0

    # Pre-index next onset of the same pitch to avoid overlapping re-attacks
    by_pitch: dict[int, list[tuple[float, int]]] = {}
    for ni, n in enumerate(notes):
        by_pitch.setdefault(int(n["pitch"]), []).append((float(n["st"]), ni))
    next_same_pitch_st: dict[int, float] = {}
    for plist in by_pitch.values():
        plist.sort(key=lambda x: x[0])
        for k in range(len(plist) - 1):
            next_same_pitch_st[plist[k][1]] = plist[k + 1][0]

    trill_indices = {ni for ni in range(len(notes)) if _is_rapid_trill_note(notes, ni)}

    trimmed_gaps = 0
    extended_notes = 0
    for _up_idx, t_up, down_idx, t_down in gaps:
        # Avoid merging/tightening pedal gaps during rapid trills so trills stay crisp and unmuddied
        trill_near_gap = sum(
            1 for ni in trill_indices
            if (t_up - 0.15) <= float(notes[ni]["st"]) <= (t_down + 0.15)
        )
        if trill_near_gap >= 3:
            continue
        # 1. Tighten syncopated re-pedal DOWN timestamp if new notes already struck inside the gap
        in_gap_onsets = [
            float(n["st"]) for n in notes
            if t_up <= float(n["st"]) <= t_down
        ]
        t_down_eff = t_down
        if in_gap_onsets:
            first_new_st = min(in_gap_onsets)
            desired_down = max(t_up + float(min_clear_sec), first_new_st + 0.030)
            if desired_down < t_down - 0.005:
                t_down_eff = desired_down
                real_pedals[down_idx]["sample"] = max(0, int(round(t_down_eff * rate)))
                trimmed_gaps += 1

        # 2. Extend notes starting near/inside the gap that release before CC64=127 catches them
        target_et = t_down_eff + float(catch_margin_sec)
        for ni, n in enumerate(notes):
            if ni in trill_indices:
                continue
            st = float(n["st"])
            et = float(n["et"])
            if (t_up - float(pre_gap_window_sec)) <= st <= t_down_eff and et < target_et:
                cap_et = target_et
                nxt = next_same_pitch_st.get(ni)
                if nxt is not None:
                    cap_et = min(cap_et, nxt - 0.015)
                if cap_et > et + 1e-4:
                    n["et"] = cap_et
                    extended_notes += 1

    return extended_notes, trimmed_gaps


def suppress_repedal_double_triggers(
    notes: list[dict],
    real_pedals: Sequence[dict],
    rate: int = 48000,
    max_dt_sec: float = 0.125,
    max_repedal_gap_sec: float = 0.35,
    trill_guard_sec: float = 0.16,
    catch_margin_sec: float = 0.05,
) -> int:
    """Merge neural-transcribed same-pitch double-triggers straddling a CC64 re-pedal gap.

    Neural piano transcribers occasionally split a single sustained note into two
    same-pitch onsets <=125ms apart across a CC64 UP->DOWN re-pedal window, producing
    an audible stutter. Merging the redundant second onset into the first (while
    preserving genuine rapid repeated-note passages via `trill_guard_sec`) restores
    smooth legato continuity. Mutates `notes` in place and returns removed count.
    """
    if len(notes) < 2 or len(real_pedals) < 2:
        return 0
    cc64_events = sorted(
        (
            (float(c["sample"]) / float(rate), int(c["value"]))
            for c in real_pedals
            if int(c.get("controller", 64)) == 64
        ),
        key=lambda x: x[0],
    )
    gaps: list[tuple[float, float]] = []
    up_t: float | None = None
    for t, val in cc64_events:
        if val < 64:
            if up_t is None:
                up_t = t
        else:
            if up_t is not None:
                if 0.0 < (t - up_t) <= float(max_repedal_gap_sec):
                    gaps.append((up_t, t))
                up_t = None
    if not gaps:
        return 0

    by_pitch: dict[int, list[int]] = {}
    for idx, n in enumerate(notes):
        by_pitch.setdefault(int(n["pitch"]), []).append(idx)

    to_remove: set[int] = set()
    for idxs in by_pitch.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: float(notes[i]["st"]))
        k = 0
        while k < len(idxs) - 1:
            i1, i2 = idxs[k], idxs[k + 1]
            n1, n2 = notes[i1], notes[i2]
            st1, st2 = float(n1["st"]), float(n2["st"])
            dt = st2 - st1
            if 0.0 < dt <= float(max_dt_sec):
                # Guard against genuine rapid repeated-note passages (3+ consecutive hits)
                has_prev_rapid = k > 0 and (st1 - float(notes[idxs[k - 1]]["st"])) <= float(trill_guard_sec)
                has_next_rapid = (k + 2 < len(idxs)) and (float(notes[idxs[k + 2]]["st"]) - st2) <= float(trill_guard_sec)
                if not (has_prev_rapid or has_next_rapid):
                    matched_gap = None
                    for t_up, t_down in gaps:
                        if (t_up - 0.06) <= st1 <= (t_down + 0.02) and (t_up - 0.01) <= st2 <= (t_down + 0.04):
                            matched_gap = (t_up, t_down)
                            break
                    if matched_gap is not None:
                        _, t_down = matched_gap
                        n1["et"] = max(float(n1["et"]), float(n2["et"]), t_down + float(catch_margin_sec))
                        v1 = int(n1.get("calc_vel", 64))
                        v2 = int(n2.get("calc_vel", 64))
                        n1["calc_vel"] = int(round(0.6 * v1 + 0.4 * v2))
                        n1["repedal_double_merged"] = True
                        to_remove.add(i2)
                        k += 2
                        continue
            k += 1

    if to_remove:
        notes[:] = [n for idx, n in enumerate(notes) if idx not in to_remove]
    return len(to_remove)


def read_midi_soft_pedal_events(midi_path: Path, rate: int = 48000) -> list[dict]:
    """Read raw CC67 (una corda / soft pedal) controller events from a performance MIDI."""
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    cur_t = 0.0
    cur_tempo = 500000
    events: list[dict] = []
    for msg in mido.merge_tracks(mid.tracks):
        cur_t += mido.tick2second(msg.time, tpb, cur_tempo)
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "control_change" and msg.control == 67:
            events.append(
                {
                    "sample": max(0, int(round(cur_t * rate))),
                    "channel": 1,
                    "controller": 67,
                    "value": int(msg.value),
                }
            )
    return events


def read_midi_soft_pedal_spans(midi_path: Path) -> list[tuple[float, float]]:
    """Read CC67 (soft pedal) active intervals in seconds (`value >= 64` = pressed).

    Any span still open at end-of-track is closed at the timestamp of the last MIDI event.
    """
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    cur_t = 0.0
    cur_tempo = 500000
    spans: list[tuple[float, float]] = []
    down_t: float | None = None
    for msg in mido.merge_tracks(mid.tracks):
        cur_t += mido.tick2second(msg.time, tpb, cur_tempo)
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "control_change" and msg.control == 67:
            if int(msg.value) >= 64:
                if down_t is None:
                    down_t = cur_t
            else:
                if down_t is not None:
                    if cur_t > down_t:
                        spans.append((down_t, cur_t))
                    down_t = None
    if down_t is not None and cur_t > down_t:
        spans.append((down_t, cur_t))
    return spans


def sanitize_soft_pedal_events(
    soft_events: Sequence[dict],
    soft_spans: Sequence[tuple[float, float]],
    notes: Sequence[dict],
    orig_dur_sec: float,
    rate: int = 48000,
    min_span_sec: float = 0.35,
    max_plausible_vel: float = 74.0,
    global_ratio_threshold: float = 0.50,
    global_vel_threshold: float = 62.0,
) -> tuple[list[dict], list[tuple[float, float]], dict]:
    """Filter out false-positive neural CC67 (una corda) hallucinations.

    Neural piano transcribers can confuse warm/dark recording EQ with una-corda pedaling,
    causing rapid mid-phrase timbre flickering or >50% CC67 coverage during energetic allegros.
    This guard:
      1. Suppresses all CC67 events if raw coverage >= `global_ratio_threshold` while the piece's
         overall median note velocity >= `global_vel_threshold` (recording-EQ false positive).
      2. Drops ultra-short micro-flicker spans (< `min_span_sec`).
      3. Drops individual spans whose active notes have median velocity > `max_plausible_vel`.
    """
    dur_sec = max(float(orig_dur_sec), 1e-3)
    raw_spans = [(float(a), float(b)) for a, b in soft_spans if float(b) > float(a)]
    raw_ratio = float(sum(b - a for a, b in raw_spans) / dur_sec)
    if not raw_spans or not soft_events:
        return list(soft_events), raw_spans, {
            "raw_spans": len(raw_spans),
            "kept_spans": len(raw_spans),
            "dropped_spans": 0,
            "raw_soft_ratio": round(raw_ratio, 4),
            "clean_soft_ratio": round(raw_ratio, 4),
            "global_suppressed": False,
        }

    all_vels = [float(n.get("calc_vel", 64)) for n in notes]
    piece_med_vel = float(np.median(all_vels)) if all_vels else 0.0
    if raw_ratio >= float(global_ratio_threshold) and piece_med_vel >= float(global_vel_threshold):
        return [], [], {
            "raw_spans": len(raw_spans),
            "kept_spans": 0,
            "dropped_spans": len(raw_spans),
            "raw_soft_ratio": round(raw_ratio, 4),
            "clean_soft_ratio": 0.0,
            "global_suppressed": True,
            "piece_median_vel": round(piece_med_vel, 2),
        }

    kept_spans: list[tuple[float, float]] = []
    for a, b in raw_spans:
        if (b - a) < float(min_span_sec):
            continue
        span_vels = [
            float(n.get("calc_vel", 64))
            for n in notes
            if float(n["st"]) < b and float(n["et"]) > a
        ]
        if span_vels and float(np.median(span_vels)) > float(max_plausible_vel):
            continue
        kept_spans.append((a, b))

    clean_events: list[dict] = []
    for a, b in kept_spans:
        clean_events.append({"sample": max(0, int(round(a * rate))), "channel": 1, "controller": 67, "value": 127})
        clean_events.append({"sample": max(0, int(round(b * rate))), "channel": 1, "controller": 67, "value": 0})
    clean_ratio = float(sum(b - a for a, b in kept_spans) / dur_sec)
    return clean_events, kept_spans, {
        "raw_spans": len(raw_spans),
        "kept_spans": len(kept_spans),
        "dropped_spans": len(raw_spans) - len(kept_spans),
        "raw_soft_ratio": round(raw_ratio, 4),
        "clean_soft_ratio": round(clean_ratio, 4),
        "global_suppressed": False,
        "piece_median_vel": round(piece_med_vel, 2),
    }


def read_midi_velocity_events(midi_path: Path) -> list[tuple[float, int, int]]:
    """Read (start_sec, pitch, velocity) tuples from a MIDI file using its tempo map."""
    return [(st, p, v) for st, _, p, v in read_midi_performance_events(midi_path)]


def read_midi_performance_events(midi_path: Path) -> list[tuple[float, float, int, int]]:
    """Read (start_sec, end_sec, pitch, velocity) tuples from a MIDI file using its tempo map."""
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    cur_t = 0.0
    cur_tempo = 500000
    active: dict[tuple[int, int], list[tuple[float, int]]] = {}
    events: list[tuple[float, float, int, int]] = []
    for msg in mido.merge_tracks(mid.tracks):
        cur_t += mido.tick2second(msg.time, tpb, cur_tempo)
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (getattr(msg, "channel", 0), int(msg.note))
            active.setdefault(key, []).append((cur_t, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (getattr(msg, "channel", 0), int(msg.note))
            stk = active.get(key)
            if stk:
                st_s, vel = stk.pop(0)
                events.append((st_s, max(st_s + 0.04, cur_t), int(msg.note), vel))
    for (_, pitch), stk in active.items():
        for st_s, vel in stk:
            events.append((st_s, st_s + 0.25, int(pitch), vel))
    events.sort(key=lambda x: (x[0], x[2]))
    return events


def fuse_transkun_velocities(
    notes: Sequence[dict],
    source_vel_events: Sequence[tuple[float, int, int]],
    alpha: float = 0.55,
    tol_sec: float = 0.14,
    lh_ceiling_vel: int = 90,
) -> int:
    """Blend real TransKun MIDI velocities into Stage 4 notes in-place.

    Skips blending if source velocities are flat/placeholder (std < 2.0).
    Returns number of notes successfully fused.
    """
    if not notes or not source_vel_events:
        return 0
    raw_vels = np.asarray([v for _, _, v in source_vel_events], dtype=np.float64)
    if len(raw_vels) < 3 or float(raw_vels.std()) < 2.0:
        return 0

    by_pitch: dict[int, list[tuple[float, int]]] = {}
    for t_sec, pitch, vel in source_vel_events:
        by_pitch.setdefault(int(pitch), []).append((float(t_sec), int(vel)))

    fused = 0
    for n in notes:
        cands = by_pitch.get(int(n["pitch"]))
        if not cands:
            continue
        t_target = float(n["st"])
        best_vel = None
        best_err = tol_sec + 1.0
        for t_s, v_s in cands:
            err = abs(t_s - t_target)
            if err <= tol_sec and err < best_err:
                best_err = err
                best_vel = v_s
        if best_vel is not None:
            base_v = float(n.get("calc_vel", 64))
            blended = alpha * float(best_vel) + (1.0 - alpha) * base_v
            if int(n.get("staff", 1)) == 2:
                blended = min(blended, float(lh_ceiling_vel))
            n["calc_vel"] = int(np.clip(round(blended), 12, 118))
            n["vel_fused_transkun"] = True
            fused += 1
    return fused


def align_microtiming_to_transkun(
    notes: Sequence[dict],
    source_events: Sequence[tuple],
    blend: float = 0.80,
    max_shift_sec: float = 0.22,
) -> int:
    """Shift rendered note onsets (and restore real sustain durations when 4-tuples are given)
    toward TransKun performance timing.

    Accepts either 3-tuples `(start_sec, pitch, velocity)` or 4-tuples
    `(start_sec, end_sec, pitch, velocity)`. When `end_sec` is present, restores
    finger-hold durations that were shortened during study-score chord simplification,
    clamped safely before the next onset of the same pitch.
    """
    if not notes or not source_events or blend <= 0.0:
        return 0

    by_pitch: dict[int, list[list]] = {}
    for ev in source_events:
        if len(ev) >= 4:
            st_s, et_s, pitch = float(ev[0]), float(ev[1]), int(ev[2])
        else:
            st_s, et_s, pitch = float(ev[0]), None, int(ev[1])
        by_pitch.setdefault(pitch, []).append([st_s, et_s, False])

    aligned = 0
    for n in notes:
        cands = by_pitch.get(int(n["pitch"]))
        if not cands:
            continue
        t_target = float(n["st"])
        best_idx = -1
        best_err = max_shift_sec + 1.0
        for idx, item in enumerate(cands):
            if item[2]:
                continue
            err = abs(item[0] - t_target)
            if err <= max_shift_sec and err < best_err:
                best_err = err
                best_idx = idx
        if best_idx >= 0:
            raw_st, raw_et, _ = cands[best_idx]
            cands[best_idx][2] = True
            delta = blend * (raw_st - t_target)
            new_st = max(0.0, t_target + delta)
            score_dur = max(0.08, float(n["et"]) - t_target)
            if raw_et is not None:
                raw_dur = max(0.08, raw_et - raw_st)
                eff_dur = max(score_dur, raw_dur)
            else:
                eff_dur = score_dur
            n["st"] = new_st
            n["et"] = new_st + eff_dur
            n["timing_aligned_transkun"] = True
            aligned += 1

    # Prevent same-pitch overlaps after duration restoration
    same_pitch: dict[int, list[dict]] = {}
    for n in notes:
        same_pitch.setdefault(int(n["pitch"]), []).append(n)
    for grp in same_pitch.values():
        grp.sort(key=lambda x: x["st"])
        for i in range(len(grp) - 1):
            nxt_st = float(grp[i + 1]["st"])
            if float(grp[i]["et"]) > nxt_st - 0.015:
                grp[i]["et"] = max(float(grp[i]["st"]) + 0.05, nxt_st - 0.015)

    return aligned


def calibrate_chord_voicing_from_audio(
    notes: Sequence[dict],
    mono_orig: np.ndarray,
    sr_orig: int,
    cluster_sec: float = 0.045,
) -> int:
    """Attenuate inner/background chord tones whose real acoustic level in `mono_orig`
    is markedly softer than the lead tone in the same simultaneous chord.

    Compensates for compressed MIDI velocity predictions and Salamander Grand Piano's
    shallow velocity-to-dB curve so soft harmonic/inner notes never stick out harshly.
    """
    if not notes or len(mono_orig) < 256:
        return 0

    def _note_onset_db(t_on: float, pitch: int) -> float:
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        i0 = max(0, int((t_on - 0.005) * sr_orig))
        i1 = min(len(mono_orig), int((t_on + 0.140) * sr_orig))
        ch = mono_orig[i0:i1]
        if len(ch) < 128:
            return -80.0
        n_fft = 16384
        sp = np.abs(np.fft.rfft(ch * np.hanning(len(ch)), n=n_fft)) / (len(ch) + 1e-12)
        fs = np.fft.rfftfreq(n_fft, 1.0 / sr_orig)
        bw = max(f0 * 0.022, 3.5)
        m1 = (fs >= f0 - bw) & (fs <= f0 + bw)
        db1 = 20.0 * np.log10(float(np.max(sp[m1])) + 1e-12) if np.any(m1) else -80.0
        f2 = 2.0 * f0
        if f2 < sr_orig * 0.48:
            m2 = (fs >= f2 - 2.0 * bw) & (fs <= f2 + 2.0 * bw)
            db2 = 20.0 * np.log10(float(np.max(sp[m2])) + 1e-12) if np.any(m2) else -80.0
            return max(db1, db2 - 4.0)
        return db1

    adjusted = 0
    for staff_id in (1, 2):
        st_notes = sorted(
            [n for n in notes if int(n.get("staff", 1)) == staff_id and int(n["pitch"]) >= 48],
            key=lambda x: (x["st"], x["pitch"]),
        )
        clusters: list[list[dict]] = []
        for n in st_notes:
            if not clusters or (float(n["st"]) - float(clusters[-1][0]["st"])) > cluster_sec:
                clusters.append([n])
            else:
                clusters[-1].append(n)
        for cl in clusters:
            if len(cl) < 2:
                continue
            dbs = [_note_onset_db(float(x["st"]), int(x["pitch"])) for x in cl]
            lead_idx = int(np.argmax(dbs))
            max_db = dbs[lead_idx]
            if max_db < -65.0:
                continue
            ref_vel = max(int(cl[lead_idx].get("calc_vel", 64)), max(int(x.get("calc_vel", 64)) for x in cl))
            for x, ndb in zip(cl, dbs):
                rel_db = ndb - max_db
                if rel_db < -4.0:
                    ceil_vel = int(np.clip(round(ref_vel * (10.0 ** (rel_db / 26.0))), 8, 118))
                    cur_v = int(x.get("calc_vel", 64))
                    if ceil_vel < cur_v:
                        x["calc_vel"] = ceil_vel
                        x["voicing_calibrated"] = True
                        adjusted += 1
    return adjusted


def load_confirmed_ghosts_from_audit(pitch_audit_path: Path | None) -> list[tuple[float, int]]:
    """Return `(t_on, midi_pitch)` pairs marked confirmed ghost in Stage 2 pitch_audit.json."""
    if pitch_audit_path is None or not pitch_audit_path.is_file():
        return []
    import json

    try:
        data = json.loads(pitch_audit_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    ghosts: list[tuple[float, int]] = []
    for item in data.get("minor2nd_clashes", []):
        if item.get("verdict") == "CONFIRMED_GHOST":
            try:
                ghosts.append((float(item["t_on"]), int(item["weaker_midi"])))
            except (KeyError, TypeError, ValueError):
                continue
    for item in data.get("register_outliers", []):
        if item.get("verdict") == "CONFIRMED_REGISTER_GHOST":
            try:
                ghosts.append((float(item["t_on"]), int(item["weaker_midi"])))
            except (KeyError, TypeError, ValueError):
                continue
    for item in data.get("high_pulse_ghosts", []):
        if item.get("verdict") == "CONFIRMED_HIGH_PULSE_GHOST":
            try:
                ghosts.append((float(item["t_on"]), int(item["weaker_midi"])))
            except (KeyError, TypeError, ValueError):
                continue
    return ghosts


def load_trill_recoveries_from_audit(pitch_audit_path: Path | None) -> list[dict]:
    """PR #42: Load audio-guided trill recovery spans from Stage 2 pitch_audit.json."""
    if not pitch_audit_path or not pitch_audit_path.is_file():
        return []
    import json

    try:
        obj = json.loads(pitch_audit_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    spans = obj.get("trill_recovery_spans")
    return list(spans) if isinstance(spans, list) else []


def apply_trill_recoveries_to_notes(
    notes: list[dict],
    trill_spans: Sequence[dict],
    tempo_map=None,
    max_bar: int | None = None,
    tol_sec: float = 0.08,
) -> int:
    """PR #42: Apply Stage 2 audio-guided trill recoveries to Stage 4 performance notes.

    Replaces any stuck long note (`replace_target`) and inserts recovered crisp alternating
    trill notes directly into the performance note stream so Stage 4 audio plays the full
    recovered trill while Stage 3 displays concise `tr` notation.
    """
    if not notes or not trill_spans:
        return 0
    inserted = 0
    for sp in trill_spans:
        rt = sp.get("replace_target")
        if rt:
            r_midi = int(rt["midi"])
            r_t = float(rt["t_on"])
            best_idx = None
            best_err = tol_sec + 1.0
            for idx, n in enumerate(notes):
                if int(n["pitch"]) == r_midi:
                    err = abs(float(n["st"]) - r_t)
                    if err <= tol_sec and err < best_err:
                        best_err = err
                        best_idx = idx
            if best_idx is not None:
                notes.pop(best_idx)
        for rn in sp.get("recovered_notes", []):
            st = float(rn["t_on"])
            et = st + max(0.040, float(rn["dur_sec"]))
            vel = int(np.clip(int(rn.get("vel", 72)), 28, 108))
            m_num = int(sp.get("measure", 1))
            if tempo_map is not None:
                try:
                    m_num = int(tempo_map.sec_to_bar(st))
                except Exception:
                    pass
            if max_bar is not None:
                m_num = max(0, min(int(max_bar), m_num))
            notes.append(
                {
                    "st": st,
                    "et": et,
                    "pitch": int(rn["midi"]),
                    "staff": 1,
                    "measure": m_num,
                    "calc_vel": vel,
                    "raw_vel": vel,
                    "arpeggiate": False,
                    "timing_aligned_transkun": True,
                    "trill_recovered": True,
                }
            )
            inserted += 1
    if inserted:
        notes.sort(key=lambda x: (float(x["st"]), int(x["pitch"])))
    return inserted


def load_suspect_weak_notes_from_audit(pitch_audit_path: Path | None) -> list[tuple[float, int]]:
    """Return `(t_on, midi_pitch)` pairs flagged as weak/suspect in Stage 2 pitch_audit.json."""
    if pitch_audit_path is None or not pitch_audit_path.is_file():
        return []
    import json

    try:
        data = json.loads(pitch_audit_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    suspects: list[tuple[float, int]] = []
    for item in data.get("register_outliers", []):
        if item.get("verdict") in ("SUSPECT_WEAK_OUTLIER", "CONFIRMED_REGISTER_GHOST"):
            try:
                suspects.append((float(item["t_on"]), int(item["weaker_midi"])))
            except (KeyError, TypeError, ValueError):
                continue
    for item in data.get("high_pulse_ghosts", []):
        try:
            suspects.append((float(item["t_on"]), int(item["weaker_midi"])))
        except (KeyError, TypeError, ValueError):
            continue
    th = data.get("thresholds") or {}
    weak_snr = float(th.get("weak_oos_snr_db", 12.0))
    weak_og = float(th.get("ghost_og_db", 3.0))
    for item in data.get("out_of_scale_notes", []):
        try:
            if float(item.get("snr_db", 99.0)) < weak_snr or float(item.get("og_db", 99.0)) < weak_og:
                suspects.append((float(item["t_on"]), int(item["midi"])))
        except (KeyError, TypeError, ValueError):
            continue
    return suspects


def effective_rh_velocity_cap(
    pitch: int,
    rh_cap: int = 94,
    high_register_start_midi: int | None = None,
    high_register_vel_cap: int | None = None,
    ramp_semitones: int = 8,
) -> int:
    """Compute a smooth pitch-dependent RH velocity ceiling to prevent harsh upper-register sample layers."""
    base_cap = int(rh_cap)
    if high_register_start_midi is None or high_register_vel_cap is None:
        return base_cap
    hi_cap = min(base_cap, int(high_register_vel_cap))
    start_midi = int(high_register_start_midi)
    if int(pitch) <= start_midi or hi_cap >= base_cap:
        return base_cap
    span = max(1, int(ramp_semitones))
    frac = min(1.0, float(int(pitch) - start_midi) / float(span))
    return int(round(base_cap - frac * (base_cap - hi_cap)))


def clamp_high_register_phrase_spikes(
    notes: Sequence[dict],
    high_register_start_midi: int | None = None,
    phrase_spike_limit: int | None = None,
    window_sec: float = 1.5,
    min_vel: int = 10,
) -> int:
    """Clamp isolated upper-register RH velocity spikes relative to the local melodic phrase median."""
    if high_register_start_midi is None or phrase_spike_limit is None or int(phrase_spike_limit) <= 0:
        return 0
    rh_entries = [
        (i, float(n["st"]), int(n.get("calc_vel", 64)), int(n["pitch"]))
        for i, n in enumerate(notes)
        if int(n.get("staff", 1)) == 1
    ]
    if len(rh_entries) < 3:
        return 0
    start_midi = int(high_register_start_midi)
    limit = float(phrase_spike_limit)
    clamped = 0
    for idx, st, cur_v, pitch in rh_entries:
        if pitch < start_midi:
            continue
        nbr_vels = [
            ov for oidx, ost, ov, _ in rh_entries
            if oidx != idx and abs(ost - st) <= window_sec
        ]
        if len(nbr_vels) < 2:
            continue
        local_med = float(np.median(nbr_vels))
        max_allowed = max(int(min_vel), int(round(local_med + limit)))
        if cur_v > max_allowed:
            notes[idx]["calc_vel"] = max_allowed
            notes[idx]["phrase_spike_clamped"] = True
            clamped += 1
    return clamped


def effective_lh_velocity_cap(
    pitch: int,
    lh_cap: int = 90,
    bass_register_end_midi: int | None = None,
    bass_register_vel_cap: int | None = None,
    ramp_semitones: int = 6,
) -> int:
    """Compute a smooth pitch-dependent LH bass velocity ceiling to prevent harsh low-register ff overtones."""
    base_cap = int(lh_cap)
    if bass_register_end_midi is None or bass_register_vel_cap is None:
        return base_cap
    lo_cap = min(base_cap, int(bass_register_vel_cap))
    end_midi = int(bass_register_end_midi)
    if int(pitch) >= end_midi or lo_cap >= base_cap:
        return base_cap
    span = max(1, int(ramp_semitones))
    frac = min(1.0, float(end_midi - int(pitch)) / float(span))
    return int(round(base_cap - frac * (base_cap - lo_cap)))


def clamp_bass_register_phrase_spikes(
    notes: Sequence[dict],
    bass_register_end_midi: int | None = None,
    phrase_spike_limit: int | None = None,
    window_sec: float = 2.0,
    min_vel: int = 10,
) -> int:
    """Clamp isolated low-register LH velocity spikes relative to the local bass phrase median."""
    if bass_register_end_midi is None or phrase_spike_limit is None or int(phrase_spike_limit) <= 0:
        return 0
    lh_entries = [
        (i, float(n["st"]), int(n.get("calc_vel", 64)), int(n["pitch"]))
        for i, n in enumerate(notes)
        if int(n.get("staff", 1)) == 2
    ]
    if len(lh_entries) < 3:
        return 0
    end_midi = int(bass_register_end_midi)
    limit = float(phrase_spike_limit)
    clamped = 0
    for idx, st, cur_v, pitch in lh_entries:
        if pitch > end_midi:
            continue
        nbr_vels = [
            ov for oidx, ost, ov, _ in lh_entries
            if oidx != idx and abs(ost - st) <= window_sec
        ]
        if len(nbr_vels) < 2:
            continue
        local_med = float(np.median(nbr_vels))
        max_allowed = max(int(min_vel), int(round(local_med + limit)))
        if cur_v > max_allowed:
            notes[idx]["calc_vel"] = max_allowed
            notes[idx]["bass_spike_clamped"] = True
            clamped += 1
    return clamped


def resolve_expressiveness_controls(
    dyn_cfg: dict | None,
    touch_softness: float = 0.0,
    dynamic_contrast: float = 0.0,
    bass_warmth: float = 0.0,
    pedal_clarity: float = 0.0,
) -> dict:
    """Resolve user-tunable musical expressiveness macro knobs (-1.0..+1.0) on top of style profile defaults.

    When all four knobs are 0.0, returns the exact profile baseline with zero behavioral drift.
    """
    cfg = dyn_cfg or {}
    ts = float(np.clip(float(touch_softness), -1.0, 1.0))
    dc = float(np.clip(float(dynamic_contrast), -1.0, 1.0))
    bw = float(np.clip(float(bass_warmth), -1.0, 1.0))
    pc = float(np.clip(float(pedal_clarity), -1.0, 1.0))

    base_rh = int(cfg.get("rh_ceiling_vel", 94))
    base_lh = int(cfg.get("lh_ceiling_vel", 90))
    rh_cap = int(np.clip(round(base_rh - 8.0 * ts), 64, 114)) if ts != 0.0 else base_rh
    lh_cap = int(np.clip(round(base_lh - 8.0 * ts), 58, 104)) if ts != 0.0 else base_lh

    hi_start = int(cfg["high_register_start_midi"]) if cfg.get("high_register_start_midi") is not None else None
    hi_cap_raw = int(cfg["high_register_vel_cap"]) if cfg.get("high_register_vel_cap") is not None else None
    if hi_cap_raw is not None:
        hi_cap = int(np.clip(round(hi_cap_raw - 6.0 * ts), 54, rh_cap)) if ts != 0.0 else min(hi_cap_raw, rh_cap)
    elif ts > 0.0:
        hi_start = 72
        hi_cap = int(np.clip(round(rh_cap - 12.0 * ts), 58, rh_cap))
    else:
        hi_cap = None

    bass_end = int(cfg["bass_register_end_midi"]) if cfg.get("bass_register_end_midi") is not None else None
    bass_cap_raw = int(cfg["bass_register_vel_cap"]) if cfg.get("bass_register_vel_cap") is not None else None
    if bass_cap_raw is not None:
        bass_cap = int(np.clip(round(bass_cap_raw - 5.0 * ts - 8.0 * bw), 54, lh_cap)) if (ts != 0.0 or bw != 0.0) else min(bass_cap_raw, lh_cap)
    elif bw > 0.0 or ts > 0.25:
        bass_end = 52
        bass_cap = int(np.clip(round(lh_cap - 10.0 * bw - 4.0 * max(0.0, ts)), 54, lh_cap))
    else:
        bass_cap = None

    bass_ramp = int(cfg.get("bass_register_ramp_semitones", 6))
    bass_spike_raw = int(cfg["bass_phrase_spike_limit"]) if cfg.get("bass_phrase_spike_limit") is not None else None
    if bass_spike_raw is not None:
        bass_spike = int(np.clip(round(bass_spike_raw - 3.0 * bw), 4, 18)) if bw != 0.0 else bass_spike_raw
    elif bw > 0.0:
        bass_spike = int(np.clip(round(12.0 - 4.0 * bw), 6, 16))
    else:
        bass_spike = None

    base_arch = float(cfg.get("phrase_arch_strength", 0.0))
    phrase_arch = float(np.clip(base_arch + 0.08 * dc, 0.0, 0.20)) if dc != 0.0 else base_arch
    dynamic_gamma = float(np.clip(1.0 + 0.25 * dc, 0.75, 1.25))

    repedal_min_clear = float(np.clip(0.045 + 0.030 * pc, 0.025, 0.085))
    repedal_catch_margin = float(np.clip(0.050 - 0.020 * pc, 0.025, 0.080))
    reverb_wet_scale = float(np.clip(1.0 - 0.22 * pc, 0.65, 1.30))

    return {
        "knobs": {
            "touch_softness": round(ts, 3),
            "dynamic_contrast": round(dc, 3),
            "bass_warmth": round(bw, 3),
            "pedal_clarity": round(pc, 3),
        },
        "rh_ceiling_vel": rh_cap,
        "lh_ceiling_vel": lh_cap,
        "high_register_start_midi": hi_start,
        "high_register_vel_cap": hi_cap,
        "high_register_max_rise_vel": (
            int(cfg["high_register_max_rise_vel"]) if cfg.get("high_register_max_rise_vel") is not None else None
        ),
        "high_phrase_spike_limit": (
            int(cfg["high_phrase_spike_limit"]) if cfg.get("high_phrase_spike_limit") is not None else None
        ),
        "high_register_ramp_semitones": int(cfg.get("high_register_ramp_semitones", 8)),
        "melody_phrase_spike_start_midi": (
            int(cfg["melody_phrase_spike_start_midi"]) if cfg.get("melody_phrase_spike_start_midi") is not None else None
        ),
        "melody_phrase_spike_limit": (
            int(cfg["melody_phrase_spike_limit"]) if cfg.get("melody_phrase_spike_limit") is not None else None
        ),
        "bass_register_end_midi": bass_end,
        "bass_register_vel_cap": bass_cap,
        "bass_register_ramp_semitones": bass_ramp,
        "bass_phrase_spike_limit": bass_spike,
        "arpeggio_shaping_enabled": bool(cfg.get("arpeggio_shaping", True)),
        "phrase_arch_strength": round(phrase_arch, 4),
        "dynamic_gamma": round(dynamic_gamma, 4),
        "touch_softness": round(ts, 3),
        "repedal_min_clear_sec": round(repedal_min_clear, 4),
        "repedal_catch_margin_sec": round(repedal_catch_margin, 4),
        "reverb_wet_scale": round(reverb_wet_scale, 4),
    }


def shape_arpeggio_clusters(
    notes: Sequence[dict],
    min_notes: int = 3,
    min_dt_sec: float = 0.015,
    max_dt_sec: float = 0.115,
    max_span_sec: float = 0.28,
    timing_smooth: float = 0.55,
    inner_vel_dip: float = 6.0,
    top_vel_boost: int = 3,
    rh_cap: int = 94,
    lh_cap: int = 90,
    min_vel: int = 10,
    require_chord_overlap: bool = True,
    min_tail_overlap_sec: float = 0.020,
    min_mean_step_semitones: float = 2.5,
) -> tuple[int, int]:
    """Smooth micro-timing jitter and shape natural velocity arcs across rolled-chord / arpeggio clusters.

    Detects strictly monotonic (ascending or descending) runs of >= `min_notes` distinct pitches
    with consecutive inter-onset gaps in `[min_dt_sec, max_dt_sec]` and total span <= `max_span_sec`.
    When `require_chord_overlap=True` (default), also verifies that the cluster behaves physically like
    a rolled chord (earlier notes sustain past the final onset by >= `min_tail_overlap_sec` and average
    pitch spacing >= `min_mean_step_semitones`), preventing false-positive warping of fast classical
    melodic scale runs and ornaments.
    Anchors the first and last note onsets (zero phrase drift), gently de-jitters internal roll timing,
    softens protruding inner passing tones, and lets the top melody note emerge cleanly.

    Returns `(clusters_shaped, notes_shaped)`.
    """
    if len(notes) < min_notes:
        return 0, 0

    ordered = sorted(range(len(notes)), key=lambda i: (float(notes[i]["st"]), int(notes[i]["pitch"])))
    clusters_shaped = 0
    notes_shaped = 0

    i = 0
    n_tot = len(ordered)
    while i < n_tot:
        run = [ordered[i]]
        direction = 0
        j = i + 1
        while j < n_tot:
            prev_n = notes[run[-1]]
            cur_n = notes[ordered[j]]
            dt = float(cur_n["st"]) - float(prev_n["st"])
            span = float(cur_n["st"]) - float(notes[run[0]]["st"])
            dp = int(cur_n["pitch"]) - int(prev_n["pitch"])
            if dt < float(min_dt_sec) or dt > float(max_dt_sec) or span > float(max_span_sec) or dp == 0:
                break
            step_dir = 1 if dp > 0 else -1
            if direction == 0:
                direction = step_dir
            elif step_dir != direction:
                break
            if any(int(notes[k]["pitch"]) == int(cur_n["pitch"]) for k in run):
                break
            run.append(ordered[j])
            j += 1

        if len(run) >= int(min_notes):
            m = len(run)
            t0 = float(notes[run[0]]["st"])
            t1 = float(notes[run[-1]]["st"])
            span = t1 - t0
            is_rolled_chord = True
            if require_chord_overlap:
                steps = [abs(int(notes[run[k + 1]]["pitch"]) - int(notes[run[k]]["pitch"])) for k in range(m - 1)]
                mean_step = sum(steps) / float(max(1, len(steps)))
                first_held = float(notes[run[0]]["et"]) >= t1 + float(min_tail_overlap_sec)
                held_cnt = sum(1 for k in range(m - 1) if float(notes[run[k]]["et"]) >= t1 + float(min_tail_overlap_sec))
                if (
                    mean_step < float(min_mean_step_semitones)
                    or not first_held
                    or (held_cnt / float(m - 1)) < 0.5
                ):
                    is_rolled_chord = False
            if is_rolled_chord and span >= float(min_dt_sec) * (m - 1) * 0.75:
                # 1. Smooth internal roll timing while keeping first & last onsets anchored
                if timing_smooth > 0.0 and m >= 3:
                    for k in range(1, m - 1):
                        idx = run[k]
                        old_st = float(notes[idx]["st"])
                        old_et = float(notes[idx]["et"])
                        u = (float(k) / float(m - 1)) ** 0.92
                        ideal_st = t0 + u * span
                        new_st = (1.0 - float(timing_smooth)) * old_st + float(timing_smooth) * ideal_st
                        prev_st = float(notes[run[k - 1]]["st"])
                        new_st = max(prev_st + 0.010, min(t1 - 0.010, new_st))
                        notes[idx]["st"] = new_st
                        notes[idx]["et"] = max(old_et, new_st + 0.04)

                # 2. Natural velocity arc: soften protruding inner tones & let top melody emerge
                v_first = float(notes[run[0]].get("calc_vel", 64))
                v_last = float(notes[run[-1]].get("calc_vel", 64))
                inner_vels: list[int] = []
                for k in range(1, m - 1):
                    idx = run[k]
                    cur_v = float(notes[idx].get("calc_vel", 64))
                    frac = float(k) / float(m - 1)
                    base_line = v_first + frac * (v_last - v_first)
                    arc_dip = float(inner_vel_dip) * float(np.sin(np.pi * frac))
                    target_v = base_line - arc_dip
                    blended = 0.35 * cur_v + 0.65 * target_v
                    cap_k = int(rh_cap) if int(notes[idx].get("staff", 1)) == 1 else int(lh_cap)
                    new_v = int(np.clip(round(blended), int(min_vel), cap_k))
                    notes[idx]["calc_vel"] = new_v
                    inner_vels.append(new_v)

                if direction > 0 and inner_vels:
                    top_idx = run[-1]
                    top_cap = int(rh_cap) if int(notes[top_idx].get("staff", 1)) == 1 else int(lh_cap)
                    cur_top = int(notes[top_idx].get("calc_vel", 64))
                    max_inner = max(inner_vels)
                    if cur_top < max_inner + int(top_vel_boost):
                        notes[top_idx]["calc_vel"] = int(np.clip(max_inner + int(top_vel_boost), int(min_vel), top_cap))

                for idx in run:
                    notes[idx]["arpeggio_shaped"] = True
                clusters_shaped += 1
                notes_shaped += m
                i = j
                continue
        i += 1

    return clusters_shaped, notes_shaped


def apply_phrase_expression_and_contrast(
    notes: Sequence[dict],
    dynamic_gamma: float = 1.0,
    phrase_arch_strength: float = 0.0,
    touch_softness: float = 0.0,
    rh_cap: int = 94,
    lh_cap: int = 90,
    min_vel: int = 10,
    high_register_start_midi: int | None = None,
    high_register_vel_cap: int | None = None,
    high_register_ramp_semitones: int = 8,
    bass_register_end_midi: int | None = None,
    bass_register_vel_cap: int | None = None,
    bass_register_ramp_semitones: int = 6,
    phrase_gap_sec: float = 0.55,
) -> int:
    """Apply macro dynamic contrast, subtle RH phrase-breathing arches, and touch-softness soft-knee.

    Acts as a clean no-op when `dynamic_gamma == 1.0`, `phrase_arch_strength <= 0.0`, and `touch_softness <= 0.0`.
    Returns the number of notes whose velocity changed.
    """
    gamma = float(dynamic_gamma)
    arch = float(max(0.0, phrase_arch_strength))
    ts = float(touch_softness)
    if not notes or (abs(gamma - 1.0) < 1e-4 and arch < 1e-4 and ts <= 1e-4):
        return 0

    all_vels = [int(n.get("calc_vel", 64)) for n in notes]
    v_pivot = float(np.clip(np.median(all_vels), 32.0, 82.0))

    # Pre-compute RH melody phrase arches (segmented by onset gaps >= phrase_gap_sec)
    arch_scale: dict[int, float] = {}
    if arch >= 1e-4:
        rh_order = sorted(
            [i for i, n in enumerate(notes) if int(n.get("staff", 1)) == 1],
            key=lambda i: (float(notes[i]["st"]), int(notes[i]["pitch"])),
        )
        phrases: list[list[int]] = []
        for idx in rh_order:
            if not phrases:
                phrases.append([idx])
            else:
                dt = float(notes[idx]["st"]) - float(notes[phrases[-1][-1]]["st"])
                if dt >= float(phrase_gap_sec) or len(phrases[-1]) >= 16:
                    phrases.append([idx])
                else:
                    phrases[-1].append(idx)
        for ph in phrases:
            if len(ph) < 4:
                continue
            m = len(ph)
            for k, idx in enumerate(ph):
                pos = float(k) / float(m - 1)
                # Subtle natural breath: softer entry/exit, warm bloom near phrase center
                arch_scale[idx] = 1.0 + arch * (float(np.sin(np.pi * pos)) - 0.55)

    adjusted = 0
    for idx, n in enumerate(notes):
        orig_v = int(n.get("calc_vel", 64))
        v = float(orig_v)
        p = int(n["pitch"])
        is_rh = int(n.get("staff", 1)) == 1
        cap = (
            effective_rh_velocity_cap(
                p, rh_cap, high_register_start_midi, high_register_vel_cap, ramp_semitones=high_register_ramp_semitones
            )
            if is_rh
            else effective_lh_velocity_cap(
                p, lh_cap, bass_register_end_midi, bass_register_vel_cap, ramp_semitones=bass_register_ramp_semitones
            )
        )

        # 1. Dynamic contrast gamma around piece median velocity
        if abs(gamma - 1.0) >= 1e-4:
            v = v_pivot * ((max(float(min_vel), v) / v_pivot) ** gamma)

        # 2. Phrase breathing arch on RH melody
        if idx in arch_scale:
            v *= arch_scale[idx]

        # 3. Touch-softness soft-knee damping above (cap - 12)
        if ts > 1e-4:
            knee = max(float(min_vel) + 10.0, float(cap) - 12.0)
            if v > knee:
                ratio = 1.0 / (1.0 + 1.5 * ts)
                v = knee + (v - knee) * ratio

        new_v = int(np.clip(round(v), int(min_vel), cap))
        if new_v != orig_v:
            n["calc_vel"] = new_v
            n["phrase_expr_adjusted"] = True
            adjusted += 1

    return adjusted


def build_performance_notes_from_raw_midi(
    raw_events: Sequence[tuple[float, float, int, int]],
    xml_notes: Sequence[dict],
    tempo_map=None,
    confirmed_ghosts: Sequence[tuple[float, int]] = (),
    split_pitch: int = 60,
    max_bar: int = 1,
    rh_cap: int = 94,
    lh_cap: int = 90,
    high_register_start_midi: int | None = None,
    high_register_vel_cap: int | None = None,
    high_register_ramp_semitones: int = 8,
    bass_register_end_midi: int | None = None,
    bass_register_vel_cap: int | None = None,
    bass_register_ramp_semitones: int = 6,
) -> tuple[list[dict], int]:
    """Build Stage 4 performance notes directly from raw TransKun MIDI (`score_raw.mid`).

    Decouples audio/performance MIDI rendering from Study Score quantization so rubato
    arpeggios and finger-hold durations never suffer grid-snapping collisions or truncation.
    Borrows only `staff` (RH/LH) and `measure` metadata from `xml_notes` without altering
    `st`, `et`, or `calc_vel`.

    Returns `(perf_notes, removed_ghost_count)`.
    """
    if not raw_events:
        return [], 0

    # 1. Remove Stage 2 confirmed ghost notes (1-to-1 closest match within 0.18s)
    kept: list[tuple[float, float, int, int]] = list(raw_events)
    removed_ghosts = 0
    for g_time, g_pitch in confirmed_ghosts:
        best_idx = -1
        best_err = 0.181
        for idx, (st_s, _, p_s, _) in enumerate(kept):
            if int(p_s) != int(g_pitch):
                continue
            err = abs(float(st_s) - float(g_time))
            if err < best_err:
                best_err = err
                best_idx = idx
        if best_idx >= 0:
            kept.pop(best_idx)
            removed_ghosts += 1

    # 2. Index XML notes by pitch solely to borrow engraved staff & measure labels
    xml_by_pitch: dict[int, list[list]] = {}
    for xn in xml_notes:
        xml_by_pitch.setdefault(int(xn["pitch"]), []).append(
            [float(xn["st"]), int(xn.get("staff", 1)), int(xn.get("measure", 1)), False]
        )

    bar_bounds: list[tuple[int, float, float]] = []
    if tempo_map is not None:
        for m in range(0, max(1, max_bar) + 1):
            try:
                t0, t1 = tempo_map.bar_bounds_sec(m)
                bar_bounds.append((m, float(t0), float(t1)))
            except Exception:
                break

    def _infer_measure(t_sec: float) -> int:
        for m, t0, t1 in bar_bounds:
            if t0 - 0.05 <= t_sec < t1:
                return m
        return bar_bounds[-1][0] if bar_bounds and t_sec >= bar_bounds[-1][1] else 1

    perf_notes: list[dict] = []
    for st_s, et_s, pitch, vel in kept:
        p = int(pitch)
        st = max(0.0, float(st_s))
        et = max(st + 0.05, float(et_s))
        staff = 1 if p >= split_pitch else 2
        measure = _infer_measure(st)

        cands = xml_by_pitch.get(p)
        if cands:
            best_i = -1
            best_err = 0.28
            for idx, item in enumerate(cands):
                if item[3]:
                    continue
                err = abs(item[0] - st)
                if err < best_err:
                    best_err = err
                    best_i = idx
            if best_i >= 0:
                cands[best_i][3] = True
                staff = cands[best_i][1]
                measure = cands[best_i][2]

        perf_notes.append(
            {
                "measure": measure,
                "st": st,
                "et": et,
                "pitch": p,
                "staff": staff,
                "arpeggiate": False,
                "raw_vel": int(vel),
                "calc_vel": int(np.clip(int(vel), 10, effective_rh_velocity_cap(p, rh_cap, high_register_start_midi, high_register_vel_cap, ramp_semitones=high_register_ramp_semitones) if staff == 1 else effective_lh_velocity_cap(p, lh_cap, bass_register_end_midi, bass_register_vel_cap, ramp_semitones=bass_register_ramp_semitones))),
                "timing_aligned_transkun": True,
                "vel_fused_transkun": True,
                "source_raw_midi": True,
            }
        )

    # Prevent same-pitch overlaps cleanly without truncating real sustains
    same_pitch: dict[int, list[dict]] = {}
    for n in perf_notes:
        same_pitch.setdefault(int(n["pitch"]), []).append(n)
    for grp in same_pitch.values():
        grp.sort(key=lambda x: x["st"])
        for i in range(len(grp) - 1):
            nxt_st = float(grp[i + 1]["st"])
            if float(grp[i]["et"]) > nxt_st - 0.012:
                grp[i]["et"] = max(float(grp[i]["st"]) + 0.04, nxt_st - 0.012)

    perf_notes.sort(key=lambda x: (x["st"], x["staff"], x["pitch"]))
    return perf_notes, removed_ghosts


def closed_loop_velocity_calibration(
    notes: Sequence[dict],
    orig: np.ndarray,
    sr_orig: int,
    rend: np.ndarray,
    sr_rend: int,
    deadband_db: float = 2.0,
    damping: float = 0.72,
    max_corr_db: float = 6.0,
    vel_db_per_decade: float = 30.0,
    cluster_sec: float = 0.030,
    rh_cap: int = 94,
    lh_cap: int = 90,
    min_vel: int = 10,
    max_rise_vel: int = 16,
    high_register_start_midi: int | None = None,
    high_register_vel_cap: int | None = None,
    high_register_max_rise_vel: int | None = None,
    high_phrase_spike_limit: int | None = None,
    high_register_ramp_semitones: int = 8,
    melody_phrase_spike_start_midi: int | None = None,
    melody_phrase_spike_limit: int | None = None,
    bass_register_end_midi: int | None = None,
    bass_register_vel_cap: int | None = None,
    bass_register_ramp_semitones: int = 6,
    bass_phrase_spike_limit: int | None = None,
) -> tuple[int, float]:
    """Closed-loop Render-Measure-Correct per-note velocity calibration.

    Accepts 1D mono or 2D `(N, C)` stereo arrays for `orig` and `rend`.
    Computes per-channel windowed FFT power spectra and averages POWER across
    channels (never summing L+R waveforms before FFT), preventing stereo AB-mic
    comb-filter nulls (e.g. 3 ms delay cancelling ~175 Hz / ~525 Hz) from causing
    false velocity boosts.

    Returns `(adjusted_note_count, median_abs_error_db)`.
    """
    orig_2d = np.asarray(orig, dtype=np.float64)
    rend_2d = np.asarray(rend, dtype=np.float64)
    if orig_2d.ndim == 1:
        orig_2d = orig_2d[:, None]
    if rend_2d.ndim == 1:
        rend_2d = rend_2d[:, None]

    if not notes or orig_2d.shape[0] < 512 or rend_2d.shape[0] < 512:
        return 0, 0.0

    # Global active-region RMS offset using channel-averaged RMS^2 (no waveform folding)
    t_first = max(0.0, min(float(n["st"]) for n in notes))
    t_last = min(
        orig_2d.shape[0] / float(sr_orig),
        rend_2d.shape[0] / float(sr_rend),
        max(float(n["et"]) for n in notes) + 0.5,
    )
    if t_last <= t_first + 0.2:
        return 0, 0.0

    o_seg = orig_2d[int(t_first * sr_orig) : int(t_last * sr_orig)]
    r_seg = rend_2d[int(t_first * sr_rend) : int(t_last * sr_rend)]
    rms2_o = float(np.mean(o_seg ** 2)) if len(o_seg) else 0.0
    rms2_r = float(np.mean(r_seg ** 2)) if len(r_seg) else 0.0
    if rms2_o < 1e-12 or rms2_r < 1e-12:
        return 0, 0.0
    global_diff_db = 10.0 * float(np.log10(rms2_r / rms2_o))

    n_fft = 16384
    fs_o = np.fft.rfftfreq(n_fft, 1.0 / sr_orig)
    fs_r = np.fft.rfftfreq(n_fft, 1.0 / sr_rend)

    def _spec_at(sig_2d: np.ndarray, sr: int, t0: float, dur: float) -> np.ndarray | None:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(sig_2d.shape[0], int(round((t0 + dur) * sr)))
        seg = sig_2d[i0:i1]
        if seg.shape[0] < 128:
            return None
        w = np.hanning(seg.shape[0])
        w_sum = float(np.sum(w)) * 0.5 + 1e-12
        n_ch = seg.shape[1]
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for ch in range(n_ch):
            acc += (np.abs(np.fft.rfft(seg[:, ch] * w, n=n_fft)) / w_sum) ** 2
        return acc / float(n_ch)

    def _pitch_db(power_spec: np.ndarray, fs: np.ndarray, sr: int, pitch: int, chord_pitches: set[int]) -> float:
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        if pitch >= 52:
            harm_weights = ((1, 1.0),) if (pitch + 12) in chord_pitches else ((1, 1.0), (2, 0.35))
        else:
            harm_weights = ((1, 1.0), (2, 1.0), (3, 0.75))
        tot = 0.0
        for h, w_h in harm_weights:
            ft = f0 * h
            if ft >= sr * 0.48:
                continue
            bw = max(ft * 0.015, 2.5)
            m = (fs >= ft - bw) & (fs <= ft + bw)
            if np.any(m):
                tot += w_h * float(np.max(power_spec[m]))
        return 10.0 * float(np.log10(max(tot, 1e-12)))

    ordered = sorted(notes, key=lambda x: (float(x["st"]), int(x["pitch"])))
    clusters: list[list[dict]] = []
    for n in ordered:
        if not clusters or (float(n["st"]) - float(clusters[-1][0]["st"])) > cluster_sec:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    # Pass A: measure per-note spectral errors and compute register-zone tonal tilt
    # (prevents dry Salamander vs warm-hall tonal brightness difference from crushing
    # high-register melody notes before Adaptive Match EQ runs).
    measured_entries: list[tuple[dict, float, float, bool, float]] = []
    zone_errs: dict[str, list[float]] = {"bass": [], "mid": [], "high": []}
    for cl in clusters:
        t_win = min(float(x["st"]) for x in cl)
        sp_o = _spec_at(orig_2d, sr_orig, t_win + 0.010, 0.165)
        sp_r = _spec_at(rend_2d, sr_rend, t_win + 0.010, 0.165)
        if sp_o is None or sp_r is None:
            continue
        sp_o_pre = _spec_at(orig_2d, sr_orig, max(0.0, t_win - 0.090), 0.075)
        io0 = max(0, int(round((t_win - 0.75) * sr_orig)))
        io1 = min(orig_2d.shape[0], int(round((t_win + 0.75) * sr_orig)))
        o_loc_rms2 = float(np.mean(orig_2d[io0:io1] ** 2)) if (io1 - io0) >= 128 else 0.0
        o_loc_db = 10.0 * float(np.log10(max(o_loc_rms2, 1e-12)))
        chord_pitches = {int(x["pitch"]) for x in cl}
        rh_top_pitch = max((int(x["pitch"]) for x in cl if int(x.get("staff", 1)) == 1), default=-1)

        for n in cl:
            p = int(n["pitch"])
            orig_db = _pitch_db(sp_o, fs_o, sr_orig, p, chord_pitches)
            rend_db = _pitch_db(sp_r, fs_r, sr_rend, p, chord_pitches)
            if max(orig_db, rend_db) < -68.0:
                continue
            if sp_o_pre is not None:
                pre_db = _pitch_db(sp_o_pre, fs_o, sr_orig, p, chord_pitches)
                if pre_db > orig_db + 4.0 and pre_db > -45.0:
                    continue

            err_db = (rend_db - orig_db) - global_diff_db
            z = "bass" if p < 52 else ("high" if p >= 76 else "mid")
            zone_errs[z].append(err_db)
            is_top_rh = int(n.get("staff", 1)) == 1 and p == rh_top_pitch
            measured_entries.append((n, err_db, orig_db, is_top_rh, o_loc_db))

    zone_bias_db = {
        z: (0.7 * float(np.median(vals)) if len(vals) >= 12 else 0.0)
        for z, vals in zone_errs.items()
    }

    adjusted = 0
    abs_errs: list[float] = []
    for n, raw_err_db, orig_db, is_top_rh, o_loc_db in measured_entries:
        p = int(n["pitch"])
        z = "bass" if p < 52 else ("high" if p >= 76 else "mid")
        err_db = raw_err_db - zone_bias_db[z]
        abs_errs.append(abs(err_db))
        if abs(err_db) <= deadband_db:
            n["closed_loop_delta_vel"] = 0
            continue

        corr_db = float(np.clip(damping * err_db, -max_corr_db, max_corr_db))
        cur_v = int(n.get("calc_vel", 64))
        raw_v = int(n.get("raw_vel", cur_v))
        is_rh = int(n.get("staff", 1)) == 1
        staff_cap = (
            effective_rh_velocity_cap(p, rh_cap, high_register_start_midi, high_register_vel_cap, ramp_semitones=high_register_ramp_semitones)
            if is_rh
            else effective_lh_velocity_cap(p, lh_cap, bass_register_end_midi, bass_register_vel_cap, ramp_semitones=bass_register_ramp_semitones)
        )
        eff_max_rise = (
            int(high_register_max_rise_vel)
            if (
                is_rh
                and high_register_start_midi is not None
                and high_register_max_rise_vel is not None
                and p >= int(high_register_start_midi)
            )
            else int(max_rise_vel)
        )
        # PR #41 Fix 4: prevent single-note +16 rebound pops in quiet/mid-soft passages
        # (e.g. 5:49 D4 raw 74->90, 6:40 Eb4 raw 72->88) by capping net positive boost to <= +6.
        is_quiet_or_non_climax = (o_loc_db <= -24.0) or (raw_v <= 75)
        if is_quiet_or_non_climax:
            eff_max_rise = min(eff_max_rise, 6)
        raw_new_v = int(round(cur_v * (10.0 ** (-corr_db / vel_db_per_decade))))
        if raw_new_v > cur_v + eff_max_rise:
            raw_new_v = cur_v + eff_max_rise
        if is_quiet_or_non_climax and raw_new_v > raw_v + 6:
            raw_new_v = raw_v + 6
        # Climax top-voice & bass foundation drop guards (PR #41): prevent pre-EQ tonal
        # tilt from crushing singing climax melody notes or bass pillars down to mf/mp.
        if is_top_rh and p >= 76 and cur_v >= 72:
            raw_new_v = max(raw_new_v, cur_v - 14)
        elif (not is_rh) and p <= 48 and orig_db > -25.0 and cur_v >= 68:
            raw_new_v = max(raw_new_v, cur_v - 12)
        new_v = int(np.clip(raw_new_v, int(min_vel), staff_cap))
        n["closed_loop_delta_vel"] = int(new_v - cur_v)
        if new_v != cur_v:
            n["calc_vel"] = new_v
            n["closed_loop_calibrated"] = True
            adjusted += 1

    # PR #41 Quiet-passage (pp / outro) local RMS alignment:
    # For passages where original local loudness <= -32 dBFS (e.g. pp outros), allow
    # deeper downward velocity attenuation (down to min_vel=8) so Salamander plays
    # genuine soft layers instead of sticking +5..+6 dB too loud.
    for cl in clusters:
        t_win = min(float(x["st"]) for x in cl)
        t_end_w = min(t_last, t_win + 1.5)
        io0, io1 = int(t_win * sr_orig), int(t_end_w * sr_orig)
        ir0, ir1 = int(t_win * sr_rend), int(t_end_w * sr_rend)
        if (io1 - io0) < 256 or (ir1 - ir0) < 256:
            continue
        o_rms2 = float(np.mean(orig_2d[io0:io1] ** 2))
        r_rms2 = float(np.mean(rend_2d[ir0:ir1] ** 2))
        if o_rms2 <= 1e-12 or r_rms2 <= 1e-12:
            continue
        o_loc_db = 10.0 * float(np.log10(o_rms2))
        r_loc_db = 10.0 * float(np.log10(r_rms2))
        if -62.0 <= o_loc_db <= -32.0:
            excess_db = (r_loc_db - o_loc_db) - global_diff_db
            if excess_db > 1.5:
                pp_corr_db = min(excess_db * 0.85, 12.0)
                scale = 10.0 ** (-pp_corr_db / 22.0)
                for n in cl:
                    cur_v = int(n.get("calc_vel", 64))
                    new_v = int(np.clip(round(cur_v * scale), 8, cur_v))
                    if new_v < cur_v:
                        n["calc_vel"] = new_v
                        n["closed_loop_delta_vel"] = int(n.get("closed_loop_delta_vel", 0)) + (new_v - cur_v)
                        n["quiet_passage_attenuated"] = True
                        adjusted += 1

    if melody_phrase_spike_start_midi is not None and melody_phrase_spike_limit is not None:
        adjusted += clamp_high_register_phrase_spikes(
            notes,
            high_register_start_midi=melody_phrase_spike_start_midi,
            phrase_spike_limit=melody_phrase_spike_limit,
            min_vel=int(min_vel),
        )
    if high_register_start_midi is not None and high_phrase_spike_limit is not None:
        adjusted += clamp_high_register_phrase_spikes(
            notes,
            high_register_start_midi=high_register_start_midi,
            phrase_spike_limit=high_phrase_spike_limit,
            min_vel=int(min_vel),
        )
    if bass_register_end_midi is not None and bass_phrase_spike_limit is not None:
        adjusted += clamp_bass_register_phrase_spikes(
            notes,
            bass_register_end_midi=bass_register_end_midi,
            phrase_spike_limit=bass_phrase_spike_limit,
            min_vel=int(min_vel),
        )

    med_err = float(np.median(abs_errs)) if abs_errs else 0.0
    return adjusted, med_err


def preserve_phrase_dynamic_swell(
    notes: Sequence[dict],
    orig: np.ndarray,
    sr_orig: int,
    rend: np.ndarray,
    sr_rend: int,
    window_sec: float = 1.5,
    deadband_db: float = 1.5,
    rh_cap: int = 108,
    lh_cap: int = 98,
    min_vel: int = 8,
    high_register_start_midi: int | None = None,
    high_register_vel_cap: int | None = None,
    high_register_ramp_semitones: int = 6,
    bass_register_end_midi: int | None = None,
    bass_register_vel_cap: int | None = None,
    bass_register_ramp_semitones: int = 6,
) -> int:
    """PR #41: Phrase-level dynamic swell preservation (crescendo/decrescendo breathing).

    Compares centered short-window (1.5s) stereo RMS envelope of `rend` vs `orig`
    relative to global RMS offset and restores flattened macro swells without
    re-lifting quiet `pp` passages or violating the `raw_vel <= 75 -> +6` pop cap.
    """
    orig_2d = np.asarray(orig, dtype=np.float64)
    rend_2d = np.asarray(rend, dtype=np.float64)
    if orig_2d.ndim == 1:
        orig_2d = orig_2d[:, None]
    if rend_2d.ndim == 1:
        rend_2d = rend_2d[:, None]
    if not notes or orig_2d.shape[0] < 512 or rend_2d.shape[0] < 512:
        return 0

    t_first = max(0.0, min(float(n["st"]) for n in notes))
    t_last = min(
        orig_2d.shape[0] / float(sr_orig),
        rend_2d.shape[0] / float(sr_rend),
        max(float(n["et"]) for n in notes) + 0.5,
    )
    if t_last <= t_first + 0.5:
        return 0

    o_seg = orig_2d[int(t_first * sr_orig) : int(t_last * sr_orig)]
    r_seg = rend_2d[int(t_first * sr_rend) : int(t_last * sr_rend)]
    rms2_o = float(np.mean(o_seg ** 2)) if len(o_seg) else 0.0
    rms2_r = float(np.mean(r_seg ** 2)) if len(r_seg) else 0.0
    if rms2_o < 1e-12 or rms2_r < 1e-12:
        return 0
    global_diff_db = 10.0 * float(np.log10(rms2_r / rms2_o))

    half_w = 0.5 * float(window_sec)
    ordered = sorted(notes, key=lambda x: (float(x["st"]), int(x["pitch"])))
    clusters: list[list[dict]] = []
    for n in ordered:
        if not clusters or (float(n["st"]) - float(clusters[-1][0]["st"])) > 0.040:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    adjusted = 0
    for cl in clusters:
        t_c = min(float(x["st"]) for x in cl)
        t0 = max(t_first, t_c - half_w)
        t1 = min(t_last, t_c + half_w)
        io0, io1 = int(t0 * sr_orig), int(t1 * sr_orig)
        ir0, ir1 = int(t0 * sr_rend), int(t1 * sr_rend)
        if (io1 - io0) < 256 or (ir1 - ir0) < 256:
            continue
        o_rms2 = float(np.mean(orig_2d[io0:io1] ** 2))
        r_rms2 = float(np.mean(rend_2d[ir0:ir1] ** 2))
        if o_rms2 <= 1e-12 or r_rms2 <= 1e-12:
            continue
        o_loc_db = 10.0 * float(np.log10(o_rms2))
        r_loc_db = 10.0 * float(np.log10(r_rms2))
        env_err_db = (r_loc_db - o_loc_db) - global_diff_db
        if abs(env_err_db) <= float(deadband_db):
            continue

        for n in cl:
            # Never double-adjust pp outro notes already handled by quiet-passage pass
            if n.get("quiet_passage_attenuated"):
                continue
            cur_v = int(n.get("calc_vel", 64))
            raw_v = int(n.get("raw_vel", cur_v))
            p = int(n["pitch"])
            is_rh = int(n.get("staff", 1)) == 1
            cap = (
                effective_rh_velocity_cap(
                    p, rh_cap, high_register_start_midi, high_register_vel_cap, ramp_semitones=high_register_ramp_semitones
                )
                if is_rh
                else effective_lh_velocity_cap(
                    p, lh_cap, bass_register_end_midi, bass_register_vel_cap, ramp_semitones=bass_register_ramp_semitones
                )
            )
            if env_err_db < -float(deadband_db):
                # Flattened crescendo / climax swell: lift strong/medium-strong notes
                if o_loc_db <= -26.0 or raw_v < 64:
                    continue
                corr_db = min((-env_err_db) * 0.70, 5.0)
                scale = 10.0 ** (corr_db / 24.0)
                max_target = min(cap, raw_v + 6) if raw_v <= 75 else min(cap, raw_v + 10)
                new_v = int(np.clip(round(cur_v * scale), cur_v, max_target))
            else:
                # Flattened decrescendo / mid-soft valley (above pp -32 dBFS threshold)
                if o_loc_db <= -32.0 or o_loc_db > -20.0:
                    continue
                corr_db = min(env_err_db * 0.75, 6.0)
                scale = 10.0 ** (-corr_db / 24.0)
                new_v = int(np.clip(round(cur_v * scale), int(min_vel), cur_v))

            if new_v != cur_v:
                n["calc_vel"] = new_v
                n["phrase_swell_adjusted"] = True
                adjusted += 1

    return adjusted


def enforce_top_voice_voicing_floor(
    notes: list[dict],
    chord_window_sec: float = 0.035,
    min_top_lead_rh: int = 4,
    min_inner_vel_trigger: int = 45,
    min_raw_vel: int = 58,
    min_closed_loop_delta: int = -14,
    max_single_lift: int = 16,
    max_above_raw_vel: int = 10,
    max_above_raw_vel_mid: int = 6,
    rh_cap: int = 108,
    lh_cap: int = 98,
    high_register_start_midi: int | None = None,
    high_register_vel_cap: int | None = None,
    high_register_ramp_semitones: int = 6,
    suspect_weak_notes: Sequence[tuple[float, int]] = (),
    suspect_high_min_midi: int = 72,
    suspect_tol_sec: float = 0.15,
) -> int:
    """PR #41: Evidence-gated voicing floor preventing climax inversion without overshoot.

    Raises the top melody note in a simultaneous chord ONLY when:
      1. `raw_vel >= min_raw_vel` (never force-lifts genuinely soft high notes).
      2. Closed-loop acoustic calibration did not strongly attenuate this note or
         its measure's high register (`closed_loop_delta_vel > min_closed_loop_delta`)
         and it is not in a quiet `pp` passage.
      3. Single lift is bounded by `<= max_single_lift` (+16) and final velocity
         never exceeds `raw_vel + max_above_raw_vel` (+8) or staff cap.
    """
    if not notes:
        return 0

    # Pre-compute per-measure high-register median closed-loop delta to respect band attenuation
    meas_hi_deltas: dict[int, list[int]] = {}
    for n in notes:
        if "closed_loop_delta_vel" in n and int(n["pitch"]) >= 72:
            meas_hi_deltas.setdefault(int(n.get("measure", 0)), []).append(int(n["closed_loop_delta_vel"]))
    meas_hi_med = {m: float(np.median(ds)) for m, ds in meas_hi_deltas.items() if ds}
    suspect_by_pitch: dict[int, list[float]] = {}
    for s_t, s_p in suspect_weak_notes:
        suspect_by_pitch.setdefault(int(s_p), []).append(float(s_t))

    adjusted = 0
    for staff_id in (1, 2):
        hand_notes = sorted(
            (n for n in notes if int(n.get("staff", 1)) == staff_id),
            key=lambda x: (float(x["st"]), int(x["pitch"])),
        )
        if len(hand_notes) < 2:
            continue
        clusters: list[list[dict]] = []
        for n in hand_notes:
            if not clusters or (float(n["st"]) - float(clusters[-1][0]["st"])) > chord_window_sec:
                clusters.append([n])
            else:
                clusters[-1].append(n)

        lead = int(min_top_lead_rh) if staff_id == 1 else 0
        for cl in clusters:
            if len(cl) < 2:
                continue
            top_n = max(cl, key=lambda x: int(x["pitch"]))
            if top_n.get("quiet_passage_attenuated"):
                continue
            inner_vels = [int(x.get("calc_vel", 64)) for x in cl if x is not top_n]
            if not inner_vels:
                continue
            max_inner = max(inner_vels)
            if max_inner < int(min_inner_vel_trigger):
                continue

            raw_v = int(top_n.get("raw_vel", top_n.get("calc_vel", 64)))
            top_p = int(top_n["pitch"])
            is_suspect_weak = False
            if top_p >= int(suspect_high_min_midi):
                s_times = suspect_by_pitch.get(top_p)
                if s_times and any(abs(float(top_n["st"]) - s_t) <= float(suspect_tol_sec) for s_t in s_times):
                    is_suspect_weak = True
            if is_suspect_weak:
                continue

            cl_delta = int(top_n.get("closed_loop_delta_vel", 0))
            m_num = int(top_n.get("measure", 0))
            allow_top_lift = (
                raw_v >= int(min_raw_vel)
                and cl_delta > int(min_closed_loop_delta)
                and not (top_p >= 72 and m_num in meas_hi_med and meas_hi_med[m_num] <= float(min_closed_loop_delta))
            )

            cur_v = int(top_n.get("calc_vel", 64))
            final_top_v = cur_v
            if allow_top_lift:
                cap = (
                    effective_rh_velocity_cap(
                        top_p,
                        rh_cap,
                        high_register_start_midi,
                        high_register_vel_cap,
                        ramp_semitones=high_register_ramp_semitones,
                    )
                    if staff_id == 1
                    else int(lh_cap)
                )
                eff_above_raw = int(max_above_raw_vel) if raw_v >= 76 else int(max_above_raw_vel_mid)
                target_v = min(
                    cap,
                    max_inner + lead,
                    cur_v + int(max_single_lift),
                    raw_v + eff_above_raw,
                )
                if cur_v < target_v:
                    top_n["calc_vel"] = int(target_v)
                    top_n["top_voice_floored"] = True
                    final_top_v = int(target_v)
                    adjusted += 1

            # PR #42: On forte RH chords where inner notes still equal or overpower the top melody
            # (including when top-note lift was capped or closed-loop attenuated), gently duck
            # protruding inner tones (max -14 vel) so the top voice leads cleanly without lifting
            # the top note or causing any high-register overshoot.
            if staff_id == 1 and max_inner >= final_top_v and (raw_v >= 52 or max_inner >= 58):
                inner_ceil = max(34, final_top_v - 4)
                for x in cl:
                    if x is top_n:
                        continue
                    xv = int(x.get("calc_vel", 64))
                    if xv > inner_ceil:
                        ducked = max(inner_ceil, xv - 14)
                        if ducked < xv:
                            x["calc_vel"] = ducked
                            x["inner_voicing_ducked"] = True
                            adjusted += 1

    return adjusted


def bridge_short_strong_notes_across_pedal_gaps(
    notes: list[dict],
    controllers: list[dict],
    rate: int = 48000,
    min_vel: int = 55,
    min_raw_vel: int = 62,
    short_dur_sec: float = 0.100,
    target_min_dur_sec: float = 0.110,
    pedal_gap_window_sec: float = 0.120,
    next_same_pitch_margin_sec: float = 0.120,
    catch_overlap_sec: float = 0.025,
    suspect_weak_notes: Sequence[tuple[float, int]] = (),
    suspect_high_min_midi: int = 72,
    suspect_tol_sec: float = 0.15,
) -> int:
    """PR #41: Evidence-gated anti-starve pedal-gap bridge for short strong notes.

    Extends strong notes (`vel >= min_vel`, `raw_vel >= min_raw_vel`, `dur < short_dur_sec`)
    whose release falls into a CC64 pedal-up gap so the piano damper does not choke
    the string at 50 ms before body resonance develops. Skips weak raw-MIDI notes and
    high-register notes (`>= C5`) flagged as suspect weak fundamental in pitch_audit.
    """
    if not notes:
        return 0

    cc64 = sorted(
        (c for c in controllers if int(c.get("controller", 0)) == 64),
        key=lambda c: int(c.get("sample", 0)),
    )
    down_spans: list[tuple[float, float]] = []
    down_starts: list[float] = []
    cur_down: float | None = None
    for c in cc64:
        t_c = float(c.get("sample", 0)) / float(rate)
        val = int(c.get("value", 0))
        if val >= 64 and cur_down is None:
            cur_down = t_c
            down_starts.append(t_c)
        elif val < 64 and cur_down is not None:
            down_spans.append((cur_down, t_c))
            cur_down = None
    if cur_down is not None:
        down_spans.append((cur_down, 1e9))

    def _pedal_covers_safely(t_rel: float) -> bool:
        for a, b in down_spans:
            if a <= t_rel <= (b - 0.025):
                return True
        return False

    suspect_by_pitch: dict[int, list[float]] = {}
    for s_t, s_p in suspect_weak_notes:
        suspect_by_pitch.setdefault(int(s_p), []).append(float(s_t))

    trill_note_ids = {id(notes[i]) for i in range(len(notes)) if _is_rapid_trill_note(notes, i)}

    by_pitch: dict[int, list[dict]] = {}
    for n in notes:
        by_pitch.setdefault(int(n["pitch"]), []).append(n)
    for plist in by_pitch.values():
        plist.sort(key=lambda x: float(x["st"]))

    bridged = 0
    for plist in by_pitch.values():
        for idx, n in enumerate(plist):
            if id(n) in trill_note_ids:
                continue
            vel = int(n.get("calc_vel", 64))
            raw_v = int(n.get("raw_vel", vel))
            if vel < int(min_vel) or raw_v < int(min_raw_vel):
                continue
            st = float(n["st"])
            et = float(n["et"])
            if (et - st) >= float(short_dur_sec) - 1e-6:
                continue
            pitch = int(n["pitch"])
            if pitch >= int(suspect_high_min_midi):
                s_times = suspect_by_pitch.get(pitch)
                if s_times and any(abs(st - s_t) <= float(suspect_tol_sec) for s_t in s_times):
                    continue
            if _pedal_covers_safely(et):
                continue

            next_same_st = float(plist[idx + 1]["st"]) if (idx + 1) < len(plist) else None
            if next_same_st is not None and (next_same_st - st) <= float(next_same_pitch_margin_sec):
                continue

            # Find next CC64 pedal-down within pedal_gap_window_sec after onset
            next_down = None
            for td in down_starts:
                if td > st and td <= (st + float(pedal_gap_window_sec)):
                    next_down = td
                    break

            desired_et = st + float(target_min_dur_sec)
            if next_down is not None:
                desired_et = min(desired_et, next_down + float(catch_overlap_sec))
            if next_same_st is not None:
                desired_et = min(desired_et, next_same_st - 0.015)

            if desired_et > et + 1e-4:
                n["et"] = desired_et
                n["anti_starve_bridged"] = True
                bridged += 1

    return bridged


def audio_guided_legato_bridge(
    notes: list[dict],
    controllers: list[dict],
    orig: np.ndarray,
    sr_orig: int,
    rate: int = 48000,
    min_unpedaled_gap_sec: float = 0.35,
    min_vel: int = 22,
    max_vel: int = 65,
    max_short_dur_sec: float = 0.160,
    max_bridge_dur_sec: float = 0.320,
    legato_overlap_sec: float = 0.020,
    max_decay_drop_db: float = 13.0,
    min_post_db: float = -58.0,
    suspect_weak_notes: Sequence[tuple[float, int]] = (),
    suspect_high_min_midi: int = 72,
    suspect_tol_sec: float = 0.15,
) -> int:
    """PR #41: Audio-guided legato bridge for unpedaled soft/medium passages (e.g. 0:00-0:10).

    When neural transcription misses shallow pedal leaving CC64=0 gaps > `min_unpedaled_gap_sec`,
    soft/medium notes (`vel` 22..65, `dur < 160ms`) can cut off abruptly and sound mechanical.
    This pass checks the original stereo audio's pitch-band energy 50-250ms after nominal
    MIDI release: if resonance clearly continues (proving finger-legato or shallow pedal rather
    than crisp staccato), it extends the note to overlap the next same-staff note by ~20ms
    (capped by the actual audio sustain window and `max_bridge_dur_sec=320ms`).
    """
    orig_2d = np.asarray(orig, dtype=np.float64)
    if orig_2d.ndim == 1:
        orig_2d = orig_2d[:, None]
    if not notes or orig_2d.shape[0] < 512:
        return 0

    orig_dur = orig_2d.shape[0] / float(sr_orig)
    cc64 = sorted(
        (c for c in controllers if int(c.get("controller", 0)) == 64),
        key=lambda c: int(c.get("sample", 0)),
    )

    # Build unpedaled (CC64 < 64) intervals lasting >= min_unpedaled_gap_sec
    unpedaled_spans: list[tuple[float, float]] = []
    pedal_down = False
    up_start = 0.0
    for c in cc64:
        t_c = float(c.get("sample", 0)) / float(rate)
        val = int(c.get("value", 0))
        if val >= 64 and not pedal_down:
            if (t_c - up_start) >= float(min_unpedaled_gap_sec):
                unpedaled_spans.append((up_start, t_c))
            pedal_down = True
        elif val < 64 and pedal_down:
            up_start = t_c
            pedal_down = False
    if not pedal_down and (orig_dur - up_start) >= float(min_unpedaled_gap_sec):
        unpedaled_spans.append((up_start, orig_dur))
    if not unpedaled_spans:
        return 0

    def _in_unpedaled_span(t_val: float) -> bool:
        for a, b in unpedaled_spans:
            if a <= t_val <= b:
                return True
        return False

    n_fft = 8192
    fs = np.fft.rfftfreq(n_fft, 1.0 / sr_orig)

    def _pitch_band_db(t0: float, t1: float, pitch: int) -> float:
        i0 = max(0, int(round(t0 * sr_orig)))
        i1 = min(orig_2d.shape[0], int(round(t1 * sr_orig)))
        seg = orig_2d[i0:i1]
        if seg.shape[0] < 64:
            return -120.0
        w = np.hanning(seg.shape[0])
        w_sum = float(np.sum(w)) * 0.5 + 1e-12
        n_ch = seg.shape[1]
        pwr = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for ch in range(n_ch):
            pwr += (np.abs(np.fft.rfft(seg[:, ch] * w, n=n_fft)) / w_sum) ** 2
        pwr /= float(n_ch)
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        tot = 0.0
        for h, w_h in ((1, 1.0), (2, 0.5)):
            ft = f0 * h
            if ft >= sr_orig * 0.48:
                continue
            bw = max(ft * 0.025, 4.0)
            m = (fs >= ft - bw) & (fs <= ft + bw)
            if np.any(m):
                tot += w_h * float(np.max(pwr[m]))
        return 10.0 * float(np.log10(max(tot, 1e-12)))

    trill_note_ids = {id(notes[i]) for i in range(len(notes)) if _is_rapid_trill_note(notes, i)}
    suspect_by_pitch: dict[int, list[float]] = {}
    for s_t, s_p in suspect_weak_notes:
        suspect_by_pitch.setdefault(int(s_p), []).append(float(s_t))

    by_staff: dict[int, list[dict]] = {}
    by_pitch: dict[int, list[dict]] = {}
    for n in notes:
        by_staff.setdefault(int(n.get("staff", 1)), []).append(n)
        by_pitch.setdefault(int(n["pitch"]), []).append(n)
    for lst in by_staff.values():
        lst.sort(key=lambda x: (float(x["st"]), int(x["pitch"])))
    for lst in by_pitch.values():
        lst.sort(key=lambda x: float(x["st"]))

    next_staff_onset: dict[int, float] = {}
    for lst in by_staff.values():
        for i, n in enumerate(lst):
            st_i = float(n["st"])
            for j in range(i + 1, len(lst)):
                st_j = float(lst[j]["st"])
                if st_j > st_i + 0.020:
                    next_staff_onset[id(n)] = st_j
                    break

    next_pitch_onset: dict[int, float] = {}
    for lst in by_pitch.values():
        for i in range(len(lst) - 1):
            next_pitch_onset[id(lst[i])] = float(lst[i + 1]["st"])

    bridged = 0
    for n in notes:
        if id(n) in trill_note_ids:
            continue
        vel = int(n.get("calc_vel", 64))
        raw_v = int(n.get("raw_vel", vel))
        if not (int(min_vel) <= vel <= int(max_vel)) or raw_v < 18:
            continue
        st = float(n["st"])
        et = float(n["et"])
        if (et - st) >= float(max_short_dur_sec) - 1e-6:
            continue
        if not (_in_unpedaled_span(st) and _in_unpedaled_span(et)):
            continue
        pitch = int(n["pitch"])
        if pitch >= int(suspect_high_min_midi):
            s_times = suspect_by_pitch.get(pitch)
            if s_times and any(abs(st - s_t) <= float(suspect_tol_sec) for s_t in s_times):
                continue

        # Check original audio resonance 50-150ms & 150-250ms after nominal MIDI release
        atk_db = _pitch_band_db(st, min(et + 0.020, st + 0.075), pitch)
        post1_db = _pitch_band_db(et + 0.050, et + 0.150, pitch)
        if post1_db < float(min_post_db) or (atk_db - post1_db) > float(max_decay_drop_db):
            continue  # Crisp dry staccato in original audio -> preserve short release

        post2_db = _pitch_band_db(et + 0.150, et + 0.250, pitch)
        if post2_db >= (float(min_post_db) - 2.0) and (atk_db - post2_db) <= (float(max_decay_drop_db) + 5.0):
            audio_decay_end = et + 0.250
        else:
            audio_decay_end = et + 0.150

        nxt_st = next_staff_onset.get(id(n))
        legato_target = (nxt_st + float(legato_overlap_sec)) if nxt_st is not None else audio_decay_end
        desired_et = min(legato_target, audio_decay_end, st + float(max_bridge_dur_sec))
        nxt_same = next_pitch_onset.get(id(n))
        if nxt_same is not None:
            desired_et = min(desired_et, nxt_same - 0.015)

        if desired_et > et + 0.010:
            n["et"] = desired_et
            n["audio_guided_legato_bridged"] = True
            bridged += 1

    return bridged
