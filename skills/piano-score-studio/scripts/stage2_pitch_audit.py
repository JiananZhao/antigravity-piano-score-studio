"""Stage 2: Deep harmonic pitch audit for minor-2nd clashes, ghost notes, and out-of-scale tones."""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from tempo_map import TempoMap, load_tempo_map
from style_analyzer import load_style_profile, scale_pcs_from_key_fifths

STEP_MAP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def parse_xml_onsets(
    xml_path: Path,
    bpm: float,
    beats_per_bar: int,
    first_downbeat: float,
    beat_type: int | None = None,
    tempo_map: TempoMap | None = None,
) -> list[dict]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    divisions = int(root.findtext(".//attributes/divisions", "2"))
    xml_beat_type = int(root.findtext(".//attributes/time/beat-type", "4"))
    eff_beat_type = int(beat_type) if beat_type is not None else xml_beat_type
    beat_s = 60.0 / bpm
    quarter_s = beat_s * (eff_beat_type / 4.0)
    unit_s = quarter_s / float(divisions)
    beat_units = max(1e-9, (divisions * 4.0) / float(eff_beat_type))
    bar_units = (beats_per_bar * divisions * 4) // eff_beat_type
    bar_s = beats_per_bar * beat_s

    notes = []
    for m in root.findall(".//part/measure"):
        b = int(m.attrib["number"])
        implicit = m.attrib.get("implicit") == "yes"
        # Compute bar note sum for pickup length
        cur = 0
        last_on = 0
        m_items = []
        max_end = 0
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration"))
            elif el.tag == "note":
                is_ch = el.find("chord") is not None
                dur = int(el.findtext("duration"))
                on = last_on if is_ch else cur
                if not is_ch:
                    last_on = cur
                    cur += dur
                    max_end = max(max_end, cur)
                p = el.find("pitch")
                if p is None:
                    continue
                if any(t.attrib.get("type") == "stop" for t in el.findall("tie")):
                    continue
                midi = (int(p.findtext("octave")) + 1) * 12 + STEP_MAP[p.findtext("step")] + int(p.findtext("alter", "0"))
                staff = int(el.findtext("staff", "1"))
                m_items.append((on, dur, midi, staff))

        bar_slot_rel_bar1 = (-max_end) if (b == 0 and implicit) else ((b - 1) * bar_units)
        t_bar_start = (first_downbeat - max_end * unit_s) if (b == 0 and implicit) else (first_downbeat + (b - 1) * bar_s)
        for on, dur, midi, staff in m_items:
            beat_on = on / beat_units
            if tempo_map is not None and tempo_map.is_rubato:
                t_on = tempo_map.slot_to_sec(bar_slot_rel_bar1 + on, divisions)
                t_off = tempo_map.slot_to_sec(bar_slot_rel_bar1 + on + dur, divisions)
                dur_s = max(0.01, t_off - t_on)
            else:
                t_on = t_bar_start + on * unit_s
                dur_s = dur * unit_s
            notes.append(
                {
                    "measure": b,
                    "beat": round(beat_on + 1.0, 2),
                    "t_on": t_on,
                    "dur_s": dur_s,
                    "midi": midi,
                    "name": f"{PC_NAMES[midi % 12]}{midi // 12 - 1}",
                    "staff": staff,
                }
            )
    return notes


def parse_midi_onsets(
    midi_path: Path,
    bpm: float,
    beats_per_bar: int,
    first_downbeat: float,
    beat_type: int = 4,
    tempo_map: TempoMap | None = None,
    has_pickup: bool = False,
    bar1_offset_quarters: float | None = None,
) -> list[dict]:
    """Parse note onsets directly from quantized score MIDI + TempoMap (P1-5).

    Eliminates the lossy MuseScore MIDI->MusicXML round-trip so Stage 2 works
    identically with or without MuseScore / --skip-pdf and preserves Bar 0 pickups.
    """
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    beat_quarters = 4.0 / float(beat_type)
    bar_quarters = float(beats_per_bar) * beat_quarters
    pickup_offset_q = float(bar1_offset_quarters) if bar1_offset_quarters is not None else (bar_quarters if has_pickup else 0.0)
    q_sec = 60.0 / float(bpm)

    out: list[dict] = []
    for tr_idx, track in enumerate(mid.tracks):
        abs_tick = 0
        active: dict[int, list[dict]] = {}
        for msg in track:
            abs_tick += msg.time
            score_q = (abs_tick / float(tpb)) - pickup_offset_q
            if tempo_map is not None:
                t_cur = float(tempo_map.q_to_sec(score_q))
            else:
                t_cur = float(first_downbeat) + score_q * q_sec
            if msg.type == "note_on" and msg.velocity > 0:
                if score_q < -1e-6:
                    measure = 0
                    beat = ((score_q + bar_quarters) / beat_quarters) + 1.0
                else:
                    measure = int(math.floor(score_q / bar_quarters + 1e-6)) + 1
                    beat = ((score_q - (measure - 1) * bar_quarters) / beat_quarters) + 1.0
                staff = 1 if int(msg.note) >= 60 else 2
                if len(mid.tracks) >= 3 and tr_idx in (1, 2):
                    staff = tr_idx
                entry = {
                    "measure": measure,
                    "beat": round(max(1.0, beat), 3),
                    "t_on": t_cur,
                    "dur_sec": None,
                    "midi": int(msg.note),
                    "vel": int(msg.velocity),
                    "name": f"{PC_NAMES[int(msg.note) % 12]}{int(msg.note) // 12 - 1}",
                    "staff": staff,
                }
                out.append(entry)
                active.setdefault(int(msg.note), []).append(entry)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                stack = active.get(int(msg.note))
                if stack:
                    entry = stack.pop(0)
                    entry["dur_sec"] = round(max(0.0, t_cur - float(entry["t_on"])), 4)
    out.sort(key=lambda n: (n["t_on"], n["midi"]))
    return out


def harmonic_evidence(audio: np.ndarray, sr: int, t_on: float, midi: int) -> dict:
    """Compute harmonic f0/SNR/onset-gain evidence.

    Accepts 1D mono or 2D `(N, C)` stereo arrays. For multi-channel audio, averages
    per-channel FFT POWER before taking amplitude (`sqrt(mean(|FFT|^2))`), preventing
    wide-stereo phase cancellation from corrupting ghost-note onset detection.
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples, n_ch = arr.shape
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    i0 = max(0, int((t_on - 0.01) * sr))
    i1 = min(n_samples, int((t_on + 0.14) * sr))
    ip0 = max(0, int((t_on - 0.12) * sr))
    ip1 = max(1, int((t_on - 0.02) * sr))
    ch, pre = arr[i0:i1], arr[ip0:ip1]
    if ch.shape[0] < 128:
        return {"f0_db": -80.0, "snr_db": 0.0, "og_db": 0.0}

    def _rms_amp_spec(seg: np.ndarray) -> np.ndarray:
        n_s = seg.shape[0]
        w = np.hanning(n_s) if n_s >= 64 else np.ones(max(1, n_s))
        pwr = np.zeros(16384 // 2 + 1, dtype=np.float64)
        denom = float(n_s) + 1e-12
        for c in range(n_ch):
            amp = np.abs(np.fft.rfft(seg[:, c] * w, n=16384)) / denom
            pwr += amp * amp
        return np.sqrt(pwr / float(n_ch))

    spec = _rms_amp_spec(ch)
    spec_pre = _rms_amp_spec(pre) if pre.shape[0] >= 1 else np.zeros_like(spec)
    fs = np.fft.rfftfreq(16384, 1.0 / sr)

    snrs, ogs = [], []
    f0_db = -80.0
    max_freq = min(float(sr) * 0.45, 12000.0)
    for h in (1, 2, 3):
        fh = f0 * h
        if fh > max_freq:
            break
        bw = max(fh * 0.025, 4.0)
        m = (fs >= fh - bw) & (fs <= fh + bw)
        bg = (fs >= fh - 5 * bw) & (fs <= fh + 5 * bw) & (~m)
        if not np.any(m) or not np.any(bg):
            break
        pk = float(np.max(spec[m])) + 1e-12
        bg_m = float(np.median(spec[bg])) + 1e-12
        pre_pk = float(np.max(spec_pre[m])) + 1e-12
        if h == 1:
            f0_db = 20.0 * np.log10(pk)
        snrs.append(20.0 * np.log10(pk / bg_m))
        ogs.append(20.0 * np.log10(pk / pre_pk))
    return {
        "f0_db": round(f0_db, 2),
        "snr_db": round(float(np.mean(snrs)) if snrs else 0.0, 2),
        "og_db": round(float(np.max(ogs)) if ogs else 0.0, 2),
    }



def audit_extreme_register_outliers(
    notes: list[dict],
    isolation_semitones: int = 12,
    neighbor_window_sec: float = 0.75,
    ghost_og_db: float = 3.0,
    weak_snr_db: float = 10.0,
    overtone_f0_gap_db: float = 12.0,
    isolated_high_min_midi: int = 93,
    isolated_high_max_dur_sec: float = 0.08,
    isolated_high_neighbor_window_sec: float = 2.0,
    isolated_high_neighbor_min_midi: int = 84,
) -> tuple[list[dict], list[dict]]:
    """PR-C: Acoustic-evidence audit for isolated extreme-register outliers (no hardcoded pitch ceiling).

    Flags a note as a candidate outlier only when it is BOTH:
      1. Statistically isolated from its local register neighborhood (> `isolation_semitones` above local p90
         or below local p10, and no neighboring note within `neighbor_window_sec` is within 7 semitones).
      2. Acoustically unsupported: weak onset gain (`og_db < ghost_og_db`), low harmonic SNR (`snr_db < weak_snr_db`),
         OR frequency-coincident with an overtone (h=2..6) of a simultaneous stronger lower note.
    Genuine strong high/low-register notes with independent acoustic onset & SNR are kept (`REAL_EXTREME_NOTE`).
    """
    if len(notes) < 8:
        return [], []

    outliers: list[dict] = []
    confirmed: list[dict] = []
    n_tot = len(notes)

    for idx, n in enumerate(notes):
        lo_i = max(0, idx - 24)
        hi_i = min(n_tot, idx + 25)
        local_pitches = [notes[k]["midi"] for k in range(lo_i, hi_i) if k != idx]
        if len(local_pitches) < 6:
            continue
        p90 = float(np.percentile(local_pitches, 90))
        p10 = float(np.percentile(local_pitches, 10))
        midi = int(n["midi"])
        is_high_out = midi > (p90 + isolation_semitones)
        is_low_out = midi < (p10 - isolation_semitones)
        t_on = float(n["t_on"])
        note_dur = n.get("raw_dur_sec")
        if note_dur is None:
            note_dur = n.get("dur_sec")
        high_neighbors_2s = sum(
            1
            for k in range(n_tot)
            if k != idx
            and abs(float(notes[k]["t_on"]) - t_on) <= isolated_high_neighbor_window_sec
            and int(notes[k]["midi"]) >= isolated_high_neighbor_min_midi
        )
        time_local_pitches = [
            int(notes[k]["midi"])
            for k in range(n_tot)
            if k != idx and abs(float(notes[k]["t_on"]) - t_on) <= isolated_high_neighbor_window_sec
        ]
        isolated_high_glitch = (
            midi >= isolated_high_min_midi
            and note_dur is not None
            and float(note_dur) <= isolated_high_max_dur_sec
            and high_neighbors_2s == 0
            and bool(time_local_pitches)
            and (midi - max(time_local_pitches)) >= 18
        )
        if not (is_high_out or is_low_out or isolated_high_glitch):
            continue

        # Must be genuinely isolated in time+pitch (not part of a real high/low melodic phrase or chord)
        has_pitch_neighbor = any(
            k != idx
            and abs(float(notes[k]["t_on"]) - t_on) <= neighbor_window_sec
            and abs(int(notes[k]["midi"]) - midi) <= 7
            for k in range(lo_i, hi_i)
        )
        if has_pitch_neighbor:
            continue

        # Check whether f0 is explained as an overtone (h=2..6) of a simultaneous stronger lower note
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        overtone_of: dict | None = None
        if is_high_out:
            for k in range(lo_i, hi_i):
                if k == idx:
                    continue
                other = notes[k]
                if int(other["midi"]) >= midi or abs(float(other["t_on"]) - t_on) > 0.08:
                    continue
                f_low = 440.0 * (2.0 ** ((int(other["midi"]) - 69) / 12.0))
                ratio = f0 / max(1e-6, f_low)
                nearest_h = int(round(ratio))
                if 2 <= nearest_h <= 6 and abs(ratio - nearest_h) / nearest_h <= 0.025:
                    if float(other.get("f0_db", -80.0)) >= float(n.get("f0_db", -80.0)) + 6.0:
                        overtone_of = other
                        break

        f0_db = float(n.get("f0_db", -80.0))
        snr_db = float(n.get("snr_db", 0.0))
        og_db = float(n.get("og_db", 0.0))
        weak_acoustic = (og_db < ghost_og_db) or (snr_db < weak_snr_db)
        overtone_ghost = overtone_of is not None and (
            (float(overtone_of.get("f0_db", -80.0)) - f0_db) >= overtone_f0_gap_db or og_db < (ghost_og_db + 3.0)
        )
        # PR-C2 / PR-E8 safe deletion policy: delete when explained as an overtone of a simultaneous
        # stronger lower note OR an ultra-short completely isolated extreme-high harmonic glitch.
        if overtone_ghost or isolated_high_glitch:
            verdict = "CONFIRMED_REGISTER_GHOST"
        elif weak_acoustic:
            verdict = "SUSPECT_WEAK_OUTLIER"
        else:
            verdict = "REAL_EXTREME_NOTE"

        item = {
            "measure": n.get("measure", 0),
            "beat": n.get("beat", 1.0),
            "t_on": round(t_on, 4),
            "note": n.get("name", str(midi)),
            "weaker_midi": midi,
            "direction": "high" if is_high_out else "low",
            "local_p90": round(p90, 1),
            "local_p10": round(p10, 1),
            "dur_sec": round(float(note_dur), 4) if note_dur is not None else None,
            "high_neighbors_2s": int(high_neighbors_2s),
            "f0_db": f0_db,
            "snr_db": snr_db,
            "og_db": og_db,
            "overtone_of": overtone_of.get("name") if overtone_of else ("isolated_high_glitch" if isolated_high_glitch else None),
            "verdict": verdict,
        }
        outliers.append(item)
        if verdict == "CONFIRMED_REGISTER_GHOST":
            confirmed.append(item)

    return outliers, confirmed


def is_trill_ornament_note(
    notes: list[dict],
    target: dict,
    window_sec: float = 0.250,
    max_alt_gap_sec: float = 0.140,
) -> bool:
    """Return True if `target` sits inside or closes a rapid semitone/whole-tone trill."""
    t_on = float(target.get("t_eval", target["t_on"]))
    midi = int(target["midi"])
    staff = target.get("staff")
    nearby: list[tuple[float, int]] = []
    for other in notes:
        if other is target:
            continue
        other_staff = other.get("staff")
        if staff is not None and other_staff is not None and int(other_staff) != int(staff):
            continue
        ot = float(other.get("t_eval", other["t_on"]))
        dt = abs(ot - t_on)
        if dt <= float(window_sec):
            om = int(other["midi"])
            if (midi - 2) <= om <= (midi + 3):
                nearby.append((ot, om))
    if len(nearby) < 3:
        return False
    nearby.sort(key=lambda x: x[0])
    # Count rapid 1-2 semitone alternations among nearby notes
    alt_steps = 0
    for k in range(len(nearby) - 1):
        dt_step = nearby[k + 1][0] - nearby[k][0]
        dp_step = abs(nearby[k + 1][1] - nearby[k][1])
        if 0.010 <= dt_step <= float(max_alt_gap_sec) and 1 <= dp_step <= 2:
            alt_steps += 1
    return alt_steps >= 2


def audit_minor2nd_clashes(
    notes: list[dict],
    ghost_f0_gap_db: float = 12.0,
    ghost_og_db: float = 3.0,
) -> tuple[list[dict], list[dict]]:
    """Audit simultaneous minor-2nd clashes while exempting trill-closing grace/neighbor tones."""
    by_bucket: dict[int, list[dict]] = {}
    for n in notes:
        by_bucket.setdefault(int(round(float(n["t_on"]) / 0.04)), []).append(n)

    clashes: list[dict] = []
    confirmed_ghosts: list[dict] = []
    for _, grp in sorted(by_bucket.items()):
        grp_s = sorted(grp, key=lambda x: int(x["midi"]))
        for i in range(len(grp_s)):
            for j in range(i + 1, len(grp_s)):
                if int(grp_s[j]["midi"]) - int(grp_s[i]["midi"]) == 1:
                    a, b = grp_s[i], grp_s[j]
                    weaker, stronger = (a, b) if float(a["f0_db"]) < float(b["f0_db"]) else (b, a)
                    gap_db = float(stronger["f0_db"]) - float(weaker["f0_db"])
                    is_trill_grace = is_trill_ornament_note(notes, weaker)
                    is_ghost = (not is_trill_grace) and (
                        gap_db > float(ghost_f0_gap_db) or float(weaker["og_db"]) < float(ghost_og_db)
                    )
                    if is_trill_grace:
                        verdict = "REAL_TRILL_ORNAMENT"
                    elif is_ghost:
                        verdict = "CONFIRMED_GHOST"
                    else:
                        verdict = "REAL_DISSONANCE"
                    item = {
                        "measure": weaker.get("measure", 0),
                        "beat": weaker.get("beat", 1.0),
                        "t_on": round(float(weaker["t_on"]), 4),
                        "clash_pair": [a.get("name", str(a["midi"])), b.get("name", str(b["midi"]))],
                        "weaker_note": weaker.get("name", str(weaker["midi"])),
                        "weaker_midi": int(weaker["midi"]),
                        "f0_gap_db": round(gap_db, 2),
                        "weaker_og_db": weaker["og_db"],
                        "verdict": verdict,
                    }
                    clashes.append(item)
                    if is_ghost:
                        confirmed_ghosts.append(item)
    return clashes, confirmed_ghosts


def audit_isolated_high_pulse_ghosts(
    notes: list[dict],
    min_midi: int = 76,
    short_dur_sec: float = 0.055,
    weak_og_db: float = 4.0,
    sim_window_sec: float = 0.080,
    sim_f0_gap_db: float = 16.0,
    sim_weak_og_db: float = 6.0,
    negative_og_db: float = -1.0,
    trill_window_sec: float = 0.250,
    trill_max_interval: int = 2,
    climax_top_min_raw_vel: int = 78,
    climax_top_min_f0_db: float = -50.0,
    climax_top_max_sim_f0_gap_db: float = 20.0,
    short_echo_octave_min_midi: int = 72,
    echo_max_dur_sec: float = 0.042,
    echo_max_og_db: float = 0.5,
    echo_lookback_sec: float = 0.350,
    octave_ghost_max_dur_sec: float = 0.030,
    octave_ghost_sim_window_sec: float = 0.030,
    octave_ghost_min_f0_gap_db: float = 6.0,
) -> list[dict]:
    """PR #41: Detect acoustically unsupported high-register hallucinated notes.

    Requires ALL of:
      1. Strong simultaneous masking gap (`sim_f0_gap_db >= 16.0` dB below a
         simultaneous stronger note), preventing deletion of genuine notes with
         real fundamental support (`sim_f0_gap_db <= 10`).
      2. Not part of a trill, rapid alternation, or repeated-note figure (exempts
         notes with repeated same-pitch or >=2 adjacent <=2st same-staff neighbors
         within +/-250ms).
      3. Not a strong climax chord top note (`raw_vel >= 78` and highest simultaneous pitch).
    """
    ghosts: list[dict] = []
    n_tot = len(notes)
    min_check_midi = min(int(min_midi), int(short_echo_octave_min_midi))
    for idx, n in enumerate(notes):
        midi = int(n["midi"])
        if midi < min_check_midi:
            continue
        t_on = float(n.get("t_eval", n["t_on"]))
        og_db = float(n.get("og_db", 0.0))
        f0_db = float(n.get("f0_db", -80.0))
        raw_vel = int(n.get("raw_vel", n.get("vel", 0)))
        staff = n.get("staff")
        note_dur = n.get("raw_dur_sec")
        if note_dur is None:
            note_dur = n.get("dur_sec")

        # PR #42 Rule 2A: Short reverb-tail echo ghost (MIDI >= 72, dur <= 42ms, og <= 0.5 dB,
        # preceded within 350ms by a stronger same-pitch note, outside rapid trills)
        if (
            midi >= int(short_echo_octave_min_midi)
            and note_dur is not None
            and float(note_dur) <= float(echo_max_dur_sec)
            and og_db <= float(echo_max_og_db)
            and not is_trill_ornament_note(notes, n)
        ):
            has_stronger_prev_same = False
            best_prev_f0_gap = 0.0
            for k in range(max(0, idx - 32), min(n_tot, idx + 8)):
                if k == idx:
                    continue
                prev = notes[k]
                if int(prev["midi"]) != midi:
                    continue
                dt_prev = t_on - float(prev.get("t_eval", prev["t_on"]))
                if 0.025 < dt_prev <= float(echo_lookback_sec):
                    prev_f0 = float(prev.get("f0_db", -80.0))
                    prev_og = float(prev.get("og_db", 0.0))
                    prev_vel = int(prev.get("raw_vel", prev.get("vel", 0)))
                    if (prev_f0 >= f0_db + 3.0) or (prev_og >= og_db + 3.0) or (prev_vel >= raw_vel):
                        has_stronger_prev_same = True
                        best_prev_f0_gap = max(best_prev_f0_gap, prev_f0 - f0_db)
            if has_stronger_prev_same:
                ghosts.append(
                    {
                        "measure": n.get("measure", 0),
                        "beat": n.get("beat", 1.0),
                        "t_on": round(float(n["t_on"]), 4),
                        "note": n.get("name", str(midi)),
                        "weaker_midi": midi,
                        "dur_sec": round(float(note_dur), 4),
                        "f0_db": f0_db,
                        "og_db": og_db,
                        "sim_f0_gap_db": round(best_prev_f0_gap, 2),
                        "reason": "short_high_reverb_echo_ghost",
                        "verdict": "CONFIRMED_HIGH_PULSE_GHOST",
                    }
                )
                continue

        # PR #42 Rule 2B: Ultra-short 2nd-harmonic octave ghost (MIDI >= 72, dur <= 30ms,
        # simultaneous +/-30ms lower octave p-12 with clearly stronger fundamental)
        if (
            midi >= int(short_echo_octave_min_midi)
            and note_dur is not None
            and float(note_dur) <= float(octave_ghost_max_dur_sec)
        ):
            lower_oct_f0 = -120.0
            for k in range(max(0, idx - 24), min(n_tot, idx + 25)):
                if k == idx:
                    continue
                other = notes[k]
                if int(other["midi"]) != midi - 12:
                    continue
                if abs(float(other.get("t_eval", other["t_on"])) - t_on) <= float(octave_ghost_sim_window_sec):
                    lower_oct_f0 = max(lower_oct_f0, float(other.get("f0_db", -80.0)))
            oct_f0_gap = lower_oct_f0 - f0_db if lower_oct_f0 > -110.0 else 0.0
            is_climax_real_oct = (
                raw_vel >= int(climax_top_min_raw_vel)
                and f0_db > -45.0
                and oct_f0_gap < 12.0
            )
            if lower_oct_f0 > -110.0 and oct_f0_gap >= float(octave_ghost_min_f0_gap_db) and not is_climax_real_oct:
                ghosts.append(
                    {
                        "measure": n.get("measure", 0),
                        "beat": n.get("beat", 1.0),
                        "t_on": round(float(n["t_on"]), 4),
                        "note": n.get("name", str(midi)),
                        "weaker_midi": midi,
                        "dur_sec": round(float(note_dur), 4),
                        "f0_db": f0_db,
                        "og_db": og_db,
                        "sim_f0_gap_db": round(oct_f0_gap, 2),
                        "reason": "short_octave_harmonic_ghost",
                        "verdict": "CONFIRMED_HIGH_PULSE_GHOST",
                    }
                )
                continue

        if midi < int(min_midi):
            continue

        # Strong independent acoustic onset -> always genuine
        if og_db >= sim_weak_og_db:
            continue

        sim_max_f0 = -120.0
        sim_max_midi = midi
        trill_nbrs = 0
        same_pitch_nbrs = 0
        for k in range(max(0, idx - 24), min(n_tot, idx + 25)):
            if k == idx:
                continue
            other = notes[k]
            dt = abs(float(other.get("t_eval", other["t_on"])) - t_on)
            if dt <= sim_window_sec:
                sim_max_f0 = max(sim_max_f0, float(other.get("f0_db", -80.0)))
                sim_max_midi = max(sim_max_midi, int(other["midi"]))
            if 0.015 < dt <= trill_window_sec:
                other_staff = other.get("staff")
                if staff is None or other_staff is None or int(other_staff) == int(staff):
                    dp = abs(int(other["midi"]) - midi)
                    if dp == 0:
                        same_pitch_nbrs += 1
                    elif dp <= int(trill_max_interval):
                        trill_nbrs += 1

        f0_gap = sim_max_f0 - f0_db if sim_max_f0 > -110.0 else 0.0

        # Exempt genuine climax chord top melody notes ONLY when original audio has solid
        # fundamental support (f0_db > -50.0 dB AND sim_f0_gap_db < 20.0 dB).
        if (
            raw_vel >= int(climax_top_min_raw_vel)
            and midi >= sim_max_midi
            and f0_db > float(climax_top_min_f0_db)
            and f0_gap < float(climax_top_max_sim_f0_gap_db)
        ):
            continue

        # Exempt genuine trills, rapid neighbor alternations, and repeated-note passages
        if same_pitch_nbrs >= 1 or trill_nbrs >= 2:
            continue

        # Mandatory simultaneous masking gap: never flag notes with real fundamental support
        if f0_gap < float(sim_f0_gap_db):
            continue

        is_short_pulse = (note_dur is not None) and (float(note_dur) <= short_dur_sec)

        reason = None
        if is_short_pulse and og_db < weak_og_db:
            reason = "short_high_pulse_weak_og"
        elif is_short_pulse and og_db < sim_weak_og_db:
            reason = "short_high_pulse_buried_below_melody"
        elif og_db <= negative_og_db:
            reason = "high_register_negative_og_ghost"

        if reason is not None:
            ghosts.append(
                {
                    "measure": n.get("measure", 0),
                    "beat": n.get("beat", 1.0),
                    "t_on": round(float(n["t_on"]), 4),
                    "note": n.get("name", str(midi)),
                    "weaker_midi": midi,
                    "dur_sec": round(float(note_dur), 4) if note_dur is not None else None,
                    "f0_db": f0_db,
                    "og_db": og_db,
                    "sim_f0_gap_db": round(f0_gap, 2),
                    "reason": reason,
                    "verdict": "CONFIRMED_HIGH_PULSE_GHOST",
                }
            )
    return ghosts


def match_raw_onset_times(
    notes: list[dict],
    raw_midi_path: Path,
    max_shift_sec: float = 0.25,
) -> int:
    """Attach nearest raw performance onset time (`t_eval`) to quantized notes (P1-3)."""
    import mido

    mid = mido.MidiFile(str(raw_midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    tempo_events: list[tuple[int, int]] = []
    for tr in mid.tracks:
        tk = 0
        for msg in tr:
            tk += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((tk, int(msg.tempo)))
    tempo_events.sort(key=lambda x: x[0])

    def tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        cur_tk = 0
        cur_tempo = 500_000
        for t_tk, tmp in tempo_events:
            if t_tk >= target_tick:
                break
            if t_tk > cur_tk:
                sec += mido.tick2second(t_tk - cur_tk, tpb, cur_tempo)
                cur_tk = t_tk
            cur_tempo = tmp
        if target_tick > cur_tk:
            sec += mido.tick2second(target_tick - cur_tk, tpb, cur_tempo)
        return sec

    raw_by_pitch: dict[int, list[list]] = {}
    for tr in mid.tracks:
        tk = 0
        active_raw: dict[int, list[list]] = {}
        for msg in tr:
            tk += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                pair = [tick_to_sec(tk), None, int(msg.velocity)]
                raw_by_pitch.setdefault(int(msg.note), []).append(pair)
                active_raw.setdefault(int(msg.note), []).append(pair)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                stack = active_raw.get(int(msg.note))
                if stack:
                    pair = stack.pop(0)
                    pair[1] = round(max(0.0, tick_to_sec(tk) - float(pair[0])), 4)

    matched = 0
    for n in notes:
        cands = raw_by_pitch.get(int(n["midi"]))
        if not cands:
            continue
        t_q = float(n["t_on"])
        best_pair = min(cands, key=lambda pr: abs(pr[0] - t_q))
        if abs(best_pair[0] - t_q) <= max_shift_sec:
            n["t_eval"] = float(best_pair[0])
            if best_pair[1] is not None:
                n["raw_dur_sec"] = float(best_pair[1])
            n["raw_vel"] = int(best_pair[2])
            matched += 1
    return matched


def clean_ghost_notes_from_midi(
    in_midi: Path,
    out_midi: Path,
    ghosts: list[dict],
    tol_sec: float = 0.08,
    tempo_map: TempoMap | None = None,
    has_pickup: bool = False,
    bar1_offset_quarters: float | None = None,
) -> int:
    """Remove confirmed ghost notes (matched by pitch + onset time) from a MIDI file."""
    import mido

    mid = mido.MidiFile(str(in_midi))
    tpb = mid.ticks_per_beat

    # Collect global tempo changes (tick -> tempo_us_per_beat)
    tempo_events: list[tuple[int, int]] = [(0, 500000)]
    for tr in mid.tracks:
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((abs_tick, msg.tempo))
    tempo_events.sort(key=lambda x: x[0])

    def tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        cur_tick = 0
        cur_tempo = 500000
        for t_tick, tempo in tempo_events:
            if t_tick >= target_tick:
                break
            if t_tick > cur_tick:
                sec += mido.tick2second(t_tick - cur_tick, tpb, cur_tempo)
                cur_tick = t_tick
            cur_tempo = tempo
        if target_tick > cur_tick:
            sec += mido.tick2second(target_tick - cur_tick, tpb, cur_tempo)
        return sec

    remaining_targets = [(int(g["weaker_midi"]), float(g["t_on"])) for g in ghosts if "weaker_midi" in g and "t_on" in g]
    removed_count = 0
    new_mid = mido.MidiFile(type=mid.type, ticks_per_beat=tpb)

    for tr in mid.tracks:
        new_tr = mido.MidiTrack()
        abs_tick = 0
        carry_dt = 0
        suppressed_offs: dict[tuple[int, int], int] = {}
        for msg in tr:
            abs_tick += msg.time
            dt = msg.time + carry_dt
            drop = False
            if msg.type == "note_on" and msg.velocity > 0:
                if tempo_map is not None:
                    eff_off_q = float(bar1_offset_quarters) if bar1_offset_quarters is not None else (tempo_map.bar_quarters if has_pickup else 0.0)
                    q_rel = (abs_tick / float(tpb)) - eff_off_q
                    t_sec = tempo_map.q_to_sec(q_rel)
                else:
                    t_sec = tick_to_sec(abs_tick)
                match_idx = None
                best_err = tol_sec + 1.0
                for idx, (g_midi, g_t) in enumerate(remaining_targets):
                    if g_midi == msg.note:
                        err = abs(t_sec - g_t)
                        if err <= tol_sec and err < best_err:
                            best_err = err
                            match_idx = idx
                if match_idx is not None:
                    remaining_targets.pop(match_idx)
                    key = (msg.channel, msg.note)
                    suppressed_offs[key] = suppressed_offs.get(key, 0) + 1
                    removed_count += 1
                    drop = True
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if suppressed_offs.get(key, 0) > 0:
                    suppressed_offs[key] -= 1
                    drop = True

            if drop:
                carry_dt = dt
            else:
                new_tr.append(msg.copy(time=dt))
                carry_dt = 0
        new_mid.tracks.append(new_tr)

    out_midi.parent.mkdir(parents=True, exist_ok=True)
    new_mid.save(str(out_midi))
    return removed_count


def _narrowband_pitch_envelope_db(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    midi_pitch: int,
    hop_sec: float = 0.010,
    win_sec: float = 0.042,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute high-time-resolution narrowband f0+2f0 power envelope (dB) and local SNR (dB).

    Uses stereo power sum across channels so panned upper-register piano notes never cancel.
    Returns `(times_sec, env_db, snr_db)`.
    """
    if audio.ndim == 1:
        ch_list = [audio]
    else:
        ch_list = [audio[:, c] for c in range(audio.shape[1])]
    n_samples = len(ch_list[0])
    hop = max(1, int(round(hop_sec * sr)))
    win_len = max(32, int(round(win_sec * sr)))
    half_w = win_len // 2
    t_s = max(0.0, float(t_start))
    t_e = min(n_samples / float(sr), float(t_end))
    if t_e <= t_s + 0.015:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    centers = np.arange(int(round(t_s * sr)), int(round(t_e * sr)) + 1, hop, dtype=np.int64)
    if len(centers) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    f0 = 440.0 * (2.0 ** ((int(midi_pitch) - 69) / 12.0))
    freqs = np.array(
        [
            f0,
            2.0 * f0,
            f0 * (2.0 ** (-0.5 / 12.0)),
            f0 * (2.0 ** (0.5 / 12.0)),
        ],
        dtype=np.float64,
    )
    t_win = np.arange(win_len, dtype=np.float64) / float(sr)
    hann = np.hanning(win_len)
    hann_norm = float(np.sum(hann)) + 1e-12
    # Basis matrix: (4, win_len) complex exponentials
    basis = (hann[None, :] / hann_norm) * np.exp(-2j * np.pi * freqs[:, None] * t_win[None, :])

    env_db = np.empty(len(centers), dtype=np.float64)
    snr_db = np.empty(len(centers), dtype=np.float64)
    for idx, c in enumerate(centers):
        i0 = int(c) - half_w
        i1 = i0 + win_len
        p_sum = np.zeros(4, dtype=np.float64)
        for ch in ch_list:
            if i0 < 0 or i1 > n_samples:
                seg = np.zeros(win_len, dtype=np.float64)
                s0 = max(0, i0)
                s1 = min(n_samples, i1)
                if s1 > s0:
                    seg[s0 - i0 : s1 - i0] = ch[s0:s1]
            else:
                seg = ch[i0:i1]
            proj = basis @ seg
            p_sum += (proj.real * proj.real + proj.imag * proj.imag)
        p_sum /= float(len(ch_list))
        sig_p = 0.78 * p_sum[0] + 0.22 * p_sum[1]
        noise_p = 0.5 * (p_sum[2] + p_sum[3]) + 1e-14
        env_db[idx] = 10.0 * np.log10(sig_p + 1e-14)
        snr_db[idx] = 10.0 * np.log10((sig_p + 1e-14) / noise_p)

    times = centers.astype(np.float64) / float(sr)
    return times, env_db, snr_db


def recover_audio_guided_trills(
    notes: list[dict],
    audio: np.ndarray,
    sr: int,
    min_midi: int = 64,
    stuck_long_min_dur_sec: float = 0.200,
    gap_min_sec: float = 0.110,
    gap_max_sec: float = 0.450,
    seed_max_gap_sec: float = 0.145,
    leading_fast_max_ioi_sec: float = 0.130,
    min_aux_f0_db: float = -56.0,
    max_pair_imbalance_db: float = 9.0,
    min_osc_cycles: int = 2,
    min_antiphase_contrast_db: float = 2.5,
    min_snr_db: float = 5.5,
    min_step_sec: float = 0.048,
    max_step_sec: float = 0.095,
) -> tuple[list[dict], int]:
    """PR #42: Audio-Guided Trill Recovery for TransKun merged/dropped rapid trills.

    Scans upper-voice trill seeds using general acoustic rules (zero timestamp hardcoding):
      - Case A (Stuck Long Note): a note with dur >= 200ms immediately following rapid
        1-2 semitone alternation on the same pitch pair `{p_main, p_aux}`.
      - Case B (Dropped-Note Gap): a gap >= 110ms inside a rapid 1-2 semitone alternating
        sequence on `{p_main, p_aux}`.

    Inspects original audio narrowband f0 envelopes for `p_main` and `p_aux`. Only splits
    or fills when audio confirms periodic anti-phase oscillation above local noise floor,
    protecting genuine sustained long notes and preserving closing turn/grace notes.
    """
    if not notes or audio is None or len(audio) == 0:
        return [], 0

    # Extract upper-voice candidate stream sorted by real performance onset
    upper: list[dict] = []
    for n in notes:
        midi = int(n["midi"])
        staff = n.get("staff")
        if midi < int(min_midi):
            continue
        if staff is not None and int(staff) != 1:
            continue
        t_on = float(n.get("t_eval", n["t_on"]))
        dur = n.get("raw_dur_sec")
        if dur is None:
            dur = n.get("dur_sec", 0.08)
        vel = int(n.get("raw_vel", n.get("vel", 72)))
        upper.append(
            {
                "t_on": t_on,
                "dur_sec": float(dur),
                "midi": midi,
                "vel": vel,
                "measure": int(n.get("measure", 0)),
            }
        )
    upper.sort(key=lambda x: (x["t_on"], -x["midi"]))
    if len(upper) < 3:
        return [], 0

    # Deduplicate simultaneous chord tones to keep the top melodic line per 25ms cluster
    melody: list[dict] = []
    for n in upper:
        if not melody or (n["t_on"] - melody[-1]["t_on"]) > 0.025:
            melody.append(n)
        elif n["midi"] > melody[-1]["midi"]:
            melody[-1] = n

    spans: list[dict] = []
    covered_intervals: list[tuple[float, float]] = []
    total_recovered = 0

    def _is_covered(t0: float, t1: float) -> bool:
        return any(max(t0, a) < min(t1, b) for a, b in covered_intervals)

    def _extract_alternating_onsets(
        times: np.ndarray,
        env_main: np.ndarray,
        env_aux: np.ndarray,
        snr_main: np.ndarray,
        snr_aux: np.ndarray,
        p_main: int,
        p_aux: int,
        start_pitch: int,
        t_win_start: float,
        t_win_end: float,
        base_vel: int,
        require_min_notes: int = 3,
        allow_tail_sustain: bool = False,
        full_win_end: float | None = None,
        tail_default_midi: int | None = None,
    ) -> tuple[list[dict], float]:
        if len(times) < 5:
            return [], 0.0
        # Verify both pitches have genuine acoustic presence above noise floor
        if float(np.max(snr_main)) < float(min_snr_db) or float(np.max(snr_aux)) < float(min_snr_db):
            return [], 0.0
        # Aux/main absolute fundamental energy & symmetry gate: reject noise-floor or imbalanced pairs
        mean_main_db = float(np.mean(env_main))
        mean_aux_db = float(np.mean(env_aux))
        if (
            mean_aux_db <= float(min_aux_f0_db)
            or mean_main_db <= float(min_aux_f0_db)
            or abs(mean_main_db - mean_aux_db) > float(max_pair_imbalance_db)
        ):
            return [], 0.0
        diff = env_aux - env_main
        # Smooth diff slightly (3-frame moving average) to suppress single-frame jitter
        if len(diff) >= 3:
            diff_s = np.convolve(diff, np.array([0.25, 0.5, 0.25]), mode="same")
        else:
            diff_s = diff
        p10, p90 = float(np.percentile(diff_s, 10)), float(np.percentile(diff_s, 90))
        contrast_db = p90 - p10
        if contrast_db < float(min_antiphase_contrast_db):
            return [], 0.0

        med_diff = float(np.median(diff_s))
        # Blend global sub-window median with a local sliding median (+/-100ms) so a steady
        # landing tail or gradual energy tilt never masks local anti-phase peaks.
        n_fr = len(diff_s)
        half_loc = max(4, min(10, n_fr // 4))
        base_line = np.empty(n_fr, dtype=np.float64)
        for k in range(n_fr):
            lo = max(0, k - half_loc)
            hi = min(n_fr, k + half_loc + 1)
            base_line[k] = 0.5 * med_diff + 0.5 * float(np.median(diff_s[lo:hi]))

        # Detect alternating extrema / dominance pulses of aux (diff_s peaks) and main (diff_s troughs)
        cand_events: list[tuple[float, int, float]] = []
        for k in range(1, n_fr - 1):
            bl = float(base_line[k])
            is_aux_peak = diff_s[k] >= diff_s[k - 1] and diff_s[k] >= diff_s[k + 1] and (diff_s[k] - bl) >= 0.35 * min_antiphase_contrast_db
            is_main_peak = diff_s[k] <= diff_s[k - 1] and diff_s[k] <= diff_s[k + 1] and (bl - diff_s[k]) >= 0.35 * min_antiphase_contrast_db
            if is_aux_peak and snr_aux[k] >= float(min_snr_db) * 0.75:
                cand_events.append((float(times[k]), p_aux, float(env_aux[k])))
            elif is_main_peak and snr_main[k] >= float(min_snr_db) * 0.75:
                cand_events.append((float(times[k]), p_main, float(env_main[k])))

        # Greedily keep strictly alternating events respecting min_step_sec
        alt: list[tuple[float, int, float]] = []
        for t_ev, p_ev, db_ev in cand_events:
            if not alt:
                alt.append((t_ev, p_ev, db_ev))
            elif p_ev != alt[-1][1] and (t_ev - alt[-1][0]) >= float(min_step_sec):
                alt.append((t_ev, p_ev, db_ev))
            elif p_ev == alt[-1][1] and db_ev > alt[-1][2] and (t_ev - alt[-1][0]) < float(min_step_sec):
                alt[-1] = (t_ev, p_ev, db_ev)

        if len(alt) < int(require_min_notes):
            return [], contrast_db

        # Ensure the recovered sequence starts right at t_win_start with start_pitch if needed
        if alt[0][0] - t_win_start >= float(min_step_sec):
            first_p = p_aux if alt[0][1] == p_main else p_main
            idx0 = int(np.argmin(np.abs(times - t_win_start)))
            db0 = float(env_main[idx0] if first_p == p_main else env_aux[idx0])
            alt.insert(0, (t_win_start, first_p, db0))

        # Fill any overly wide internal gap (> 1.75 * max_step_sec) on the confirmed trill grid
        filled: list[tuple[float, int, float]] = [alt[0]]
        for t_ev, p_ev, db_ev in alt[1:]:
            prev_t, prev_p, prev_db = filled[-1]
            dt = t_ev - prev_t
            if dt > 1.75 * float(max_step_sec):
                n_steps = max(2, int(round(dt / 0.068)))
                step = dt / float(n_steps)
                cur_p = prev_p
                for s_i in range(1, n_steps):
                    cur_p = p_aux if cur_p == p_main else p_main
                    t_mid = prev_t + s_i * step
                    idx_m = int(np.argmin(np.abs(times - t_mid)))
                    db_m = float(env_main[idx_m] if cur_p == p_main else env_aux[idx_m])
                    filled.append((t_mid, cur_p, db_m))
            if p_ev != filled[-1][1]:
                filled.append((t_ev, p_ev, db_ev))

        if len(filled) < int(require_min_notes):
            return [], contrast_db
        pitches_present = {p for _, p, _ in filled}
        if p_main not in pitches_present or p_aux not in pitches_present:
            return [], contrast_db

        eff_end = float(full_win_end) if full_win_end is not None else float(t_win_end)
        ref_db = float(np.median([x[2] for x in filled]))
        rec_notes: list[dict] = []
        for j, (t_i, p_i, db_i) in enumerate(filled):
            is_last = (j + 1 == len(filled))
            next_t = filled[j + 1][0] if not is_last else t_win_end
            dur_i = float(np.clip(next_t - t_i - 0.004, 0.042, 0.085))
            v_delta = int(round((db_i - ref_db) * 0.9))
            vel_i = int(np.clip(base_vel + v_delta, max(28, base_vel - 14), min(105, base_vel + 8)))
            rec_notes.append(
                {
                    "t_on": round(float(t_i), 4),
                    "dur_sec": round(dur_i, 4),
                    "midi": int(p_i),
                    "vel": vel_i,
                }
            )

        # Preserve a genuine sustained landing tail after the trill stops oscillating
        if allow_tail_sustain and rec_notes:
            last_n = rec_notes[-1]
            tail_gap = eff_end - float(last_n["t_on"])
            if tail_gap >= 0.120:
                land_midi = int(tail_default_midi) if tail_default_midi is not None else int(p_main)
                if int(last_n["midi"]) == land_midi:
                    last_n["dur_sec"] = round(float(np.clip(tail_gap - 0.004, 0.085, 0.500)), 4)
                else:
                    t_land = float(last_n["t_on"]) + min(0.068, max(0.052, float(last_n["dur_sec"]) + 0.004))
                    land_dur = eff_end - t_land - 0.004
                    if land_dur >= 0.060:
                        rec_notes.append(
                            {
                                "t_on": round(t_land, 4),
                                "dur_sec": round(float(np.clip(land_dur, 0.060, 0.500)), 4),
                                "midi": land_midi,
                                "vel": int(base_vel),
                            }
                        )
        return rec_notes, contrast_db

    # --- Case A: Stuck long note (>= 200ms) following >=2 leading 1-2st alternating notes (gap <= 250ms) ---
    stuck_gap_limit = max(0.250, float(seed_max_gap_sec) + 0.105)
    for i in range(1, len(melody)):
        n_cur = melody[i]
        if n_cur["dur_sec"] < float(stuck_long_min_dur_sec):
            continue

        # Scan backward ignoring lower inner-voice notes (>2st below n_cur) so stacked
        # accompaniment tones (e.g. Eb5 under Bb5/C6) never break the trill seed pair.
        n_prev1: dict | None = None
        prev1_idx = -1
        for k_back in range(i - 1, -1, -1):
            cand = melody[k_back]
            dt_b = n_cur["t_on"] - cand["t_on"]
            if dt_b <= 0.025:
                continue
            if dt_b > stuck_gap_limit:
                break
            if abs(n_cur["midi"] - cand["midi"]) <= 2 and cand["dur_sec"] <= 0.180:
                n_prev1 = cand
                prev1_idx = k_back
                break
        if n_prev1 is None:
            continue
        gap_prev1 = n_cur["t_on"] - n_prev1["t_on"]

        # Require >=2 rapid leading alternating notes (adjacent IOI <= 130ms) before n_cur
        # (immune to lower inner-voice accompaniment notes) to block slow melodies / single grace notes.
        n_prev2: dict | None = None
        prev2_idx = -1
        for k_back in range(prev1_idx - 1, -1, -1):
            cand2 = melody[k_back]
            dt2 = n_prev1["t_on"] - cand2["t_on"]
            if dt2 <= 0.025:
                continue
            if dt2 > float(leading_fast_max_ioi_sec):
                break
            dp2_c = abs(n_prev1["midi"] - cand2["midi"])
            if 1 <= dp2_c <= 2 and cand2["dur_sec"] <= 0.180:
                n_prev2 = cand2
                prev2_idx = k_back
                break
        if n_prev2 is None:
            continue

        pair_set_a = {n_prev1["midi"], n_prev2["midi"]}
        if n_cur["midi"] not in pair_set_a:
            continue

        p_main, p_aux = min(pair_set_a), max(pair_set_a)
        base_vel = int(round(0.5 * (n_prev1["vel"] + n_prev2["vel"])))
        dp1 = abs(n_cur["midi"] - n_prev1["midi"])
        start_pitch = n_cur["midi"] if (1 <= dp1 <= 2) else (n_prev2["midi"] if gap_prev1 > 0.110 else n_cur["midi"])

        # Count total consecutive fast leading alternating notes (IOI <= 130ms) on {p_main, p_aux}
        leading_fast_count = 2
        last_lead = n_prev2
        for k_back in range(prev2_idx - 1, -1, -1):
            cand_l = melody[k_back]
            dt_l = last_lead["t_on"] - cand_l["t_on"]
            if dt_l <= 0.025:
                continue
            if dt_l > float(leading_fast_max_ioi_sec):
                break
            if cand_l["midi"] in pair_set_a and cand_l["midi"] != last_lead["midi"] and cand_l["dur_sec"] <= 0.180:
                leading_fast_count += 1
                last_lead = cand_l

        # If there is a >110ms pre-stuck gap after n_prev1, include it in STFT recovery so the
        # reconstructed trill forms a single continuous alternating run for Stage 3 <trill-mark/>.
        if gap_prev1 > 0.110:
            t_s = n_prev1["t_on"] + min(max(n_prev1["dur_sec"], 0.045), 0.065)
        else:
            t_s = n_cur["t_on"]
        t_e = n_cur["t_on"] + n_cur["dur_sec"]
        # Do not overrun next upper-register melody note (ignore lower inner-voice accompaniment notes)
        for k_fwd in range(i + 1, len(melody)):
            nxt_m = melody[k_fwd]
            if nxt_m["t_on"] <= n_cur["t_on"] + 0.025:
                continue
            if nxt_m["midi"] >= p_main - 4:
                t_e = min(t_e, nxt_m["t_on"] - 0.015)
                break
        if t_e - t_s < float(stuck_long_min_dur_sec) * 0.85 or _is_covered(t_s, t_e):
            continue

        # Accompaniment overtone crosstalk guard: if any lower note in [t_s - 0.05, t_e] has its
        # 2nd/3rd/4th harmonic landing on the alternating trill pitch (e.g. Eb4 +24st -> Eb6),
        # require >=3 fast leading alternating notes before allowing a split.
        alt_pitch = p_aux if n_cur["midi"] == p_main else p_main
        has_overtone_crosstalk = any(
            (alt_pitch - int(o["midi"])) in (12, 19, 24)
            and (t_s - 0.05) <= float(o.get("t_eval", o["t_on"])) <= t_e
            for o in notes
        )
        if has_overtone_crosstalk and leading_fast_count < 3:
            continue

        times_full, env_m_full, snr_m_full = _narrowband_pitch_envelope_db(audio, sr, t_s, t_e, p_main)
        _, env_a_full, snr_a_full = _narrowband_pitch_envelope_db(audio, sr, t_s, t_e, p_aux)

        # Sliding local prefix sub-window search: detects trills that oscillate during the
        # pre-stuck gap + first half of the stuck long note and settle into a steady landing tail.
        req_n = max(3, int(min_osc_cycles) + 1)
        sub_ends: list[float] = [t_e]
        if (t_e - t_s) > 0.260:
            cur_sub = t_s + 0.220
            while cur_sub < t_e - 0.040:
                sub_ends.append(cur_sub)
                cur_sub += 0.050

        best_rec: list[dict] = []
        best_contrast = 0.0
        best_score: tuple[int, float, float] = (-1, -1.0, -1e9)
        for t_sub in sub_ends:
            mask = times_full <= (t_sub + 1e-6)
            if int(np.sum(mask)) < 5:
                continue
            cand_rec, cand_c = _extract_alternating_onsets(
                times_full[mask],
                env_m_full[mask],
                env_a_full[mask],
                snr_m_full[mask],
                snr_a_full[mask],
                p_main,
                p_aux,
                start_pitch=start_pitch,
                t_win_start=t_s,
                t_win_end=t_sub,
                base_vel=base_vel,
                require_min_notes=req_n,
                allow_tail_sustain=True,
                full_win_end=t_e,
                tail_default_midi=n_cur["midi"],
            )
            if cand_rec:
                # Score by number of recovered trill notes, then oscillation contrast, then tighter prefix fit
                sc = (len(cand_rec), float(cand_c), -float(t_sub))
                if sc > best_score:
                    best_score = sc
                    best_rec = cand_rec
                    best_contrast = cand_c
        rec_notes, contrast_db = best_rec, best_contrast
        if rec_notes:
            spans.append(
                {
                    "mode": "split_stuck_long_note",
                    "measure": n_cur["measure"],
                    "t_start": round(t_s, 4),
                    "t_end": round(t_e, 4),
                    "main_midi": p_main,
                    "aux_midi": p_aux,
                    "osc_contrast_db": round(float(contrast_db), 2),
                    "replace_target": {
                        "midi": n_cur["midi"],
                        "t_on": round(n_cur["t_on"], 4),
                        "dur_sec": round(n_cur["dur_sec"], 4),
                    },
                    "recovered_notes": rec_notes,
                }
            )
            covered_intervals.append((t_s, t_e))
            total_recovered += len(rec_notes)

    # --- Case B: Gap >= 110ms inside rapid 1-2st alternating sequence ---
    for i in range(1, len(melody) - 1):
        n_prev = melody[i]
        n_next = melody[i + 1]
        gap = n_next["t_on"] - n_prev["t_on"]
        if gap < float(gap_min_sec) or gap > float(gap_max_sec):
            continue
        if n_prev["dur_sec"] > 0.160:
            continue
        # Confirm rapid 1-2st trill context from neighbors before or after the gap
        pair_set: set[int] | None = None
        if i >= 1:
            n_b = melody[i - 1]
            dp_b = abs(n_prev["midi"] - n_b["midi"])
            if 1 <= dp_b <= 2 and (n_prev["t_on"] - n_b["t_on"]) <= float(seed_max_gap_sec):
                if n_next["midi"] in (n_prev["midi"], n_b["midi"]):
                    pair_set = {n_prev["midi"], n_b["midi"]}
        if pair_set is None and (i + 2) < len(melody):
            n_f = melody[i + 2]
            dp_f = abs(n_f["midi"] - n_next["midi"])
            if 1 <= dp_f <= 2 and (n_f["t_on"] - n_next["t_on"]) <= float(seed_max_gap_sec):
                if n_prev["midi"] in (n_next["midi"], n_f["midi"]):
                    pair_set = {n_next["midi"], n_f["midi"]}
        if pair_set is None or len(pair_set) != 2:
            continue

        p_main, p_aux = min(pair_set), max(pair_set)
        t_s = n_prev["t_on"] + 0.042
        t_e = n_next["t_on"] - 0.032
        if t_e - t_s < 0.030 or _is_covered(t_s, t_e):
            continue

        times, env_m, snr_m = _narrowband_pitch_envelope_db(audio, sr, t_s, t_e, p_main)
        _, env_a, snr_a = _narrowband_pitch_envelope_db(audio, sr, t_s, t_e, p_aux)
        if len(times) < 3:
            continue
        base_vel = int(round(0.5 * (n_prev["vel"] + n_next["vel"])))

        # Decide expected missing pitch(es) inside (t_s, t_e)
        expected_first = p_aux if n_prev["midi"] == p_main else p_main
        inserted: list[dict] = []
        if gap < 0.195 and n_prev["midi"] == n_next["midi"]:
            # Single missing alternating note (e.g. Bb5 -> [missing C6] -> Bb5)
            env_t = env_a if expected_first == p_aux else env_m
            env_o = env_m if expected_first == p_aux else env_a
            snr_t = snr_a if expected_first == p_aux else snr_m
            pk_idx = int(np.argmax(env_t))
            mean_t_db = float(np.mean(env_t))
            mean_o_db = float(np.mean(env_o))
            if (
                float(snr_t[pk_idx]) >= float(min_snr_db)
                and mean_t_db > float(min_aux_f0_db)
                and (mean_o_db - mean_t_db) <= float(max_pair_imbalance_db)
            ):
                t_pk = float(times[pk_idx])
                dur_pk = float(np.clip(n_next["t_on"] - t_pk - 0.006, 0.042, 0.080))
                inserted.append(
                    {
                        "t_on": round(t_pk, 4),
                        "dur_sec": round(dur_pk, 4),
                        "midi": int(expected_first),
                        "vel": int(np.clip(base_vel, 32, 100)),
                    }
                )
        else:
            # Multi-note gap (e.g. 231ms gap): fill alternating peaks inside gap
            rec_sub, _ = _extract_alternating_onsets(
                times,
                env_m,
                env_a,
                snr_m,
                snr_a,
                p_main,
                p_aux,
                start_pitch=expected_first,
                t_win_start=t_s,
                t_win_end=t_e,
                base_vel=base_vel,
                require_min_notes=1,
            )
            if rec_sub:
                inserted = rec_sub
            else:
                # Fallback: check single strongest alternating pitch peak in the gap
                env_t = env_a if expected_first == p_aux else env_m
                env_o = env_m if expected_first == p_aux else env_a
                snr_t = snr_a if expected_first == p_aux else snr_m
                pk_idx = int(np.argmax(env_t))
                mean_t_db = float(np.mean(env_t))
                mean_o_db = float(np.mean(env_o))
                if (
                    float(snr_t[pk_idx]) >= float(min_snr_db)
                    and mean_t_db > float(min_aux_f0_db)
                    and (mean_o_db - mean_t_db) <= float(max_pair_imbalance_db)
                ):
                    t_pk = float(times[pk_idx])
                    dur_pk = float(np.clip(n_next["t_on"] - t_pk - 0.006, 0.042, 0.080))
                    inserted.append(
                        {
                            "t_on": round(t_pk, 4),
                            "dur_sec": round(dur_pk, 4),
                            "midi": int(expected_first),
                            "vel": int(np.clip(base_vel, 32, 100)),
                        }
                    )

        if inserted:
            spans.append(
                {
                    "mode": "fill_trill_gap",
                    "measure": n_prev["measure"],
                    "t_start": round(n_prev["t_on"], 4),
                    "t_end": round(n_next["t_on"], 4),
                    "main_midi": p_main,
                    "aux_midi": p_aux,
                    "replace_target": None,
                    "recovered_notes": inserted,
                }
            )
            covered_intervals.append((t_s, t_e))
            total_recovered += len(inserted)

    return spans, total_recovered


def apply_trill_recoveries_to_midi(
    in_midi: Path,
    out_midi: Path,
    spans: list[dict],
    tol_sec: float = 0.08,
    tempo_map: TempoMap | None = None,
    has_pickup: bool = False,
    bar1_offset_quarters: float | None = None,
) -> int:
    """Apply confirmed trill recovery spans (replace stuck long notes / insert gap notes) to a MIDI file."""
    if not spans:
        return 0
    import mido

    mid = mido.MidiFile(str(in_midi))
    tpb = max(1, int(mid.ticks_per_beat))
    tempo_events: list[tuple[int, int]] = [(0, 500000)]
    for tr in mid.tracks:
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((abs_tick, int(msg.tempo)))
    tempo_events.sort(key=lambda x: x[0])

    def tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        cur_tick = 0
        cur_tempo = 500000
        for t_tick, tempo in tempo_events:
            if t_tick >= target_tick:
                break
            if t_tick > cur_tick:
                sec += mido.tick2second(t_tick - cur_tick, tpb, cur_tempo)
                cur_tick = t_tick
            cur_tempo = tempo
        if target_tick > cur_tick:
            sec += mido.tick2second(target_tick - cur_tick, tpb, cur_tempo)
        return sec

    def sec_to_tick(target_sec: float) -> int:
        if tempo_map is not None:
            eff_off_q = float(bar1_offset_quarters) if bar1_offset_quarters is not None else (tempo_map.bar_quarters if has_pickup else 0.0)
            q_val = tempo_map.sec_to_q(target_sec) + eff_off_q
            return max(0, int(round(q_val * tpb)))
        sec = 0.0
        cur_tick = 0
        cur_tempo = 500000
        for t_tick, tempo in tempo_events:
            if t_tick > cur_tick:
                seg_sec = mido.tick2second(t_tick - cur_tick, tpb, cur_tempo)
                if sec + seg_sec >= target_sec:
                    rem = max(0.0, target_sec - sec)
                    return cur_tick + int(round(mido.second2tick(rem, tpb, cur_tempo)))
                sec += seg_sec
                cur_tick = t_tick
            cur_tempo = tempo
        rem = max(0.0, target_sec - sec)
        return cur_tick + int(round(mido.second2tick(rem, tpb, cur_tempo)))

    replace_targets = [
        (int(sp["replace_target"]["midi"]), float(sp["replace_target"]["t_on"]))
        for sp in spans
        if sp.get("replace_target")
    ]
    note_track_idx = 0
    best_note_cnt = -1
    for t_idx, tr in enumerate(mid.tracks):
        nc = sum(1 for m in tr if m.type == "note_on" and m.velocity > 0)
        if nc > best_note_cnt:
            best_note_cnt = nc
            note_track_idx = t_idx

    inserted_count = 0
    new_mid = mido.MidiFile(type=mid.type, ticks_per_beat=tpb)
    for t_idx, tr in enumerate(mid.tracks):
        abs_events: list[tuple[int, int, object]] = []
        abs_tick = 0
        suppressed_offs: dict[tuple[int, int], int] = {}
        seq = 0
        for msg in tr:
            abs_tick += msg.time
            drop = False
            if msg.type == "note_on" and msg.velocity > 0 and replace_targets:
                if tempo_map is not None:
                    eff_off_q = float(bar1_offset_quarters) if bar1_offset_quarters is not None else (tempo_map.bar_quarters if has_pickup else 0.0)
                    t_sec = tempo_map.q_to_sec((abs_tick / float(tpb)) - eff_off_q)
                else:
                    t_sec = tick_to_sec(abs_tick)
                match_idx = None
                best_err = tol_sec + 1.0
                for idx, (r_midi, r_t) in enumerate(replace_targets):
                    if r_midi == msg.note:
                        err = abs(t_sec - r_t)
                        if err <= tol_sec and err < best_err:
                            best_err = err
                            match_idx = idx
                if match_idx is not None:
                    replace_targets.pop(match_idx)
                    key = (msg.channel, msg.note)
                    suppressed_offs[key] = suppressed_offs.get(key, 0) + 1
                    drop = True
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if suppressed_offs.get(key, 0) > 0:
                    suppressed_offs[key] -= 1
                    drop = True
            if not drop:
                abs_events.append((abs_tick, seq, msg.copy(time=0)))
                seq += 1

        if t_idx == note_track_idx:
            for sp in spans:
                for rn in sp.get("recovered_notes", []):
                    tk_on = sec_to_tick(float(rn["t_on"]))
                    tk_off = max(tk_on + 1, sec_to_tick(float(rn["t_on"]) + float(rn["dur_sec"])))
                    abs_events.append(
                        (tk_on, seq, mido.Message("note_on", note=int(rn["midi"]), velocity=int(rn["vel"]), channel=0, time=0))
                    )
                    seq += 1
                    abs_events.append(
                        (tk_off, seq, mido.Message("note_off", note=int(rn["midi"]), velocity=0, channel=0, time=0))
                    )
                    seq += 1
                    inserted_count += 1

        abs_events.sort(key=lambda x: (x[0], 0 if getattr(x[2], "type", "") == "note_off" else 1, x[1]))
        new_tr = mido.MidiTrack()
        prev_tk = 0
        for tk, _, msg in abs_events:
            new_tr.append(msg.copy(time=max(0, tk - prev_tk)))
            prev_tk = tk
        new_mid.tracks.append(new_tr)

    out_midi.parent.mkdir(parents=True, exist_ok=True)
    new_mid.save(str(out_midi))
    return inserted_count


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Stage 2 pitch, clash, and ghost-note harmonic audit")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--xml", default=None, help="Optional MusicXML path (fallback if --midi is omitted or --prefer-xml is set)")
    ap.add_argument("--prefer-xml", action="store_true", help="Force parsing onsets from --xml instead of direct --midi + TempoMap")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--beats-per-bar", type=int, required=True)
    ap.add_argument("--beat-type", type=int, default=None, choices=(4, 8), help="Optional denominator override (defaults to XML beat-type)")
    ap.add_argument("--first-downbeat", type=float, required=True)
    ap.add_argument("--stage1-cal", default=None, help="Optional Stage 1 stage1_calibration.json for rubato tempo-map alignment")
    ap.add_argument("--midi", default=None, help="Optional input MIDI path (required when using --clean-midi)")
    ap.add_argument("--raw-midi", default=None, help="Optional unquantized score_raw.mid for real-onset harmonic evidence (P1-3)")
    ap.add_argument("--clean-midi", default=None, help="Optional output path to write MIDI with confirmed ghost notes removed")
    ap.add_argument("--style-profile", default=None, help="Optional v3.0 style profile JSON or ID (e.g. jazz_groove)")
    ap.add_argument("--key-fifths", type=int, default=None, help="Optional key signature fifths (-7..+7) for diatonic scale check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not args.midi and not args.xml:
        raise ValueError("Stage 2 requires --midi <score.mid> (preferred) or --xml <score.musicxml>")

    data, sr = sf.read(args.audio, dtype="float64", always_2d=True)
    mono = data.mean(axis=1)
    xml_root = ET.parse(args.xml).getroot() if (args.xml and Path(args.xml).is_file()) else None
    cal_obj = json.loads(Path(args.stage1_cal).read_text(encoding="utf-8")) if (args.stage1_cal and Path(args.stage1_cal).is_file()) else {}
    cal_section = cal_obj.get("calibration") or {}
    if args.beat_type is not None:
        eff_bt = int(args.beat_type)
    elif cal_section.get("beat_type") is not None:
        eff_bt = int(cal_section["beat_type"])
    elif xml_root is not None:
        eff_bt = int(xml_root.findtext(".//attributes/time/beat-type", "4"))
    else:
        eff_bt = 4

    hp_val = cal_section.get("has_pickup")
    if hp_val is not None:
        has_pickup = bool(hp_val)
    elif xml_root is not None:
        has_pickup = any(m.attrib.get("number") == "0" and m.attrib.get("implicit") == "yes" for m in xml_root.findall(".//part/measure"))
    else:
        has_pickup = False

    b1_off_raw = cal_section.get("bar1_offset_quarters")
    bar1_offset_quarters = float(b1_off_raw) if b1_off_raw is not None else None
    tmap = load_tempo_map(args.stage1_cal, args.bpm, args.beats_per_bar, eff_bt, args.first_downbeat)
    if args.midi and Path(args.midi).is_file() and not args.prefer_xml:
        onset_source = "midi"
        notes = parse_midi_onsets(
            Path(args.midi),
            args.bpm,
            args.beats_per_bar,
            args.first_downbeat,
            beat_type=eff_bt,
            tempo_map=tmap,
            has_pickup=has_pickup,
            bar1_offset_quarters=bar1_offset_quarters,
        )
    else:
        if not args.xml:
            raise ValueError("--prefer-xml requires --xml <score.musicxml>")
        onset_source = "xml"
        notes = parse_xml_onsets(Path(args.xml), args.bpm, args.beats_per_bar, args.first_downbeat, beat_type=args.beat_type, tempo_map=tmap)

    profile = load_style_profile(args.style_profile) if args.style_profile else None
    pa_cfg = (profile or {}).get("pitch_audit", {})
    ghost_f0_gap_db = float(pa_cfg.get("ghost_f0_gap_db", 12.0))
    ghost_og_db = float(pa_cfg.get("ghost_og_db", 3.0))
    weak_oos_snr_db = float(pa_cfg.get("weak_oos_snr_db", 12.0))

    if args.key_fifths is not None:
        scale_pcs = scale_pcs_from_key_fifths(args.key_fifths)
    else:
        pcs = np.bincount([n["midi"] % 12 for n in notes], minlength=12)
        scale_pcs = set(np.argsort(pcs)[-7:].tolist())

    raw_onset_matched = 0
    if args.raw_midi and Path(args.raw_midi).is_file():
        raw_onset_matched = match_raw_onset_times(notes, Path(args.raw_midi))

    for n in notes:
        ev = harmonic_evidence(data, sr, n.get("t_eval", n["t_on"]), n["midi"])
        n.update(ev)

    clashes, confirmed_ghosts = audit_minor2nd_clashes(
        notes,
        ghost_f0_gap_db=ghost_f0_gap_db,
        ghost_og_db=ghost_og_db,
    )

    register_outliers, confirmed_register_ghosts = audit_extreme_register_outliers(
        notes,
        ghost_og_db=ghost_og_db,
        weak_snr_db=min(weak_oos_snr_db, 10.0),
        overtone_f0_gap_db=ghost_f0_gap_db,
    )
    confirmed_high_pulse_ghosts = audit_isolated_high_pulse_ghosts(notes)
    seen_ghost_keys = {(int(g["weaker_midi"]), round(float(g["t_on"]), 3)) for g in (confirmed_ghosts + confirmed_register_ghosts)}
    unique_high_pulse_ghosts = [
        g for g in confirmed_high_pulse_ghosts
        if (int(g["weaker_midi"]), round(float(g["t_on"]), 3)) not in seen_ghost_keys
    ]
    all_confirmed_ghosts = confirmed_ghosts + confirmed_register_ghosts + unique_high_pulse_ghosts

    trill_recovery_spans, trill_notes_recovered = recover_audio_guided_trills(notes, data, sr)

    oos_notes = [n for n in notes if (n["midi"] % 12) not in scale_pcs]
    weak_oos = [n for n in oos_notes if n["snr_db"] < weak_oos_snr_db or n["og_db"] < ghost_og_db]
    low_og_lh = [n for n in notes if n["staff"] == 2 and n["og_db"] < ghost_og_db]

    removed_ghosts = 0
    cleaned_midi_str = None
    if args.clean_midi:
        if not args.midi:
            raise ValueError("--clean-midi requires --midi <input.mid>")
        # has_pickup already resolved above from stage1_calibration.json or XML
        removed_ghosts = clean_ghost_notes_from_midi(
            Path(args.midi),
            Path(args.clean_midi),
            all_confirmed_ghosts,
            tempo_map=tmap,
            has_pickup=has_pickup,
            bar1_offset_quarters=bar1_offset_quarters,
        )
        if trill_recovery_spans:
            apply_trill_recoveries_to_midi(
                Path(args.clean_midi),
                Path(args.clean_midi),
                trill_recovery_spans,
                tempo_map=tmap,
                has_pickup=has_pickup,
                bar1_offset_quarters=bar1_offset_quarters,
            )
        cleaned_midi_str = str(Path(args.clean_midi))
    remaining_ghosts = max(0, len(all_confirmed_ghosts) - removed_ghosts)

    report = {
        "stage": "stage_2_transcription_pitch_audit",
        "onset_source": onset_source,
        "raw_onset_matched": raw_onset_matched,
        "style_profile": (profile or {}).get("profile_id", "default"),
        "thresholds": {"ghost_f0_gap_db": ghost_f0_gap_db, "ghost_og_db": ghost_og_db, "weak_oos_snr_db": weak_oos_snr_db},
        "total_onsets": len(notes),
        "detected_scale_pcs": sorted(PC_NAMES[c] for c in scale_pcs),
        "minor2nd_clashes": clashes,
        "register_outliers": register_outliers,
        "confirmed_register_ghost_count": len(confirmed_register_ghosts),
        "high_pulse_ghosts": unique_high_pulse_ghosts,
        "confirmed_high_pulse_ghost_count": len(unique_high_pulse_ghosts),
        "confirmed_ghost_count_detected": len(all_confirmed_ghosts),
        "removed_ghost_notes_count": removed_ghosts,
        "confirmed_ghost_count": remaining_ghosts,
        "cleaned_midi": cleaned_midi_str,
        "trill_recovery_spans": trill_recovery_spans,
        "trill_notes_recovered": trill_notes_recovered,
        "out_of_scale_count": len(oos_notes),
        "out_of_scale_checked_pct": 100.0,
        "weak_out_of_scale_count": len(weak_oos),
        "out_of_scale_notes": oos_notes,
        "lh_low_og_candidates_count": len(low_og_lh),
        "lh_low_og_candidates": low_og_lh[:30],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Stage 2 Pitch Audit: {len(notes)} onsets | clashes={len(clashes)} "
        f"(ghosts={len(confirmed_ghosts)}) | out-of-scale={len(oos_notes)} (weak={len(weak_oos)})"
    )


if __name__ == "__main__":
    main()
