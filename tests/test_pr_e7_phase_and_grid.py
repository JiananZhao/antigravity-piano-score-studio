"""PR-E7 tests: Stage 1 odd-parity phase realignment (with independent Lake barline ground truth),
16th-note quantization stub cleanup with melodic-16th protection, Eval <chord/> beaming inheritance,
and non-blocking WARN for input-audio s0_audio_integrity.
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_gate_runner as egr
import stage1_tempo_and_transcribe as s1
from tempo_map import build_bar_map
from transcription_engines import clean_16th_tie_stubs


def _parse_midi_notes_simple(raw_bytes: bytes) -> list[tuple[float, float, int, int]]:
    """Minimal pure-Python MIDI note parser (no mido dependency) for fixture tests."""
    assert raw_bytes[:4] == b"MThd"
    _, _fmt, ntrks, tpq = struct.unpack(">IHhH", raw_bytes[4:14])
    pos = 14
    tempos = [(0, 500000)]
    raw_evs = []
    for _ in range(ntrks):
        tlen = struct.unpack(">I", raw_bytes[pos + 4 : pos + 8])[0]
        end = pos + 8 + tlen
        p = pos + 8
        tick = 0
        running = 0
        while p < end:
            delta = 0
            while True:
                b = raw_bytes[p]
                p += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            tick += delta
            st = raw_bytes[p]
            if st < 0x80:
                st = running
            else:
                p += 1
                if st < 0xF0:
                    running = st
            if st == 0xFF:
                mtype = raw_bytes[p]
                p += 1
                mlen = 0
                while True:
                    b = raw_bytes[p]
                    p += 1
                    mlen = (mlen << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                mdata = raw_bytes[p : p + mlen]
                p += mlen
                if mtype == 0x51 and mlen == 3:
                    tempos.append((tick, (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]))
            elif st in (0xF0, 0xF7):
                mlen = 0
                while True:
                    b = raw_bytes[p]
                    p += 1
                    mlen = (mlen << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                p += mlen
            else:
                hi = st & 0xF0
                if hi in (0xC0, 0xD0):
                    p += 1
                else:
                    d1, d2 = raw_bytes[p], raw_bytes[p + 1]
                    p += 2
                    if hi == 0x90 and d2 > 0:
                        raw_evs.append((tick, "on", d1, d2))
                    elif hi == 0x80 or (hi == 0x90 and d2 == 0):
                        raw_evs.append((tick, "off", d1, 0))
        pos = end

    tempos.sort()

    def tick_to_sec(tk: int) -> float:
        sec = 0.0
        prev_tk, prev_t = 0, 500000
        for ttk, tv in tempos:
            if ttk >= tk:
                break
            sec += (ttk - prev_tk) * (prev_t / 1e6) / tpq
            prev_tk, prev_t = ttk, tv
        return sec + (tk - prev_tk) * (prev_t / 1e6) / tpq

    raw_evs.sort(key=lambda x: (x[0], 0 if x[1] == "off" else 1))
    active: dict[int, tuple[float, int]] = {}
    notes: list[tuple[float, float, int, int]] = []
    for tk, kind, pitch, vel in raw_evs:
        t = tick_to_sec(tk)
        if kind == "on":
            active[pitch] = (t, vel)
        elif pitch in active:
            t0, v0 = active.pop(pitch)
            notes.append((t0, max(t, t0 + 0.02), pitch, v0))
    notes.sort()
    return notes


def test_e7_lake_independent_opening_barlines_and_drifted_downbeat_realignment():
    """Independent ground-truth check on Lake's opening 4 barlines ([0.96, 5.03, 9.37, 13.54]s)
    plus realignment of the Bar 29-33 1-beat slip even when beat_this downbeats drifted.
    """
    fix_dir = Path(__file__).resolve().parent / "fixtures"
    lb = json.loads((fix_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_beats = np.asarray(lb["raw_beats"], dtype=np.float64)
    bpm = float(lb["beat_this_bpm"])
    dur = float(lb["duration_sec"])
    notes = _parse_midi_notes_simple(base64.b64decode((fix_dir / "lake_score_raw.mid.b64").read_text(encoding="utf-8")))

    hop = 0.01
    n_frames = int(dur / hop) + 1
    times = np.arange(n_frames, dtype=np.float64) * hop
    full_flux = np.zeros(n_frames, dtype=np.float64)
    bass_flux = np.zeros(n_frames, dtype=np.float64)
    chroma_flux = np.zeros(n_frames, dtype=np.float64)
    for t0, _t1, p, v in notes:
        idx = int(round(t0 / hop))
        if 0 <= idx < n_frames:
            w = v / 127.0
            full_flux[idx] += w
            if p <= 55:
                bass_flux[idx] += w * (1.5 if p <= 48 else 0.8)
            chroma_flux[idx] += w

    # Simulate worst-case drifted beat_this downbeats (locked to naive raw_beats[0::4])
    drifted_downbeats = raw_beats[0::4]
    bt_info = {"beats": raw_beats, "beat_this_bpm": bpm, "beat_this_bpb": 4, "downbeats": drifted_downbeats}
    bpm_info = s1.calibrate_bpm_and_mode(times, full_flux, dur, bt_info, None, "auto")
    meter_info = s1.calibrate_meter_and_downbeat(
        times, full_flux, bass_flux, chroma_flux, dur, float(lb["first_note_sec"]),
        bpm_info, bt_info, None, None, None,
    )

    qb = np.asarray(meter_info["aligned_beats"], dtype=np.float64)
    bm = build_bar_map(
        beats=qb,
        bpm=float(bpm_info["bpm"]),
        beats_per_bar=4,
        beat_type=4,
        first_downbeat=float(meter_info["first_downbeat"]),
        first_note_sec=float(lb["first_note_sec"]),
        dur_s=dur,
        mode="tempo-map",
        grid=4,
    )
    qb, bm, bp, _applied = s1.realign_bar_map_odd_parity_shifts(
        quarter_beats=qb,
        bar_map=bm,
        bpm=float(bpm_info["bpm"]),
        beats_per_bar=4,
        beat_type=4,
        first_downbeat=float(meter_info["first_downbeat"]),
        first_note_sec=float(lb["first_note_sec"]),
        dur_s=dur,
        mode="tempo-map",
        grid=4,
        times=times,
        bass_flux=bass_flux,
        chroma_flux=chroma_flux,
        full_flux=full_flux,
    )

    # 1. Independent human-verified ground truth for Lake's opening 4 barlines (Eb2, D1/D2, C2, F2)
    gt_opening_barlines = [0.96, 5.03, 9.37, 13.54]
    actual_opening = [float(b["start_sec"]) for b in bm["bars"][:4]]
    for bar_i, (got_t, exp_t) in enumerate(zip(actual_opening, gt_opening_barlines), start=1):
        assert abs(got_t - exp_t) <= 0.08, f"Bar {bar_i} barline {got_t:.3f}s drifted from GT {exp_t:.3f}s"

    # 2. Zero odd-beat shifted 8-bar windows across the entire piece (no bars 33-53 1-beat shift)
    assert bp["odd_shift_windows"] == [], f"Unexpected odd-shift windows: {bp['odd_shift_windows']}"

    # 3. Independent check on real post-Bar-33 chorus bass entries: must land on Beat 1 or Beat 3 (never 2 or 4)
    chorus_bass_times = [132.87, 134.75, 140.50, 142.46]
    all_beat_positions: list[tuple[float, int]] = []
    for b in bm["bars"]:
        for k, bt in enumerate(b["beats"]):
            all_beat_positions.append((float(bt), k + 1))
    for tb in chorus_bass_times:
        nearest_t, beat_num = min(all_beat_positions, key=lambda x: abs(x[0] - tb))
        assert abs(nearest_t - tb) <= 0.12, f"Chorus bass {tb}s far from nearest beat {nearest_t}s"
        assert beat_num in (1, 3), f"Chorus bass {tb}s landed on weak beat {beat_num} instead of Beat 1/3"


def test_e7_realign_bar_map_odd_parity_shifts_synthetic_without_repaired_flag():
    """Post-BarMap odd-parity pass fixes a 1-beat slip even without a clean_beat_sequence flag,
    while never moving Bar 1's first_downbeat.
    """
    # 16 bars at 60 BPM (1.0s/beat), with a subtle 1-beat slip at Bar 9 (stretched gap 1.5s then steady 1.0s)
    beats_first8 = [1.0 + i * 1.0 for i in range(32)]  # t=1..32
    # Missing 1 beat between bar 8 beat 4 (t=32) and bar 9 beat 1 (t=34) -> bass at 34, 38, 42... lands on beat 2!
    beats_second8 = [34.0 + i * 1.0 for i in range(32)]
    all_beats = np.asarray(beats_first8 + beats_second8, dtype=np.float64)
    dur = 68.0
    times = np.arange(0.0, dur, 0.01)
    bass_flux = np.zeros_like(times)
    # True bass downbeats at t=1, 5, 9, ..., 29 (bars 1-8) and t=35, 39, 43, ..., 63 (odd-shifted in naive grid)
    true_bass_ts = [1.0 + 4.0 * m for m in range(8)] + [35.0 + 4.0 * m for m in range(8)]
    for tb in true_bass_ts:
        idx = int(round(tb / 0.01))
        bass_flux[max(0, idx - 1) : min(len(bass_flux), idx + 2)] = 10.0

    bm = build_bar_map(all_beats, 60.0, 4, 4, 1.0, 1.0, dur, mode="tempo-map", grid=4)
    bp_before = s1.check_8bar_bass_parity(bm, times, bass_flux)
    assert len(bp_before["odd_shift_windows"]) >= 1

    _qb, bm_after, bp_after, applied = s1.realign_bar_map_odd_parity_shifts(
        quarter_beats=all_beats,
        bar_map=bm,
        bpm=60.0,
        beats_per_bar=4,
        beat_type=4,
        first_downbeat=1.0,
        first_note_sec=1.0,
        dur_s=dur,
        mode="tempo-map",
        grid=4,
        times=times,
        bass_flux=bass_flux,
        full_flux=bass_flux,
    )
    assert bp_after["odd_shift_windows"] == []
    assert abs(bm_after["bars"][0]["start_sec"] - 1.0) <= 1e-6
    assert len(applied) == 1


def test_e7_clean_16th_tie_stubs_removes_jitter_but_protects_real_melodic_16ths():
    """Protection test using REAL int(round(q * 4)) quantized tuples:
    clean_16th_tie_stubs trims genuine post-rounding `[0.50, 0.85]` jitter stubs on sustained notes,
    while preserving 100% of genuine melodic 16th-note runs and deliberate 16th syncopations.
    """
    def _mk(q_on_sl: float, q_off_sl: float, pitch: int, vel: int) -> tuple[int, int, int, int, float, float]:
        s_on = int(round(q_on_sl))
        s_off = max(s_on + 1, int(round(q_off_sl)))
        return (s_on, s_off - s_on, pitch, vel, q_on_sl, q_off_sl)

    raw_q = [
        # 1. Genuine 4-note melodic 16th-note run at slots 0, 1, 2, 3 (D5-Eb5-Bb5-F5) -> MUST STAY UNTOUCHED
        _mk(0.02, 1.00, 74, 80),
        _mk(1.01, 2.00, 75, 80),
        _mk(2.00, 3.00, 82, 82),
        _mk(3.01, 4.00, 77, 84),
        # 2. Intentional 16th-note syncopation at slot 11 (q_on_sl=11.02, dist to beat 12 is 0.98 > 0.85) -> MUST STAY
        _mk(11.02, 16.00, 72, 85),
        # 3. Release-jitter tail stub: q_off_sl=20.62 rounds to 21 (dur=5, overshoot=0.62 in [0.50, 0.85]) -> TRIM TO 4
        _mk(16.01, 20.62, 60, 75),
        # 4. Attack-jitter leading stub: q_on_sl=23.38 rounds to 23 (dist to beat 24 = 0.62 in [0.50, 0.85]) -> SNAP TO 24
        _mk(23.38, 28.05, 64, 75),
    ]
    # Verify preconditions from real rounding
    assert raw_q[5][0] == 16 and raw_q[5][1] == 5
    assert raw_q[6][0] == 23 and raw_q[6][1] == 5

    cleaned = clean_16th_tie_stubs(raw_q, grid=4)

    # Genuine melodic 16th run: 100% preserved
    assert cleaned[0:4] == [(0, 1, 74, 80), (1, 1, 75, 80), (2, 1, 82, 82), (3, 1, 77, 84)]
    # Deliberate 16th syncopation: 100% preserved
    assert cleaned[4] == (11, 5, 72, 85)
    # Release-jitter tail stub trimmed from dur=5 to dur=4
    assert cleaned[5] == (16, 4, 60, 75)
    # Attack-jitter leading stub snapped from slot 23 -> 24 (dur 5 -> 4)
    assert cleaned[6] == (24, 4, 64, 75)


def test_e7_eval_chord_beaming_and_s0_audio_integrity_warn():
    """Eval <chord/> notes inside beamed 16th chords are NOT counted as isolated 16ths,
    while genuinely unbeamed 16th notes/chords ARE still strictly counted.
    """
    xml_str = """<score-partwise version="4.0"><part id="P1"><measure number="1">
      <!-- Beamed 16th chord (parent has <beam>, chord tone has no <beam>) -> 0 spurious -->
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>16th</type><beam number="1">begin</beam><beam number="2">begin</beam></note>
      <note><chord/><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>16th</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>16th</type><beam number="1">end</beam><beam number="2">end</beam></note>
      <!-- Genuinely isolated/unbeamed 16th chord (2 notes, neither beamed) -> MUST count 2 -->
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><type>16th</type></note>
      <note><chord/><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><type>16th</type></note>
    </measure></part></score-partwise>"""
    root = ET.fromstring(xml_str)
    assert egr.count_spurious_16_32_notes(root, selected_grid=4) == 2
    assert egr.count_spurious_16_32_notes(root, selected_grid=2) == 5


def test_e7_s0_audio_integrity_three_tiers():
    """s0_audio_integrity returns PASS on clean audio, WARN on moderate input clips/jumps/dropouts,
    and FAIL on severe audio corruption.
    """
    assert egr.evaluate_s0_audio_integrity(0, 0, 0) == "PASS"
    assert egr.evaluate_s0_audio_integrity(3, 678, 7) == "WARN"
    assert egr.evaluate_s0_audio_integrity(600, 0, 0) == "FAIL"
    assert egr.evaluate_s0_audio_integrity(0, 0, 50) == "FAIL"
    assert egr.evaluate_s0_audio_integrity(0, 6000, 0) == "FAIL"
