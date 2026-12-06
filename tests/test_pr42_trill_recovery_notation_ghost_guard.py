"""PR #42 regression tests:
1. Stage 2 tightened high_pulse_ghosts climax top-note exemption (f0_db > -50 & sim_f0_gap_db < 20).
2. Stage 2 Audio-Guided Trill Recovery (stuck long note split, genuine long note protection, gap fill)
   + Stage 4 performance note application.
3. Stage 3 trill `tr` condensation + zero unmarked_gt12 / >3-ledger / cross-hand same-pitch overlap guards.
4. Stage 4 gentle RH voicing polish reducing forte chord inversion without top-note overshoot.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
import numpy as np

# Ensure scripts directory is importable even in minimal environments without soundfile/mido
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
for _mod in ("soundfile", "mido"):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            sys.modules[_mod] = types.ModuleType(_mod)

import stage2_pitch_audit as s2
import stage3_engrave_study_score as s3
import pedal_and_velocity as pv


def _synth_piano_tone(sr: int, t_arr: np.ndarray, t0: float, dur: float, midi: int, amp: float = 0.35) -> np.ndarray:
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    sig = np.zeros_like(t_arr)
    mask = (t_arr >= t0) & (t_arr < t0 + dur)
    if not np.any(mask):
        return sig
    tau = t_arr[mask] - t0
    env = np.minimum(1.0, tau / 0.008) * np.exp(-tau / max(0.06, dur * 0.9))
    sig[mask] = amp * env * (0.75 * np.sin(2.0 * np.pi * f0 * tau) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * tau))
    return sig


# =============================================================================
# 1. Stage 2: Tightened high_pulse_ghosts climax top-note exemption
# =============================================================================
def test_high_pulse_ghost_flags_weak_f0_ghost_while_keeping_genuine_climax():
    notes = [
        # Fake ghost case: 1:28.72 F6 (vel=80, f0_db=-54.75, sim_f0_gap=21.05) over G5 (f0_db=-33.70)
        {"t_on": 88.718, "t_eval": 88.718, "midi": 79, "staff": 1, "raw_vel": 82, "raw_dur_sec": 0.25, "f0_db": -33.70, "og_db": 12.0, "measure": 62, "beat": 3.5, "name": "G5"},
        {"t_on": 88.718, "t_eval": 88.718, "midi": 89, "staff": 1, "raw_vel": 80, "raw_dur_sec": 0.034, "f0_db": -54.75, "og_db": 1.8, "measure": 62, "beat": 3.5, "name": "F6"},
        # Genuine climax case: 1:38.04 F6 (vel=81, f0_db=-43.59, sim_f0_gap=16.22) over C5 (f0_db=-27.37)
        {"t_on": 98.042, "t_eval": 98.042, "midi": 72, "staff": 1, "raw_vel": 85, "raw_dur_sec": 0.30, "f0_db": -27.37, "og_db": 14.0, "measure": 68, "beat": 1.0, "name": "C5"},
        {"t_on": 98.042, "t_eval": 98.042, "midi": 89, "staff": 1, "raw_vel": 81, "raw_dur_sec": 0.030, "f0_db": -43.59, "og_db": 2.1, "measure": 68, "beat": 1.0, "name": "F6"},
    ]
    ghosts = s2.audit_isolated_high_pulse_ghosts(notes)
    flagged_times = [round(g["t_on"], 3) for g in ghosts]
    assert 88.718 in flagged_times, f"Expected fake ghost at 88.718s to be flagged, got {ghosts}"
    assert 98.042 not in flagged_times, f"Expected genuine climax F6 at 98.042s to be exempted, got {ghosts}"


# =============================================================================
# 2. Stage 2 + Stage 4: Audio-Guided Trill Recovery
# =============================================================================
def test_trill_recovery_splits_stuck_long_note_with_audio_oscillation():
    sr = 22050
    dur_total = 1.6
    t = np.arange(int(sr * dur_total)) / float(sr)
    rng = np.random.default_rng(42)
    audio = rng.normal(0.0, 0.001, size=(len(t), 2))

    # Real performance: Bb5 (82) <-> C6 (84) every 68ms from t=0.20s to t=0.95s
    p_seq = [82, 84] * 6
    for idx, p in enumerate(p_seq):
        sig = _synth_piano_tone(sr, t, 0.20 + idx * 0.068, 0.064, p, amp=0.35)
        audio[:, 0] += sig
        audio[:, 1] += sig * 0.9

    # TransKun merged the tail into a stuck 560ms Bb5 note
    notes = [
        {"t_on": 0.200, "t_eval": 0.200, "midi": 82, "staff": 1, "raw_dur_sec": 0.050, "raw_vel": 74, "measure": 40},
        {"t_on": 0.268, "t_eval": 0.268, "midi": 84, "staff": 1, "raw_dur_sec": 0.053, "raw_vel": 76, "measure": 40},
        {"t_on": 0.336, "t_eval": 0.336, "midi": 82, "staff": 1, "raw_dur_sec": 0.560, "raw_vel": 75, "measure": 40},
    ]
    spans, n_rec = s2.recover_audio_guided_trills(notes, audio, sr)
    assert len(spans) == 1, f"Expected 1 recovered trill span, got {spans}"
    assert spans[0]["mode"] == "split_stuck_long_note"
    assert n_rec >= 5, f"Expected >=5 recovered alternating notes, got {n_rec}"
    rec_pitches = {n["midi"] for n in spans[0]["recovered_notes"]}
    assert rec_pitches == {82, 84}


def test_trill_recovery_does_not_split_genuine_sustained_long_note():
    sr = 22050
    dur_total = 1.4
    t = np.arange(int(sr * dur_total)) / float(sr)
    rng = np.random.default_rng(7)
    audio = rng.normal(0.0, 0.001, size=(len(t), 2))

    # Genuine quick grace/mordent then sustained Bb5 (NO C6 oscillation after 0.336s)
    sig = (
        _synth_piano_tone(sr, t, 0.200, 0.055, 82, amp=0.35)
        + _synth_piano_tone(sr, t, 0.268, 0.055, 84, amp=0.35)
        + _synth_piano_tone(sr, t, 0.336, 0.600, 82, amp=0.35)
    )
    audio[:, 0] += sig
    audio[:, 1] += sig

    notes = [
        {"t_on": 0.200, "t_eval": 0.200, "midi": 82, "staff": 1, "raw_dur_sec": 0.050, "raw_vel": 74, "measure": 40},
        {"t_on": 0.268, "t_eval": 0.268, "midi": 84, "staff": 1, "raw_dur_sec": 0.053, "raw_vel": 76, "measure": 40},
        {"t_on": 0.336, "t_eval": 0.336, "midi": 82, "staff": 1, "raw_dur_sec": 0.560, "raw_vel": 75, "measure": 40},
    ]
    spans, n_rec = s2.recover_audio_guided_trills(notes, audio, sr)
    assert len(spans) == 0 and n_rec == 0, f"Genuine sustained note must NOT be split, got {spans}"


def test_trill_recovery_fills_dropped_gap_and_preserves_closing_turn():
    sr = 22050
    dur_total = 1.4
    t = np.arange(int(sr * dur_total)) / float(sr)
    rng = np.random.default_rng(99)
    audio = rng.normal(0.0, 0.001, size=(len(t), 2))

    # Audio has Bb5(0.20) -> C6(0.26) -> Bb5(0.34) -> C6(0.41, missed by TransKun!) -> Bb5(0.48) -> A5(0.55) -> Bb5(0.62)
    real_events = [
        (0.200, 0.055, 82),
        (0.260, 0.055, 84),
        (0.340, 0.055, 82),
        (0.410, 0.055, 84),  # dropped in MIDI -> 142ms gap
        (0.482, 0.055, 82),
        (0.550, 0.060, 81),  # closing turn A5
        (0.620, 0.120, 82),  # resolution Bb5
    ]
    for t0, d, p in real_events:
        sig = _synth_piano_tone(sr, t, t0, d, p, amp=0.35)
        audio[:, 0] += sig
        audio[:, 1] += sig

    notes = [
        {"t_on": 0.200, "t_eval": 0.200, "midi": 82, "staff": 1, "raw_dur_sec": 0.055, "raw_vel": 74, "measure": 80},
        {"t_on": 0.260, "t_eval": 0.260, "midi": 84, "staff": 1, "raw_dur_sec": 0.055, "raw_vel": 75, "measure": 80},
        {"t_on": 0.340, "t_eval": 0.340, "midi": 82, "staff": 1, "raw_dur_sec": 0.055, "raw_vel": 74, "measure": 80},
        {"t_on": 0.482, "t_eval": 0.482, "midi": 82, "staff": 1, "raw_dur_sec": 0.055, "raw_vel": 74, "measure": 80},
        {"t_on": 0.550, "t_eval": 0.550, "midi": 81, "staff": 1, "raw_dur_sec": 0.060, "raw_vel": 70, "measure": 80},
        {"t_on": 0.620, "t_eval": 0.620, "midi": 82, "staff": 1, "raw_dur_sec": 0.120, "raw_vel": 72, "measure": 80},
    ]
    spans, n_rec = s2.recover_audio_guided_trills(notes, audio, sr)
    assert len(spans) >= 1 and n_rec >= 1, f"Expected gap fill, got {spans}"
    assert spans[0]["mode"] == "fill_trill_gap"
    assert spans[0]["recovered_notes"][0]["midi"] == 84
    assert 0.36 <= spans[0]["recovered_notes"][0]["t_on"] <= 0.45


def test_stage4_apply_trill_recoveries_replaces_stuck_note_and_inserts_crisp_trill():
    perf_notes = [
        {"st": 0.200, "et": 0.255, "pitch": 82, "staff": 1, "measure": 40, "calc_vel": 74, "raw_vel": 74, "arpeggiate": False},
        {"st": 0.268, "et": 0.320, "pitch": 84, "staff": 1, "measure": 40, "calc_vel": 75, "raw_vel": 75, "arpeggiate": False},
        {"st": 0.336, "et": 0.896, "pitch": 82, "staff": 1, "measure": 40, "calc_vel": 75, "raw_vel": 75, "arpeggiate": False},
    ]
    spans = [
        {
            "mode": "split_stuck_long_note",
            "measure": 40,
            "replace_target": {"midi": 82, "t_on": 0.336, "dur_sec": 0.560},
            "recovered_notes": [
                {"t_on": 0.336, "dur_sec": 0.062, "midi": 82, "vel": 74},
                {"t_on": 0.404, "dur_sec": 0.062, "midi": 84, "vel": 76},
                {"t_on": 0.472, "dur_sec": 0.062, "midi": 82, "vel": 74},
                {"t_on": 0.540, "dur_sec": 0.062, "midi": 84, "vel": 75},
            ],
        }
    ]
    n_ins = pv.apply_trill_recoveries_to_notes(perf_notes, spans, max_bar=100)
    assert n_ins == 4
    assert len(perf_notes) == 6  # 2 seed notes + 4 recovered (stuck long note removed)
    assert all((n["et"] - n["st"]) < 0.10 for n in perf_notes)
    assert sum(1 for n in perf_notes if n.get("trill_recovered")) == 4


# =============================================================================
# 3. Stage 3: Trill `tr` condensation + Playability/Notation Zero-Blocker Guards
# =============================================================================
def test_condense_trill_runs_to_ornaments_and_preserve_turn():
    # 8 rapid 16th-note alternations Bb5(82)/C6(84) at slots 0..7 + closing turn A5(81)@8 -> Bb5(82)@9
    notes = [
        s3.RawNote(start_slot=i, dur=1, pitch=(82 if i % 2 == 0 else 84), hand=1)
        for i in range(8)
    ] + [
        s3.RawNote(start_slot=8, dur=1, pitch=81, hand=1),
        s3.RawNote(start_slot=9, dur=3, pitch=82, hand=1),
    ]
    n_runs = s3.condense_trill_runs_to_ornaments(notes, divisions=4)
    assert n_runs == 1
    assert len(notes) == 3  # 1 condensed trill note + 2 closing turn notes
    assert notes[0].pitch == 82 and notes[0].dur == 8 and notes[0].trill_mark is True
    assert notes[1].pitch == 81 and notes[1].start_slot == 8 and notes[1].trill_mark is False
    assert notes[2].pitch == 82 and notes[2].start_slot == 9 and notes[2].trill_mark is False

    # Verify propagation through slice_into_bars -> build_voice_atoms
    bars_map, _ = s3.slice_into_bars(notes, pickup_start=0, bar_slots=16)
    segs = bars_map[(1, 1)]
    assert segs[0].trill_mark is True and segs[0].trill_wavy == "both"
    evs = [s3.ChordEvent(slot=s.slot, dur=s.dur, segs=[s]) for s in segs]
    atoms = s3.build_voice_atoms(evs, bar_len=16, other=None, divisions=4, beat_slots=4, beam_group_slots=4)
    assert atoms[0].trill_mark is True and atoms[0].trill_wavy == "both"


def test_mark_cross_voice_arpeggiate_eliminates_unmarked_gt12():
    # Staff 1 at slot 0: v1 has G5 (79), v2 has E4 (64) -> combined span = 15st (>12st), neither individually >12st
    at_v1 = s3.RenderedAtom(slot=0, dur=4, type_str="quarter", dotted=False, is_rest=False, print_object=True, pitches=[(79, False, False, False)])
    at_v2 = s3.RenderedAtom(slot=0, dur=4, type_str="quarter", dotted=False, is_rest=False, print_object=True, pitches=[(64, False, False, False)])
    bar_atoms_cache = {(1, 1): ([at_v1], [at_v2]), (1, 2): ([], [])}
    bar_display_staff = {(1, 1, 0): 1, (1, 2, 0): 1}
    marked = s3.mark_cross_voice_arpeggiate_atoms(bar_atoms_cache, bar_display_staff, 1, 1, max_hand_span=12)
    assert marked == 1
    assert at_v1.pitches[0][3] is True
    assert at_v2.pitches[0][3] is True


def test_plan_score_octave_shifts_covers_extreme_notes_on_both_clefs_and_ties():
    pc_table = s3.FLAT_PC_SPELLING
    # Timeline in XML order:
    # 1) High note in F clef: C5 (72, 4 ledgers above F clef -> needs 8va)
    # 2) Low note in G clef: D3 (50, 4 ledgers below G clef -> needs 8vb)
    # 3) Tied high note in G clef: G6 (91, 4 ledgers above G clef) with is_tie_stop=True -> must still get 8va
    tl = [
        (1, 5, 0, [72], "F", (False, False), (False, False)),
        (2, 1, 0, [50], "G", (False, False), (False, False)),
        (3, 1, 0, [91], "G", (False, False), (True, True)),
    ]
    starts, stops = s3.plan_score_octave_shifts(tl, pc_table)
    assert starts.get((1, 5, 0)) == "down"
    assert stops.get((1, 5, 0)) == "stop"
    assert starts.get((2, 1, 0)) == "up"
    assert starts.get((3, 1, 0)) == "down"
    assert len(starts) == len(stops), f"Unclosed octave shifts: starts={starts}, stops={stops}"


def test_build_voice_atoms_s3ab_never_creates_cross_hand_same_pitch_overlap():
    # RH has isolated even-slot 16th note C4 (60) at slot 0, dur=1.
    # LH holds C4 (60) at slot 1 -> Rule S3-B must NOT extend RH dur to 2.
    ev = s3.ChordEvent(slot=0, dur=1, segs=[s3.BarSegment(bar=1, slot=0, dur=1, pitch=60, hand=1)])
    atoms_blocked = s3.build_voice_atoms(
        [ev], bar_len=16, other=None, divisions=4, beat_slots=4, beam_group_slots=4,
        opp_hand_pitch_slots={60: {1, 2}},
    )
    assert atoms_blocked[0].dur == 1, f"Expected dur=1 when opposite hand holds same pitch at slot 1, got {atoms_blocked[0].dur}"

    atoms_free = s3.build_voice_atoms(
        [ev], bar_len=16, other=None, divisions=4, beat_slots=4, beam_group_slots=4,
        opp_hand_pitch_slots={},
    )
    assert atoms_free[0].dur == 2


# =============================================================================
# 4. Stage 4: Gentle RH Voicing Polish without top-note overshoot
# =============================================================================
def test_rh_voicing_polish_reduces_forte_inversion_without_overshoot():
    # Forte RH chord where top note (raw_vel=62, cap=raw+6=68) is overpowered by inner note (calc_vel=74)
    notes = [
        {"st": 1.0, "et": 1.4, "pitch": 76, "staff": 1, "measure": 10, "raw_vel": 62, "calc_vel": 64, "closed_loop_delta_vel": 2},
        {"st": 1.0, "et": 1.4, "pitch": 71, "staff": 1, "measure": 10, "raw_vel": 72, "calc_vel": 74, "closed_loop_delta_vel": 2},
    ]
    adj = pv.enforce_top_voice_voicing_floor(notes)
    assert adj >= 1
    top_v = notes[0]["calc_vel"]
    inner_v = notes[1]["calc_vel"]
    assert top_v <= 68, f"Top note must respect raw_vel+6 cap (68), got {top_v}"
    assert top_v > inner_v, f"Top melody ({top_v}) must lead inner chord tone ({inner_v}) after gentle ducking"




def test_trill_recovery_splits_stuck_long_note_after_2note_pair_and_212ms_gap():
    """PR #42 follow-up: 2-note leading 1-2st pair + <=250ms gap + >=200ms stuck note splits on >=3 STFT peaks."""
    sr = 22050
    # 6 alternating Bb5 (82) <-> C6 (84) oscillations spanning 0.24s .. 1.12s
    events = [
        (0.24, 0.09, 82),
        (0.35, 0.09, 84),
        (0.47, 0.09, 82),
        (0.58, 0.09, 84),
        (0.70, 0.09, 82),
        (0.81, 0.09, 84),
        (0.93, 0.09, 82),
        (1.04, 0.09, 84),
    ]
    t_arr = np.arange(int(sr * 1.4), dtype=np.float64) / sr
    audio_trill = np.zeros_like(t_arr)
    for t0, dur, midi in events:
        audio_trill += _synth_piano_tone(sr, t_arr, t0, dur, midi, amp=0.35)
    # TransKun emitted only 2 leading notes (Bb5 -> C6), then a 212ms gap, then a 560ms stuck Bb5
    notes = [
        {"t_on": 0.242, "dur_sec": 0.095, "midi": 82, "vel": 68, "measure": 40},
        {"t_on": 0.356, "dur_sec": 0.095, "midi": 84, "vel": 70, "measure": 40},
        {"t_on": 0.568, "dur_sec": 0.560, "midi": 82, "vel": 66, "measure": 40},
    ]
    spans, total_rec = s2.recover_audio_guided_trills(notes, audio_trill, sr)
    assert total_rec >= 4, f"Expected >=4 recovered trill notes across gap+stuck note, got spans={spans}, total={total_rec}"
    assert len(spans) == 1 and spans[0]["mode"] == "split_stuck_long_note"
    rec = spans[0]["recovered_notes"]
    pitches_rec = {n["midi"] for n in rec}
    assert pitches_rec == {82, 84}, f"Expected both Bb5 & C6 recovered, got {pitches_rec}"

    # Verify Stage 3 condenses the combined leading + recovered alternating run into <trill-mark/>
    # Simulate 16th-note grid (divisions=4, 1 slot = 0.11s)
    raw_run = [
        s3.RawNote(start_slot=idx, dur=1, pitch=(82 if idx % 2 == 0 else 84), hand=1)
        for idx in range(6)
    ]
    condensed = s3.condense_trill_runs_to_ornaments(raw_run, divisions=4)
    assert condensed == 1 and any(n.trill_mark for n in raw_run)

    # Negative check: 2-note pair + genuine sustained long note (no oscillation) must NOT split
    audio_sustained = np.zeros_like(t_arr)
    for t0, dur, midi in [(0.24, 0.09, 82), (0.35, 0.09, 84), (0.56, 0.58, 82)]:
        audio_sustained += _synth_piano_tone(sr, t_arr, t0, dur, midi, amp=0.35)
    spans_no, total_no = s2.recover_audio_guided_trills(notes, audio_sustained, sr)
    assert total_no == 0 and len(spans_no) == 0, f"Genuine sustained note must not be split, got {spans_no}"


def test_plan_score_octave_shifts_15ma_for_g7_and_eval_zero_excess_ledgers():
    """PR #42 follow-up: Extreme treble G7 (MIDI 103) upgrades 8va -> 15ma cleanly so notes_gt3_ledger_lines == 0."""
    import xml.etree.ElementTree as ET
    import eval_gate_runner as egr

    pc_table = s3.SHARP_PC_SPELLING
    # Bar 214 sequence: G6(91) -> B6(95) -> G7(103) -> G7(103) -> F#7(102) -> D6(86)
    pitches_seq = [91, 95, 103, 103, 102, 86]
    tl = [
        (214, 1, idx, [p], "G", (False, False), (False, False))
        for idx, p in enumerate(pitches_seq)
    ]
    starts, stops = s3.plan_score_octave_shifts(tl, pc_table)
    assert starts.get((214, 1, 0)) == "down"
    assert stops.get((214, 1, 1)) == "stop"
    assert starts.get((214, 1, 2)) == "down15"
    assert stops.get((214, 1, 3)) == "stop15"
    assert starts.get((214, 1, 4)) == "down"
    assert len(starts) == len(stops), f"Unclosed octave shifts: starts={starts}, stops={stops}"

    # Build minimal MusicXML mirroring stage3 emission and validate with eval_gate_runner
    root = ET.Element("score-partwise")
    part = ET.SubElement(root, "part", id="P1")
    meas = ET.SubElement(part, "measure", number="214")
    attr = ET.SubElement(meas, "attributes")
    c1 = ET.SubElement(attr, "clef", number="1")
    ET.SubElement(c1, "sign").text = "G"
    ET.SubElement(c1, "line").text = "2"

    for idx, midi in enumerate(pitches_seq):
        akey = (214, 1, idx)
        if akey in starts:
            otok = starts[akey]
            otype = "down" if otok.startswith("down") else "up"
            osize = "15" if otok.endswith("15") else "8"
            odir = ET.SubElement(meas, "direction", placement="above")
            ET.SubElement(ET.SubElement(odir, "direction-type"), "octave-shift", type=otype, size=osize)
            ET.SubElement(odir, "staff").text = "1"
        n = ET.SubElement(meas, "note")
        step, alter = pc_table[midi % 12]
        pe = ET.SubElement(n, "pitch")
        ET.SubElement(pe, "step").text = step
        if alter != 0:
            ET.SubElement(pe, "alter").text = str(alter)
        ET.SubElement(pe, "octave").text = str((midi // 12) - 1)
        ET.SubElement(n, "duration").text = "1"
        ET.SubElement(n, "voice").text = "1"
        ET.SubElement(n, "staff").text = "1"
        if akey in stops:
            stok = stops[akey]
            osize = "15" if stok.endswith("15") else "8"
            odir_s = ET.SubElement(meas, "direction", placement="above")
            ET.SubElement(ET.SubElement(odir_s, "direction-type"), "octave-shift", type="stop", size=osize)
            ET.SubElement(odir_s, "staff").text = "1"

    ev = egr.evaluate_ledger_lines_and_octave_shifts(root)
    assert ev["notes_gt3_ledger_lines"] == 0, f"Expected 0 excess ledger lines for G7 under 15ma, got {ev}"
    assert ev["unclosed_octave_shifts"] == 0, f"Expected 0 unclosed octave shifts, got {ev}"


def test_rh_voicing_polish_ducks_inner_even_when_top_lift_blocked():
    """PR #42 follow-up: Forte RH inner tone still ducks gently when top note was closed-loop attenuated."""
    notes = [
        {"st": 2.0, "et": 2.4, "pitch": 81, "staff": 1, "measure": 20, "raw_vel": 64, "calc_vel": 60, "closed_loop_delta_vel": -18},
        {"st": 2.0, "et": 2.4, "pitch": 74, "staff": 1, "measure": 20, "raw_vel": 72, "calc_vel": 72, "closed_loop_delta_vel": -2},
    ]
    adj = pv.enforce_top_voice_voicing_floor(notes)
    assert adj >= 1
    assert notes[0]["calc_vel"] == 60, "Closed-loop attenuated top note must NOT be lifted"
    assert notes[1]["calc_vel"] < notes[0]["calc_vel"], (
        f"Protruding inner tone ({notes[1]['calc_vel']}) must duck below top note ({notes[0]['calc_vel']})"
    )
    assert notes[1].get("inner_voicing_ducked") is True


if __name__ == "__main__":
    tests = [
        test_high_pulse_ghost_flags_weak_f0_ghost_while_keeping_genuine_climax,
        test_trill_recovery_splits_stuck_long_note_with_audio_oscillation,
        test_trill_recovery_does_not_split_genuine_sustained_long_note,
        test_trill_recovery_fills_dropped_gap_and_preserves_closing_turn,
        test_stage4_apply_trill_recoveries_replaces_stuck_note_and_inserts_crisp_trill,
        test_condense_trill_runs_to_ornaments_and_preserve_turn,
        test_mark_cross_voice_arpeggiate_eliminates_unmarked_gt12,
        test_plan_score_octave_shifts_covers_extreme_notes_on_both_clefs_and_ties,
        test_build_voice_atoms_s3ab_never_creates_cross_hand_same_pitch_overlap,
        test_rh_voicing_polish_reduces_forte_inversion_without_overshoot,
        test_trill_recovery_splits_stuck_long_note_after_2note_pair_and_212ms_gap,
        test_plan_score_octave_shifts_15ma_for_g7_and_eval_zero_excess_ledgers,
        test_rh_voicing_polish_ducks_inner_even_when_top_lift_blocked,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} PR #42 TESTS PASSED!")


def test_pr42_stuck_long_note_bar40_prefix_oscillation_tail_sustain_and_inner_voice():
    """PR #42 final follow-up: Bar 40 scenario where only 2 leading notes precede a 212ms gap
    + 560ms stuck Bb5, inner-voice Eb5 notes overlap/intervene, and only the first half
    (58.35-58.85s) oscillates while the second half (58.85-59.13s) is a steady sustained Bb5 tail.
    Must split the oscillating prefix, preserve the sustained landing tail, and condense in Stage 3.
    """
    sr = 22050
    dur = 2.0
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    audio = np.zeros_like(t)

    f_bb5 = 440.0 * (2.0 ** ((82 - 69) / 12.0))
    f_c6 = 440.0 * (2.0 ** ((84 - 69) / 12.0))
    f_eb5 = 440.0 * (2.0 ** ((75 - 69) / 12.0))

    # Oscillate Bb5 <-> C6 across 0.24s..0.85s (relative to 58.0s), then sustain steady Bb5 0.85s..1.13s
    osc_events = [
        (0.242, 0.065, f_bb5),
        (0.356, 0.065, f_c6),
        (0.425, 0.068, f_bb5),
        (0.495, 0.068, f_c6),
        (0.568, 0.068, f_bb5),
        (0.638, 0.068, f_c6),
        (0.710, 0.068, f_bb5),
        (0.780, 0.068, f_c6),
    ]
    for t0, d0, f0 in osc_events:
        m = (t >= t0) & (t < t0 + d0)
        env = np.sin(np.pi * (t[m] - t0) / d0)
        audio[m] += 0.35 * env * np.sin(2.0 * np.pi * f0 * (t[m] - t0))
    # Steady sustained Bb5 landing tail 0.850s..1.128s
    m_tail = (t >= 0.850) & (t < 1.128)
    audio[m_tail] += 0.30 * np.exp(-1.5 * (t[m_tail] - 0.850)) * np.sin(2.0 * np.pi * f_bb5 * (t[m_tail] - 0.850))
    # Accompaniment inner-voice Eb5 stacked near 0.573s
    m_eb = (t >= 0.573) & (t < 0.620)
    audio[m_eb] += 0.15 * np.sin(2.0 * np.pi * f_eb5 * (t[m_eb] - 0.573))

    notes = [
        {"t_on": 0.242, "t_eval": 0.242, "dur_sec": 0.050, "raw_dur_sec": 0.050, "midi": 82, "vel": 76, "raw_vel": 76, "staff": 1, "measure": 40},
        {"t_on": 0.356, "t_eval": 0.356, "dur_sec": 0.053, "raw_dur_sec": 0.053, "midi": 84, "vel": 74, "raw_vel": 74, "staff": 1, "measure": 40},
        # Intervening inner-voice Eb5 inside the 212ms gap + stacked Eb5 at 0.573s + mid-trill Eb5 at 0.700s
        {"t_on": 0.460, "t_eval": 0.460, "dur_sec": 0.041, "raw_dur_sec": 0.041, "midi": 75, "vel": 58, "raw_vel": 58, "staff": 1, "measure": 40},
        {"t_on": 0.568, "t_eval": 0.568, "dur_sec": 0.560, "raw_dur_sec": 0.560, "midi": 82, "vel": 75, "raw_vel": 75, "staff": 1, "measure": 40},
        {"t_on": 0.573, "t_eval": 0.573, "dur_sec": 0.041, "raw_dur_sec": 0.041, "midi": 75, "vel": 58, "raw_vel": 58, "staff": 1, "measure": 40},
        {"t_on": 0.700, "t_eval": 0.700, "dur_sec": 0.041, "raw_dur_sec": 0.041, "midi": 75, "vel": 55, "raw_vel": 55, "staff": 1, "measure": 40},
    ]

    spans, recovered = s2.recover_audio_guided_trills(notes, audio, sr)
    stuck_spans = [sp for sp in spans if sp["mode"] == "split_stuck_long_note"]
    assert len(stuck_spans) == 1, f"Expected Bar 40 stuck trill to split, got {spans}"
    rec = stuck_spans[0]["recovered_notes"]
    assert len(rec) >= 5, f"Expected >=5 recovered trill+landing notes, got {rec}"
    assert {n["midi"] for n in rec} == {82, 84}
    # Final note must preserve the sustained Bb5 landing tail (not clipped to 85ms)
    assert rec[-1]["midi"] == 82 and rec[-1]["dur_sec"] >= 0.16, (
        f"Expected sustained Bb5 landing tail >=160ms, got {rec[-1]}"
    )

    # Confirm Stage 3 condenses the combined Bar 40 run into a <trill-mark/> ornament
    slot_sec = 0.070
    s3_notes = [
        s3.RawNote(start_slot=int(round(0.242 / slot_sec)), dur=1, pitch=82, hand=1),
        s3.RawNote(start_slot=int(round(0.356 / slot_sec)), dur=1, pitch=84, hand=1),
    ]
    for rn in rec:
        s3_notes.append(
            s3.RawNote(
                start_slot=int(round(rn["t_on"] / slot_sec)),
                dur=max(1, int(round(rn["dur_sec"] / slot_sec))),
                pitch=rn["midi"],
                hand=1,
            )
        )
    s3_notes.sort(key=lambda x: (x.start_slot, x.pitch))
    n_tr = s3.condense_trill_runs_to_ornaments(s3_notes, divisions=4)
    assert n_tr >= 1, f"Expected Stage 3 to condense recovered Bar 40 trill into tr ornament, notes={s3_notes}"


def test_pr42_s3_playability_length_scaled_spurious_16_32():
    """PR #42 final follow-up: On 16th-note grids, s3_r1_playability_notation scales isolated-16th
    allowance proportionally with piece length (1.0% PASS / 2.5% WARN) while keeping strict raw
    counts on 8th-note grids and still failing excessive clutter.
    """
    import eval_gate_runner as egr
    # 298-bar classical sonata (5818 notes, 39 isolated 16ths = 0.67% < 1.0%) -> PASS
    assert egr.evaluate_s3_playability_notation(
        unmarked_gt12=0,
        impossible_span_gt16=0,
        unclosed_ties=0,
        ledger_verdict="PASS",
        overlap_verdict="PASS",
        span_verdict="PASS",
        spurious_16_32=39,
        total_syms=5818,
        selected_grid=4,
        s3_sp16_pass=12,
        s3_sp16_warn=30,
        s3_sp16_pass_pct=1.0,
        s3_sp16_warn_pct=2.5,
    ) == "PASS"

    # Moderate clutter (1.5% = 87 notes on 5818) -> WARN
    assert egr.evaluate_s3_playability_notation(
        unmarked_gt12=0,
        impossible_span_gt16=0,
        unclosed_ties=0,
        ledger_verdict="PASS",
        overlap_verdict="PASS",
        span_verdict="PASS",
        spurious_16_32=87,
        total_syms=5818,
        selected_grid=4,
        s3_sp16_pass=12,
        s3_sp16_warn=30,
        s3_sp16_pass_pct=1.0,
        s3_sp16_warn_pct=2.5,
    ) == "WARN"

    # Severe clutter (3.4% = 200 notes on 5818) -> FAIL
    assert egr.evaluate_s3_playability_notation(
        unmarked_gt12=0,
        impossible_span_gt16=0,
        unclosed_ties=0,
        ledger_verdict="PASS",
        overlap_verdict="PASS",
        span_verdict="PASS",
        spurious_16_32=200,
        total_syms=5818,
        selected_grid=4,
        s3_sp16_pass=12,
        s3_sp16_warn=30,
        s3_sp16_pass_pct=1.0,
        s3_sp16_warn_pct=2.5,
    ) == "FAIL"

    # 8th-note grid (selected_grid=2) keeps strict raw counts (6 > 5 -> FAIL)
    assert egr.evaluate_s3_playability_notation(
        unmarked_gt12=0,
        impossible_span_gt16=0,
        unclosed_ties=0,
        ledger_verdict="PASS",
        overlap_verdict="PASS",
        span_verdict="PASS",
        spurious_16_32=6,
        total_syms=5818,
        selected_grid=2,
        s3_sp16_pass=0,
        s3_sp16_warn=5,
    ) == "FAIL"


def test_trill_recovery_blocks_single_grace_and_accompaniment_overtone_crosstalk():
    """PR #42 tightening: single leading note (pre_raw=1) or accompaniment 2nd/3rd/4th overtone
    crosstalk (e.g. Eb4 4th harmonic -> Eb6) with <3 fast leading notes must NOT trigger false trill split.
    """
    sr = 22050
    dur = 1.8
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    audio = np.zeros_like(t)

    f_d6 = 440.0 * (2.0 ** ((86 - 69) / 12.0))
    f_eb6 = 440.0 * (2.0 ** ((87 - 69) / 12.0))

    # Synthesize sustained D6 + artificial periodic Eb6 overtone pulses (simulating Eb4 4th harmonic)
    m_d6 = (t >= 0.40) & (t < 1.37)
    audio[m_d6] += 0.25 * np.sin(2.0 * np.pi * f_d6 * (t[m_d6] - 0.40))
    for t_p in (0.48, 0.62, 0.76, 0.90, 1.04, 1.18):
        mp = (t >= t_p) & (t < t_p + 0.06)
        audio[mp] += 0.22 * np.sin(np.pi * (t[mp] - t_p) / 0.06) * np.sin(2.0 * np.pi * f_eb6 * (t[mp] - t_p))

    # Case 1: Only 1 leading Eb6 (186ms gap) before sustained D6 -> must be blocked
    notes_single = [
        {"t_on": 0.214, "t_eval": 0.214, "dur_sec": 0.070, "raw_dur_sec": 0.070, "midi": 87, "vel": 75, "staff": 1, "measure": 27},
        {"t_on": 0.400, "t_eval": 0.400, "dur_sec": 0.967, "raw_dur_sec": 0.967, "midi": 86, "vel": 82, "staff": 1, "measure": 27},
    ]
    spans1, rec1 = s2.recover_audio_guided_trills(notes_single, audio, sr)
    assert len(spans1) == 0 and rec1 == 0, f"Single leading note must NOT split, got {spans1}"

    # Case 2: 2 fast leading notes (IOI=100ms) BUT lower accompaniment Eb4 (63, +24st = Eb6) struck inside window -> blocked
    notes_crosstalk = [
        {"t_on": 0.200, "t_eval": 0.200, "dur_sec": 0.060, "raw_dur_sec": 0.060, "midi": 86, "vel": 75, "staff": 1, "measure": 27},
        {"t_on": 0.300, "t_eval": 0.300, "dur_sec": 0.060, "raw_dur_sec": 0.060, "midi": 87, "vel": 75, "staff": 1, "measure": 27},
        {"t_on": 0.400, "t_eval": 0.400, "dur_sec": 0.967, "raw_dur_sec": 0.967, "midi": 86, "vel": 82, "staff": 1, "measure": 27},
        {"t_on": 0.550, "t_eval": 0.550, "dur_sec": 0.200, "raw_dur_sec": 0.200, "midi": 63, "vel": 78, "staff": 2, "measure": 27},
    ]
    spans2, rec2 = s2.recover_audio_guided_trills(notes_crosstalk, audio, sr)
    assert len(spans2) == 0 and rec2 == 0, f"Overtone crosstalk with <3 fast leading notes must NOT split, got {spans2}"


def test_trill_recovery_blocks_slow_melody_ioi_and_noise_floor_aux():
    """PR #42 tightening: slow leading melody (IOI > 130ms) and noise-floor/imbalanced aux
    (aux_db <= -56 dB or main_db - aux_db > 9 dB) must be rejected in both stuck-note and gap-fill modes.
    """
    sr = 22050
    dur = 1.6
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(123)
    audio = rng.normal(0.0, 0.0002, size=(len(t), 2))

    # Case 1: Slow leading melody D6(0.20) -> C6(0.35, IOI=150ms > 130ms) -> sustained C6(0.55)
    for t0, d0, p in [(0.20, 0.08, 86), (0.35, 0.08, 84), (0.55, 0.56, 84)]:
        sig = _synth_piano_tone(sr, t, t0, d0, p, amp=0.05)
        audio[:, 0] += sig
        audio[:, 1] += sig
    notes_slow = [
        {"t_on": 0.200, "t_eval": 0.200, "dur_sec": 0.080, "raw_dur_sec": 0.080, "midi": 86, "vel": 62, "staff": 1, "measure": 283},
        {"t_on": 0.350, "t_eval": 0.350, "dur_sec": 0.080, "raw_dur_sec": 0.080, "midi": 84, "vel": 60, "staff": 1, "measure": 283},
        {"t_on": 0.550, "t_eval": 0.550, "dur_sec": 0.560, "raw_dur_sec": 0.560, "midi": 84, "vel": 58, "staff": 1, "measure": 283},
    ]
    spans_slow, rec_slow = s2.recover_audio_guided_trills(notes_slow, audio, sr)
    assert len(spans_slow) == 0 and rec_slow == 0, f"Slow melody IOI=150ms must NOT split, got {spans_slow}"

    # Case 2: fill_trill_gap where main C6 is strong (-25 dB) but aux D6 is buried at noise floor (<-60 dB)
    audio_gap = rng.normal(0.0, 0.0001, size=(len(t), 2))
    for t0, d0, p, amp in [(0.20, 0.06, 84, 0.25), (0.27, 0.06, 86, 0.001), (0.34, 0.06, 84, 0.25), (0.48, 0.06, 84, 0.25)]:
        sig = _synth_piano_tone(sr, t, t0, d0, p, amp=amp)
        audio_gap[:, 0] += sig
        audio_gap[:, 1] += sig
    notes_gap = [
        {"t_on": 0.200, "t_eval": 0.200, "dur_sec": 0.060, "raw_dur_sec": 0.060, "midi": 84, "vel": 60, "staff": 1, "measure": 206},
        {"t_on": 0.270, "t_eval": 0.270, "dur_sec": 0.060, "raw_dur_sec": 0.060, "midi": 86, "vel": 35, "staff": 1, "measure": 206},
        {"t_on": 0.340, "t_eval": 0.340, "dur_sec": 0.060, "raw_dur_sec": 0.060, "midi": 84, "vel": 60, "staff": 1, "measure": 206},
        {"t_on": 0.485, "t_eval": 0.485, "dur_sec": 0.060, "raw_dur_sec": 0.060, "midi": 84, "vel": 60, "staff": 1, "measure": 206},
    ]
    spans_gap, rec_gap = s2.recover_audio_guided_trills(notes_gap, audio_gap, sr)
    assert len(spans_gap) == 0 and rec_gap == 0, f"Noise-floor aux gap must NOT be filled, got {spans_gap}"


def test_short_reverb_echo_and_octave_harmonic_ghosts_flagged_while_keeping_real_notes():
    """PR #42 tightening: flag short reverb-tail echo ghosts (MIDI>=72, dur<=42ms, og<=0.5dB) and
    ultra-short 2nd-harmonic octave ghosts (MIDI>=72, dur<=30ms over stronger p-12), while keeping
    genuinely re-struck repeated notes and real octaves.
    """
    notes = [
        # Real Ab5 at 61.804s
        {"t_on": 61.804, "t_eval": 61.804, "midi": 80, "staff": 1, "raw_vel": 74, "raw_dur_sec": 0.240, "f0_db": -34.0, "og_db": 9.5, "measure": 42, "beat": 4.0, "name": "Ab5"},
        # Reverb-tail echo ghost Ab5 at 62.082s (dur=39ms, og=-0.22 dB) -> MUST FLAG
        {"t_on": 62.082, "t_eval": 62.082, "midi": 80, "staff": 1, "raw_vel": 69, "raw_dur_sec": 0.039, "f0_db": -40.5, "og_db": -0.22, "measure": 43, "beat": 1.0, "name": "Ab5"},
        # Real Eb5 at 62.240s + ultra-short 2nd-harmonic octave ghost Eb6 at 62.241s (dur=28ms) -> MUST FLAG Eb6
        {"t_on": 62.240, "t_eval": 62.240, "midi": 75, "staff": 1, "raw_vel": 76, "raw_dur_sec": 0.180, "f0_db": -28.0, "og_db": 11.0, "measure": 43, "beat": 1.5, "name": "Eb5"},
        {"t_on": 62.241, "t_eval": 62.241, "midi": 87, "staff": 1, "raw_vel": 62, "raw_dur_sec": 0.028, "f0_db": -37.3, "og_db": 7.5, "measure": 43, "beat": 1.5, "name": "Eb6"},
        # Genuine re-struck short repeated Ab5 at 64.00s + 64.20s (og=6.0 dB) -> MUST KEEP
        {"t_on": 64.000, "t_eval": 64.000, "midi": 80, "staff": 1, "raw_vel": 74, "raw_dur_sec": 0.120, "f0_db": -34.0, "og_db": 10.0, "measure": 44, "beat": 1.0, "name": "Ab5"},
        {"t_on": 64.200, "t_eval": 64.200, "midi": 80, "staff": 1, "raw_vel": 72, "raw_dur_sec": 0.038, "f0_db": -35.0, "og_db": 6.0, "measure": 44, "beat": 1.5, "name": "Ab5"},
        # Genuine fortissimo climax octave at 66.00s (Eb5 + Eb6, vel=84, f0=-36dB, gap=8dB) -> MUST KEEP
        {"t_on": 66.000, "t_eval": 66.000, "midi": 75, "staff": 1, "raw_vel": 85, "raw_dur_sec": 0.250, "f0_db": -28.0, "og_db": 12.0, "measure": 45, "beat": 1.0, "name": "Eb5"},
        {"t_on": 66.000, "t_eval": 66.000, "midi": 87, "staff": 1, "raw_vel": 84, "raw_dur_sec": 0.029, "f0_db": -36.0, "og_db": 9.0, "measure": 45, "beat": 1.0, "name": "Eb6"},
    ]
    ghosts = s2.audit_isolated_high_pulse_ghosts(notes)
    by_t = {round(g["t_on"], 3): g["reason"] for g in ghosts}
    assert by_t.get(62.082) == "short_high_reverb_echo_ghost", f"Expected echo ghost at 62.082s, got {ghosts}"
    assert by_t.get(62.241) == "short_octave_harmonic_ghost", f"Expected octave ghost at 62.241s, got {ghosts}"
    assert 64.200 not in by_t, f"Genuine re-struck repeated note must NOT be flagged, got {ghosts}"
    assert 66.000 not in by_t, f"Genuine fortissimo climax octave must NOT be flagged, got {ghosts}"
