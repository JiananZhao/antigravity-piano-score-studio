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
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} PR #42 TESTS PASSED!")
