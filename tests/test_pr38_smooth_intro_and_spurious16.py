"""PR #38 regression tests:
1. Stage 4: suppress_repedal_double_triggers() merges neural re-pedal same-pitch double-triggers
   while preserving genuine rapid repeated-note passages.
2. Stage 4: pop_ballad tighter C5-Eb5 softening ramp (`high_register_ramp_semitones=4`) and
   mid-register melody phrase-spike clamping (`melody_phrase_spike_start_midi=60`).
3. Stage 3: build_voice_atoms() eliminates spurious unbeamed 16th notes in 6/8 & 4/4
   (trailing 16th tie before rest, isolated even-slot 16th before rest, and odd-slot 16th + quarter beaming).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "piano-score-studio" / "scripts"
PROFILES_DIR = Path(__file__).resolve().parents[1] / "skills" / "piano-score-studio" / "profiles"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pedal_and_velocity import (
    clamp_high_register_phrase_spikes,
    closed_loop_velocity_calibration,
    effective_rh_velocity_cap,
    suppress_repedal_double_triggers,
)
from stage3_engrave_study_score import (
    BarSegment,
    ChordEvent,
    build_voice_atoms,
)


def test_suppress_repedal_double_triggers_merges_stutter_and_keeps_trill() -> None:
    rate = 48000
    pedals = [
        {"sample": int(round(9.342 * rate)), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(round(9.389 * rate)), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(round(15.000 * rate)), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(round(15.050 * rate)), "channel": 1, "controller": 64, "value": 127},
    ]
    notes = [
        # Real stutter pair straddling 9.342s UP -> 9.389s DOWN (107ms apart)
        {"st": 9.300, "et": 9.390, "pitch": 74, "staff": 1, "calc_vel": 62},
        {"st": 9.407, "et": 9.650, "pitch": 74, "staff": 1, "calc_vel": 69},
        # Unrelated chord tone at 9.359s (different pitch) must stay untouched
        {"st": 9.359, "et": 9.600, "pitch": 69, "staff": 1, "calc_vel": 72},
        # Genuine rapid repeated-note passage (3 consecutive hits <=100ms apart) must NOT be merged
        {"st": 14.960, "et": 15.030, "pitch": 72, "staff": 1, "calc_vel": 65},
        {"st": 15.040, "et": 15.110, "pitch": 72, "staff": 1, "calc_vel": 66},
        {"st": 15.120, "et": 15.200, "pitch": 72, "staff": 1, "calc_vel": 67},
    ]
    removed = suppress_repedal_double_triggers(notes, pedals, rate=rate)
    assert removed == 1
    d5_notes = [n for n in notes if n["pitch"] == 74]
    assert len(d5_notes) == 1
    assert abs(d5_notes[0]["st"] - 9.300) < 1e-6
    assert d5_notes[0]["et"] >= 9.650
    assert d5_notes[0]["calc_vel"] == 65
    assert d5_notes[0].get("repedal_double_merged") is True
    # Rapid 3-note passage preserved intact
    c5_notes = [n for n in notes if n["pitch"] == 72]
    assert len(c5_notes) == 3


def test_pop_ballad_tighter_c5_eb5_ramp_and_mid_register_phrase_smoothing() -> None:
    prof = json.loads((PROFILES_DIR / "pop_ballad.json").read_text(encoding="utf-8"))
    dyn = prof["dynamics"]
    assert dyn["high_register_start_midi"] == 72
    assert dyn["high_register_ramp_semitones"] == 4
    assert dyn["melody_phrase_spike_start_midi"] == 60
    assert dyn["melody_phrase_spike_limit"] <= 10

    cap_d5 = effective_rh_velocity_cap(
        74, dyn["rh_ceiling_vel"], dyn["high_register_start_midi"], dyn["high_register_vel_cap"],
        ramp_semitones=dyn["high_register_ramp_semitones"],
    )
    cap_eb5 = effective_rh_velocity_cap(
        75, dyn["rh_ceiling_vel"], dyn["high_register_start_midi"], dyn["high_register_vel_cap"],
        ramp_semitones=dyn["high_register_ramp_semitones"],
    )
    # With 4-semitone ramp from 94 -> 72: D5(74)=83, Eb5(75)=78 (markedly softer than 89/86)
    assert cap_d5 <= 84
    assert cap_eb5 <= 79

    # Isolated mid-register F4 (MIDI 65) spike inside a soft ballad phrase gets clamped
    notes = [
        {"st": 9.30, "et": 9.80, "pitch": 74, "staff": 1, "calc_vel": 52},
        {"st": 9.70, "et": 10.05, "pitch": 62, "staff": 1, "calc_vel": 48},
        {"st": 10.09, "et": 10.20, "pitch": 65, "staff": 1, "calc_vel": 76},
        {"st": 10.50, "et": 11.00, "pitch": 69, "staff": 1, "calc_vel": 50},
    ]
    clamped = clamp_high_register_phrase_spikes(
        notes,
        high_register_start_midi=dyn["melody_phrase_spike_start_midi"],
        phrase_spike_limit=dyn["melody_phrase_spike_limit"],
    )
    assert clamped >= 1
    assert notes[2]["calc_vel"] <= 60


def test_closed_loop_calibration_wires_mid_register_phrase_spike_clamp() -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float64) / sr
    # Gentle sine at F4 (349.23 Hz) so orig_db > -55 dB
    sig = 0.05 * np.sin(2.0 * np.pi * 349.23 * t)
    orig_2d = np.column_stack([sig, sig])
    rend_2d = np.column_stack([sig, sig])
    notes = [
        {"st": 0.2, "et": 0.6, "pitch": 62, "staff": 1, "calc_vel": 48},
        {"st": 0.6, "et": 1.0, "pitch": 64, "staff": 1, "calc_vel": 50},
        {"st": 1.0, "et": 1.2, "pitch": 65, "staff": 1, "calc_vel": 78},
        {"st": 1.4, "et": 1.8, "pitch": 67, "staff": 1, "calc_vel": 49},
    ]
    adj, _ = closed_loop_velocity_calibration(
        notes,
        orig_2d,
        sr,
        rend_2d,
        sr,
        rh_cap=94,
        lh_cap=90,
        high_register_start_midi=72,
        high_register_vel_cap=72,
        high_register_ramp_semitones=4,
        high_phrase_spike_limit=10,
        melody_phrase_spike_start_midi=60,
        melody_phrase_spike_limit=10,
    )
    assert adj >= 1
    assert notes[2]["calc_vel"] <= 59


def test_stage3_build_voice_atoms_eliminates_spurious_unbeamed_16ths() -> None:
    # Case 1 (Rule S3-A): M35/M52 pattern in 6/8 (divisions=4, bar_len=12, beat_slots=6):
    # slot=0 dur=5 (quarter~16th) followed by 7 slots of rest -> absorbed into dur=6 dotted quarter
    evs_tail = [ChordEvent(slot=0, dur=5, segs=[BarSegment(bar=35, slot=0, dur=5, pitch=67, hand=1, tie_stop=False, tie_start=False)])]
    atoms_tail = build_voice_atoms(evs_tail, bar_len=12, other=None, divisions=4, beat_slots=6, beam_group_slots=6)
    note_atoms_tail = [a for a in atoms_tail if not a.is_rest]
    assert len(note_atoms_tail) == 1
    assert note_atoms_tail[0].dur == 6
    assert note_atoms_tail[0].type_str == "quarter" and note_atoms_tail[0].dotted is True

    # Case 2 (Rule S3-B): M64 pattern: isolated even-slot 16th at slot=6 followed by rest -> eighth (dur=2)
    evs_lone = [ChordEvent(slot=6, dur=1, segs=[BarSegment(bar=64, slot=6, dur=1, pitch=65, hand=1, tie_stop=False, tie_start=False)])]
    atoms_lone = build_voice_atoms(evs_lone, bar_len=12, other=None, divisions=4, beat_slots=6, beam_group_slots=6)
    note_atoms_lone = [a for a in atoms_lone if not a.is_rest]
    assert len(note_atoms_lone) == 1
    assert note_atoms_lone[0].dur == 2
    assert note_atoms_lone[0].type_str == "eighth"

    # Case 3 (Rule S3-C): M6/M8/M14/M32 pattern: 16th-rest(0) + 16th(1) + quarter(2..6) in 6/8
    evs_arp = [
        ChordEvent(slot=1, dur=1, segs=[BarSegment(bar=6, slot=1, dur=1, pitch=50, hand=2, tie_stop=False, tie_start=False)]),
        ChordEvent(slot=2, dur=4, segs=[BarSegment(bar=6, slot=2, dur=4, pitch=58, hand=2, tie_stop=False, tie_start=False)]),
    ]
    atoms_arp = build_voice_atoms(evs_arp, bar_len=12, other=None, divisions=4, beat_slots=6, beam_group_slots=6)
    note_atoms_arp = [a for a in atoms_arp if not a.is_rest]
    assert [a.dur for a in note_atoms_arp] == [1, 2, 2]
    assert note_atoms_arp[0].beam1 == "begin"
    assert note_atoms_arp[1].beam1 == "continue"
    assert note_atoms_arp[2].beam1 == "end"
    # Verify balanced internal tie on the split quarter (pitch=58)
    assert note_atoms_arp[1].pitches[0][2] is True   # tie_start
    assert note_atoms_arp[2].pitches[0][1] is True   # tie_stop

    # Case 4 (Rule S3-C on single sustained dur=5 starting at odd slot=1: M38/M61/M66 pattern)
    evs_sus = [ChordEvent(slot=1, dur=5, segs=[BarSegment(bar=38, slot=1, dur=5, pitch=62, hand=2, tie_stop=False, tie_start=False)])]
    atoms_sus = build_voice_atoms(evs_sus, bar_len=12, other=None, divisions=4, beat_slots=6, beam_group_slots=6)
    note_atoms_sus = [a for a in atoms_sus if not a.is_rest]
    assert [a.dur for a in note_atoms_sus] == [1, 2, 2]
    assert note_atoms_sus[0].beam1 == "begin"
    assert note_atoms_sus[0].pitches[0][2] is True
    assert note_atoms_sus[1].pitches[0][1] is True and note_atoms_sus[1].pitches[0][2] is True
    assert note_atoms_sus[2].pitches[0][1] is True and note_atoms_sus[2].pitches[0][2] is False
