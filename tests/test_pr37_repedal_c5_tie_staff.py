"""PR #37 regression tests:
1. Stage 3 tie-locked cross-staff invariant (prevents plan_cross_staff_dp from splitting ties across staffs).
2. Stage 4 syncopated re-pedal sustain catch guard (prevents Transkun CC64 gaps from choking downbeat notes).
3. Stage 4 pop_ballad C5 (MIDI 72) upper-register softening start & spike protection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pedal_and_velocity import (
    clamp_high_register_phrase_spikes,
    effective_rh_velocity_cap,
    stabilize_repedal_sustain_catch,
)
from stage3_engrave_study_score import (
    RenderedAtom,
    enforce_tie_locked_cross_staff,
)


def test_pr37_enforce_tie_locked_cross_staff_prevents_mid_tie_staff_switch() -> None:
    """Bar 59 LH voice 5 G4 tie_start on staff 2 -> Bar 60 tie_stop moved to staff 1 must lock back to staff 2."""
    # RenderedAtom.pitches schema from build_voice_atoms: (midi, tie_stop, tie_start, arpeggiate)
    # Bar 59: staff 2 voice 5 starts a tie on G4 (MIDI 67)
    a59 = RenderedAtom(slot=12, dur=4, type_str="quarter", dotted=False, is_rest=False, print_object=True, pitches=[(67, False, True, False)])
    # Bar 60: staff 2 voice 5 continues tie on G4, plus a following untied note
    a60_tie = RenderedAtom(slot=0, dur=4, type_str="quarter", dotted=False, is_rest=False, print_object=True, pitches=[(67, True, False, False)])
    a60_next = RenderedAtom(slot=4, dur=4, type_str="quarter", dotted=False, is_rest=False, print_object=True, pitches=[(69, False, False, False)])

    bar_atoms_cache = {
        (59, 1): ([], []),
        (59, 2): ([a59], []),
        (60, 1): ([], []),
        (60, 2): ([a60_tie, a60_next], []),
    }
    # Simulate plan_cross_staff_dp moving Bar 60's atoms to staff 1
    bar_display_staff = {
        (59, 5, 0): 2,
        (60, 5, 0): 1,  # would break (staff, pitch) tie matching!
        (60, 5, 1): 1,  # untied note may remain on staff 1
    }

    locked = enforce_tie_locked_cross_staff(bar_atoms_cache, bar_display_staff, start_bar=59, max_bar=60)
    assert locked == 1
    assert bar_display_staff[(59, 5, 0)] == 2
    assert bar_display_staff[(60, 5, 0)] == 2
    assert bar_display_staff[(60, 5, 1)] == 1


def test_pr37_stabilize_repedal_sustain_catch_rescues_starved_downbeat_notes() -> None:
    """Short downbeat notes inside a 160ms CC64 re-pedal gap must be caught and gap tightened."""
    rate = 48000
    notes = [
        # Bar downbeat at 9.30s..9.34s (40ms) and 9.41s..9.51s (100ms) inside 9.34..9.51s gap
        {"st": 9.30, "et": 9.34, "pitch": 74, "staff": 1, "calc_vel": 62},
        {"st": 9.36, "et": 9.53, "pitch": 46, "staff": 2, "calc_vel": 44},
        # Same-pitch re-attack guard: D5 strikes again at 9.42s -> first D5 must NOT overlap 9.42s
        {"st": 9.42, "et": 9.46, "pitch": 74, "staff": 1, "calc_vel": 69},
        # Intentional long dry gap (> 0.35s) at 20.0..21.0s must NOT be touched
        {"st": 20.10, "et": 20.15, "pitch": 60, "staff": 1, "calc_vel": 55},
    ]
    real_pedals = [
        {"sample": int(1.00 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(9.34 * rate), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(9.51 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(20.00 * rate), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(21.00 * rate), "channel": 1, "controller": 64, "value": 127},
    ]

    ext, trimmed = stabilize_repedal_sustain_catch(notes, real_pedals, rate=rate)
    assert trimmed == 1
    assert ext >= 1
    # Re-pedal DOWN tightened from 9.51s to max(9.34+0.045, 9.36+0.030) = 9.39s
    new_down_t = real_pedals[2]["sample"] / float(rate)
    assert abs(new_down_t - 9.39) < 0.005
    # First D5 extended safely up to next same-pitch onset - 15ms (9.405s), catching 9.39s DOWN!
    assert notes[0]["et"] > new_down_t and notes[0]["et"] <= 9.42 - 0.014
    # Intentional 1.0s dry passage at 20.0..21.0s completely untouched
    assert abs(real_pedals[4]["sample"] / float(rate) - 21.00) < 1e-4
    assert abs(notes[3]["et"] - 20.15) < 1e-6


def test_pr37_pop_ballad_softening_covers_c5_to_eb5_register() -> None:
    """pop_ballad must begin upper-register protection at C5 (MIDI 72) and cap spikes on C5-Eb5."""
    prof = json.loads((ROOT / "skills" / "piano-score-studio" / "profiles" / "pop_ballad.json").read_text(encoding="utf-8"))
    dyn = prof["dynamics"]
    assert dyn["high_register_start_midi"] == 72
    assert dyn["high_register_vel_cap"] <= 74
    assert dyn["high_phrase_spike_limit"] <= 10

    # D5 (74) and Eb5 (75) must now be strictly below base rh_ceiling_vel (94)
    cap_d5 = effective_rh_velocity_cap(74, dyn["rh_ceiling_vel"], dyn["high_register_start_midi"], dyn["high_register_vel_cap"])
    cap_eb5 = effective_rh_velocity_cap(75, dyn["rh_ceiling_vel"], dyn["high_register_start_midi"], dyn["high_register_vel_cap"])
    assert cap_d5 < dyn["rh_ceiling_vel"]
    assert cap_eb5 < cap_d5

    # Isolated C5 (72) velocity spike in a quiet mp phrase must be clamped
    phrase = [
        {"st": 1.0, "pitch": 67, "staff": 1, "calc_vel": 55},
        {"st": 1.3, "pitch": 69, "staff": 1, "calc_vel": 58},
        {"st": 1.6, "pitch": 72, "staff": 1, "calc_vel": 85},  # harsh C5 jab
        {"st": 1.9, "pitch": 69, "staff": 1, "calc_vel": 56},
    ]
    clamped = clamp_high_register_phrase_spikes(
        phrase,
        high_register_start_midi=dyn["high_register_start_midi"],
        phrase_spike_limit=dyn["high_phrase_spike_limit"],
    )
    assert clamped == 1
    assert phrase[2]["calc_vel"] <= 68
