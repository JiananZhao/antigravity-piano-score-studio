"""Regression tests for PR #36:
1. Cross-bar tie voice alignment & strict per-voice invariant (unclosed_ties == 0).
2. Profile-configurable upper-register velocity softening & melodic phrase spike guard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "piano-score-studio" / "scripts"
PROFILES_DIR = REPO_ROOT / "skills" / "piano-score-studio" / "profiles"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pedal_and_velocity import (
    build_performance_notes_from_raw_midi,
    clamp_high_register_phrase_spikes,
    closed_loop_velocity_calibration,
    effective_rh_velocity_cap,
)
from stage3_engrave_study_score import (
    BarSegment,
    ChordEvent,
    reconcile_cross_bar_ties,
)


def _seg(
    bar: int,
    slot: int,
    dur: int,
    pitch: int,
    hand: int = 1,
    tie_stop: bool = False,
    tie_start: bool = False,
) -> BarSegment:
    return BarSegment(
        bar=bar,
        slot=slot,
        dur=dur,
        pitch=pitch,
        hand=hand,
        tie_stop=tie_stop,
        tie_start=tie_start,
    )


def _count_unclosed_ties(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    start_bar: int,
    max_bar: int,
) -> int:
    unclosed = 0
    for staff in (1, 2):
        active: dict[tuple[int, int], int] = {}
        for b in range(start_bar, max_bar + 1):
            v1, v2 = bar_voices.get((b, staff), ([], None))
            for v_idx, evs in ((0, v1), (1, v2 or [])):
                for ev in evs:
                    for seg in ev.segs:
                        key = (v_idx, seg.pitch)
                        if seg.tie_stop:
                            if active.get(key, 0) > 0:
                                active[key] -= 1
                            else:
                                unclosed += 1
                        if seg.tie_start:
                            active[key] = active.get(key, 0) + 1
        unclosed += sum(active.values())
    return unclosed


def test_cross_bar_tie_aligns_bar69_v1_to_bar70_v2() -> None:
    """Reproduces the 6/8 Northville Bar 69 (v1) -> Bar 70 (v2) F4 cross-voice tie.

    Moving Bar 69's F4 into v2 preserves the musical tie while eliminating the
    cross-voice unclosed tie.
    """
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]] = {
        (69, 1): (
            [
                ChordEvent(slot=0, dur=6, segs=[_seg(69, 0, 6, 69)]),
                ChordEvent(
                    slot=6,
                    dur=6,
                    segs=[
                        _seg(69, 6, 6, 65, tie_start=True),
                        _seg(69, 6, 6, 70),
                    ],
                ),
            ],
            None,
        ),
        (70, 1): (
            [
                ChordEvent(slot=0, dur=3, segs=[_seg(70, 0, 3, 69)]),
                ChordEvent(slot=3, dur=3, segs=[_seg(70, 3, 3, 70)]),
                ChordEvent(slot=6, dur=6, segs=[_seg(70, 6, 6, 72)]),
            ],
            [
                ChordEvent(slot=0, dur=6, segs=[_seg(70, 0, 6, 65, tie_stop=True)]),
            ],
        ),
    }

    reconcile_cross_bar_ties(bar_voices, start_bar=69, max_bar=70, bar_slots=12, pickup_start=0)

    assert _count_unclosed_ties(bar_voices, 69, 70) == 0
    b69_v1, b69_v2 = bar_voices[(69, 1)]
    b70_v1, b70_v2 = bar_voices[(70, 1)]
    assert b69_v2 is not None
    assert any(seg.pitch == 65 and seg.tie_start for ev in b69_v2 for seg in ev.segs)
    assert all(seg.pitch != 65 for ev in b69_v1 for seg in ev.segs)
    assert b70_v2 is not None
    assert any(seg.pitch == 65 and seg.tie_stop for ev in b70_v2 for seg in ev.segs)


def test_cross_bar_tie_aligns_bar_b_stop_into_prev_voice_when_free() -> None:
    """When bar b's tie_stop can move cleanly into bar b-1's voice, prefer moving it."""
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]] = {
        (1, 1): (
            [ChordEvent(slot=0, dur=12, segs=[_seg(1, 0, 12, 64, tie_start=True)])],
            None,
        ),
        (2, 1): (
            [ChordEvent(slot=6, dur=6, segs=[_seg(2, 6, 6, 67)])],
            [ChordEvent(slot=0, dur=6, segs=[_seg(2, 0, 6, 64, tie_stop=True)])],
        ),
    }

    reconcile_cross_bar_ties(bar_voices, start_bar=1, max_bar=2, bar_slots=12, pickup_start=0)

    assert _count_unclosed_ties(bar_voices, 1, 2) == 0
    b2_v1, b2_v2 = bar_voices[(2, 1)]
    assert any(ev.slot == 0 and any(s.pitch == 64 and s.tie_stop for s in ev.segs) for ev in b2_v1)
    assert b2_v2 is None


def test_unalignable_cross_voice_tie_dropped_cleanly_zero_unclosed() -> None:
    """If both voices are occupied with conflicting rhythms, drop the cross-voice tie cleanly."""
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]] = {
        (1, 1): (
            [
                ChordEvent(slot=0, dur=6, segs=[_seg(1, 0, 6, 69)]),
                ChordEvent(slot=6, dur=6, segs=[_seg(1, 6, 6, 65, tie_start=True)]),
            ],
            [
                ChordEvent(slot=6, dur=3, segs=[_seg(1, 6, 3, 62)]),
                ChordEvent(slot=9, dur=3, segs=[_seg(1, 9, 3, 60)]),
            ],
        ),
        (2, 1): (
            [
                ChordEvent(slot=0, dur=3, segs=[_seg(2, 0, 3, 69)]),
                ChordEvent(slot=3, dur=3, segs=[_seg(2, 3, 3, 70)]),
            ],
            [
                ChordEvent(slot=0, dur=6, segs=[_seg(2, 0, 6, 65, tie_stop=True)]),
            ],
        ),
    }

    reconcile_cross_bar_ties(bar_voices, start_bar=1, max_bar=2, bar_slots=12, pickup_start=0)

    assert _count_unclosed_ties(bar_voices, 1, 2) == 0
    b1_v1, _ = bar_voices[(1, 1)]
    assert all(not seg.tie_start for ev in b1_v1 for seg in ev.segs)


def test_all_four_profiles_have_high_register_dynamics_fields() -> None:
    required = {
        "rh_ceiling_vel",
        "high_register_start_midi",
        "high_register_vel_cap",
        "high_register_max_rise_vel",
        "high_phrase_spike_limit",
    }
    for name in ("pop_ballad", "classical_romantic", "baroque_polyphonic", "jazz_groove"):
        data = json.loads((PROFILES_DIR / f"{name}.json").read_text(encoding="utf-8"))
        dyn = data["dynamics"]
        assert required.issubset(dyn.keys()), f"{name} missing dynamics keys"
        assert dyn["high_register_vel_cap"] <= dyn["rh_ceiling_vel"]
        assert 72 <= dyn["high_register_start_midi"] <= 88


def test_effective_rh_velocity_cap_smooth_ramp_and_backward_compat() -> None:
    assert effective_rh_velocity_cap(84, rh_cap=94) == 94

    assert effective_rh_velocity_cap(72, 94, 76, 76) == 94
    assert effective_rh_velocity_cap(76, 94, 76, 76) == 94
    assert effective_rh_velocity_cap(80, 94, 76, 76) == 85
    assert effective_rh_velocity_cap(84, 94, 76, 76) == 76
    assert effective_rh_velocity_cap(92, 94, 76, 76) == 76


def test_build_performance_notes_respects_high_register_cap() -> None:
    raw_events = [
        (0.5, 1.0, 67, 92),  # G4 (mid) -> stays 92
        (1.0, 1.5, 84, 92),  # C6 (high) -> capped at 76 under pop_ballad
        (1.5, 2.0, 48, 88),  # C3 (LH) -> unaffected by RH high cap
    ]
    notes, _ = build_performance_notes_from_raw_midi(
        raw_events,
        xml_notes=[],
        rh_cap=94,
        lh_cap=90,
        high_register_start_midi=76,
        high_register_vel_cap=76,
    )
    by_pitch = {n["pitch"]: n["calc_vel"] for n in notes}
    assert by_pitch[67] == 92
    assert by_pitch[84] == 76
    assert by_pitch[48] == 88


def test_clamp_high_register_phrase_spikes_tames_quiet_passage_jab() -> None:
    """Reproduces Northville 00:37.15 A5 (vel=82) jumping out of a quiet 46-54 passage."""
    notes = [
        {"st": 36.0, "et": 36.4, "pitch": 70, "staff": 1, "calc_vel": 48},
        {"st": 36.4, "et": 36.8, "pitch": 72, "staff": 1, "calc_vel": 52},
        {"st": 36.8, "et": 37.1, "pitch": 74, "staff": 1, "calc_vel": 50},
        {"st": 37.15, "et": 37.6, "pitch": 81, "staff": 1, "calc_vel": 82},
        {"st": 37.7, "et": 38.1, "pitch": 74, "staff": 1, "calc_vel": 54},
    ]
    clamped = clamp_high_register_phrase_spikes(
        notes,
        high_register_start_midi=76,
        phrase_spike_limit=12,
    )
    assert clamped == 1
    assert notes[3]["calc_vel"] == 63
    assert notes[3]["phrase_spike_clamped"] is True


def test_closed_loop_velocity_calibration_enforces_high_cap_and_rise_limit() -> None:
    """Synthetic loud-orig vs quiet-rend C6 note must respect high_register_max_rise_vel & cap."""
    sr = 22050
    t = np.arange(int(sr * 2.5), dtype=np.float64) / sr
    f_g4 = 440.0 * (2.0 ** ((67 - 69) / 12.0))
    f_c6 = 440.0 * (2.0 ** ((84 - 69) / 12.0))
    env_ref = np.where((t >= 0.20) & (t <= 1.00), 1.0, 0.0)
    env_hi = np.where((t >= 1.40) & (t <= 1.90), 1.0, 0.0)
    orig_sig = 0.25 * env_ref * np.sin(2 * np.pi * f_g4 * t) + 0.30 * env_hi * np.sin(2 * np.pi * f_c6 * t)
    rend_sig = 0.25 * env_ref * np.sin(2 * np.pi * f_g4 * t) + 0.04 * env_hi * np.sin(2 * np.pi * f_c6 * t)
    orig = np.column_stack([orig_sig, orig_sig])
    rend = np.column_stack([rend_sig, rend_sig])

    notes = [
        {"st": 0.20, "et": 1.00, "pitch": 67, "staff": 1, "calc_vel": 70},
        {"st": 1.40, "et": 1.90, "pitch": 84, "staff": 1, "calc_vel": 70},
    ]
    adj, _ = closed_loop_velocity_calibration(
        notes,
        orig,
        sr,
        rend,
        sr,
        rh_cap=94,
        lh_cap=90,
        high_register_start_midi=76,
        high_register_vel_cap=76,
        high_register_max_rise_vel=5,
        high_phrase_spike_limit=12,
    )
    assert adj >= 1
    assert 70 < notes[1]["calc_vel"] <= 75
