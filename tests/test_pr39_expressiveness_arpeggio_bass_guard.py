"""PR #39 regression tests: bass register guard, arpeggio micro-expression, phrase breathing, and user macro knobs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pedal_and_velocity import (
    apply_phrase_expression_and_contrast,
    build_performance_notes_from_raw_midi,
    clamp_bass_register_phrase_spikes,
    effective_lh_velocity_cap,
    resolve_expressiveness_controls,
    shape_arpeggio_clusters,
)


def test_resolve_expressiveness_controls_baseline_and_knobs():
    prof = json.loads((ROOT / "skills" / "piano-score-studio" / "profiles" / "pop_ballad.json").read_text(encoding="utf-8"))
    dyn = prof["dynamics"]

    base = resolve_expressiveness_controls(dyn)
    assert base["rh_ceiling_vel"] == dyn["rh_ceiling_vel"]
    assert base["lh_ceiling_vel"] == dyn["lh_ceiling_vel"]
    assert base["high_register_vel_cap"] == dyn["high_register_vel_cap"]
    assert base["bass_register_end_midi"] == 52
    assert base["bass_register_vel_cap"] == 78
    assert base["bass_phrase_spike_limit"] == 10
    assert base["dynamic_gamma"] == 1.0
    assert base["reverb_wet_scale"] == 1.0

    # Positive softness + bass warmth + pedal clarity + dynamic contrast
    warm = resolve_expressiveness_controls(
        dyn,
        touch_softness=0.8,
        dynamic_contrast=0.6,
        bass_warmth=1.0,
        pedal_clarity=0.5,
    )
    assert warm["rh_ceiling_vel"] < base["rh_ceiling_vel"]
    assert warm["high_register_vel_cap"] < base["high_register_vel_cap"]
    assert warm["bass_register_vel_cap"] < base["bass_register_vel_cap"]
    assert warm["bass_phrase_spike_limit"] < base["bass_phrase_spike_limit"]
    assert warm["dynamic_gamma"] > 1.0
    assert warm["phrase_arch_strength"] > base["phrase_arch_strength"]
    assert warm["repedal_min_clear_sec"] > base["repedal_min_clear_sec"]
    assert warm["reverb_wet_scale"] < 1.0

    # Clamping out-of-range inputs
    clamped = resolve_expressiveness_controls(dyn, touch_softness=5.0, bass_warmth=-5.0)
    assert clamped["knobs"]["touch_softness"] == 1.0
    assert clamped["knobs"]["bass_warmth"] == -1.0


def test_bass_register_velocity_cap_and_phrase_spike_guard():
    # Smooth pitch-dependent LH bass cap: E3 (52) -> 90, C3 (48) -> 82, Bb2 (46) -> 78, C2 (36) -> 78
    assert effective_lh_velocity_cap(55, lh_cap=90, bass_register_end_midi=52, bass_register_vel_cap=78, ramp_semitones=6) == 90
    assert effective_lh_velocity_cap(52, lh_cap=90, bass_register_end_midi=52, bass_register_vel_cap=78, ramp_semitones=6) == 90
    assert effective_lh_velocity_cap(49, lh_cap=90, bass_register_end_midi=52, bass_register_vel_cap=78, ramp_semitones=6) == 84
    assert effective_lh_velocity_cap(46, lh_cap=90, bass_register_end_midi=52, bass_register_vel_cap=78, ramp_semitones=6) == 78
    assert effective_lh_velocity_cap(36, lh_cap=90, bass_register_end_midi=52, bass_register_vel_cap=78, ramp_semitones=6) == 78

    # Raw MIDI build enforces bass cap on deep bass notes while keeping mid-LH untouched
    raw = [
        (0.0, 0.8, 38, 96),  # D2 heavy hit -> capped at 78
        (0.5, 1.0, 55, 88),  # G3 mid LH -> stays 88
    ]
    perf, _ = build_performance_notes_from_raw_midi(
        raw,
        xml_notes=[],
        lh_cap=90,
        bass_register_end_midi=52,
        bass_register_vel_cap=78,
        bass_register_ramp_semitones=6,
    )
    assert perf[0]["calc_vel"] == 78
    assert perf[1]["calc_vel"] == 88

    # Isolated bass spike relative to local bass phrase median (58) -> clamped to 58 + 10 = 68
    notes = [
        {"st": 1.0, "et": 1.5, "pitch": 41, "staff": 2, "calc_vel": 56},
        {"st": 1.5, "et": 2.0, "pitch": 45, "staff": 2, "calc_vel": 58},
        {"st": 2.0, "et": 2.8, "pitch": 38, "staff": 2, "calc_vel": 84},  # isolated heavy bass boom
        {"st": 2.6, "et": 3.1, "pitch": 43, "staff": 2, "calc_vel": 60},
        {"st": 3.2, "et": 3.7, "pitch": 41, "staff": 2, "calc_vel": 58},
    ]
    clamped = clamp_bass_register_phrase_spikes(notes, bass_register_end_midi=52, phrase_spike_limit=10)
    assert clamped == 1
    assert notes[2]["calc_vel"] == 68
    assert notes[2].get("bass_spike_clamped") is True


def test_shape_arpeggio_clusters_microtiming_and_velocity_arc():
    # Unevenly jittered 4-note ascending rolled chord (0.000, 0.018, 0.100, 0.140) with protruding inner note (vel=82)
    notes = [
        {"st": 1.000, "et": 1.600, "pitch": 48, "staff": 2, "calc_vel": 66},
        {"st": 1.018, "et": 1.600, "pitch": 55, "staff": 2, "calc_vel": 82},  # jittered early + too loud
        {"st": 1.100, "et": 1.600, "pitch": 60, "staff": 1, "calc_vel": 78},  # jittered late + too loud
        {"st": 1.140, "et": 1.800, "pitch": 64, "staff": 1, "calc_vel": 70},  # top melody buried
        # Separate simultaneous chord (dt=0.004 < min_dt_sec) should NOT be treated as an arpeggio
        {"st": 3.000, "et": 3.500, "pitch": 60, "staff": 1, "calc_vel": 72},
        {"st": 3.004, "et": 3.500, "pitch": 64, "staff": 1, "calc_vel": 72},
        {"st": 3.008, "et": 3.500, "pitch": 67, "staff": 1, "calc_vel": 72},
    ]
    c_cnt, n_cnt = shape_arpeggio_clusters(notes, rh_cap=94, lh_cap=90)
    assert c_cnt == 1
    assert n_cnt == 4
    # First and last anchors preserved exactly
    assert abs(notes[0]["st"] - 1.000) < 1e-6
    assert abs(notes[3]["st"] - 1.140) < 1e-6
    # Internal timing smoothed out of the 18ms/82ms/40ms stutter
    dt1 = notes[1]["st"] - notes[0]["st"]
    dt2 = notes[2]["st"] - notes[1]["st"]
    dt3 = notes[3]["st"] - notes[2]["st"]
    assert 0.025 < dt1 < 0.065
    assert 0.025 < dt2 < 0.065
    assert 0.025 < dt3 < 0.065
    # Inner protruding notes softened and top melody emerges above them
    assert notes[1]["calc_vel"] < 76
    assert notes[2]["calc_vel"] < 75
    assert notes[3]["calc_vel"] > max(notes[1]["calc_vel"], notes[2]["calc_vel"])
    # Simultaneous block chord untouched
    assert not notes[4].get("arpeggio_shaped")


def test_apply_phrase_expression_and_cli_flags():
    notes = [
        {"st": 0.0, "et": 0.4, "pitch": 64, "staff": 1, "calc_vel": 64},
        {"st": 0.4, "et": 0.8, "pitch": 67, "staff": 1, "calc_vel": 64},
        {"st": 0.8, "et": 1.2, "pitch": 69, "staff": 1, "calc_vel": 64},
        {"st": 1.2, "et": 1.6, "pitch": 67, "staff": 1, "calc_vel": 64},
        {"st": 1.6, "et": 2.0, "pitch": 64, "staff": 1, "calc_vel": 64},
    ]
    # Neutral controls -> exact no-op
    assert apply_phrase_expression_and_contrast(notes, dynamic_gamma=1.0, phrase_arch_strength=0.0, touch_softness=0.0) == 0

    # Phrase arch blooms mid-phrase slightly above entry/exit
    adj = apply_phrase_expression_and_contrast(notes, dynamic_gamma=1.0, phrase_arch_strength=0.10, touch_softness=0.0)
    assert adj > 0
    assert notes[2]["calc_vel"] > notes[0]["calc_vel"]
    assert notes[2]["calc_vel"] > notes[4]["calc_vel"]

    # Verify piano_studio.py exposes all 4 macro knobs + --rerender-stage4 in --help
    help_out = subprocess.check_output([sys.executable, str(ROOT / "piano_studio.py"), "--help"], text=True)
    for flag in ("--touch-softness", "--dynamic-contrast", "--bass-warmth", "--pedal-clarity", "--rerender-stage4"):
        assert flag in help_out, f"Missing CLI flag {flag} in piano_studio.py"
