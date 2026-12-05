"""PR #41 regression tests: top-voice voicing floor, anti-starve pedal-gap bridge,
stereo power harmonic evidence, isolated high-pulse ghost detection, unity-padded
peak limiter edge behavior, and bar_repair_loop cross-voice span guard.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from audio_match import apply_peak_limiter
from bar_repair_loop import propose_bar_repairs
from pedal_and_velocity import (
    bridge_short_strong_notes_across_pedal_gaps,
    enforce_top_voice_voicing_floor,
)
from stage2_pitch_audit import (
    audit_isolated_high_pulse_ghosts,
    harmonic_evidence,
)


def test_enforce_top_voice_voicing_floor_fixes_climax_inversion() -> None:
    # Reproduces 1:38.69 climax inversion: inner F5=87, F4=83, top F6 crushed to 54
    notes = [
        {"st": 98.690, "et": 98.850, "pitch": 65, "staff": 1, "calc_vel": 83},  # F4
        {"st": 98.692, "et": 98.850, "pitch": 77, "staff": 1, "calc_vel": 87},  # F5
        {"st": 98.695, "et": 98.850, "pitch": 89, "staff": 1, "calc_vel": 54},  # F6 (top)
        # Quiet inner chord (< 45 trigger) should remain untouched
        {"st": 102.000, "et": 102.200, "pitch": 64, "staff": 1, "calc_vel": 38},
        {"st": 102.005, "et": 102.200, "pitch": 72, "staff": 1, "calc_vel": 34},
    ]
    adj = enforce_top_voice_voicing_floor(
        notes,
        rh_cap=98,
        lh_cap=90,
        high_register_start_midi=82,
        high_register_vel_cap=94,
    )
    assert adj == 1
    assert notes[2]["calc_vel"] >= 91, f"Top F6 should lead inner F5=87 by +4, got {notes[2]['calc_vel']}"
    assert notes[2]["calc_vel"] <= 94
    assert notes[4]["calc_vel"] == 34  # quiet chord untouched


def test_bridge_short_strong_notes_across_pedal_gaps() -> None:
    rate = 48000
    # Pedal lifts at 1.000s and re-presses at 1.080s (80ms gap), then lifts at 3.000s
    controllers = [
        {"sample": int(0.0 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(1.000 * rate), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(1.080 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(3.000 * rate), "channel": 1, "controller": 64, "value": 0},
    ]
    notes = [
        # 1. Short strong note (50ms) releasing right inside pedal-up gap -> MUST bridge to catch pedal @ 1.080 + 0.025 = 1.105s
        {"st": 0.980, "et": 1.030, "pitch": 60, "staff": 1, "calc_vel": 78},
        # 2. Short strong note already safely covered by pedal (releases at 2.050s while pedal stays down until 3.000s) -> untouched
        {"st": 2.000, "et": 2.050, "pitch": 64, "staff": 1, "calc_vel": 80},
        # 3. Rapid repeated same-pitch staccato (next onset 80ms later) -> MUST NOT bridge
        {"st": 4.000, "et": 4.045, "pitch": 67, "staff": 1, "calc_vel": 76},
        {"st": 4.080, "et": 4.180, "pitch": 67, "staff": 1, "calc_vel": 76},
    ]
    bridged = bridge_short_strong_notes_across_pedal_gaps(notes, controllers, rate=rate)
    assert bridged == 1
    assert notes[0]["et"] >= 1.085, f"Expected note 0 to bridge into pedal catch, got et={notes[0]['et']}"
    assert abs(notes[1]["et"] - 2.050) < 1e-6
    assert abs(notes[2]["et"] - 4.045) < 1e-6


def test_harmonic_evidence_stereo_power_immune_to_phase_cancellation() -> None:
    sr = 48000
    dur = 1.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    # Tone starts at t=0.50s (A4 = 440 Hz, MIDI 69) with exact 180-degree stereo anti-phase (L = -R)
    tone = np.zeros(n, dtype=np.float64)
    mask = t >= 0.50
    tone[mask] = 0.5 * np.sin(2.0 * np.pi * 440.0 * (t[mask] - 0.50))
    stereo_antiphase = np.stack([tone, -tone], axis=1)

    # Mono sum would be identically zero; stereo power spectrum MUST detect strong onset & f0
    ev_stereo = harmonic_evidence(stereo_antiphase, sr, 0.50, 69)
    assert ev_stereo["f0_db"] > -20.0, f"Stereo power failed on anti-phase signal: {ev_stereo}"
    assert ev_stereo["og_db"] > 20.0, f"Stereo onset gain collapsed on anti-phase signal: {ev_stereo}"


def test_audit_isolated_high_pulse_ghosts_catches_fake_f6_and_keeps_real_leaps() -> None:
    notes = [
        # 1:28.72 real melody G5 + hallucinated F6 (34ms, og=-0.4, 23 dB below G5)
        {"measure": 62, "beat": 1.0, "t_on": 88.719, "midi": 79, "name": "G5", "raw_dur_sec": 0.16, "f0_db": 10.5, "og_db": 30.5},
        {"measure": 62, "beat": 1.0, "t_on": 88.719, "midi": 89, "name": "F6", "raw_dur_sec": 0.034, "f0_db": -12.6, "og_db": -0.4},
        # 4:59.57 hallucinated short D6 (50ms, og=+3.4)
        {"measure": 214, "beat": 2.0, "t_on": 299.57, "midi": 86, "name": "D6", "raw_dur_sec": 0.050, "f0_db": -6.3, "og_db": 3.4},
        # 2:18.24 hallucinated long Bb5 (443ms, negative og=-4.0, buried below simultaneous Bb6)
        {"measure": 98, "beat": 1.0, "t_on": 138.24, "midi": 94, "name": "Bb6", "raw_dur_sec": 0.45, "f0_db": 10.0, "og_db": 28.0},
        {"measure": 98, "beat": 1.0, "t_on": 138.24, "midi": 82, "name": "Bb5", "raw_dur_sec": 0.443, "f0_db": -13.5, "og_db": -4.0},
        # Genuine short high-register leaps (strong acoustic onset -> MUST BE KEPT)
        {"measure": 80, "beat": 1.0, "t_on": 113.37, "midi": 89, "name": "F6", "raw_dur_sec": 0.045, "f0_db": 8.0, "og_db": 20.0},
        {"measure": 150, "beat": 1.0, "t_on": 215.98, "midi": 93, "name": "A6", "raw_dur_sec": 0.040, "f0_db": 12.0, "og_db": 60.0},
    ]
    ghosts = audit_isolated_high_pulse_ghosts(notes)
    caught = {(g["weaker_midi"], g["t_on"]) for g in ghosts}
    assert (89, 88.719) in caught, "Missed 1:28.72 fake F6"
    assert (86, 299.57) in caught, "Missed 4:59.57 fake D6"
    assert (82, 138.24) in caught, "Missed 2:18.24 fake Bb5"
    assert (89, 113.37) not in caught, "False-positive deleted real F6 leap"
    assert (93, 215.98) not in caught, "False-positive deleted real A6 leap"


def test_apply_peak_limiter_no_edge_zero_pad_artifact() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Quiet -12 dBFS sine wave well below -1.0 dBFS ceiling
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([sig, sig], axis=1)
    out, max_gr_db, act_pct, top_evs = apply_peak_limiter(
        stereo, sr, ceiling_db=-1.0, attack_ms=5.0, release_ms=80.0, return_details=True
    )
    assert out.shape == stereo.shape
    assert max_gr_db < 0.01, f"Expected 0 dB GR on quiet signal, got {max_gr_db:.3f} dB (top={top_evs})"
    assert act_pct == 0.0


def test_bar_repair_loop_rejects_impossible_cross_voice_span() -> None:
    # Measure 216 scenario: LH has E2(40)+G3(55) (15st wide), RH has E6(88) at same beat.
    # Moving G3(55) to RH would create a 33-semitone chord (55..88) -> MUST BE REJECTED.
    # Measure 10 scenario: LH has C3(48)+E4(64) (16st), RH has G4(67) -> moving E4(64) to RH gives 64..67 (3st) -> ALLOWED.
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part id="P1">
    <measure number="216">
      <note><pitch><step>E</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="10">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    with tempfile.TemporaryDirectory() as tmpd:
        xp = Path(tmpd) / "test.musicxml"
        xp.write_text(xml_text, encoding="utf-8")
        proposals = propose_bar_repairs(None, None, xp)
        assert "216" not in proposals, f"Should reject 33st cross-voice force_hand on bar 216, got {proposals}"
        assert "10" in proposals and proposals["10"]["force_hand"].get("64") == 1
