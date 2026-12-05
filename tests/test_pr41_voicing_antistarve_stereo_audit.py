"""PR #41 regression tests: evidence-gated top-voice voicing floor, anti-starve
pedal-gap bridge, pp quiet-passage attenuation, stereo power harmonic evidence,
trill-safe high-pulse ghost detection + Stage 4 wiring, unity-padded peak limiter,
and full-bar cross-voice same-staff span guard.
"""

from __future__ import annotations

import json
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
    build_performance_notes_from_raw_midi,
    closed_loop_velocity_calibration,
    enforce_top_voice_voicing_floor,
    load_confirmed_ghosts_from_audit,
    load_suspect_weak_notes_from_audit,
)
from stage2_pitch_audit import (
    audit_isolated_high_pulse_ghosts,
    harmonic_evidence,
)


def test_enforce_top_voice_voicing_floor_evidence_gated() -> None:
    notes = [
        # 1. Genuine climax chord: inner F5=87, top F6 raw_vel=86 dipped slightly to 80 (cl_delta=-6 > -10) -> LIFT to 91
        {"measure": 70, "st": 98.690, "et": 98.850, "pitch": 65, "staff": 1, "raw_vel": 83, "calc_vel": 83, "closed_loop_delta_vel": 0},
        {"measure": 70, "st": 98.692, "et": 98.850, "pitch": 77, "staff": 1, "raw_vel": 87, "calc_vel": 87, "closed_loop_delta_vel": 0},
        {"measure": 70, "st": 98.695, "et": 98.850, "pitch": 89, "staff": 1, "raw_vel": 86, "calc_vel": 80, "closed_loop_delta_vel": -6},
        # 2. Soft top note (raw_vel=58 < 68) over loud inner note -> MUST NOT force-lift
        {"measure": 72, "st": 102.000, "et": 102.200, "pitch": 64, "staff": 1, "raw_vel": 80, "calc_vel": 80, "closed_loop_delta_vel": 0},
        {"measure": 72, "st": 102.005, "et": 102.200, "pitch": 89, "staff": 1, "raw_vel": 58, "calc_vel": 58, "closed_loop_delta_vel": 0},
        # 3. Over-bright high note strongly attenuated by closed-loop (cl_delta=-14 <= -10) -> MUST NOT re-lift
        {"measure": 74, "st": 105.000, "et": 105.200, "pitch": 64, "staff": 1, "raw_vel": 84, "calc_vel": 84, "closed_loop_delta_vel": 0},
        {"measure": 74, "st": 105.005, "et": 105.200, "pitch": 88, "staff": 1, "raw_vel": 82, "calc_vel": 68, "closed_loop_delta_vel": -14},
        # 4. Lift cap check: raw_vel=70, calc_vel=68, inner=88 -> capped at min(raw_vel+8=78, calc_vel+16=84) = 78
        {"measure": 76, "st": 108.000, "et": 108.200, "pitch": 64, "staff": 1, "raw_vel": 88, "calc_vel": 88, "closed_loop_delta_vel": 0},
        {"measure": 76, "st": 108.005, "et": 108.200, "pitch": 84, "staff": 1, "raw_vel": 70, "calc_vel": 68, "closed_loop_delta_vel": -2},
    ]
    adj = enforce_top_voice_voicing_floor(
        notes,
        rh_cap=98,
        lh_cap=90,
        high_register_start_midi=82,
        high_register_vel_cap=94,
    )
    assert adj == 2
    assert notes[2]["calc_vel"] == 91
    assert notes[4]["calc_vel"] == 58, "Soft raw_vel<68 top note must not be lifted"
    assert notes[6]["calc_vel"] == 68, "Closed-loop attenuated top note must not be re-lifted"
    assert notes[8]["calc_vel"] == 78, f"Top lift must not exceed raw_vel+8=78, got {notes[8]['calc_vel']}"


def test_bridge_short_strong_notes_evidence_gated() -> None:
    rate = 48000
    controllers = [
        {"sample": int(0.0 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(1.000 * rate), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(1.080 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(3.000 * rate), "channel": 1, "controller": 64, "value": 0},
    ]
    notes = [
        # 1. Strong short note (raw_vel=78 >= 62) in pedal gap -> MUST bridge
        {"st": 0.980, "et": 1.030, "pitch": 60, "staff": 1, "raw_vel": 78, "calc_vel": 78},
        # 2. Weak raw_vel=58 (< 62) short note in pedal gap -> MUST NOT bridge
        {"st": 0.985, "et": 1.035, "pitch": 76, "staff": 1, "raw_vel": 58, "calc_vel": 60},
        # 3. Suspect weak high note (>= C5, pitch=89) in pitch_audit -> MUST NOT bridge
        {"st": 0.990, "et": 1.040, "pitch": 89, "staff": 1, "raw_vel": 74, "calc_vel": 74},
        # 4. Already safely covered by pedal -> untouched
        {"st": 2.000, "et": 2.050, "pitch": 64, "staff": 1, "raw_vel": 80, "calc_vel": 80},
        # 5. Rapid repeated same-pitch staccato -> MUST NOT bridge
        {"st": 4.000, "et": 4.045, "pitch": 67, "staff": 1, "raw_vel": 76, "calc_vel": 76},
        {"st": 4.080, "et": 4.180, "pitch": 67, "staff": 1, "raw_vel": 76, "calc_vel": 76},
    ]
    bridged = bridge_short_strong_notes_across_pedal_gaps(
        notes,
        controllers,
        rate=rate,
        suspect_weak_notes=[(0.990, 89)],
    )
    assert bridged == 1
    assert notes[0]["et"] >= 1.085
    assert abs(notes[1]["et"] - 1.035) < 1e-6, "raw_vel<62 note must not be bridged"
    assert abs(notes[2]["et"] - 1.040) < 1e-6, "Suspect weak high note must not be bridged"
    assert abs(notes[3]["et"] - 2.050) < 1e-6
    assert abs(notes[4]["et"] - 4.045) < 1e-6


def test_harmonic_evidence_stereo_power_immune_to_phase_cancellation() -> None:
    sr = 48000
    dur = 1.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    tone = np.zeros(n, dtype=np.float64)
    mask = t >= 0.50
    tone[mask] = 0.5 * np.sin(2.0 * np.pi * 440.0 * (t[mask] - 0.50))
    stereo_antiphase = np.stack([tone, -tone], axis=1)

    ev_stereo = harmonic_evidence(stereo_antiphase, sr, 0.50, 69)
    assert ev_stereo["f0_db"] > -20.0
    assert ev_stereo["og_db"] > 20.0


def test_audit_high_pulse_ghosts_keeps_trills_and_stage4_filters_them() -> None:
    notes = [
        # 1. Real Bar 40-44 Bb5(82)/C6(84) trill (short 40ms notes, low og_db, small sim_f0_gap) -> MUST BE KEPT
        {"measure": 40, "beat": 1.0, "t_on": 50.000, "midi": 82, "staff": 1, "name": "Bb5", "raw_dur_sec": 0.042, "f0_db": -10.0, "og_db": 1.5},
        {"measure": 40, "beat": 1.1, "t_on": 50.045, "midi": 84, "staff": 1, "name": "C6", "raw_dur_sec": 0.042, "f0_db": -11.0, "og_db": 1.2},
        {"measure": 40, "beat": 1.2, "t_on": 50.090, "midi": 82, "staff": 1, "name": "Bb5", "raw_dur_sec": 0.042, "f0_db": -10.5, "og_db": 0.8},
        {"measure": 40, "beat": 1.3, "t_on": 50.135, "midi": 84, "staff": 1, "name": "C6", "raw_dur_sec": 0.042, "f0_db": -11.2, "og_db": 0.5},
        # 2. Genuine high note with small sim_f0_gap (8 dB <= 10) -> MUST BE KEPT
        {"measure": 50, "beat": 1.0, "t_on": 65.000, "midi": 72, "staff": 1, "name": "C5", "raw_dur_sec": 0.20, "f0_db": -2.0, "og_db": 20.0},
        {"measure": 50, "beat": 1.0, "t_on": 65.000, "midi": 84, "staff": 1, "name": "C6", "raw_dur_sec": 0.045, "f0_db": -10.0, "og_db": 2.0},
        # 3. Real ghost 1:28.72 F6 (34ms, og=-0.4, sim_f0_gap=23.1 >= 16.0, isolated) -> MUST BE CAUGHT
        {"measure": 62, "beat": 1.0, "t_on": 88.719, "midi": 79, "staff": 1, "name": "G5", "raw_dur_sec": 0.16, "f0_db": 10.5, "og_db": 30.5},
        {"measure": 62, "beat": 1.0, "t_on": 88.719, "midi": 89, "staff": 1, "name": "F6", "raw_dur_sec": 0.034, "f0_db": -12.6, "og_db": -0.4},
        # 4. Real ghost 4:59.57 D6 (50ms, og=+3.4, sim_f0_gap=18.3 >= 16.0, isolated) -> MUST BE CAUGHT
        {"measure": 214, "beat": 2.0, "t_on": 299.57, "midi": 69, "staff": 1, "name": "A4", "raw_dur_sec": 0.25, "f0_db": 12.0, "og_db": 25.0},
        {"measure": 214, "beat": 2.0, "t_on": 299.57, "midi": 86, "staff": 1, "name": "D6", "raw_dur_sec": 0.050, "f0_db": -6.3, "og_db": 3.4},
    ]
    ghosts = audit_isolated_high_pulse_ghosts(notes)
    caught = {(g["weaker_midi"], g["t_on"]) for g in ghosts}
    assert (89, 88.719) in caught, "Missed 1:28.72 fake F6"
    assert (86, 299.57) in caught, "Missed 4:59.57 fake D6"
    assert len(caught) == 2, f"Expected only 2 isolated ghosts (no trills / low-gap notes), got {caught}"

    # Verify Stage 4 load_confirmed_ghosts_from_audit & build_performance_notes_from_raw_midi filter high_pulse_ghosts
    with tempfile.TemporaryDirectory() as tmpd:
        pa_path = Path(tmpd) / "pitch_audit.json"
        pa_path.write_text(
            json.dumps(
                {
                    "minor2nd_clashes": [
                        {"t_on": 10.0, "weaker_midi": 61, "verdict": "CONFIRMED_GHOST"}
                    ],
                    "register_outliers": [],
                    "high_pulse_ghosts": ghosts,
                }
            ),
            encoding="utf-8",
        )
        loaded = load_confirmed_ghosts_from_audit(pa_path)
        assert len(loaded) == 3, f"Stage 4 must load minor2nd + high_pulse_ghosts (3 total), got {loaded}"
        raw_events = [
            (10.0, 10.2, 61, 40),
            (88.719, 88.88, 79, 85),
            (88.719, 88.753, 89, 73),
            (299.57, 299.82, 69, 82),
            (299.57, 299.62, 86, 68),
        ]
        perf_notes, rm_cnt = build_performance_notes_from_raw_midi(raw_events, [], confirmed_ghosts=loaded)
        assert rm_cnt == 3, f"Expected Stage 4 to filter all 3 confirmed ghosts including high_pulse_ghosts, got {rm_cnt}"
        rem_pitches = [n["pitch"] for n in perf_notes]
        assert 89 not in rem_pitches and 86 not in rem_pitches
        assert all("raw_vel" in n for n in perf_notes)
        suspects = load_suspect_weak_notes_from_audit(pa_path)
        assert any(p == 89 for _, p in suspects)


def test_quiet_pp_outro_passage_attenuation() -> None:
    sr = 16000
    dur = 6.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    # 0..3s: mf passage (-16 dBFS) matching orig & rend; 3..6s: pp outro where orig=-38 dBFS, rend=-32 dBFS (+6 dB too loud)
    tone = np.sin(2.0 * np.pi * 440.0 * t)
    orig = np.where(t < 3.0, 0.22 * tone, 0.0178 * tone)  # ~-16 dB then ~-38 dB
    rend = np.where(t < 3.0, 0.22 * tone, 0.0355 * tone)  # ~-16 dB then ~-32 dB (+6 dB hot in pp outro)
    notes = [
        {"st": 0.5, "et": 2.5, "pitch": 69, "staff": 1, "raw_vel": 74, "calc_vel": 74},
        {"st": 3.5, "et": 5.5, "pitch": 69, "staff": 1, "raw_vel": 58, "calc_vel": 58},
    ]
    adj, _ = closed_loop_velocity_calibration(notes, orig, sr, rend, sr)
    assert adj >= 1
    assert notes[1]["calc_vel"] <= 42, f"Quiet pp outro note should attenuate well below 58, got {notes[1]['calc_vel']}"
    assert notes[1].get("quiet_passage_attenuated") is True


def test_apply_peak_limiter_no_edge_zero_pad_artifact() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([sig, sig], axis=1)
    out, max_gr_db, act_pct, top_evs = apply_peak_limiter(
        stereo, sr, ceiling_db=-1.0, attack_ms=5.0, release_ms=80.0, return_details=True
    )
    assert out.shape == stereo.shape
    assert max_gr_db < 0.01
    assert act_pct == 0.0


def test_bar_repair_loop_full_bar_cross_voice_same_staff_guard() -> None:
    # Bar 118 scenario:
    #   Beat 1 (on=0): LH has E2(40)+B3(59) (19st wide), RH is empty at beat 1.
    #   Beat 2 (on=4): LH has B3(59), RH has voice 1 Eb6(87) + voice 2 G5(79).
    #   Because force_hand applies bar-wide to pitch B3(59), moving B3(59) to RH would
    #   create a 28st unmarked chord (59..87) at beat 2 -> MUST BE REJECTED!
    # Bar 229 scenario:
    #   Beat 1 (on=0): RH has voice 1 E6(88) + voice 2 B3(59) merged across voices -> moving B3(59)
    #   to LH where E2(40) sits creates 19st (>12st) -> MUST BE REJECTED!
    # Bar 10 scenario:
    #   LH has C3(48)+E4(64) (16st), RH has G4(67) -> moving E4(64) to RH gives 64..67 (3st <= 12) -> ALLOWED.
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part id="P1">
    <measure number="118">
      <note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>E</step><alter>-1</alter><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <note><rest/><duration>4</duration><voice>2</voice><staff>1</staff></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
      <note><chord/><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="229">
      <note><pitch><step>E</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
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
        assert "118" not in proposals, f"Should reject bar-wide 28st override on bar 118, got {proposals}"
        assert "229" not in proposals, f"Should reject >12st cross-voice override on bar 229, got {proposals}"
        assert "10" in proposals and proposals["10"]["force_hand"].get("64") == 1
