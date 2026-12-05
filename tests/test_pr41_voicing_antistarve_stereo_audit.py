"""PR #41 regression tests: audio-guided legato bridge, trill-safe anti-starve & repedal,
climax top-voice F6 & trill-closing A5 protection, evidence-gated top-voice voicing floor,
phrase dynamic swell preservation, quiet-passage single-note pop cap, pp outro attenuation,
stereo power harmonic evidence, unity-padded peak limiter, and cross-voice same-staff span guard.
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
    audio_guided_legato_bridge,
    bridge_short_strong_notes_across_pedal_gaps,
    build_performance_notes_from_raw_midi,
    closed_loop_velocity_calibration,
    enforce_top_voice_voicing_floor,
    load_confirmed_ghosts_from_audit,
    load_suspect_weak_notes_from_audit,
    preserve_phrase_dynamic_swell,
    stabilize_repedal_sustain_catch,
)
from stage2_pitch_audit import (
    audit_isolated_high_pulse_ghosts,
    audit_minor2nd_clashes,
    harmonic_evidence,
)


def test_audio_guided_legato_bridge_connects_resonant_opening_and_keeps_staccato() -> None:
    sr = 16000
    dur = 4.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    # Unpedaled 0.0..3.5s (CC64=0 throughout -> gap > 0.35s)
    controllers = [
        {"sample": 0, "channel": 1, "controller": 64, "value": 0},
        {"sample": int(3.6 * 48000), "channel": 1, "controller": 64, "value": 127},
    ]
    # Note 1: B2 (47, 123.47 Hz) at t=0.50..0.575 (75ms MIDI) but real audio rings gently to 0.90s -> MUST BRIDGE
    # Note 2: F#4 (66, 369.99 Hz) at t=0.78..0.85 (next same-staff note)
    # Note 3: D5 (74, 587.33 Hz) at t=2.00..2.05 (50ms crisp staccato, audio drops to silence at 2.06s) -> MUST STAY SHORT
    f_b2 = 440.0 * (2.0 ** ((47 - 69) / 12.0))
    f_d5 = 440.0 * (2.0 ** ((74 - 69) / 12.0))
    sig = np.zeros(n, dtype=np.float64)
    m1 = (t >= 0.50) & (t < 0.95)
    sig[m1] += 0.12 * np.exp(-1.2 * (t[m1] - 0.50)) * np.sin(2.0 * np.pi * f_b2 * (t[m1] - 0.50))
    m3 = (t >= 2.00) & (t < 2.06)
    sig[m3] += 0.12 * np.sin(2.0 * np.pi * f_d5 * (t[m3] - 2.00))
    orig = np.stack([sig, sig], axis=1)

    notes = [
        {"st": 0.500, "et": 0.575, "pitch": 47, "staff": 2, "raw_vel": 34, "calc_vel": 34},
        {"st": 0.780, "et": 0.950, "pitch": 54, "staff": 2, "raw_vel": 42, "calc_vel": 42},
        {"st": 2.000, "et": 2.050, "pitch": 74, "staff": 1, "raw_vel": 46, "calc_vel": 46},
        {"st": 2.350, "et": 2.500, "pitch": 76, "staff": 1, "raw_vel": 48, "calc_vel": 48},
    ]
    bridged = audio_guided_legato_bridge(notes, controllers, orig, sr, rate=48000)
    assert bridged == 1, f"Expected only resonant opening B2 to be bridged, got {bridged}"
    assert notes[0]["et"] >= 0.780, f"Resonant B2 should bridge to next note (~0.80s), got {notes[0]['et']}"
    assert notes[0].get("audio_guided_legato_bridged") is True
    assert abs(notes[2]["et"] - 2.050) < 1e-6, "Crisp staccato D5 must not be stretched"


def test_anti_starve_and_repedal_exempt_rapid_trills() -> None:
    rate = 48000
    controllers = [
        {"sample": int(0.0 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(1.000 * rate), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(1.120 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(3.000 * rate), "channel": 1, "controller": 64, "value": 0},
    ]
    # Fast Bb5(82)<->C6(84) trill (50ms spacing) across pedal gap -> MUST stay crisp 45ms, NOT stretched to 110ms
    notes = [
        {"st": 0.980, "et": 1.025, "pitch": 82, "staff": 1, "raw_vel": 76, "calc_vel": 76},
        {"st": 1.030, "et": 1.075, "pitch": 84, "staff": 1, "raw_vel": 76, "calc_vel": 76},
        {"st": 1.080, "et": 1.125, "pitch": 82, "staff": 1, "raw_vel": 76, "calc_vel": 76},
        {"st": 1.130, "et": 1.175, "pitch": 84, "staff": 1, "raw_vel": 76, "calc_vel": 76},
    ]
    orig_ets = [n["et"] for n in notes]
    ext, trimmed = stabilize_repedal_sustain_catch(notes, controllers, rate=rate)
    assert ext == 0 and trimmed == 0, f"Repedal must not merge/stretch rapid trills: ext={ext}, trimmed={trimmed}"
    bridged = bridge_short_strong_notes_across_pedal_gaps(notes, controllers, rate=rate)
    assert bridged == 0, f"Anti-starve must exempt rapid Bb5/C6 trill, got bridged={bridged}"
    assert [n["et"] for n in notes] == orig_ets


def test_enforce_top_voice_voicing_floor_evidence_gated() -> None:
    notes = [
        # 1. Genuine climax chord: inner F5=92, top F6 raw_vel=86 dipped to 80 (cl_delta=-6) -> LIFT to 96
        {"measure": 70, "st": 98.690, "et": 98.850, "pitch": 65, "staff": 1, "raw_vel": 83, "calc_vel": 83, "closed_loop_delta_vel": 0},
        {"measure": 70, "st": 98.692, "et": 98.850, "pitch": 77, "staff": 1, "raw_vel": 92, "calc_vel": 92, "closed_loop_delta_vel": 0},
        {"measure": 70, "st": 98.695, "et": 98.850, "pitch": 89, "staff": 1, "raw_vel": 86, "calc_vel": 80, "closed_loop_delta_vel": -6},
        # 2. Very soft top note (raw_vel=50 < 58) -> MUST NOT force-lift
        {"measure": 72, "st": 102.000, "et": 102.200, "pitch": 64, "staff": 1, "raw_vel": 80, "calc_vel": 80, "closed_loop_delta_vel": 0},
        {"measure": 72, "st": 102.005, "et": 102.200, "pitch": 89, "staff": 1, "raw_vel": 50, "calc_vel": 50, "closed_loop_delta_vel": 0},
        # 3. Over-bright high note strongly attenuated by closed-loop (cl_delta=-16 <= -14) -> MUST NOT re-lift
        {"measure": 74, "st": 105.000, "et": 105.200, "pitch": 64, "staff": 1, "raw_vel": 84, "calc_vel": 84, "closed_loop_delta_vel": 0},
        {"measure": 74, "st": 105.005, "et": 105.200, "pitch": 88, "staff": 1, "raw_vel": 82, "calc_vel": 66, "closed_loop_delta_vel": -16},
        # 4. Mid-strong top note (raw_vel=70 <= 75): capped at raw_vel+6=76, and overpowering inner=82 ducked gently
        {"measure": 76, "st": 108.000, "et": 108.200, "pitch": 64, "staff": 1, "raw_vel": 82, "calc_vel": 82, "closed_loop_delta_vel": 0},
        {"measure": 76, "st": 108.005, "et": 108.200, "pitch": 84, "staff": 1, "raw_vel": 70, "calc_vel": 68, "closed_loop_delta_vel": -2},
        # 5. Suspect weak high note (>= C5) in pitch_audit -> MUST NOT lift
        {"measure": 78, "st": 112.000, "et": 112.200, "pitch": 64, "staff": 1, "raw_vel": 80, "calc_vel": 80, "closed_loop_delta_vel": 0},
        {"measure": 78, "st": 112.005, "et": 112.200, "pitch": 89, "staff": 1, "raw_vel": 74, "calc_vel": 70, "closed_loop_delta_vel": -4},
    ]
    adj = enforce_top_voice_voicing_floor(
        notes,
        rh_cap=108,
        lh_cap=98,
        high_register_start_midi=82,
        high_register_vel_cap=104,
        suspect_weak_notes=[(112.005, 89)],
    )
    assert adj >= 2
    assert notes[2]["calc_vel"] == 96, f"Climax F6 should lift to 96 (max_inner+4), got {notes[2]['calc_vel']}"
    assert notes[4]["calc_vel"] == 50, "Soft raw_vel<58 top note must not be lifted"
    assert notes[6]["calc_vel"] == 66, "Strongly attenuated (cl_delta<=-14) top note must not be re-lifted"
    assert notes[8]["calc_vel"] == 76, f"Mid top lift must cap at raw_vel+6=76, got {notes[8]['calc_vel']}"
    assert notes[7]["calc_vel"] < 82, "Overpowering inner chord tone should gently duck"
    assert notes[10]["calc_vel"] == 70, "Suspect weak high note must not be lifted"


def test_bridge_short_strong_notes_evidence_gated() -> None:
    rate = 48000
    controllers = [
        {"sample": int(0.0 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(1.000 * rate), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(1.080 * rate), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(3.000 * rate), "channel": 1, "controller": 64, "value": 0},
    ]
    notes = [
        {"st": 0.980, "et": 1.030, "pitch": 60, "staff": 1, "raw_vel": 78, "calc_vel": 78},
        {"st": 0.985, "et": 1.035, "pitch": 76, "staff": 1, "raw_vel": 58, "calc_vel": 60},
        {"st": 0.990, "et": 1.040, "pitch": 89, "staff": 1, "raw_vel": 74, "calc_vel": 74},
        {"st": 2.000, "et": 2.050, "pitch": 64, "staff": 1, "raw_vel": 80, "calc_vel": 80},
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
    assert abs(notes[1]["et"] - 1.035) < 1e-6
    assert abs(notes[2]["et"] - 1.040) < 1e-6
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


def test_stage2_protects_climax_top_f6_and_trill_closing_a5_while_catching_fake_f6() -> None:
    notes = [
        # 1. Bar 43 Bb5(82)/C6(84) trill + closing lower-neighbor A5(81) clashing with Bb5(82) at 63.98s -> ALL KEPT
        {"measure": 43, "beat": 1.0, "t_on": 63.78, "midi": 82, "staff": 1, "name": "Bb5", "raw_vel": 72, "raw_dur_sec": 0.042, "f0_db": -10.0, "og_db": 1.5},
        {"measure": 43, "beat": 1.1, "t_on": 63.83, "midi": 84, "staff": 1, "name": "C6", "raw_vel": 72, "raw_dur_sec": 0.042, "f0_db": -11.0, "og_db": 1.2},
        {"measure": 43, "beat": 1.2, "t_on": 63.88, "midi": 82, "staff": 1, "name": "Bb5", "raw_vel": 72, "raw_dur_sec": 0.042, "f0_db": -10.5, "og_db": 0.8},
        {"measure": 43, "beat": 1.3, "t_on": 63.93, "midi": 84, "staff": 1, "name": "C6", "raw_vel": 72, "raw_dur_sec": 0.042, "f0_db": -11.2, "og_db": 0.5},
        {"measure": 43, "beat": 1.4, "t_on": 63.98, "midi": 82, "staff": 1, "name": "Bb5", "raw_vel": 75, "raw_dur_sec": 0.060, "f0_db": -2.0, "og_db": 8.0},
        {"measure": 43, "beat": 1.4, "t_on": 63.98, "midi": 81, "staff": 1, "name": "A5", "raw_vel": 66, "raw_dur_sec": 0.050, "f0_db": -16.0, "og_db": 1.0},
        # 2. Bar 68 climax downbeat top F6 (98.02s, raw_vel=81 >= 78, highest simultaneous pitch, sim_f0_gap=16.22) -> MUST BE KEPT
        {"measure": 68, "beat": 1.0, "t_on": 98.02, "midi": 77, "staff": 1, "name": "F5", "raw_vel": 85, "raw_dur_sec": 0.25, "f0_db": 10.0, "og_db": 28.0},
        {"measure": 68, "beat": 1.0, "t_on": 98.02, "midi": 89, "staff": 1, "name": "F6", "raw_vel": 81, "raw_dur_sec": 0.050, "f0_db": -6.22, "og_db": 2.0},
        # 3. Real ghost 1:28.72 F6 (raw_vel=73 < 78, 34ms, og=-0.4, sim_f0_gap=23.1 >= 16.0, isolated) -> MUST BE CAUGHT
        {"measure": 61, "beat": 1.0, "t_on": 88.719, "midi": 79, "staff": 1, "name": "G5", "raw_vel": 85, "raw_dur_sec": 0.16, "f0_db": 10.5, "og_db": 30.5},
        {"measure": 61, "beat": 1.0, "t_on": 88.719, "midi": 89, "staff": 1, "name": "F6", "raw_vel": 73, "raw_dur_sec": 0.034, "f0_db": -12.6, "og_db": -0.4},
        # 4. Real isolated minor-2nd ghost (no trill nearby) -> MUST STILL BE CAUGHT
        {"measure": 12, "beat": 1.0, "t_on": 15.00, "midi": 60, "staff": 1, "name": "C4", "raw_vel": 80, "raw_dur_sec": 0.30, "f0_db": 5.0, "og_db": 20.0},
        {"measure": 12, "beat": 1.0, "t_on": 15.00, "midi": 61, "staff": 1, "name": "Db4", "raw_vel": 35, "raw_dur_sec": 0.08, "f0_db": -12.0, "og_db": 1.0},
    ]
    clashes, confirmed_m2 = audit_minor2nd_clashes(notes)
    a5_clash = [c for c in clashes if c["weaker_midi"] == 81 and abs(c["t_on"] - 63.98) < 0.02]
    assert a5_clash and a5_clash[0]["verdict"] == "REAL_TRILL_ORNAMENT", f"Bar 43 A5 trill turn must be protected: {a5_clash}"
    assert len(confirmed_m2) == 1 and confirmed_m2[0]["weaker_midi"] == 61

    hp_ghosts = audit_isolated_high_pulse_ghosts(notes)
    caught = {(g["weaker_midi"], g["t_on"]) for g in hp_ghosts}
    assert (89, 88.719) in caught, "Missed 1:28.72 fake F6"
    assert (89, 98.02) not in caught, "Bar 68 climax top F6 (raw_vel=81) must NOT be deleted"
    assert len(caught) == 1, f"Expected only 1:28.72 F6 ghost, got {caught}"

    # Verify Stage 4 filters high_pulse_ghosts too
    with tempfile.TemporaryDirectory() as tmpd:
        pa_path = Path(tmpd) / "pitch_audit.json"
        pa_path.write_text(
            json.dumps(
                {
                    "minor2nd_clashes": clashes,
                    "register_outliers": [],
                    "high_pulse_ghosts": hp_ghosts,
                }
            ),
            encoding="utf-8",
        )
        loaded = load_confirmed_ghosts_from_audit(pa_path)
        assert len(loaded) == 2, f"Stage 4 must load 1 minor2nd + 1 high_pulse_ghost, got {loaded}"
        raw_events = [
            (15.00, 15.08, 61, 35),
            (88.719, 88.753, 89, 73),
            (98.02, 98.20, 89, 81),
            (63.98, 64.03, 81, 66),
        ]
        perf_notes, rm_cnt = build_performance_notes_from_raw_midi(raw_events, [], confirmed_ghosts=loaded)
        assert rm_cnt == 2
        rem = {(n["pitch"], round(n["st"], 2)) for n in perf_notes}
        assert (89, 98.02) in rem and (81, 63.98) in rem
        assert (89, 88.72) not in rem


def test_quiet_single_note_positive_boost_capped_at_plus_6() -> None:
    sr = 16000
    t = np.arange(sr * 4, dtype=np.float64) / sr
    # Quiet passage (-28 dBFS) where note at 2.0s (D4 raw_vel=74) appears quieter in rend than orig
    f_d4 = 440.0 * (2.0 ** ((62 - 69) / 12.0))
    f_a4 = 440.0 * (2.0 ** ((69 - 69) / 12.0))
    orig = np.where(t < 1.5, 0.05 * np.sin(2 * np.pi * f_a4 * t), 0.05 * np.sin(2 * np.pi * f_d4 * t))
    rend = np.where(t < 1.5, 0.05 * np.sin(2 * np.pi * f_a4 * t), 0.012 * np.sin(2 * np.pi * f_d4 * t))
    notes = [
        {"st": 0.3, "et": 1.3, "pitch": 69, "staff": 1, "raw_vel": 70, "calc_vel": 70},
        {"st": 2.0, "et": 3.0, "pitch": 62, "staff": 1, "raw_vel": 74, "calc_vel": 74},
    ]
    closed_loop_velocity_calibration(notes, orig, sr, rend, sr, rh_cap=108, lh_cap=98)
    assert notes[1]["calc_vel"] <= 80, f"Quiet/non-climax D4 (raw=74) must cap at <= 80 (+6), got {notes[1]['calc_vel']}"


def test_preserve_phrase_dynamic_swell_restores_crescendo_and_decrescendo() -> None:
    sr = 16000
    t = np.arange(sr * 6, dtype=np.float64) / sr
    tone = np.sin(2.0 * np.pi * 440.0 * t)
    # 0..3s: loud crescendo swell (orig=-12 dB, rend flattened to -17 dB -> -5 dB under)
    # 3..6s: soft decrescendo valley (orig=-27 dB, rend flattened to -21 dB -> +6 dB over)
    orig = np.where(t < 3.0, 0.35 * tone, 0.063 * tone)
    rend = np.where(t < 3.0, 0.20 * tone, 0.125 * tone)
    notes = [
        {"st": 1.0, "et": 2.5, "pitch": 69, "staff": 1, "raw_vel": 88, "calc_vel": 82},
        {"st": 4.0, "et": 5.5, "pitch": 69, "staff": 1, "raw_vel": 58, "calc_vel": 58},
    ]
    adj = preserve_phrase_dynamic_swell(notes, orig, sr, rend, sr, rh_cap=108, lh_cap=98)
    assert adj == 2
    assert notes[0]["calc_vel"] > 82, "Flattened climax swell should lift"
    assert notes[1]["calc_vel"] < 58, "Flattened decrescendo valley should attenuate"


def test_quiet_pp_outro_passage_attenuation() -> None:
    sr = 16000
    dur = 6.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    tone = np.sin(2.0 * np.pi * 440.0 * t)
    orig = np.where(t < 3.0, 0.22 * tone, 0.0178 * tone)
    rend = np.where(t < 3.0, 0.22 * tone, 0.0355 * tone)
    notes = [
        {"st": 0.5, "et": 2.5, "pitch": 69, "staff": 1, "raw_vel": 74, "calc_vel": 74},
        {"st": 3.5, "et": 5.5, "pitch": 69, "staff": 1, "raw_vel": 58, "calc_vel": 58},
    ]
    adj, _ = closed_loop_velocity_calibration(notes, orig, sr, rend, sr)
    assert adj >= 1
    assert notes[1]["calc_vel"] <= 42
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
        assert "118" not in proposals
        assert "229" not in proposals
        assert "10" in proposals and proposals["10"]["force_hand"].get("64") == 1
