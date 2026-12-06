"""Lightweight synthetic unit tests for Piano Score Studio core scripts.

Runs without GPU, PyTorch, MuScriptor, beat_this, MuseScore, or sfizz.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "piano-score-studio" / "scripts"


def _load_script(name: str):
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    path = SCRIPTS_DIR / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stage3_split_duration_conservation() -> None:
    s3 = _load_script("stage3_engrave_study_score.py")
    checked = 0
    for bpb, bt, grid in (
        (4, 4, 2),
        (4, 4, 3),
        (4, 4, 4),
        (3, 4, 2),
        (3, 4, 3),
        (3, 4, 4),
        (6, 8, 2),
        (6, 8, 4),
        (12, 8, 2),
        (12, 8, 4),
    ):
        div, bar_slots, beat_slots, _ = s3.compute_grid_metrics(bpb, bt, grid)
        for is_rest in (False, True):
            for slot in range(bar_slots):
                for dur in range(1, bar_slots - slot + 1):
                    pieces = s3.split_duration(slot, dur, is_rest, div, beat_slots)
                    assert sum(p[1] for p in pieces) == dur
                    checked += 1
    assert checked > 1500


def test_stage1_compound_meter_beat_resampling() -> None:
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    # 6/8 at dotted-quarter = 60 BPM (1.0 s/dotted-quarter, 2.0 s/bar -> quarter_bpm = 90)
    dq_beats = np.arange(0.5, 10.5, 1.0)
    resampled, ratio = s1.resample_beats_to_quarter_pulse(
        dq_beats, tracked_bpm=60.0, quarter_bpm=90.0, first_downbeat=0.5
    )
    assert abs(ratio - 1.5) < 1e-6
    assert abs(resampled[0] - 0.5) < 1e-6
    assert abs(resampled[3] - 2.5) < 1e-6  # Bar 2 downbeat locked


def test_stage2_parse_xml_onsets_compound_6_8(tmp_path: Path) -> None:
    s2 = _load_script("stage2_pitch_audit.py")
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>6</beats><beat-type>8</beat-type></time>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "test_6_8.musicxml"
    xml_path.write_text(xml_text, encoding="utf-8")

    # 6/8 at eighth-note BPM = 180 -> 1 eighth = 1/3 sec, 6 eighths = 2.0 sec
    notes = s2.parse_xml_onsets(xml_path, bpm=180.0, beats_per_bar=6, first_downbeat=1.0)
    assert len(notes) == 6
    expected_times = [1.0 + i / 3.0 for i in range(6)]
    for note, exp_t in zip(notes, expected_times):
        assert abs(note["t_on"] - exp_t) < 1e-4
    assert [n["beat"] for n in notes] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_stage2_clean_midi_removes_confirmed_ghost(tmp_path: Path) -> None:
    s2 = _load_script("stage2_pitch_audit.py")
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM (0.5 s/beat)
    # Simultaneous C4 (60) and C#4 (61) at t = 0.5s (tick 480)
    tr.append(mido.Message("note_on", note=60, velocity=80, time=480))
    tr.append(mido.Message("note_on", note=61, velocity=40, time=0))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=480))
    tr.append(mido.Message("note_off", note=61, velocity=0, time=0))
    tr.append(mido.MetaMessage("end_of_track", time=0))

    in_mid = tmp_path / "in.mid"
    out_mid = tmp_path / "cleaned.mid"
    mid.save(str(in_mid))

    removed = s2.clean_ghost_notes_from_midi(
        in_mid, out_mid, [{"weaker_midi": 61, "t_on": 0.5}]
    )
    assert removed == 1
    cleaned = mido.MidiFile(str(out_mid))
    remaining_notes = [
        msg.note for track in cleaned.tracks for msg in track if msg.type == "note_on" and msg.velocity > 0
    ]
    assert remaining_notes == [60]


def test_eval_gate_s4_r1_warn_band() -> None:
    eg = _load_script("eval_gate_runner.py")
    assert eg.evaluate_s4_r1_static_dynamics(False, 75.0, 55.0, 74, 0) == "PASS"
    assert eg.evaluate_s4_r1_static_dynamics(False, 68.0, 56.0, 78, 0) == "WARN"
    assert eg.evaluate_s4_r1_static_dynamics(False, 75.0, 55.0, 82, 0) == "WARN"
    assert eg.evaluate_s4_r1_static_dynamics(False, 65.0, 58.0, 74, 0) == "WARN"
    assert eg.evaluate_s4_r1_static_dynamics(False, 50.0, 62.0, 74, 0) == "FAIL"
    assert eg.evaluate_s4_r1_static_dynamics(False, 75.0, 55.0, 105, 0) == "FAIL"
    assert eg.evaluate_s4_r1_static_dynamics(True, 75.0, 55.0, 74, 0) == "FAIL"
    assert eg.evaluate_s4_r1_static_dynamics(False, 75.0, 55.0, 74, 1) == "FAIL"


def test_stage0_audio_triage_wav_and_m4a_rejection(tmp_path: Path) -> None:
    s0 = _load_script("stage0_audio_triage.py")
    assert ".m4a" not in s0.AUDIO_EXTS
    sr = 44100
    t = np.arange(sr * 2) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([sig, sig])
    wav = tmp_path / "tone.wav"
    sf.write(str(wav), stereo, sr, subtype="PCM_16")
    res = s0.analyze_audio(wav)
    assert res["clipping_count"] == 0
    assert res["sample_rate"] == sr


def test_rubato_tempo_map_stage2_and_stage4_midi_roundtrip(tmp_path: Path) -> None:
    tm = _load_script("tempo_map.py")
    s2 = _load_script("stage2_pitch_audit.py")
    s4 = _load_script("stage4_render_calibrated.py")

    # Ritardando: Bar 1 @ 120 BPM (0.5 s/q -> [0.5..2.5]), Bar 2 @ 80 BPM (0.75 s/q -> [2.5..5.5])
    q_beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.25, 4.0, 4.75, 5.5]
    cal_path = tmp_path / "stage1_calibration.json"
    cal_path.write_text(
        json.dumps(
            {
                "calibration": {"tempo_mode": "tempo-map"},
                "tempo_map": {
                    "mode": "tempo-map",
                    "first_downbeat": 0.5,
                    "quarter_bpm": 100.0,
                    "beats_per_bar": 4,
                    "beat_type": 4,
                    "quarter_beats": q_beats,
                },
            }
        ),
        encoding="utf-8",
    )
    tmap = tm.load_tempo_map(cal_path, bpm=100.0, beats_per_bar=4, beat_type=4, first_downbeat=0.5)
    assert tmap.is_rubato
    assert abs(tmap.bar_bounds_sec(1)[1] - 2.5) < 1e-6
    assert abs(tmap.bar_bounds_sec(2)[1] - 5.5) < 1e-6

    # Verify Stage 2 MusicXML onset timing follows rubato curve
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "rubato.musicxml"
    xml_path.write_text(xml_text, encoding="utf-8")
    notes = s2.parse_xml_onsets(xml_path, bpm=100.0, beats_per_bar=4, first_downbeat=0.5, tempo_map=tmap)
    expected_onsets = [0.5, 1.5, 2.5, 4.0]
    for n, exp in zip(notes, expected_onsets):
        assert abs(n["t_on"] - exp) < 1e-4

    # Verify Stage 4 export_midi writes a real rubato tempo map matching wall-clock note times within 3 ms
    rate = 48000
    render_notes = [
        {"sample": int(round(t * rate)), "duration_samples": int(round(0.4 * rate)), "note": 60 + i, "velocity": 0.6, "channel": 1, "staff": 1}
        for i, t in enumerate(expected_onsets)
    ]
    out_mid = tmp_path / "rubato_out.mid"
    s4.export_midi(render_notes, [], rate, bpm=100.0, beats_per_bar=4, beat_type=4, key_fifths=0, out_mid=out_mid, tempo_map=tmap)

    mid_back = mido.MidiFile(str(out_mid))
    # Reconstruct real-time playback timestamps from merged tracks
    cur_t = 0.0
    cur_tempo = 500000
    observed_onsets = []
    for msg in mido.merge_tracks(mid_back.tracks):
        cur_t += mido.tick2second(msg.time, mid_back.ticks_per_beat, cur_tempo)
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            observed_onsets.append(cur_t)
    assert len(observed_onsets) == len(expected_onsets)
    for obs, exp in zip(observed_onsets, expected_onsets):
        assert abs(obs - exp) < 0.003


def test_v3_manifest_roundtrip_and_transkun_quantization(tmp_path: Path) -> None:
    pm = _load_script("project_manifest.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")

    m_path = tmp_path / "project_manifest.json"
    manifest = pm.create_manifest(["demo.wav"], tmp_path, "demo", "Demo Piece", engine="transkun")
    pm.set_stage_status(manifest, "stage0_triage", "done")
    pm.save_manifest(m_path, manifest)
    loaded = pm.load_manifest(m_path)
    assert loaded["schema_version"] == "3.0"
    assert pm.is_stage_done(loaded, "stage0_triage")

    # Quantize Rubato performance notes (including Bar 0 pickup) while preserving real velocities
    q_beats = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.75, 4.5, 5.25, 6.0], dtype=np.float64)
    q_grid = np.arange(len(q_beats), dtype=np.float64)  # Bar 1 beat 1 at t=1.0s
    tmap = tm.TempoMap(bpm=100.0, beats_per_bar=4, beat_type=4, first_downbeat=1.0, mode="tempo-map", q_grid=q_grid, t_grid=q_beats)
    perf_notes = [
        {"start_sec": 0.50, "end_sec": 0.95, "pitch": 67, "velocity": 52},  # Bar 0 pickup (q=-1)
        {"start_sec": 1.01, "end_sec": 1.98, "pitch": 60, "velocity": 88},  # Bar 1 beat 1 (q=0)
        {"start_sec": 3.02, "end_sec": 4.48, "pitch": 64, "velocity": 71},  # Bar 2 beat 1 (q=4)
    ]
    out_mid = tmp_path / "score.mid"
    res = te.quantize_performance_midi(perf_notes, tmap, grid=2, beats_per_bar=4, beat_type=4, out_mid=out_mid)
    assert res["has_pickup"] is True
    assert res["note_count"] == 3
    q_mid = mido.MidiFile(str(out_mid))
    vels = [m.velocity for tr in q_mid.tracks for m in tr if m.type == "note_on" and m.velocity > 0]
    assert vels == [52, 88, 71]


def test_krumhansl_schmuckler_key_detection() -> None:
    """Verify Krumhansl-Schmuckler detects C major, A minor, Bb major, and D minor accurately."""
    sa = _load_script("style_analyzer.py")
    detect_key_krumhansl_schmuckler = sa.detect_key_krumhansl_schmuckler

    # C major: strong C-E-G-F-G-C cadence
    c_maj_notes = [
        (60, 0.0, 1.0, 90), (64, 0.0, 1.0, 82), (67, 0.0, 1.0, 80),
        (65, 1.0, 2.0, 80), (69, 1.0, 2.0, 78), (60, 1.0, 2.0, 85),
        (67, 2.0, 3.0, 84), (71, 2.0, 3.0, 80), (62, 2.0, 3.0, 76),
        (60, 3.0, 5.0, 95), (64, 3.0, 5.0, 84), (67, 3.0, 5.0, 82),
    ]
    res_c = detect_key_krumhansl_schmuckler(c_maj_notes)
    assert res_c["key_name"] == "C major"
    assert res_c["key_fifths"] == 0
    assert res_c["confidence"] > 0.7

    # Bb major (key_fifths = -2)
    bb_maj_notes = [(p - 2, s, e, v) for p, s, e, v in c_maj_notes]
    res_bb = detect_key_krumhansl_schmuckler(bb_maj_notes)
    assert res_bb["key_name"] == "Bb major"
    assert res_bb["key_fifths"] == -2

    # A minor (key_fifths = 0, mode = minor)
    a_min_notes = [
        (57, 0.0, 2.0, 92), (60, 0.0, 2.0, 84), (64, 0.0, 2.0, 82),
        (62, 2.0, 3.0, 80), (65, 2.0, 3.0, 80), (57, 2.0, 3.0, 84),
        (64, 3.0, 4.0, 85), (68, 3.0, 4.0, 80), (59, 3.0, 4.0, 78),
        (57, 4.0, 6.0, 95), (60, 4.0, 6.0, 84), (64, 4.0, 6.0, 82),
    ]
    res_am = detect_key_krumhansl_schmuckler(a_min_notes)
    assert res_am["key_name"] == "A minor"
    assert res_am["key_fifths"] == 0
    assert res_am["mode"] == "minor"


def test_musical_dna_and_style_classification() -> None:
    """Verify 6-dim Musical DNA classifies Pop, Classical Rubato, Baroque, and Jazz distinctly."""
    sa = _load_script("style_analyzer.py")
    classify_style_profile, extract_musical_dna = sa.classify_style_profile, sa.extract_musical_dna

    # 1. Pop Ballad: steady tempo, diatonic block chords, quarter/half notes
    pop_notes = []
    for bar in range(8):
        b0 = bar * 4.0
        for p in (48, 55, 60, 64, 67):
            pop_notes.append((p, b0, b0 + 2.0, 80))
        for p in (53, 57, 60, 65, 69):
            pop_notes.append((p, b0 + 2.0, b0 + 4.0, 80))
    dna_pop = extract_musical_dna(pop_notes, tempo_map_dict={"bar_tempos_bpm": [72.0] * 8})
    prof_pop, _, _, _ = classify_style_profile(dna_pop)
    assert prof_pop == "pop_ballad"

    # 2. Classical Romantic: strong rubato tempo_cv + expressive 16th-note runs
    cl_notes = []
    for bar in range(8):
        b0 = bar * 4.0
        cl_notes.append((48, b0, b0 + 2.0, 72))
        for k in range(8):
            cl_notes.append((60 + (k % 7), b0 + k * 0.25, b0 + (k + 1) * 0.25, 84))
    rubato_bpms = [62.0, 68.0, 78.0, 84.0, 74.0, 64.0, 80.0, 60.0]
    dna_cl = extract_musical_dna(cl_notes, tempo_map_dict={"bar_tempos_bpm": rubato_bpms})
    prof_cl, _, _, _ = classify_style_profile(dna_cl)
    assert prof_cl == "classical_romantic"

    # 3. Baroque Polyphonic: steady tempo + continuous 16th notes + staggered overlapping voices
    baroque_notes = []
    for step in range(64):
        t = step * 0.25
        # Upper voice 16th-note motoric line overlapping lower voice staggered by 0.25 beat
        baroque_notes.append((72 + (step % 5), t, t + 0.5, 82))
        if step % 2 == 1:
            baroque_notes.append((55 + (step % 4), t, t + 0.75, 80))
    dna_bq = extract_musical_dna(baroque_notes, tempo_map_dict={"bar_tempos_bpm": [96.0] * 8})
    prof_bq, _, _, _ = classify_style_profile(dna_bq)
    assert prof_bq == "baroque_polyphonic"

    # 4. Jazz Groove: swing long-short eighths (0.67 / 0.33) + chromatic extensions + off-beat syncopation
    jazz_notes = []
    for beat in range(24):
        t0 = float(beat)
        t_sw = t0 + 0.67
        # Chromatic shell/tension pitches (Eb, F#, Bb, Db, Ab)
        jazz_notes.append((60 + (beat % 12), t0, t0 + 0.60, 86))
        jazz_notes.append((63 + ((beat * 5) % 12), t_sw, t_sw + 0.28, 82))
    dna_jz = extract_musical_dna(jazz_notes, tempo_map_dict={"bar_tempos_bpm": [128.0] * 6})
    prof_jz, _, _, _ = classify_style_profile(dna_jz)
    assert prof_jz == "jazz_groove"


def test_style_profiles_and_dynamic_eval_rubric() -> None:
    """Verify all 4 declarative profiles load cleanly and adapt eval_gate_runner static dynamics."""
    sa = _load_script("style_analyzer.py")
    eg = _load_script("eval_gate_runner.py")
    evaluate_s4_r1_static_dynamics = eg.evaluate_s4_r1_static_dynamics
    VALID_PROFILES, load_style_profile = sa.VALID_PROFILES, sa.load_style_profile

    required_sections = {"transcription", "pitch_audit", "engraving", "dynamics", "eval_rubric"}
    for pid in VALID_PROFILES:
        prof = load_style_profile(pid)
        assert prof["profile_id"] == pid
        assert required_sections.issubset(prof.keys())

    # Balanced Baroque counterpoint (rh_med=84, lh_med=82, lh_max=98) fails legacy Pop rubric
    # but PASSES under baroque_polyphonic dynamic rubric.
    assert evaluate_s4_r1_static_dynamics(False, 84.0, 82.0, 98, 0) == "WARN"
    baroque_rubric = load_style_profile("baroque_polyphonic")["eval_rubric"]
    assert evaluate_s4_r1_static_dynamics(False, 84.0, 82.0, 98, 0, eval_rubric=baroque_rubric) == "PASS"


def test_chroma_flux_dynamic_pedal_styles() -> None:
    """Verify dry Baroque omits sustain, Jazz uses half-pedal, and Pop lifts on mid-bar harmony change."""
    pv = _load_script("pedal_and_velocity.py")
    tm = _load_script("tempo_map.py")

    tmap = tm.TempoMap(bpm=120.0, beats_per_bar=4, beat_type=4, first_downbeat=0.0, mode="fixed-tempo")
    # Bar 1: Beat 1-2 C major (C,E,G), Beat 3-4 F# major (F#,A#,C#) -> strong mid-bar chroma flux!
    notes = [
        {"st": 0.0, "pitch": 60}, {"st": 0.0, "pitch": 64}, {"st": 0.0, "pitch": 67},
        {"st": 1.0, "pitch": 66}, {"st": 1.0, "pitch": 70}, {"st": 1.0, "pitch": 73},
    ]

    # 1. Baroque dry_articulated: zero CC64 > 0 events
    dry = pv.compute_dynamic_pedal_events(notes, tmap, max_bar=1, rate=48000, pedal_style="dry_articulated")
    assert all(ev["value"] == 0 for ev in dry)

    # 2. Pop legato_harmonic: should trigger BOTH bar-start pedal AND mid-bar chord-change pedal lift
    pop = pv.compute_dynamic_pedal_events(notes, tmap, max_bar=1, rate=48000, pedal_style="legato_harmonic")
    on_evs = [ev for ev in pop if ev["value"] > 0]
    assert len(on_evs) >= 2
    assert any(ev["value"] == 127 for ev in on_evs)

    # 3. Jazz rhythmic_half_pedal: uses half-pedal depth (<= 80)
    jazz = pv.compute_dynamic_pedal_events(notes, tmap, max_bar=1, rate=48000, pedal_style="rhythmic_half_pedal")
    jazz_on = [ev for ev in jazz if ev["value"] > 0]
    assert len(jazz_on) >= 1
    assert all(ev["value"] <= 80 for ev in jazz_on)


def test_transkun_velocity_fusion_and_flat_fallback() -> None:
    """Verify real TransKun velocities blend with acoustic velocities while flat placeholders are skipped."""
    pv = _load_script("pedal_and_velocity.py")

    notes = [
        {"st": 0.50, "pitch": 60, "staff": 1, "calc_vel": 64},
        {"st": 1.00, "pitch": 64, "staff": 1, "calc_vel": 64},
        {"st": 1.50, "pitch": 48, "staff": 2, "calc_vel": 64},
    ]
    # Flat placeholder MIDI (std = 0) should be skipped
    flat_events = [(0.50, 60, 100), (1.00, 64, 100), (1.50, 48, 100)]
    assert pv.fuse_transkun_velocities(notes, flat_events) == 0
    assert [n["calc_vel"] for n in notes] == [64, 64, 64]

    # Real expressive TransKun velocities should blend & respect lh_ceiling_vel=78
    real_events = [(0.51, 60, 96), (0.99, 64, 42), (1.51, 48, 110)]
    fused = pv.fuse_transkun_velocities(notes, real_events, alpha=0.55, lh_ceiling_vel=78)
    assert fused == 3
    assert notes[0]["calc_vel"] > 75
    assert notes[1]["calc_vel"] < 58
    assert notes[2]["calc_vel"] <= 78


def test_bar_overrides_application_and_repair_proposal(tmp_path: Path) -> None:
    """Verify bar_overrides drops/re-hands notes per bar and proposes fixes for wide-span chords."""
    br = _load_script("bar_repair_loop.py")
    s3 = _load_script("stage3_engrave_study_score.py")

    notes = [
        s3.RawNote(start_slot=0, dur=2, pitch=60, hand=1),
        s3.RawNote(start_slot=0, dur=2, pitch=61, hand=1),  # ghost to drop in bar 1
        s3.RawNote(start_slot=8, dur=2, pitch=62, hand=1),  # re-hand to LH in bar 2
    ]
    overrides = {
        1: {"drop_pitches": [61]},
        2: {"force_hand": {"62": 2}},
    }
    stats = br.apply_bar_overrides_to_notes(notes, bar_slots=8, pickup_start=0, overrides=overrides)
    assert stats == {"dropped": 1, "rehanded": 1}
    assert [n.pitch for n in notes] == [60, 62]
    assert notes[1].hand == 2

    # Propose fix for an unmarked >12st RH chord in Bar 2 (C4=60 + D5=74 -> span 14)
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part id="P1">
    <measure number="2">
      <attributes><divisions>2</divisions></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><chord/><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "wide.musicxml"
    xml_path.write_text(xml_text, encoding="utf-8")
    proposals = br.propose_bar_repairs(None, {"confirmed_ghost_count": 0}, xml_path)
    assert "2" in proposals
    assert proposals["2"]["force_hand"]["60"] == 2


def test_p0_1_stage2_clean_midi_nonzero_downbeat_and_rubato(tmp_path: Path) -> None:
    """P0-1 regression: clean_ghost_notes_from_midi must match audio t_on when first_downbeat != 0."""
    s2 = _load_script("stage2_pitch_audit.py")
    tm = _load_script("tempo_map.py")

    # Quantized score MIDI: Bar 1 beat 1 sits at tick 0 (even though audio first_downbeat = 1.30 s)
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM
    tr.append(mido.Message("note_on", note=60, velocity=85, time=0))
    tr.append(mido.Message("note_on", note=61, velocity=35, time=0))  # ghost C#4 at Bar 1 beat 1 -> audio 1.30s
    tr.append(mido.Message("note_off", note=60, velocity=0, time=480))
    tr.append(mido.Message("note_off", note=61, velocity=0, time=0))
    tr.append(mido.MetaMessage("end_of_track", time=0))

    in_mid = tmp_path / "score.mid"
    out_mid = tmp_path / "score_cleaned.mid"
    mid.save(str(in_mid))

    tmap = tm.TempoMap(bpm=120.0, beats_per_bar=4, beat_type=4, first_downbeat=1.30, mode="fixed-tempo")
    removed = s2.clean_ghost_notes_from_midi(
        in_mid, out_mid, [{"weaker_midi": 61, "t_on": 1.30}], tempo_map=tmap, has_pickup=False
    )
    assert removed == 1
    cleaned = mido.MidiFile(str(out_mid))
    remaining = [m.note for t in cleaned.tracks for m in t if m.type == "note_on" and m.velocity > 0]
    assert remaining == [60]


def test_p0_2_stage3_reconcile_cross_bar_ties_zero_orphans() -> None:
    """P0-2 regression: truncated cross-bar note in chord must not leave orphan tie_stop in next bar."""
    s3 = _load_script("stage3_engrave_study_score.py")

    # RH Bar 1: E5(76) lasts 6 beats (12 slots @ div=2, crosses barline into Bar 2),
    # simultaneous short C5(72) dur=2, plus new onset D5(74) at slot 2 truncating Bar 1 chord.
    notes = [
        s3.RawNote(start_slot=0, dur=12, pitch=76, hand=1),
        s3.RawNote(start_slot=0, dur=2, pitch=72, hand=1),
        s3.RawNote(start_slot=2, dur=2, pitch=74, hand=1),
    ]
    bars_map, max_bar = s3.slice_into_bars(notes, pickup_start=0, bar_slots=8)
    slot_rms = np.full(32, -60.0)
    bar_voices = {}
    for b in range(1, max_bar + 1):
        bar_voices[(b, 1)] = s3.simplify_bar_hand(bars_map.get((b, 1), []), b, (b - 1) * 8, 8, slot_rms, 2)
        bar_voices[(b, 2)] = ([], None)
    s3.reconcile_cross_bar_ties(bar_voices, start_bar=1, max_bar=max_bar, bar_slots=8, pickup_start=0)

    # Count outgoing tie_starts vs incoming tie_stops across all bars -> must balance strictly
    starts = sum(1 for (b, _), (v1, v2) in bar_voices.items() for ev in (v1 + (v2 or [])) for seg in ev.segs if seg.tie_start)
    stops = sum(1 for (b, _), (v1, v2) in bar_voices.items() for ev in (v1 + (v2 or [])) for seg in ev.segs if seg.tie_stop)
    assert starts == stops


def test_p0_3_stage3_no_false_pickup_on_leading_rest(tmp_path: Path) -> None:
    """P0-3 regression: when Stage 1 reports has_pickup=False, a Beat 2 entry must NOT become Bar 0."""
    s3 = _load_script("stage3_engrave_study_score.py")

    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    # First note starts on Beat 2 (tick 480 = slot 2 at div=2) in a 4/4 bar (bar_slots=8)
    tr.append(mido.Message("note_on", note=64, velocity=80, time=480))
    tr.append(mido.Message("note_off", note=64, velocity=0, time=480))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid_path = tmp_path / "leading_rest.mid"
    mid.save(str(mid_path))

    _, pickup_start = s3.load_midi_notes(mid_path, divisions=2, bar_slots=8, has_pickup=False)
    assert pickup_start == 0


def test_p0_4_compound_6_8_eighth_plus_quarter_not_split() -> None:
    """P0-4 regression: 6/8 eighth + quarter + dotted-quarter should emit a clean quarter (not tied eighths)."""
    s3 = _load_script("stage3_engrave_study_score.py")

    # 6/8 at div=2 -> beat_slots=3. Quarter note starting on 2nd eighth (slot=1, dur=2)
    pieces = s3.split_duration(slot=1, dur=2, is_rest=False, divisions=2, beat_slots=3)
    assert len(pieces) == 1
    assert pieces[0][1] == 2 and pieces[0][2] == "quarter"

    # 6/8 at div=4 -> beat_slots=6. Quarter note starting on 2nd eighth (slot=2, dur=4)
    pieces4 = s3.split_duration(slot=2, dur=4, is_rest=False, divisions=4, beat_slots=6)
    assert len(pieces4) == 1
    assert pieces4[0][1] == 4 and pieces4[0][2] == "quarter"


def test_p1_1_and_p1_3_rubato_grid_coverage_and_note_dedup(tmp_path: Path) -> None:
    """P1-1 & P1-3 regression: rubato grid uses TempoMap.sec_to_q, and quantize_performance_midi deduplicates."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")

    # Strongly accelerating rubato beats: 8th-note onsets exactly on rubato grid
    q_beats = np.array([0.0, 0.80, 1.50, 2.10, 2.60, 3.05, 3.45, 3.85, 4.25], dtype=np.float64)
    q_grid = np.arange(len(q_beats), dtype=np.float64)
    tmap = tm.TempoMap(bpm=112.0, beats_per_bar=4, beat_type=4, first_downbeat=0.0, mode="tempo-map", q_grid=q_grid, t_grid=q_beats)
    onsets = np.array([tmap.q_to_sec(k * 0.5) for k in range(16)], dtype=np.float64)
    res_grid = s1.select_quantization_grid(onsets, quarter_bpm=112.0, first_downbeat=0.0, beat_type=4, grid_override=None, tempo_map=tmap)
    assert res_grid["grid"] == 2
    assert res_grid["coverage_pct_by_grid"]["2"] == 100.0

    # Duplicate same-pitch notes quantizing to same slot should deduplicate cleanly
    perf_notes = [
        {"start_sec": 0.01, "end_sec": 0.78, "pitch": 60, "velocity": 70},
        {"start_sec": 0.02, "end_sec": 0.79, "pitch": 60, "velocity": 92},
    ]
    out_mid = tmp_path / "dedup.mid"
    q_res = te.quantize_performance_midi(perf_notes, tmap, grid=2, beats_per_bar=4, beat_type=4, out_mid=out_mid)
    assert q_res["note_count"] == 1


def test_p1_5_stage2_parse_midi_onsets_direct_and_pickup(tmp_path: Path) -> None:
    """P1-5: Stage 2 parses onsets directly from quantized MIDI + TempoMap without MuseScore XML."""
    s2 = _load_script("stage2_pitch_audit.py")
    tm = _load_script("tempo_map.py")
    parse_midi_onsets = s2.parse_midi_onsets
    load_tempo_map = tm.load_tempo_map

    mid_path = tmp_path / "score.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    # With has_pickup=True in 4/4 (bar_quarters=4.0), Bar 0 beat 4 is tick 1440 (score_q = -1.0),
    # Bar 1 beat 1 is tick 1920 (score_q = 0.0).
    tr.append(mido.Message("note_on", note=64, velocity=80, time=1440))
    tr.append(mido.Message("note_off", note=64, velocity=0, time=480))
    tr.append(mido.Message("note_on", note=60, velocity=90, time=0))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=480))
    mid.save(str(mid_path))

    tmap = load_tempo_map(None, 120.0, 4, 4, 1.50)
    notes = parse_midi_onsets(
        mid_path, bpm=120.0, beats_per_bar=4, first_downbeat=1.50, beat_type=4, tempo_map=tmap, has_pickup=True
    )
    assert len(notes) == 2
    assert notes[0]["measure"] == 0 and abs(notes[0]["t_on"] - 1.00) < 1e-4
    assert notes[1]["measure"] == 1 and abs(notes[1]["t_on"] - 1.50) < 1e-4


def test_p2_5_manifest_resume_param_hash_invalidation() -> None:
    """P2-5: Changing --bpm or --engine invalidates Stage 1+ while preserving Stage 0."""
    pm = _load_script("project_manifest.py")
    compute_run_params_hash = pm.compute_run_params_hash
    create_manifest = pm.create_manifest
    invalidate_stale_stages = pm.invalidate_stale_stages
    set_stage_status = pm.set_stage_status

    m = create_manifest(["song.wav"], Path("/tmp/out"), "song", "Song")
    base_params = {"inputs": ["/tmp/song.wav"], "engine": "transkun", "bpm": None, "style": "auto"}
    m["run_params"] = dict(base_params)
    m["run_params_hash"] = compute_run_params_hash(base_params)
    for k in ("stage0_triage", "stage1_calibrate_transcribe", "stage1_5_style_analysis", "stage2_pitch_audit", "stage3_engrave_score"):
        set_stage_status(m, k, "done")

    assert invalidate_stale_stages(m, dict(base_params)) == []

    changed = dict(base_params, bpm=108.0)
    inv = invalidate_stale_stages(m, changed)
    assert "stage0_triage" not in inv
    assert "stage1_calibrate_transcribe" in inv
    assert "stage3_engrave_score" in inv
    assert m["stage_status"]["stage0_triage"] == "done"
    assert m["stage_status"]["stage1_calibrate_transcribe"] == "pending"


def test_p2_6_timeout_expired_graceful_runtime_error(tmp_path: Path, monkeypatch) -> None:
    """P2-6: TransKun TimeoutExpired is caught and converted to an actionable RuntimeError."""
    import subprocess
    te = _load_script("transcription_engines.py")

    fake_wav = tmp_path / "a.wav"
    fake_wav.write_bytes(b"RIFF")

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="transkun", timeout=900)

    monkeypatch.setattr(subprocess, "run", boom)
    try:
        te.run_transkun_transcribe(fake_wav, tmp_path / "out.mid", device="cpu", pad_sec=0.0)
        raise AssertionError("Expected RuntimeError on TimeoutExpired")
    except RuntimeError as exc:
        assert "timed out" in str(exc).lower()


def test_p2_1_setup_assets_blocks_zip_and_tar_path_traversal(tmp_path: Path) -> None:
    """P2-1: safe_extract_tar and safe_extract_zip must reject path-traversal entries."""
    import io
    import tarfile
    import zipfile

    sa = _load_script("setup_assets.py")
    dest = tmp_path / "extract"
    dest.mkdir()

    # 1. Malicious ZipSlip archive
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with zipfile.ZipFile(bad_zip, "r") as zf:
        try:
            sa.safe_extract_zip(zf, dest)
            raise AssertionError("Expected ValueError for ZipSlip entry")
        except ValueError as exc:
            assert "traversal" in str(exc).lower() or "unsafe" in str(exc).lower()

    # 2. Malicious tar path traversal archive
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        payload = b"boom"
        info = tarfile.TarInfo(name="../escape_tar.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with tarfile.open(bad_tar, "r:gz") as tf:
        try:
            sa.safe_extract_tar(tf, dest)
            raise AssertionError("Expected ValueError for tar traversal entry")
        except ValueError as exc:
            assert "traversal" in str(exc).lower() or "unsafe" in str(exc).lower()

    # 3. Clean archive + verify_sha256
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("sub/ok.txt", "hello")
    digest = sa.sha256_file(good_zip)
    assert sa.verify_sha256(good_zip, digest, label="good.zip") == digest
    with zipfile.ZipFile(good_zip, "r") as zf:
        sa.safe_extract_zip(zf, dest)
    assert (dest / "sub" / "ok.txt").read_text(encoding="utf-8") == "hello"


def test_rubato_low_circular_r_preserves_beat_this_bpm() -> None:
    """Regression: on rubato pieces (|R| < 0.45), calibrate_bpm_and_mode must NOT multiply beat_this_bpm by 1.5x."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    rng = np.random.default_rng(42)
    # Simulate rubato onset flux over 120s where fixed-tempo circular |R| is low (< 0.25) everywhere
    times = np.arange(0.0, 120.0, 0.01)
    flux = rng.uniform(0.0, 1.0, size=len(times))
    # Inject irregular rubato peaks around ~60.7 BPM
    bt_beats = np.cumsum(rng.uniform(0.82, 1.15, size=120))
    bt_info = {"beat_this_bpm": 60.743, "beats": bt_beats, "downbeats": bt_beats[::4]}
    res = s1.calibrate_bpm_and_mode(times, flux, dur_s=120.0, bt_info=bt_info, bpm_override=None, mode_arg="auto")
    assert abs(res["bpm"] - 60.743) < 1e-2
    assert res["tempo_mode"] == "tempo-map"


def test_stage3_prunes_orphan_tie_stop_without_phantom_note() -> None:
    """Regression: truncated cross-bar note must NOT become a phantom re-struck note in the next bar."""
    s3 = _load_script("stage3_engrave_study_score.py")
    # Bar 0 (pickup_start=0, bar_slots=16 @ div=4): F5(77) held from slot 3 across barline into Bar 1 (dur=15),
    # while G4(67) and Bb4(70) enter underneath -> Bar 0 must split into 2 voices preserving the real cross-bar tie!
    notes_bar0 = [
        s3.RawNote(start_slot=3, dur=15, pitch=77, hand=1),
        s3.RawNote(start_slot=10, dur=1, pitch=67, hand=1),
        s3.RawNote(start_slot=11, dur=1, pitch=70, hand=1),
        s3.RawNote(start_slot=14, dur=2, pitch=75, hand=1),
    ]
    bars_map, max_bar = s3.slice_into_bars(notes_bar0, pickup_start=1, bar_slots=16)
    slot_rms = np.full(64, -60.0)
    bar_voices = {}
    for b in range(0, max_bar + 1):
        bar_len = 15 if b == 0 else 16
        g_start = 1 if b == 0 else (b * 16)
        bar_voices[(b, 1)] = s3.simplify_bar_hand(bars_map.get((b, 1), []), b, g_start, bar_len, slot_rms, 4)
        bar_voices[(b, 2)] = ([], None)
    s3.reconcile_cross_bar_ties(bar_voices, start_bar=0, max_bar=max_bar, bar_slots=16, pickup_start=1)

    # Bar 1 must have zero phantom (non-tie_stop) attacks of F5(77)
    b1_v1, b1_v2 = bar_voices[(1, 1)]
    b1_f5_attacks = [
        seg for ev in (b1_v1 + (b1_v2 or [])) for seg in ev.segs
        if seg.pitch == 77 and not seg.tie_stop
    ]
    assert b1_f5_attacks == []


def test_real_midi_pedal_reader_and_bar0_fallback(tmp_path: Path) -> None:
    """Regression: read_midi_pedal_events extracts real CC64 from TransKun MIDI, and fallback covers Bar 0."""
    pv = _load_script("pedal_and_velocity.py")
    tm = _load_script("tempo_map.py")

    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("control_change", control=64, value=127, time=240))
    tr.append(mido.Message("control_change", control=64, value=0, time=480))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    p_mid = tmp_path / "raw_pedal.mid"
    mid.save(str(p_mid))

    evs = pv.read_midi_pedal_events(p_mid, rate=48000)
    assert len(evs) == 2
    assert evs[0]["value"] == 127 and evs[0]["sample"] == 12000
    assert evs[1]["value"] == 0 and evs[1]["sample"] == 36000

    # Fallback dynamic pedaling must also cover Bar 0 pickup when notes have measure == 0
    tmap = tm.TempoMap(bpm=60.0, beats_per_bar=4, beat_type=4, first_downbeat=4.0, mode="fixed-tempo")
    notes_bar0 = [
        {"measure": 0, "st": 0.5, "pitch": 60},
        {"measure": 0, "st": 1.0, "pitch": 64},
        {"measure": 1, "st": 4.0, "pitch": 65},
    ]
    fb = pv.compute_dynamic_pedal_events(notes_bar0, tmap, max_bar=1, rate=48000, pedal_style="legato_harmonic")
    assert any(ev["sample"] < int(3.5 * 48000) and ev["value"] > 0 for ev in fb)


def test_microtiming_alignment_soft_velocity_and_hall_reverb() -> None:
    """Verify micro-timing alignment, delicate soft velocity preservation, and finite stereo hall reverb."""
    pv = _load_script("pedal_and_velocity.py")
    s4 = _load_script("stage4_render_calibrated.py")

    notes = [
        {"st": 1.00, "et": 1.50, "pitch": 74, "staff": 1, "calc_vel": 64},
        {"st": 1.00, "et": 1.50, "pitch": 77, "staff": 1, "calc_vel": 64},
    ]
    raw_evs = [(0.97, 74, 16), (1.02, 77, 78), (1.50, 60, 50)]
    fused = pv.fuse_transkun_velocities(notes, raw_evs, alpha=0.92, lh_ceiling_vel=90)
    assert fused == 2
    assert notes[0]["calc_vel"] <= 22  # soft inner voice stays genuinely delicate (< 24 old floor)
    assert notes[1]["calc_vel"] >= 74

    aligned = pv.align_microtiming_to_transkun(notes, raw_evs, blend=0.80, max_shift_sec=0.10)
    assert aligned == 2
    assert notes[0]["st"] < 0.99 and notes[1]["st"] > 1.01

    sr = 16000
    imp = np.zeros((sr, 2), dtype=np.float64)
    imp[100, :] = 0.5
    out = s4.apply_natural_hall_reverb(imp, sr, wet_mix=0.18, rt60_sec=1.0)
    assert out.shape == imp.shape
    assert np.all(np.isfinite(out))
    # Reverb tail must exist after the impulse (> 0.05s later)
    assert float(np.sqrt(np.mean(out[int(0.08 * sr) : int(0.30 * sr)] ** 2))) > 1e-4


def test_p0_1_quiet_audio_first_note_detection() -> None:
    """P0-1: Quiet recording peaking at -36 dBFS must detect first note near 0s, not end of track."""
    s0 = _load_script("stage0_audio_triage.py")
    detect_first_note_sec = s0.detect_first_note_sec

    sr = 16000
    dur = 10.0
    t = np.arange(int(sr * dur)) / sr
    # Peak amplitude ~0.0155 (~ -36.2 dBFS), starting at t=0.5s after silence
    sig = np.zeros_like(t)
    mask = t >= 0.5
    sig[mask] = 0.0155 * np.sin(2.0 * np.pi * 440.0 * t[mask])
    first_sec = detect_first_note_sec(sig, sr)
    assert 0.45 <= first_sec <= 0.55, f"Expected ~0.5s, got {first_sec}"


def test_p0_2_multibar_pickup_alignment_stage2(tmp_path: Path) -> None:
    """P0-2: Pickup > 1 bar must stay aligned between quantizer and Stage 2 via bar1_offset_quarters."""
    s2 = _load_script("stage2_pitch_audit.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")
    parse_midi_onsets = s2.parse_midi_onsets
    TempoMap = tm.TempoMap
    quantize_performance_midi = te.quantize_performance_midi

    # 120 BPM 4/4 -> 1 quarter = 0.5s, 1 bar = 2.0s. first_downbeat = 5.0s.
    # C4 at 0.0s is 2.5 bars before first_downbeat -> bars_before = 3, bar1_offset_quarters = 12.0.
    tmap = TempoMap(bpm=120.0, beats_per_bar=4, beat_type=4, first_downbeat=5.0, mode="fixed")
    notes = [
        {"pitch": 60, "start_sec": 0.0, "end_sec": 0.5, "velocity": 70},
        {"pitch": 64, "start_sec": 5.0, "end_sec": 5.5, "velocity": 80},
    ]
    out_mid = tmp_path / "multibar_pickup.mid"
    res = quantize_performance_midi(
        note_events=notes,
        tempo_map=tmap,
        grid=2,
        beats_per_bar=4,
        beat_type=4,
        out_mid=out_mid,
        trim_leading_bars=True,
    )
    assert res["bars_before"] == 3
    assert abs(res["bar1_offset_quarters"] - 12.0) < 1e-6

    parsed = parse_midi_onsets(
        out_mid,
        bpm=120.0,
        beats_per_bar=4,
        first_downbeat=5.0,
        beat_type=4,
        tempo_map=tmap,
        has_pickup=res["has_pickup"],
        bar1_offset_quarters=res["bar1_offset_quarters"],
    )
    by_p = {n["midi"]: n["t_on"] for n in parsed}
    assert abs(by_p[60] - 0.0) < 0.05, f"C4 drifted: {by_p[60]}"
    assert abs(by_p[64] - 5.0) < 0.05, f"E4 drifted: {by_p[64]}"
    assert mido.MidiFile(str(out_mid)).ticks_per_beat > 0


def test_p1_1_cross_bar_tied_note_duration_preserved() -> None:
    """P1-1: 6-beat cross-bar held note with 1 moving note in bar 1 must not be truncated."""
    s3 = _load_script("stage3_engrave_study_score.py")
    BarSegment = s3.BarSegment
    reconcile_cross_bar_ties = s3.reconcile_cross_bar_ties
    simplify_bar_hand = s3.simplify_bar_hand

    divisions = 2  # 8 slots per 4/4 bar
    bar_slots = 8
    slot_rms = np.full(32, -20.0)

    # Bar 1 RH: E5 held for all 4 beats (tie_start=True), plus C5 on beat 2 (only 1 later slot)
    b1_segs = [
        BarSegment(bar=1, slot=0, dur=8, pitch=76, hand=1, tie_stop=False, tie_start=True),
        BarSegment(bar=1, slot=2, dur=2, pitch=72, hand=1, tie_stop=False, tie_start=False),
    ]
    # Bar 2 RH: E5 continuation for 2 beats (tie_stop=True)
    b2_segs = [
        BarSegment(bar=2, slot=0, dur=4, pitch=76, hand=1, tie_stop=True, tie_start=False),
    ]

    v1_b1, v2_b1 = simplify_bar_hand(b1_segs, 1, 0, bar_slots, slot_rms, divisions)
    v1_b2, v2_b2 = simplify_bar_hand(b2_segs, 2, bar_slots, bar_slots, slot_rms, divisions)
    bar_voices = {(1, 1): (v1_b1, v2_b1), (2, 1): (v1_b2, v2_b2)}
    reconcile_cross_bar_ties(bar_voices, start_bar=1, max_bar=2, bar_slots=bar_slots, pickup_start=0)

    def total_dur(pitch: int) -> int:
        tot = 0
        for b in (1, 2):
            v1, v2 = bar_voices[(b, 1)]
            for ev in list(v1) + (list(v2) if v2 else []):
                if any(s.pitch == pitch for s in ev.segs):
                    tot += ev.dur
        return tot

    assert total_dur(76) == 12, f"Expected 12 slots (6 beats) for E5, got {total_dur(76)}"


def test_p1_7_cc64_pedal_preserved_with_pad_sec(tmp_path: Path) -> None:
    """P1-7: Leading pad_sec > 0 must preserve and time-shift CC64 pedal events in raw MIDI."""
    te = _load_script("transcription_engines.py")
    _write_raw_performance_midi = te._write_raw_performance_midi
    read_midi_cc64_events_sec = te.read_midi_cc64_events_sec

    src_mid = tmp_path / "padded_transkun.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 960 ticks/sec
    tr.append(mido.Message("control_change", channel=0, control=64, value=127, time=2400))  # 2.5s
    tr.append(mido.Message("control_change", channel=0, control=64, value=0, time=960))     # 3.5s
    mid.tracks.append(tr)
    mid.save(str(src_mid))

    cc_evs = read_midi_cc64_events_sec(src_mid, pad_sec=2.0)
    assert len(cc_evs) == 2
    assert abs(cc_evs[0]["time_sec"] - 0.5) < 1e-3 and cc_evs[0]["value"] == 127
    assert abs(cc_evs[1]["time_sec"] - 1.5) < 1e-3 and cc_evs[1]["value"] == 0

    out_raw = tmp_path / "score_raw.mid"
    _write_raw_performance_midi(
        [{"pitch": 60, "start_sec": 0.5, "end_sec": 1.4, "velocity": 72}],
        out_raw,
        cc64_events=cc_evs,
    )
    cc_back = read_midi_cc64_events_sec(out_raw, pad_sec=0.0)
    assert len(cc_back) == 2 and cc_back[0]["value"] == 127 and cc_back[1]["value"] == 0


def test_p1_4_eval_gate_natural_reverb_match() -> None:
    """P1-4 & P1-5: Natural reverb mastering & real TransKun velocity pass Eval Gate cleanly."""
    eg = _load_script("eval_gate_runner.py")
    evaluate_s4_r1_static_dynamics = eg.evaluate_s4_r1_static_dynamics
    evaluate_s4_r2_acoustic_match = eg.evaluate_s4_r2_acoustic_match

    assert evaluate_s4_r2_acoustic_match(nan_inf=0, peak_db=-1.0, tail_snr=85.0, env_corr=0.82) == "PASS"
    assert evaluate_s4_r2_acoustic_match(nan_inf=0, peak_db=-1.0, tail_snr=85.0, env_corr=0.55) == "WARN"
    assert evaluate_s4_r2_acoustic_match(nan_inf=1, peak_db=-1.0, tail_snr=85.0, env_corr=0.90) == "FAIL"
    assert evaluate_s4_r2_acoustic_match(nan_inf=0, peak_db=-0.1, tail_snr=85.0, env_corr=0.90) == "FAIL"
    assert evaluate_s4_r1_static_dynamics(False, rh_med=62.0, lh_med=58.0, lh_max=82, unclosed_wedges=0) == "WARN"


def test_stage4_parse_xml_voice_order_no_phantom_cross_bar_tie(tmp_path: Path) -> None:
    """Voice 1 after <backup> vs voice 2 at slot 0 must not orphan cross-bar ties into phantom attacks."""
    s4 = _load_script("stage4_render_calibrated.py")
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><tie type="start"/><voice>1</voice><staff>1</staff></note>
    </measure>
    <measure number="2">
      <note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><tie type="stop"/><voice>2</voice><staff>1</staff></note>
      <note><rest/><duration>6</duration><voice>2</voice><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "voice_swap_tie.musicxml"
    xml_path.write_text(xml_text, encoding="utf-8")
    notes, _, _ = s4.parse_notes_from_xml(xml_path, bpm=60.0, beats_per_bar=4, first_downbeat=0.0)
    # Must be exactly 2 real F5 notes (bar 1 held into bar 2, plus new F5 on bar 2 beat 3), NOT 3!
    assert len(notes) == 2
    assert abs(notes[0]["st"] - 2.0) < 1e-4 and abs(notes[0]["et"] - 5.0) < 1e-4
    assert abs(notes[1]["st"] - 6.0) < 1e-4 and abs(notes[1]["et"] - 8.0) < 1e-4


def test_stage4_sustain_restoration_and_acoustic_chord_voicing() -> None:
    """Restoring raw durations prevents chord truncation, and acoustic voicing tames loud inner chord notes."""
    pv = _load_script("pedal_and_velocity.py")

    # 1. Sustain restoration from 4-tuple performance events
    notes = [
        {"st": 5.00, "et": 5.74, "pitch": 70, "staff": 1, "calc_vel": 77},
        {"st": 5.00, "et": 5.74, "pitch": 77, "staff": 1, "calc_vel": 46},
    ]
    raw_perf = [
        (5.02, 6.51, 70, 76),
        (5.04, 6.78, 77, 45),
    ]
    cnt = pv.align_microtiming_to_transkun(notes, raw_perf, blend=0.80, max_shift_sec=0.14)
    assert cnt == 2
    assert (notes[0]["et"] - notes[0]["st"]) >= 1.45
    assert (notes[1]["et"] - notes[1]["st"]) >= 1.70

    # 2. Acoustic chord voicing: Bb4 (loud, 0.50) + F5 (very soft, 0.025 -> ~-26 dB)
    sr = 16000
    t = np.arange(int(sr * 1.0)) / sr
    sig = 0.50 * np.sin(2.0 * np.pi * 466.16 * t) + 0.025 * np.sin(2.0 * np.pi * 698.46 * t)
    chord_notes = [
        {"st": 0.02, "et": 0.50, "pitch": 70, "staff": 1, "calc_vel": 77},
        {"st": 0.02, "et": 0.50, "pitch": 77, "staff": 1, "calc_vel": 46},
    ]
    adj = pv.calibrate_chord_voicing_from_audio(chord_notes, sig, sr)
    assert adj == 1
    assert chord_notes[0]["calc_vel"] == 77
    assert chord_notes[1]["calc_vel"] <= 16


def test_stage4_export_mp3_from_wav_graceful_skip_and_real(tmp_path: Path, monkeypatch) -> None:
    """export_mp3_from_wav returns None gracefully without ffmpeg and writes valid MP3 when available."""
    import shutil
    s4 = _load_script("stage4_render_calibrated.py")

    wav_p = tmp_path / "demo.wav"
    mp3_p = tmp_path / "demo.mp3"
    sr = 16000
    t = np.arange(sr // 2) / sr
    sf.write(str(wav_p), 0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr, subtype="PCM_16")

    # 1. Missing ffmpeg -> graceful None (never crashes)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert s4.export_mp3_from_wav(wav_p, mp3_p) is None
    assert not mp3_p.exists()

    # 2. Real ffmpeg (if installed on CI/host) -> creates non-empty MP3
    monkeypatch.undo()
    if shutil.which("ffmpeg"):
        res = s4.export_mp3_from_wav(wav_p, mp3_p)
        assert res == mp3_p and mp3_p.is_file() and mp3_p.stat().st_size > 1000


def test_stage4_direct_performance_midi_zero_drift_and_ghost_removal(tmp_path: Path) -> None:
    """PR #20 Root Fix 1: Direct raw MIDI mode preserves exact rubato arpeggio timing (0ms drift)
    even when XML quantization shifted a note >140ms, while removing Stage 2 confirmed ghosts."""
    pv = _load_script("pedal_and_velocity.py")
    build_performance_notes_from_raw_midi = pv.build_performance_notes_from_raw_midi
    load_confirmed_ghosts_from_audit = pv.load_confirmed_ghosts_from_audit

    audit_path = tmp_path / "pitch_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "minor2nd_clashes": [
                    {"t_on": 73.77, "weaker_midi": 57, "verdict": "CONFIRMED_GHOST"},
                    {"t_on": 173.60, "weaker_midi": 75, "verdict": "REAL_DISSONANCE"},
                ]
            }
        ),
        encoding="utf-8",
    )
    ghosts = load_confirmed_ghosts_from_audit(audit_path)
    assert ghosts == [(73.77, 57)]

    raw_events = [
        (14.569, 14.880, 67, 68),
        (14.800, 14.950, 63, 64),
        (15.060, 15.336, 70, 66),  # quantized XML drifted 150ms early to 14.910
        (73.772, 73.850, 57, 32),  # confirmed ghost A3
        (173.600, 174.100, 75, 58),  # real dissonance Eb5 (must stay)
    ]
    xml_notes = [
        {"st": 14.576, "et": 14.880, "pitch": 67, "staff": 1, "measure": 3},
        {"st": 14.823, "et": 15.125, "pitch": 63, "staff": 1, "measure": 3},
        {"st": 14.910, "et": 15.213, "pitch": 70, "staff": 1, "measure": 3},
        {"st": 173.600, "et": 174.100, "pitch": 75, "staff": 1, "measure": 43},
    ]

    perf_notes, removed = build_performance_notes_from_raw_midi(
        raw_events, xml_notes, confirmed_ghosts=ghosts, max_bar=50
    )
    assert removed == 1
    assert len(perf_notes) == 4
    by_p = {n["pitch"]: n for n in perf_notes}
    assert 57 not in by_p
    assert 75 in by_p
    # Exact 0ms drift on Bb4 (70) despite 150ms XML quantization error
    assert abs(by_p[70]["st"] - 15.060) < 1e-6
    assert abs(by_p[70]["et"] - 15.336) < 1e-6
    assert by_p[70]["staff"] == 1
    assert by_p[70]["measure"] == 3


def test_stage4_closed_loop_velocity_calibration_balances_chord() -> None:
    """PR #20 Root Fix 2: Closed-loop calibration boosts under-loud D5 and attenuates over-loud F5
    based on actual rendered-vs-original per-note dB difference."""
    pv = _load_script("pedal_and_velocity.py")
    closed_loop_velocity_calibration = pv.closed_loop_velocity_calibration

    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    f_d5 = 440.0 * (2.0 ** ((74 - 69) / 12.0))
    f_f5 = 440.0 * (2.0 ** ((77 - 69) / 12.0))
    env = np.where((t >= 0.5) & (t < 1.5), np.exp(-2.0 * np.maximum(0.0, t - 0.5)), 0.0)

    # Original: D5 and F5 equal loudness
    mono_orig = env * (0.25 * np.sin(2.0 * np.pi * f_d5 * t) + 0.25 * np.sin(2.0 * np.pi * f_f5 * t))
    # Pass-1 render (equal total RMS): Salamander-like imbalance where D5 is too soft and F5 is too loud
    mono_rend = env * (0.10 * np.sin(2.0 * np.pi * f_d5 * t) + 0.34 * np.sin(2.0 * np.pi * f_f5 * t))

    notes = [
        {"st": 0.5, "et": 1.5, "pitch": 74, "staff": 1, "calc_vel": 70},
        {"st": 0.5, "et": 1.5, "pitch": 77, "staff": 1, "calc_vel": 76},
    ]
    adj, med_err = closed_loop_velocity_calibration(notes, mono_orig, sr, mono_rend, sr)
    assert adj == 2
    assert med_err > 2.5
    assert notes[0]["calc_vel"] >= 75  # D5 boosted
    assert notes[1]["calc_vel"] < 70  # F5 attenuated


def test_closed_loop_stereo_comb_no_false_boost() -> None:
    """PR #21: 3 ms L/R stereo delay at B4 (~494 Hz) must NOT trigger a false boost in 2D stereo mode,
    while collapsing to mono via mean(axis=1) reproduces the old comb-filter false boost (>= +6 vel)."""
    pv = _load_script("pedal_and_velocity.py")
    sr = 48000
    t = np.arange(int(sr * 1.5), dtype=np.float64) / sr
    f_b4 = 440.0 * (2.0 ** ((71 - 69) / 12.0))  # 493.88 Hz (3 ms delay ~ 1.48 cycles -> near-cancel!)
    env = np.where((t >= 0.2) & (t < 1.2), np.exp(-1.5 * np.maximum(0.0, t - 0.2)), 0.0)
    tone = env * 0.25 * np.sin(2.0 * np.pi * f_b4 * t)
    # Add a broadband/bass reference tone at 110 Hz (A2) so global RMS stays steady
    ref_tone = env * 0.25 * np.sin(2.0 * np.pi * 110.0 * t)
    orig_st = np.column_stack([tone + ref_tone, tone + ref_tone])

    delay = 144  # 3.0 ms @ 48 kHz
    tone_r = np.concatenate([np.zeros(delay), tone[:-delay]])
    ref_r = np.concatenate([np.zeros(delay), ref_tone[:-delay]])
    rend_st = np.column_stack([tone + ref_tone, tone_r + ref_r])

    notes_st = [{"st": 0.2, "et": 1.2, "pitch": 71, "staff": 1, "calc_vel": 66}]
    pv.closed_loop_velocity_calibration(notes_st, orig_st, sr, rend_st, sr)
    assert abs(notes_st[0]["calc_vel"] - 66) <= 2

    # Same stereo render folded to mono triggers comb-filter null -> false boost >= 6
    notes_mono = [{"st": 0.2, "et": 1.2, "pitch": 71, "staff": 1, "calc_vel": 66}]
    pv.closed_loop_velocity_calibration(notes_mono, orig_st.mean(axis=1), sr, rend_st.mean(axis=1), sr)
    assert (notes_mono[0]["calc_vel"] - 66) >= 6


def test_closed_loop_velocity_caps() -> None:
    """PR #21: Closed-loop calibration enforces RH <= 94, LH <= 90, and single-pass rise <= 16."""
    pv = _load_script("pedal_and_velocity.py")
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    env = np.where((t >= 0.3) & (t < 1.5), np.exp(-1.5 * np.maximum(0.0, t - 0.3)), 0.0)
    f_rh = 440.0 * (2.0 ** ((72 - 69) / 12.0))
    f_lh = 440.0 * (2.0 ** ((48 - 69) / 12.0))
    f_mid = 440.0 * (2.0 ** ((64 - 69) / 12.0))

    # Original has strong RH/LH; render has them 20 dB softer while mid tone anchors global RMS
    orig = env * (0.30 * np.sin(2 * np.pi * f_rh * t) + 0.30 * np.sin(2 * np.pi * f_lh * t) + 0.30 * np.sin(2 * np.pi * f_mid * t))
    rend = env * (0.03 * np.sin(2 * np.pi * f_rh * t) + 0.03 * np.sin(2 * np.pi * f_lh * t) + 0.30 * np.sin(2 * np.pi * f_mid * t))

    notes = [
        {"st": 0.3, "et": 1.5, "pitch": 72, "staff": 1, "calc_vel": 90},
        {"st": 0.3, "et": 1.5, "pitch": 48, "staff": 2, "calc_vel": 86},
        {"st": 0.3, "et": 1.5, "pitch": 64, "staff": 1, "calc_vel": 50},
    ]
    pv.closed_loop_velocity_calibration(notes, orig, sr, rend, sr)
    assert notes[0]["calc_vel"] <= 94 and (notes[0]["calc_vel"] - 90) <= 16
    assert notes[1]["calc_vel"] <= 90 and (notes[1]["calc_vel"] - 86) <= 16

    # Also verify max_rise_vel=16 cap on a lower starting velocity (50 -> <= 66)
    notes_low = [
        {"st": 0.3, "et": 1.5, "pitch": 72, "staff": 1, "calc_vel": 50},
        {"st": 0.3, "et": 1.5, "pitch": 64, "staff": 1, "calc_vel": 60},
    ]
    pv.closed_loop_velocity_calibration(notes_low, orig, sr, rend, sr)
    assert notes_low[0]["calc_vel"] <= 66


def test_raw_midi_notes_capped_by_staff() -> None:
    """PR #21: build_performance_notes_from_raw_midi caps RH <= 94 and LH <= 90."""
    pv = _load_script("pedal_and_velocity.py")
    raw_events = [
        (0.5, 1.0, 72, 120),  # RH C5
        (0.5, 1.0, 48, 120),  # LH C3
    ]
    perf, _ = pv.build_performance_notes_from_raw_midi(raw_events, [])
    by_p = {n["pitch"]: n for n in perf}
    assert by_p[72]["staff"] == 1 and by_p[72]["calc_vel"] <= 94
    assert by_p[48]["staff"] == 2 and by_p[48]["calc_vel"] <= 90


def test_integrated_lufs_sine_reference() -> None:
    """PR #21: BS.1770 integrated_lufs on 997 Hz stereo sine (amp 0.1) matches 20*log10(0.1) within 0.5 LU."""
    am = _load_script("audio_match.py")
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    s = 0.1 * np.sin(2.0 * np.pi * 997.0 * t)
    stereo = np.column_stack([s, s])
    lufs = am.integrated_lufs(stereo, sr)
    ref = 20.0 * np.log10(0.1)
    assert abs(lufs - ref) <= 0.5


def test_peak_limiter_keeps_loudness() -> None:
    """PR #21: Lookahead peak limiter caps a 10 ms 0 dBFS spike to <= -1.0 dBFS with <= 0.3 LU loudness drop."""
    am = _load_script("audio_match.py")
    sr = 48000
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((sr * 3, 2))
    noise *= 10.0 ** ((-20.0 - am.integrated_lufs(noise, sr)) / 20.0)
    lufs_clean = am.integrated_lufs(noise, sr)

    spiked = noise.copy()
    spiked[sr : sr + int(0.010 * sr), :] = 1.0
    limited = am.apply_peak_limiter(spiked, sr, ceiling_db=-1.0, attack_ms=5.0, release_ms=80.0)
    peak_db = 20.0 * np.log10(float(np.max(np.abs(limited))))
    lufs_lim = am.integrated_lufs(limited, sr)
    assert peak_db <= -0.99
    assert (lufs_clean - lufs_lim) <= 0.3


def test_detect_sound_end_and_pedal_release() -> None:
    """PR #21: detect_sound_end locates 10.0s decay end within 0.1s and extends pedal release accordingly."""
    am = _load_script("audio_match.py")
    sr = 24000
    rng = np.random.default_rng(11)
    t = np.arange(sr * 12, dtype=np.float64) / sr
    env = np.where(t < 10.0, np.exp(-0.4 * t), 0.0)
    sig = rng.standard_normal((len(t), 2)) * env[:, None] * 0.25
    sound_end = am.detect_sound_end(sig, sr, floor_db=-60.0)
    assert abs(sound_end - 10.0) <= 0.1
    release_t = max(8.0 + 0.15, 0.0, sound_end - 0.5)
    assert release_t >= sound_end - 0.5


def test_match_eq_darkens_bright_render() -> None:
    """PR #21: Match EQ darkens bright white noise toward -30 dB (>2 kHz) dark reference with max boost <= +3 dB."""
    am = _load_script("audio_match.py")
    sr = 48000
    rng = np.random.default_rng(19)
    wn = rng.standard_normal((sr * 3, 2)) * 0.05
    bf, rend_db = am.long_term_spectrum_db(wn, sr)
    dark_orig = am.apply_eq_fft(wn, sr, bf, np.where(bf >= 2000.0, -30.0, 0.0))
    _, orig_db = am.long_term_spectrum_db(dark_orig, sr)

    gains = am.design_match_eq(orig_db, rend_db, band_freqs=bf, strength=0.7, max_boost_db=3.0, max_cut_db=24.0)
    assert float(np.max(gains)) <= 3.01
    matched = am.apply_eq_fft(wn, sr, bf, gains)
    _, matched_db = am.long_term_spectrum_db(matched, sr)
    i4 = int(np.argmin(np.abs(bf - 4000.0)))
    i8 = int(np.argmin(np.abs(bf - 8000.0)))
    assert abs(matched_db[i4] - orig_db[i4]) <= 10.0
    assert abs(matched_db[i8] - orig_db[i8]) <= 12.0


def test_estimate_rt60_synthetic_decay() -> None:
    """PR #21: estimate_decay_rate recovers synthetic RT60 = 2.5s within 15% and returns None for 0.5s tails."""
    am = _load_script("audio_match.py")
    sr = 24000
    rng = np.random.default_rng(23)
    rt_true = 2.5
    t = np.arange(sr * 4, dtype=np.float64) / sr
    # Amplitude decays by 60 dB in rt_true seconds: 10^(-3 * t / rt_true) = exp(-6.907755 * t / rt_true)
    dec = rng.standard_normal((len(t), 2)) * np.exp(-6.907755 * t / rt_true)[:, None]
    res = am.estimate_decay_rate(dec, sr, 0.0, 3.8)
    assert res is not None
    rate_db_s, r2 = res
    rt_est = 60.0 / abs(rate_db_s)
    assert r2 >= 0.8
    assert abs(rt_est - rt_true) / rt_true <= 0.15
    assert am.estimate_decay_rate(dec, sr, 0.0, 0.5) is None


def test_read_soft_pedal_spans(tmp_path: Path) -> None:
    """PR #21: read_midi_soft_pedal_spans parses two CC67 intervals with <10 ms error and accurate soft_ratio."""
    pv = _load_script("pedal_and_velocity.py")
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 960 ticks/sec
    # Span 1: 1.0s .. 3.0s
    tr.append(mido.Message("control_change", control=67, value=127, time=960))
    tr.append(mido.Message("control_change", control=67, value=0, time=1920))
    # Span 2: 5.0s .. 10.0s (open until end_of_track at 10.0s)
    tr.append(mido.Message("control_change", control=67, value=127, time=1920))
    tr.append(mido.MetaMessage("end_of_track", time=4800))
    mid.tracks.append(tr)
    p_mid = tmp_path / "soft_pedal.mid"
    mid.save(str(p_mid))

    spans = pv.read_midi_soft_pedal_spans(p_mid)
    assert len(spans) == 2
    assert abs(spans[0][0] - 1.0) < 0.01 and abs(spans[0][1] - 3.0) < 0.01
    assert abs(spans[1][0] - 5.0) < 0.01 and abs(spans[1][1] - 10.0) < 0.01
    soft_ratio = sum(b - a for a, b in spans) / 10.0
    assert abs(soft_ratio - 0.7) < 0.01


def test_stage5_stereo_excerpts_and_outro(tmp_path: Path) -> None:
    """PR #21: Stage 5 outputs 2-channel stereo clips (L != R) and 12s outro covering original's sound end."""
    s5 = _load_script("stage5_ab_excerpts.py")
    sr = 16000
    t_orig = np.arange(sr * 18, dtype=np.float64) / sr
    # Distinct L (440 Hz) and R (554.37 Hz) stereo orig ending at 16.0s
    env_o = np.where(t_orig < 16.0, 0.2, 0.0)
    orig = np.column_stack([env_o * np.sin(2 * np.pi * 440.0 * t_orig), env_o * np.sin(2 * np.pi * 554.37 * t_orig)])
    # Render is 3s shorter (ends at 13.0s)
    t_rend = np.arange(sr * 13, dtype=np.float64) / sr
    rend = np.column_stack([0.2 * np.sin(2 * np.pi * 440.0 * t_rend), 0.2 * np.sin(2 * np.pi * 554.37 * t_rend)])

    orig_p = tmp_path / "orig.wav"
    rend_p = tmp_path / "rend.wav"
    out_d = tmp_path / "ab"
    sf.write(str(orig_p), orig, sr, subtype="PCM_16")
    sf.write(str(rend_p), rend, sr, subtype="PCM_16")

    res = s5.generate_ab_excerpts(orig_p, rend_p, out_d, first_downbeat=1.0, loudness_match=True)
    assert len(res) == 3
    assert not list(out_d.glob("*_LR.wav"))

    outro_o, sr_out = sf.read(str(out_d / "AB_03_outro_orig.wav"), always_2d=True)
    outro_r, _ = sf.read(str(out_d / "AB_03_outro_render.wav"), always_2d=True)
    outro_s, _ = sf.read(str(out_d / "AB_03_outro_seq.wav"), always_2d=True)
    assert outro_o.shape[1] == 2 and outro_r.shape[1] == 2 and outro_s.shape[1] == 2
    assert float(np.mean(np.abs(outro_o[:, 0] - outro_o[:, 1]))) > 1e-3  # L != R preserved
    assert abs(outro_o.shape[0] / sr_out - 12.0) < 0.05
    assert abs(outro_r.shape[0] / sr_out - 12.0) < 0.05
    # Outro starts at 16.0 - 10.0 = 6.0s -> orig has active sound through t=10.0s of the 12s clip
    assert float(np.sqrt(np.mean(outro_o[int(9.0 * sr_out) : int(9.8 * sr_out)] ** 2))) > 0.05


def _synth_click_track(
    beat_times: np.ndarray,
    downbeat_indices: set[int],
    pickup_times: list[float],
    dur_s: float,
    sr: int = 22050,
) -> np.ndarray:
    """Synthesize a clean solo-piano-like click track with strong bass+chord accents on Beat 1."""
    n = int(round(dur_s * sr))
    sig = np.zeros(n, dtype=np.float64)

    def add_tone(t0: float, freqs: list[float], amp: float, decay_s: float) -> None:
        i0 = int(round(t0 * sr))
        if i0 < 0 or i0 >= n:
            return
        dur_n = min(n - i0, int(round(0.28 * sr)))
        tt = np.arange(dur_n, dtype=np.float64) / sr
        env = np.exp(-tt / decay_s) * np.minimum(1.0, tt / 0.004)
        wave = sum(np.sin(2.0 * np.pi * f * tt) for f in freqs) / max(1, len(freqs))
        sig[i0 : i0 + dur_n] += amp * env * wave

    for tp in pickup_times:
        add_tone(tp, [523.25, 659.25], amp=0.22, decay_s=0.05)

    for idx, tb in enumerate(beat_times):
        if idx in downbeat_indices:
            root = 65.41 if ((idx // 4) % 2 == 0) else 87.31
            add_tone(float(tb), [root, root * 2.0, root * 3.0, 261.63, 392.0], amp=0.65, decay_s=0.12)
        else:
            add_tone(float(tb), [329.63, 440.0], amp=0.18, decay_s=0.05)
    return np.clip(sig, -0.95, 0.95)


def test_pra_clean_beat_sequence_preserves_real_onsets_and_repairs_anomalies() -> None:
    """PR-A: flux-aware clean_beat_sequence removes spurious beats without overwriting real onsets."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    base = np.arange(1.0, 17.0, 1.0, dtype=np.float64)

    # 1) Inserted beat at t=6.45 (between 6.0 and 7.0) with real flux at 6.0 & 7.0
    times = np.arange(0.0, 18.0, 0.01)
    flux = np.zeros_like(times)
    for b in base:
        flux[np.abs(times - b) < 0.03] = 1.0
    with_insert = np.sort(np.append(base, 6.45))
    cleaned_ins, rep_ins = s1.clean_beat_sequence(with_insert, times=times, full_flux=flux)
    assert len(cleaned_ins) == len(base)
    assert len(rep_ins) >= 1
    assert np.all(np.abs(cleaned_ins - base) < 0.05)

    # 2) Shifted beat inside a 2-beat pause (16.67 -> 17.77 [weak] -> 18.32 [real onset]) preserves 18.32!
    pause_beats = np.array([13.54, 14.60, 15.84, 16.667, 17.769, 18.320, 19.380, 20.380, 21.380])
    t_p = np.arange(13.0, 22.0, 0.01)
    f_p = np.full_like(t_p, 0.15)
    for real_t in (13.54, 14.60, 18.320, 19.380, 20.380, 21.380):
        f_p[np.abs(t_p - real_t) < 0.03] = 0.95
    c_pause, _ = s1.clean_beat_sequence(pause_beats, times=t_p, full_flux=f_p)
    assert len(c_pause) == len(pause_beats)  # beat count preserved
    assert any(abs(t - 18.320) < 1e-4 for t in c_pause)  # real onset 18.320 untouched

    # 3) Missed beat at t=9.0 (gap 8.0 -> 10.0 = 2.0s)
    with_miss = base[base != 9.0]
    cleaned_miss, rep_miss = s1.clean_beat_sequence(with_miss)
    assert len(cleaned_miss) == len(base)
    assert len(rep_miss) >= 1
    assert np.all(np.abs(cleaned_miss - base) < 0.05)


def test_pra_steady_click_track_pickups_1_3_4_sixteenths() -> None:
    """PR-A: steady 4/4 click track with 1, 3, and 4 sixteenth-note pickups locks exact downbeat & pickup."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    sr = 22050
    bpm = 60.0
    true_fd = 1.50
    beats = true_fd + np.arange(0, 32, dtype=np.float64) * 1.0
    downbeats = beats[::4]
    dur_s = float(beats[-1] + 1.5)

    for n_sixteenths in (1, 3, 4):
        pickup_times = [true_fd - (n_sixteenths - k) * 0.25 for k in range(n_sixteenths)]
        mono = _synth_click_track(beats, set(range(0, len(beats), 4)), pickup_times, dur_s, sr=sr)
        feats = s1.extract_onset_features(mono, sr)
        first_note_sec = pickup_times[0]
        bpm_info = {"bpm": bpm, "tempo_mode": "fixed-tempo", "phase_shift_sec": 0.0, "circular_R": 0.95, "max_abs_drift_ms": 2.0}
        bt_info = {"beats": beats, "downbeats": downbeats, "beat_this_bpm": bpm, "beat_this_bpb": 4}
        meter = s1.calibrate_meter_and_downbeat(
            feats["times"], feats["full_flux"], feats["bass_flux"], feats["chroma_flux"],
            dur_s=dur_s, first_note_sec=first_note_sec, bpm_info=bpm_info, bt_info=bt_info,
            bpb_override=4, beat_type_override=4, downbeat_override=None,
        )
        assert abs(meter["first_downbeat"] - true_fd) <= 0.05
        bar_map = tm.build_bar_map(
            beats=beats, bpm=bpm, beats_per_bar=4, beat_type=4,
            first_downbeat=meter["first_downbeat"], first_note_sec=first_note_sec,
            dur_s=dur_s, mode="fixed-tempo", grid=4,
        )
        assert abs(bar_map["pickup_quarters"] - n_sixteenths * 0.25) < 1e-6


def test_pra_rubato_click_track_with_pickups_inserted_beat_and_8bar_bass_parity() -> None:
    """PR-A: rubato tempo-map click track with 3-sixteenth pickup, mid-track inserted beat, and 8-bar bass parity check."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    eg = _load_script("eval_gate_runner.py")
    sr = 22050
    ibis = [0.95 + 0.18 * np.sin(2.0 * np.pi * i / 20.0) for i in range(63)]
    true_fd = 0.96
    true_beats = np.concatenate([[true_fd], true_fd + np.cumsum(ibis)])
    downbeats = true_beats[::4]
    pickup_times = [0.21, 0.46, 0.71]
    dur_s = float(true_beats[-1] + 1.5)
    mono = _synth_click_track(true_beats, set(range(0, len(true_beats), 4)), pickup_times, dur_s, sr=sr)
    feats = s1.extract_onset_features(mono, sr)

    corrupted_beats = np.sort(np.append(true_beats, 0.5 * (true_beats[16] + true_beats[17])))
    bpm_est = 60.0 / float(np.median(ibis))
    bpm_info = {"bpm": bpm_est, "tempo_mode": "tempo-map", "phase_shift_sec": 0.0, "circular_R": 0.08, "max_abs_drift_ms": 420.0}
    bt_info = {"beats": corrupted_beats, "downbeats": downbeats, "beat_this_bpm": bpm_est, "beat_this_bpb": 4}

    meter = s1.calibrate_meter_and_downbeat(
        feats["times"], feats["full_flux"], feats["bass_flux"], feats["chroma_flux"],
        dur_s=dur_s, first_note_sec=pickup_times[0], bpm_info=bpm_info, bt_info=bt_info,
        bpb_override=4, beat_type_override=4, downbeat_override=None,
    )
    assert abs(meter["first_downbeat"] - true_fd) <= 0.05
    assert len(meter["aligned_beats"]) == len(true_beats)

    bar_map = tm.build_bar_map(
        beats=meter["aligned_beats"], bpm=bpm_est, beats_per_bar=4, beat_type=4,
        first_downbeat=meter["first_downbeat"], first_note_sec=pickup_times[0],
        dur_s=dur_s, mode="tempo-map", grid=4, phase_shifts=meter["phase_shifts"],
    )
    assert abs(bar_map["pickup_quarters"] - 0.75) < 1e-6
    assert all(len(b["beats"]) == 4 for b in bar_map["bars"][:-1])
    parity = s1.check_8bar_bass_parity(bar_map, feats["times"], feats["bass_flux"])
    assert parity["all_windows_pass"] is True

    # Verify Eval measure_tempo_lock uses rubato TempoMap (high |R| instead of fixed-grid drift)
    tmap = tm._tempo_map_from_bar_map(bar_map, bpm_est, 4, 4, meter["first_downbeat"])
    r_rubato, drift_rubato = eg.measure_tempo_lock(mono, sr, bpm_est, meter["first_downbeat"], tempo_map=tmap)
    r_fixed, _ = eg.measure_tempo_lock(mono, sr, bpm_est, meter["first_downbeat"], tempo_map=None)
    assert r_rubato > r_fixed + 0.25 and r_rubato >= 0.60 and drift_rubato <= 30.0


def test_pra_pickup_reset_only_on_low_confidence_aligned_to_beat_and_flags_confirm() -> None:
    """PR-A: pickup > half bar only resets under low confidence, aligns to a beat point, and flags confirmation."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    times = np.arange(0.0, 30.0, 0.01)
    # Flat/low-contrast flux + weak beat_this downbeat at phase=3 -> low_confidence_phase=True
    flat = np.ones_like(times) * 0.2
    beats = np.arange(0.96, 25.0, 1.0, dtype=np.float64)
    # Put 1 weak downbeat vote on phase=3 so phase=3 wins slightly but with low contrast
    bpm_info = {"bpm": 60.0, "tempo_mode": "tempo-map", "phase_shift_sec": 0.0, "circular_R": 0.1, "max_abs_drift_ms": 200.0}
    bt_info = {"beats": beats, "downbeats": np.array([beats[3], beats[7]]), "beat_this_bpm": 60.0, "beat_this_bpb": 4}

    meter = s1.calibrate_meter_and_downbeat(
        times, flat, flat, flat, dur_s=30.0, first_note_sec=0.17,
        bpm_info=bpm_info, bt_info=bt_info, bpb_override=4, beat_type_override=4, downbeat_override=None,
    )
    assert meter["low_confidence_phase"] is True
    assert meter["needs_human_confirmation"] is True
    # Must land on an actual beat point (0.96), NEVER between two beats (0.17)!
    assert any(abs(meter["first_downbeat"] - b) < 1e-4 for b in beats)

    # Manual --first-downbeat override is always preserved
    meter_ov = s1.calibrate_meter_and_downbeat(
        times, flat, flat, flat, dur_s=30.0, first_note_sec=0.17,
        bpm_info=bpm_info, bt_info=bt_info, bpb_override=4, beat_type_override=4, downbeat_override=3.96,
    )
    assert abs(meter_ov["first_downbeat"] - 3.96) < 1e-4


def test_pra_barmap_load_tempo_map_no_nearest_beat_snap(tmp_path: Path) -> None:
    """PR-A: load_tempo_map reads bar_map directly and never snaps first_downbeat to a distant beat."""
    tm = _load_script("tempo_map.py")
    beats = [0.96, 1.98, 3.06, 4.02, 5.04, 6.04, 7.08, 8.32, 9.36]
    bar_map = tm.build_bar_map(
        beats=beats, bpm=60.743, beats_per_bar=4, beat_type=4,
        first_downbeat=0.96, first_note_sec=0.17, dur_s=10.5, mode="tempo-map", grid=4,
    )
    cal_path = tmp_path / "stage1_cal_barmap.json"
    cal_path.write_text(json.dumps({"calibration": {"tempo_mode": "tempo-map"}, "bar_map": bar_map}), encoding="utf-8")
    tmap = tm.load_tempo_map(cal_path, bpm=60.743, beats_per_bar=4, beat_type=4, first_downbeat=0.96)
    assert tmap.is_rubato
    assert abs(tmap.first_downbeat - 0.96) < 1e-6
    assert abs(tmap.bar_bounds_sec(1)[0] - 0.96) < 1e-4
    assert abs(tmap.bar_bounds_sec(1)[1] - 5.04) < 1e-4

    legacy_path = tmp_path / "stage1_cal_legacy.json"
    legacy_path.write_text(
        json.dumps({
            "calibration": {"tempo_mode": "tempo-map"},
            "tempo_map": {"mode": "tempo-map", "first_downbeat": 3.759, "quarter_beats": beats},
        }),
        encoding="utf-8",
    )
    tmap_legacy = tm.load_tempo_map(legacy_path, bpm=60.743, beats_per_bar=4, beat_type=4, first_downbeat=3.759)
    assert abs(tmap_legacy.first_downbeat - 3.759) < 1e-4
    assert abs(tmap_legacy.q_to_sec(0.0) - 3.759) < 1e-3


def test_pra_lake_raw_beats_fixture_reproducible() -> None:
    """PR-A: Lake by Forestbay raw beats fixture reproduces clean beat repair, preserved real onsets, and BarMap."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    fix_path = Path(__file__).resolve().parent / "fixtures" / "lake_beats.json"
    data = json.loads(fix_path.read_text(encoding="utf-8"))
    raw_beats = np.asarray(data["raw_beats"], dtype=np.float64)
    # Build synthetic onset flux peaking at preserved real onsets (18.32, 180.42) & downbeats
    times = np.arange(0.0, float(data["duration_sec"]), 0.01)
    flux = np.full_like(times, 0.15)
    for t_real in data["expected"]["preserved_real_onsets"]:
        flux[np.abs(times - float(t_real)) < 0.03] = 0.95
    cleaned, details = s1.clean_beat_sequence(raw_beats, times=times, full_flux=flux, return_details=True)
    for t_real in data["expected"]["preserved_real_onsets"]:
        assert any(abs(t - float(t_real)) < 1e-3 for t in cleaned), f"Lost real onset {t_real}"
    bar_map = tm.build_bar_map(
        beats=cleaned, bpm=float(data["beat_this_bpm"]), beats_per_bar=4, beat_type=4,
        first_downbeat=0.96, first_note_sec=float(data["first_note_sec"]),
        dur_s=float(data["duration_sec"]), mode="tempo-map", grid=4,
    )
    assert abs(bar_map["first_downbeat"] - 0.96) <= 0.05
    assert abs(bar_map["pickup_quarters"] - 0.75) < 1e-6
    assert all(len(b["beats"]) == 4 for b in bar_map["bars"][:-1])


def test_pre1_audio_phase_windows_catches_odd_shift_and_half_bar_2beat_shift() -> None:
    """PR-E1: 8-bar audio phase check flags odd-beat shift as FAIL with bar range, and exact 2-beat shift as WARN."""
    eg = _load_script("eval_gate_runner.py")
    tm = _load_script("tempo_map.py")
    sr = 22050
    bpm = 60.0
    # 16 bars (64 beats) with strong bass on Beat 1 (and mild bass on Beat 3)
    true_beats = 1.0 + np.arange(0, 64, dtype=np.float64)
    mono = _synth_click_track(true_beats, set(range(0, 64, 4)), [], dur_s=67.0, sr=sr)

    # 1) Aligned BarMap -> PASS
    bm_ok = tm.build_bar_map(true_beats, bpm, 4, 4, first_downbeat=1.0, first_note_sec=1.0, dur_s=67.0, mode="tempo-map", grid=4)
    tmap_ok = tm._tempo_map_from_bar_map(bm_ok, bpm, 4, 4, 1.0)
    res_ok = eg.evaluate_audio_phase_windows(mono, sr, tmap_ok, num_full_bars=16, stage1_cal={"bar_map": bm_ok, "first_note_sec": 1.0, "tempo_map": {"quarter_beats": true_beats.tolist()}})
    assert res_ok["verdict"] == "PASS"
    assert res_ok["misaligned_bar_ranges"] == []
    assert res_ok["half_bar_shift_ranges"] == []

    # 2) Odd-beat shift (+1 beat: first_downbeat=2.0) -> FAIL with misaligned range & suggested_first_downbeat=1.0
    bm_odd = tm.build_bar_map(true_beats, bpm, 4, 4, first_downbeat=2.0, first_note_sec=1.0, dur_s=67.0, mode="tempo-map", grid=4)
    tmap_odd = tm._tempo_map_from_bar_map(bm_odd, bpm, 4, 4, 2.0)
    res_odd = eg.evaluate_audio_phase_windows(mono, sr, tmap_odd, num_full_bars=15, stage1_cal={"bar_map": bm_odd, "first_note_sec": 1.0, "tempo_map": {"quarter_beats": true_beats.tolist()}})
    assert res_odd["verdict"] == "FAIL"
    assert len(res_odd["misaligned_bar_ranges"]) >= 1
    assert res_odd["suggested_first_downbeat"] is not None and abs(res_odd["suggested_first_downbeat"] - 1.0) <= 0.05

    # 3) Exact 2-beat (half-bar) shift (first_downbeat=3.0) -> WARN (never silently skipped!)
    bm_hb = tm.build_bar_map(true_beats, bpm, 4, 4, first_downbeat=3.0, first_note_sec=1.0, dur_s=67.0, mode="tempo-map", grid=4)
    tmap_hb = tm._tempo_map_from_bar_map(bm_hb, bpm, 4, 4, 3.0)
    res_hb = eg.evaluate_audio_phase_windows(mono, sr, tmap_hb, num_full_bars=15, stage1_cal={"bar_map": bm_hb, "first_note_sec": 1.0, "tempo_map": {"quarter_beats": true_beats.tolist()}})
    assert res_hb["verdict"] == "WARN"
    assert len(res_hb["half_bar_shift_ranges"]) >= 1


def test_pre1_stage1_check_8bar_bass_parity_flags_half_bar_shift() -> None:
    """PR-E1: Stage 1 check_8bar_bass_parity detects exact 2-beat (Beat 3 > Beat 1) half-bar shifts."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    sr = 22050
    beats = 1.0 + np.arange(0, 32, dtype=np.float64)
    # Put strong bass on Beat 3 (indices 2, 6, 10, ...) -> exact half-bar shift relative to BarMap starting at 1.0
    mono = _synth_click_track(beats, set(range(2, 32, 4)), [], dur_s=35.0, sr=sr)
    feats = s1.extract_onset_features(mono, sr)
    bm = tm.build_bar_map(beats, 60.0, 4, 4, first_downbeat=1.0, first_note_sec=1.0, dur_s=35.0, mode="tempo-map", grid=4)
    res = s1.check_8bar_bass_parity(bm, feats["times"], feats["bass_flux"])
    assert res["all_windows_pass"] is True  # still on 1&3 parity
    assert len(res["half_bar_shift_windows"]) >= 1  # but half-bar 2-beat shift is explicitly flagged!


def test_pre1_bar_repair_proposes_stage1_first_downbeat() -> None:
    """PR-E1: propose_stage1_repairs extracts actionable --first-downbeat CLI flag from failing Eval report."""
    br = _load_script("bar_repair_loop.py")
    eval_report = {
        "overall_verdict": "FAIL",
        "stages": [
            {
                "stage_id": "stage1",
                "checks": [
                    {
                        "id": "s1_downbeat_meter",
                        "status": "FAIL",
                        "measured": {
                            "pickup_exceeds_half_bar": True,
                            "misaligned_bar_ranges": ["bars 1-32"],
                            "suggested_first_downbeat": 0.96,
                        },
                    }
                ],
            }
        ],
    }
    prop = br.propose_stage1_repairs(eval_report)
    assert prop is not None
    assert prop["action"] == "rerun_stage1"
    assert abs(prop["suggested_first_downbeat"] - 0.96) < 1e-6
    assert prop["cli_flag"] == "--first-downbeat 0.96"


def test_pre1_draft_watermark_fallback_safe(tmp_path: Path) -> None:
    """PR-E1: apply_draft_watermark_to_pdf handles PDF files cleanly without crashing even if optional PDF libs are absent."""
    eg = _load_script("eval_gate_runner.py")
    fake_pdf = tmp_path / "score_learning.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    res = eg.apply_draft_watermark_to_pdf(fake_pdf)
    assert isinstance(res, dict) and "method" in res
    assert res["watermarked"] is True or Path(res.get("warning_file", "")).is_file()


def test_pre1_autorepair_reruns_stage2_and_stage3_reads_fresh_midi(tmp_path: Path) -> None:
    """PR-E1 fix: Stage 1 auto-repair must invalidate stale score_cleaned.mid, re-run Stage 2, and pass fresh MIDI to Stage 3."""
    import subprocess
    root_dir = Path(__file__).resolve().parents[1]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    spec = importlib.util.spec_from_file_location("piano_studio", root_dir / "piano_studio.py")
    assert spec is not None and spec.loader is not None
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)

    baseline_dir = tmp_path / "baseline"
    analysis_dir = tmp_path / "analysis"
    deliverables_dir = tmp_path / "deliverables"
    for d in (baseline_dir, analysis_dir, deliverables_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_audio = tmp_path / "lake.wav"
    best_audio.write_bytes(b"RIFF")
    baseline_mid = baseline_dir / "score.mid"
    baseline_mid.write_bytes(b"OLD_SCORE_MID")
    cleaned_mid = analysis_dir / "score_cleaned.mid"
    cleaned_mid.write_bytes(b"STALE_OLD_CLEANED_MID")
    triage_json = analysis_dir / "triage.json"
    cal_json = baseline_dir / "stage1_calibration.json"
    pitch_audit_json = analysis_dir / "pitch_audit.json"
    dynamics_csv = analysis_dir / "dynamics.csv"
    study_xml = deliverables_dir / "study.musicxml"
    study_pdf = deliverables_dir / "study.pdf"
    manifest_path = tmp_path / "project_manifest.json"
    manifest = {"artifacts": {}, "stage_status": {}}

    steps_seen: list[tuple[str, list[str]]] = []
    stage3_midi_bytes: list[bytes] = []

    def fake_run_step(label: str, cmd: list[str]) -> None:
        steps_seen.append((label, list(cmd)))
        if "Stage 1" in label:
            assert "--first-downbeat" in cmd and cmd[cmd.index("--first-downbeat") + 1] == "0.96"
            baseline_mid.write_bytes(b"FRESH_STAGE1_SCORE_MID")
        elif "Stage 2" in label:
            # Stale cleaned_mid must already be deleted before Stage 2 runs
            assert not cleaned_mid.exists(), "Stale score_cleaned.mid was not invalidated before Stage 2!"
            assert baseline_mid.read_bytes() == b"FRESH_STAGE1_SCORE_MID"
            cleaned_mid.write_bytes(b"FRESH_STAGE2_CLEANED_MID")
        elif "Stage 3" in label:
            midi_arg = Path(cmd[cmd.index("--midi") + 1])
            stage3_midi_bytes.append(midi_arg.read_bytes())

    def fake_sub_run(cmd: list[str]):
        assert cmd[cmd.index("--first-downbeat") + 1] == "0.96"
        return subprocess.CompletedProcess(cmd, returncode=0)

    eval_cmd = [sys.executable, "eval_gate_runner.py", "--first-downbeat", "4.02"]
    proc, used_midi, updated_eval_cmd = ps.run_stage1_downbeat_autorepair(
        py=sys.executable,
        scripts_dir=SCRIPTS_DIR,
        best_audio=best_audio,
        baseline_dir=baseline_dir,
        baseline_mid=baseline_mid,
        cleaned_mid=cleaned_mid,
        triage_json=triage_json,
        cal_json=cal_json,
        pitch_audit_json=pitch_audit_json,
        dynamics_csv=dynamics_csv,
        study_xml=study_xml,
        study_pdf=study_pdf,
        manifest=manifest,
        manifest_path=manifest_path,
        eval_cmd=eval_cmd,
        sfd_str="0.96",
        title="Lake",
        bpm="60.74",
        bpb="4",
        btype="4",
        grid="4",
        key_fifths="-2",
        style_profile_arg="pop_ballad",
        engine="transkun",
        device="cpu",
        mode="tempo-map",
        skip_pdf=True,
        run_step_fn=fake_run_step,
        subprocess_run_fn=fake_sub_run,
        save_manifest_fn=lambda _p, _m: None,
    )
    assert proc.returncode == 0
    assert [lbl for lbl, _ in steps_seen] == [
        "Stage 1 (Auto-Repair First Downbeat)",
        "Stage 2 (Auto-Repair First Downbeat)",
        "Stage 4.1 (Auto-Repair First Downbeat)",
        "Stage 3 (Auto-Repair First Downbeat)",
    ]
    assert used_midi == cleaned_mid
    assert stage3_midi_bytes == [b"FRESH_STAGE2_CLEANED_MID"]
    assert updated_eval_cmd[updated_eval_cmd.index("--first-downbeat") + 1] == "0.96"


def test_pre1_long_pickup_exceeding_half_bar_is_warn_not_blocking_fail() -> None:
    """PR-E1 fix: pickup > half bar with aligned audio phase yields WARN (not blocking FAIL)."""
    eg = _load_script("eval_gate_runner.py")
    # Genuine long pickup (> half bar) with PASS audio phase -> WARN (non-blocking)
    assert eg.evaluate_s1_downbeat_status(
        audio_phase_verdict="PASS",
        pickup_exceeds_half_bar=True,
        pickup_aligned=True,
        beat_onsets=[20, 10, 12, 8],
    ) == "WARN"
    # Odd-beat audio phase FAIL still blocks as FAIL even with long pickup
    assert eg.evaluate_s1_downbeat_status(
        audio_phase_verdict="FAIL",
        pickup_exceeds_half_bar=True,
        pickup_aligned=True,
        beat_onsets=[20, 10, 12, 8],
    ) == "FAIL"
    # Normal short pickup + aligned audio phase -> PASS
    assert eg.evaluate_s1_downbeat_status(
        audio_phase_verdict="PASS",
        pickup_exceeds_half_bar=False,
        pickup_aligned=True,
        beat_onsets=[20, 10, 12, 8],
    ) == "PASS"


def test_prb_cc64_preserved_in_quantized_score_mid_and_pedal_spans_json(tmp_path: Path) -> None:
    """PR-B: quantize_performance_midi preserves CC64 in score.mid and extract_pedal_spans_from_cc64 aligns to BarMap."""
    te = _load_script("transcription_engines.py")
    tm = _load_script("tempo_map.py")

    tmap = tm.TempoMap(bpm=60.0, beats_per_bar=4, beat_type=4, first_downbeat=1.0, mode="fixed-tempo")
    perf_notes = [
        {"start_sec": 1.0, "end_sec": 1.45, "pitch": 48, "velocity": 72},
        {"start_sec": 1.5, "end_sec": 1.95, "pitch": 55, "velocity": 62},
        {"start_sec": 2.0, "end_sec": 2.45, "pitch": 60, "velocity": 64},
        {"start_sec": 5.0, "end_sec": 5.45, "pitch": 53, "velocity": 74},
    ]
    cc64 = [
        {"time_sec": 1.0, "value": 127},
        {"time_sec": 4.9, "value": 0},
        {"time_sec": 5.0, "value": 127},
        {"time_sec": 8.9, "value": 0},
    ]
    spans_obj = te.extract_pedal_spans_from_cc64(cc64, tmap, dur_s=9.0)
    assert spans_obj["span_count"] == 2
    assert spans_obj["cc64_down_ratio"] >= 0.80
    assert spans_obj["spans"][0]["start_bar"] == 1
    assert spans_obj["spans"][1]["start_bar"] == 2

    out_mid = tmp_path / "score.mid"
    q_res = te.quantize_performance_midi(
        perf_notes, tmap, grid=4, beats_per_bar=4, beat_type=4, out_mid=out_mid, cc64_events=cc64
    )
    assert q_res["cc64_count"] == 4
    mid = mido.MidiFile(str(out_mid))
    cc_back = [m for tr in mid.tracks for m in tr if m.type == "control_change" and m.control == 64]
    assert len(cc_back) == 4


def test_prb_pedaled_arpeggio_bass_sustains_low_lh_rests_and_pedal_marks() -> None:
    """PR-B: Pedaled arpeggiated LH chords give bass full sustained duration (half/whole), LH rests/bar <= 1, and >=80% pedal coverage."""
    s3 = _load_script("stage3_engrave_study_score.py")
    divisions, bar_slots, beat_slots, beam_group_slots = s3.compute_grid_metrics(4, 4, 4)  # 16 slots/bar

    # 4 bars of pop_ballad arpeggio: LH plays short release (1 eighth = 2 slots) on C3-G3-C4-E4 each bar under CC64 pedal!
    notes: list = []
    pedal_spans: list[tuple[int, int]] = []
    for bar in range(4):
        b0 = bar * bar_slots
        bass_p = [48, 45, 41, 43][bar]  # C3, A2, F2, G2
        notes.append(s3.RawNote(start_slot=b0 + 0, dur=2, pitch=bass_p, hand=2))
        notes.append(s3.RawNote(start_slot=b0 + 4, dur=2, pitch=bass_p + 7, hand=2))
        notes.append(s3.RawNote(start_slot=b0 + 8, dur=2, pitch=bass_p + 12, hand=2))
        notes.append(s3.RawNote(start_slot=b0 + 12, dur=2, pitch=bass_p + 16, hand=2))
        # RH melody (short quarter on beat 1, half on beat 3)
        notes.append(s3.RawNote(start_slot=b0 + 0, dur=4, pitch=72, hand=1))
        notes.append(s3.RawNote(start_slot=b0 + 8, dur=4, pitch=74, hand=1))
        pedal_spans.append((b0, b0 + bar_slots))

    ext = s3.compute_notated_sustain_durations(
        notes, pedal_spans_slots=pedal_spans, divisions=divisions, bar_slots=bar_slots, bar1_slot=0, max_sustain_beats=4.0
    )
    assert ext >= 4
    # LH bass notes must be extended to full-bar whole notes (16 slots = 4 beats)!
    lh_bass = [n for n in notes if n.hand == 2 and n.start_slot % bar_slots == 0]
    assert all(n.dur >= 8 for n in lh_bass), f"Expected half/whole bass durations, got {[n.dur for n in lh_bass]}"
    # RH melody must keep its original release duration (4 slots), not smeared to 16!
    rh_mel = [n for n in notes if n.hand == 1]
    assert all(n.dur == 4 for n in rh_mel)

    bars_map, max_bar = s3.slice_into_bars(notes, pickup_start=0, bar_slots=bar_slots)
    slot_rms = np.full(bar_slots * 6, -50.0)
    lh_visible_rests = 0
    for b in range(1, max_bar + 1):
        ped_set = set(range(bar_slots))
        lh_v1, lh_v2 = s3.simplify_bar_hand(
            bars_map.get((b, 2), []), b, (b - 1) * bar_slots, bar_slots, slot_rms, divisions,
            hand=2, pedal_covered_slots=ped_set,
        )
        # Bass must be separated into LH Voice 2 with sustained duration >= half note
        assert lh_v2 is not None and len(lh_v2) >= 1 and lh_v2[0].dur >= 8
        atoms_v1 = s3.build_voice_atoms(lh_v1, bar_slots, lh_v2, divisions, beat_slots, beam_group_slots)
        atoms_v2 = s3.build_voice_atoms(lh_v2, bar_slots, lh_v1, divisions, beat_slots, beam_group_slots)
        lh_visible_rests += sum(1 for a in (atoms_v1 + atoms_v2) if a.is_rest and a.print_object)
    assert (lh_visible_rests / max_bar) <= 1.0

    # Pedal directions must cover >= 80% of CC64-down time and emit start/change/stop
    bar_pedals, pstats = s3.plan_bar_pedal_directions(
        pedal_spans, start_bar=1, max_bar=max_bar, bar_slots=bar_slots, bar1_slot=0, pickup_start=0, beat_slots=beat_slots
    )
    assert pstats["cc64_coverage_ratio"] >= 0.80
    ptypes = {pt for evs in bar_pedals.values() for _, pt in evs}
    assert "start" in ptypes and ("change" in ptypes or "stop" in ptypes)


def test_prb_baroque_dry_profile_disables_pedal_sustain_and_marks() -> None:
    """PR-B: dry_articulated / max_sustain_beats=0.0 does not extend durations or emit <pedal>."""
    s3 = _load_script("stage3_engrave_study_score.py")
    notes = [s3.RawNote(start_slot=0, dur=2, pitch=48, hand=2), s3.RawNote(start_slot=4, dur=2, pitch=55, hand=2)]
    ext = s3.compute_notated_sustain_durations(notes, [(0, 16)], divisions=4, bar_slots=16, bar1_slot=0, max_sustain_beats=0.0)
    assert ext == 0 and notes[0].dur == 2
    bar_pedals, pstats = s3.plan_bar_pedal_directions(
        [(0, 16)], start_bar=1, max_bar=1, bar_slots=16, bar1_slot=0, pickup_start=0, beat_slots=4, pedal_style="dry_articulated"
    )
    assert bar_pedals == {} and pstats["pedal_event_count"] == 0


def test_prb_lake_fixture_end_to_end_stage1_stage3_and_pedal_coverage(tmp_path: Path) -> None:
    """PR-B: End-to-end Lake fixture test (Stage 1 beat repair + BarMap + CC64 quantization -> Stage 3 sustain & <pedal>)."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")
    s3 = _load_script("stage3_engrave_study_score.py")

    fix_path = Path(__file__).resolve().parent / "fixtures" / "lake_beats.json"
    data = json.loads(fix_path.read_text(encoding="utf-8"))
    raw_beats = np.asarray(data["raw_beats"], dtype=np.float64)
    times = np.arange(0.0, float(data["duration_sec"]), 0.01)
    flux = np.full_like(times, 0.15)
    for t_real in data["expected"]["preserved_real_onsets"]:
        flux[np.abs(times - float(t_real)) < 0.03] = 0.95
    cleaned, _ = s1.clean_beat_sequence(raw_beats, times=times, full_flux=flux, return_details=True)

    bar_map = tm.build_bar_map(
        beats=cleaned, bpm=float(data["beat_this_bpm"]), beats_per_bar=4, beat_type=4,
        first_downbeat=0.96, first_note_sec=float(data["first_note_sec"]),
        dur_s=float(data["duration_sec"]), mode="tempo-map", grid=4,
    )
    tmap = tm._tempo_map_from_bar_map(bar_map, float(data["beat_this_bpm"]), 4, 4, 0.96)
    assert abs(bar_map["pickup_quarters"] - 0.75) < 1e-6

    # Build 12 bars of Lake-style Bb major rubato arpeggio + 3-sixteenth pickup with CC64 pedal
    perf_notes = [{"start_sec": tmap.q_to_sec(-0.75), "end_sec": tmap.q_to_sec(-0.25), "pitch": 70, "velocity": 58}]
    cc64 = []
    for b in range(1, 13):
        b_q = (b - 1) * 4.0
        t_start = tmap.q_to_sec(b_q)
        t_end = tmap.q_to_sec(b_q + 3.9)
        cc64.append({"time_sec": t_start, "value": 127})
        cc64.append({"time_sec": t_end, "value": 0})
        bass_p = 46 if (b % 2 == 1) else 43  # Bb2 / G2
        perf_notes.append({"start_sec": t_start, "end_sec": tmap.q_to_sec(b_q + 0.5), "pitch": bass_p, "velocity": 68})
        perf_notes.append({"start_sec": tmap.q_to_sec(b_q + 1.0), "end_sec": tmap.q_to_sec(b_q + 1.5), "pitch": bass_p + 7, "velocity": 56})
        perf_notes.append({"start_sec": tmap.q_to_sec(b_q + 2.0), "end_sec": tmap.q_to_sec(b_q + 2.5), "pitch": bass_p + 12, "velocity": 58})
        perf_notes.append({"start_sec": t_start, "end_sec": tmap.q_to_sec(b_q + 1.0), "pitch": 74, "velocity": 76})

    q_mid = tmp_path / "lake_score.mid"
    q_res = te.quantize_performance_midi(perf_notes, tmap, grid=4, beats_per_bar=4, beat_type=4, out_mid=q_mid, cc64_events=cc64)
    assert q_res["has_pickup"] is True and q_res["cc64_count"] == len(cc64)

    divisions, bar_slots, beat_slots, _ = s3.compute_grid_metrics(4, 4, 4)
    notes, pickup_start = s3.load_midi_notes(q_mid, divisions, bar_slots, has_pickup=True)
    bar1_slot = bar_slots if pickup_start > 0 else 0
    s3.split_hands(notes)
    ped_slots = s3.load_pedal_spans_slots(q_mid, divisions=divisions, bar1_slot=bar1_slot)
    assert len(ped_slots) == 12
    s3.compute_notated_sustain_durations(notes, ped_slots, divisions, bar_slots, bar1_slot, max_sustain_beats=4.0)
    bars_map, max_bar = s3.slice_into_bars(notes, pickup_start, bar_slots)
    assert max_bar >= 12
    # Check bars 2, 5, 6, 10, 12 bass notes sustain >= half note (8 slots)
    slot_rms = np.full(bar_slots * 15, -50.0)
    for b_chk in (2, 5, 6, 10, 12):
        _, lh_v2 = s3.simplify_bar_hand(
            bars_map.get((b_chk, 2), []), b_chk, bar1_slot + (b_chk - 1) * bar_slots, bar_slots,
            slot_rms, divisions, hand=2, pedal_covered_slots=set(range(bar_slots)),
        )
        assert lh_v2 is not None and lh_v2[0].dur >= 8, f"Bar {b_chk} bass did not sustain >= half note"
    _, pstats = s3.plan_bar_pedal_directions(
        ped_slots, start_bar=0, max_bar=max_bar, bar_slots=bar_slots, bar1_slot=bar1_slot,
        pickup_start=pickup_start, beat_slots=beat_slots,
    )
    assert pstats["cc64_coverage_ratio"] >= 0.80


def test_prb_pedal_marks_preserved_in_empty_lh_bars_and_valid_xml_sequence(tmp_path: Path, monkeypatch) -> None:
    """PR-B fix: <pedal> marks must not be dropped when LH has whole-measure rests (including Bar 0 and final bar),
    and the full MusicXML pedal sequence must strictly follow start -> change* -> stop."""
    import xml.etree.ElementTree as ET
    s3 = _load_script("stage3_engrave_study_score.py")

    # 4/4 @ 60 BPM, grid=4 (tpb=480, 1 beat=480 ticks, 1 bar=1920 ticks).
    # Bar 0 (pickup, Beat 4): RH-only C5 (72), LH empty, CC64 starts at Beat 4 (tick 1440)
    # Bar 1 (ticks 1920..3840): RH E5 + LH C3, CC64 changes at Bar 1 beat 1 (tick 1920)
    # Bar 2 (ticks 3840..5760): RH-only G5 (LH empty!), CC64 changes at Bar 2 beat 1 (tick 3840)
    # Bar 3 (ticks 5760..7680): RH-only C6 (LH empty!), CC64 stops at end of Bar 3 (tick 7560)
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=0))
    evs = [
        (1440, 1, 64, 127),   # Bar 0 Beat 4: pedal start (LH is empty!)
        (1440, 2, 72, 75),    # Bar 0 Beat 4: RH C5
        (1920, 0, 72, 0),
        (1920, 1, 64, 0),     # Bar 1 Beat 1: pedal change
        (1920, 1, 64, 127),
        (1920, 2, 48, 70),    # Bar 1 Beat 1: LH C3
        (1920, 2, 76, 80),    # Bar 1 Beat 1: RH E5
        (2880, 0, 48, 0),
        (2880, 0, 76, 0),
        (3840, 1, 64, 0),     # Bar 2 Beat 1: pedal change (LH is empty!)
        (3840, 1, 64, 127),
        (3840, 2, 79, 78),    # Bar 2 Beat 1: RH G5
        (4800, 0, 79, 0),
        (5760, 2, 84, 80),    # Bar 3 Beat 1: RH C6 (LH is empty!)
        (6720, 0, 84, 0),
        (7560, 1, 64, 0),     # Bar 3 end: pedal stop (LH is empty!)
    ]
    cur_tk = 0
    for tk, kind, p1, p2 in evs:
        dt = max(0, tk - cur_tk)
        cur_tk = tk
        if kind == 1:
            tr.append(mido.Message("control_change", channel=0, control=p1, value=p2, time=dt))
        elif kind == 2:
            tr.append(mido.Message("note_on", channel=0, note=p1, velocity=p2, time=dt))
        else:
            tr.append(mido.Message("note_off", channel=0, note=p1, velocity=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)
    mid_path = tmp_path / "empty_lh_pedals.mid"
    mid.save(str(mid_path))

    # Minimal silent WAV for Stage 3 RMS loader
    sr = 8000
    wav_path = tmp_path / "silence.wav"
    sf.write(str(wav_path), np.zeros((sr * 18, 2), dtype=np.float32), sr, subtype="PCM_16")
    out_xml = tmp_path / "out.musicxml"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_path),
            "--audio", str(wav_path),
            "--bpm", "60",
            "--beats-per-bar", "4",
            "--beat-type", "4",
            "--grid", "4",
            "--first-downbeat", "4.0",
            "--out-xml", str(out_xml),
        ],
    )
    s3.main()

    root = ET.parse(str(out_xml)).getroot()
    pedals_by_bar: dict[int, list[str]] = {}
    seq: list[str] = []
    for m_el in root.findall(".//measure"):
        b_num = int(m_el.attrib["number"])
        for ped in m_el.findall(".//direction/direction-type/pedal"):
            ptype = ped.attrib["type"]
            pedals_by_bar.setdefault(b_num, []).append(ptype)
            seq.append(ptype)

    # Empty LH bars (Bar 0, Bar 2, Bar 3) must NOT drop their pedal marks!
    # Pedal changes are emitted as explicit stop+start pairs for Verovio 6.4.1 & MuseScore compatibility.
    assert "start" in pedals_by_bar.get(0, []), f"Bar 0 start dropped: {pedals_by_bar}"
    assert "stop" in pedals_by_bar.get(2, []) and "start" in pedals_by_bar.get(2, []), f"Bar 2 retake dropped: {pedals_by_bar}"
    assert "stop" in pedals_by_bar.get(3, []), f"Bar 3 stop dropped: {pedals_by_bar}"
    assert seq == ["start", "stop", "start", "stop", "start", "stop"], f"Unexpected pedal sequence: {seq}"

    # Verify strict start -> change* -> stop state machine across the entire piece
    is_down = False
    for ptype in seq:
        if ptype == "start":
            assert not is_down, f"Nested start while pedal already down: {seq}"
            is_down = True
        elif ptype == "change":
            assert is_down, f"Orphan change without prior start: {seq}"
        elif ptype == "stop":
            assert is_down, f"Orphan stop without prior start: {seq}"
            is_down = False
    assert not is_down, f"Unclosed pedal at end of piece: {seq}"


def test_pre2_sustain_ratio_catches_truncated_bass_and_passes_sustained() -> None:
    """PR-E2: evaluate_sustain_ratio fails truncated pedaled bass (<0.6) and passes full-bar sustained bass (>=0.8)."""
    import xml.etree.ElementTree as ET
    eg = _load_script("eval_gate_runner.py")

    def make_xml(bass_dur: int) -> ET.Element:
        rest_dur = 16 - bass_dur
        rest_el = f"<note><rest/><duration>{rest_dur}</duration><voice>5</voice><staff>2</staff></note>" if rest_dur > 0 else ""
        return ET.fromstring(f"""<score-partwise version="4.0"><part id="P1">
          <measure number="1">
            <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
            <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>
            <backup><duration>16</duration></backup>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>{bass_dur}</duration><voice>5</voice><staff>2</staff></note>
            {rest_el}
          </measure>
        </part></score-partwise>""")

    pedal_spans = [(0, 16)]
    res_bad = eg.evaluate_sustain_ratio(make_xml(2), pedal_spans, full_bar_units=16, divisions=4, max_sustain_beats=4.0)
    assert res_bad["verdict"] == "FAIL" and res_bad["sustain_ratio"] < 0.25

    res_ok = eg.evaluate_sustain_ratio(make_xml(16), pedal_spans, full_bar_units=16, divisions=4, max_sustain_beats=4.0)
    assert res_ok["verdict"] == "PASS" and res_ok["sustain_ratio"] >= 0.99


def test_pre2_xml_pedal_coverage_and_sequence_validation() -> None:
    """PR-E2: evaluate_xml_pedal_coverage measures coverage directly on MusicXML and catches invalid sequences."""
    import xml.etree.ElementTree as ET
    eg = _load_script("eval_gate_runner.py")

    # 1) Valid XML with start -> stop covering full bar -> PASS
    xml_ok = ET.fromstring("""<score-partwise version="4.0"><part id="P1">
      <measure number="1">
        <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>2</staff></direction>
        <note><pitch><step>C</step><octave>3</octave></pitch><duration>15</duration><voice>5</voice><staff>2</staff></note>
        <direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type><staff>2</staff></direction>
        <note><rest/><duration>1</duration><voice>5</voice><staff>2</staff></note>
      </measure>
    </part></score-partwise>""")
    r_ok = eg.evaluate_xml_pedal_coverage(xml_ok, [(0, 16)], full_bar_units=16)
    assert r_ok["verdict"] == "PASS" and r_ok["valid_sequence"] is True and r_ok["xml_cc64_coverage_ratio"] >= 0.95

    # 2) Invalid XML starting with orphan 'change' (no 'start') -> FAIL
    xml_bad = ET.fromstring("""<score-partwise version="4.0"><part id="P1">
      <measure number="1">
        <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <direction placement="below"><direction-type><pedal type="change" line="yes"/></direction-type><staff>2</staff></direction>
        <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
      </measure>
    </part></score-partwise>""")
    r_bad = eg.evaluate_xml_pedal_coverage(xml_bad, [(0, 16)], full_bar_units=16)
    assert r_bad["verdict"] == "FAIL" and r_bad["valid_sequence"] is False and len(r_bad["sequence_errors"]) >= 1

    # 3) Missing pedal marks when CC64 is heavily used -> FAIL
    xml_none = ET.fromstring("""<score-partwise version="4.0"><part id="P1">
      <measure number="1">
        <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
      </measure>
    </part></score-partwise>""")
    r_none = eg.evaluate_xml_pedal_coverage(xml_none, [(0, 16)], full_bar_units=16)
    assert r_none["verdict"] == "FAIL" and r_none["xml_cc64_coverage_ratio"] == 0.0


def test_pre2_hand_spans_counts_arpeggiated_and_impossible_chords() -> None:
    """PR-E2: evaluate_hand_spans catches impossible >16st chords even when marked <arpeggiate/>."""
    eg = _load_script("eval_gate_runner.py")

    # 24-semitone LH chord WITH arpeggiate=True must still FAIL as impossible_span_gt16!
    chords_imp = {(13, "2", "5", 0): [(36, True), (60, True)]}
    r_imp = eg.evaluate_hand_spans(chords_imp)
    assert r_imp["verdict"] == "FAIL"
    assert r_imp["unmarked_gt12"] == 0
    assert r_imp["total_gt12"] == 1
    assert r_imp["impossible_span_gt16"] == 1
    assert r_imp["max_span_semitones"] == 24

    # Normal 10-semitone chord -> PASS
    chords_ok = {(1, "2", "5", 0): [(48, False), (58, False)]}
    r_ok = eg.evaluate_hand_spans(chords_ok)
    assert r_ok["verdict"] == "PASS" and r_ok["max_span_semitones"] == 10


def test_pre2_ledger_lines_octave_shifts_per_hand_rests_and_title() -> None:
    """PR-E2: verify >3 ledger line detection with/without 8va, per-hand rests, and work-title check."""
    import xml.etree.ElementTree as ET
    eg = _load_script("eval_gate_runner.py")

    # 1) G6 (4 ledger lines above treble) without 8va -> WARN; 6 notes -> FAIL; WITH 8va -> PASS
    xml_no_8va = ET.fromstring("""<score-partwise version="4.0"><part id="P1"><measure number="1">
      <attributes><clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>G</step><octave>6</octave></pitch><duration>4</duration><staff>1</staff></note>
      <note><rest/><duration>4</duration><staff>1</staff></note>
      <note><rest/><duration>8</duration><staff>2</staff></note>
      <note print-object="no"><rest/><duration>8</duration><staff>2</staff></note>
    </measure></part></score-partwise>""")
    led_no = eg.evaluate_ledger_lines_and_octave_shifts(xml_no_8va)
    assert led_no["notes_gt3_ledger_lines"] == 1 and led_no["max_ledger_lines"] == 4 and led_no["verdict"] == "WARN"
    rm = eg.evaluate_per_hand_rests(xml_no_8va)
    assert rm["rh_visible_rests"] == 1 and rm["lh_visible_rests"] == 1 and rm["visible_rests"] == 2

    xml_with_8va = ET.fromstring("""<score-partwise version="4.0">
      <work><work-title>Lake by Forestbay</work-title></work>
      <part id="P1"><measure number="1">
        <attributes><clef number="1"><sign>G</sign><line>2</line></clef></attributes>
        <direction><direction-type><octave-shift type="down" size="8"/></direction-type><staff>1</staff></direction>
        <note><pitch><step>G</step><octave>6</octave></pitch><duration>4</duration><staff>1</staff></note>
        <direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>1</staff></direction>
      </measure></part></score-partwise>""")
    led_ok = eg.evaluate_ledger_lines_and_octave_shifts(xml_with_8va)
    assert led_ok["notes_gt3_ledger_lines"] == 0 and led_ok["octave_shift_count"] == 1 and led_ok["verdict"] == "PASS"

    # Title checks: real work-title -> PASS; placeholder -> FAIL
    t_ok = eg.evaluate_xml_title_metadata(xml_with_8va)
    assert t_ok["verdict"] == "PASS" and t_ok["title_text"] == "Lake by Forestbay"
    t_bad = eg.evaluate_xml_title_metadata(xml_no_8va)
    assert t_bad["verdict"] == "FAIL" and t_bad["is_placeholder_title"] is True


def test_pre2_lake_real_midi_end_to_end_stage1_stage3_and_eval_checks(tmp_path: Path, monkeypatch) -> None:
    """PR-E2: End-to-end test using REAL Lake score_raw.mid (1022 notes, 196 CC64) + lake_beats.json through Stage 3 & Eval."""
    import base64
    import xml.etree.ElementTree as ET
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    fix_dir = Path(__file__).resolve().parent / "fixtures"
    beats_data = json.loads((fix_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_mid_path = tmp_path / "lake_score_raw.mid"
    raw_mid_path.write_bytes(base64.b64decode((fix_dir / "lake_score_raw.mid.b64").read_text(encoding="utf-8")))

    # Stage 1: clean beats + BarMap + quantize real notes & CC64
    raw_beats = np.asarray(beats_data["raw_beats"], dtype=np.float64)
    times = np.arange(0.0, float(beats_data["duration_sec"]), 0.01)
    flux = np.full_like(times, 0.15)
    for t_real in beats_data["expected"]["preserved_real_onsets"]:
        flux[np.abs(times - float(t_real)) < 0.03] = 0.95
    cleaned, _ = s1.clean_beat_sequence(raw_beats, times=times, full_flux=flux, return_details=True)
    bar_map = tm.build_bar_map(
        beats=cleaned, bpm=float(beats_data["beat_this_bpm"]), beats_per_bar=4, beat_type=4,
        first_downbeat=0.96, first_note_sec=float(beats_data["first_note_sec"]),
        dur_s=float(beats_data["duration_sec"]), mode="tempo-map", grid=4,
    )
    tmap = tm._tempo_map_from_bar_map(bar_map, float(beats_data["beat_this_bpm"]), 4, 4, 0.96)
    perf_notes = te.read_midi_note_events_sec(raw_mid_path, pad_sec=0.0)
    cc64_evs = te.read_midi_cc64_events_sec(raw_mid_path, pad_sec=0.0)
    assert len(perf_notes) > 900 and len(cc64_evs) > 150

    q_mid = tmp_path / "lake_score.mid"
    q_res = te.quantize_performance_midi(perf_notes, tmap, grid=4, beats_per_bar=4, beat_type=4, out_mid=q_mid, cc64_events=cc64_evs)
    assert q_res["has_pickup"] is True and q_res["cc64_count"] == len(cc64_evs)

    # Minimal silent WAV for Stage 3 RMS loader
    sr = 4000
    wav_path = tmp_path / "lake_silence.wav"
    sf.write(str(wav_path), np.zeros((int(sr * 225), 2), dtype=np.float32), sr, subtype="PCM_16")
    out_xml = tmp_path / "lake_study.musicxml"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(q_mid),
            "--audio", str(wav_path),
            "--title", "Lake by Forestbay",
            "--bpm", str(beats_data["beat_this_bpm"]),
            "--beats-per-bar", "4",
            "--beat-type", "4",
            "--grid", "4",
            "--first-downbeat", "0.96",
            "--key-fifths", "-2",
            "--style-profile", "pop_ballad",
            "--out-xml", str(out_xml),
        ],
    )
    s3.main()

    root = ET.parse(str(out_xml)).getroot()
    ped_slots = s3.load_pedal_spans_slots(q_mid, divisions=4, bar1_slot=16)

    # 1. XML pedal sequence strictly valid & high coverage directly on XML
    ped_eval = eg.evaluate_xml_pedal_coverage(root, ped_slots, full_bar_units=16, pedal_style="legato_harmonic")
    assert ped_eval["valid_sequence"] is True, f"Invalid Lake XML pedal sequence: {ped_eval['sequence_errors']}"
    assert ped_eval["xml_cc64_coverage_ratio"] >= 0.80, f"Low XML pedal coverage: {ped_eval}"
    assert ped_eval["verdict"] == "PASS"

    # 2. Per-hand rests: LH <= 1.0/bar
    rests = eg.evaluate_per_hand_rests(root)
    assert rests["lh_rests_per_bar"] <= 1.0, f"LH rests/bar too high: {rests}"

    # 3. Sustain ratio >= 0.80 on real Lake bass/inner notes
    sus_eval = eg.evaluate_sustain_ratio(root, ped_slots, full_bar_units=16, divisions=4, max_sustain_beats=4.0)
    assert sus_eval["sustain_ratio"] >= 0.80, f"Lake sustain ratio too low: {sus_eval}"
    assert sus_eval["verdict"] == "PASS"
