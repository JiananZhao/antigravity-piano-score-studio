"""PR-E3 Unit & General-Case Regression Tests:
1. Unified production entrypoint (`piano_studio.run_production_score_pipeline`) + `--composer`/`--tempo-text` manifest persistence
2. Cost-function phrase-level cross-staff DP avoiding same-onset RH chord collisions (non-Lake general case)
3. Precise cross-bar 8va/8vb Voice-2 pitch-level conflict check (non-Lake general case)
4. Renderer-anchorable pedal stop/change alignment & Eval anchorability gate (non-Lake general case)
5. Real Lake end-to-end regression via unified production entrypoint
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "piano-score-studio" / "scripts"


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


def _write_score_midi(
    path: Path,
    tuples: list[tuple[int, int, int, int]],
    bpm: float = 72.0,
    divisions: int = 4,
    cc64_events: list[tuple[int, int]] | None = None,
) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    tps = 480 // divisions
    evs: list[tuple[int, int, str, int, int]] = []
    for st, dur, p, vel in tuples:
        evs.append((st * tps, 1, "note_on", p, vel))
        evs.append(((st + dur) * tps, 0, "note_off", p, 0))
    for st, val in (cc64_events or []):
        evs.append((st * tps, 0, "cc64", 64, val))
    evs.sort(key=lambda x: (x[0], x[1], x[3]))
    cur = 0
    for tk, _, kind, a, b in evs:
        dt = max(0, tk - cur)
        cur = tk
        if kind == "note_on":
            tr.append(mido.Message("note_on", note=a, velocity=b, time=dt))
        elif kind == "note_off":
            tr.append(mido.Message("note_off", note=a, velocity=0, time=dt))
        else:
            tr.append(mido.Message("control_change", control=a, value=b, time=dt))
    mid.tracks.append(tr)
    mid.save(str(path))


def test_e3_unified_production_entrypoint_downbeat_stage2_and_manifest(tmp_path: Path) -> None:
    """PR-E3 #4: Unified production entrypoint runs real downbeat calibration, Stage 2, Stage 3 & persists composer/tempo-text."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import piano_studio
    pm = _load_script("project_manifest.py")

    # Build a 4-bar 4/4 raw MIDI at 80 BPM (0.75s/beat) with bass on beat 1 of each bar
    bpm = 80.0
    beat_s = 60.0 / bpm
    raw_beats = np.array([0.50 + i * beat_s for i in range(16)], dtype=np.float64)
    tuples = []
    for b in range(4):
        base = b * 16
        tuples.append((base, 16, 48, 82))      # C3 bass on beat 1
        tuples.append((base + 4, 4, 64, 72))   # E4
        tuples.append((base + 8, 4, 67, 74))   # G4
        tuples.append((base + 12, 4, 72, 76))  # C5

    # Write raw performance MIDI starting at t=0.50s
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    evs = []
    for st, dur, p, vel in tuples:
        t0 = 0.50 + st * (beat_s / 4.0)
        t1 = t0 + dur * (beat_s / 4.0)
        evs.append((mido.second2tick(t0, 480, mido.bpm2tempo(bpm)), 1, p, vel))
        evs.append((mido.second2tick(t1, 480, mido.bpm2tempo(bpm)), 0, p, 0))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    cur = 0
    for tk, on, p, vel in evs:
        dt = max(0, tk - cur)
        cur = tk
        tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=vel if on else 0, time=dt))
    mid.tracks.append(tr)
    raw_mid = tmp_path / "raw_perf.mid"
    mid.save(str(raw_mid))

    res = piano_studio.run_production_score_pipeline(
        raw_midi_path=raw_mid,
        raw_beats=raw_beats,
        duration_sec=13.0,
        bpm=bpm,
        first_downbeat=None,  # exercises real calibrate_meter_and_downbeat
        first_note_sec=0.50,
        out_dir=tmp_path / "prod_run",
        title="Nocturne Study",
        composer="F. Chopin",
        tempo_text="Lento cantabile",
        beats_per_bar=4,
        beat_type=4,
        grid=4,
        key_fifths=0,
        style_profile="classical_romantic",
        preserved_onsets=[0.50, 3.50, 6.50, 9.50],
        run_stage2=True,
    )

    assert res["study_xml"].is_file()
    assert res["stage1_cal_json"].is_file()
    assert res["pitch_audit_json"] is not None and res["pitch_audit_json"].is_file()
    assert res["manifest_path"].is_file()

    mf = json.loads(res["manifest_path"].read_text(encoding="utf-8"))
    assert mf["project"]["composer"] == "F. Chopin"
    assert mf["project"]["tempo_text"] == "Lento cantabile"

    # Verify manifest parameter invalidation maps composer & tempo_text to stage3_engrave_score
    mf["stage_status"]["stage3_engrave_score"] = "done"
    mf["run_params"] = {"title": "Nocturne Study", "composer": "F. Chopin", "tempo_text": "Lento cantabile"}
    mf["run_params_hash"] = pm.compute_run_params_hash(mf["run_params"])
    inv = pm.invalidate_stale_stages(mf, {"title": "Nocturne Study", "composer": "C. Debussy", "tempo_text": "Lento cantabile"})
    assert "stage3_engrave_score" in inv

    # Verify MusicXML carries both composer and explicit tempo text
    root = ET.parse(res["study_xml"]).getroot()
    assert root.findtext(".//identification/creator[@type='composer']") == "F. Chopin"
    words = [w.text for w in root.findall(".//direction-type/words") if w.text]
    assert "Lento cantabile" in words


def test_e3_cross_staff_dp_avoids_same_onset_collision_with_rh_chord(tmp_path: Path, monkeypatch) -> None:
    """PR-E3 #1: General-case regression — LH ascending arpeggio colliding with RH chord must NOT jump into RH staff."""
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")
    pc_table = s3.SHARP_PC_SPELLING

    # Direct DP check: LH has G4+G5 (67, 79) on Beat 2 (slot 4) while RH strikes A5/C6/A6 (81, 84, 93) on Beat 2
    rh_clefs = {(1, 0): "G", (1, 4): "G", (1, 8): "G", (1, 12): "G"}
    lh_clefs = {(1, 0): "F", (1, 4): "F", (1, 8): "F", (1, 12): "F"}
    items = [
        (1, 0, 4, [55]),        # G3
        (1, 4, 4, [67, 79]),    # G4+G5 (6 ledgers in Bass, but collides with RH A5 at slot 4!)
        (1, 8, 4, [67, 74]),    # G4+D5 (3 ledgers in Bass)
    ]
    # Case A: RH strikes A5/C6/A6 at slot 4 -> severe 2nd collision (G5 vs A5)
    # Case B: RH is completely silent at slot 4 -> free to cross cleanly to Staff 1
    chosen_silent = s3.plan_cross_staff_dp(
        items=items, native_staff=2, rh_clef_map=rh_clefs, lh_clef_map=lh_clefs,
        bar_slots=16, beat_slots=4, beam_group_slots=4, pc_table=pc_table,
        opp_onset_map={}, opp_sounding_by_bar={},
    )
    assert chosen_silent[1] == 1, f"When RH is silent, high LH G4+G5 should cross to Staff 1, got {chosen_silent}"

    # Now test with colliding RH chord (A5/C6/A6) on Beat 2 where LH has a 3-ledger note G4 (67) + G4/A4 near RH A4/C5:
    items_near = [
        (1, 0, 4, [55]),
        (1, 4, 4, [69, 70]),    # A4+Bb4 (4 ledgers in Bass) colliding at unison/2nd with RH A4/B4/E5 at slot 4
        (1, 8, 4, [55]),
    ]
    chosen_collide = s3.plan_cross_staff_dp(
        items=items_near, native_staff=2, rh_clef_map=rh_clefs, lh_clef_map=lh_clefs,
        bar_slots=16, beat_slots=4, beam_group_slots=4, pc_table=pc_table,
        opp_onset_map={(1, 4): [69, 71, 76]},
        opp_sounding_by_bar={1: [(4, 8, 69), (4, 8, 71), (4, 8, 76)]},
    )
    assert chosen_collide[1] == 2, f"Same-onset 2nd/unison collision with RH must block cross-staff, got {chosen_collide}"

    # Full Stage 3 test (PR-E8 barline-only >=2-bar clef policy):
    # Bar 1: LH in bass register; Bars 2-3: LH plays G4+G5 / D5+G5 while RH plays A5/C6/A6; Bar 4: LH returns to C3.
    # Stage 3 must switch Staff 2 to Treble clef at the Bar 2 barline rather than dumping LH into Staff 1!
    tuples = [
        # Bar 1: Bass LH + Treble RH
        (0, 16, 48, 72), (0, 16, 76, 75), (0, 16, 79, 75),
        # Bar 2: LH high accompaniment G4+G5 / D5+G5 under RH A5/C6/A6
        (16, 8, 67, 72), (16, 8, 79, 72), (16, 8, 81, 80), (16, 8, 84, 80), (16, 8, 93, 80),
        (24, 8, 74, 72), (24, 8, 79, 72), (24, 8, 83, 80), (24, 8, 86, 80), (24, 8, 95, 80),
        # Bar 3: LH stays in high treble register (>= 2 bars)
        (32, 8, 67, 72), (32, 8, 79, 72), (32, 8, 81, 80), (32, 8, 84, 80), (32, 8, 93, 80),
        (40, 8, 74, 72), (40, 8, 79, 72), (40, 8, 83, 80), (40, 8, 86, 80), (40, 8, 95, 80),
        # Bar 4: LH returns to bass C3
        (48, 16, 48, 74), (48, 16, 76, 75), (48, 16, 79, 75),
    ]
    mid_p = tmp_path / "lh_rh_collide.mid"
    wav_p = tmp_path / "silence.wav"
    xml_p = tmp_path / "lh_rh_collide.musicxml"
    _write_score_midi(mid_p, tuples, bpm=64.0)
    sf.write(str(wav_p), np.zeros((4000 * 20, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(sys, "argv", [
        "stage3_engrave_study_score.py",
        "--midi", str(mid_p), "--audio", str(wav_p),
        "--title", "Collision Test", "--bpm", "64", "--beats-per-bar", "4", "--beat-type", "4",
        "--grid", "4", "--first-downbeat", "0.0", "--key-fifths", "0",
        "--style-profile", "pop_ballad", "--out-xml", str(xml_p),
    ])
    s3.main()
    root = ET.parse(xml_p).getroot()
    led = egr.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["notes_gt3_ledger_lines"] == 0, f"Expected 0 excess ledger notes, got {led}"
    # Verify Staff 2 switched to Treble clef at Bar 2 barline instead of dumping colliding LH notes onto Staff 1
    m2 = root.find(".//part/measure[@number='2']")
    assert m2 is not None
    s2_clefs = [c.findtext("sign") for c in m2.findall(".//attributes/clef") if c.attrib.get("number") == "2"]
    assert "G" in s2_clefs, f"Expected native Staff 2 Treble clef switch at Bar 2 barline, got {s2_clefs}"
    lh_on_s1 = sum(1 for n in root.findall(".//part/measure/note") if n.find("rest") is None and n.findtext("voice") in ("5", "6") and n.findtext("staff") == "1")
    assert lh_on_s1 == 0, f"Expected 0 colliding LH notes on Staff 1, got {lh_on_s1}"


def test_e3_cross_bar_8va_precise_v2_conflict_general_case() -> None:
    """PR-E3 #2: General-case regression — cross-bar 8va stays continuous when V2 is high (D6), breaks when V2 is low (C4)."""
    s3 = _load_script("stage3_engrave_study_score.py")
    pc_table = s3.SHARP_PC_SPELLING

    # Case A: V2 in Bar 2 has D6 (0 ledgers under 8va) -> v2_8va_conflict = False -> single continuous 8va across barline
    tl_continuous = [
        (1, 1, 0, [96], "G", (False, False)),       # Bar 1 C7
        (1, 1, 1, [89, 101], "G", (False, False)),  # Bar 1 F6/F7
        (2, 1, 0, [94, 98], "G", (False, False)),   # Bar 2 Bb6/D7 (V2=D6 has 0 ledgers under 8va)
        (2, 2, 0, [86], "G", (False, False)),       # Bar 2 V2 D6
    ]
    starts_a, stops_a = s3.plan_score_octave_shifts(tl_continuous, pc_table)
    assert len(starts_a) == 1 and len(stops_a) == 1, f"Expected single cross-bar 8va, got starts={starts_a}, stops={stops_a}"

    # Case B: V2 in Bar 2 has C4 (4 ledgers under 8va) -> v2_8va_conflict = True -> must break at barline
    tl_break = [
        (1, 1, 0, [96], "G", (False, False)),
        (1, 1, 1, [89, 101], "G", (False, False)),
        (2, 1, 0, [94, 98], "G", (True, False)),    # Bar 2 V2=C4 conflicts with 8va!
    ]
    starts_b, stops_b = s3.plan_score_octave_shifts(tl_break, pc_table)
    assert len(starts_b) == 2 and len(stops_b) == 2, f"Expected barline break when V2 conflicts with 8va, got starts={starts_b}, stops={stops_b}"


def test_e3_pedal_renderer_anchor_alignment_and_eval_validation(tmp_path: Path, monkeypatch) -> None:
    """PR-E3 #3: General-case regression — pedal stop inside sustaining whole/half notes aligns to Staff-2 onset/barline and Eval catches unanchored stops."""
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")

    # 2-bar piece: Bar 1 LH has a single sustaining whole note C3 (0..16), Bar 2 LH has C3 half note (0..8) + G3 half note (8..16)
    tuples = [
        (0, 16, 48, 78), (0, 8, 64, 72), (8, 8, 67, 72),
        (16, 8, 48, 78), (24, 8, 55, 76), (16, 16, 72, 74),
    ]
    # CC64 pedal held 0..16 (stop planned at slot 15 inside whole note!) and 16..24 (stop planned at slot 23 inside half note!)
    cc64 = [(0, 127), (15, 0), (16, 127), (23, 0)]
    mid_p = tmp_path / "ped_anchor.mid"
    wav_p = tmp_path / "silence.wav"
    xml_p = tmp_path / "ped_anchor.musicxml"
    _write_score_midi(mid_p, tuples, bpm=60.0, cc64_events=cc64)
    sf.write(str(wav_p), np.zeros((4000 * 10, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(sys, "argv", [
        "stage3_engrave_study_score.py",
        "--midi", str(mid_p), "--audio", str(wav_p),
        "--title", "Pedal Anchor Test", "--bpm", "60", "--beats-per-bar", "4", "--beat-type", "4",
        "--grid", "4", "--first-downbeat", "0.0", "--key-fifths", "0",
        "--style-profile", "pop_ballad", "--out-xml", str(xml_p),
    ])
    s3.main()
    root = ET.parse(xml_p).getroot()
    ped_eval = egr.evaluate_xml_pedal_coverage(root, [(0, 16), (16, 24)], 16, pedal_style="legato_harmonic")
    assert ped_eval["valid_sequence"] is True
    assert ped_eval["unanchored_pedal_count"] == 0, f"All pedals must be renderer-anchorable: {ped_eval}"
    assert ped_eval["renderer_anchor_errors"] == []

    # Negative test: corrupt Bar 2's pedal stop to land mid-half-note at slot 7 without <offset> (Verovio bug)
    m2 = root.find(".//part/measure[@number='2']")
    assert m2 is not None
    mutated = False
    # Find the final inline <pedal type="stop"/> in Bar 2 and shift it back 1 slot (to slot 7, mid-half-note)
    stop_indices = [
        idx for idx, el in enumerate(list(m2))
        if el.tag == "direction"
        and el.find(".//direction-type/pedal") is not None
        and el.find(".//direction-type/pedal").attrib.get("type") == "stop"
    ]
    if stop_indices:
        s_idx = stop_indices[-1]
        bk = ET.Element("backup")
        ET.SubElement(bk, "duration").text = "1"
        fw = ET.Element("forward")
        ET.SubElement(fw, "duration").text = "1"
        m2.insert(s_idx + 1, fw)
        m2.insert(s_idx, bk)
        mutated = True
    assert mutated, "Expected <pedal type='stop'/> in Bar 2 to corrupt to slot 7"
    bad_eval = egr.evaluate_xml_pedal_coverage(root, [(0, 16), (16, 24)], 16, pedal_style="legato_harmonic")
    assert bad_eval["unanchored_pedal_count"] >= 1
    assert len(bad_eval["renderer_anchor_errors"]) >= 1
    assert bad_eval["valid_sequence"] is False and bad_eval["verdict"] == "FAIL"


def test_e3_lake_real_midi_bar43_bar53_54_and_pedal_anchors(tmp_path: Path) -> None:
    """PR-E3 end-to-end Lake verification via unified production entrypoint."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import piano_studio
    egr = _load_script("eval_gate_runner.py")
    s3 = _load_script("stage3_engrave_study_score.py")

    fixture_dir = Path(__file__).resolve().parent / "fixtures"
    beats_obj = json.loads((fixture_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_mid = tmp_path / "lake_raw.mid"
    raw_mid.write_bytes(base64.b64decode((fixture_dir / "lake_score_raw.mid.b64").read_text(encoding="ascii")))

    res = piano_studio.run_production_score_pipeline(
        raw_midi_path=raw_mid,
        raw_beats=beats_obj["raw_beats"],
        duration_sec=float(beats_obj["duration_sec"]),
        bpm=float(beats_obj["beat_this_bpm"]),
        first_downbeat=None,
        first_note_sec=float(beats_obj["first_note_sec"]),
        out_dir=tmp_path / "lake_e3",
        title="Lake",
        composer="Forestbay",
        beats_per_bar=4,
        beat_type=4,
        grid=4,
        key_fifths=-2,
        style_profile="pop_ballad",
        preserved_onsets=beats_obj["expected"]["preserved_real_onsets"],
        run_stage2=True,
    )
    assert abs(res["first_downbeat"] - 0.96) <= 0.05, f"Lake first_downbeat misaligned: {res['first_downbeat']}s != 0.96±0.05s"
    assert res["cleaned_mid"] is not None and res["cleaned_mid"].is_file()
    root = ET.parse(res["study_xml"]).getroot()
    assert root.findtext(".//identification/creator[@type='composer']") == "Forestbay"
    assert res["manifest"]["project"]["composer"] == "Forestbay"

    # Verify total LH cross-staff notes stay tightly bounded (no Bar 43 collision flood)
    lh_s1_total = sum(
        1 for n in root.findall(".//part/measure/note")
        if n.find("rest") is None and n.findtext("voice") in ("5", "6") and n.findtext("staff") == "1"
    )
    # PR-E8 barline-only clefs eliminate mid-bar clef switches in Bars 4/43 via clean cross-staff notes
    assert lh_s1_total <= 25, f"Expected low LH cross-staff count with collision-aware DP, got {lh_s1_total}"

    # Zero excess ledger lines & zero unclosed octave shifts
    led_eval = egr.evaluate_ledger_lines_and_octave_shifts(root)
    assert led_eval["notes_gt3_ledger_lines"] == 0 and led_eval["verdict"] == "PASS"
    assert led_eval["unclosed_octave_shifts"] == 0

    bar1_sl = 16 if res["stage1_report"]["calibration"].get("has_pickup") else 0
    ped_spans = s3.load_pedal_spans_slots(None, 4, bar1_sl, pedal_spans_json=res["pedal_spans_json"])
    ped_eval = egr.evaluate_xml_pedal_coverage(root, ped_spans, 16, pedal_style="legato_harmonic")
    assert ped_eval["verdict"] == "PASS", ped_eval
    assert ped_eval["valid_sequence"] is True, ped_eval
    assert ped_eval["sequence_errors"] == [], ped_eval
    assert ped_eval["unanchored_pedal_count"] == 0, ped_eval
    assert ped_eval["renderer_anchor_errors"] == [], ped_eval


def test_e3_pedal_alignment_randomized_property_test() -> None:
    """PR-E3 Must-Fix 1 property test: 100 random pedal-span + sparse-onset scores must pass sequence & anchor Eval."""
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")
    rng = np.random.default_rng(2026)

    # First assert the exact Lake Bar 29 failure pattern (change@0, stop@7, start@12 on sparse onsets [0, 12])
    bar29_aligned = s3.align_pedal_events_to_staff_anchors(
        bar_pedal_events={28: [(0, "start")], 29: [(0, "change"), (7, "stop"), (12, "start")], 30: [(0, "change"), (15, "stop")]},
        staff2_onsets_by_bar={28: [0, 8], 29: [0, 12], 30: [0, 12]},
        bar_lengths={28: 16, 29: 16, 30: 16},
        start_bar=28,
        max_bar=30,
    )
    assert [p[1] for p in bar29_aligned[29]] == ["change", "stop", "start"], bar29_aligned[29]

    for trial in range(100):
        n_bars = int(rng.integers(3, 9))
        bar_slots = 16
        total_slots = n_bars * bar_slots
        # Generate random pedal spans including rapid <1-beat lift-and-repress gaps
        spans: list[tuple[int, int]] = []
        cur = int(rng.integers(0, 6))
        while cur < total_slots - 2:
            dur = int(rng.integers(2, 20))
            end = min(total_slots, cur + dur)
            if end > cur:
                spans.append((cur, end))
            gap = int(rng.choice([0, 0, 1, 2, 3, 4, 8]))
            cur = end + gap

        bar_peds, _ = s3.plan_bar_pedal_directions(
            pedal_spans_slots=spans,
            start_bar=1,
            max_bar=n_bars,
            bar_slots=bar_slots,
            bar1_slot=0,
            pickup_start=0,
            beat_slots=4,
            pedal_style="legato_harmonic",
        )
        # Generate sparse Staff-2 onsets (whole notes, half notes, dotted-half + quarter, etc.)
        s2_onsets: dict[int, list[int]] = {}
        bar_lens = {b: bar_slots for b in range(1, n_bars + 1)}
        for b in range(1, n_bars + 1):
            k = int(rng.integers(1, 5))
            pts = sorted(set([0] + [int(x) for x in rng.choice([2, 4, 6, 8, 10, 12, 14], size=k - 1, replace=False)]))
            s2_onsets[b] = pts

        aligned = s3.align_pedal_events_to_staff_anchors(bar_peds, s2_onsets, bar_lens, 1, n_bars)

        # Build valid MusicXML with those exact Staff-2 note durations and aligned <pedal> directions
        root = ET.Element("score-partwise", version="4.0")
        part = ET.SubElement(root, "part", id="P1")
        for b in range(1, n_bars + 1):
            m = ET.SubElement(part, "measure", number=str(b))
            if b == 1:
                attr = ET.SubElement(m, "attributes")
                ET.SubElement(attr, "divisions").text = "4"
                tm = ET.SubElement(attr, "time")
                ET.SubElement(tm, "beats").text = "4"
                ET.SubElement(tm, "beat-type").text = "4"
            ons = s2_onsets[b]
            for i_o, o_st in enumerate(ons):
                o_en = ons[i_o + 1] if (i_o + 1 < len(ons)) else bar_slots
                n_el = ET.SubElement(m, "note")
                p_el = ET.SubElement(n_el, "pitch")
                ET.SubElement(p_el, "step").text = "C"
                ET.SubElement(p_el, "octave").text = "3"
                ET.SubElement(n_el, "duration").text = str(o_en - o_st)
                ET.SubElement(n_el, "voice").text = "5"
                ET.SubElement(n_el, "staff").text = "2"
            peds_b = aligned.get(b, [])
            if peds_b:
                ET.SubElement(ET.SubElement(m, "backup"), "duration").text = str(bar_slots)
                pcur = 0
                for p_sl, ptype, p_off, p_staff in peds_b:
                    if p_sl > pcur:
                        ET.SubElement(ET.SubElement(m, "forward"), "duration").text = str(p_sl - pcur)
                        pcur = p_sl
                    dp = ET.SubElement(m, "direction", placement="below")
                    ET.SubElement(ET.SubElement(dp, "direction-type"), "pedal", type=ptype, line="yes")
                    if p_off:
                        ET.SubElement(dp, "offset").text = str(int(p_off))
                    ET.SubElement(dp, "staff").text = str(int(p_staff))
                if pcur < bar_slots:
                    ET.SubElement(ET.SubElement(m, "forward"), "duration").text = str(bar_slots - pcur)

        ev = egr.evaluate_xml_pedal_coverage(root, spans, full_bar_units=bar_slots, pedal_style="legato_harmonic")
        assert ev["valid_sequence"] is True, f"trial {trial}: {ev}"
        assert ev["sequence_errors"] == [], f"trial {trial}: {ev}"
        assert ev["renderer_anchor_errors"] == [], f"trial {trial}: {ev}"
        assert ev["unanchored_pedal_count"] == 0, f"trial {trial}: {ev}"
