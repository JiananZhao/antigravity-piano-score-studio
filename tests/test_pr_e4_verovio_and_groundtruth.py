"""PR-E4 Comprehensive Test Suite:
1. E4-1: Real MIDI-derived onset/bass/chroma flux & mandatory first-downbeat assertion (±0.05s) first
2. E4-2: Cross-staff pedal anchoring onto real Staff-1 note onsets on whole-rest LH bars + real Verovio zero-warning gate
3. E4-3: Tie-locked windowed all-voice 8va/8vb planning (never toggles mid-tie; general case + Lake Bar 49)
4. E4-4: True note-by-note ground-truth benchmark (F1, hand accuracy, bar alignment) + normalized Eval thresholds
5. E4-5: Audio-independent sustain evidence & missing-CC64 WARN, harmony-driven pedal changes/bar, multi-signal Beat 1 vs Beat 3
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
import pytest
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


def _write_humanized_raw_midi(
    path: Path,
    note_sec_tuples: list[tuple[float, float, int, int]],
    cc64_sec_tuples: list[tuple[float, int]],
    tpb: int = 480,
) -> None:
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 960 ticks/sec
    evs: list[tuple[int, int, int, int]] = []
    for t0, t1, pitch, vel in note_sec_tuples:
        tk0 = max(0, int(round(t0 * 960.0)))
        tk1 = max(tk0 + 10, int(round(t1 * 960.0)))
        evs.append((tk0, 2, pitch, vel))
        evs.append((tk1, 0, pitch, 0))
    for tc, val in cc64_sec_tuples:
        evs.append((max(0, int(round(tc * 960.0))), 1, 64, val))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    cur = 0
    for tk, kind, p1, p2 in evs:
        dt = max(0, tk - cur)
        cur = tk
        if kind == 1:
            tr.append(mido.Message("control_change", channel=0, control=p1, value=p2, time=dt))
        elif kind == 2:
            tr.append(mido.Message("note_on", channel=0, note=p1, velocity=p2, time=dt))
        else:
            tr.append(mido.Message("note_off", channel=0, note=p1, velocity=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)
    mid.save(str(path))


def test_e4_1_and_e4_2_lake_downbeat_first_bar49_and_verovio_zero_warnings(tmp_path: Path) -> None:
    """E4-1 + E4-2 + E4-3 on real Lake: assert first_downbeat within 0.96±0.05s FIRST, Bar 49 single 8vb, and Verovio 0 pedal warnings."""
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
        out_dir=tmp_path / "lake_e4",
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

    # E4-1: Mandatory first-downbeat accuracy gate MUST run BEFORE any engraving assertions
    assert abs(res["first_downbeat"] - 0.96) <= 0.05, f"Lake first_downbeat misaligned: {res['first_downbeat']}s != 0.96±0.05s"
    assert len(res["stage1_report"]["calibration"]["phase_shifts"]) >= 2

    root = ET.parse(res["study_xml"]).getroot()

    # E4-3: Lake Bar 49 tied LH bass F1 must emit ONE continuous 8vb bracket (not two fragmented brackets)
    m49 = root.find(".//part/measure[@number='49']")
    assert m49 is not None
    osh49_ups = [d for d in m49.findall("direction") if (d.find(".//octave-shift") is not None and d.find(".//octave-shift").attrib.get("type") == "up")]
    assert len(osh49_ups) == 1, f"Expected 1 continuous 8vb bracket in Bar 49, got {len(osh49_ups)}"

    # E4-2: Whole-rest LH bars (Bars 29 & 46) must anchor pedals onto real Staff-1 pitched notes
    for b_num in (29, 46):
        mb = root.find(f".//part/measure[@number='{b_num}']")
        assert mb is not None
        s2_pitched = [n for n in mb.findall("note") if n.findtext("staff") == "2" and n.find("rest") is None]
        if not s2_pitched:
            ped_staves = [d.findtext("staff") for d in mb.findall("direction") if d.find(".//pedal") is not None]
            assert ped_staves and all(st == "1" for st in ped_staves), f"Bar {b_num} whole-rest LH pedals must anchor to Staff 1, got {ped_staves}"

    led_eval = egr.evaluate_ledger_lines_and_octave_shifts(root)
    assert led_eval["notes_gt3_ledger_lines"] == 0 and led_eval["unclosed_octave_shifts"] == 0

    ch_ov = egr.evaluate_cross_hand_same_pitch_overlaps(root)
    assert ch_ov["overlap_count"] == 0 and ch_ov["verdict"] == "PASS", (
        f"Lake must have 0 cross-hand same-pitch overlaps, got {ch_ov}"
    )

    bar1_sl = 16 if res["stage1_report"]["calibration"].get("has_pickup") else 0
    ped_spans = s3.load_pedal_spans_slots(None, 4, bar1_sl, pedal_spans_json=res["pedal_spans_json"])
    ped_eval = egr.evaluate_xml_pedal_coverage(root, ped_spans, 16, pedal_style="legato_harmonic")
    assert ped_eval["verdict"] == "PASS" and ped_eval["unanchored_pedal_count"] == 0, ped_eval

    # E4-2: Verify every pedal chain (start -> change* -> stop) stays on a SINGLE staff (zero cross-staff splits)
    cur_ped_staff = None
    for m_el in root.findall(".//part/measure"):
        for d_el in m_el.findall("direction"):
            ped_el = d_el.find(".//direction-type/pedal")
            if ped_el is None:
                continue
            pt = str(ped_el.attrib.get("type", "")).lower()
            st = (d_el.findtext("staff") or "2").strip()
            if pt == "start":
                cur_ped_staff = st
            elif pt == "change":
                assert st == cur_ped_staff, f"Cross-staff pedal change in Bar {m_el.attrib.get('number')}: {st} != {cur_ped_staff}"
            elif pt == "stop":
                assert st == cur_ped_staff, f"Cross-staff pedal stop in Bar {m_el.attrib.get('number')}: {st} != {cur_ped_staff}"
                cur_ped_staff = None

    # E4-2: Real Verovio verification via BOTH Path and str path (runs unconditionally in CI where verovio is installed)
    v_res = egr.verify_musicxml_with_verovio(str(res["study_xml"]))
    if not v_res["available"]:
        pytest.skip("verovio is not installed in this environment")
    assert 1 <= v_res["page_count"] <= 3, f"Lake Verovio pagination regressed (expected <=3 pages): {v_res}"
    assert v_res["verdict"] == "PASS" and len(v_res["pedal_warnings"]) == 0, f"Verovio reported pedal warnings on Lake: {v_res['pedal_warnings']}"


def test_e4_2_whole_rest_lh_bar_pedal_anchors_to_rh_and_verovio_clean(tmp_path: Path, monkeypatch) -> None:
    """E4-2 general-case regression: LH whole-measure rest bar with pedal anchors cleanly to Staff 1 real note onsets."""
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")

    # Bar 1: LH + RH normal; Bar 2: RH-only melody (LH is whole-measure rest!) with pedal change/stop/start; Bar 3: LH + RH
    tuples = [
        (0, 16, 48, 76), (0, 8, 64, 72), (8, 8, 67, 72),
        (16, 4, 72, 74), (20, 4, 74, 74), (24, 4, 76, 74), (28, 4, 79, 74),
        (32, 16, 48, 76), (32, 16, 72, 74),
    ]
    cc64 = [(0, 127), (15, 0), (16, 127), (23, 0), (28, 127), (47, 0)]
    mid_p = tmp_path / "lh_whole_rest_ped.mid"
    wav_p = tmp_path / "silence.wav"
    xml_p = tmp_path / "lh_whole_rest_ped.musicxml"
    _write_score_midi(mid_p, tuples, bpm=64.0, cc64_events=cc64)
    sf.write(str(wav_p), np.zeros((4000 * 14, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(sys, "argv", [
        "stage3_engrave_study_score.py",
        "--midi", str(mid_p), "--audio", str(wav_p),
        "--title", "Whole Rest LH Pedal Test", "--bpm", "64", "--beats-per-bar", "4", "--beat-type", "4",
        "--grid", "4", "--first-downbeat", "0.0", "--key-fifths", "0",
        "--style-profile", "pop_ballad", "--out-xml", str(xml_p),
    ])
    s3.main()
    root = ET.parse(xml_p).getroot()
    m2 = root.find(".//part/measure[@number='2']")
    assert m2 is not None
    ped_staves_m2 = [d.findtext("staff") for d in m2.findall("direction") if d.find(".//pedal") is not None]
    assert ped_staves_m2 and all(st == "1" for st in ped_staves_m2), f"Expected Staff 1 pedal anchors in LH whole-rest Bar 2, got {ped_staves_m2}"

    ped_eval = egr.evaluate_xml_pedal_coverage(root, [(0, 15), (16, 23), (28, 47)], 16, pedal_style="legato_harmonic")
    assert ped_eval["valid_sequence"] is True and ped_eval["unanchored_pedal_count"] == 0, ped_eval

    # Bar 2 beat 4 start -> Bar 3 stop is one chain; both MUST be on Staff 1 (no cross-staff split)
    m3 = root.find(".//part/measure[@number='3']")
    assert m3 is not None
    ped_staves_m3 = [d.findtext("staff") for d in m3.findall("direction") if d.find(".//pedal") is not None]
    assert ped_staves_m3 and all(st == "1" for st in ped_staves_m3), f"Expected Bar 3 chain-closing stop on Staff 1, got {ped_staves_m3}"

    v_res = egr.verify_musicxml_with_verovio(str(xml_p))
    if not v_res["available"]:
        pytest.skip("verovio is not installed in this environment")
    assert v_res["page_count"] > 0
    assert v_res["verdict"] == "PASS" and len(v_res["pedal_warnings"]) == 0, f"Verovio pedal warnings: {v_res['pedal_warnings']}"


def test_e4_2_verovio_checker_catches_known_bad_xml_and_zero_pages(tmp_path: Path) -> None:
    """E4-2 negative test: prove Verovio checker & pedal Eval actually FAIL on known-bad cross-staff/unanchored pedals & 0-page XML."""
    egr = _load_script("eval_gate_runner.py")

    # Unit-test subprocess parser directly (works even without local Verovio)
    r_zero = egr._parse_verovio_subprocess_result(0, '{"ok": false, "pages": 0, "get_log": ""}', "")
    assert r_zero["verdict"] == "FAIL" and r_zero["page_count"] == 0

    r_stderr = egr._parse_verovio_subprocess_result(
        0,
        '{"ok": true, "pages": 2, "get_log": ""}',
        "[Warning] Pedal start at measure 29 is ignored\n",
    )
    assert r_stderr["verdict"] == "FAIL" and len(r_stderr["pedal_warnings"]) == 1

    # Known-bad MusicXML: Bar 1 has pedal start on Staff 1, Bar 2 has pedal stop on Staff 2 (cross-staff split!)
    bad_xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><rest measure="yes"/><duration>16</duration><voice>5</voice><staff>2</staff></note>
      <backup><duration>16</duration></backup>
      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>1</staff></direction>
      <forward><duration>16</duration></forward>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
      <backup><duration>16</duration></backup>
      <direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type><staff>2</staff></direction>
      <forward><duration>16</duration></forward>
    </measure>
  </part>
</score-partwise>
"""
    bad_path = tmp_path / "bad_cross_staff_pedal.musicxml"
    bad_path.write_text(bad_xml, encoding="utf-8")

    # 1. Our own pedal Eval MUST catch the cross-staff mismatch and return FAIL
    bad_eval = egr.evaluate_xml_pedal_coverage(ET.fromstring(bad_xml), [(0, 31)], 16, pedal_style="legato_harmonic")
    assert bad_eval["valid_sequence"] is False and bad_eval["verdict"] == "FAIL", bad_eval

    # 2. Known-bad MusicXML for Verovio: <pedal start> and <pedal stop> anchored on the same whole note (non-advancing)
    bad_verovio_xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>1</staff></direction>
      <direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type><staff>1</staff></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    bad_v_path = tmp_path / "bad_same_note_pedal.musicxml"
    bad_v_path.write_text(bad_verovio_xml, encoding="utf-8")

    # Real Verovio (in CI) MUST catch the ignored pedal on BOTH Path and str path, and FAIL on invalid XML
    v_path = egr.verify_musicxml_with_verovio(bad_v_path)
    if not v_path["available"]:
        pytest.skip("verovio is not installed in this environment")
    assert v_path["page_count"] > 0
    assert v_path["verdict"] == "FAIL" and len(v_path["pedal_warnings"]) > 0, f"Verovio checker failed to catch bad pedal XML: {v_path}"
    v_str = egr.verify_musicxml_with_verovio(str(bad_v_path))
    assert v_str["page_count"] > 0 and v_str["verdict"] == "FAIL" and len(v_str["pedal_warnings"]) > 0, v_str
    v_inv = egr.verify_musicxml_with_verovio("<not-valid-musicxml/>")
    assert v_inv["page_count"] == 0 and v_inv["verdict"] == "FAIL", v_inv



def test_e4_2_verovio_minimal_repro_change_vs_stop_start(tmp_path: Path) -> None:
    """Minimal reproduction proving Verovio 6.4.1 drops Chain 2 start after type='change', and yields 0 warnings with stop+start."""
    egr = _load_script("eval_gate_runner.py")

    xml_template = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>2</staff></direction>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      __RETAKE_MARKER__
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>
      <direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type><staff>2</staff></direction>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>
      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>2</staff></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>
    </measure>
    <measure number="3">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type><staff>2</staff></direction>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_change = xml_template.replace(
        "__RETAKE_MARKER__",
        '<direction placement="below"><direction-type><pedal type="change" line="yes"/></direction-type><staff>2</staff></direction>',
    )
    xml_stop_start = xml_template.replace(
        "__RETAKE_MARKER__",
        '<direction placement="below"><direction-type><pedal type="stop" line="yes"/></direction-type><staff>2</staff></direction>\n'
        '      <direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><staff>2</staff></direction>',
    )

    p_chg = tmp_path / "repro_change.musicxml"
    p_ss = tmp_path / "repro_stop_start.musicxml"
    p_chg.write_text(xml_change, encoding="utf-8")
    p_ss.write_text(xml_stop_start, encoding="utf-8")

    # Both pass our own structural Eval, but Verovio 6.4.1 specifically fails on type="change" and passes on stop+start
    v_chg = egr.verify_musicxml_with_verovio(p_chg)
    if not v_chg["available"]:
        pytest.skip("verovio is not installed in this environment")
    v_ss = egr.verify_musicxml_with_verovio(p_ss)
    assert v_chg["page_count"] > 0 and v_chg["verdict"] == "FAIL" and len(v_chg["pedal_warnings"]) >= 1, (
        f"Expected Verovio 6.4.1 to drop Chain 2 start after type='change': {v_chg}"
    )
    assert v_ss["page_count"] > 0 and v_ss["verdict"] == "PASS" and len(v_ss["pedal_warnings"]) == 0, (
        f"Expected Verovio 6.4.1 to render stop+start with 0 warnings: {v_ss}"
    )

def test_e4_3_tied_deep_bass_never_splits_8vb_mid_tie(tmp_path: Path, monkeypatch) -> None:
    """E4-3 general-case regression: LH tied deep E1 bass with moving upper LH voice must emit ONE 8vb bracket, never split mid-tie."""
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")

    # Bar 1: LH holds E1 (MIDI 28) from slot 4..11 (split by split_duration into dotted-quarter 4..10 tied to 16th 10..11)
    # while upper LH plays F3 (slot 6) and F4 (slot 8), followed by B2 at slot 12.
    tuples = [
        (0, 16, 72, 74),
        (4, 7, 28, 76),   # E1 tied across slot 4..10 -> 10..11
        (6, 2, 53, 64),   # F3
        (8, 2, 65, 64),   # F4
        (12, 4, 47, 72),  # B2
    ]
    mid_p = tmp_path / "tied_8vb.mid"
    wav_p = tmp_path / "silence.wav"
    xml_p = tmp_path / "tied_8vb.musicxml"
    _write_score_midi(mid_p, tuples, bpm=60.0)
    sf.write(str(wav_p), np.zeros((4000 * 6, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(sys, "argv", [
        "stage3_engrave_study_score.py",
        "--midi", str(mid_p), "--audio", str(wav_p),
        "--title", "Tied 8vb Test", "--bpm", "60", "--beats-per-bar", "4", "--beat-type", "4",
        "--grid", "4", "--first-downbeat", "0.0", "--key-fifths", "0",
        "--out-xml", str(xml_p),
    ])
    s3.main()
    root = ET.parse(xml_p).getroot()
    ups = [el for el in root.findall(".//direction-type/octave-shift") if el.attrib.get("type") == "up"]
    assert len(ups) == 1, f"Tied E1 must stay inside ONE 8vb bracket (never split mid-tie), got {len(ups)}"
    led = egr.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["unclosed_octave_shifts"] == 0 and led["notes_gt3_ledger_lines"] == 0, led


def test_e4_4_note_by_note_ground_truth_benchmark_and_normalized_eval(tmp_path: Path) -> None:
    """E4-4: True note-by-note ground-truth comparison (auto downbeat, F1 >= 0.95, hand acc >= 0.90) + normalized Eval thresholds."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import piano_studio
    egr = _load_script("eval_gate_runner.py")
    rng = np.random.default_rng(404)

    for name, bpb, has_pu in (("gt_4_4_pickup", 4, True), ("gt_3_4_full", 3, False)):
        n_bars = 6
        first_db = 1.20 if has_pu else 0.50
        ibis = [0.80 * (1.0 + 0.10 * np.sin(2.0 * np.pi * i / 12.0)) for i in range(n_bars * bpb)]
        beats = np.concatenate([[first_db], first_db + np.cumsum(ibis)])
        dur_s = float(beats[-1] + 1.5)

        def q_to_t(q: float) -> float:
            if q < 0.0:
                return first_db + q * ibis[0]
            idx = int(min(len(beats) - 2, max(0, int(q))))
            return float(beats[idx] + (q - idx) * (beats[idx + 1] - beats[idx]))

        perf_notes: list[tuple[float, float, int, int]] = []
        cc64_evs: list[tuple[float, int]] = []
        gt_notes: list[dict] = []

        if has_pu:
            t_pu = q_to_t(-1.0) + float(rng.uniform(-0.012, 0.012))
            perf_notes.append((t_pu, t_pu + 0.35, 72, 68))
            gt_notes.append({"measure": 0, "slot": 0, "pitch": 72, "hand": 1})

        bass_seq = [48, 45, 41, 43, 48, 43]
        mel_seq = [72, 74, 76, 77, 79, 76]
        for b in range(n_bars):
            q0 = float(b * bpb)
            cc64_evs.append((q_to_t(q0), 127))
            cc64_evs.append((q_to_t(q0 + bpb - 0.15), 0))
            bp = bass_seq[b]
            mp = mel_seq[b]
            # Strong bass on Beat 1 so automatic downbeat calibration locks cleanly
            t_b = q_to_t(q0) + float(rng.uniform(-0.012, 0.012))
            perf_notes.append((t_b, t_b + 0.45, bp, 92))
            gt_notes.append({"measure": b + 1, "slot": 0, "pitch": bp, "hand": 2})
            for k in range(1, bpb):
                tk = q_to_t(q0 + k) + float(rng.uniform(-0.012, 0.012))
                ap = bp + 7 + (k % 2) * 5
                perf_notes.append((tk, tk + 0.25, ap, 60))
                gt_notes.append({"measure": b + 1, "slot": k * 4, "pitch": ap, "hand": 2})
            t_m = q_to_t(q0) + float(rng.uniform(-0.012, 0.012))
            perf_notes.append((t_m, t_m + 0.65, mp, 84))
            gt_notes.append({"measure": b + 1, "slot": 0, "pitch": mp, "hand": 1})

        raw_mid = tmp_path / f"{name}.mid"
        _write_humanized_raw_midi(raw_mid, perf_notes, cc64_evs)
        res = piano_studio.run_production_score_pipeline(
            raw_midi_path=raw_mid,
            raw_beats=beats,
            duration_sec=dur_s,
            bpm=60.0 / float(np.median(ibis)),
            first_downbeat=None,  # True automatic downbeat inference
            first_note_sec=min(x[0] for x in perf_notes),
            out_dir=tmp_path / name,
            title=f"E4 GT {name}",
            beats_per_bar=bpb,
            beat_type=4,
            grid=4,
            key_fifths=0,
            style_profile="pop_ballad",
            run_stage2=False,
        )
        # First assertion: auto-inferred downbeat accuracy within ±0.05s
        assert abs(res["first_downbeat"] - first_db) <= 0.05, f"{name}: downbeat {res['first_downbeat']} != {first_db}"

        root = ET.parse(res["study_xml"]).getroot()
        nbn = egr.evaluate_note_by_note_ground_truth(root, gt_notes, full_bar_units=bpb * 4, slot_tol=1)
        assert nbn["note_f1"] >= 0.95, f"{name} note-by-note F1 too low: {nbn}"
        assert nbn["hand_accuracy"] >= 0.90, f"{name} hand accuracy too low: {nbn}"
        assert nbn["bar_accuracy"] >= 0.95, f"{name} bar accuracy too low: {nbn}"

    # Normalized Eval threshold check: 8 excess ledger notes out of 1000 notes (0.8%) -> WARN, not FAIL
    big_root = ET.Element("score-partwise", version="4.0")
    part = ET.SubElement(big_root, "part", id="P1")
    for b in range(1, 101):
        m = ET.SubElement(part, "measure", number=str(b))
        if b == 1:
            attr = ET.SubElement(m, "attributes")
            ET.SubElement(attr, "divisions").text = "4"
            c1 = ET.SubElement(attr, "clef", number="1")
            ET.SubElement(c1, "sign").text = "G"
            ET.SubElement(c1, "line").text = "2"
        for k in range(10):
            n = ET.SubElement(m, "note")
            p = ET.SubElement(n, "pitch")
            # 8 notes across 100 bars with 4 ledgers (G6), rest C5 (0 ledgers)
            if b <= 8 and k == 0:
                ET.SubElement(p, "step").text = "G"
                ET.SubElement(p, "octave").text = "6"
            else:
                ET.SubElement(p, "step").text = "C"
                ET.SubElement(p, "octave").text = "5"
            ET.SubElement(n, "duration").text = "2"
            ET.SubElement(n, "voice").text = "1"
            ET.SubElement(n, "staff").text = "1"
    norm_led = egr.evaluate_ledger_lines_and_octave_shifts(big_root)
    assert norm_led["notes_gt3_ledger_lines"] == 8
    assert norm_led["excess_ledger_pct"] == 0.8
    assert norm_led["verdict"] == "WARN", f"Expected percentage-normalized WARN for 0.8% excess ledgers, got {norm_led}"


def test_e4_5_audio_sustain_evidence_harmony_pedal_and_multimodal_beat1_vs_beat3() -> None:
    """E4-5: Audio sustain detection + missing-CC64 WARN, harmony-driven 2 changes/bar, and multi-signal Beat 1 vs Beat 3."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")

    # 1. Audio-independent sustain detection: sustained tone (tau=0.7s) vs dry staccato (tau=0.05s)
    sr = 16000
    t = np.arange(int(sr * 5.0), dtype=np.float64) / sr
    sus_sig = np.zeros_like(t)
    dry_sig = np.zeros_like(t)
    for t0 in (0.4, 1.4, 2.4, 3.4):
        m = (t >= t0) & (t < t0 + 0.9)
        tt = t[m] - t0
        tone = np.sin(2.0 * np.pi * 220.0 * tt) + 0.5 * np.sin(2.0 * np.pi * 330.0 * tt)
        sus_sig[m] += 0.4 * np.exp(-tt / 0.65) * tone
        dry_sig[m] += 0.4 * np.exp(-tt / 0.05) * tone

    ev_sus = egr.detect_audio_sustain_evidence(sus_sig, sr)
    ev_dry = egr.detect_audio_sustain_evidence(dry_sig, sr)
    assert ev_sus["sustain_detected"] is True, ev_sus
    assert ev_dry["sustain_detected"] is False, ev_dry

    # When CC64 is absent but audio shows sustain resonance, Eval emits WARN with missing_cc64_warning
    empty_xml = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1">'
        '<attributes><divisions>4</divisions></attributes>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>'
        '</measure></part></score-partwise>'
    )
    ped_warn = egr.evaluate_xml_pedal_coverage(empty_xml, [], 16, pedal_style="legato_harmonic", audio_sustain_evidence=ev_sus)
    assert ped_warn["verdict"] == "WARN" and ped_warn["missing_cc64_warning"] is not None, ped_warn

    # 2. Harmony-driven pedal changes/bar: even with default max_changes_per_bar=1, harmony_change_slots unlocks 2 changes/bar
    spans_2chg = [(0, 8), (8, 16), (16, 24), (24, 32)]
    ev_no_harm, _ = s3.plan_bar_pedal_directions(spans_2chg, 1, 2, 16, 0, 0, 4, max_changes_per_bar=1)
    ev_with_harm, _ = s3.plan_bar_pedal_directions(
        spans_2chg, 1, 2, 16, 0, 0, 4, max_changes_per_bar=1, harmony_change_slots={8, 24}
    )
    cnt_no_harm = sum(1 for v in ev_no_harm.values() for _, pt in v if pt == "change")
    cnt_with_harm = sum(1 for v in ev_with_harm.values() for _, pt in v if pt == "change")
    assert cnt_with_harm > cnt_no_harm, f"harmony_change_slots must unlock mid-bar changes at max_changes_per_bar=1: {cnt_with_harm} vs {cnt_no_harm}"

    # Verify production detect_harmony_change_slots detects mid-bar C major (slot 0) -> F major (slot 8) shift
    harm_notes = [
        s3.RawNote(start_slot=0, dur=8, pitch=48, hand=2),
        s3.RawNote(start_slot=0, dur=8, pitch=64, hand=1),
        s3.RawNote(start_slot=0, dur=8, pitch=67, hand=1),
        s3.RawNote(start_slot=8, dur=8, pitch=41, hand=2),
        s3.RawNote(start_slot=8, dur=8, pitch=65, hand=1),
        s3.RawNote(start_slot=8, dur=8, pitch=69, hand=1),
    ]
    detected_h = s3.detect_harmony_change_slots(harm_notes, bar_slots=16, bar1_slot=0, pickup_start=0, beat_slots=4)
    assert 8 in detected_h, f"Expected mid-bar harmony change at slot 8, got {detected_h}"

    # 3. Multi-signal Beat 1 vs Beat 3 phase discrimination
    n_beats = 32
    f_bass = np.array([0.85, 0.20, 0.80, 0.20] * 8, dtype=np.float64)  # Bass almost equal on Beat 1 & Beat 3
    f_harm = np.array([0.95, 0.15, 0.25, 0.15] * 8, dtype=np.float64)  # Harmony changes strongly on Beat 1
    f_full = np.array([0.90, 0.30, 0.45, 0.30] * 8, dtype=np.float64)  # Phrase accent on Beat 1
    s_p0 = s1.score_beat1_vs_beat3_phase(f_bass, f_harm, f_full, cycle_len=4, phase=0)
    s_p2 = s1.score_beat1_vs_beat3_phase(f_bass, f_harm, f_full, cycle_len=4, phase=2)
    assert s_p0["score"] > 0.5 and s_p0["score"] > s_p2["score"] + 1.0, (s_p0, s_p2)



def _synth_piano_wav_from_notes(
    note_sec_tuples: list[tuple[float, float, int, int]],
    dur_s: float,
    sr: int = 22050,
    decay_tau: float = 0.35,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize an independent harmonic piano-like WAV with natural decay and realistic room noise floor."""
    n = int(round(dur_s * sr))
    gen = rng if rng is not None else np.random.default_rng(0)
    sig = gen.normal(0.0, 8e-4, size=n)
    for t0, t1, pitch, vel in note_sec_tuples:
        i0 = max(0, int(round(t0 * sr)))
        dur_n = min(n - i0, int(round(max(1.2, t1 - t0 + 0.6) * sr)))
        if i0 >= n or dur_n <= 0:
            continue
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        tt = np.arange(dur_n, dtype=np.float64) / sr
        amp = 0.28 * (max(20, min(127, vel)) / 100.0)
        env = np.minimum(1.0, tt / 0.005) * np.exp(-tt / decay_tau)
        wave = (
            1.0 * np.sin(2.0 * np.pi * f0 * tt)
            + 0.50 * np.sin(2.0 * np.pi * 2.0 * f0 * tt)
            + 0.25 * np.sin(2.0 * np.pi * 3.0 * f0 * tt)
            + 0.12 * np.sin(2.0 * np.pi * 4.0 * f0 * tt)
        )
        sig[i0 : i0 + dur_n] += amp * env * wave
    peak = float(np.max(np.abs(sig))) if len(sig) else 0.0
    if peak > 0.85:
        sig = sig * (0.85 / peak)
    return sig


def test_e5_production_eval_gate_wires_audio_sustain_evidence_for_missing_cc64(tmp_path: Path, monkeypatch) -> None:
    """Follow-up #1: Production eval_gate_runner.main() passes audio_sustain_evidence into evaluate_xml_pedal_coverage,
    emitting WARN + missing_cc64_warning when sustained audio lacks CC64, and PASS on dry audio."""
    egr = _load_script("eval_gate_runner.py")
    rubric_path = REPO_ROOT / "skills" / "piano-score-studio" / "references" / "eval_rubric_v2.json"

    sr = 16000
    t = np.arange(int(sr * 5.0), dtype=np.float64) / sr
    sus_sig = np.zeros_like(t)
    dry_sig = np.zeros_like(t)
    for t0 in (0.4, 1.4, 2.4, 3.4):
        m = (t >= t0) & (t < t0 + 0.9)
        tt = t[m] - t0
        tone = np.sin(2.0 * np.pi * 220.0 * tt) + 0.5 * np.sin(2.0 * np.pi * 330.0 * tt)
        sus_sig[m] += 0.35 * np.exp(-tt / 0.65) * tone
        dry_sig[m] += 0.35 * np.exp(-tt / 0.05) * tone

    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <work><work-title>Sustain Evidence Production Test</work-title></work>
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_p = tmp_path / "no_cc64.musicxml"
    xml_p.write_text(xml_text, encoding="utf-8")

    mid_p = tmp_path / "no_cc64.mid"
    _write_score_midi(mid_p, [(0, 16, 72, 76), (0, 16, 48, 56), (16, 16, 67, 74), (16, 16, 43, 54)], bpm=60.0, cc64_events=None)

    triage_p = tmp_path / "triage.json"
    triage_p.write_text(
        json.dumps({
            "recommended_filename": "orig.wav",
            "candidates": [{
                "filename": "orig.wav",
                "clipping_count": 0,
                "click_jumps_gt_0.1": 0,
                "dropouts_lt_-70dB": 0,
                "strong_harmonic_mono_cancel_gt_6dB_pct": 0.0,
                "first_note_sec": 0.4,
            }],
        }),
        encoding="utf-8",
    )
    pa_p = tmp_path / "pitch_audit.json"
    pa_p.write_text(json.dumps({"confirmed_ghost_count": 0, "out_of_scale_checked_pct": 100.0, "out_of_scale_count": 0, "weak_out_of_scale_count": 0}), encoding="utf-8")
    dyn_md = tmp_path / "dynamics_plan.md"
    dyn_md.write_text("# plan\n", encoding="utf-8")
    dyn_csv = tmp_path / "dynamics.csv"
    dyn_csv.write_text("bar,lh_db,rh_db\n1,-20,-15\n", encoding="utf-8")

    def _run_eval_with_audio(sig: np.ndarray, tag: str) -> dict:
        orig_wav = tmp_path / f"orig_{tag}.wav"
        cal_wav = tmp_path / f"cal_{tag}.wav"
        out_json = tmp_path / f"eval_{tag}.json"
        stereo = np.column_stack([sig, sig]).astype(np.float32)
        sf.write(str(orig_wav), stereo, sr, subtype="PCM_16")
        sf.write(str(cal_wav), stereo, sr, subtype="PCM_16")
        monkeypatch.setattr(sys, "argv", [
            "eval_gate_runner.py",
            "--rubric", str(rubric_path),
            "--triage", str(triage_p),
            "--pitch-audit", str(pa_p),
            "--dynamics-plan", str(dyn_md),
            "--dynamics-csv", str(dyn_csv),
            "--xml", str(xml_p),
            "--skip-pdf",
            "--midi", str(mid_p),
            "--orig-audio", str(orig_wav),
            "--cal-audio", str(cal_wav),
            "--bpm", "60",
            "--beats-per-bar", "4",
            "--first-downbeat", "0.4",
            "--style-profile", "pop_ballad",
            "--out", str(out_json),
        ])
        try:
            egr.main()
        except SystemExit:
            pass
        assert out_json.is_file()
        report = json.loads(out_json.read_text(encoding="utf-8"))
        for st in report["stages"]:
            for chk in st["checks"]:
                if chk["id"] == "s3_r1_rests_durations":
                    return chk
        raise AssertionError("s3_r1_rests_durations check missing from eval report")

    chk_sus = _run_eval_with_audio(sus_sig, "sustained")
    assert chk_sus["measured"]["audio_sustain_detected"] is True, chk_sus
    assert chk_sus["measured"]["pedal_status"] == "WARN", chk_sus
    assert chk_sus["measured"]["missing_cc64_warning"] is not None, chk_sus
    assert chk_sus["status"] == "WARN", chk_sus

    chk_dry = _run_eval_with_audio(dry_sig, "dry")
    assert chk_dry["measured"]["audio_sustain_detected"] is False, chk_dry
    assert chk_dry["measured"]["pedal_status"] == "PASS", chk_dry
    assert chk_dry["measured"]["missing_cc64_warning"] is None, chk_dry


def test_e5_harder_note_by_note_benchmark_noisy_beats_register_overlap_and_independent_audio(tmp_path: Path) -> None:
    """Follow-up #2: Harder note-by-note benchmark with independent synthesized piano WAV (not MIDI-derived flux),
    noisy beat-tracker input (±25ms beat error), ±25ms performance jitter, varied/softer bass (65-74 vel),
    syncopated RH phrasing, and overlapping LH/RH middle register (LH up to E4=64, RH down to B3=59)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import piano_studio
    egr = _load_script("eval_gate_runner.py")
    rng = np.random.default_rng(505)

    bpb = 4
    n_bars = 8
    first_db = 1.00
    ibis = [0.78 * (1.0 + 0.11 * np.sin(2.0 * np.pi * i / 14.0)) for i in range(n_bars * bpb)]
    true_beats = np.concatenate([[first_db], first_db + np.cumsum(ibis)])
    dur_s = float(true_beats[-1] + 2.0)

    def q_to_t(q: float) -> float:
        idx = int(min(len(true_beats) - 2, max(0, int(q))))
        return float(true_beats[idx] + (q - idx) * (true_beats[idx + 1] - true_beats[idx]))

    perf_notes: list[tuple[float, float, int, int]] = []
    cc64_evs: list[tuple[float, int]] = []
    gt_notes: list[dict] = []

    prog = [
        # (lh_b1, lh_b2, lh_b3, lh_b4, rh_b1, rh_b2_5, bass_vel)
        (36, 48, 55, 60, 67, 64, 74),  # Bar 1: C maj (LH climbs to C4=60)
        (45, 52, 57, 60, 64, 62, 66),  # Bar 2: A min (softer bass 66, LH reaches C4=60)
        (41, 48, 53, 57, 60, 59, 70),  # Bar 3: F maj (RH dips to C4/B3 = 60/59)
        (43, 50, 55, 59, 62, 60, 65),  # Bar 4: G maj (softer bass 65, RH at D4/C4 = 62/60)
        (36, 48, 55, 64, 69, 67, 74),  # Bar 5: C maj (LH climbs to E4=64)
        (45, 52, 57, 60, 65, 64, 68),  # Bar 6: A min
        (41, 48, 53, 60, 62, 64, 70),  # Bar 7: F maj (LH C4=60 right under RH D4=62)
        (43, 50, 55, 59, 67, 64, 72),  # Bar 8: G maj
    ]

    for b, (lb, l2, l3, l4, r1, r25, bvel) in enumerate(prog):
        q0 = float(b * bpb)
        cc64_evs.append((q_to_t(q0), 127))
        cc64_evs.append((q_to_t(q0 + bpb - 0.15), 0))
        for k, (p, v) in enumerate(((lb, bvel), (l2, 56), (l3, 58), (l4, 56))):
            tj = q_to_t(q0 + k) + float(rng.uniform(-0.025, 0.025))
            perf_notes.append((tj, tj + (0.75 if k == 0 else 0.45), p, v))
            gt_notes.append({"measure": b + 1, "slot": k * 4, "pitch": p, "hand": 2})
        # Syncopated RH melody on Beat 1 & Beat 2.5 (slot 6)
        for q_off, sl_off, p in ((0.0, 0, r1), (1.5, 6, r25)):
            tj = q_to_t(q0 + q_off) + float(rng.uniform(-0.025, 0.025))
            perf_notes.append((tj, tj + 0.65, p, 78))
            gt_notes.append({"measure": b + 1, "slot": sl_off, "pitch": p, "hand": 1})

    # Noisy beat-tracker output (±25ms beat error, NOT ground-truth beats)
    noisy_beats = true_beats + rng.uniform(-0.025, 0.025, size=len(true_beats))

    # Independent synthesized audio WAV (Stage 1 extracts onset/bass/chroma flux from WAV, NOT from MIDI)
    sr = 22050
    wav_path = tmp_path / "harder_gt.wav"
    audio_sig = _synth_piano_wav_from_notes(perf_notes, dur_s=dur_s, sr=sr, decay_tau=0.35, rng=rng)
    sf.write(str(wav_path), np.column_stack([audio_sig, audio_sig]).astype(np.float32), sr, subtype="PCM_16")

    raw_mid = tmp_path / "harder_gt.mid"
    _write_humanized_raw_midi(raw_mid, perf_notes, cc64_evs)

    res = piano_studio.run_production_score_pipeline(
        raw_midi_path=raw_mid,
        audio_path=wav_path,
        raw_beats=noisy_beats,
        duration_sec=dur_s,
        bpm=60.0 / float(np.median(ibis)),
        first_downbeat=None,  # Automatic downbeat inference from independent audio + noisy beats
        first_note_sec=min(x[0] for x in perf_notes),
        out_dir=tmp_path / "harder_gt_run",
        title="Harder GT Benchmark",
        beats_per_bar=bpb,
        beat_type=4,
        grid=4,
        key_fifths=0,
        style_profile="pop_ballad",
        run_stage2=False,
    )

    assert abs(res["first_downbeat"] - first_db) <= 0.06, f"Harder GT downbeat error: {res['first_downbeat']} != {first_db}"
    root = ET.parse(res["study_xml"]).getroot()
    nbn = egr.evaluate_note_by_note_ground_truth(root, gt_notes, full_bar_units=bpb * 4, slot_tol=1)
    assert nbn["note_f1"] >= 0.90, f"Harder GT note F1 too low: {nbn}"
    assert nbn["bar_accuracy"] >= 0.92, f"Harder GT bar accuracy too low: {nbn}"
    naive_c4_acc = sum(1 for g in gt_notes if (1 if int(g["pitch"]) >= 60 else 2) == int(g["hand"])) / len(gt_notes)
    assert nbn["hand_accuracy"] >= 0.95, f"Harder GT hand accuracy too low under register overlap: {nbn} (naive_c4={naive_c4_acc:.4f})"
    assert nbn["hand_accuracy"] > naive_c4_acc + 0.05, f"split_hands must clearly beat naive C4 split ({naive_c4_acc:.4f}): {nbn}"


def test_e5_cross_hand_same_pitch_overlap_truncation_tie_break_and_eval(tmp_path: Path, monkeypatch) -> None:
    """Verify cross-hand same-pitch overlap truncation/tie-breaking in Stage 3 and detection in Eval."""
    s3 = _load_script("stage3_engrave_study_score.py")
    egr = _load_script("eval_gate_runner.py")

    # 1. Note-level truncation + same-slot unison dedup
    raw = [
        s3.RawNote(start_slot=0, dur=8, pitch=63, hand=1),
        s3.RawNote(start_slot=4, dur=4, pitch=63, hand=2),
        s3.RawNote(start_slot=8, dur=4, pitch=60, hand=1),
        s3.RawNote(start_slot=8, dur=4, pitch=60, hand=2),
    ]
    n_note = s3.resolve_cross_hand_same_pitch_overlaps_notes(raw)
    assert n_note == 2
    assert raw[0].dur == 4, f"Expected RH Eb4 truncated to dur=4, got {raw[0].dur}"
    assert len([n for n in raw if n.start_slot == 8 and n.pitch == 60]) == 1

    # 2. Bar-level cross-bar tie breaking + mid-bar held chord truncation (Lake Bar 16 pattern)
    bv = {
        (1, 1): ([s3.ChordEvent(12, 4, [s3.BarSegment(1, 12, 4, 60, 1, tie_stop=False, tie_start=True)])], None),
        (1, 2): ([s3.ChordEvent(0, 16, [s3.BarSegment(1, 0, 16, 48, 2)])], None),
        (2, 1): ([s3.ChordEvent(0, 8, [s3.BarSegment(2, 0, 8, 60, 1, tie_stop=True, tie_start=False)])], None),
        (2, 2): ([s3.ChordEvent(0, 4, [s3.BarSegment(2, 0, 4, 60, 2, tie_stop=False, tie_start=False)])], None),
        (3, 1): ([s3.ChordEvent(0, 8, [s3.BarSegment(3, 0, 8, p, 1) for p in (53, 58, 60)])], None),
        (3, 2): ([s3.ChordEvent(4, 4, [s3.BarSegment(3, 4, 4, p, 2) for p in (53, 58, 60)])], None),
    }
    n_bar = s3.resolve_cross_hand_same_pitch_overlaps_bars(bv, 1, 3, 16, 0)
    s3.reconcile_cross_bar_ties(bv, 1, 3, 16, 0)
    assert n_bar == 2
    assert bv[(1, 1)][0][0].segs[0].tie_start is False, "Broken incoming tie must clear preceding outgoing tie_start"
    assert bv[(2, 1)][0] == [], "Conflicting RH tie_stop at Bar 2 beat 1 must be dropped"
    assert bv[(3, 1)][0][0].dur == 4, f"Bar 3 RH chord must be truncated to dur=4, got {bv[(3, 1)][0][0].dur}"

    # 3. Eval catches both intra-bar tied overlaps and cross-bar tied overlaps, and passes on clean XML
    bad_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><tie type="start"/><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><tie type="stop"/><tie type="start"/><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><rest/><duration>8</duration><voice>5</voice><type>half</type><staff>2</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>5</voice><type>half</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><tie type="stop"/><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><rest/><duration>8</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>5</voice><type>half</type><staff>2</staff></note>
      <note><rest/><duration>8</duration><voice>5</voice><type>half</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
    bad_ev = egr.evaluate_cross_hand_same_pitch_overlaps(ET.fromstring(bad_xml))
    assert bad_ev["verdict"] == "FAIL" and bad_ev["overlap_count"] == 2 and bad_ev["affected_bars"] == [1, 2], bad_ev

    clean_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><rest/><duration>8</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><rest/><duration>8</duration><voice>5</voice><type>half</type><staff>2</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>5</voice><type>half</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
    clean_ev = egr.evaluate_cross_hand_same_pitch_overlaps(ET.fromstring(clean_xml))
    assert clean_ev["verdict"] == "PASS" and clean_ev["overlap_count"] == 0, clean_ev

    # 4. End-to-end Stage 3 engraving with overlapping middle-register sustain & pedal bridging produces 0 overlaps
    tuples = [
        (0, 8, 63, 76), (0, 8, 70, 78), (0, 16, 46, 74),
        (4, 4, 63, 70), (8, 8, 63, 76), (8, 8, 67, 76),
        (12, 8, 60, 74),
        (16, 8, 53, 72), (16, 8, 58, 72), (16, 8, 60, 74), (16, 8, 72, 78),
        (20, 4, 53, 70), (20, 4, 58, 70), (20, 4, 60, 70),
        (24, 8, 46, 74), (24, 8, 65, 76),
    ]
    cc64 = [(0, 127), (15, 0), (16, 127), (31, 0)]
    mid_p = tmp_path / "cross_hand_overlap.mid"
    wav_p = tmp_path / "cross_hand_overlap.wav"
    xml_p = tmp_path / "cross_hand_overlap.musicxml"
    _write_score_midi(mid_p, tuples, bpm=64.0, cc64_events=cc64)
    sf.write(str(wav_p), np.zeros((4000 * 10, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(sys, "argv", [
        "stage3_engrave_study_score.py",
        "--midi", str(mid_p), "--audio", str(wav_p),
        "--title", "Cross Hand Overlap Test", "--bpm", "64", "--beats-per-bar", "4", "--beat-type", "4",
        "--grid", "4", "--first-downbeat", "0.0", "--key-fifths", "-2",
        "--style-profile", "pop_ballad", "--out-xml", str(xml_p),
    ])
    s3.main()
    e2e_ev = egr.evaluate_cross_hand_same_pitch_overlaps(ET.parse(xml_p).getroot())
    assert e2e_ev["overlap_count"] == 0 and e2e_ev["verdict"] == "PASS", f"Stage 3 emitted cross-hand overlaps: {e2e_ev}"


def test_e6_per_note_chord_truncation_preserves_non_colliding_tones_and_avoids_extra_rests() -> None:
    """PR-E6: When only one note of a multi-note chord collides with the opposite hand (e.g. RH C4+E4, LH re-strikes C4),
    split only the colliding pitch into the free second voice so E4 keeps its full duration with 0 extra visible rests."""
    s3 = _load_script("stage3_engrave_study_score.py")

    # Case 1: RH holds C4(60)+E4(64) for half note (slot 0..8), LH re-strikes C4(60) at beat 2 (slot 4)
    bv = {
        (1, 1): (
            [
                s3.ChordEvent(0, 8, [s3.BarSegment(1, 0, 8, 60, 1), s3.BarSegment(1, 0, 8, 64, 1)]),
                s3.ChordEvent(8, 8, [s3.BarSegment(1, 8, 8, 67, 1)]),
            ],
            None,
        ),
        (1, 2): (
            [
                s3.ChordEvent(0, 4, [s3.BarSegment(1, 0, 4, 48, 2)]),
                s3.ChordEvent(4, 4, [s3.BarSegment(1, 4, 4, 60, 2)]),
                s3.ChordEvent(8, 8, [s3.BarSegment(1, 8, 8, 48, 2)]),
            ],
            None,
        ),
    }
    nf = s3.resolve_cross_hand_same_pitch_overlaps_bars(bv, 1, 1, 16, 0)
    s3.reconcile_cross_bar_ties(bv, 1, 1, 16, 0)
    assert nf >= 1
    v1_rh, v2_rh = bv[(1, 1)]
    # E4(64) keeps full dur=8 in v1; only C4(60) is truncated to dur=4 in v2
    assert len(v1_rh) == 2 and v1_rh[0].dur == 8 and [s.pitch for s in v1_rh[0].segs] == [64]
    assert v2_rh is not None and len(v2_rh) == 1 and v2_rh[0].dur == 4 and [s.pitch for s in v2_rh[0].segs] == [60]

    # Splitting into v2 (hide_all_rests=True) must introduce ZERO visible rests in RH
    at_v1 = s3.build_voice_atoms(v1_rh, 16, v2_rh, 4, 4, 4)
    at_v2 = s3.build_voice_atoms(v2_rh, 16, v1_rh, 4, 4, 4, hide_all_rests=True)
    vis_rests = sum(1 for a in at_v1 + at_v2 if a.is_rest and a.print_object)
    assert vis_rests == 0, f"Expected 0 visible rests in RH after per-note chord split, got {vis_rests}"

    # Case 2: Busy-v2 fallback (v2 already occupied on slot 0..8) truncates safely without creating a 3rd voice
    bv_busy = {
        (1, 1): (
            [s3.ChordEvent(0, 8, [s3.BarSegment(1, 0, 8, 60, 1), s3.BarSegment(1, 0, 8, 64, 1)])],
            [s3.ChordEvent(0, 8, [s3.BarSegment(1, 0, 8, 55, 1)])],
        ),
        (1, 2): ([s3.ChordEvent(4, 4, [s3.BarSegment(1, 4, 4, 60, 2)])], None),
    }
    s3.resolve_cross_hand_same_pitch_overlaps_bars(bv_busy, 1, 1, 16, 0)
    assert bv_busy[(1, 1)][0][0].dur == 4
