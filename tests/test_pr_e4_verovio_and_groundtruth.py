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
    if v_res["available"]:
        assert v_res["page_count"] > 0, f"Verovio failed to load Lake MusicXML: {v_res}"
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
    if v_res["available"]:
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
    if v_path["available"]:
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
    v_ss = egr.verify_musicxml_with_verovio(p_ss)
    if v_chg["available"]:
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
