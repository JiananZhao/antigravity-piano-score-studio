"""PR-D Unit Tests: MusicXML work/composer metadata, BPM/style tempo text, grouped cross-staff, and Bar 34 continuous 8va."""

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


def _write_score_midi(path: Path, tuples: list[tuple[int, int, int, int]], bpm: float = 61.0, divisions: int = 4) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    tps = 480 // divisions
    evs = []
    for st, dur, p, vel in tuples:
        evs.append((st * tps, 1, p, vel))
        evs.append(((st + dur) * tps, 0, p, 0))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    cur = 0
    for tk, on, p, vel in evs:
        dt = max(0, tk - cur)
        cur = tk
        if on:
            tr.append(mido.Message("note_on", channel=0, note=p, velocity=vel, time=dt))
        else:
            tr.append(mido.Message("note_off", channel=0, note=p, velocity=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)
    mid.save(str(path))


def test_pr_d_work_title_composer_tempo_text_and_final_barline(tmp_path: Path, monkeypatch) -> None:
    """PR-D: MusicXML emits <work><work-title>, <movement-title>, <creator type=composer>, BPM tempo text, and light-heavy barline."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    assert s3.select_tempo_expression(52.0) == "Largo espressivo"
    assert s3.select_tempo_expression(61.0) == "Adagio espressivo"
    assert s3.select_tempo_expression(74.0) == "Andante espressivo"
    assert s3.select_tempo_expression(88.0) == "Moderato espressivo"
    assert s3.select_tempo_expression(130.0) == "Allegro"
    assert s3.select_tempo_expression(61.0, explicit_text="Lento cantabile") == "Lento cantabile"

    mid_p = tmp_path / "meta.mid"
    wav_p = tmp_path / "meta.wav"
    xml_p = tmp_path / "meta.musicxml"
    _write_score_midi(mid_p, [(0, 16, 48, 68), (0, 16, 72, 76)], bpm=61.0, divisions=4)
    sf.write(str(wav_p), np.zeros((4000 * 6, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_p), "--audio", str(wav_p),
            "--title", "Lake by Forestbay", "--composer", "Forestbay",
            "--bpm", "61", "--beats-per-bar", "4", "--beat-type", "4", "--grid", "4",
            "--first-downbeat", "0.0", "--key-fifths", "-2", "--out-xml", str(xml_p),
        ],
    )
    s3.main()
    root = ET.parse(str(xml_p)).getroot()

    assert root.findtext("work/work-title") == "Lake by Forestbay"
    assert root.findtext("movement-title") == "Lake by Forestbay"
    comp = root.find("identification/creator[@type='composer']")
    assert comp is not None and comp.text == "Forestbay"
    title_eval = eg.evaluate_xml_title_metadata(root)
    assert title_eval["verdict"] == "PASS" and title_eval["has_work_or_movement_title"] is True

    words = [el.text for el in root.findall(".//direction-type/words")]
    assert "Adagio espressivo" in words
    last_m = root.findall(".//part/measure")[-1]
    assert last_m.findtext("barline[@location='right']/bar-style") == "light-heavy"


def test_pr_d_bar34_brief_dip_single_8va_bracket_and_lake_regression(tmp_path: Path, monkeypatch) -> None:
    """PR-D: Brief <=2-ledger dip inside an 8va phrase keeps ONE continuous 8va bracket (fixes Lake Bar 34 double 8va)."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    # Synthetic Bar 34 pattern: Bb6(94), A6(93), brief dip A4(69)+A5(81), then G6(91)
    tuples = [
        (0, 4, 94, 76), (4, 4, 93, 76), (8, 2, 69, 70), (8, 2, 81, 74), (10, 6, 91, 76),
        (0, 16, 46, 66),
    ]
    mid_p = tmp_path / "bar34.mid"
    wav_p = tmp_path / "bar34.wav"
    xml_p = tmp_path / "bar34.musicxml"
    _write_score_midi(mid_p, tuples, bpm=61.0, divisions=4)
    sf.write(str(wav_p), np.zeros((4000 * 6, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_p), "--audio", str(wav_p), "--title", "Bar 34 8va Test",
            "--bpm", "61", "--beats-per-bar", "4", "--beat-type", "4", "--grid", "4",
            "--first-downbeat", "0.0", "--key-fifths", "-2", "--out-xml", str(xml_p),
        ],
    )
    s3.main()
    root = ET.parse(str(xml_p)).getroot()
    downs = [el for el in root.findall(".//direction-type/octave-shift") if el.attrib.get("type") == "down"]
    assert len(downs) == 1, f"Expected ONE continuous 8va bracket across brief dip, got {len(downs)}"
    led = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["unclosed_octave_shifts"] == 0 and led["notes_gt3_ledger_lines"] == 0

    # Also verify real Lake Bar 34 now has at most ONE 8va bracket and PASS title metadata
    fix_dir = Path(__file__).resolve().parent / "fixtures"
    beats_data = json.loads((fix_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_mid = tmp_path / "lake_raw.mid"
    raw_mid.write_bytes(base64.b64decode((fix_dir / "lake_score_raw.mid.b64").read_text(encoding="utf-8")))

    gt_spec = importlib.util.spec_from_file_location("test_gt_mod", Path(__file__).resolve().parent / "test_ground_truth_benchmark.py")
    assert gt_spec is not None and gt_spec.loader is not None
    gt_mod = importlib.util.module_from_spec(gt_spec)
    gt_spec.loader.exec_module(gt_mod)

    res = gt_mod._run_stage1_quantize_to_stage3_test_harness(
        raw_midi_path=raw_mid,
        raw_beats=np.asarray(beats_data["raw_beats"], dtype=np.float64),
        duration_sec=float(beats_data["duration_sec"]),
        bpm=float(beats_data["beat_this_bpm"]),
        first_downbeat=0.96,
        first_note_sec=float(beats_data["first_note_sec"]),
        out_dir=tmp_path / "lake_prd",
        title="Lake by Forestbay",
        beats_per_bar=4,
        beat_type=4,
        grid=4,
        key_fifths=-2,
        style_profile="pop_ballad",
        preserved_onsets=beats_data["expected"]["preserved_real_onsets"],
    )
    lake_root = ET.parse(str(res["study_xml"])).getroot()
    assert eg.evaluate_xml_title_metadata(lake_root)["verdict"] == "PASS"
    m34 = [m for m in lake_root.findall(".//part/measure") if int(m.attrib["number"]) == 34][0]
    m34_downs = [el for el in m34.findall(".//direction-type/octave-shift") if el.attrib.get("type") == "down"]
    assert len(m34_downs) == 1, f"Lake Bar 34 still had {len(m34_downs)} 8va brackets"
    lake_led = eg.evaluate_ledger_lines_and_octave_shifts(lake_root)
    assert lake_led["notes_gt3_ledger_lines"] == 0 and lake_led["verdict"] == "PASS"


def test_pr_d_grouped_cross_staff_avoids_per_note_flicker() -> None:
    """PR-D: Contiguous beamed LH arpeggio group in treble register crosses to Staff 1 as a cohesive group."""
    s3 = _load_script("stage3_engrave_study_score.py")
    atoms = [
        s3.RenderedAtom(slot=0, dur=1, type_str="16th", dotted=False, is_rest=False, print_object=True, pitches=[(64, False, False, False)]),
        s3.RenderedAtom(slot=1, dur=1, type_str="16th", dotted=False, is_rest=False, print_object=True, pitches=[(69, False, False, False)]),
        s3.RenderedAtom(slot=2, dur=1, type_str="16th", dotted=False, is_rest=False, print_object=True, pitches=[(72, False, False, False)]),
        s3.RenderedAtom(slot=3, dur=1, type_str="16th", dotted=False, is_rest=False, print_object=True, pitches=[(76, False, False, False)]),
    ]
    disp = s3.plan_grouped_cross_staff(
        atoms, native_staff=2, bar=1,
        rh_clef_map={(1, 0): "G"}, lh_clef_map={(1, 0): "F"},
        beat_slots=4, beam_group_slots=4, pc_table=s3.SHARP_PC_SPELLING,
    )
    assert disp == [1, 1, 1, 1], f"Expected whole beamed arpeggio group on Staff 1, got {disp}"
