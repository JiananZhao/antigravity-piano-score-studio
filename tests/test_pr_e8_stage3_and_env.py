"""PR-E8 tests: Stage 3 hand-based voice counting, barline-only >=2-bar clefs,
>16st chord hard-splitting, upper-register LH accompaniment split, and graceful
MuseScore/CUDA fallback."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_gate_runner as egr  # noqa: E402
import piano_studio as ps  # noqa: E402
import stage3_engrave_study_score as s3  # noqa: E402


def _make_note(start_slot: int, dur: int, pitch: int) -> s3.RawNote:
    return s3.RawNote(start_slot=start_slot, dur=dur, pitch=pitch)


def test_e8_voices_by_hand_cross_staff_passes_and_genuine_3_voices_fails() -> None:
    """Cross-staff LH voice 5 on Staff 1 must NOT trigger a 3-voice FAIL,
    while a genuine 3-voice RH (voices 1/2/3) or LH (voices 5/6/7) MUST still return 3 (FAIL)."""
    xml_cross_staff = ET.fromstring(
        """
        <score-partwise version="4.0">
          <part id="P1">
            <measure number="1">
              <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
              <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>
              <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><staff>1</staff></note>
              <note><pitch><step>G</step><octave>2</octave></pitch><duration>4</duration><voice>6</voice><staff>2</staff></note>
            </measure>
          </part>
        </score-partwise>
        """
    )
    assert egr.evaluate_max_voices_per_hand(xml_cross_staff) == 2

    xml_real_3_rh = ET.fromstring(
        """
        <score-partwise version="4.0">
          <part id="P1">
            <measure number="1">
              <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
              <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>
              <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>3</voice><staff>1</staff></note>
              <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
            </measure>
          </part>
        </score-partwise>
        """
    )
    assert egr.evaluate_max_voices_per_hand(xml_real_3_rh) == 3

    xml_real_3_lh = ET.fromstring(
        """
        <score-partwise version="4.0">
          <part id="P1">
            <measure number="1">
              <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
              <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
              <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>6</voice><staff>2</staff></note>
              <note><pitch><step>C</step><octave>2</octave></pitch><duration>4</duration><voice>7</voice><staff>2</staff></note>
            </measure>
          </part>
        </score-partwise>
        """
    )
    assert egr.evaluate_max_voices_per_hand(xml_real_3_lh) == 3


def test_e8_clefs_barline_only_and_min_two_bars_hold() -> None:
    """Clef changes must occur ONLY at barlines (slot 0) and hold for >= 2 bars (no 1-bar or mid-bar flicker)."""
    def _ev(slot: int, dur: int, pitch: int) -> s3.ChordEvent:
        seg = s3.BarSegment(bar=1, slot=slot, dur=dur, pitch=pitch, hand=2)
        return s3.ChordEvent(slot=slot, dur=dur, segs=[seg])

    bar_voices: dict[tuple[int, int], tuple[list[s3.ChordEvent], list[s3.ChordEvent] | None]] = {
        # Bar 1: bass register
        (1, 2): ([_ev(0, 8, 43), _ev(8, 8, 48)], None),
        # Bar 2: brief 1-beat high spike mid-bar (must NOT cause mid-bar clef change)
        (2, 2): ([_ev(0, 8, 48), _ev(8, 4, 70), _ev(12, 4, 48)], None),
        # Bar 3: bass register
        (3, 2): ([_ev(0, 16, 45)], None),
        # Bar 4: isolated 1-bar upper-middle passage (must NOT flicker to G for 1 bar)
        (4, 2): ([_ev(0, 8, 65), _ev(8, 8, 67)], None),
        # Bar 5: back to bass
        (5, 2): ([_ev(0, 16, 43)], None),
        # Bars 6-7: genuine 2-bar high LH accompaniment (F4-Bb4) -> SHOULD switch to G at Bar 6 barline
        (6, 2): ([_ev(0, 8, 65), _ev(8, 8, 70)], None),
        (7, 2): ([_ev(0, 8, 65), _ev(8, 8, 70)], None),
        # Bar 8: back to bass
        (8, 2): ([_ev(0, 16, 43)], None),
    }
    cmap = s3.plan_staff_clefs(
        bar_voices,
        staff=2,
        start_bar=1,
        max_bar=8,
        pc_table=s3.FLAT_PC_SPELLING,
        bar_slots=16,
        beat_slots=4,
        default_clef="F",
        min_hold_beats=8.0,
        barline_only=True,
    )
    # Every key in barline_only mode must be at slot 0 (no mid-bar clef switches possible)
    assert all(slot == 0 for (_, slot) in cmap.keys())
    assert cmap[(2, 0)] == "F"
    assert cmap[(4, 0)] == "F"
    assert cmap[(6, 0)] == "G"
    assert cmap[(7, 0)] == "G"
    assert cmap[(8, 0)] == "F"


def test_e8_split_hands_hard_splits_gt16_semitones() -> None:
    """Single-hand chords > 16 semitones (e.g. Lake's F2+F4=24st, G1+F3+Bb3=27st, D5..Bb6=20st)
    must be hard-split across hands when a valid <= 16st partition exists."""
    notes = [
        # Bar 1: F2 + F4 (24 semitones)
        _make_note(0, 4, 41),
        _make_note(0, 4, 65),
        # Bar 2: G1 + F3 + Bb3 (27 semitones)
        _make_note(16, 4, 31),
        _make_note(16, 4, 53),
        _make_note(16, 4, 58),
        # Bar 3: D5 + G5 + Bb5 + D6 + Bb6 (20 semitones)
        _make_note(32, 4, 74),
        _make_note(32, 4, 79),
        _make_note(32, 4, 82),
        _make_note(32, 4, 86),
        _make_note(32, 4, 94),
    ]
    s3.split_hands(notes, split_center=63.5, lh_max_pitch=65, rh_min_pitch=58, max_hand_span=12)

    for slot in (0, 16, 32):
        lh = sorted(n.pitch for n in notes if n.start_slot == slot and n.hand == 2)
        rh = sorted(n.pitch for n in notes if n.start_slot == slot and n.hand == 1)
        if len(lh) >= 2:
            assert lh[-1] - lh[0] <= 16, f"Slot {slot} LH span > 16: {lh}"
        if len(rh) >= 2:
            assert rh[-1] - rh[0] <= 16, f"Slot {slot} RH span > 16: {rh}"


def test_e8_split_hands_upper_register_accompaniment_to_lh_and_preserves_close_rh_triad() -> None:
    """Upper-register accompaniment chords (Lake Bars 4-7 pattern: F4-Bb4 + D5-F5) should assign
    the lower accompaniment layer (<= 9th span) to LH instead of leaving LH empty, while a
    close-position RH triad (C5-E5-G5, span 7st) remains in RH."""
    # Lake Bars 4-7 excerpt: repeating F4-Bb4 accompaniment + D5/F5 melody
    lake_notes = [
        # Bar 4 Beat 4: F4, Bb4, D5, F5 (span 12)
        _make_note(12, 4, 65), _make_note(12, 4, 70), _make_note(12, 4, 74), _make_note(12, 4, 77),
        # Bar 5 Beat 1: F4, Bb4, D5 (span 9)
        _make_note(16, 4, 65), _make_note(16, 4, 70), _make_note(16, 4, 74),
        # Bar 5 Beat 2: F4, Bb4, D5 (span 9)
        _make_note(20, 4, 65), _make_note(20, 4, 70), _make_note(20, 4, 74),
        # Bar 5 Beat 4: D4 + F#4, Bb4, C5
        _make_note(28, 4, 62), _make_note(28, 4, 66), _make_note(28, 4, 70), _make_note(28, 4, 72),
    ]
    s3.split_hands(lake_notes, split_center=63.5, lh_max_pitch=65, rh_min_pitch=58, max_hand_span=12)
    lh_bar4_5 = [n for n in lake_notes if n.start_slot in (12, 16, 20) and n.hand == 2]
    assert len(lh_bar4_5) >= 3, f"Expected LH accompaniment notes in Bars 4-5, got {lh_bar4_5}"
    for sl in (12, 16, 20):
        lh_p = sorted(n.pitch for n in lake_notes if n.start_slot == sl and n.hand == 2)
        if len(lh_p) >= 2:
            assert lh_p[-1] - lh_p[0] <= 14

    # Close-position RH triad (C5-E5-G5, span 7) above a C3 bass should stay intact in RH
    triad_notes = [
        _make_note(0, 4, 48),
        _make_note(0, 4, 72), _make_note(0, 4, 76), _make_note(0, 4, 79),
    ]
    s3.split_hands(triad_notes, split_center=63.5, lh_max_pitch=65, rh_min_pitch=58, max_hand_span=12)
    rh_triad = sorted(n.pitch for n in triad_notes if n.hand == 1)
    assert rh_triad == [72, 76, 79]


def test_e8_graceful_fallback_without_musescore_or_cuda(tmp_path: Path, monkeypatch) -> None:
    """Missing MuseScore must auto-enable skip_pdf, custom --config musescore_exe must be honored, and unavailable CUDA must fall back to cpu."""
    s3_mod = sys.modules.get("stage3_engrave_study_score", s3)
    fake_ms = tmp_path / "mscore_fake"
    fake_ms.write_text("#!/bin/sh\n", encoding="utf-8")
    custom_cfg = tmp_path / "custom_config.json"
    custom_cfg.write_text('{"musescore_exe": "' + str(fake_ms).replace("\\", "\\\\") + '"}', encoding="utf-8")

    monkeypatch.setattr(
        s3_mod,
        "find_musescore",
        lambda explicit=None: explicit if (explicit and Path(explicit).is_file()) else None,
    )
    assert ps.resolve_pdf_skip(False, None) is True
    assert ps.resolve_pdf_skip(True, None) is True
    assert ps.resolve_pdf_skip(False, None, config_path=str(custom_cfg)) is False
    bom_cfg = tmp_path / "bom_config.json"
    bom_cfg.write_bytes(b"\xef\xbb\xbf" + custom_cfg.read_bytes())
    assert ps.resolve_pdf_skip(False, None, config_path=str(bom_cfg)) is False

    class _FakeTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    assert ps.resolve_inference_device("cuda") == "cpu"
    assert ps.resolve_inference_device("cpu") == "cpu"


def test_e8_eval_problematic_clef_changes_allows_barline_2bar_and_catches_midbar_or_1bar_flicker() -> None:
    """Valid barline clef switches held >=2 bars must score 0; mid-bar switches and 1-bar flickers must be caught."""
    # Case A: Clean barline LH switch to G at Bar 2, held across Bars 2-3, back to F at Bar 4 -> 0 problematic
    xml_clean = ET.fromstring(
        """<score-partwise version="4.0"><part id="P1">
          <measure number="1"><attributes><clef number="1"><sign>G</sign></clef><clef number="2"><sign>F</sign></clef></attributes>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
          <measure number="2"><attributes><clef number="2"><sign>G</sign></clef></attributes>
            <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
          <measure number="3">
            <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
          <measure number="4"><attributes><clef number="2"><sign>F</sign></clef></attributes>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
        </part></score-partwise>"""
    )
    r_clean = egr.evaluate_problematic_clef_changes(xml_clean, min_hold_bars=2)
    assert r_clean["problematic_clef_changes"] == 0
    assert r_clean["total_clef_changes"] == 2

    # Case B: Mid-bar clef change inside Bar 2 -> caught as mid_bar_clef_changes == 1
    xml_mid = ET.fromstring(
        """<score-partwise version="4.0"><part id="P1">
          <measure number="1"><attributes><clef number="1"><sign>G</sign></clef><clef number="2"><sign>F</sign></clef></attributes>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
          <measure number="2">
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
            <attributes><clef number="2"><sign>G</sign></clef></attributes>
            <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
          </measure>
        </part></score-partwise>"""
    )
    r_mid = egr.evaluate_problematic_clef_changes(xml_mid, min_hold_bars=2)
    assert r_mid["mid_bar_clef_changes"] == 1
    assert r_mid["problematic_clef_changes"] == 1

    # Case C: 1-bar flicker (Bar 2 G -> Bar 3 F) -> caught as short_clef_flickers == 1
    xml_flicker = ET.fromstring(
        """<score-partwise version="4.0"><part id="P1">
          <measure number="1"><attributes><clef number="1"><sign>G</sign></clef><clef number="2"><sign>F</sign></clef></attributes>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
          <measure number="2"><attributes><clef number="2"><sign>G</sign></clef></attributes>
            <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
          <measure number="3"><attributes><clef number="2"><sign>F</sign></clef></attributes>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><staff>2</staff></note>
          </measure>
        </part></score-partwise>"""
    )
    r_flk = egr.evaluate_problematic_clef_changes(xml_flicker, min_hold_bars=2)
    assert r_flk["short_clef_flickers"] == 1
    assert r_flk["problematic_clef_changes"] == 1


def test_e8_lake_bar14_no_impossible_span_and_zero_problematic_clefs(tmp_path: Path) -> None:
    """Real Lake regression: Bar 14 F2+F4 24st chord must be eliminated (impossible_span_gt16 == 0) and clefs must have 0 problematic switches."""
    import base64
    import json

    fixture_dir = Path(__file__).resolve().parent / "fixtures"
    beats_obj = json.loads((fixture_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_mid = tmp_path / "lake_raw.mid"
    raw_mid.write_bytes(base64.b64decode((fixture_dir / "lake_score_raw.mid.b64").read_text(encoding="ascii")))

    res = ps.run_production_score_pipeline(
        raw_midi_path=raw_mid,
        raw_beats=beats_obj["raw_beats"],
        duration_sec=float(beats_obj["duration_sec"]),
        bpm=float(beats_obj["beat_this_bpm"]),
        first_downbeat=None,
        first_note_sec=float(beats_obj["first_note_sec"]),
        out_dir=tmp_path / "lake_e8",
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
    root = ET.parse(res["study_xml"]).getroot()

    # Collect all single-voice simultaneous chords just like eval_gate_runner
    step_map = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    all_chords: dict[tuple[int, str, str, int], list[tuple[int, bool]]] = {}
    for m in root.findall(".//part/measure"):
        m_num = int(m.attrib["number"])
        cur, last_on = 0, 0
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "note":
                v = el.findtext("voice", "1")
                st = el.findtext("staff", "1")
                is_ch = el.find("chord") is not None
                dur = int(el.findtext("duration", "0"))
                on = last_on if is_ch else cur
                if not is_ch:
                    last_on = cur
                    cur += dur
                p_el = el.find("pitch")
                if p_el is not None:
                    mp = (int(p_el.findtext("octave")) + 1) * 12 + step_map[p_el.findtext("step")] + int(p_el.findtext("alter", "0"))
                    has_arp = el.find(".//notations/arpeggiate") is not None
                    all_chords.setdefault((m_num, st, v, on), []).append((mp, has_arp))

    span_eval = egr.evaluate_hand_spans(all_chords)
    assert span_eval["impossible_span_gt16"] == 0, f"Lake still has >16st chord: {span_eval}"
    assert span_eval["max_span_semitones"] <= 16, f"Lake max span >16st: {span_eval}"

    clef_eval = egr.evaluate_problematic_clef_changes(root, min_hold_bars=2)
    assert clef_eval["problematic_clef_changes"] == 0, f"Unexpected problematic clef switches: {clef_eval}"
    assert clef_eval["total_clef_changes"] >= 2
    assert egr.evaluate_max_voices_per_hand(root) <= 2
    spurious_16 = egr.count_spurious_16_32_notes(root, 4)
    assert spurious_16 <= 5, f"Lake unbeamed 16th/32nd count exceeded pop_ballad warn cap (5): {spurious_16}"
    new_page_breaks = [p for p in root.findall(".//measure/print") if p.get("new-page") == "yes"]
    assert len(new_page_breaks) == 0, f"Hardcoded new-page breaks should be removed: {len(new_page_breaks)}"
    new_sys_breaks = [p for p in root.findall(".//measure/print") if p.get("new-system") == "yes"]
    assert len(new_sys_breaks) >= 8, f"Expected 4-bar system breaks to remain intact: {len(new_sys_breaks)}"


def test_stage2_isolated_high_harmonic_glitch_and_stage4_sync(tmp_path):
    """PR-E8: Lake Bar 14 isolated 39ms Eb7 (0 neighbors >=C6 in +/-2s) must be confirmed ghost,
    while real short high-register arpeggios are preserved and Stage 4 loads CONFIRMED_REGISTER_GHOST."""
    import json
    import stage2_pitch_audit as s2
    import pedal_and_velocity as pv

    notes = [
        {"measure": 13, "beat": 1.0, "t_on": 52.38 + i * 0.25, "dur_sec": 0.3, "midi": 58 + (i % 6), "name": "C4", "f0_db": -25.0, "snr_db": 20.0, "og_db": 10.0}
        for i in range(10)
    ]
    notes.append({"measure": 14, "beat": 2.5, "t_on": 54.933, "dur_sec": 0.25, "raw_dur_sec": 0.039, "midi": 99, "name": "Eb7", "f0_db": -35.0, "snr_db": 14.0, "og_db": 8.0})
    notes.extend([
        {"measure": 14, "beat": 3.0, "t_on": 55.33 + i * 0.25, "dur_sec": 0.3, "midi": 53 + (i % 7), "name": "F3", "f0_db": -25.0, "snr_db": 20.0, "og_db": 10.0}
        for i in range(10)
    ])
    notes.extend([
        {"measure": 52, "beat": 1.0, "t_on": 211.109, "dur_sec": 0.039, "raw_dur_sec": 0.039, "midi": 96, "name": "C7", "f0_db": -28.0, "snr_db": 18.0, "og_db": 9.0},
        {"measure": 52, "beat": 1.5, "t_on": 211.430, "dur_sec": 0.046, "raw_dur_sec": 0.046, "midi": 101, "name": "F7", "f0_db": -26.0, "snr_db": 18.0, "og_db": 9.0},
        {"measure": 52, "beat": 2.0, "t_on": 212.078, "dur_sec": 0.070, "raw_dur_sec": 0.070, "midi": 98, "name": "D7", "f0_db": -27.0, "snr_db": 18.0, "og_db": 9.0},
        {"measure": 52, "beat": 2.0, "t_on": 212.080, "dur_sec": 0.068, "raw_dur_sec": 0.068, "midi": 94, "name": "Bb6", "f0_db": -27.0, "snr_db": 18.0, "og_db": 9.0},
    ])

    outliers, confirmed = s2.audit_extreme_register_outliers(notes)
    conf_pitches = [(c["t_on"], c["weaker_midi"]) for c in confirmed]
    assert (54.933, 99) in conf_pitches, f"Isolated 39ms Eb7 should be confirmed ghost: {outliers}"
    assert all(p not in (96, 101, 98, 94) for _, p in conf_pitches), f"Real high arpeggio must be kept: {confirmed}"

    audit_path = tmp_path / "pitch_audit.json"
    audit_path.write_text(
        json.dumps({
            "minor2nd_clashes": [{"t_on": 10.0, "weaker_midi": 61, "verdict": "CONFIRMED_GHOST"}],
            "register_outliers": confirmed,
        }),
        encoding="utf-8",
    )
    loaded = pv.load_confirmed_ghosts_from_audit(audit_path)
    assert (10.0, 61) in loaded
    assert (54.933, 99) in loaded, f"Stage 4 must load CONFIRMED_REGISTER_GHOST too: {loaded}"


def test_eval_mp3_wav_duration_guard(tmp_path, monkeypatch):
    """PR-E8: Eval Gate must pass when MP3 is absent or duration matches, and fail on truncated MP3."""
    wav_p = tmp_path / "song.wav"
    mp3_p = tmp_path / "song.mp3"
    wav_p.write_bytes(b"RIFF" + b"0" * 2048)

    res_absent = egr.check_mp3_wav_duration_match(wav_p, mp3_p)
    assert res_absent["mp3_present"] is False and res_absent["mp3_duration_ok"] is True

    mp3_p.write_bytes(b"ID3" + b"0" * 2048)
    monkeypatch.setattr(egr, "_probe_audio_duration_sec", lambda p: 217.85 if p.suffix == ".wav" else 50.87)
    res_trunc = egr.check_mp3_wav_duration_match(wav_p, mp3_p)
    assert res_trunc["mp3_present"] is True and res_trunc["mp3_duration_ok"] is False

    monkeypatch.setattr(egr, "_probe_audio_duration_sec", lambda p: 217.85 if p.suffix == ".wav" else 217.78)
    res_ok = egr.check_mp3_wav_duration_match(wav_p, mp3_p)
    assert res_ok["mp3_present"] is True and res_ok["mp3_duration_ok"] is True
