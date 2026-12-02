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


def test_e8_graceful_fallback_without_musescore_or_cuda(monkeypatch) -> None:
    """Missing MuseScore must auto-enable skip_pdf, and unavailable CUDA must fall back to cpu."""
    monkeypatch.setattr(s3, "find_musescore", lambda explicit=None: None)
    assert ps.resolve_pdf_skip(False, None) is True
    assert ps.resolve_pdf_skip(True, None) is True

    class _FakeTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    assert ps.resolve_inference_device("cuda") == "cpu"
    assert ps.resolve_inference_device("cpu") == "cpu"
