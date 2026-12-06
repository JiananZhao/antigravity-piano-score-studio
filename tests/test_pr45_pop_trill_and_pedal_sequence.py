"""PR #45 regression tests:
1. Profile-controlled Stage 3 `<trill-mark/>` condensation:
   - `pop_ballad.json` sets `engraving.enable_trill_condensation = false` so 16th-note repeated
     pop/OST motifs (e.g., Eb5-D5-Eb5-D5) stay expanded as readable 16th notes.
   - `classical_romantic.json`, `baroque_polyphonic.json`, `jazz_groove.json`, and default `None`
     keep trill condensation enabled (`True`), preserving zero regression on classical pieces.
2. Stage 3 MusicXML `<pedal>` sequence & renderer-anchor hygiene:
   - Same-bar Staff-2 `stop` followed by Staff-1 `start` never inverts XML document order.
   - Multi-bar pedal chains crossing a bar where Staff 2 is silent (whole-measure rest) while
     Staff 1 has notes never emit unanchored pedals or fail `xml_pedal_valid_sequence`.
   - High-density 148-event pedal stress test passes `eval_gate_runner.evaluate_xml_pedal_coverage`
     with `valid_sequence == True`, zero `sequence_errors`, zero `renderer_anchor_errors`, and
     zero `unanchored_pedal_count`.
"""
from __future__ import annotations

import json
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skills" / "piano-score-studio" / "scripts"
PROFILES_DIR = ROOT / "skills" / "piano-score-studio" / "profiles"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
for _mod in ("soundfile", "mido"):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            sys.modules[_mod] = types.ModuleType(_mod)

import stage3_engrave_study_score as s3
import eval_gate_runner as eg


def _build_synthetic_musicxml_with_aligned_pedals(
    aligned: dict[int, list[tuple[int, str, int, int]]],
    staff1_onsets: dict[int, list[int]],
    staff2_onsets: dict[int, list[int]],
    bar_lengths: dict[int, int],
    start_bar: int = 1,
    max_bar: int = 4,
    divisions: int = 4,
) -> ET.Element:
    """Build a minimal grand-staff MusicXML tree matching Stage 3's exact Staff-1 -> Staff-2 -> leftover_peds order."""
    root = ET.Element("score-partwise", version="4.0")
    part = ET.SubElement(root, "part", id="P1")
    for b in range(start_bar, max_bar + 1):
        m = ET.SubElement(part, "measure", number=str(b))
        bar_len = int(bar_lengths[b])
        if b == start_bar:
            attr = ET.SubElement(m, "attributes")
            ET.SubElement(attr, "divisions").text = str(divisions)
            time_el = ET.SubElement(attr, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"

        inline_peds: dict[tuple[int, int], list[tuple[str, int, int]]] = {}
        for p_sl, ptype, p_off, p_staff in aligned.get(b, []):
            inline_peds.setdefault((int(p_sl), int(p_staff)), []).append((ptype, int(p_off), int(p_staff)))

        def _emit_staff_notes(onsets: list[int], staff: int, voice: int) -> None:
            pts = sorted(set(s for s in onsets if 0 <= s < bar_len))
            if not pts:
                n = ET.SubElement(m, "note")
                ET.SubElement(n, "rest", measure="yes")
                ET.SubElement(n, "duration").text = str(bar_len)
                ET.SubElement(n, "voice").text = str(voice)
                ET.SubElement(n, "staff").text = str(staff)
                return
            cur = 0
            for idx, sl in enumerate(pts):
                if sl > cur:
                    r = ET.SubElement(m, "note")
                    ET.SubElement(r, "rest")
                    ET.SubElement(r, "duration").text = str(sl - cur)
                    ET.SubElement(r, "voice").text = str(voice)
                    ET.SubElement(r, "staff").text = str(staff)
                    cur = sl
                pkey = (sl, staff)
                if pkey in inline_peds:
                    for ptype, p_off, p_staff in inline_peds.pop(pkey):
                        for etype in (("stop", "start") if ptype == "change" else (ptype,)):
                            dp = ET.SubElement(m, "direction", placement="below")
                            ET.SubElement(ET.SubElement(dp, "direction-type"), "pedal", type=etype, line="yes")
                            if p_off:
                                ET.SubElement(dp, "offset").text = str(int(p_off))
                            ET.SubElement(dp, "staff").text = str(int(p_staff))
                nxt_sl = pts[idx + 1] if idx + 1 < len(pts) else bar_len
                dur = max(1, nxt_sl - sl)
                n = ET.SubElement(m, "note")
                p = ET.SubElement(n, "pitch")
                ET.SubElement(p, "step").text = "C"
                ET.SubElement(p, "octave").text = "5" if staff == 1 else "3"
                ET.SubElement(n, "duration").text = str(dur)
                ET.SubElement(n, "voice").text = str(voice)
                ET.SubElement(n, "staff").text = str(staff)
                cur = sl + dur

        _emit_staff_notes(staff1_onsets.get(b, []), staff=1, voice=1)
        ET.SubElement(ET.SubElement(m, "backup"), "duration").text = str(bar_len)
        _emit_staff_notes(staff2_onsets.get(b, []), staff=2, voice=5)

        leftover = []
        for (p_sl, _pst), evs in sorted(inline_peds.items(), key=lambda kv: kv[0][0]):
            for ptype, p_off, p_staff in evs:
                leftover.append((p_sl, ptype, p_off, p_staff))
        if leftover:
            ET.SubElement(ET.SubElement(m, "backup"), "duration").text = str(bar_len)
            ped_cursor = 0
            for p_sl, ptype, p_off, p_staff in leftover:
                target = max(0, min(bar_len, int(p_sl)))
                if target > ped_cursor:
                    ET.SubElement(ET.SubElement(m, "forward"), "duration").text = str(target - ped_cursor)
                    ped_cursor = target
                for etype in (("stop", "start") if ptype == "change" else (ptype,)):
                    dp = ET.SubElement(m, "direction", placement="below")
                    ET.SubElement(ET.SubElement(dp, "direction-type"), "pedal", type=etype, line="yes")
                    if p_off:
                        ET.SubElement(dp, "offset").text = str(int(p_off))
                    ET.SubElement(dp, "staff").text = str(int(p_staff))
    return root


# =============================================================================
# 1. Profile-controlled trill condensation gate
# =============================================================================
def test_profile_trill_condensation_disabled_only_for_pop_ballad():
    pop_prof = json.loads((PROFILES_DIR / "pop_ballad.json").read_text(encoding="utf-8"))
    cls_prof = json.loads((PROFILES_DIR / "classical_romantic.json").read_text(encoding="utf-8"))
    bar_prof = json.loads((PROFILES_DIR / "baroque_polyphonic.json").read_text(encoding="utf-8"))
    jzz_prof = json.loads((PROFILES_DIR / "jazz_groove.json").read_text(encoding="utf-8"))

    assert s3.should_condense_trill_runs(pop_prof) is False
    assert s3.should_condense_trill_runs(cls_prof) is True
    assert s3.should_condense_trill_runs(bar_prof) is True
    assert s3.should_condense_trill_runs(jzz_prof) is True
    assert s3.should_condense_trill_runs(None) is True


def test_pop_ballad_preserves_16th_motif_while_classical_condenses_trill():
    pop_prof = json.loads((PROFILES_DIR / "pop_ballad.json").read_text(encoding="utf-8"))
    cls_prof = json.loads((PROFILES_DIR / "classical_romantic.json").read_text(encoding="utf-8"))

    def _make_motif() -> list[s3.RawNote]:
        # Cobalt Anguish style 16th-note repeated motif: Eb5 (75) - D5 (74) - Eb5 - D5
        return [
            s3.RawNote(start_slot=0, dur=1, pitch=75, hand=1),
            s3.RawNote(start_slot=1, dur=1, pitch=74, hand=1),
            s3.RawNote(start_slot=2, dur=1, pitch=75, hand=1),
            s3.RawNote(start_slot=3, dur=1, pitch=74, hand=1),
        ]

    # Under pop_ballad: gate skips condensation -> all 4 notes preserved without trill_mark
    pop_notes = _make_motif()
    if s3.should_condense_trill_runs(pop_prof):
        s3.condense_trill_runs_to_ornaments(pop_notes, divisions=4)
    assert len(pop_notes) == 4
    assert all(not n.trill_mark for n in pop_notes)

    # Under classical_romantic: gate runs condensation -> condensed into 1 trill-marked note
    cls_notes = _make_motif()
    if s3.should_condense_trill_runs(cls_prof):
        n_cond = s3.condense_trill_runs_to_ornaments(cls_notes, divisions=4)
        assert n_cond == 1
    assert len(cls_notes) == 1
    assert cls_notes[0].trill_mark is True


# =============================================================================
# 2. Stage 3 MusicXML <pedal> sequence & anchor hygiene
# =============================================================================
def test_pedal_same_bar_staff2_stop_then_new_chain_never_inverts_xml_order():
    # Chain 1: Bar 1 start -> Bar 2 stop (Staff 2 has notes in Bar 1 & Bar 2)
    # Chain 2: Bar 2 start -> Bar 3 stop (Staff 2 has notes in Bar 2, silent in Bar 3; Staff 1 has notes in Bar 2 & Bar 3)
    # Previously Chain 2 picked Staff 1 -> Staff 1 serialized BEFORE Staff 2 in Bar 2 -> nested start!
    bar_pedal_events = {
        1: [(0, "start")],
        2: [(4, "stop"), (8, "start")],
        3: [(12, "stop")],
    }
    staff1_onsets = {1: [0, 8], 2: [0, 4, 8, 12], 3: [0, 8, 12]}
    staff2_onsets = {1: [0, 8], 2: [0, 4, 8], 3: []}
    bar_lengths = {1: 16, 2: 16, 3: 16}

    aligned = s3.align_pedal_events_to_staff_anchors(
        bar_pedal_events,
        staff2_onsets_by_bar=staff2_onsets,
        bar_lengths=bar_lengths,
        start_bar=1,
        max_bar=3,
        staff1_onsets_by_bar=staff1_onsets,
    )
    root = _build_synthetic_musicxml_with_aligned_pedals(
        aligned, staff1_onsets, staff2_onsets, bar_lengths, start_bar=1, max_bar=3
    )
    res = eg.evaluate_xml_pedal_coverage(root, [(0, 20), (24, 44)], full_bar_units=16)
    assert res["valid_sequence"] is True, f"Expected valid_sequence=True, got {res}"
    assert res["sequence_errors"] == []
    assert res["renderer_anchor_errors"] == []
    assert res["unanchored_pedal_count"] == 0


def test_pedal_chain_crossing_silent_lh_bar_stays_valid_and_anchored():
    # Long pedal chain across Bars 1..4 where Bar 2 has RH-only notes (LH whole-measure rest)
    # and Bar 4 has RH-only notes (LH whole-measure rest) where terminal stop sits.
    bar_pedal_events = {
        1: [(0, "start")],
        2: [(0, "change")],
        3: [(0, "change")],
        4: [(12, "stop")],
    }
    staff1_onsets = {1: [0], 2: [0, 4, 8, 12], 3: [], 4: [0, 8, 12]}
    staff2_onsets = {1: [0, 8], 2: [], 3: [0, 8], 4: []}
    bar_lengths = {1: 16, 2: 16, 3: 16, 4: 16}

    aligned = s3.align_pedal_events_to_staff_anchors(
        bar_pedal_events,
        staff2_onsets_by_bar=staff2_onsets,
        bar_lengths=bar_lengths,
        start_bar=1,
        max_bar=4,
        staff1_onsets_by_bar=staff1_onsets,
    )
    root = _build_synthetic_musicxml_with_aligned_pedals(
        aligned, staff1_onsets, staff2_onsets, bar_lengths, start_bar=1, max_bar=4
    )
    res = eg.evaluate_xml_pedal_coverage(root, [(0, 60)], full_bar_units=16)
    assert res["valid_sequence"] is True, f"Expected valid_sequence=True, got {res}"
    assert res["sequence_errors"] == []
    assert res["renderer_anchor_errors"] == []
    assert res["unanchored_pedal_count"] == 0
    assert res["xml_pedal_count"] >= 2


def test_dense_148_event_ashbound_style_pedal_sequence_valid():
    # Stress test: 75 bars with dense harmonic pedaling (~150 events), sporadic LH-rest bars,
    # single-note whole-note LH bars, and same-bar stop+start transitions.
    max_bar = 75
    bar_lengths = {b: 16 for b in range(1, max_bar + 1)}
    staff1_onsets: dict[int, list[int]] = {}
    staff2_onsets: dict[int, list[int]] = {}
    pedal_spans: list[tuple[int, int]] = []

    for b in range(1, max_bar + 1):
        staff1_onsets[b] = [0, 4, 8, 12] if (b % 7 != 0) else [0, 8]
        if b % 11 == 0:
            staff2_onsets[b] = []  # RH-only bar
        elif b % 5 == 0:
            staff2_onsets[b] = [0]  # Whole-note bass bar
        else:
            staff2_onsets[b] = [0, 8]

        b0 = (b - 1) * 16
        if b % 9 == 0:
            # Two separate spans inside one bar with a clear gap
            pedal_spans.append((b0, b0 + 6))
            pedal_spans.append((b0 + 8, b0 + 16))
        else:
            pedal_spans.append((b0, b0 + 8))
            pedal_spans.append((b0 + 8, b0 + 16))

    bar_pedal_events, _stats = s3.plan_bar_pedal_directions(
        pedal_spans_slots=pedal_spans,
        start_bar=1,
        max_bar=max_bar,
        bar_slots=16,
        bar1_slot=0,
        pickup_start=0,
        beat_slots=4,
        pedal_style="legato_harmonic",
        max_changes_per_bar=2,
    )
    aligned = s3.align_pedal_events_to_staff_anchors(
        bar_pedal_events,
        staff2_onsets_by_bar=staff2_onsets,
        bar_lengths=bar_lengths,
        start_bar=1,
        max_bar=max_bar,
        staff1_onsets_by_bar=staff1_onsets,
    )
    root = _build_synthetic_musicxml_with_aligned_pedals(
        aligned, staff1_onsets, staff2_onsets, bar_lengths, start_bar=1, max_bar=max_bar
    )
    res = eg.evaluate_xml_pedal_coverage(root, pedal_spans, full_bar_units=16)
    assert res["valid_sequence"] is True, f"Dense pedal stress test failed: {res}"
    assert res["sequence_errors"] == []
    assert res["renderer_anchor_errors"] == []
    assert res["unanchored_pedal_count"] == 0
    assert res["xml_cc64_coverage_ratio"] >= 0.85
