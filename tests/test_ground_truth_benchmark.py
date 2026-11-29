"""Programmatic Ground-Truth Benchmark Suite for Piano Score Studio (PR-C2).

Generates ground-truth piano scores across diverse meters (3/4, 4/4, 6/8), applies
humanized rubato + micro-timing jitter + CC64 pedaling, runs the Stage 1 quantization -> Stage 3
test harness (`_run_stage1_quantize_to_stage3_test_harness`), and verifies outputs
against known ground-truth answers (barlines, hands, clefs, cross-staff, cross-bar 8va/8vb,
and Stage 2 safe outlier verdicts).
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


def _write_score_midi(
    path: Path,
    note_tuples: list[tuple[int, int, int, int]],
    bpm: float = 96.0,
    divisions: int = 4,
    tpb: int = 480,
) -> None:
    """Write quantized score MIDI from (start_slot, dur_slots, pitch, velocity) tuples."""
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    ticks_per_slot = tpb // divisions
    evs: list[tuple[int, int, int, int]] = []
    for st, dur, pitch, vel in note_tuples:
        t0 = st * ticks_per_slot
        t1 = (st + dur) * ticks_per_slot
        evs.append((t0, 1, pitch, vel))
        evs.append((t1, 0, pitch, 0))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    cur = 0
    for tk, is_on, pitch, vel in evs:
        dt = max(0, tk - cur)
        cur = tk
        if is_on:
            tr.append(mido.Message("note_on", channel=0, note=pitch, velocity=vel, time=dt))
        else:
            tr.append(mido.Message("note_off", channel=0, note=pitch, velocity=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)
    mid.save(str(path))


def _write_humanized_raw_midi(
    path: Path,
    note_sec_tuples: list[tuple[float, float, int, int]],
    cc64_sec_tuples: list[tuple[float, int]],
    tpb: int = 480,
) -> None:
    """Write unquantized performance MIDI in real seconds (120 BPM = 960 ticks/sec)."""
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


def _collect_xml_chords(root: ET.Element, step_map: dict[str, int]) -> dict[tuple[int, str, str, int], list[tuple[int, bool]]]:
    all_chords: dict[tuple[int, str, str, int], list[tuple[int, bool]]] = {}
    for m in root.findall(".//part/measure"):
        m_num = int(m.attrib["number"])
        cur = 0
        last_on = 0
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "note":
                is_ch = el.find("chord") is not None
                dur = int(el.findtext("duration", "0"))
                on = last_on if is_ch else cur
                if not is_ch:
                    last_on = cur
                    cur += dur
                p = el.find("pitch")
                if p is not None:
                    mp = (int(p.findtext("octave")) + 1) * 12 + step_map[p.findtext("step")] + int(p.findtext("alter", "0"))
                    has_arp = el.find(".//notations/arpeggiate") is not None
                    all_chords.setdefault((m_num, el.findtext("staff", "1"), el.findtext("voice", "1"), on), []).append((mp, has_arp))
    return all_chords


def _run_stage1_quantize_to_stage3_test_harness(
    raw_midi_path: Path,
    raw_beats: np.ndarray,
    duration_sec: float,
    bpm: float,
    first_downbeat: float,
    first_note_sec: float,
    out_dir: Path,
    title: str = "Piano Piece",
    beats_per_bar: int = 4,
    beat_type: int = 4,
    grid: int = 4,
    key_fifths: int = 0,
    style_profile: str = "pop_ballad",
    preserved_onsets: list[float] | None = None,
    tempo_mode: str = "tempo-map",
) -> dict:
    """Test harness: Stage 1 beat repair + BarMap + pedal_spans.json + quantization -> Stage 3 engraving.

    Note: Takes pre-computed beats/first_downbeat and skips beat_this, calibrate_meter_and_downbeat,
    and Stage 2 audio pitch audit; intended strictly as a deterministic test harness rather than a
    production entrypoint.
    """
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")
    s3 = _load_script("stage3_engrave_study_score.py")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = np.arange(0.0, float(duration_sec), 0.01)
    flux = np.full_like(times, 0.15)
    for t_real in (preserved_onsets or []):
        flux[np.abs(times - float(t_real)) < 0.03] = 0.95
    cleaned, _ = s1.clean_beat_sequence(np.asarray(raw_beats, dtype=np.float64), times=times, full_flux=flux, return_details=True)

    bar_map = tm.build_bar_map(
        beats=cleaned,
        bpm=float(bpm),
        beats_per_bar=beats_per_bar,
        beat_type=beat_type,
        first_downbeat=float(first_downbeat),
        first_note_sec=float(first_note_sec),
        dur_s=float(duration_sec),
        mode=tempo_mode,
        grid=grid,
    )
    tmap = tm._tempo_map_from_bar_map(bar_map, float(bpm), beats_per_bar, beat_type, float(first_downbeat))
    perf_notes = te.read_midi_note_events_sec(Path(raw_midi_path), pad_sec=0.0)
    cc64_evs = te.read_midi_cc64_events_sec(Path(raw_midi_path), pad_sec=0.0)

    ped_obj = te.extract_pedal_spans_from_cc64(cc64_evs, tmap, float(duration_sec))
    ped_json = out_dir / "pedal_spans.json"
    ped_json.write_text(json.dumps(ped_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    q_mid = out_dir / "score.mid"
    q_res = te.quantize_performance_midi(
        perf_notes, tmap, grid=grid, beats_per_bar=beats_per_bar, beat_type=beat_type, out_mid=q_mid, cc64_events=cc64_evs
    )

    wav_p = out_dir / "silence.wav"
    sr = 4000
    sf.write(str(wav_p), np.zeros((int(sr * (duration_sec + 5.0)), 2), dtype=np.float32), sr, subtype="PCM_16")

    out_xml = out_dir / "study.musicxml"
    old_argv = sys.argv
    try:
        sys.argv = [
            "stage3_engrave_study_score.py",
            "--midi", str(q_mid),
            "--audio", str(wav_p),
            "--title", title,
            "--bpm", str(bpm),
            "--beats-per-bar", str(beats_per_bar),
            "--beat-type", str(beat_type),
            "--grid", str(grid),
            "--first-downbeat", str(first_downbeat),
            "--key-fifths", str(key_fifths),
            "--style-profile", style_profile,
            "--pedal-spans", str(ped_json),
            "--out-xml", str(out_xml),
        ]
        s3.main()
    finally:
        sys.argv = old_argv

    return {
        "bar_map": bar_map,
        "tempo_map": tmap,
        "quantize_result": q_res,
        "score_mid": q_mid,
        "pedal_spans_json": ped_json,
        "study_xml": out_xml,
    }


def test_gt_humanized_rubato_full_pipeline_3_4_and_4_4_with_pickup(tmp_path: Path) -> None:
    """PR-C2 true ground-truth test: humanized rubato + jitter + CC64 MIDI through full Stage 1 -> Stage 3 pipeline."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")
    rng = np.random.default_rng(123)

    for name, bpb, has_pu in (("rubato_4_4_pickup", 4, True), ("rubato_3_4_full", 3, False)):
        n_bars = 6
        # Generate rubato beat timestamps (~72 BPM with +/-12% expressive tempo wave)
        first_db = 1.20 if has_pu else 0.50
        ibis = [0.833 * (1.0 + 0.12 * np.sin(2.0 * np.pi * i / 10.0)) for i in range(n_bars * bpb)]
        beats = np.concatenate([[first_db], first_db + np.cumsum(ibis)])
        dur_s = float(beats[-1] + 1.5)

        def q_to_t(q: float) -> float:
            if q < 0.0:
                return first_db + q * ibis[0]
            idx = int(min(len(beats) - 2, max(0, int(q))))
            frac = q - idx
            return float(beats[idx] + frac * (beats[idx + 1] - beats[idx]))

        perf_notes: list[tuple[float, float, int, int]] = []
        cc64_evs: list[tuple[float, int]] = []
        if has_pu:
            t_pu = q_to_t(-1.0) + float(rng.uniform(-0.015, 0.015))
            perf_notes.append((t_pu, t_pu + 0.35, 72, 68))

        for b in range(n_bars):
            q0 = float(b * bpb)
            cc64_evs.append((q_to_t(q0), 127))
            cc64_evs.append((q_to_t(q0 + bpb - 0.15), 0))
            bass = [48, 45, 41, 43, 48, 43][b]
            # Humanized LH bass + arpeggio with +/-15 ms timing jitter
            t_b = q_to_t(q0) + float(rng.uniform(-0.015, 0.015))
            perf_notes.append((t_b, t_b + 0.30, bass, 70))
            for k in range(1, bpb):
                tk = q_to_t(q0 + k) + float(rng.uniform(-0.015, 0.015))
                perf_notes.append((tk, tk + 0.25, bass + 7 + (k % 2) * 5, 58))
            # Humanized RH melody
            t_m = q_to_t(q0) + float(rng.uniform(-0.015, 0.015))
            perf_notes.append((t_m, t_m + 0.70, 72 + (b % 3) * 2, 78))

        raw_mid = tmp_path / f"{name}_raw.mid"
        _write_humanized_raw_midi(raw_mid, perf_notes, cc64_evs)
        first_note_sec = min(x[0] for x in perf_notes)

        res = _run_stage1_quantize_to_stage3_test_harness(
            raw_midi_path=raw_mid,
            raw_beats=beats,
            duration_sec=dur_s,
            bpm=60.0 / float(np.median(ibis)),
            first_downbeat=first_db,
            first_note_sec=first_note_sec,
            out_dir=tmp_path / name,
            title=f"GT {name}",
            beats_per_bar=bpb,
            beat_type=4,
            grid=4,
            key_fifths=0,
            style_profile="pop_ballad",
        )
        root = ET.parse(str(res["study_xml"])).getroot()
        measures = root.findall(".//part/measure")
        expected_measures = n_bars + (1 if has_pu else 0)
        assert len(measures) == expected_measures, f"{name}: expected {expected_measures} bars, got {len(measures)}"
        if has_pu:
            assert measures[0].attrib.get("number") == "0" and measures[0].attrib.get("implicit") == "yes"

        full_bar_units = bpb * 4
        bar1_slot = full_bar_units if has_pu else 0
        ped_slots = s3.load_pedal_spans_slots(res["score_mid"], divisions=4, bar1_slot=bar1_slot, pedal_spans_json=res["pedal_spans_json"])
        ped_eval = eg.evaluate_xml_pedal_coverage(root, ped_slots, full_bar_units=full_bar_units)
        assert ped_eval["valid_sequence"] is True and ped_eval["xml_cc64_coverage_ratio"] >= 0.80
        sus_eval = eg.evaluate_sustain_ratio(root, ped_slots, full_bar_units=full_bar_units, divisions=4, max_sustain_beats=4.0)
        assert sus_eval["sustain_ratio"] >= 0.65, f"{name} sustain too low: {sus_eval}"


def test_gt_intra_bar_lh_wide_arpeggio_cross_staff_zero_ledgers(tmp_path: Path, monkeypatch) -> None:
    """PR-C2 hard case (Lake Bar 43 pattern): intra-bar LH sweep D2 -> G5 uses cross-staff for 0 excess ledger lines."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    # 2 bars of 4/4 @ grid=4 (16 slots/bar):
    # Bar 1: LH sweeps D2(38) -> A2(45) -> D3(50) -> A3(57) -> D4(62) -> A4(69) -> D5(74) -> G5(79)
    #        while RH holds high B5(83) + D6(86)
    tuples = [
        (0, 2, 38, 72), (2, 2, 45, 64), (4, 2, 50, 62), (6, 2, 57, 62),
        (8, 2, 62, 64), (10, 2, 69, 64), (12, 2, 74, 66), (14, 2, 79, 66),
        (0, 16, 83, 76), (0, 16, 86, 78),
        # Bar 2: returns to normal register
        (16, 16, 43, 68), (16, 16, 74, 74),
    ]
    mid_p = tmp_path / "lh_sweep.mid"
    wav_p = tmp_path / "lh_sweep.wav"
    xml_p = tmp_path / "lh_sweep.musicxml"
    _write_score_midi(mid_p, tuples, bpm=72.0, divisions=4)
    sf.write(str(wav_p), np.zeros((4000 * 12, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_p), "--audio", str(wav_p), "--title", "GT LH Sweep",
            "--bpm", "72", "--beats-per-bar", "4", "--beat-type", "4", "--grid", "4",
            "--first-downbeat", "0.0", "--out-xml", str(xml_p),
        ],
    )
    s3.main()
    root = ET.parse(str(xml_p)).getroot()
    led = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["notes_gt3_ledger_lines"] == 0, f"Intra-bar LH sweep still had >3 ledger lines: {led}"
    assert led["max_ledger_lines"] <= 3, f"Max ledger lines > 3: {led}"


def test_gt_cross_bar_continuous_8va_single_bracket_and_8vb(tmp_path: Path, monkeypatch) -> None:
    """PR-C2 hard case: 3 consecutive high-register bars emit ONE continuous cross-bar 8va bracket (not 3)."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    # Bars 1-3: continuous high RH G6..C7 (48 slots); Bar 4: normal register; Bars 5-6: deep bass E1..C1
    tuples = []
    high_seq = [91, 93, 95, 96, 95, 93, 91, 93, 95, 96, 93, 91]
    for idx, p in enumerate(high_seq):
        tuples.append((idx * 4, 4, p, 76))
    for b in range(3):
        tuples.append((b * 16, 16, 48, 66))
    # Bar 4: normal register
    tuples.extend([(48, 16, 67, 72), (48, 16, 48, 66)])
    # Bars 5-6: deep LH E1(28), D1(26), C1(24), D1(26) across 2 bars
    low_seq = [28, 26, 24, 26, 28, 26, 24, 26]
    for idx, p in enumerate(low_seq):
        tuples.append((64 + idx * 4, 4, p, 70))
    tuples.extend([(64, 16, 72, 72), (80, 16, 72, 72)])

    mid_p = tmp_path / "cross_bar_8va.mid"
    wav_p = tmp_path / "cross_bar_8va.wav"
    xml_p = tmp_path / "cross_bar_8va.musicxml"
    _write_score_midi(mid_p, tuples, bpm=84.0, divisions=4)
    sf.write(str(wav_p), np.zeros((4000 * 25, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_p), "--audio", str(wav_p), "--title", "GT Cross-Bar 8va",
            "--bpm", "84", "--beats-per-bar", "4", "--beat-type", "4", "--grid", "4",
            "--first-downbeat", "0.0", "--out-xml", str(xml_p),
        ],
    )
    s3.main()
    root = ET.parse(str(xml_p)).getroot()
    led = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["notes_gt3_ledger_lines"] == 0, f"Excess ledger lines remained: {led}"
    assert led["unclosed_octave_shifts"] == 0, f"Unclosed octave shifts: {led}"
    assert led["verdict"] == "PASS"

    downs = [el for el in root.findall(".//direction-type/octave-shift") if el.attrib.get("type") == "down"]
    ups = [el for el in root.findall(".//direction-type/octave-shift") if el.attrib.get("type") == "up"]
    assert len(downs) == 1, f"Expected ONE continuous cross-bar 8va bracket across 3 bars, got {len(downs)}"
    assert len(ups) == 1, f"Expected ONE continuous cross-bar 8vb bracket across 2 bars, got {len(ups)}"


def test_gt_dp_hand_split_multi_meter_and_configurable_span(tmp_path: Path, monkeypatch) -> None:
    """Ground-truth benchmark: 3/4, 4/4, and 6/8 with wide 20-semitone spreads split cleanly with 0 impossible spans."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    cases = [
        ("waltz_3_4", 3, 4, 4, 12, 108.0),
        ("ballad_4_4", 4, 4, 4, 16, 72.0),
        ("sicilienne_6_8", 6, 8, 2, 6, 132.0),
    ]
    for name, bpb, bt, grid, bar_slots, bpm in cases:
        tuples: list[tuple[int, int, int, int]] = []
        for b in range(4):
            b0 = b * bar_slots
            for p in (48, 55, 64, 67, 72):
                tuples.append((b0, bar_slots // 2, p, 74))
            for p in (41, 48, 57, 65):
                tuples.append((b0 + bar_slots // 2, bar_slots - bar_slots // 2, p, 70))

        mid_p = tmp_path / f"{name}.mid"
        wav_p = tmp_path / f"{name}.wav"
        xml_p = tmp_path / f"{name}.musicxml"
        _write_score_midi(mid_p, tuples, bpm=bpm, divisions=grid)
        sf.write(str(wav_p), np.zeros((4000 * 20, 2), dtype=np.float32), 4000, subtype="PCM_16")

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "stage3_engrave_study_score.py",
                "--midi", str(mid_p), "--audio", str(wav_p), "--title", f"GT {name}",
                "--bpm", str(bpm), "--beats-per-bar", str(bpb), "--beat-type", str(bt),
                "--grid", str(grid), "--first-downbeat", "0.0", "--out-xml", str(xml_p),
            ],
        )
        s3.main()
        root = ET.parse(str(xml_p)).getroot()
        span_res = eg.evaluate_hand_spans(_collect_xml_chords(root, eg.STEP_MAP))
        assert span_res["impossible_span_gt16"] == 0, f"{name} had impossible span: {span_res}"
        assert span_res["unmarked_gt12"] == 0, f"{name} had unmarked >12st: {span_res}"
        assert span_res["max_span_semitones"] <= 12, f"{name} exceeded 12st: {span_res}"


def test_gt_dp_hand_split_crossing_and_lh_melody_above_c4() -> None:
    """Ground-truth benchmark: DP preserves LH melody climbing above C4 and supports hand crossing."""
    s3 = _load_script("stage3_engrave_study_score.py")

    lh_mel_pitches = [60, 62, 64, 65, 67, 69]
    notes_mel: list = []
    for idx, mp in enumerate(lh_mel_pitches):
        sl = idx * 4
        notes_mel.append(s3.RawNote(sl, 4, mp))
        notes_mel.append(s3.RawNote(sl, 4, 72))
        notes_mel.append(s3.RawNote(sl, 4, 76))
    s3.split_hands(notes_mel, max_hand_span=10)
    assigned_mel = [n.hand for n in notes_mel if n.pitch in lh_mel_pitches]
    assert assigned_mel == [2, 2, 2, 2, 2, 2], f"LH melody above C4 broke mid-phrase: {assigned_mel}"

    cross_notes = [
        s3.RawNote(0, 4, 57), s3.RawNote(0, 4, 64), s3.RawNote(0, 4, 72),
        s3.RawNote(4, 4, 57), s3.RawNote(4, 4, 64), s3.RawNote(4, 4, 74),
    ]
    s3.split_hands(cross_notes, max_hand_span=12, allow_hand_crossing=True)
    for sl in (0, 4):
        for h in (1, 2):
            hp = [n.pitch for n in cross_notes if n.start_slot == sl and n.hand == h]
            if len(hp) >= 2:
                assert (max(hp) - min(hp)) <= 12, f"Slice {sl} hand {h} exceeded 12st: {hp}"


def test_gt_rh_bass_clef_switch_and_lh_treble_hysteresis() -> None:
    """PR-C2: Both RH dipping into bass register and LH climbing into treble switch clefs with hysteresis (no ping-pong)."""
    s3 = _load_script("stage3_engrave_study_score.py")

    def make_bar_v1(bar: int, pitches: list[int], hand: int) -> list:
        return [
            s3.ChordEvent(slot=i * 4, dur=4, segs=[s3.BarSegment(bar=bar, slot=i * 4, dur=4, pitch=p, hand=hand)])
            for i, p in enumerate(pitches)
        ]

    # 1) LH sustained treble in bars 3-5, isolated single high note in bar 6 -> G only in bars 3-5
    lh_voices = {
        (1, 2): (make_bar_v1(1, [48, 52, 55, 52], 2), None),
        (2, 2): (make_bar_v1(2, [45, 48, 52, 48], 2), None),
        (3, 2): (make_bar_v1(3, [64, 67, 72, 76], 2), None),
        (4, 2): (make_bar_v1(4, [65, 69, 72, 77], 2), None),
        (5, 2): (make_bar_v1(5, [67, 71, 74, 79], 2), None),
        (6, 2): (make_bar_v1(6, [48, 52, 64, 48], 2), None),
        (7, 2): (make_bar_v1(7, [41, 45, 48, 45], 2), None),
    }
    lh_c = s3.plan_lh_clefs(lh_voices, start_bar=1, max_bar=7, pc_table=s3.SHARP_PC_SPELLING, min_hold_bars=2)
    assert lh_c[1] == "F" and lh_c[2] == "F"
    assert lh_c[3] == "G" and lh_c[4] == "G" and lh_c[5] == "G"
    assert lh_c[6] == "F" and lh_c[7] == "F"

    # 2) RH dipping into deep bass (C3..G3) in bars 2-4 -> Staff 1 switches to Bass ('F') and returns to 'G'
    rh_voices = {
        (1, 1): (make_bar_v1(1, [72, 74, 76, 79], 1), None),
        (2, 1): (make_bar_v1(2, [48, 50, 52, 55], 1), None),
        (3, 1): (make_bar_v1(3, [45, 48, 50, 52], 1), None),
        (4, 1): (make_bar_v1(4, [48, 52, 55, 52], 1), None),
        (5, 1): (make_bar_v1(5, [72, 74, 76, 79], 1), None),
    }
    rh_map = s3.plan_staff_clefs(rh_voices, staff=1, start_bar=1, max_bar=5, pc_table=s3.SHARP_PC_SPELLING, default_clef="G", min_hold_beats=4.0)
    assert rh_map[(1, 0)] == "G"
    assert rh_map[(2, 0)] == "F" and rh_map[(3, 0)] == "F" and rh_map[(4, 0)] == "F"
    assert rh_map[(5, 0)] == "G"


def test_gt_stage2_register_outlier_safe_deletion_policy() -> None:
    """PR-C2 safe deletion: delete overtone ghost (Eb7), flag but DO NOT delete soft pp high note (C7), keep real strong F7."""
    s2 = _load_script("stage2_pitch_audit.py")
    sr = 22050
    dur = 6.5
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    sig = np.zeros_like(t)

    def add_piano_tone(t0: float, midi: int, amp: float, dur_s: float = 0.45) -> None:
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        mask = (t >= t0) & (t < t0 + dur_s)
        tt = t[mask] - t0
        env = np.exp(-tt / 0.18) * np.minimum(1.0, tt / 0.005)
        wave = np.sin(2.0 * np.pi * f0 * tt) + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0 * tt) + 0.12 * np.sin(2.0 * np.pi * 4.0 * f0 * tt)
        sig[mask] += amp * env * wave

    notes_list: list[dict] = []
    base_pitches = [60, 64, 67, 62, 65, 69, 60, 64, 67, 65, 69, 72] * 2 + [60, 64, 67, 72]
    for i, mp in enumerate(base_pitches):
        t_on = 0.2 + i * 0.4
        add_piano_tone(t_on, mp, amp=0.25)
        notes_list.append({"measure": 1 + i // 4, "beat": 1.0 + (i % 4), "t_on": t_on, "midi": mp, "name": f"N{mp}", "staff": 1})

    # 1) Overtone ghost Eb7 (99) riding on strong Eb5 (75) -> CONFIRMED_REGISTER_GHOST (deleted)
    add_piano_tone(2.0, 75, amp=0.40)
    notes_list.append({"measure": 2, "beat": 1.0, "t_on": 2.0, "midi": 75, "name": "Eb5", "staff": 1})
    notes_list.append({"measure": 2, "beat": 1.0, "t_on": 2.0, "midi": 99, "name": "Eb7", "staff": 1})

    # 2) Very soft isolated high note C7 (96) with NO simultaneous lower fundamental -> SUSPECT_WEAK_OUTLIER (NOT deleted!)
    notes_list.append({"measure": 3, "beat": 3.0, "t_on": 3.55, "midi": 96, "name": "C7", "staff": 1})

    # 3) Real strong isolated high bell note F7 (101) -> REAL_EXTREME_NOTE (kept)
    add_piano_tone(5.2, 101, amp=0.35)
    notes_list.append({"measure": 4, "beat": 1.0, "t_on": 5.2, "midi": 101, "name": "F7", "staff": 1})

    notes_list.sort(key=lambda x: (x["t_on"], x["midi"]))
    for n in notes_list:
        n.update(s2.harmonic_evidence(sig, sr, n["t_on"], n["midi"]))

    outliers, confirmed = s2.audit_extreme_register_outliers(notes_list)
    by_midi = {o["weaker_midi"]: o for o in outliers}
    assert by_midi[99]["verdict"] == "CONFIRMED_REGISTER_GHOST"
    assert by_midi[96]["verdict"] == "SUSPECT_WEAK_OUTLIER"
    assert by_midi[101]["verdict"] == "REAL_EXTREME_NOTE"
    assert [c["weaker_midi"] for c in confirmed] == [99], f"Only overtone ghost should be deleted, got {confirmed}"


def test_gt_lake_real_midi_via_stage1_to_stage3_harness(tmp_path: Path) -> None:
    """PR-C2 regression on real Lake via Stage 1 quantization -> Stage 3 harness (with pedal_spans.json)."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    fix_dir = Path(__file__).resolve().parent / "fixtures"
    beats_data = json.loads((fix_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_mid_path = tmp_path / "lake_score_raw.mid"
    raw_mid_path.write_bytes(base64.b64decode((fix_dir / "lake_score_raw.mid.b64").read_text(encoding="utf-8")))

    res = _run_stage1_quantize_to_stage3_test_harness(
        raw_midi_path=raw_mid_path,
        raw_beats=np.asarray(beats_data["raw_beats"], dtype=np.float64),
        duration_sec=float(beats_data["duration_sec"]),
        bpm=float(beats_data["beat_this_bpm"]),
        first_downbeat=0.96,
        first_note_sec=float(beats_data["first_note_sec"]),
        out_dir=tmp_path / "lake_out",
        title="Lake by Forestbay",
        beats_per_bar=4,
        beat_type=4,
        grid=4,
        key_fifths=-2,
        style_profile="pop_ballad",
        preserved_onsets=beats_data["expected"]["preserved_real_onsets"],
    )
    root = ET.parse(str(res["study_xml"])).getroot()
    ped_slots = s3.load_pedal_spans_slots(res["score_mid"], divisions=4, bar1_slot=16, pedal_spans_json=res["pedal_spans_json"])

    span_res = eg.evaluate_hand_spans(_collect_xml_chords(root, eg.STEP_MAP))
    assert span_res["unmarked_gt12"] == 0, f"Lake unmarked >12st: {span_res}"

    led_res = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led_res["notes_gt3_ledger_lines"] == 0, f"Lake still had >3 ledger lines: {led_res}"
    assert led_res["verdict"] == "PASS", f"Lake ledger verdict not PASS: {led_res}"
    assert led_res["unclosed_octave_shifts"] == 0, f"Lake unclosed octave shifts: {led_res}"

    ped_res = eg.evaluate_xml_pedal_coverage(root, ped_slots, full_bar_units=16, pedal_style="legato_harmonic")
    assert ped_res["valid_sequence"] is True and ped_res["xml_cc64_coverage_ratio"] >= 0.80

    sus_res = eg.evaluate_sustain_ratio(root, ped_slots, full_bar_units=16, divisions=4, max_sustain_beats=4.0)
    assert sus_res["sustain_ratio"] >= 0.80 and sus_res["verdict"] == "PASS"


def test_gt_no_midbar_clef_switch_across_sustaining_v2_bass_and_eval_details(tmp_path: Path, monkeypatch) -> None:
    """PR-C2 regression (Lake Bar 53 pattern): sustained V2 bass (Bb2) forbids mid-bar treble switch & Eval reports exact details."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    # Bar 1: LH holds Bb2(46) for full bar while upper LH voice climbs F3(53) -> Bb3(58) -> F4(65) -> Bb4(70)
    # Bar 2: LH stays in high treble register F4(65)..D5(74) with NO sustaining bass
    # Bar 3: LH stays in high treble register G4(67)..F5(77)
    tuples = [
        (0, 16, 46, 72),  # Sustained Bb2 across all 4 beats of Bar 1
        (4, 4, 58, 62), (8, 4, 65, 64), (12, 4, 70, 66),
        (0, 16, 74, 76),
        (16, 4, 65, 66), (20, 4, 69, 66), (24, 4, 72, 66), (28, 4, 74, 66),
        (16, 16, 81, 76),
        (32, 4, 67, 66), (36, 4, 70, 66), (40, 4, 74, 66), (44, 4, 77, 66),
        (32, 16, 82, 76),
    ]
    mid_p = tmp_path / "sustained_v2.mid"
    wav_p = tmp_path / "sustained_v2.wav"
    xml_p = tmp_path / "sustained_v2.musicxml"
    _write_score_midi(mid_p, tuples, bpm=72.0, divisions=4)
    sf.write(str(wav_p), np.zeros((4000 * 15, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_p), "--audio", str(wav_p), "--title", "Sustained V2 Clef Test",
            "--bpm", "72", "--beats-per-bar", "4", "--beat-type", "4", "--grid", "4",
            "--first-downbeat", "0.0", "--key-fifths", "-2", "--out-xml", str(xml_p),
        ],
    )
    s3.main()
    root = ET.parse(str(xml_p)).getroot()
    led = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["notes_gt3_ledger_lines"] == 0, f"Sustained Bb2 pushed into wrong clef: {led}"
    assert led["excess_ledger_details"] == []
    assert led["verdict"] == "PASS"

    # Verify Voice 6 (LH secondary voice) rests are all hidden (print-object="no")
    for note in root.findall(".//part/measure/note"):
        if note.find("rest") is not None and note.findtext("voice") in ("2", "6"):
            assert note.attrib.get("print-object") == "no", "Secondary voice rest should be hidden"

    # Verify Eval reports exact measure/staff/voice/pitch/clef/ledger_lines when an excess ledger note exists
    bad_xml = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="53">'
        '<attributes><divisions>4</divisions><clef number="2"><sign>G</sign><line>2</line></clef></attributes>'
        '<note><pitch><step>B</step><alter>-1</alter><octave>2</octave></pitch>'
        '<duration>16</duration><voice>6</voice><staff>2</staff></note>'
        '</measure></part></score-partwise>'
    )
    bad_led = eg.evaluate_ledger_lines_and_octave_shifts(bad_xml)
    assert bad_led["notes_gt3_ledger_lines"] == 1
    assert len(bad_led["excess_ledger_details"]) == 1
    det = bad_led["excess_ledger_details"][0]
    assert det == {"measure": 53, "staff": "2", "voice": "6", "pitch": "Bb2", "clef": "G", "ledger_lines": 5}
