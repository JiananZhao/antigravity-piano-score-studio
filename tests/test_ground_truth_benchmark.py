"""Programmatic Ground-Truth Benchmark Suite for Piano Score Studio (PR-C+).

Generates synthetic ground-truth piano scores across diverse meters (3/4, 4/4, 6/8),
tempos, hand-crossing / LH-melody passages, high/low register clef & 8va/8vb passages,
and synthetic audio overtone-ghost vs real high-note controls — so regression testing
never depends solely on a single piece.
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
            # 20-semitone spread (C3=48, G3=55, E4=64, G4=67, C5=72) -> DP must split LH [48,55] & RH [64,67,72]
            for p in (48, 55, 64, 67, 72):
                tuples.append((b0, bar_slots // 2, p, 74))
            # Second half of bar: 18-semitone spread (F2=41, C3=48, A3=57, F4=65) -> LH [41,48] & RH [57,65]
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
                "--midi", str(mid_p),
                "--audio", str(wav_p),
                "--title", f"GT {name}",
                "--bpm", str(bpm),
                "--beats-per-bar", str(bpb),
                "--beat-type", str(bt),
                "--grid", str(grid),
                "--first-downbeat", "0.0",
                "--out-xml", str(xml_p),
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

    # 1) LH lyrical melody climbing C4 -> D4 -> E4 -> F4 -> G4 -> A4 while RH plays C5+E5 accompaniment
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

    # 2) Hand-crossing: LH starts at C4(60) and climbs to G4(67) above RH accompaniment E4(64)
    #    where RH holds [57(A3), 64(E4)] (7st) and LH crosses over to play 72(C5) (span 72-57=15 > 12!)
    cross_notes = [
        s3.RawNote(0, 4, 57), s3.RawNote(0, 4, 64), s3.RawNote(0, 4, 72),
        s3.RawNote(4, 4, 57), s3.RawNote(4, 4, 64), s3.RawNote(4, 4, 74),
    ]
    s3.split_hands(cross_notes, max_hand_span=12, allow_hand_crossing=True)
    # No single hand may exceed 12 semitones at either slice
    for sl in (0, 4):
        for h in (1, 2):
            hp = [n.pitch for n in cross_notes if n.start_slot == sl and n.hand == h]
            if len(hp) >= 2:
                assert (max(hp) - min(hp)) <= 12, f"Slice {sl} hand {h} exceeded 12st: {hp}"


def test_gt_lh_clef_switching_with_hysteresis_and_no_pingpong() -> None:
    """Ground-truth benchmark: sustained high LH passage switches to Treble clef; single isolated note does NOT ping-pong."""
    s3 = _load_script("stage3_engrave_study_score.py")

    def make_bar_v1(bar: int, pitches: list[int]) -> list:
        return [
            s3.ChordEvent(slot=i * 4, dur=4, segs=[s3.BarSegment(bar=bar, slot=i * 4, dur=4, pitch=p, hand=2)])
            for i, p in enumerate(pitches)
        ]

    # Bars 1-2: low bass (F4); Bars 3-5: high LH C4..G5 (G2); Bar 6: 3 bass notes + 1 high E4 (must stay F4!); Bars 7-8: bass
    bar_voices = {
        (1, 2): (make_bar_v1(1, [48, 52, 55, 52]), None),
        (2, 2): (make_bar_v1(2, [45, 48, 52, 48]), None),
        (3, 2): (make_bar_v1(3, [64, 67, 72, 76]), None),
        (4, 2): (make_bar_v1(4, [65, 69, 72, 77]), None),
        (5, 2): (make_bar_v1(5, [67, 71, 74, 79]), None),
        (6, 2): (make_bar_v1(6, [48, 52, 64, 48]), None),
        (7, 2): (make_bar_v1(7, [41, 45, 48, 45]), None),
        (8, 2): (make_bar_v1(8, [43, 47, 50, 48]), None),
    }
    clefs = s3.plan_lh_clefs(bar_voices, start_bar=1, max_bar=8, pc_table=s3.SHARP_PC_SPELLING, min_hold_bars=2)
    assert clefs[1] == "F" and clefs[2] == "F"
    assert clefs[3] == "G" and clefs[4] == "G" and clefs[5] == "G"
    assert clefs[6] == "F" and clefs[7] == "F" and clefs[8] == "F"


def test_gt_octave_shifts_8va_and_8vb_zero_excess_ledgers(tmp_path: Path, monkeypatch) -> None:
    """Ground-truth benchmark: extreme high RH (G6..C7) emits 8va and deep bass (E1..C1) emits 8vb with 0 >3-ledger notes."""
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    # 3 bars of 4/4 @ grid=4 (16 slots/bar)
    tuples = [
        # Bar 1: RH extreme high G6(91), A6(93), B6(95), C7(96) + LH normal C3(48)
        (0, 4, 91, 76), (4, 4, 93, 76), (8, 4, 95, 76), (12, 4, 96, 78),
        (0, 16, 48, 66),
        # Bar 2: RH normal C5(72) + LH extreme deep E1(28), D1(26), C1(24), D1(26)
        (16, 16, 72, 74),
        (16, 4, 28, 70), (20, 4, 26, 70), (24, 4, 24, 72), (28, 4, 26, 70),
        # Bar 3: both hands return to normal register
        (32, 16, 67, 72), (32, 16, 48, 66),
    ]
    mid_p = tmp_path / "extreme_octaves.mid"
    wav_p = tmp_path / "extreme_octaves.wav"
    xml_p = tmp_path / "extreme_octaves.musicxml"
    _write_score_midi(mid_p, tuples, bpm=80.0, divisions=4)
    sf.write(str(wav_p), np.zeros((4000 * 15, 2), dtype=np.float32), 4000, subtype="PCM_16")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage3_engrave_study_score.py",
            "--midi", str(mid_p),
            "--audio", str(wav_p),
            "--title", "GT Octaves",
            "--bpm", "80",
            "--beats-per-bar", "4",
            "--beat-type", "4",
            "--grid", "4",
            "--first-downbeat", "0.0",
            "--out-xml", str(xml_p),
        ],
    )
    s3.main()
    root = ET.parse(str(xml_p)).getroot()
    led = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led["notes_gt3_ledger_lines"] == 0, f"Excess ledger lines remained: {led}"
    assert led["octave_shift_count"] >= 2, f"Expected both 8va and 8vb shifts: {led}"
    assert led["unclosed_octave_shifts"] == 0, f"Unclosed octave shifts: {led}"
    assert led["verdict"] == "PASS"

    shift_types = {el.attrib.get("type") for el in root.findall(".//direction-type/octave-shift")}
    assert {"down", "up", "stop"}.issubset(shift_types), f"Missing 8va/8vb/stop types: {shift_types}"


def test_gt_stage2_register_outlier_rejects_overtone_ghost_keeps_real_high_note(tmp_path: Path) -> None:
    """Ground-truth benchmark: Stage 2 rejects an isolated weak overtone ghost (Eb7) while keeping a real strong F7."""
    s2 = _load_script("stage2_pitch_audit.py")
    sr = 22050
    dur = 6.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    sig = np.zeros_like(t)

    def add_piano_tone(t0: float, midi: int, amp: float, dur_s: float = 0.45) -> None:
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        mask = (t >= t0) & (t < t0 + dur_s)
        tt = t[mask] - t0
        env = np.exp(-tt / 0.18) * np.minimum(1.0, tt / 0.005)
        wave = np.sin(2.0 * np.pi * f0 * tt) + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0 * tt) + 0.12 * np.sin(2.0 * np.pi * 4.0 * f0 * tt)
        sig[mask] += amp * env * wave

    # 12 normal mid-register notes (C4..G5)
    notes_list: list[dict] = []
    base_pitches = [60, 64, 67, 62, 65, 69, 60, 64, 67, 65, 69, 72]
    for i, mp in enumerate(base_pitches):
        t_on = 0.2 + i * 0.4
        add_piano_tone(t_on, mp, amp=0.25)
        notes_list.append({"measure": 1 + i // 4, "beat": 1.0 + (i % 4), "t_on": t_on, "midi": mp, "name": f"N{mp}", "staff": 1})

    # At t=2.0s: strong Eb5 (75) with natural 4th harmonic -> inject fake Eb7 (99) overtone ghost into MIDI
    add_piano_tone(2.0, 75, amp=0.40)
    notes_list.append({"measure": 2, "beat": 1.0, "t_on": 2.0, "midi": 75, "name": "Eb5", "staff": 1})
    notes_list.append({"measure": 2, "beat": 1.0, "t_on": 2.0, "midi": 99, "name": "Eb7", "staff": 1})

    # At t=4.8s: REAL strong isolated high bell note F7 (101) with independent fundamental & attack!
    add_piano_tone(4.8, 101, amp=0.35)
    notes_list.append({"measure": 4, "beat": 1.0, "t_on": 4.8, "midi": 101, "name": "F7", "staff": 1})

    notes_list.sort(key=lambda x: (x["t_on"], x["midi"]))
    for n in notes_list:
        n.update(s2.harmonic_evidence(sig, sr, n["t_on"], n["midi"]))

    outliers, confirmed = s2.audit_extreme_register_outliers(notes_list)
    by_midi = {o["weaker_midi"]: o for o in outliers}
    assert 99 in by_midi and by_midi[99]["verdict"] == "CONFIRMED_REGISTER_GHOST", f"Eb7 overtone ghost missed: {by_midi}"
    assert 101 in by_midi and by_midi[101]["verdict"] == "REAL_EXTREME_NOTE", f"Real F7 wrongly flagged as ghost: {by_midi}"
    assert [c["weaker_midi"] for c in confirmed] == [99]


def test_gt_lake_real_midi_prc_regression(tmp_path: Path, monkeypatch) -> None:
    """PR-C regression on real Lake score_raw.mid: unmarked_gt12=0, excess ledgers <= 5 (down from 19), 0 unclosed shifts."""
    s1 = _load_script("stage1_tempo_and_transcribe.py")
    tm = _load_script("tempo_map.py")
    te = _load_script("transcription_engines.py")
    s3 = _load_script("stage3_engrave_study_score.py")
    eg = _load_script("eval_gate_runner.py")

    fix_dir = Path(__file__).resolve().parent / "fixtures"
    beats_data = json.loads((fix_dir / "lake_beats.json").read_text(encoding="utf-8"))
    raw_mid_path = tmp_path / "lake_score_raw.mid"
    raw_mid_path.write_bytes(base64.b64decode((fix_dir / "lake_score_raw.mid.b64").read_text(encoding="utf-8")))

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

    q_mid = tmp_path / "lake_score.mid"
    te.quantize_performance_midi(perf_notes, tmap, grid=4, beats_per_bar=4, beat_type=4, out_mid=q_mid, cc64_events=cc64_evs)

    wav_path = tmp_path / "lake_silence.wav"
    sf.write(str(wav_path), np.zeros((4000 * 225, 2), dtype=np.float32), 4000, subtype="PCM_16")
    out_xml = tmp_path / "lake_prc.musicxml"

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

    span_res = eg.evaluate_hand_spans(_collect_xml_chords(root, eg.STEP_MAP))
    assert span_res["unmarked_gt12"] == 0, f"Lake unmarked >12st: {span_res}"

    led_res = eg.evaluate_ledger_lines_and_octave_shifts(root)
    assert led_res["notes_gt3_ledger_lines"] <= 5, f"Lake >3 ledger lines too high: {led_res}"
    assert led_res["unclosed_octave_shifts"] == 0, f"Lake unclosed octave shifts: {led_res}"

    ped_res = eg.evaluate_xml_pedal_coverage(root, ped_slots, full_bar_units=16, pedal_style="legato_harmonic")
    assert ped_res["valid_sequence"] is True and ped_res["xml_cc64_coverage_ratio"] >= 0.80

    sus_res = eg.evaluate_sustain_ratio(root, ped_slots, full_bar_units=16, divisions=4, max_sustain_beats=4.0)
    assert sus_res["sustain_ratio"] >= 0.80 and sus_res["verdict"] == "PASS"
