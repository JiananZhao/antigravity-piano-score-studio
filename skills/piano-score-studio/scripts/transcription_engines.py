"""Pluggable solo-piano transcription engines (TransKun v2 default + MuScriptor optional)
and TempoMap-aware Performance-MIDI quantization preserving real MIDI velocities.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from tempo_map import TempoMap


def is_package_installed(pkg_name: str) -> bool:
    return importlib.util.find_spec(pkg_name) is not None


def resolve_transcription_engine(requested: str = "auto") -> str:
    """Select transcription backend: 'auto' prefers MIT-licensed TransKun v2 (zero HF login)."""
    req = (requested or "auto").strip().lower()
    if req in ("transkun", "muscriptor"):
        return req
    if is_package_installed("transkun"):
        return "transkun"
    if is_package_installed("muscriptor"):
        return "muscriptor"
    raise RuntimeError(
        "Neither 'transkun' nor 'muscriptor' is installed. "
        "Install TransKun v2 (MIT, no HuggingFace login required) via `pip install transkun`."
    )


def read_midi_note_events_sec(midi_path: Path, pad_sec: float = 0.0) -> list[dict]:
    """Extract note events in wall-clock seconds with real velocities from any MIDI file."""
    mid = mido.MidiFile(str(midi_path))
    tpb = mid.ticks_per_beat

    # Merge all tracks so tempo changes apply globally in chronological order
    merged = mido.merge_tracks(mid.tracks)
    cur_sec = 0.0
    cur_tempo = 500_000  # default 120 BPM
    active: dict[tuple[int, int], list[tuple[float, int]]] = {}
    notes: list[dict] = []

    for msg in merged:
        if msg.time > 0:
            cur_sec += mido.tick2second(msg.time, tpb, cur_tempo)
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (getattr(msg, "channel", 0), msg.note)
            active.setdefault(key, []).append((cur_sec, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (getattr(msg, "channel", 0), msg.note)
            stack = active.get(key)
            if stack:
                st_raw, vel = stack.pop(0)
                st = st_raw - pad_sec
                et = cur_sec - pad_sec
                if st < -0.15:
                    continue
                st_c = max(0.0, st)
                et_c = max(st_c + 0.03, et)
                notes.append(
                    {
                        "start_sec": st_c,
                        "end_sec": et_c,
                        "pitch": int(msg.note),
                        "velocity": max(1, min(127, vel)),
                    }
                )

    # Flush any unterminated notes
    for (_, pitch), stack in active.items():
        for st_raw, vel in stack:
            st = st_raw - pad_sec
            if st >= -0.15:
                st_c = max(0.0, st)
                notes.append(
                    {
                        "start_sec": st_c,
                        "end_sec": st_c + 0.25,
                        "pitch": int(pitch),
                        "velocity": max(1, min(127, vel)),
                    }
                )

    notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
    return notes


def extract_pedal_spans_from_cc64(
    cc64_events: list[dict],
    tempo_map: TempoMap,
    dur_s: float = 0.0,
    threshold: int = 64,
) -> dict:
    """Convert raw CC64 sustain pedal events into BarMap-aligned pedal spans (PR-B).

    Returns a JSON-serializable dict with `cc64_down_ratio` and `spans` in both seconds
    and TempoMap/BarMap quarter-beat coordinates (`start_q`, `end_q`, `start_bar`, `end_bar`).
    """
    ordered = sorted(
        (
            (max(0.0, float(ev["time_sec"])), max(0, min(127, int(ev["value"]))))
            for ev in (cc64_events or [])
        ),
        key=lambda x: x[0],
    )
    end_bound = max(float(dur_s), ordered[-1][0] if ordered else 0.0)
    spans_sec: list[tuple[float, float, int]] = []
    cur_start: float | None = None
    cur_depth = 0
    for t_sec, val in ordered:
        if val >= threshold:
            if cur_start is None:
                cur_start = t_sec
                cur_depth = val
            else:
                cur_depth = max(cur_depth, val)
        else:
            if cur_start is not None:
                if t_sec > cur_start + 1e-4:
                    spans_sec.append((cur_start, t_sec, cur_depth))
                cur_start = None
                cur_depth = 0
    if cur_start is not None and end_bound > cur_start + 1e-4:
        spans_sec.append((cur_start, end_bound, cur_depth))

    bar_q = max(1e-6, float(getattr(tempo_map, "bar_quarters", 4.0)))
    spans_out: list[dict] = []
    total_down = 0.0
    for s_t, e_t, depth in spans_sec:
        total_down += max(0.0, e_t - s_t)
        sq = float(tempo_map.sec_to_q(s_t))
        eq = float(tempo_map.sec_to_q(e_t))
        if eq <= sq + 1e-4:
            continue
        s_bar = 0 if sq < 0.0 else (int(sq // bar_q) + 1)
        e_bar = 0 if eq < 0.0 else (int(max(0.0, eq - 1e-6) // bar_q) + 1)
        s_beat = (sq % bar_q) + 1.0 if sq >= 0.0 else (sq + bar_q + 1.0)
        e_beat = (eq % bar_q) + 1.0 if eq >= 0.0 else (eq + bar_q + 1.0)
        spans_out.append(
            {
                "start_sec": round(s_t, 4),
                "end_sec": round(e_t, 4),
                "start_q": round(sq, 4),
                "end_q": round(eq, 4),
                "start_bar": int(s_bar),
                "start_beat": round(s_beat, 3),
                "end_bar": int(e_bar),
                "end_beat": round(e_beat, 3),
                "depth": int(depth),
            }
        )
    down_ratio = round(min(1.0, total_down / end_bound), 4) if end_bound > 1e-6 else 0.0
    return {
        "schema_version": "1.0",
        "cc64_down_ratio": down_ratio,
        "span_count": len(spans_out),
        "spans": spans_out,
    }


def clean_16th_tie_stubs(
    raw_quantized: list[tuple[int, int, int, int, float, float]],
    grid: int = 4,
    jitter_tol_slots: float = 0.85,
) -> list[tuple[int, int, int, int]]:
    """Remove 1-slot (16th-note) quantization jitter stubs on sustained notes without altering melodic 16th runs.

    Because `round(q * 4)` only snaps a note to `slot % 4 == 1` (tail) or `slot % 4 == 3` (lead)
    when its unquantized distance from the beat boundary is >= 0.50 slots, `jitter_tol_slots`
    (default 0.85) targets the `[0.50, 0.85]` post-rounding jitter band while leaving intentional
    16th syncopations (distance ~ 1.00 slots) and short melodic 16th runs (`dur <= 2`) untouched.

    Only acts when `grid == 4`:
      1. Attack-jitter leading stub: sustained note (`dur >= 4`) starting 1 slot before a beat
         (`s_on % 4 == 3`) whose unquantized onset was within `jitter_tol_slots` of the beat
         AND no short melodic note (`dur <= 2`) starts at `s_on - 1` or `s_on - 2` -> snap onset
         forward 1 slot to the beat.
      2. Release-jitter tail stub: sustained note (`dur >= 5`) ending 1 slot past a beat
         (`(s_on + dur) % 4 == 1`) whose unquantized release was within `jitter_tol_slots`
         past that beat boundary -> trim 1 slot back to the beat.
    """
    if grid != 4 or not raw_quantized:
        return [(s_on, dur, pitch, vel) for s_on, dur, pitch, vel, _, _ in raw_quantized]

    short_onsets = {s_on for s_on, dur, _, _, _, _ in raw_quantized if dur <= 2}
    cleaned: list[tuple[int, int, int, int]] = []
    for s_on, dur, pitch, vel, q_on_sl, q_off_sl in raw_quantized:
        new_on, new_dur = s_on, dur
        # 1. Leading attack-jitter stub on sustained notes (>= quarter note)
        if new_dur >= 4 and (new_on % 4 == 3):
            dist_to_beat = float(new_on + 1) - q_on_sl
            near_short_run = ((new_on - 1) in short_onsets) or ((new_on - 2) in short_onsets)
            if 0.0 <= dist_to_beat <= jitter_tol_slots and not near_short_run:
                new_on += 1
                new_dur = max(1, new_dur - 1)
        # 2. Trailing release-jitter stub past beat boundary
        end_sl = new_on + new_dur
        if new_dur >= 5 and (end_sl % 4 == 1):
            overshoot = q_off_sl - float(end_sl - 1)
            if overshoot <= jitter_tol_slots:
                new_dur = max(1, new_dur - 1)
        cleaned.append((new_on, new_dur, pitch, vel))
    return cleaned


def quantize_performance_midi(
    note_events: list[dict],
    tempo_map: TempoMap,
    grid: int,
    beats_per_bar: int,
    beat_type: int,
    out_mid: Path,
    trim_leading_bars: bool = True,
    cc64_events: list[dict] | None = None,
) -> dict:
    """Quantize wall-clock performance notes onto `tempo_map` + `grid`, preserving real velocities.

    Output MIDI tick layout matches Stage 3 (`stage3_engrave_study_score.py`):
    - If a Bar 0 pickup exists (notes in `(-bar_slots, 0)` relative to Bar 1 beat 1),
      Bar 0 occupies `[0, bar_slots)` and Bar 1 starts at `bar_slots`.
    - Otherwise Bar 1 starts at tick `0`.
    """
    tpb = 480
    ticks_per_slot = tpb / float(grid)
    bar_slots = (beats_per_bar * grid * 4) // beat_type

    raw_quantized: list[tuple[int, int, int, int, float, float]] = []
    for n in note_events:
        q_on = tempo_map.sec_to_q(n["start_sec"])
        q_off = tempo_map.sec_to_q(n["end_sec"])
        q_on_sl = q_on * grid
        q_off_sl = q_off * grid
        s_on = int(round(q_on_sl))
        s_off = max(s_on + 1, int(round(q_off_sl)))
        raw_quantized.append((s_on, s_off - s_on, int(n["pitch"]), int(n["velocity"]), q_on_sl, q_off_sl))
    quantized: list[tuple[int, int, int, int]] = clean_16th_tie_stubs(raw_quantized, grid=grid)

    if not quantized:
        raise ValueError("No notes available to quantize.")

    # Deduplicate same (start_slot, pitch) keeping strongest velocity/longest duration,
    # and trim overlapping same-pitch tails to prevent hanging MIDI notes.
    dedup_map: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for s_on, dur, pitch, vel in quantized:
        key = (s_on, pitch)
        prev = dedup_map.get(key)
        if prev is None:
            dedup_map[key] = (s_on, dur, pitch, vel)
        else:
            dedup_map[key] = (s_on, max(prev[1], dur), pitch, max(prev[3], vel))
    by_pitch: dict[int, list[tuple[int, int, int, int]]] = {}
    for item in dedup_map.values():
        by_pitch.setdefault(item[2], []).append(item)
    cleaned_q: list[tuple[int, int, int, int]] = []
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x[0])
        for idx, (s_on, dur, pitch, vel) in enumerate(pitch_notes):
            if idx + 1 < len(pitch_notes):
                nxt_on = pitch_notes[idx + 1][0]
                dur = max(1, min(dur, nxt_on - s_on))
            cleaned_q.append((s_on, dur, pitch, vel))
    cleaned_q.sort(key=lambda x: (x[0], x[2]))
    quantized = cleaned_q

    min_slot = min(x[0] for x in quantized)
    # Shift so Bar 1 starts at bar_slots if there is a Bar 0 pickup, else at 0
    if trim_leading_bars:
        if min_slot < 0:
            # Pickup notes before Bar 1: place Bar 1 at bar_slots (or multiple if pickup > 1 bar)
            bars_before = int(math.ceil(-min_slot / float(bar_slots)))
            slot_offset = bars_before * bar_slots
        else:
            slot_offset = 0
    else:
        slot_offset = max(0, -min_slot)

    mid = mido.MidiFile(ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.name = "Score Meta"
    meta.append(mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=beat_type, time=0))
    quarter_us = max(100_000, min(2_500_000, int(round(60_000_000.0 / tempo_map.quarter_bpm))))
    meta.append(mido.MetaMessage("set_tempo", tempo=quarter_us, time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.name = "Acoustic Grand Piano"
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))

    # kind: 0=note_off, 1=cc64, 2=note_on
    raw_evs: list[tuple[int, int, int, int]] = []
    for s_on, dur, pitch, vel in quantized:
        tk_on = max(0, int(round((s_on + slot_offset) * ticks_per_slot)))
        tk_off = max(tk_on + 1, int(round((s_on + dur + slot_offset) * ticks_per_slot)))
        raw_evs.append((tk_on, 2, pitch, vel))
        raw_evs.append((tk_off, 0, pitch, 0))

    cc64_written = 0
    for cc in (cc64_events or []):
        q_cc = tempo_map.sec_to_q(float(cc["time_sec"]))
        s_cc = int(round(q_cc * grid))
        tk_cc = max(0, int(round((s_cc + slot_offset) * ticks_per_slot)))
        val_cc = max(0, min(127, int(cc["value"])))
        raw_evs.append((tk_cc, 1, 64, val_cc))
        cc64_written += 1

    raw_evs.sort(key=lambda x: (x[0], x[1], x[2]))
    cur_tk = 0
    for tk, kind, p1, p2 in raw_evs:
        dt = max(0, tk - cur_tk)
        cur_tk = tk
        if kind == 2:
            tr.append(mido.Message("note_on", channel=0, note=p1, velocity=p2, time=dt))
        elif kind == 1:
            tr.append(mido.Message("control_change", channel=0, control=p1, value=p2, time=dt))
        else:
            tr.append(mido.Message("note_off", channel=0, note=p1, velocity=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=tpb))
    mid.tracks.append(tr)

    out_mid.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_mid))
    bar1_offset_quarters = round(float(slot_offset) / float(grid), 6) if grid > 0 else 0.0
    bars_before_out = int(round(slot_offset / float(bar_slots))) if (slot_offset > 0 and bar_slots > 0) else 0
    return {
        "note_count": len(quantized),
        "cc64_count": cc64_written,
        "slot_offset": slot_offset,
        "bars_before": bars_before_out,
        "bar1_offset_quarters": bar1_offset_quarters,
        "has_pickup": min_slot < 0,
        "quantized_midi": str(out_mid),
    }


def run_transkun_transcribe(
    audio_path: Path,
    out_raw_mid: Path,
    device: str = "cpu",
    pad_sec: float = 0.0,
    weight_path: str | None = None,
) -> list[dict]:
    """Run TransKun v2 (`python -m transkun.transcribe`) and return wall-clock note events."""
    out_raw_mid.parent.mkdir(parents=True, exist_ok=True)
    # TransKun v2 CLI supports 'cuda' and 'cpu'; map 'mps' safely to 'cpu' to avoid backend errors
    tk_device = "cuda" if device == "cuda" else "cpu"

    with tempfile.TemporaryDirectory(prefix="transkun-pad-") as tmpd:
        in_audio = audio_path
        if pad_sec > 0.0:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            pad_frames = int(round(pad_sec * sr))
            padded = np.vstack([np.zeros((pad_frames, data.shape[1]), dtype=np.float32), data])
            in_audio = Path(tmpd) / "padded_input.wav"
            sf.write(str(in_audio), padded, sr, subtype="PCM_24")

        tmp_mid = Path(tmpd) / "transkun_raw.mid"
        cmd = [sys.executable, "-m", "transkun.transcribe", str(in_audio), str(tmp_mid), "--device", tk_device]
        if weight_path:
            cmd.extend(["--weight", str(weight_path)])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=900)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"TransKun v2 transcription timed out after {exc.timeout}s on device='{tk_device}'. "
                "For long recordings on CPU, consider using --device cuda or splitting the audio."
            ) from exc
        if proc.returncode != 0 and tk_device != "cpu":
            # Graceful fallback to CPU if CUDA invocation failed
            cmd_cpu = [sys.executable, "-m", "transkun.transcribe", str(in_audio), str(tmp_mid), "--device", "cpu"]
            if weight_path:
                cmd_cpu.extend(["--weight", str(weight_path)])
            try:
                proc = subprocess.run(cmd_cpu, capture_output=True, text=True, errors="replace", timeout=900)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"TransKun v2 CPU fallback timed out after {exc.timeout}s. "
                    "Consider using a GPU (--device cuda) or shorter audio segments."
                ) from exc

        if proc.returncode != 0 or not tmp_mid.is_file():
            raise RuntimeError(f"TransKun v2 transcription failed: {proc.stderr or proc.stdout}")

        notes = read_midi_note_events_sec(tmp_mid, pad_sec=pad_sec)
        # Save raw performance MIDI (shifted with CC64 pedals preserved if padded, or verbatim if pad_sec == 0)
        if pad_sec <= 0.0:
            out_raw_mid.write_bytes(tmp_mid.read_bytes())
        else:
            cc64_events = read_midi_cc64_events_sec(tmp_mid, pad_sec=pad_sec)
            _write_raw_performance_midi(notes, out_raw_mid, cc64_events=cc64_events)
        return notes


def read_midi_cc64_events_sec(midi_path: Path, pad_sec: float = 0.0) -> list[dict]:
    """Extract CC64 sustain pedal events in wall-clock seconds, subtracting leading pad_sec (P1-7)."""
    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mid.ticks_per_beat))
    tempo_events: list[tuple[int, int]] = []
    for tr in mid.tracks:
        tk = 0
        for msg in tr:
            tk += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((tk, int(msg.tempo)))
    tempo_events.sort(key=lambda x: x[0])

    def tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        cur_tk = 0
        cur_tempo = 500_000
        for t_tk, tmp in tempo_events:
            if t_tk >= target_tick:
                break
            if t_tk > cur_tk:
                sec += mido.tick2second(t_tk - cur_tk, tpb, cur_tempo)
                cur_tk = t_tk
            cur_tempo = tmp
        if target_tick > cur_tk:
            sec += mido.tick2second(target_tick - cur_tk, tpb, cur_tempo)
        return sec

    raw_cc: list[tuple[float, int]] = []
    for tr in mid.tracks:
        tk = 0
        for msg in tr:
            tk += msg.time
            if msg.type == "control_change" and msg.control == 64:
                raw_cc.append((tick_to_sec(tk), int(msg.value)))
    raw_cc.sort(key=lambda x: x[0])

    out: list[dict] = []
    initial_val: int | None = None
    for t_sec, val in raw_cc:
        t_adj = t_sec - pad_sec
        if t_adj < 0.0:
            initial_val = val
        else:
            out.append({"time_sec": round(t_adj, 5), "value": val})
    if initial_val is not None and initial_val > 0:
        if not out or out[0]["time_sec"] > 0.0:
            out.insert(0, {"time_sec": 0.0, "value": initial_val})
    return out


def _write_raw_performance_midi(
    notes: list[dict],
    out_mid: Path,
    cc64_events: list[dict] | None = None,
) -> None:
    """Write unquantized performance MIDI in real seconds (120 BPM reference, 960 ticks/sec)."""
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    tr.name = "TransKun Raw Performance"
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))

    ticks_per_sec = 960.0
    # kind: 0=cc64, 1=note_off, 2=note_on
    evs: list[tuple[int, int, int, int]] = []
    for n in notes:
        tk_on = max(0, int(round(n["start_sec"] * ticks_per_sec)))
        tk_off = max(tk_on + 1, int(round(n["end_sec"] * ticks_per_sec)))
        evs.append((tk_on, 2, n["pitch"], n["velocity"]))
        evs.append((tk_off, 1, n["pitch"], 0))
    for cc in (cc64_events or []):
        tk_cc = max(0, int(round(float(cc["time_sec"]) * ticks_per_sec)))
        evs.append((tk_cc, 0, 64, max(0, min(127, int(cc["value"])))))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))

    cur_tk = 0
    for tk, kind, p1, p2 in evs:
        dt = max(0, tk - cur_tk)
        cur_tk = tk
        if kind == 0:
            tr.append(mido.Message("control_change", channel=0, control=p1, value=p2, time=dt))
        elif kind == 2:
            tr.append(mido.Message("note_on", channel=0, note=p1, velocity=p2, time=dt))
        else:
            tr.append(mido.Message("note_off", channel=0, note=p1, velocity=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=tpb))
    mid.tracks.append(tr)
    out_mid.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_mid))
