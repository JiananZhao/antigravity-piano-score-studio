"""Stage 4.2-4.4: Generalized two-band LH/RH velocity calibration, CC64 pedaling,
Salamander Grand Piano rendering (sfizz_render CLI or music-learning NativeHost),
and closed-loop two-band acoustic mastering.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mido
import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from tempo_map import TempoMap, load_tempo_map
from style_analyzer import load_style_profile
from audio_match import (
    apply_eq_fft,
    apply_peak_limiter,
    bar_rms_correlation,
    c50_db,
    compute_cc64_down_ratio,
    design_match_eq,
    detect_sound_end,
    estimate_decay_rate,
    estimate_room_rt60,
    estimate_rt60_ending_diff,
    find_clean_release_windows,
    integrated_lufs,
    long_term_spectrum_db,
    search_optimal_wet_mix,
    select_c50_onsets,
    spectral_centroid_hz,
    spectral_rolloff_hz,
)
from pedal_and_velocity import (
    align_microtiming_to_transkun,
    apply_phrase_expression_and_contrast,
    audio_guided_legato_bridge,
    bridge_short_strong_notes_across_pedal_gaps,
    build_performance_notes_from_raw_midi,
    calibrate_chord_voicing_from_audio,
    closed_loop_velocity_calibration,
    compute_dynamic_pedal_events,
    enforce_top_voice_voicing_floor,
    fuse_transkun_velocities,
    apply_trill_recoveries_to_notes,
    load_confirmed_ghosts_from_audit,
    load_suspect_weak_notes_from_audit,
    load_trill_recoveries_from_audit,
    preserve_phrase_dynamic_swell,
    read_midi_pedal_events,
    resolve_expressiveness_controls,
    shape_arpeggio_clusters,
    stabilize_repedal_sustain_catch,
    suppress_repedal_double_triggers,
    read_midi_performance_events,
    read_midi_soft_pedal_events,
    read_midi_soft_pedal_spans,
    sanitize_soft_pedal_events,
)
from initial_pedal_backfill import backfill_initial_sustain_pedal

STEP_MAP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FIFTHS_TO_KEY = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}


def find_plugin_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_config(plugin_root: Path, cfg_arg: str | None) -> dict:
    p = Path(cfg_arg) if cfg_arg else (plugin_root / "config.json")
    if not p.is_file():
        p = plugin_root / "config.example.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def parse_notes_from_xml(
    xml_path: Path,
    bpm: float,
    beats_per_bar: int,
    first_downbeat: float,
    tempo_map: TempoMap | None = None,
) -> tuple[list[dict], int, int]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    divisions = int(root.findtext(".//attributes/divisions", "2"))
    beat_type = int(root.findtext(".//attributes/time/beat-type", "4"))
    quarter_s = (60.0 / bpm) * (beat_type / 4.0)
    unit_s = quarter_s / float(divisions)
    bar_units = (beats_per_bar * divisions * 4) // beat_type

    open_ties: dict[tuple[int, int], dict] = {}
    finished: list[dict] = []
    max_bar = 1

    for m in root.findall(".//part/measure"):
        b = int(m.attrib["number"])
        max_bar = max(max_bar, b)
        implicit = m.attrib.get("implicit") == "yes"
        cur, last_on, max_end = 0, 0, 0
        raw_items = []
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration"))
            elif el.tag == "note":
                is_ch = el.find("chord") is not None
                dur = int(el.findtext("duration"))
                on = last_on if is_ch else cur
                if not is_ch:
                    last_on = cur
                    cur += dur
                    max_end = max(max_end, cur)
                p = el.find("pitch")
                if p is None:
                    continue
                midi = (int(p.findtext("octave")) + 1) * 12 + STEP_MAP[p.findtext("step")] + int(p.findtext("alter", "0"))
                staff = int(el.findtext("staff", "1"))
                ts = any(t.attrib.get("type") == "stop" for t in el.findall("tie"))
                te = any(t.attrib.get("type") == "start" for t in el.findall("tie"))
                arp = el.find(".//notations/arpeggiate") is not None
                raw_items.append((on, dur, midi, staff, ts, te, arp))

        bar_slot_0 = (bar_units - max_end) if (b == 0 and implicit) else (b * bar_units)
        # Sort chronologically by onset slot (with tie_stop before new attacks) so voice 1/2
        # ordering in MusicXML never closes or orphans a cross-bar tie from the prior measure.
        raw_items.sort(key=lambda item: (item[0], 0 if item[4] else 1, item[3], item[2]))
        for on, dur, midi, staff, ts, te, arp in raw_items:
            gs, ge = bar_slot_0 + on, bar_slot_0 + on + dur
            key = (staff, midi)
            if ts and key in open_ties:
                obj = open_ties[key]
                obj["end_slot"] = max(obj["end_slot"], ge)
                if not te:
                    finished.append(open_ties.pop(key))
            else:
                obj = {"measure": b, "start_slot": gs, "end_slot": ge, "pitch": midi, "staff": staff, "arpeggiate": arp}
                if te:
                    if key in open_ties:
                        finished.append(open_ties.pop(key))
                    open_ties[key] = obj
                else:
                    finished.append(obj)

    for rem in open_ties.values():
        finished.append(rem)
    for n in finished:
        if tempo_map is not None and tempo_map.is_rubato:
            n["st"] = tempo_map.slot_to_sec(n["start_slot"] - bar_units, divisions)
            n["et"] = tempo_map.slot_to_sec(n["end_slot"] - bar_units, divisions)
        else:
            n["st"] = first_downbeat + (n["start_slot"] - bar_units) * unit_s
            n["et"] = first_downbeat + (n["end_slot"] - bar_units) * unit_s
    finished.sort(key=lambda x: (x["st"], x["staff"], x["pitch"]))
    return finished, max_bar, beat_type


def rh_harm_db(mono: np.ndarray, sr: int, st: float, pitch: int) -> float:
    f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
    ch = mono[max(0, int((st - 0.005) * sr)) : min(len(mono), int((st + 0.095) * sr))]
    if len(ch) < 64:
        return -55.0
    sp = np.abs(np.fft.rfft(ch * np.hanning(len(ch)), n=8192)) / (len(ch) + 1e-12)
    fs = np.fft.rfftfreq(8192, 1.0 / sr)
    e = 0.0
    for h, w in ((1, 1.0), (2, 0.7), (3, 0.45), (4, 0.25)):
        ft = f0 * h
        if ft > sr / 2 - 100:
            break
        bw = max(ft * 0.05, 10.0)
        m = (fs >= ft - bw) & (fs <= ft + bw)
        if np.any(m):
            e += w * float(np.max(sp[m] ** 2))
    return 10.0 * np.log10(max(1e-12, e))


def lh_expr_db(mono: np.ndarray, lh_band: np.ndarray, sr: int, st: float, pitch: int) -> float:
    f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
    i0, i1 = max(0, int((st - 0.005) * sr)), min(len(mono), int((st + 0.150) * sr))
    lhc = lh_band[i0:i1]
    lh_rms = 20.0 * np.log10(float(np.sqrt(np.mean(lhc ** 2))) + 1e-12) if len(lhc) else -55.0
    ch = mono[i0:i1]
    if len(ch) < 64:
        return lh_rms
    sp = np.abs(np.fft.rfft(ch * np.hanning(len(ch)), n=16384)) / (len(ch) + 1e-12)
    fs = np.fft.rfftfreq(16384, 1.0 / sr)
    he = 0.0
    for h, w in ((1, 1.0), (2, 0.85), (3, 0.55), (4, 0.35)):
        ft = f0 * h
        if ft > sr / 2 - 100:
            break
        bw = max(ft * 0.06, 8.0)
        m = (fs >= ft - bw) & (fs <= ft + bw)
        if np.any(m):
            he += w * float(np.mean(sp[m] ** 2))
    return 0.65 * lh_rms + 0.35 * (10.0 * np.log10(max(1e-12, he)) + 26.0)


def export_midi(
    render_notes: list[dict],
    controllers: list[dict],
    rate: int,
    bpm: float,
    beats_per_bar: int,
    beat_type: int,
    key_fifths: int,
    out_mid: Path,
    tempo_map: TempoMap | None = None,
) -> None:
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    meta.name = "Calibrated Salamander Edition"
    meta.append(mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=beat_type, time=0))
    meta.append(mido.MetaMessage("key_signature", key=FIFTHS_TO_KEY.get(key_fifths, "C"), time=0))
    quarter_bpm = bpm * (4.0 / beat_type)
    use_rubato = tempo_map is not None and tempo_map.is_rubato
    tempo_segs = tempo_map.midi_tempo_segments(tpb) if use_rubato and tempo_map is not None else None
    if use_rubato and tempo_segs:
        prev_tk = 0
        for tk, _, us in tempo_segs:
            meta.append(mido.MetaMessage("set_tempo", tempo=us, time=max(0, tk - prev_tk)))
            prev_tk = tk
    else:
        meta.append(mido.MetaMessage("set_tempo", tempo=int(round(60_000_000 / quarter_bpm)), time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))

    ticks_per_sec = float(tpb) * (quarter_bpm / 60.0)
    for name, staff_num, inc_cc in (("Piano Right Hand", 1, False), ("Piano Left Hand & Pedal", 2, True)):
        tr = mido.MidiTrack()
        tr.name = name
        tr.append(mido.Message("program_change", channel=0, program=0, time=0))
        evs = []
        for n in render_notes:
            if n["staff"] != staff_num:
                continue
            v = max(1, min(127, int(round(n["velocity"] * 127))))
            evs.append((n["sample"], "on", n["note"], v))
            evs.append((n["sample"] + n["duration_samples"], "off", n["note"], 0))
        if inc_cc:
            for c in controllers:
                evs.append((c["sample"], "cc", c["controller"], c["value"]))
        evs.sort(key=lambda x: (x[0], 0 if x[1] == "cc" else (1 if x[1] == "off" else 2), x[2]))
        cur_tk = 0
        for smp, kind, p1, p2 in evs:
            t_sec = smp / float(rate)
            abs_tk = (
                tempo_map.sec_to_tick(t_sec, tpb, segments=tempo_segs)
                if (use_rubato and tempo_map is not None)
                else max(0, int(round(t_sec * ticks_per_sec)))
            )
            dt = max(0, abs_tk - cur_tk)
            cur_tk = abs_tk
            if kind == "on":
                tr.append(mido.Message("note_on", channel=0, note=p1, velocity=p2, time=dt))
            elif kind == "off":
                tr.append(mido.Message("note_off", channel=0, note=p1, velocity=0, time=dt))
            else:
                tr.append(mido.Message("control_change", channel=0, control=p1, value=p2, time=dt))
        tr.append(mido.MetaMessage("end_of_track", time=480))
        mid.tracks.append(tr)
    mid.save(str(out_mid))


def render_with_sfizz_or_native(
    plugin_root: Path, cfg: dict, render_notes: list[dict], controllers: list[dict],
    mid_path: Path, raw_wav: Path, rate: int, total_samples: int
) -> None:
    backend = cfg.get("renderer_backend", "auto")
    sfz_rel = cfg.get("salamander_sfz", "assets_local/salamander/Salamander Grand Piano V3.sfz")
    ml_root_str = cfg.get("music_learning_root") or os.environ.get("MUSIC_LEARNING_ROOT", "")
    sfz_candidates = [
        Path(sfz_rel) if Path(sfz_rel).is_absolute() else (plugin_root / sfz_rel),
        plugin_root / "assets_local" / "salamander" / "Salamander Grand Piano V3.sfz",
    ]
    if ml_root_str:
        sfz_candidates.append(Path(ml_root_str) / "data" / "instruments" / "render_tmp" / "resources" / "Salamander Grand Piano V3.sfz")
    sfz_path = next((p for p in sfz_candidates if p.is_file()), None)
    if not sfz_path:
        sal_dir = plugin_root / "assets_local" / "salamander"
        if sal_dir.is_dir():
            sfz_path = next((p for p in sorted(sal_dir.rglob("*Salamander*.sfz")) if p.is_file()), None)
    if not sfz_path:
        raise FileNotFoundError("Salamander Grand Piano V3.sfz not found. Run setup_assets.py --download-salamander")

    sfizz_exe = cfg.get("sfizz_render_exe") or shutil.which("sfizz_render")
    if not sfizz_exe:
        sfizz_dir = plugin_root / "assets_local" / "sfizz"
        if sfizz_dir.is_dir():
            for name in (("sfizz_render.exe", "sfizz_render") if sys.platform == "win32" else ("sfizz_render",)):
                hit = next((p for p in sfizz_dir.rglob(name) if p.is_file()), None)
                if hit:
                    sfizz_exe = str(hit)
                    break
    if backend in ("auto", "sfizz_render") and sfizz_exe:
        cmd = [
            str(sfizz_exe),
            "--sfz", str(sfz_path),
            "--midi", str(mid_path),
            "--wav", str(raw_wav),
            "--samplerate", str(rate),
            "--quality", "1",
            "--polyphony", "64",
            "--use-eot",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired as exc:
            if backend == "sfizz_render":
                raise RuntimeError(
                    f"sfizz_render timed out after {exc.timeout}s while rendering {mid_path.name}."
                ) from exc
            print(f"[WARN] sfizz_render timed out after {exc.timeout}s; checking fallback backend.")
            proc = None
        if proc is not None and proc.returncode == 0 and raw_wav.is_file():
            return

    ml_root = Path(ml_root_str) if ml_root_str else None
    if backend in ("auto", "native_host") and ml_root and (ml_root / "scripts" / "native_host.py").is_file():
        sys.path.insert(0, str(ml_root))
        sys.path.insert(0, str(ml_root / "src"))
        sys.path.insert(0, str(ml_root / "scripts"))
        from music_learning.instruments import materialize, preset_spec
        from native_host import NativeHost

        inst_root = ml_root / "data" / "instruments"
        cat = json.loads((inst_root / "catalog.json").read_text(encoding="utf-8"))
        preset = next(x for x in cat["presets"] if x["id"] == "salamander-grand")
        temp_dir = inst_root / "render_tmp"
        temp_dir.mkdir(exist_ok=True)
        local_entry = temp_dir / "resources" / preset["entrypoint"]
        if not local_entry.exists():
            local_entry = materialize(SimpleNamespace(instrument_library=inst_root), preset, temp_dir / "resources")
        spec = dict(id="instrument", path=preset["plugin_path"], binary_sha256=preset["plugin_sha256"], identifier=preset["identifier"])
        spec.update(preset_spec(preset, local_entry))
        host_notes = [{k: v for k, v in n.items() if k != "staff"} for n in render_notes]
        project = {
            "revision_id": "plugin-salamander-render",
            "sample_rate": rate,
            "block_size": 1024,
            "duration_samples": total_samples,
            "tail_samples": rate * 4,
            "tracks": [{"id": "piano", "gain_db": -1.0, "plugins": [spec], "notes": host_notes, "controllers": controllers}],
        }
        host = NativeHost(diagnostics=temp_dir / "native")
        host.call({"schema_version": 1, "action": "render", "project": project, "output_path": str(raw_wav)}, timeout=720)
        return

    raise RuntimeError("Neither sfizz_render nor music-learning NativeHost is available. Check setup_assets.py --check")


def compute_natural_hall_wet(
    sig: np.ndarray,
    sr: int,
    rt60_sec: float = 2.0,
    wet_hp_hz: float = 200.0,
    wet_lp_hz: float = 2600.0,
) -> np.ndarray:
    """Compute 100% wet stereo concert-hall reverb signal via pure NumPy FFT convolution.

    Uses decorrelated stereo early reflections + frequency-damped diffuse tail with
    configurable wet high-pass (`wet_hp_hz`) and low-pass damping (`wet_lp_hz`).
    """
    sig = np.asarray(sig, dtype=np.float64)
    if sig.ndim == 1:
        sig = np.column_stack([sig, sig])
    if len(sig) == 0:
        return sig.copy()

    ir_len = int(round(max(0.5, rt60_sec * 1.15) * sr))
    t = np.arange(ir_len, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(202604)

    # Frequency-dependent exponential decay envelopes (RT60: -60 dB => exp(-6.9078 * t / rt60))
    tau_lo = max(0.15, rt60_sec / 6.9078)
    tau_hi = max(0.08, (rt60_sec * 0.42) / 6.9078)
    pre_s = int(round(0.018 * sr))
    fade_s = max(1, int(round(0.025 * sr)))
    gate = np.zeros(ir_len, dtype=np.float64)
    if pre_s < ir_len:
        gate[pre_s:] = 1.0
        f_end = min(ir_len, pre_s + fade_s)
        gate[pre_s:f_end] = np.linspace(0.0, 1.0, f_end - pre_s)

    env_lo = gate * np.exp(-np.maximum(0.0, t - 0.018) / tau_lo)
    env_hi = gate * np.exp(-np.maximum(0.0, t - 0.018) / tau_hi)

    freqs = np.fft.rfftfreq(ir_len, 1.0 / sr)
    hp_mask = np.clip((freqs - wet_hp_hz * 0.75) / max(wet_hp_hz * 0.5, 1.0), 0.0, 1.0)
    lp_mask = 1.0 / (1.0 + (freqs / max(wet_lp_hz, 200.0)) ** 2)
    hi_mask = (1.0 - lp_mask) * (1.0 / (1.0 + (freqs / max(wet_lp_hz * 2.8, 3500.0)) ** 2))

    # Subtle stereo early reflections (14..62 ms)
    early_taps = (
        (0.014, 0.42, 0.25),
        (0.023, 0.22, 0.36),
        (0.034, 0.30, 0.18),
        (0.047, 0.15, 0.26),
        (0.061, 0.20, 0.14),
    )

    ir = np.zeros((ir_len, 2), dtype=np.float64)
    for ch in range(2):
        noise = rng.standard_normal(ir_len)
        sp = np.fft.rfft(noise)
        lo_tail = np.fft.irfft(sp * hp_mask * lp_mask, n=ir_len) * env_lo
        hi_tail = np.fft.irfft(sp * hp_mask * hi_mask, n=ir_len) * env_hi
        chan_ir = lo_tail + 0.55 * hi_tail
        for tap_t, g_l, g_r in early_taps:
            idx = int(round(tap_t * sr))
            if idx < ir_len:
                chan_ir[idx] += g_l if ch == 0 else g_r
        # Re-apply wet high-pass to full IR (including early reflections) so sub-wet_hp_hz stays clean
        ir_sp = np.fft.rfft(chan_ir)
        chan_ir = np.fft.irfft(ir_sp * hp_mask, n=ir_len)
        norm = float(np.sqrt(np.sum(chan_ir ** 2))) + 1e-12
        ir[:, ch] = chan_ir / norm

    n_out = len(sig)
    n_fft = 1 << (n_out + ir_len - 1).bit_length()
    wet = np.zeros_like(sig)
    for ch in range(2):
        conv = np.fft.irfft(
            np.fft.rfft(sig[:, ch], n=n_fft) * np.fft.rfft(ir[:, ch], n=n_fft),
            n=n_fft,
        )
        wet[:, ch] = conv[:n_out]
    return wet


def apply_natural_hall_reverb(
    sig: np.ndarray,
    sr: int,
    wet_mix: float = 0.18,
    rt60_sec: float = 2.0,
    wet_hp_hz: float = 200.0,
    wet_lp_hz: float = 2600.0,
) -> np.ndarray:
    """Apply warm, non-metallic stereo concert-hall reverb via pure NumPy FFT convolution."""
    sig = np.asarray(sig, dtype=np.float64)
    if sig.ndim == 1:
        sig = np.column_stack([sig, sig])
    if wet_mix <= 0.0 or len(sig) == 0:
        return sig
    wet = compute_natural_hall_wet(sig, sr, rt60_sec=rt60_sec, wet_hp_hz=wet_hp_hz, wet_lp_hz=wet_lp_hz)
    dry_gain = float(np.sqrt(max(0.0, 1.0 - wet_mix * wet_mix)))
    return dry_gain * sig + wet_mix * wet


def _audio_duration_sec(audio_path: Path) -> float | None:
    """Return audio duration in seconds via soundfile.info(), falling back to ffprobe."""
    if not audio_path.is_file():
        return None
    try:
        info = sf.info(str(audio_path))
        if info.frames > 0 and info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe:
        try:
            proc = subprocess.run(
                [
                    ffprobe_exe,
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip())
                if val > 0:
                    return val
        except Exception:
            pass
    return None


def export_mp3_from_wav(
    wav_path: Path,
    mp3_path: Path,
    bitrate: str = "320k",
    max_dur_diff_sec: float = 1.5,
) -> Path | None:
    """Convert rendered WAV deliverable to high-quality MP3 via ffmpeg with duration verification."""
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe or not wav_path.is_file():
        return None
    wav_dur = _audio_duration_sec(wav_path)

    def _run_encode(src_wav: Path) -> tuple[bool, float | None, int]:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(src_wav),
            "-vn",
            "-codec:a", "libmp3lame",
            "-b:a", bitrate,
            str(mp3_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            print(f"[WARN] ffmpeg MP3 export timed out for {src_wav.name}; skipping MP3.")
            return False, None, -1
        if proc.returncode != 0 or not mp3_path.is_file() or mp3_path.stat().st_size == 0:
            return False, None, int(proc.returncode)
        mp3_dur = _audio_duration_sec(mp3_path)
        if wav_dur is not None and mp3_dur is not None and abs(mp3_dur - wav_dur) > max_dur_diff_sec:
            return False, mp3_dur, int(proc.returncode)
        return True, mp3_dur, int(proc.returncode)

    ok, mp3_dur, rc = _run_encode(wav_path)
    if ok:
        return mp3_path

    # Retry once via clean PCM_16 intermediate WAV if 24-bit WAV transcoding truncated or failed
    if wav_dur is not None and mp3_dur is not None:
        print(
            f"[WARN] MP3 duration mismatch ({mp3_dur:.2f}s vs WAV {wav_dur:.2f}s); "
            f"retrying via PCM_16 intermediate..."
        )
    else:
        print(f"[WARN] ffmpeg MP3 export failed (code={rc}); retrying via PCM_16 intermediate...")

    tmp_wav = mp3_path.with_suffix(".tmp_pcm16.wav")
    try:
        data, sr = sf.read(str(wav_path), dtype="float32")
        sf.write(str(tmp_wav), data, sr, subtype="PCM_16")
        ok2, mp3_dur2, rc2 = _run_encode(tmp_wav)
        if ok2:
            return mp3_path
        print(
            f"[WARN] MP3 export retry failed (code={rc2}, mp3_dur={mp3_dur2}, wav_dur={wav_dur}); "
            f"removing corrupt MP3 and keeping WAV deliverable only."
        )
    except Exception as exc:
        print(f"[WARN] PCM_16 fallback failed ({exc}); keeping WAV deliverable only.")
    finally:
        tmp_wav.unlink(missing_ok=True)
    mp3_path.unlink(missing_ok=True)
    return None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Stage 4.2-4.4 calibrated Salamander audio & MIDI renderer")
    ap.add_argument("--xml", required=True)
    ap.add_argument("--orig-audio", required=True)
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--beats-per-bar", type=int, required=True)
    ap.add_argument("--first-downbeat", type=float, required=True)
    ap.add_argument("--stage1-cal", default=None, help="Optional Stage 1 stage1_calibration.json for rubato tempo-map alignment")
    ap.add_argument("--key-fifths", type=int, default=-2)
    ap.add_argument("--song-name", default="PianoPiece")
    ap.add_argument("--style-profile", default=None, help="Optional v3.0 style profile JSON or ID")
    ap.add_argument("--transkun-midi", default=None, help="Optional Stage 1 MIDI with real TransKun velocities for touch fusion")
    ap.add_argument("--pitch-audit", default=None, help="Optional Stage 2 pitch_audit.json for confirmed ghost removal on raw performance MIDI")
    ap.add_argument("--match-eq", default="on", choices=("on", "off"), help="Apply smooth 1/3-octave match EQ toward original timbre")
    ap.add_argument("--eq-strength", type=float, default=0.7, help="Match EQ strength (0.0..1.0; raised to 0.85 when CC67 soft-pedal ratio >= 0.3)")
    ap.add_argument("--touch-softness", type=float, default=0.0, help="User macro knob (-1.0 crisper .. +1.0 softer/warmer touch)")
    ap.add_argument("--dynamic-contrast", type=float, default=0.0, help="User macro knob (-1.0 flatter .. +1.0 wider dynamic contrast & phrase breathing)")
    ap.add_argument("--bass-warmth", type=float, default=0.0, help="User macro knob (-1.0 punchier .. +1.0 warmer/tamed bass register)")
    ap.add_argument("--pedal-clarity", type=float, default=0.0, help="User macro knob (-1.0 lush/wetter .. +1.0 cleaner/drier pedal & hall)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    plugin_root = find_plugin_root()
    cfg = load_config(plugin_root, args.config)

    orig_d, sr_orig = sf.read(args.orig_audio, dtype="float64", always_2d=True)
    mono_orig = orig_d.mean(axis=1)
    lufs_orig = integrated_lufs(orig_d, sr_orig)
    target_lufs = float(np.clip(lufs_orig, -24.0, -10.0))
    orig_sound_end = detect_sound_end(orig_d, sr_orig, floor_db=-60.0)

    fft_full = np.fft.rfft(mono_orig)
    freqs_o = np.fft.rfftfreq(len(mono_orig), 1.0 / sr_orig)
    lh_band = np.fft.irfft(np.where((freqs_o >= 45.0) & (freqs_o <= 350.0), fft_full, 0.0), n=len(mono_orig))
    rh_band = np.fft.irfft(np.where((freqs_o >= 350.0) & (freqs_o <= 3500.0), fft_full, 0.0), n=len(mono_orig))

    xml_beat_type = int(ET.parse(args.xml).getroot().findtext(".//attributes/time/beat-type", "4"))
    tmap = load_tempo_map(args.stage1_cal, args.bpm, args.beats_per_bar, xml_beat_type, args.first_downbeat)
    notes, max_bar, beat_type = parse_notes_from_xml(Path(args.xml), args.bpm, args.beats_per_bar, args.first_downbeat, tempo_map=tmap)
    if not notes:
        raise ValueError(f"No playable notes found in MusicXML: {args.xml}")

    bar_lh_db, bar_rh_db = {}, {}
    for m in range(0, max_bar + 1):
        t0_raw, t1 = tmap.bar_bounds_sec(m)
        t0 = max(0.0, t0_raw)
        i0, i1 = int(t0 * sr_orig), min(len(mono_orig), int(t1 * sr_orig))
        bar_lh_db[m] = 20.0 * np.log10(float(np.sqrt(np.mean(lh_band[i0:i1] ** 2))) + 1e-12) if i1 > i0 else -55.0
        bar_rh_db[m] = 20.0 * np.log10(float(np.sqrt(np.mean(rh_band[i0:i1] ** 2))) + 1e-12) if i1 > i0 else -55.0

    rh_all = [n for n in notes if n["staff"] == 1]
    lh_all = [n for n in notes if n["staff"] == 2]
    if rh_all:
        for n in rh_all:
            n["raw_db"] = rh_harm_db(mono_orig, sr_orig, n["st"], n["pitch"])
        rh_dbs = [n["raw_db"] for n in rh_all]
        p10, p90 = np.percentile(rh_dbs, 10), np.percentile(rh_dbs, 90)
        rh_raw = [48.0 + np.clip((n["raw_db"] - p10) / (p90 - p10 + 1e-5), 0.0, 1.0) * 44.0 for n in rh_all]
        if len(rh_raw) >= 3:
            rh_sm = 0.60 * np.convolve(rh_raw, np.ones(3) / 3.0, mode="same") + 0.40 * np.array(rh_raw)
        else:
            rh_sm = np.array(rh_raw, dtype=np.float64)
        for n, v in zip(rh_all, rh_sm):
            n["calc_vel"] = int(np.clip(round(v), 42, 92))
        rh_slots: dict[int, list[dict]] = {}
        for n in rh_all:
            rh_slots.setdefault(n["start_slot"], []).append(n)
        for g in rh_slots.values():
            if len(g) >= 2:
                top = max(g, key=lambda x: x["pitch"])
                top["calc_vel"] = min(94, top["calc_vel"] + 4)

    bar_rh_mean, last_v = {}, 68.0
    for m in range(0, max_bar + 1):
        vals = [n["calc_vel"] for n in rh_all if n["measure"] == m]
        if vals:
            last_v = float(np.mean(vals))
        bar_rh_mean[m] = last_v

    if lh_all:
        for n in lh_all:
            nd = lh_expr_db(mono_orig, lh_band, sr_orig, n["st"], n["pitch"])
            n["raw_db"] = 0.50 * nd + 0.50 * bar_lh_db.get(n["measure"], nd)
        lh_p5, lh_p95 = np.percentile([n["raw_db"] for n in lh_all], 5), np.percentile([n["raw_db"] for n in lh_all], 95)
        for n in lh_all:
            m = n["measure"]
            norm = float(np.clip((n["raw_db"] - lh_p5) / (lh_p95 - lh_p5 + 1e-5), 0.0, 1.0))
            vel = 30.0 + (norm ** 1.15) * 42.0
            if n["pitch"] <= 40:
                vel -= 8.0
            elif n["pitch"] <= 46:
                vel -= 5.0
            if (bar_lh_db[m] - bar_rh_db[m]) < -4.0:
                vel = min(vel, bar_rh_mean[m] - 14.0)
            n["calc_vel"] = int(np.clip(round(vel), 26, 74))

    profile = load_style_profile(args.style_profile) if args.style_profile else None
    dyn_cfg = (profile or {}).get("dynamics", {})
    pedal_style = str(dyn_cfg.get("pedal_style", "legato_harmonic"))
    expr = resolve_expressiveness_controls(
        dyn_cfg,
        touch_softness=args.touch_softness,
        dynamic_contrast=args.dynamic_contrast,
        bass_warmth=args.bass_warmth,
        pedal_clarity=args.pedal_clarity,
    )
    rh_ceiling_vel = int(expr["rh_ceiling_vel"])
    lh_ceiling_vel = int(expr["lh_ceiling_vel"])
    high_register_start_midi = expr["high_register_start_midi"]
    high_register_vel_cap = expr["high_register_vel_cap"]
    high_register_max_rise_vel = expr["high_register_max_rise_vel"]
    high_phrase_spike_limit = expr["high_phrase_spike_limit"]
    high_register_ramp_semitones = int(expr["high_register_ramp_semitones"])
    melody_phrase_spike_start_midi = expr["melody_phrase_spike_start_midi"]
    melody_phrase_spike_limit = expr["melody_phrase_spike_limit"]
    bass_register_end_midi = expr["bass_register_end_midi"]
    bass_register_vel_cap = expr["bass_register_vel_cap"]
    bass_register_ramp_semitones = int(expr["bass_register_ramp_semitones"])
    bass_phrase_spike_limit = expr["bass_phrase_spike_limit"]

    used_raw_perf_source = False
    trill_notes_recovered = 0
    if args.transkun_midi and Path(args.transkun_midi).is_file():
        src_perf = read_midi_performance_events(Path(args.transkun_midi))
        raw_vels_arr = np.asarray([v for _, _, _, v in src_perf], dtype=np.float64) if src_perf else np.array([])
        if len(src_perf) >= 3 and float(raw_vels_arr.std()) >= 2.0:
            confirmed_ghosts = load_confirmed_ghosts_from_audit(Path(args.pitch_audit) if args.pitch_audit else None)
            perf_notes, ghost_rm = build_performance_notes_from_raw_midi(
                src_perf,
                notes,
                tempo_map=tmap,
                confirmed_ghosts=confirmed_ghosts,
                max_bar=max_bar,
                rh_cap=rh_ceiling_vel,
                lh_cap=lh_ceiling_vel,
                high_register_start_midi=high_register_start_midi,
                high_register_vel_cap=high_register_vel_cap,
                high_register_ramp_semitones=high_register_ramp_semitones,
                bass_register_end_midi=bass_register_end_midi,
                bass_register_vel_cap=bass_register_vel_cap,
                bass_register_ramp_semitones=bass_register_ramp_semitones,
            )
            if perf_notes:
                trill_spans = load_trill_recoveries_from_audit(Path(args.pitch_audit) if args.pitch_audit else None)
                if trill_spans:
                    trill_notes_recovered = apply_trill_recoveries_to_notes(
                        perf_notes, trill_spans, tempo_map=tmap, max_bar=max_bar
                    )
                notes = perf_notes
                rh_all = [n for n in notes if n["staff"] == 1]
                lh_all = [n for n in notes if n["staff"] == 2]
                used_raw_perf_source = True
                print(
                    f"Stage 4 Direct Performance MIDI mode: {len(notes)} notes from {Path(args.transkun_midi).name} "
                    f"(0ms quantization drift, {ghost_rm} confirmed ghost(s) removed, "
                    f"{trill_notes_recovered} trill note(s) recovered)"
                )
        if not used_raw_perf_source and src_perf:
            src_vels = [(st, p, v) for st, _, p, v in src_perf]
            fused_cnt = fuse_transkun_velocities(notes, src_vels, alpha=0.92, lh_ceiling_vel=lh_ceiling_vel)
            if fused_cnt > 0:
                print(f"Stage 4 TransKun velocity fusion applied to {fused_cnt}/{len(notes)} notes (alpha=0.92, lh_ceiling={lh_ceiling_vel})")
            aligned_cnt = align_microtiming_to_transkun(notes, src_perf, blend=0.80, max_shift_sec=0.22)
            if aligned_cnt > 0:
                print(f"Stage 4 TransKun micro-timing & sustain restoration applied to {aligned_cnt}/{len(notes)} notes")

    if not used_raw_perf_source:
        voiced_cnt = calibrate_chord_voicing_from_audio(notes, mono_orig, sr_orig)
        if voiced_cnt > 0:
            print(f"Stage 4 acoustic chord-voicing attenuation applied to {voiced_cnt} inner/soft chord notes")

    # Round 1 static dynamics check
    rh_med = float(np.median([n["calc_vel"] for n in rh_all])) if rh_all else 0.0
    lh_med = float(np.median([n["calc_vel"] for n in lh_all])) if lh_all else 0.0
    lh_max = int(max(n["calc_vel"] for n in lh_all)) if lh_all else 0
    print(f"Stage 4 Round 1 Static Check: RH_med={rh_med:.1f}, LH_med={lh_med:.1f}, LH_max={lh_max}")

    rate = 48000
    _, t_end = tmap.bar_bounds_sec(max_bar)
    real_pedals: list[dict] = []
    if pedal_style != "dry_articulated" and args.transkun_midi and Path(args.transkun_midi).is_file():
        real_pedals = read_midi_pedal_events(Path(args.transkun_midi), rate=rate)

    # P1-10: only stretch LH notes to bar end for legato styles when synthetic pedaling is used
    if pedal_style in ("legato_harmonic", "romantic_rubato") and len(real_pedals) < 2:
        for m in range(0, max_bar + 1):
            _, b_end = tmap.bar_bounds_sec(m)
            m_lh = sorted([n for n in lh_all if n["measure"] == m], key=lambda x: x["st"])
            for i, n in enumerate(m_lh):
                nxt = [o["st"] for o in m_lh[i + 1 :] if o["pitch"] == n["pitch"]]
                n["et"] = max(n["et"], (nxt[0] - 0.020) if nxt else (b_end - 0.015))

    def _build_render_notes(src_notes: list[dict]) -> list[dict]:
        built, clusters = [], []
        for n in sorted(src_notes, key=lambda x: (x["st"], x["pitch"])):
            if not clusters or abs(n["st"] - clusters[-1][0]["st"]) > 0.025:
                clusters.append([n])
            else:
                clusters[-1].append(n)
        for cl in clusters:
            cl.sort(key=lambda x: x["pitch"])
            has_arp = len(cl) > 1 and any(x["arpeggiate"] for x in cl)
            all_human_timed = all(x.get("timing_aligned_transkun") for x in cl)
            step = 0.018 if has_arp else (0.0 if all_human_timed else 0.008)
            min_dur = 0.05 if all_human_timed else 0.14
            for idx, n in enumerate(cl):
                st = n["st"] + (idx * step if len(cl) > 1 else 0.0)
                dur = max(min_dur, n["et"] - st) * (1.0 if all_human_timed else (0.98 if n["staff"] == 1 else 1.0))
                built.append(
                    {
                        "sample": max(0, int(round(st * rate))),
                        "duration_samples": int(round(dur * rate)),
                        "note": n["pitch"],
                        "velocity": round(n.get("calc_vel", 64) / 127.0, 4),
                        "channel": 1,
                        "staff": n["staff"],
                    }
                )
        return built

    soft_pedal_events: list[dict] = []
    soft_pedal_spans: list[tuple[float, float]] = []
    if args.transkun_midi and Path(args.transkun_midi).is_file():
        soft_pedal_events = read_midi_soft_pedal_events(Path(args.transkun_midi), rate=rate)
        soft_pedal_spans = read_midi_soft_pedal_spans(Path(args.transkun_midi))
    orig_dur_sec = max(orig_sound_end, len(orig_d) / float(sr_orig), 1e-3)
    soft_pedal_events, soft_pedal_spans, soft_pedal_guard = sanitize_soft_pedal_events(
        soft_pedal_events,
        soft_pedal_spans,
        notes,
        orig_dur_sec=orig_dur_sec,
        rate=rate,
    )
    if soft_pedal_guard.get("dropped_spans", 0) > 0:
        reason = "global recording-EQ false positive" if soft_pedal_guard.get("global_suppressed") else "loud/micro-flicker spans"
        print(
            f"Stage 4 Soft Pedal Guard: filtered {soft_pedal_guard['dropped_spans']}/{soft_pedal_guard['raw_spans']} "
            f"CC67 span(s) ({reason}; soft_ratio {soft_pedal_guard['raw_soft_ratio']:.2f} -> {soft_pedal_guard['clean_soft_ratio']:.2f})"
        )
    soft_ratio = float(sum(max(0.0, b - a) for a, b in soft_pedal_spans) / orig_dur_sec)

    last_real_cc64_t = max((c["sample"] / float(rate) for c in real_pedals), default=0.0)
    pedal_release_t = max(t_end + 0.15, last_real_cc64_t, orig_sound_end - 0.5)
    render_total_samples = int(round((max(t_end, orig_sound_end) + 4.0) * rate))

    initial_pedal_backfilled_sec, initial_pedal_backfill_notes = 0.0, 0
    if len(real_pedals) >= 2 and pedal_style != "dry_articulated":
        initial_pedal_backfilled_sec, initial_pedal_backfill_notes = backfill_initial_sustain_pedal(
            notes,
            real_pedals,
            orig_d,
            sr_orig,
            orig_dur_sec=orig_dur_sec,
            rate=rate,
        )
        if initial_pedal_backfilled_sec > 0.0:
            print(
                f"Stage 4 Initial Pedal Backfill: shifted first CC64=127 earlier by "
                f"{initial_pedal_backfilled_sec:.3f}s (covering {initial_pedal_backfill_notes} intro note(s))"
            )
    repedal_ext, repedal_trim, repedal_dbl = 0, 0, 0
    if len(real_pedals) >= 2 and pedal_style != "dry_articulated":
        repedal_dbl = suppress_repedal_double_triggers(
            notes,
            real_pedals,
            rate=rate,
            catch_margin_sec=float(expr["repedal_catch_margin_sec"]),
        )
        if repedal_dbl:
            rh_all = [n for n in notes if n["staff"] == 1]
            lh_all = [n for n in notes if n["staff"] == 2]
        repedal_ext, repedal_trim = stabilize_repedal_sustain_catch(
            notes,
            real_pedals,
            rate=rate,
            min_clear_sec=float(expr["repedal_min_clear_sec"]),
            catch_margin_sec=float(expr["repedal_catch_margin_sec"]),
        )
    suspect_weak_notes = load_suspect_weak_notes_from_audit(Path(args.pitch_audit) if args.pitch_audit else None)
    anti_starve_bridged = 0
    audio_guided_legato_cnt = 0
    if pedal_style != "dry_articulated":
        anti_starve_bridged = bridge_short_strong_notes_across_pedal_gaps(
            notes,
            real_pedals,
            rate=rate,
            suspect_weak_notes=suspect_weak_notes,
        )
        if anti_starve_bridged:
            print(f"Stage 4 Anti-Starve Pedal-Gap Bridge: extended {anti_starve_bridged} short strong note(s)")
        audio_guided_legato_cnt = audio_guided_legato_bridge(
            notes,
            real_pedals,
            orig_d,
            sr_orig,
            rate=rate,
            suspect_weak_notes=suspect_weak_notes,
        )
        if audio_guided_legato_cnt:
            print(f"Stage 4 Audio-Guided Legato Bridge: connected {audio_guided_legato_cnt} resonant unpedaled note(s)")
    arp_clusters, arp_notes = 0, 0
    if expr["arpeggio_shaping_enabled"]:
        arp_clusters, arp_notes = shape_arpeggio_clusters(
            notes,
            rh_cap=rh_ceiling_vel,
            lh_cap=lh_ceiling_vel,
        )
        if arp_clusters:
            print(f"Stage 4 Arpeggio Micro-Expression: shaped {arp_clusters} rolled-chord cluster(s) ({arp_notes} notes)")
    render_notes = _build_render_notes(notes)
    if len(real_pedals) >= 2:
        controllers = real_pedals + [
            {"sample": max(0, int(round(pedal_release_t * rate))), "channel": 1, "controller": 64, "value": 0}
        ]
        repedal_tag = (
            f", re-pedal catch: trimmed {repedal_trim} gaps / extended {repedal_ext} starved notes / merged {repedal_dbl} double-triggers"
            if (repedal_ext or repedal_trim or repedal_dbl)
            else ""
        )
        print(
            f"Stage 4 Pedaling: using {len(real_pedals)} real CC64 events from {Path(args.transkun_midi).name} "
            f"(final release @ {pedal_release_t:.2f}s{repedal_tag})"
        )
    else:
        controllers = compute_dynamic_pedal_events(
            notes,
            tempo_map=tmap,
            max_bar=max_bar,
            rate=rate,
            pedal_style=pedal_style,
            beats_per_bar=args.beats_per_bar,
            beat_type=beat_type,
            release_t=pedal_release_t,
        )
    if soft_pedal_events:
        controllers = controllers + soft_pedal_events
        print(f"Stage 4 Soft Pedal: preserved {len(soft_pedal_events)} CC67 events (soft_ratio={soft_ratio:.2f})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mid_out = out_dir / f"{args.song_name}_Full_Calibrated_Salamander.mid"
    export_midi(render_notes, controllers, rate, args.bpm, args.beats_per_bar, beat_type, args.key_fifths, mid_out, tempo_map=tmap)

    effective_lh_cap = lh_ceiling_vel
    adj_cnt = 0
    phrase_swell_adj = 0
    phrase_expr_adj = 0
    top_voice_floor_adj = 0
    med_err_db = 0.0
    with tempfile.TemporaryDirectory() as tmpd:
        raw_wav = Path(tmpd) / "raw_pass1.wav"
        render_with_sfizz_or_native(plugin_root, cfg, render_notes, controllers, mid_out, raw_wav, rate, render_total_samples)
        sig_2d, sr = sf.read(str(raw_wav), dtype="float64", always_2d=True)
        adj_cnt, med_err_db = closed_loop_velocity_calibration(
            notes,
            orig_d,
            sr_orig,
            sig_2d,
            sr,
            rh_cap=rh_ceiling_vel,
            lh_cap=effective_lh_cap,
            high_register_start_midi=high_register_start_midi,
            high_register_vel_cap=high_register_vel_cap,
            high_register_max_rise_vel=high_register_max_rise_vel,
            high_phrase_spike_limit=high_phrase_spike_limit,
            high_register_ramp_semitones=high_register_ramp_semitones,
            melody_phrase_spike_start_midi=melody_phrase_spike_start_midi,
            melody_phrase_spike_limit=melody_phrase_spike_limit,
            bass_register_end_midi=bass_register_end_midi,
            bass_register_vel_cap=bass_register_vel_cap,
            bass_register_ramp_semitones=bass_register_ramp_semitones,
            bass_phrase_spike_limit=bass_phrase_spike_limit,
        )
        phrase_swell_adj = preserve_phrase_dynamic_swell(
            notes,
            orig_d,
            sr_orig,
            sig_2d,
            sr,
            rh_cap=rh_ceiling_vel,
            lh_cap=effective_lh_cap,
            high_register_start_midi=high_register_start_midi,
            high_register_vel_cap=high_register_vel_cap,
            high_register_ramp_semitones=high_register_ramp_semitones,
            bass_register_end_midi=bass_register_end_midi,
            bass_register_vel_cap=bass_register_vel_cap,
            bass_register_ramp_semitones=bass_register_ramp_semitones,
        )
        phrase_expr_adj = phrase_swell_adj + apply_phrase_expression_and_contrast(
            notes,
            dynamic_gamma=float(expr["dynamic_gamma"]),
            phrase_arch_strength=float(expr["phrase_arch_strength"]),
            touch_softness=float(expr["touch_softness"]),
            rh_cap=rh_ceiling_vel,
            lh_cap=effective_lh_cap,
            high_register_start_midi=high_register_start_midi,
            high_register_vel_cap=high_register_vel_cap,
            high_register_ramp_semitones=high_register_ramp_semitones,
            bass_register_end_midi=bass_register_end_midi,
            bass_register_vel_cap=bass_register_vel_cap,
            bass_register_ramp_semitones=bass_register_ramp_semitones,
        )
        top_voice_floor_adj = enforce_top_voice_voicing_floor(
            notes,
            rh_cap=rh_ceiling_vel,
            lh_cap=effective_lh_cap,
            high_register_start_midi=high_register_start_midi,
            high_register_vel_cap=high_register_vel_cap,
            high_register_ramp_semitones=high_register_ramp_semitones,
            suspect_weak_notes=suspect_weak_notes,
        )
        if adj_cnt > 0 or phrase_expr_adj > 0 or top_voice_floor_adj > 0:
            hi_tag = (
                f"/RH_hi={high_register_vel_cap}@MIDI>={high_register_start_midi}"
                if (high_register_start_midi is not None and high_register_vel_cap is not None)
                else ""
            )
            lo_tag = (
                f"/LH_lo={bass_register_vel_cap}@MIDI<={bass_register_end_midi}"
                if (bass_register_end_midi is not None and bass_register_vel_cap is not None)
                else ""
            )
            print(
                f"Stage 4 Closed-Loop Stereo Acoustic Calibration: adjusted {adj_cnt}/{len(notes)} notes "
                f"(Pass-1 median |err|={med_err_db:.2f} dB, phrase_expr={phrase_expr_adj}, "
                f"caps RH={rh_ceiling_vel}{hi_tag}/LH={effective_lh_cap}{lo_tag}); rendering Pass 2..."
            )
            render_notes = _build_render_notes(notes)
            export_midi(render_notes, controllers, rate, args.bpm, args.beats_per_bar, beat_type, args.key_fifths, mid_out, tempo_map=tmap)
            raw_wav_p2 = Path(tmpd) / "raw_pass2.wav"
            render_with_sfizz_or_native(plugin_root, cfg, render_notes, controllers, mid_out, raw_wav_p2, rate, render_total_samples)
            sig_2d, sr = sf.read(str(raw_wav_p2), dtype="float64", always_2d=True)

    # Adaptive 1/3-octave match EQ (before reverb so hall tail matches original tonal warmth)
    eq_strength = float(args.eq_strength)
    if soft_ratio >= 0.3 and abs(eq_strength - 0.7) < 1e-6:
        eq_strength = 0.85
    eq_bands_hz: list[float] = []
    eq_gains_db_list: list[float] = []
    b_o, spec_o = long_term_spectrum_db(orig_d, sr_orig)
    sig_eq = sig_2d
    if args.match_eq == "on":
        b_r, spec_r = long_term_spectrum_db(sig_2d, sr)
        n_common = min(len(b_o), len(b_r))
        eq_bands = b_o[:n_common]
        eq_gains = design_match_eq(spec_o[:n_common], spec_r[:n_common], band_freqs=eq_bands, strength=eq_strength)
        sig_eq = apply_eq_fft(sig_2d, sr, eq_bands, eq_gains)
        eq_bands_hz = [round(float(f), 2) for f in eq_bands]
        eq_gains_db_list = [round(float(g), 3) for g in eq_gains]
        print(
            f"Stage 4 Adaptive Match EQ: strength={eq_strength:.2f} (soft_ratio={soft_ratio:.2f}), "
            f"gain range [{min(eq_gains_db_list):.1f}, {max(eq_gains_db_list):+.1f}] dB"
        )

    # Decoupled RT60 (clean pedal-release windows -> ending orig-vs-dry diff) & closed-loop C50 wet_mix
    cc64_only = [c for c in controllers if int(c.get("controller", 0)) == 64]
    cc64_down_ratio = compute_cc64_down_ratio(cc64_only, orig_sound_end, rate=rate)
    wet_hp_hz = 200.0
    wet_lp_hz = float(np.clip(spectral_rolloff_hz(b_o, spec_o, pct=0.95), 1500.0, 4000.0))

    last_note_on = max((float(n["st"]) for n in notes), default=0.0)
    clean_windows = find_clean_release_windows(notes, cc64_only, min_gap=0.5, rate=rate)
    n_release_windows = len(clean_windows)
    rt60_win = estimate_room_rt60(orig_d, sig_eq, sr, clean_windows, band=(300.0, 2000.0), sr_orig=sr_orig)

    decay_rate_orig_db_s: float | None = None
    rt60_est: float | None = None
    if rt60_win is not None:
        rt60_est = float(rt60_win)
        rt60_used = float(np.clip(rt60_est, 1.2, 3.5))
        rt60_source = "release_windows"
        dec_o_end = estimate_decay_rate(orig_d, sr_orig, last_note_on + 0.2, orig_sound_end, band=(400.0, 1500.0))
        if dec_o_end is not None:
            decay_rate_orig_db_s = float(dec_o_end[0])
    else:
        rt60_used, rt60_source, rt60_est, decay_rate_orig_db_s = estimate_rt60_ending_diff(
            orig_d, sig_eq, sr_orig, sr, last_note_on + 0.2, orig_sound_end, band=(400.0, 1500.0)
        )

    min_reverb_samples = int(round((orig_sound_end + 1.5 + rt60_used) * sr))
    if len(sig_eq) < min_reverb_samples:
        sig_eq = np.pad(sig_eq, ((0, min_reverb_samples - len(sig_eq)), (0, 0)), mode="constant")
    wet_sig = compute_natural_hall_wet(sig_eq, sr, rt60_sec=rt60_used, wet_hp_hz=wet_hp_hz, wet_lp_hz=wet_lp_hz)

    c50_onsets = select_c50_onsets(notes, cc64_only, sig_eq, sr, n_max=30, rate=rate)
    n_c50_onsets = len(c50_onsets)
    c50_orig_db = c50_db(orig_d, sr_orig, c50_onsets) if c50_onsets else 0.0
    reverb_wet, c50_dry_db, c50_render_db = search_optimal_wet_mix(
        sig_eq,
        wet_sig,
        sr,
        c50_onsets,
        c50_orig_db,
        cc64_down_ratio=cc64_down_ratio,
        pedal_style=pedal_style,
    )
    if abs(float(expr["reverb_wet_scale"]) - 1.0) >= 1e-4:
        reverb_wet = float(np.clip(reverb_wet * float(expr["reverb_wet_scale"]), 0.0, 0.55))
    print(
        f"Stage 4 Decoupled Reverb: rt60={rt60_used:.2f}s ({rt60_source}, win={n_release_windows}), "
        f"wet={reverb_wet:.2f} (C50 orig={c50_orig_db:.2f} dry={c50_dry_db:.2f} rend={c50_render_db:.2f} dB, "
        f"n_onsets={n_c50_onsets}, cc64_down={cc64_down_ratio:.2f}, wet_lp={wet_lp_hz:.0f}Hz)"
    )
    dry_gain = float(np.sqrt(max(0.0, 1.0 - reverb_wet * reverb_wet)))
    final_sig = dry_gain * sig_eq + reverb_wet * wet_sig

    # Stereo LUFS alignment + lookahead peak limiter (up to 2 rounds, no whole-track peak crush)
    dar = min(len(final_sig), max(1, int(round(orig_sound_end * sr))))
    limiter_max_gr_db = 0.0
    limiter_active_pct = 0.0
    limiter_top_events: list[dict] = []
    lufs_render = integrated_lufs(final_sig[:dar], sr)
    for _ in range(2):
        if lufs_render > -69.0:
            gain_db = target_lufs - lufs_render
            final_sig = final_sig * (10.0 ** (gain_db / 20.0))
        final_sig, gr_db, act_pct, top_evs = apply_peak_limiter(
            final_sig, sr, ceiling_db=-1.0, attack_ms=5.0, release_ms=80.0, return_details=True
        )
        limiter_max_gr_db = max(limiter_max_gr_db, float(gr_db))
        limiter_active_pct = float(act_pct)
        limiter_top_events = top_evs
        lufs_render = integrated_lufs(final_sig[:dar], sr)
        if abs(lufs_render - target_lufs) <= 0.3:
            break

    # Measure natural tail decay BEFORE applying the final 1.0s fade-out
    target_end_samples = int(round((orig_sound_end + 1.5) * sr))
    if len(final_sig) > target_end_samples:
        final_sig = final_sig[:target_end_samples].copy()
    pre_fade_sound_end = detect_sound_end(final_sig, sr, floor_db=-60.0)
    decay_rend = estimate_decay_rate(
        final_sig, sr, last_note_on + 0.2, min(pre_fade_sound_end, orig_sound_end + 0.5), band=(400.0, 1500.0)
    )
    decay_rate_render_db_s = float(decay_rend[0]) if decay_rend is not None else None

    # Apply 1.0s fade-out at the end (orig_sound_end + 0.5s .. + 1.5s)
    fade_len = min(len(final_sig), int(round(1.0 * sr)))
    if fade_len > 1:
        final_sig[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)[:, None]

    peak_dbfs = float(20.0 * np.log10(max(float(np.max(np.abs(final_sig))), 1e-12))) if len(final_sig) else -120.0
    sound_end_render = detect_sound_end(final_sig, sr, floor_db=-60.0)

    # Post-mastering spectral & dynamics acceptance metrics on final deliverable
    b_fin, spec_fin = long_term_spectrum_db(final_sig[:dar], sr)
    n_c_fin = min(len(b_o), len(b_fin))
    bf_fin = b_o[:n_c_fin]
    mid_m = (bf_fin >= 200.0) & (bf_fin <= 1000.0)
    spec_diff_fin = (spec_fin[:n_c_fin] - spec_o[:n_c_fin])
    if np.any(mid_m):
        spec_diff_fin = spec_diff_fin - float(np.mean(spec_diff_fin[mid_m]))
    i4k = int(np.argmin(np.abs(bf_fin - 4000.0)))
    i8k = int(np.argmin(np.abs(bf_fin - 8000.0)))
    ltas_diff_4k_db = float(spec_diff_fin[i4k])
    ltas_diff_8k_db = float(spec_diff_fin[i8k])
    centroid_orig_hz = spectral_centroid_hz(orig_d, sr_orig)
    centroid_render_hz = spectral_centroid_hz(final_sig[:dar], sr)
    bar_rms_corr = bar_rms_correlation(orig_d, sr_orig, final_sig, sr, tmap, max_bar)
    if c50_onsets:
        c50_render_db = c50_db(final_sig, sr, c50_onsets)

    full_wav = out_dir / f"{args.song_name}_Full_Calibrated_Salamander.wav"
    full_mp3 = out_dir / f"{args.song_name}_Full_Calibrated_Salamander.mp3"
    prev_wav = out_dir / f"{args.song_name}_Bars0_20_Preview_Salamander.wav"
    sf.write(str(full_wav), final_sig, sr, subtype="PCM_24")
    mp3_out = export_mp3_from_wav(full_wav, full_mp3)

    _, b20_t_end = tmap.bar_bounds_sec(min(20, max_bar))
    b20_end = int((b20_t_end + 2.5) * sr)
    pv = final_sig[: min(len(final_sig), b20_end)].copy()
    fl = min(len(pv), int(1.5 * sr))
    if fl > 1:
        pv[-fl:] *= np.linspace(1.0, 0.0, fl)[:, None]
    sf.write(str(prev_wav), pv, sr, subtype="PCM_24")

    # Write Stage 4 render diagnostics report JSON
    rh_vels = [int(n.get("calc_vel", 64)) for n in notes if int(n.get("staff", 1)) == 1]
    lh_vels = [int(n.get("calc_vel", 64)) for n in notes if int(n.get("staff", 1)) == 2]
    c5_vels = [int(n.get("calc_vel", 64)) for n in notes if int(n["pitch"]) == 72]
    bass_vels = [int(n.get("calc_vel", 64)) for n in notes if int(n.get("staff", 1)) == 2 and int(n["pitch"]) <= (bass_register_end_midi or 52)]
    report = {
        "vel_max_rh": max(rh_vels) if rh_vels else 0,
        "vel_max_lh": max(lh_vels) if lh_vels else 0,
        "bass_vel_max": max(bass_vels) if bass_vels else None,
        "n_vel_ge_110": sum(1 for n in notes if int(n.get("calc_vel", 64)) >= 110),
        "c5_vel_median": float(np.median(c5_vels)) if c5_vels else None,
        "c5_vel_max": max(c5_vels) if c5_vels else None,
        "expressiveness_controls": expr["knobs"],
        "trill_notes_recovered": int(trill_notes_recovered),
        "initial_pedal_backfilled_sec": round(float(initial_pedal_backfilled_sec), 4),
        "initial_pedal_backfill_notes": int(initial_pedal_backfill_notes),
        "repedal_double_triggers_merged": int(repedal_dbl),
        "anti_starve_bridged": int(anti_starve_bridged),
        "audio_guided_legato_bridged": int(audio_guided_legato_cnt),
        "top_voice_floor_adjusted": int(top_voice_floor_adj),
        "arpeggio_clusters_shaped": int(arp_clusters),
        "arpeggio_notes_shaped": int(arp_notes),
        "phrase_swell_adjusted": int(phrase_swell_adj),
        "phrase_expr_adjusted": int(phrase_expr_adj),
        "closed_loop_adjusted": int(adj_cnt),
        "closed_loop_med_err_db": round(float(med_err_db), 3),
        "lufs_orig": round(float(lufs_orig), 3),
        "lufs_render": round(float(lufs_render), 3),
        "peak_dbfs": round(float(peak_dbfs), 3),
        "limiter_max_gr_db": round(float(limiter_max_gr_db), 3),
        "limiter_active_pct": round(float(limiter_active_pct), 4),
        "limiter_top_events": limiter_top_events,
        "sound_end_orig": round(float(orig_sound_end), 3),
        "sound_end_render": round(float(sound_end_render), 3),
        "pedal_release_t": round(float(pedal_release_t), 3),
        "eq_bands_hz": eq_bands_hz,
        "eq_gains_db": eq_gains_db_list,
        "soft_ratio": round(float(soft_ratio), 4),
        "soft_pedal_guard": soft_pedal_guard,
        "eq_strength": round(float(eq_strength), 3),
        "rt60_est": round(float(rt60_est), 3) if rt60_est is not None else None,
        "rt60_used": round(float(rt60_used), 3),
        "rt60_source": rt60_source,
        "n_release_windows": int(n_release_windows),
        "reverb_wet": round(float(reverb_wet), 4),
        "wet_hp_hz": round(float(wet_hp_hz), 1),
        "wet_lp_hz": round(float(wet_lp_hz), 1),
        "c50_orig_db": round(float(c50_orig_db), 3),
        "c50_dry_db": round(float(c50_dry_db), 3),
        "c50_render_db": round(float(c50_render_db), 3),
        "n_c50_onsets": int(n_c50_onsets),
        "cc64_down_ratio": round(float(cc64_down_ratio), 4),
        "decay_rate_orig_db_s": round(float(decay_rate_orig_db_s), 3) if decay_rate_orig_db_s is not None else None,
        "decay_rate_render_db_s": round(float(decay_rate_render_db_s), 3) if decay_rate_render_db_s is not None else None,
        "ltas_diff_4k_db": round(float(ltas_diff_4k_db), 3),
        "ltas_diff_8k_db": round(float(ltas_diff_8k_db), 3),
        "centroid_orig_hz": round(float(centroid_orig_hz), 1),
        "centroid_render_hz": round(float(centroid_render_hz), 1),
        "bar_rms_corr": round(float(bar_rms_corr), 4),
    }
    report_path = out_dir / f"{args.song_name}_stage4_render_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    mp3_note = f", {mp3_out.name}" if mp3_out else ""
    print(f"Stage 4 Render Complete: {full_wav.name}{mp3_note}, {prev_wav.name}, {mid_out.name}, {report_path.name}")


if __name__ == "__main__":
    main()
