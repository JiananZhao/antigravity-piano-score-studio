"""Stage 1: Beat tracking (beat_this), circular BPM & phase-drift calibration,
meter & first-downbeat locking, coarsest quantization grid selection,
and baseline MIDI + MusicXML transcription via MuScriptor.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0_audio_triage import detect_first_note_sec
from tempo_map import TempoMap, _tempo_map_from_bar_map, build_bar_map
from transcription_engines import (
    extract_pedal_spans_from_cc64,
    quantize_performance_midi,
    read_midi_cc64_events_sec,
    read_midi_note_events_sec,
    resolve_transcription_engine,
    run_transkun_transcribe,
)


def find_plugin_root() -> Path:
    # scripts/ -> piano-score-studio/ -> skills/ -> plugin root
    return Path(__file__).resolve().parents[3]


def load_config(plugin_root: Path, cfg_arg: str | None) -> dict:
    p = Path(cfg_arg) if cfg_arg else (plugin_root / "config.json")
    if not p.is_file():
        p = plugin_root / "config.example.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def apply_cache_env(plugin_root: Path, cfg: dict) -> None:
    """Configure HF_HOME and TORCH_HOME from config.json before importing ML libraries."""
    for cfg_key, env_key in (("hf_home", "HF_HOME"), ("torch_home", "TORCH_HOME")):
        val = cfg.get(cfg_key)
        if val and env_key not in os.environ:
            p = Path(val)
            if not p.is_absolute():
                p = plugin_root / p
            p.mkdir(parents=True, exist_ok=True)
            os.environ[env_key] = str(p)


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def find_musescore(explicit: str | None, cfg: dict) -> str | None:
    for cand in (explicit, cfg.get("musescore_exe"), os.environ.get("MUSCRIPTOR_MUSESCORE")):
        if cand and Path(cand).is_file():
            return str(Path(cand))
    for name in ("mscore", "musescore", "MuseScore4", "musescore4", "mscore4"):
        hit = shutil.which(name)
        if hit:
            return hit
    for p in (
        Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"),
        Path(r"C:\Program Files (x86)\MuseScore 4\bin\MuseScore4.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "MuseScore 4" / "bin" / "MuseScore4.exe",
        Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore"),
        Path("/usr/bin/mscore"),
        Path("/usr/bin/musescore"),
    ):
        if p.is_file():
            return str(p)
    return None


def resolve_muscriptor_weights(plugin_root: Path, cfg: dict, explicit: str | None) -> str | None:
    if explicit:
        p = Path(explicit)
        if p.is_dir() and (p / "model.safetensors").is_file():
            return str(p / "model.safetensors")
        return explicit
    rel = cfg.get("muscriptor_model_dir") or "models/medium"
    model_dir = Path(rel) if Path(rel).is_absolute() else (plugin_root / rel)
    safetensors = model_dir / "model.safetensors"
    if safetensors.is_file():
        return str(safetensors)
    return None


def load_audio_mono(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load audio as float64 mono; fall back to beat_this.inference.load_audio for exotic containers."""
    try:
        data, sr = sf.read(str(audio_path), dtype="float64", always_2d=True)
        return data.mean(axis=1), int(sr)
    except Exception:
        from beat_this.inference import load_audio

        sig, sr = load_audio(str(audio_path), dtype="float64")
        if sig.ndim > 1:
            sig = sig.mean(axis=-1)
        return np.asarray(sig, dtype=np.float64), int(sr)


def extract_onset_features(mono: np.ndarray, sr: int) -> dict[str, np.ndarray | float]:
    """Compute 10 ms spectral onset flux (full + bass + chroma change) and first active note time."""
    hop_10ms = max(1, int(round(sr * 0.01)))
    first_note_sec = detect_first_note_sec(mono, sr)

    n_fft = 2048
    nf = (len(mono) - n_fft) // hop_10ms + 1
    if nf < 4:
        empty = np.zeros(1, dtype=np.float64)
        return {
            "times": empty,
            "full_flux": empty,
            "bass_flux": empty,
            "chroma_flux": empty,
            "first_note_sec": first_note_sec,
        }

    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    full_mask = (freqs >= 80.0) & (freqs <= 5120.0)
    bass_mask = (freqs >= 45.0) & (freqs <= 260.0)
    chroma_mask = (freqs >= 65.0) & (freqs <= 2093.0)
    chroma_bins = np.round(12.0 * np.log2(np.maximum(freqs[chroma_mask], 1e-6) / 440.0) + 69.0).astype(int) % 12

    full_flux = np.zeros(nf - 1, dtype=np.float64)
    bass_flux = np.zeros(nf - 1, dtype=np.float64)
    chroma_flux = np.zeros(nf - 1, dtype=np.float64)

    prev_full: np.ndarray | None = None
    prev_bass: np.ndarray | None = None
    prev_chroma: np.ndarray | None = None

    chunk_frames = 2048
    for f0 in range(0, nf, chunk_frames):
        f1 = min(nf, f0 + chunk_frames)
        idx = np.arange(n_fft)[None, :] + np.arange(f0, f1)[:, None] * hop_10ms
        frames = mono[idx].astype(np.float32) * win[None, :]
        mag = np.abs(np.fft.rfft(frames, axis=1))

        log_full = np.log1p(1000.0 * mag[:, full_mask])
        log_bass = np.log1p(1000.0 * mag[:, bass_mask])

        c_mag = mag[:, chroma_mask] ** 2
        chroma = np.zeros((f1 - f0, 12), dtype=np.float64)
        for pc in range(12):
            pc_cols = chroma_bins == pc
            if np.any(pc_cols):
                chroma[:, pc] = np.sum(c_mag[:, pc_cols], axis=1)
        chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-12

        if prev_full is not None:
            full_flux[f0 - 1] = float(np.mean(np.maximum(0.0, log_full[0] - prev_full)))
            bass_flux[f0 - 1] = float(np.mean(np.maximum(0.0, log_bass[0] - prev_bass)))
            chroma_flux[f0 - 1] = float(1.0 - np.dot(chroma[0], prev_chroma))
        if len(log_full) > 1:
            full_flux[f0 : f1 - 1] = np.mean(np.maximum(0.0, np.diff(log_full, axis=0)), axis=1)
            bass_flux[f0 : f1 - 1] = np.mean(np.maximum(0.0, np.diff(log_bass, axis=0)), axis=1)
            chroma_flux[f0 : f1 - 1] = 1.0 - np.sum(chroma[1:] * chroma[:-1], axis=1)

        prev_full = log_full[-1]
        prev_bass = log_bass[-1]
        prev_chroma = chroma[-1]

    times = (np.arange(1, nf) * hop_10ms + 0.5 * n_fft) / float(sr)
    return {
        "times": times,
        "full_flux": full_flux,
        "bass_flux": bass_flux,
        "chroma_flux": np.maximum(0.0, chroma_flux),
        "first_note_sec": round(first_note_sec, 3),
    }


def synthesize_onset_features_from_midi(
    raw_midi_path: Path,
    duration_sec: float,
    hop_sec: float = 0.01,
) -> dict[str, np.ndarray | float]:
    """PR-E4: Derive realistic 10 ms full/bass/chroma onset flux directly from performance MIDI notes.

    Used when running the unified production pipeline on raw performance MIDI without original audio,
    so meter/downbeat calibration and phase-shift detection operate on real musical onsets rather than
    a flat dummy curve.
    """
    notes = read_midi_note_events_sec(Path(raw_midi_path), pad_sec=0.0)
    n_frames = max(4, int(math.ceil(max(1.0, float(duration_sec)) / float(hop_sec))))
    times = np.arange(n_frames, dtype=np.float64) * float(hop_sec)
    full_flux = np.full(n_frames, 1e-4, dtype=np.float64)
    bass_flux = np.full(n_frames, 1e-4, dtype=np.float64)
    chroma = np.full((n_frames, 12), 1e-6, dtype=np.float64)

    sigma_f = 1.5  # 15 ms Gaussian onset kernel
    offsets = np.arange(-3, 4)
    kernel = np.exp(-0.5 * (offsets / sigma_f) ** 2)

    for n in notes:
        t0 = float(n["start_sec"])
        t1 = float(n["end_sec"])
        p = int(n["pitch"])
        vel_w = max(0.15, float(n.get("velocity", 72)) / 127.0)
        idx = int(round(t0 / float(hop_sec)))
        for off, kw in zip(offsets, kernel):
            j = idx + int(off)
            if 0 <= j < n_frames:
                full_flux[j] += vel_w * kw
                if p <= 60:
                    bw = vel_w * (1.5 if p <= 52 else 0.7)
                    bass_flux[j] += bw * kw
        i0 = max(0, idx)
        i1 = min(n_frames, max(i0 + 1, int(round(t1 / float(hop_sec)))))
        chroma[i0:i1, p % 12] += vel_w

    norms = np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-12
    chroma_n = chroma / norms
    chroma_flux = np.zeros(n_frames, dtype=np.float64)
    chroma_flux[1:] = np.maximum(0.0, 1.0 - np.sum(chroma_n[1:] * chroma_n[:-1], axis=1))
    first_note_s = float(min(n["start_sec"] for n in notes)) if notes else 0.0
    return {
        "times": times,
        "full_flux": full_flux,
        "bass_flux": bass_flux,
        "chroma_flux": chroma_flux,
        "first_note_sec": round(first_note_s, 3),
    }


def clean_beat_sequence(
    beats: np.ndarray,
    lo_ratio: float = 0.7,
    hi_ratio: float = 1.3,
    times: np.ndarray | None = None,
    full_flux: np.ndarray | None = None,
    return_details: bool = False,
) -> tuple[np.ndarray, list]:
    """Repair inserted (< lo_ratio * med) and missed (> hi_ratio * med) beat intervals.

    When onset flux (`times`, `full_flux`) is provided, short intervals never overwrite a real
    musical onset with a midpoint average: genuine extra beats drop the weaker-flux candidate,
    while shifted beats inside a 2-beat pause re-center only the weaker beat so the real onset
    and beat count are preserved.
    """
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 3:
        return beats.copy(), []
    diffs = np.diff(beats)
    pos_diffs = diffs[diffs > 1e-4]
    if len(pos_diffs) == 0:
        return beats.copy(), []
    period = float(np.median(pos_diffs))
    if period <= 0.0:
        return beats.copy(), []

    def _flux_at(t_sec: float) -> float:
        if times is None or full_flux is None or len(times) == 0:
            return 0.0
        i0 = int(np.searchsorted(times, t_sec - 0.05, side="left"))
        i1 = int(np.searchsorted(times, t_sec + 0.05, side="right"))
        return float(np.max(full_flux[i0:i1])) if i1 > i0 else 0.0

    kept = [float(beats[0])]
    rep_meta: list[dict] = []
    i = 1
    while i < len(beats):
        b = float(beats[i])
        dt = b - kept[-1]
        if dt < lo_ratio * period:
            prev_prev = kept[-2] if len(kept) >= 2 else None
            nxt = float(beats[i + 1]) if (i + 1) < len(beats) else None
            span_drop_prev = (b - prev_prev) if prev_prev is not None else 1e9
            span_drop_b = (nxt - kept[-1]) if nxt is not None else 1e9
            f_prev = _flux_at(kept[-1])
            f_b = _flux_at(b)

            if min(span_drop_prev, span_drop_b) <= 1.45 * period:
                # Genuine spurious extra beat: keep the stronger onset (never drop a real attack)
                if f_b > f_prev * 1.15 or (abs(f_b - f_prev) <= 1e-9 and span_drop_prev < span_drop_b):
                    kept[-1] = b
                rep_meta.append({"idx": len(kept) - 1, "kind": "dropped", "time_sec": round(kept[-1], 4)})
            else:
                # Shifted beat inside a 2-beat pause (both spans > 1.45x): preserve the real onset
                # and re-center only the weaker beat between its neighbors.
                if prev_prev is not None and f_b >= f_prev:
                    kept[-1] = 0.5 * (prev_prev + b)
                    kept.append(b)
                    rep_meta.append({"idx": len(kept) - 2, "kind": "recentered", "time_sec": round(kept[-2], 4)})
                elif nxt is not None:
                    kept.append(0.5 * (kept[-1] + nxt))
                    rep_meta.append({"idx": len(kept) - 1, "kind": "recentered", "time_sec": round(kept[-1], 4)})
                else:
                    kept.append(b)
                    rep_meta.append({"idx": len(kept) - 1, "kind": "recentered", "time_sec": round(kept[-1], 4)})
            i += 1
            continue
        if dt > hi_ratio * period:
            if dt >= 1.55 * period:
                steps = max(2, int(round(dt / period)))
                base = kept[-1]
                for k in range(1, steps):
                    t_ins = base + dt * (k / steps)
                    rep_meta.append({"idx": len(kept), "kind": "inserted", "time_sec": round(t_ins, 4)})
                    kept.append(t_ins)
            else:
                rep_meta.append({"idx": len(kept), "kind": "long_gap", "time_sec": round(b, 4)})
        kept.append(b)
        i += 1

    arr = np.asarray(kept, dtype=np.float64)
    if return_details:
        return arr, rep_meta
    return arr, sorted({int(r["idx"]) for r in rep_meta})


def regularize_beats(beats: np.ndarray) -> np.ndarray:
    """Fill missed beats and drop extra double-triggered beats relative to median beat spacing."""
    cleaned, _ = clean_beat_sequence(beats)
    return cleaned


def run_beat_this(mono: np.ndarray, sr: int, device: str, checkpoint: str = "final0") -> dict:
    """Run CPJKU/beat_this inference and summarize regularized beats & downbeats."""
    from beat_this.inference import Audio2Beats

    tracker = Audio2Beats(checkpoint_path=checkpoint, device=device, dbn=False)
    raw_beats, raw_downbeats = tracker(mono.astype(np.float32), sr)
    beats = regularize_beats(np.asarray(raw_beats, dtype=np.float64))
    downbeats = np.asarray(raw_downbeats, dtype=np.float64)

    if len(beats) >= 2:
        idx = np.arange(len(beats), dtype=np.float64)
        slope, intercept = np.polyfit(idx, beats, 1)
        fit_bpm = float(60.0 / max(slope, 1e-6))
        residual_ms = float(np.std(beats - (slope * idx + intercept)) * 1000.0)
    else:
        fit_bpm, residual_ms = 120.0, 999.0

    # Infer raw beat_this beats-per-bar from beat-index gaps between consecutive downbeats
    bt_bpb = None
    if len(downbeats) >= 3 and len(beats) >= 4:
        db_idx = np.abs(downbeats[:, None] - beats[None, :]).argmin(axis=1)
        counts = np.diff(db_idx)
        counts = counts[(counts >= 2) & (counts <= 12)]
        if len(counts):
            vals, freqs = np.unique(counts, return_counts=True)
            best_i = int(np.argmax(freqs))
            if freqs[best_i] / len(counts) >= 0.5:
                bt_bpb = int(vals[best_i])

    return {
        "raw_beat_count": int(len(raw_beats)),
        "regularized_beat_count": int(len(beats)),
        "downbeat_count": int(len(downbeats)),
        "beats": beats,
        "downbeats": downbeats,
        "beat_this_bpm": round(fit_bpm, 3),
        "beat_residual_ms": round(residual_ms, 2),
        "beat_this_bpb": bt_bpb,
    }


def _onset_weights(flux: np.ndarray) -> np.ndarray:
    thr = float(np.median(flux) + 1.5 * np.std(flux))
    return np.where(flux > thr, flux - thr, 0.0)


def eval_circular_bpm(
    times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
    ref_time: float,
    dur_s: float,
) -> tuple[float, float, float]:
    """Return (circular_R, max_20s_drift_ms, phase_shift_sec) matching eval_gate_runner.py."""
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return 0.0, 999.0, 0.0
    beat_s = 60.0 / bpm
    phi = 2.0 * np.pi * ((times - ref_time) / beat_s)
    z_all = np.sum(weights * np.exp(1j * phi)) / w_sum
    r_val = float(np.abs(z_all))
    global_ang = float(np.angle(z_all))
    phase_shift_sec = (global_ang / (2.0 * np.pi)) * beat_s

    drifts: list[float] = []
    for t0 in range(0, max(20, int(dur_s)), 20):
        m_win = (times >= t0) & (times < t0 + 20.0)
        w_win = float(np.sum(weights[m_win]))
        if w_win > 0.02 * w_sum:
            z_w = np.sum(weights[m_win] * np.exp(1j * phi[m_win])) / w_win
            ang_diff = float(np.angle(z_w * np.exp(-1j * global_ang)))
            drifts.append(abs(ang_diff) / (2.0 * np.pi) * beat_s * 1000.0)
    max_drift_ms = float(max(drifts)) if drifts else 0.0
    return r_val, max_drift_ms, phase_shift_sec


def calibrate_bpm_and_mode(
    times: np.ndarray,
    full_flux: np.ndarray,
    dur_s: float,
    bt_info: dict,
    bpm_override: float | None,
    mode_arg: str,
) -> dict:
    """Sweep circular resultant |R| around beat_this BPM and inspect 20 s segment phase drift."""
    weights = _onset_weights(full_flux)
    ref_t = float(bt_info["downbeats"][0]) if len(bt_info["downbeats"]) else (float(bt_info["beats"][0]) if len(bt_info["beats"]) else 0.0)

    if bpm_override is not None:
        best_bpm = float(bpm_override)
        r_val, max_drift_ms, phase_shift = eval_circular_bpm(times, weights, best_bpm, ref_t, dur_s)
        cand_summary = [{"bpm": round(best_bpm, 3), "circular_R": round(r_val, 3), "max_drift_ms": round(max_drift_ms, 1), "source": "override"}]
    else:
        b0 = float(bt_info["beat_this_bpm"])
        # Prioritize beat_this base tempo; check half/double only when base is outside comfortable piano range
        anchors = [(b0, 1.0)]
        for mult, prior in ((0.5, 0.92), (2.0, 0.92), (1.5, 0.88), (2.0 / 3.0, 0.88)):
            cand = b0 * mult
            if 42.0 <= cand <= 210.0:
                anchors.append((cand, prior))

        best_score = -1.0
        best_bpm = b0
        cand_summary = []
        for anchor, prior in anchors:
            lo, hi = max(35.0, anchor * 0.96), min(240.0, anchor * 1.04)
            coarse = np.arange(lo, hi + 1e-6, 0.1)
            local_best_r, local_best_b = -1.0, anchor
            for b in coarse:
                r, _, _ = eval_circular_bpm(times, weights, float(b), ref_t, dur_s)
                if r > local_best_r:
                    local_best_r, local_best_b = r, float(b)
            # Fine refinement (0.02 BPM)
            fine = np.arange(max(35.0, local_best_b - 0.2), min(240.0, local_best_b + 0.2) + 1e-6, 0.02)
            for b in fine:
                r, _, _ = eval_circular_bpm(times, weights, float(b), ref_t, dur_s)
                if r > local_best_r:
                    local_best_r, local_best_b = r, float(b)

            r_fin, drift_fin, _ = eval_circular_bpm(times, weights, local_best_b, ref_t, dur_s)
            score = r_fin * prior
            cand_summary.append(
                {
                    "anchor_bpm": round(anchor, 2),
                    "refined_bpm": round(local_best_b, 3),
                    "circular_R": round(r_fin, 3),
                    "max_drift_ms": round(drift_fin, 1),
                    "weighted_score": round(score, 4),
                }
            )
            if score > best_score:
                best_score, best_bpm = score, local_best_b

        # Guard: fixed-tempo circular |R| < 0.45 is statistically noise on rubato / expressive pieces.
        # Never let noise pick a bogus 1.5x / 2x / 0.5x multiplier that corrupts beat_this's true pulse!
        max_cand_r = max((float(c["circular_R"]) for c in cand_summary), default=0.0)
        if max_cand_r < 0.45:
            best_bpm = b0

        r_val, max_drift_ms, phase_shift = eval_circular_bpm(times, weights, best_bpm, ref_t, dur_s)

    steady_recommended = (r_val >= 0.70) and (max_drift_ms <= 30.0)
    if mode_arg == "fixed-tempo":
        tempo_mode = "fixed-tempo"
    elif mode_arg == "tempo-map":
        tempo_mode = "tempo-map"
    else:
        tempo_mode = "fixed-tempo" if steady_recommended else "tempo-map"

    return {
        "bpm": round(best_bpm, 3),
        "circular_R": round(r_val, 3),
        "max_abs_drift_ms": round(max_drift_ms, 1),
        "phase_shift_sec": round(phase_shift, 4),
        "steady_recommended": steady_recommended,
        "tempo_mode": tempo_mode,
        "candidates": cand_summary,
    }


def _extract_beat_grid_times(bpm: float, ref_t: float, dur_s: float) -> np.ndarray:
    beat_s = 60.0 / bpm
    k_start = math.floor((0.0 - ref_t) / beat_s)
    k_end = math.ceil((dur_s - ref_t) / beat_s)
    grid = ref_t + np.arange(k_start, k_end + 1, dtype=np.float64) * beat_s
    return grid[(grid >= 0.0) & (grid <= dur_s)]


def _sample_feature_at_beats(
    times: np.ndarray,
    feat: np.ndarray,
    beat_times: np.ndarray,
    half_win_s: float = 0.045,
) -> np.ndarray:
    vals = np.zeros(len(beat_times), dtype=np.float64)
    for i, tb in enumerate(beat_times):
        i0 = int(np.searchsorted(times, tb - half_win_s, side="left"))
        i1 = int(np.searchsorted(times, tb + half_win_s, side="right"))
        if i1 > i0:
            vals[i] = float(np.max(feat[i0:i1]))
    return vals


def _phase_contrast(vals: np.ndarray, cycle_len: int, phase: int) -> float:
    beat1 = vals[phase::cycle_len]
    mask = np.ones(len(vals), dtype=bool)
    mask[phase::cycle_len] = False
    other = vals[mask]
    if not len(beat1) or not len(other):
        return 0.0
    return float(np.mean(beat1) - np.mean(other))


def score_beat1_vs_beat3_phase(
    f_bass: np.ndarray,
    f_harm: np.ndarray,
    f_full: np.ndarray,
    cycle_len: int = 4,
    phase: int = 0,
) -> dict:
    """PR-E4: Multi-signal Beat 1 vs Beat 3 phase discriminator for 4/4 (resolves half-bar 2-beat shifts).

    Combines normalized Beat-1-minus-Beat-3 contrast across bass onset flux (0.40), harmonic/chroma
    change (0.35), and full-spectrum phrase accent (0.25), plus lag-4 vs lag-2 recurrence ratio.
    """
    if cycle_len != 4 or len(f_bass) < 8:
        return {"score": 0.0, "bass_z": 0.0, "harm_z": 0.0, "full_z": 0.0, "lag4_vs_lag2": 0.0}

    def _b13_z(arr: np.ndarray) -> float:
        b1 = arr[phase::4]
        b3 = arr[(phase + 2) % 4 :: 4]
        if not len(b1) or not len(b3):
            return 0.0
        s = float(np.std(arr)) + 1e-12
        return float((np.mean(b1) - np.mean(b3)) / s)

    bz = _b13_z(f_bass)
    hz = _b13_z(f_harm)
    fz = _b13_z(f_full)

    # Lag-4 vs lag-2 bass-chroma autocorrelation (strong bar-level periodicity favors lag 4)
    sig = f_bass - float(np.mean(f_bass))
    denom = float(np.dot(sig, sig)) + 1e-12
    ac2 = float(np.dot(sig[:-2], sig[2:]) / denom) if len(sig) > 4 else 0.0
    ac4 = float(np.dot(sig[:-4], sig[4:]) / denom) if len(sig) > 8 else 0.0
    lag_diff = float(ac4 - ac2)

    score = 0.40 * bz + 0.35 * hz + 0.25 * fz
    return {
        "score": round(score, 4),
        "bass_z": round(bz, 4),
        "harm_z": round(hz, 4),
        "full_z": round(fz, 4),
        "lag4_vs_lag2": round(lag_diff, 4),
    }


def _evaluate_windowed_phases(
    combined: np.ndarray,
    bass_flux_at_beats: np.ndarray,
    db_votes: np.ndarray,
    cycle_len: int,
    global_phase: int,
    repaired_details: list[dict],
    bars_per_window: int = 8,
    beats: np.ndarray | None = None,
) -> tuple[list[dict], list[dict]]:
    """Check phase in 8-bar windows and detect actionable odd-parity shifts (even if beat_this downbeats drifted)."""
    win_beats = max(cycle_len * 2, bars_per_window * cycle_len)
    has_db = bool(np.any(db_votes > 0))
    windows: list[dict] = []
    phase_shifts: list[dict] = []
    cur_phase = int(global_phase)
    n = len(combined)
    prev_w0 = 0

    for w_idx, w0 in enumerate(range(0, n, win_beats)):
        w1 = min(n, w0 + win_beats)
        if (w1 - w0) < cycle_len * 2:
            break
        seg_c = combined[w0:w1]
        seg_b = bass_flux_at_beats[w0:w1]
        db_seg = db_votes[w0:w1]
        b_std = float(np.std(seg_b)) + 1e-12

        # In 4/4, detect if bass_flux has clearly flipped onto Beats 2&4 relative to cur_phase;
        # when that happens, beat_this downbeat votes often drifted with the beat tracker, so
        # downweight dba to prevent a drifted downbeat counter from vetoing bass parity realignment.
        dba_weight = 1.50
        odd_bass_flip = False
        if cycle_len == 4:
            cur_lp = (cur_phase - (w0 % 4)) % 4
            cur_b13 = float(np.mean(np.concatenate([seg_b[cur_lp::4], seg_b[(cur_lp + 2) % 4 :: 4]])))
            cur_b24 = float(np.mean(np.concatenate([seg_b[(cur_lp + 1) % 4 :: 4], seg_b[(cur_lp + 3) % 4 :: 4]])))
            if cur_b24 > cur_b13 * 1.15:
                odd_bass_flip = True
                dba_weight = 0.25

        scores = []
        for p in range(cycle_len):
            lp = (p - (w0 % cycle_len)) % cycle_len
            c_val = _phase_contrast(seg_c, cycle_len, lp)
            dba = float(np.mean(db_seg[lp::cycle_len])) if has_db else 0.0
            if cycle_len == 4:
                b_13 = float(np.mean(np.concatenate([seg_b[lp::4], seg_b[(lp + 2) % 4 :: 4]])))
                b_24 = float(np.mean(np.concatenate([seg_b[(lp + 1) % 4 :: 4], seg_b[(lp + 3) % 4 :: 4]])))
                par = (b_13 - b_24) / b_std
            else:
                par = 0.0
            scores.append((c_val + 0.60 * par + dba_weight * dba, p, c_val, par, dba))
        scores.sort(reverse=True)
        win_best_score, win_best_p, win_c, win_par, win_dba = scores[0]
        cur_entry = next((x for x in scores if x[1] == cur_phase), scores[-1])
        margin = float(win_best_score - cur_entry[0])

        # Look for repaired/anomalous beat between previous window start and current window end
        cands = [r for r in repaired_details if prev_w0 <= int(r["idx"]) < w1]
        shifted = False
        delta = (win_best_p - cur_phase) % cycle_len
        # Only trigger actionable shifts (in 4/4: odd-parity 1-beat insert/drop; never update
        # cur_phase for an unapplied 2-beat shift, which would corrupt from_phase downstream).
        actionable_shift = (delta != 0) and (cycle_len != 4 or (delta % 2 == 1))
        if w_idx > 0 and actionable_shift and margin >= 0.35:
            chosen = None
            if cands:
                chosen = min(
                    cands,
                    key=lambda r: (0 if r.get("kind") in ("long_gap", "dropped", "inserted") else 1, abs(int(r["idx"]) - w0)),
                )
            elif odd_bass_flip and beats is not None and len(beats) >= w1:
                # Fallback anchor when a subtle beat-tracker slip didn't exceed clean_beat_sequence's ratio threshold
                lo_s = max(1, prev_w0)
                hi_s = min(len(beats) - 1, w0 + cycle_len)
                if hi_s > lo_s:
                    need = (cur_phase - win_best_p) % cycle_len
                    gaps = [float(beats[k] - beats[k - 1]) for k in range(lo_s, hi_s)]
                    best_off = int(np.argmax(gaps)) if need == 1 else int(np.argmin(gaps))
                    anchor_idx = lo_s + best_off
                    chosen = {
                        "idx": anchor_idx,
                        "kind": "long_gap" if need == 1 else "short_gap",
                        "time_sec": round(float(beats[anchor_idx]), 4),
                    }
            if chosen is not None:
                phase_shifts.append(
                    {
                        "beat_idx": int(chosen["idx"]),
                        "kind": str(chosen.get("kind", "repaired")),
                        "time_sec": chosen.get("time_sec"),
                        "from_phase": int(cur_phase),
                        "to_phase": int(win_best_p),
                        "window_margin": round(margin, 4),
                    }
                )
                cur_phase = int(win_best_p)
                shifted = True

        windows.append(
            {
                "window_idx": w_idx,
                "beat_start": int(w0),
                "beat_end": int(w1),
                "best_phase": int(win_best_p),
                "locked_phase": int(cur_phase),
                "contrast": round(float(win_c), 4),
                "bass_parity_z": round(float(win_par), 4),
                "db_agree": round(float(win_dba), 4),
                "has_repaired_beat": bool(cands),
                "phase_shifted": shifted,
            }
        )
        prev_w0 = w0
    return windows, phase_shifts


def apply_phase_shifts_to_beats(
    beats: np.ndarray,
    phase_shifts: list[dict],
    cycle_len: int,
    times: np.ndarray | None = None,
    full_flux: np.ndarray | None = None,
) -> np.ndarray:
    """Apply confirmed repaired-beat phase shifts directly to the beat sequence so barlines realign.

    - For a `long_gap` (missed beat): inserts the missing midpoint beat inside the gap.
    - When dropping 1 beat to realign: removes the lowest-flux beat in `[r-2, r]` so strong real
      musical onsets are never deleted.
    """
    adj = [float(t) for t in np.asarray(beats, dtype=np.float64)]
    if not phase_shifts or len(adj) < cycle_len or cycle_len <= 1:
        return np.asarray(adj, dtype=np.float64)

    def _flux_at(t_sec: float) -> float:
        if times is None or full_flux is None or len(times) == 0:
            return 0.0
        i0 = int(np.searchsorted(times, t_sec - 0.05, side="left"))
        i1 = int(np.searchsorted(times, t_sec + 0.05, side="right"))
        return float(np.max(full_flux[i0:i1])) if i1 > i0 else 0.0

    offset = 0
    for sh in sorted(phase_shifts, key=lambda s: int(s["beat_idx"])):
        r = int(sh["beat_idx"]) + offset
        if r <= 0 or r >= len(adj):
            continue
        from_p = int(sh["from_phase"])
        to_p = int(sh["to_phase"])
        kind = str(sh.get("kind", ""))
        need = (from_p - to_p) % cycle_len
        if need == 0:
            continue
        if need == 1:
            # Insert 1 interpolated beat in the largest gap around r so barlines shift +1 beat cleanly
            lo_g = max(1, r - 2)
            hi_g = min(len(adj) - 1, r + 2)
            ins_i = max(range(lo_g, hi_g + 1), key=lambda k: (adj[k] - adj[k - 1], -abs(k - r)))
            mid = 0.5 * (adj[ins_i - 1] + adj[ins_i])
            adj.insert(ins_i, mid)
            offset += 1
        elif need == cycle_len - 1:
            # Drop 1 beat: choose the lowest-flux beat in [max(1, r-2) .. r] so real onsets survive
            lo_i = max(1, r - 2)
            hi_i = min(len(adj) - 1, r)
            drop_i = min(range(lo_i, hi_i + 1), key=lambda k: _flux_at(adj[k]))
            adj.pop(drop_i)
            offset -= 1
    return np.asarray(adj, dtype=np.float64)


def check_8bar_bass_parity(
    bar_map: dict,
    times: np.ndarray,
    bass_flux: np.ndarray,
    bars_per_window: int = 8,
    half_bar_ratio: float = 1.15,
    chroma_flux: np.ndarray | None = None,
    full_flux: np.ndarray | None = None,
) -> dict:
    """Verify per 8-bar window both 1&3 vs 2&4 parity and Beat 1 vs Beat 3 (2-beat half-bar shift)."""
    bars = bar_map.get("bars") or []
    full_bars = [b for b in bars if len(b.get("beats") or []) == 4]
    windows: list[dict] = []
    odd_shift_windows: list[str] = []
    half_bar_shift_windows: list[str] = []
    for w0 in range(0, len(full_bars), bars_per_window):
        chunk = full_bars[w0 : w0 + bars_per_window]
        if len(chunk) < 3:
            continue
        b_vals = [[], [], [], []]
        for b in chunk:
            bt = np.asarray(b["beats"], dtype=np.float64)
            fv = _sample_feature_at_beats(times, bass_flux, bt)
            for k in range(4):
                b_vals[k].append(float(fv[k]))
        means = [float(np.mean(v)) for v in b_vals]
        strong_13 = (means[0] + means[2]) >= (means[1] + means[3])
        multi_b13 = None
        if chroma_flux is not None and full_flux is not None:
            w_beats = np.concatenate([np.asarray(b["beats"], dtype=np.float64) for b in chunk])
            wb = _sample_feature_at_beats(times, bass_flux, w_beats)
            wh = _sample_feature_at_beats(times, chroma_flux, w_beats, half_win_s=0.08)
            wf = _sample_feature_at_beats(times, full_flux, w_beats)
            multi_b13 = score_beat1_vs_beat3_phase(wb, wh, wf, cycle_len=4, phase=0)
            half_bar_suspected = bool(strong_13 and ((means[2] > means[0] * half_bar_ratio and multi_b13["score"] < -0.15) or multi_b13["score"] < -0.45))
        else:
            half_bar_suspected = bool(strong_13 and (means[2] > means[0] * half_bar_ratio))
        label = f"bars {int(chunk[0]['bar'])}-{int(chunk[-1]['bar'])}"
        if not strong_13:
            odd_shift_windows.append(label)
        elif half_bar_suspected:
            half_bar_shift_windows.append(label)
        windows.append(
            {
                "bar_start": int(chunk[0]["bar"]),
                "bar_end": int(chunk[-1]["bar"]),
                "beat_bass_means": [round(m, 4) for m in means],
                "bass_on_1_and_3": bool(strong_13),
                "beat1_ge_beat3": bool(means[0] >= means[2]),
                "half_bar_shift_suspected": half_bar_suspected,
                "beat1_vs_beat3_multimodal": multi_b13,
            }
        )
    all_pass = all(w["bass_on_1_and_3"] for w in windows) if windows else True
    return {
        "all_windows_pass": all_pass,
        "odd_shift_windows": odd_shift_windows,
        "half_bar_shift_windows": half_bar_shift_windows,
        "windows": windows,
    }


def realign_bar_map_odd_parity_shifts(
    quarter_beats: np.ndarray,
    bar_map: dict,
    bpm: float,
    beats_per_bar: int,
    beat_type: int,
    first_downbeat: float,
    first_note_sec: float,
    dur_s: float,
    mode: str,
    grid: int,
    times: np.ndarray,
    bass_flux: np.ndarray,
    chroma_flux: np.ndarray | None = None,
    full_flux: np.ndarray | None = None,
    max_passes: int = 3,
) -> tuple[np.ndarray, dict, dict, list[dict]]:
    """Post-BarMap safety pass: if any 8-bar window in 4/4 still has Beats 2&4 > Beats 1&3,
    insert or drop 1 beat at the most anomalous interval preceding the first misaligned window
    (without ever altering Bar 1's first_downbeat) if and only if it strictly reduces odd-shifted windows.
    """
    qb = np.asarray(quarter_beats, dtype=np.float64)
    bm = bar_map
    bp = check_8bar_bass_parity(bm, times, bass_flux, chroma_flux=chroma_flux, full_flux=full_flux)
    applied: list[dict] = []
    if mode != "tempo-map" or beats_per_bar != 4 or len(qb) < 16 or bp.get("all_windows_pass", True):
        return qb, bm, bp, applied

    def _flux_at(t_sec: float) -> float:
        if full_flux is None or len(times) == 0:
            return 0.0
        i0 = int(np.searchsorted(times, t_sec - 0.05, side="left"))
        i1 = int(np.searchsorted(times, t_sec + 0.05, side="right"))
        return float(np.max(full_flux[i0:i1])) if i1 > i0 else 0.0

    for _ in range(max_passes):
        odd_wins = [w for w in (bp.get("windows") or []) if not w.get("bass_on_1_and_3", True)]
        if not odd_wins:
            break
        first_bad_bar = int(odd_wins[0]["bar_start"])
        if first_bad_bar <= 1:
            break
        bars = bm.get("bars") or []
        bad_bar_obj = next((b for b in bars if int(b["bar"]) == first_bad_bar), None)
        if bad_bar_obj is None:
            break
        t_bad = float(bad_bar_obj["start_sec"])
        prev_bar_num = max(2, first_bad_bar - 4)
        prev_bar_obj = next((b for b in bars if int(b["bar"]) == prev_bar_num), None)
        t_lo = float(prev_bar_obj["start_sec"]) if prev_bar_obj is not None else first_downbeat + 1.0

        # Search beat indices strictly after Bar 1 beat 1 (never alter first_downbeat)
        cand_idxs = [i for i in range(1, len(qb)) if (t_lo - 0.05) <= qb[i] <= (t_bad + 0.05) and qb[i - 1] > first_downbeat + 0.05]
        if not cand_idxs:
            break
        diffs = np.diff(qb)
        med_dt = float(np.median(diffs)) if len(diffs) > 0 else 1.0

        # Try both insert (at largest gap) and drop (at lowest-flux beat) and pick whichever reduces odd windows most
        ins_i = max(cand_idxs, key=lambda k: float(qb[k] - qb[k - 1]))
        drop_i = min(cand_idxs, key=lambda k: _flux_at(float(qb[k])))

        best_candidate = None
        cur_odd_count = len(odd_wins)
        for kind, idx_c in (("insert", ins_i), ("drop", drop_i)):
            arr = list(qb)
            if kind == "insert":
                if (arr[idx_c] - arr[idx_c - 1]) < 1.08 * med_dt and len(cand_idxs) > 1:
                    pass
                arr.insert(idx_c, 0.5 * (arr[idx_c - 1] + arr[idx_c]))
            else:
                arr.pop(idx_c)
            cand_qb = np.asarray(arr, dtype=np.float64)
            cand_bm = build_bar_map(
                beats=cand_qb,
                bpm=bpm,
                beats_per_bar=beats_per_bar,
                beat_type=beat_type,
                first_downbeat=first_downbeat,
                first_note_sec=first_note_sec,
                dur_s=dur_s,
                mode=mode,
                grid=grid,
            )
            cand_bp = check_8bar_bass_parity(cand_bm, times, bass_flux, chroma_flux=chroma_flux, full_flux=full_flux)
            cand_odd = len([w for w in (cand_bp.get("windows") or []) if not w.get("bass_on_1_and_3", True)])
            if cand_odd < cur_odd_count:
                # Prefer insert on clearly stretched gaps (>1.12x med_dt), otherwise fewer odd windows
                gap_bonus = 1 if (kind == "insert" and (qb[idx_c] - qb[idx_c - 1]) >= 1.12 * med_dt) else 0
                score = (cur_odd_count - cand_odd, gap_bonus)
                if best_candidate is None or score > best_candidate[0]:
                    best_candidate = (score, kind, idx_c, float(qb[idx_c]), cand_qb, cand_bm, cand_bp)

        if best_candidate is None:
            break
        _, kind, idx_c, t_c, qb, bm, bp = best_candidate
        applied.append({"kind": f"post_parity_{kind}", "beat_idx": int(idx_c), "time_sec": round(t_c, 4), "trigger_bar": first_bad_bar})
    return qb, bm, bp, applied


def calibrate_meter_and_downbeat(
    times: np.ndarray,
    full_flux: np.ndarray,
    bass_flux: np.ndarray,
    chroma_flux: np.ndarray,
    dur_s: float,
    first_note_sec: float,
    bpm_info: dict,
    bt_info: dict,
    bpb_override: int | None,
    beat_type_override: int | None,
    downbeat_override: float | None,
) -> dict:
    """Lock meter (beats_per_bar, beat_type) and first_downbeat directly on cleaned tempo-map beats (or fixed grid)."""
    bpm = float(bpm_info["bpm"])
    beat_s = 60.0 / max(1e-6, bpm)
    tempo_mode = str(bpm_info.get("tempo_mode") or "fixed-tempo")
    raw_bt_beats = np.asarray(bt_info.get("beats", []), dtype=np.float64)
    raw_bt_downbeats = np.asarray(bt_info.get("downbeats", []), dtype=np.float64)

    use_tempo_map_beats = (tempo_mode == "tempo-map") and len(raw_bt_beats) >= 4
    if use_tempo_map_beats:
        eval_beats, repaired_details = clean_beat_sequence(
            raw_bt_beats, times=times, full_flux=full_flux, return_details=True
        )
        repaired_indices = sorted({int(r["idx"]) for r in repaired_details})
        local_med_ibi = float(np.median(np.diff(eval_beats))) if len(eval_beats) >= 2 else beat_s
    else:
        raw_ref = float(raw_bt_downbeats[0]) if len(raw_bt_downbeats) else (float(raw_bt_beats[0]) if len(raw_bt_beats) else first_note_sec)
        aligned_ref = raw_ref + float(bpm_info.get("phase_shift_sec", 0.0))
        eval_beats = _extract_beat_grid_times(bpm, aligned_ref, dur_s)
        repaired_details = []
        repaired_indices = []
        local_med_ibi = beat_s

    if len(eval_beats) < 4:
        bpb = bpb_override or bt_info.get("beat_this_bpb") or 4
        bt = beat_type_override or 4
        return {
            "beats_per_bar": int(bpb),
            "beat_type": int(bt),
            "bpm_for_meter": round(bpm, 3),
            "first_downbeat": round(downbeat_override if downbeat_override is not None else first_note_sec, 4),
            "pickup_sec": 0.0,
            "pickup_quarters": 0.0,
            "pickup_reset_to_first_note": False,
            "low_confidence_phase": True,
            "needs_human_confirmation": True,
            "confirmation_reason": "insufficient_beats_for_phase_estimation",
            "cleaned_beats": eval_beats,
            "aligned_beats": eval_beats,
            "repaired_beat_indices": repaired_indices,
            "repaired_beat_details": repaired_details,
            "window_phases": [],
            "phase_shifts": [],
            "meter_scores": [],
        }

    f_full = _sample_feature_at_beats(times, full_flux, eval_beats)
    f_bass = _sample_feature_at_beats(times, bass_flux, eval_beats)
    f_harm = _sample_feature_at_beats(times, chroma_flux, eval_beats, half_win_s=0.08)

    def norm(x: np.ndarray) -> np.ndarray:
        s = float(np.std(x))
        return (x - float(np.mean(x))) / (s + 1e-12)

    combined = 0.45 * norm(f_bass) + 0.35 * norm(f_harm) + 0.20 * norm(f_full)

    db_votes = np.zeros(len(eval_beats), dtype=np.float64)
    for db in raw_bt_downbeats:
        j = int(np.argmin(np.abs(eval_beats - db)))
        if abs(eval_beats[j] - db) <= 0.35 * local_med_ibi:
            db_votes[j] = 1.0
    has_db_votes = bool(np.any(db_votes > 0))

    if bpb_override is not None:
        candidates = [(int(bpb_override), int(beat_type_override or 4))]
    elif beat_type_override == 8:
        candidates = [(6, 8), (12, 8)]
    elif beat_type_override == 4:
        candidates = [(4, 4), (3, 4), (2, 4)]
    else:
        candidates = [(4, 4), (3, 4), (6, 8), (2, 4)]

    meter_scores = []
    best_meter = candidates[0]
    best_phase = 0
    best_total = -1e9
    best_contrast = 0.0
    best_db_agree = 0.0
    best_cycle_len = 4

    for bpb, btype in candidates:
        cycle_len = bpb
        if btype == 8 and bpb % 3 == 0 and bpm < 105.0:
            cycle_len = bpb // 3

        bar_q_cand = float(bpb) * (4.0 / float(btype))
        bpm_cand = (bpm * 3.0) if (btype == 8 and bpb % 3 == 0 and bpm < 105.0) else bpm
        bar_s_cand = (bpb / 3.0) * beat_s if (btype == 8 and bpb % 3 == 0 and bpm < 105.0) else bpb * (60.0 / max(1e-6, bpm_cand))
        local_q_cand = local_med_ibi if use_tempo_map_beats else (60.0 / max(1e-6, bpm_cand * (4.0 / float(btype))))
        tol_cand = 0.25 * (60.0 / max(1e-6, bpm_cand))

        open_len = min(len(combined), max(cycle_len * 4, 8 * cycle_len))
        comb_open = combined[:open_len]
        db_open = db_votes[:open_len]
        has_db_open = bool(np.any(db_open > 0))

        phase_scores = []
        for p in range(cycle_len):
            contrast = _phase_contrast(combined, cycle_len, p)
            open_contrast = _phase_contrast(comb_open, cycle_len, p)
            db_agree = float(np.mean(db_votes[p::cycle_len])) if has_db_votes else 0.0
            open_db_agree = float(np.mean(db_open[p::cycle_len])) if has_db_open else db_agree

            eff_contrast = (0.60 * contrast + 0.40 * open_contrast) if (use_tempo_map_beats and len(combined) > open_len) else contrast
            eff_db_agree = (0.65 * db_agree + 0.35 * open_db_agree) if (use_tempo_map_beats and len(combined) > open_len) else db_agree

            # Soft pickup-length preference in scoring (prefer <= half-bar pickup, penalize > half-bar)
            if use_tempo_map_beats:
                cand_dbs = eval_beats[p::cycle_len]
                valid_dbs = cand_dbs[cand_dbs >= first_note_sec - tol_cand]
                cand_fd = float(valid_dbs[0]) if len(valid_dbs) > 0 else float(eval_beats[p])
            else:
                d0_c = float(eval_beats[p])
                k_c = math.ceil((first_note_sec - tol_cand - d0_c) / max(1e-6, bar_s_cand))
                cand_fd = max(0.0, d0_c + k_c * bar_s_cand)
            cand_pq = round((max(0.0, cand_fd - first_note_sec) / max(1e-6, local_q_cand)) * 4.0) / 4.0
            if cand_pq <= 0.5 * bar_q_cand + 1e-6:
                pickup_pref = 0.25
            elif cand_pq < bar_q_cand - 1e-6:
                pickup_pref = -0.25
            else:
                pickup_pref = -0.50

            bt_bonus = 0.25 if (bt_info.get("beat_this_bpb") == cycle_len) else 0.0
            meter_prior = -0.15 if (bpb == 2 and btype == 4) else 0.0
            if btype == 8 and bpb == 6:
                if cycle_len == 6:
                    b4_vals = combined[(p + 3) % 6 :: 6]
                    b2356 = np.concatenate([combined[(p + o) % 6 :: 6] for o in (1, 2, 4, 5)])
                    compound_bonus = 0.20 * float(np.mean(b4_vals) - np.mean(b2356))
                else:
                    compound_bonus = -0.08
            else:
                compound_bonus = 0.0

            b13_bonus = 0.0
            if cycle_len == 4:
                b13_sig = score_beat1_vs_beat3_phase(f_bass, f_harm, f_full, cycle_len=4, phase=p)
                b13_bonus = 0.20 * float(b13_sig["score"])
            total = eff_contrast + 1.50 * eff_db_agree + pickup_pref + bt_bonus + meter_prior + compound_bonus + b13_bonus
            phase_scores.append((total, p, contrast, open_contrast, db_agree))

        if not phase_scores:
            continue
        phase_scores.sort(reverse=True)
        top_total, top_p, top_contrast, top_open_c, top_db = phase_scores[0]
        meter_scores.append(
            {
                "meter": f"{bpb}/{btype}",
                "cycle_len": cycle_len,
                "best_phase": int(top_p),
                "score": round(top_total, 4),
                "beat1_contrast": round(top_contrast, 4),
                "opening_8bar_contrast": round(top_open_c, 4),
                "beat_this_downbeat_agree": round(top_db, 4),
            }
        )
        if top_total > best_total:
            best_total = top_total
            best_meter = (bpb, btype)
            best_phase = top_p
            best_contrast = top_contrast
            best_db_agree = top_db
            best_cycle_len = cycle_len

    sel_bpb, sel_btype = best_meter
    if sel_btype == 8 and sel_bpb % 3 == 0 and bpm < 105.0:
        bpm_for_meter = bpm * 3.0
        bar_s = (sel_bpb / 3.0) * beat_s
    else:
        bpm_for_meter = bpm
        bar_s = sel_bpb * (60.0 / max(1e-6, bpm_for_meter))

    bar_quarters = float(sel_bpb) * (4.0 / float(sel_btype))
    quarter_sec = 60.0 / max(1e-6, bpm_for_meter * (4.0 / float(sel_btype)))

    # 8-bar windowed phase check (only allow shifts at repaired-beat locations)
    window_phases, phase_shifts = _evaluate_windowed_phases(
        combined=combined,
        bass_flux_at_beats=f_bass,
        db_votes=db_votes,
        cycle_len=best_cycle_len,
        global_phase=best_phase,
        repaired_details=repaired_details,
        beats=eval_beats,
    )

    # Apply confirmed repaired-beat phase shifts directly to beats so barlines actually realign
    aligned_beats = (
        apply_phase_shifts_to_beats(eval_beats, phase_shifts, best_cycle_len, times=times, full_flux=full_flux)
        if use_tempo_map_beats
        else raw_bt_beats
    )

    low_contrast = best_contrast < 0.15
    low_db_agree = has_db_votes and (best_db_agree < 0.55)
    low_confidence_phase = bool(low_contrast and (low_db_agree or not has_db_votes))
    confirmation_reasons: list[str] = []
    if low_confidence_phase and downbeat_override is None:
        confirmation_reasons.append(
            f"low_phase_contrast ({best_contrast:.3f} < 0.15)"
            + (f" and low_beat_this_agree ({best_db_agree:.2f} < 0.55)" if low_db_agree else "")
        )

    pickup_reset_to_first_note = False
    if downbeat_override is not None:
        first_downbeat = float(downbeat_override)
    else:
        tol = 0.25 * (60.0 / max(1e-6, bpm_for_meter))
        if use_tempo_map_beats:
            cand_dbs = aligned_beats[best_phase::best_cycle_len]
            valid_dbs = cand_dbs[cand_dbs >= first_note_sec - tol]
            first_downbeat = float(valid_dbs[0]) if len(valid_dbs) > 0 else float(aligned_beats[best_phase])
        else:
            d0 = float(eval_beats[best_phase])
            k = math.ceil((first_note_sec - tol - d0) / max(1e-6, bar_s))
            first_downbeat = max(0.0, d0 + k * bar_s)

        # Only reset pickup > half bar when phase confidence is low; snap reset to a beat point
        # (never between two beats) and flag needs_human_confirmation!
        local_q = local_med_ibi if use_tempo_map_beats else quarter_sec
        raw_pickup_s = max(0.0, first_downbeat - first_note_sec)
        pickup_q_16th = round((raw_pickup_s / max(1e-6, local_q)) * 4.0) / 4.0
        if low_confidence_phase and pickup_q_16th > 0.5 * bar_quarters + 1e-6:
            # Align to nearest beat >= first_note_sec - tol (falls back to earliest beat if none)
            beat_src = aligned_beats if use_tempo_map_beats else eval_beats
            ge_beats = beat_src[beat_src >= first_note_sec - tol]
            if len(ge_beats) > 0:
                first_downbeat = float(ge_beats[0])
            else:
                first_downbeat = float(beat_src[int(np.argmin(np.abs(beat_src - first_note_sec)))])
            pickup_reset_to_first_note = True
            confirmation_reasons.append(
                f"pickup_exceeded_half_bar ({pickup_q_16th:.2f}q > {0.5 * bar_quarters:.2f}q) under low confidence; "
                f"reset Bar 1 to beat {first_downbeat:.3f}s"
            )

    local_q = local_med_ibi if use_tempo_map_beats else quarter_sec
    pickup_sec = max(0.0, first_downbeat - first_note_sec)
    if pickup_sec < 0.25 * local_q:
        pickup_sec = 0.0
        pickup_quarters = 0.0
    else:
        pickup_quarters = round((pickup_sec / max(1e-6, local_q)) * 4.0) / 4.0

    # Detect exact 2-beat (half-bar) phase shifts in 4/4 so they are never silently skipped
    half_bar_warnings: list[dict] = []
    if best_cycle_len == 4:
        for w in window_phases:
            if (int(w["best_phase"]) - int(w["locked_phase"])) % 4 == 2 and float(w.get("contrast", 0.0)) >= 0.20:
                half_bar_warnings.append(
                    {
                        "window_idx": int(w["window_idx"]),
                        "beat_start": int(w["beat_start"]),
                        "beat_end": int(w["beat_end"]),
                        "locked_phase": int(w["locked_phase"]),
                        "window_best_phase": int(w["best_phase"]),
                        "contrast": float(w["contrast"]),
                    }
                )
        for sh in phase_shifts:
            if (int(sh["to_phase"]) - int(sh["from_phase"])) % 4 == 2:
                half_bar_warnings.append(
                    {
                        "beat_idx": int(sh["beat_idx"]),
                        "from_phase": int(sh["from_phase"]),
                        "to_phase": int(sh["to_phase"]),
                        "kind": "unapplied_half_bar_2beat_shift",
                    }
                )
    if half_bar_warnings and downbeat_override is None:
        confirmation_reasons.append(f"half_bar_2beat_shift_suspected ({len(half_bar_warnings)} window(s))")

    needs_confirm = bool((low_confidence_phase or pickup_reset_to_first_note or half_bar_warnings) and downbeat_override is None)
    confirmation_reason = ("; ".join(confirmation_reasons) + "; confirm or pass --first-downbeat") if needs_confirm else None

    return {
        "beats_per_bar": int(sel_bpb),
        "beat_type": int(sel_btype),
        "bpm_for_meter": round(bpm_for_meter, 3),
        "first_downbeat": round(first_downbeat, 4),
        "pickup_sec": round(pickup_sec, 4),
        "pickup_quarters": round(pickup_quarters, 4),
        "pickup_reset_to_first_note": pickup_reset_to_first_note,
        "low_confidence_phase": low_confidence_phase,
        "needs_human_confirmation": needs_confirm,
        "confirmation_reason": confirmation_reason,
        "cleaned_beats": eval_beats if use_tempo_map_beats else raw_bt_beats,
        "aligned_beats": aligned_beats,
        "repaired_beat_indices": repaired_indices,
        "repaired_beat_details": repaired_details,
        "window_phases": window_phases,
        "phase_shifts": phase_shifts,
        "half_bar_shift_warnings": half_bar_warnings,
        "meter_scores": meter_scores,
    }


def resample_beats_to_quarter_pulse(
    beats: np.ndarray,
    tracked_bpm: float,
    quarter_bpm: float,
    first_downbeat: float,
) -> tuple[np.ndarray, float]:
    """Resample tracked beat_this beat times onto the quarter-note pulse expected by MuScriptor.

    Handles 6/8 / 12/8 compound meters (1 dotted-quarter beat -> 1.5 quarter notes, or 1 eighth
    beat -> 0.5 quarter notes) as well as half/double-time BPM adjustments while keeping every
    barline anchored on `first_downbeat`.
    """
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 2 or tracked_bpm <= 0.0 or quarter_bpm <= 0.0:
        return beats, 1.0

    raw_ratio = float(quarter_bpm) / float(tracked_bpm)
    # Snap to exact musical multipliers when within 8% so barlines remain locked to real downbeats
    clean_ratios = (0.25, 0.5, 2.0 / 3.0, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
    nearest_clean = min(clean_ratios, key=lambda r: abs(raw_ratio - r) / r)
    quarter_per_tracked = nearest_clean if abs(raw_ratio - nearest_clean) / nearest_clean <= 0.08 else raw_ratio

    if math.isclose(quarter_per_tracked, 1.0, rel_tol=1e-4):
        return beats, 1.0

    k0 = int(np.argmin(np.abs(beats - first_downbeat)))
    q_offset_k0 = (float(beats[k0]) - float(first_downbeat)) * (quarter_bpm / 60.0)
    if abs(q_offset_k0) <= 0.25:
        q_offset_k0 = 0.0
    else:
        q_offset_k0 = round(q_offset_k0 * 2.0) / 2.0

    tracked_qpos = q_offset_k0 + (np.arange(len(beats), dtype=np.float64) - float(k0)) * quarter_per_tracked
    q_min = math.ceil(float(tracked_qpos[0]) - 1e-9)
    q_max = math.floor(float(tracked_qpos[-1]) + 1e-9)
    if q_max <= q_min:
        return beats, round(quarter_per_tracked, 4)

    target_qpos = np.arange(q_min, q_max + 1, dtype=np.float64)
    resampled = np.interp(target_qpos, tracked_qpos, beats)
    return resampled, round(quarter_per_tracked, 4)


def select_quantization_grid(
    onset_times: np.ndarray,
    quarter_bpm: float,
    first_downbeat: float,
    beat_type: int,
    grid_override: int | None,
    tempo_map: TempoMap | None = None,
) -> dict:
    """Pick the coarsest grid (2, 3, or 4 subdivisions per quarter note) covering >= 95% of onsets."""
    allowed = (2, 4) if beat_type == 8 else (2, 3, 4)
    quarter_s = 60.0 / quarter_bpm
    onsets = np.asarray(onset_times, dtype=np.float64)
    use_rubato = tempo_map is not None and tempo_map.is_rubato and len(onsets) > 0
    q_onsets = np.array([tempo_map.sec_to_q(float(t)) for t in onsets], dtype=np.float64) if use_rubato else None

    coverages: dict[str, float] = {}
    for g in allowed:
        if len(onsets) == 0:
            coverages[str(g)] = 100.0
            continue
        step_s = quarter_s / float(g)
        tol_s = min(0.22 * step_s, 0.040)
        if use_rubato and q_onsets is not None:
            rel = q_onsets * float(g)
            dist_s = (np.abs(rel - np.round(rel)) / float(g)) * quarter_s
        else:
            rel = (onsets - first_downbeat) / step_s
            dist_s = np.abs(rel - np.round(rel)) * step_s
        coverages[str(g)] = round(float(np.mean(dist_s <= tol_s) * 100.0), 2)

    if grid_override is not None:
        chosen = int(grid_override)
        reason = "manual_override"
    else:
        chosen = None
        for g in allowed:
            if coverages[str(g)] >= 95.0:
                chosen = g
                reason = f"coarsest_ge_95pct ({coverages[str(g)]:.1f}%)"
                break
        if chosen is None:
            # Pick highest coverage; break near-ties (<= 1.5%) in favor of coarser grid
            best_cov = max(coverages.values())
            for g in allowed:
                if coverages[str(g)] >= best_cov - 1.5:
                    chosen = g
                    reason = f"best_available_coarsest ({coverages[str(g)]:.1f}%)"
                    break
            chosen = chosen or allowed[0]

    return {
        "grid": int(chosen),
        "reason": reason,
        "coverage_pct_by_grid": coverages,
        "onset_count_evaluated": int(len(onsets)),
    }


def detect_onset_peak_times(times: np.ndarray, full_flux: np.ndarray) -> np.ndarray:
    """Pick local spectral flux maxima above threshold for pre-transcription grid estimation."""
    if len(full_flux) < 3:
        return np.array([], dtype=np.float64)
    thr = float(np.median(full_flux) + 1.5 * np.std(full_flux))
    peaks = []
    last_t = -1.0
    for i in range(1, len(full_flux) - 1):
        if full_flux[i] > thr and full_flux[i] >= full_flux[i - 1] and full_flux[i] >= full_flux[i + 1]:
            if times[i] - last_t >= 0.05:
                peaks.append(float(times[i]))
                last_t = float(times[i])
    return np.asarray(peaks, dtype=np.float64)


def _shift_muscriptor_events(events: list, pad_sec: float) -> list:
    """Subtract leading silence padding from MuScriptor NoteStartEvent / NoteEndEvent stream."""
    if pad_sec <= 0.0:
        return events
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    start_map: dict[int, NoteStartEvent] = {}
    shifted = []
    next_idx = 0
    for ev in events:
        if isinstance(ev, NoteStartEvent):
            st = ev.start_time - pad_sec
            if st < -0.15:
                continue
            new_start = NoteStartEvent(
                pitch=ev.pitch,
                start_time=max(0.0, st),
                index=next_idx,
                instrument=ev.instrument,
            )
            start_map[ev.index] = new_start
            shifted.append(new_start)
            next_idx += 1
        elif isinstance(ev, NoteEndEvent):
            orig_idx = getattr(ev, "start_event_index", None)
            if orig_idx is None and getattr(ev, "start_event", None) is not None:
                orig_idx = ev.start_event.index
            new_start = start_map.get(orig_idx)
            if new_start is None:
                continue
            et = max(new_start.start_time + 0.02, ev.end_time - pad_sec)
            shifted.append(NoteEndEvent(end_time=et, start_event=new_start))
    return shifted


def _build_filtered_dataclass(cls, kwargs: dict):
    valid = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in kwargs.items() if k in valid})


def transcribe_with_muscriptor(
    audio_path: Path,
    weights_path: str | None,
    device: str,
    instruments: list[str] | None,
    pad_sec: float,
    quarter_bpm: float,
    beats_per_bar_quarter: int,
    first_downbeat: float,
    beats_array: np.ndarray,
    tempo_mode: str,
    grid_override: int | None,
    beat_type: int,
    out_dir: Path,
) -> dict:
    """Run MuScriptor transcription, refine grid on actual note onsets, and write score.mid + score_raw.mid."""
    from muscriptor.events import NoteStartEvent
    from muscriptor.transcription_model import TranscriptionModel
    from muscriptor.utils.beats import BeatGrid
    from muscriptor.utils.midi import ExportOptions

    model = TranscriptionModel.load_model(weights_path=weights_path, device=device)

    with tempfile.TemporaryDirectory(prefix="stage1-pad-") as tmpd:
        transcribe_input = audio_path
        if pad_sec > 0.0:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            pad_frames = int(round(pad_sec * sr))
            padded = np.vstack([np.zeros((pad_frames, data.shape[1]), dtype=np.float32), data])
            transcribe_input = Path(tmpd) / "padded_input.wav"
            sf.write(str(transcribe_input), padded, sr, subtype="PCM_24")

        t_sig = inspect.signature(model.transcribe)
        t_kwargs: dict = {}
        if "instruments" in t_sig.parameters and instruments:
            t_kwargs["instruments"] = instruments
        if "prelude_forcing" in t_sig.parameters:
            t_kwargs["prelude_forcing"] = True

        events = list(model.transcribe(str(transcribe_input), **t_kwargs))

    events = _shift_muscriptor_events(events, pad_sec)
    note_onsets = np.asarray([ev.start_time for ev in events if isinstance(ev, NoteStartEvent)], dtype=np.float64)

    use_tempo_map = tempo_mode == "tempo-map" and len(beats_array) >= 2
    ms_tmap = None
    if use_tempo_map:
        ms_bm = build_bar_map(
            beats=beats_array,
            bpm=quarter_bpm * (float(beat_type) / 4.0),
            beats_per_bar=max(1, int(round(beats_per_bar_quarter * float(beat_type) / 4.0))),
            beat_type=beat_type,
            first_downbeat=first_downbeat,
            first_note_sec=float(np.min(note_onsets)) if len(note_onsets) else first_downbeat,
            dur_s=float(beats_array[-1]) + 1.0,
            mode="tempo-map",
            grid=int(grid_override or 4),
        )
        ms_tmap = _tempo_map_from_bar_map(
            ms_bm,
            quarter_bpm * (float(beat_type) / 4.0),
            max(1, int(round(beats_per_bar_quarter * float(beat_type) / 4.0))),
            beat_type,
            first_downbeat,
        )
    grid_info = select_quantization_grid(
        onset_times=note_onsets,
        quarter_bpm=quarter_bpm,
        first_downbeat=first_downbeat,
        beat_type=beat_type,
        grid_override=grid_override,
        tempo_map=ms_tmap,
    )
    chosen_grid = int(grid_info["grid"])
    beat_grid = _build_filtered_dataclass(
        BeatGrid,
        {
            "bpm": float(quarter_bpm),
            "beats_per_bar": int(beats_per_bar_quarter),
            "first_downbeat": float(first_downbeat),
            "beats": np.asarray(beats_array, dtype=np.float64) if len(beats_array) >= 2 else None,
            "beat_subdivision": chosen_grid,
            "steady": not use_tempo_map,
        },
    )

    # 1) Unquantized raw MIDI for listening/debugging
    raw_opts = _build_filtered_dataclass(
        ExportOptions,
        {
            "bpm": None if use_tempo_map else float(quarter_bpm),
            "beats_per_bar": int(beats_per_bar_quarter),
            "first_downbeat": float(first_downbeat),
            "tempo_map": use_tempo_map,
            "quantize": False,
            "trim_leading_bars": False,
        },
    )
    # 2) Quantized baseline MIDI aligned for Stage 2 & Stage 3 (trim_leading_bars preserves Bar 0 pickup)
    quant_opts = _build_filtered_dataclass(
        ExportOptions,
        {
            "bpm": None if use_tempo_map else float(quarter_bpm),
            "beats_per_bar": int(beats_per_bar_quarter),
            "first_downbeat": float(first_downbeat),
            "tempo_map": use_tempo_map,
            "quantize": True,
            "subdivision": chosen_grid,
            "strength": 1.0,
            "fill_gaps": 0.0,
            "trim_leading_bars": True,
        },
    )

    e_sig = inspect.signature(model.events_to_midi_bytes)
    if "export" in e_sig.parameters:
        raw_bytes = model.events_to_midi_bytes(iter(events), beat_grid=beat_grid, export=raw_opts)
        quant_bytes = model.events_to_midi_bytes(iter(events), beat_grid=beat_grid, export=quant_opts)
    else:
        raw_bytes = model.events_to_midi_bytes(iter(events), beat_grid=beat_grid, quantize=False)
        quant_bytes = model.events_to_midi_bytes(iter(events), beat_grid=beat_grid, quantize=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_mid_path = out_dir / "score_raw.mid"
    quant_mid_path = out_dir / "score.mid"
    raw_mid_path.write_bytes(raw_bytes)
    quant_mid_path.write_bytes(quant_bytes)

    return {
        "note_onset_count": int(len(note_onsets)),
        "grid_refined": grid_info,
        "raw_midi": str(raw_mid_path),
        "quantized_midi": str(quant_mid_path),
    }


def export_baseline_musicxml(midi_path: Path, out_xml: Path, musescore_exe: str) -> Path:
    """Convert quantized baseline MIDI to MusicXML via MuseScore 4 headless CLI."""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if platform.system() == "Linux":
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(
        [musescore_exe, "-o", str(out_xml), str(midi_path)],
        capture_output=True,
        text=True,
        errors="replace",
        env=env,
        timeout=180,
    )
    if proc.returncode != 0 or not out_xml.is_file() or out_xml.stat().st_size == 0:
        raise RuntimeError(f"MuseScore failed to export baseline MusicXML: {proc.stderr or proc.stdout}")
    return out_xml



def calibrate_and_quantize_stage1(
    *,
    feats: dict[str, np.ndarray],
    dur_s: float,
    first_note_sec: float,
    bt_info: dict,
    out_dir: Path,
    audio_path: Path | None = None,
    sr: int = 22050,
    pad_sec: float = 0.0,
    device: str = "cpu",
    bpm_override: float | None = None,
    mode_arg: str = "auto",
    bpb_override: int | None = None,
    beat_type_override: int | None = None,
    downbeat_override: float | None = None,
    grid_override: int | None = None,
    analyze_only: bool = False,
    raw_midi_path: Path | None = None,
    engine: str = "auto",
    transcribe_fn=None,
) -> dict:
    """Canonical Stage 1 calibration + quantization core shared by CLI (`stage1_tempo_and_transcribe.py`)
    and `piano_studio.py` / end-to-end benchmarks.

    Executes the exact production sequence:
    `calibrate_bpm_and_mode` -> `calibrate_meter_and_downbeat` (producing `aligned_beats` & `phase_shifts`)
    -> `resample_beats_to_quarter_pulse` -> `build_bar_map(..., phase_shifts=...)` ->
    `select_quantization_grid` -> `extract_pedal_spans_from_cc64` -> `quantize_performance_midi`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpm_info = calibrate_bpm_and_mode(
        times=feats["times"],
        full_flux=feats["full_flux"],
        dur_s=dur_s,
        bt_info=bt_info,
        bpm_override=bpm_override,
        mode_arg=mode_arg,
    )
    meter_info = calibrate_meter_and_downbeat(
        times=feats["times"],
        full_flux=feats["full_flux"],
        bass_flux=feats["bass_flux"],
        chroma_flux=feats["chroma_flux"],
        dur_s=dur_s,
        first_note_sec=first_note_sec,
        bpm_info=bpm_info,
        bt_info=bt_info,
        bpb_override=bpb_override,
        beat_type_override=beat_type_override,
        downbeat_override=downbeat_override,
    )

    sel_bpb = int(meter_info["beats_per_bar"])
    sel_btype = int(meter_info["beat_type"])
    sel_bpm = float(meter_info["bpm_for_meter"])
    first_downbeat = float(meter_info["first_downbeat"])
    quarter_bpm = sel_bpm * (4.0 / sel_btype)
    beats_per_bar_quarter = max(1, int(round((sel_bpb * 4) / float(sel_btype))))

    aligned_beats = meter_info.get("aligned_beats")
    src_beats = aligned_beats if (aligned_beats is not None and len(aligned_beats) >= 2) else bt_info["beats"]
    quarter_beats, beat_resample_ratio = resample_beats_to_quarter_pulse(
        beats=src_beats,
        tracked_bpm=float(bt_info["beat_this_bpm"]),
        quarter_bpm=quarter_bpm,
        first_downbeat=first_downbeat,
    )

    bar_map = build_bar_map(
        beats=quarter_beats,
        bpm=sel_bpm,
        beats_per_bar=sel_bpb,
        beat_type=sel_btype,
        first_downbeat=first_downbeat,
        first_note_sec=first_note_sec,
        dur_s=dur_s,
        mode=bpm_info["tempo_mode"],
        grid=int(grid_override or 4),
        phase_shifts=meter_info.get("phase_shifts", []),
    )
    quarter_beats, bar_map, bass_parity_check, post_realign_shifts = realign_bar_map_odd_parity_shifts(
        quarter_beats=quarter_beats,
        bar_map=bar_map,
        bpm=sel_bpm,
        beats_per_bar=sel_bpb,
        beat_type=sel_btype,
        first_downbeat=first_downbeat,
        first_note_sec=first_note_sec,
        dur_s=dur_s,
        mode=bpm_info["tempo_mode"],
        grid=int(grid_override or 4),
        times=feats["times"],
        bass_flux=feats["bass_flux"],
        chroma_flux=feats["chroma_flux"],
        full_flux=feats["full_flux"],
    )
    if post_realign_shifts:
        meter_info["phase_shifts"] = list(meter_info.get("phase_shifts") or []) + post_realign_shifts

    flux_peaks = detect_onset_peak_times(feats["times"], feats["full_flux"])
    pre_tmap = _tempo_map_from_bar_map(bar_map, sel_bpm, sel_bpb, sel_btype, first_downbeat) or TempoMap(
        bpm=sel_bpm,
        beats_per_bar=sel_bpb,
        beat_type=sel_btype,
        first_downbeat=first_downbeat,
        mode=bpm_info["tempo_mode"],
        bar_map=bar_map,
    )
    grid_info = select_quantization_grid(
        onset_times=flux_peaks,
        quarter_bpm=quarter_bpm,
        first_downbeat=first_downbeat,
        beat_type=sel_btype,
        grid_override=grid_override,
        tempo_map=pre_tmap,
    )

    report: dict = {
        "stage": "stage_1_tempo_meter_grid",
        "audio": str(audio_path) if audio_path is not None else "",
        "sample_rate": sr,
        "duration_sec": round(dur_s, 3),
        "first_note_sec": round(first_note_sec, 3),
        "leading_silence_pad_sec": pad_sec,
        "device": device,
        "beat_this": {
            "raw_beat_count": bt_info.get("raw_beat_count", len(bt_info.get("beats", []))),
            "regularized_beat_count": bt_info.get("regularized_beat_count", len(bt_info.get("beats", []))),
            "downbeat_count": bt_info.get("downbeat_count", len(bt_info.get("downbeats", []))),
            "beat_this_bpm": bt_info["beat_this_bpm"],
            "beat_residual_ms": bt_info.get("beat_residual_ms", 0.0),
            "beat_this_bpb": bt_info.get("beat_this_bpb", sel_bpb),
        },
        "calibration": {
            "bpm": sel_bpm,
            "quarter_bpm": round(quarter_bpm, 3),
            "beats_per_bar": sel_bpb,
            "beat_type": sel_btype,
            "first_downbeat": first_downbeat,
            "pickup_sec": bar_map["pickup_sec"],
            "pickup_quarters": bar_map["pickup_quarters"],
            "pickup_reset_to_first_note": bool(meter_info.get("pickup_reset_to_first_note", False)),
            "has_pickup": bool(bar_map["pickup_quarters"] > 0.0),
            "bar1_offset_quarters": 0.0,
            "low_confidence_phase": bool(meter_info.get("low_confidence_phase", False)),
            "needs_human_confirmation": bool(meter_info.get("needs_human_confirmation", False)),
            "confirmation_reason": meter_info.get("confirmation_reason"),
            "repaired_beat_indices": meter_info.get("repaired_beat_indices", []),
            "repaired_beat_details": meter_info.get("repaired_beat_details", []),
            "window_phases": meter_info.get("window_phases", []),
            "phase_shifts": meter_info.get("phase_shifts", []),
            "bass_parity_8bar_check": bass_parity_check,
            "circular_R": bpm_info["circular_R"],
            "max_abs_drift_ms": bpm_info["max_abs_drift_ms"],
            "tempo_mode": bpm_info["tempo_mode"],
            "beat_resample_ratio": beat_resample_ratio,
            "quarter_beat_count": int(len(quarter_beats)),
            "grid": grid_info["grid"],
            "grid_pre_transcription": grid_info,
            "bpm_candidates": bpm_info["candidates"],
            "meter_scores": meter_info["meter_scores"],
        },
        "bar_map": bar_map,
        "tempo_map": {
            "mode": bpm_info["tempo_mode"],
            "first_downbeat": first_downbeat,
            "quarter_bpm": round(quarter_bpm, 3),
            "beats_per_bar": sel_bpb,
            "beat_type": sel_btype,
            "quarter_beats": [round(float(t), 4) for t in quarter_beats],
        },
        "outputs": {},
    }

    if not analyze_only:
        quant_mid_path = out_dir / "score.mid"
        if raw_midi_path is not None and Path(raw_midi_path).is_file():
            raw_mid_p = Path(raw_midi_path)
            tk_notes = read_midi_note_events_sec(raw_mid_p, pad_sec=0.0)
            chosen_engine = engine
        elif transcribe_fn is not None:
            raw_mid_p, tk_notes, chosen_engine = transcribe_fn(
                bpm_info=bpm_info,
                sel_bpb=sel_bpb,
                sel_btype=sel_btype,
                quarter_bpm=quarter_bpm,
                beats_per_bar_quarter=beats_per_bar_quarter,
                first_downbeat=first_downbeat,
                quarter_beats=quarter_beats,
            )
            if isinstance(tk_notes, dict):
                # MuScriptor path already returned tr_out dict directly
                report["transcription_engine"] = chosen_engine
                report["calibration"]["grid"] = tk_notes["grid_refined"]["grid"]
                report["calibration"]["grid_post_transcription"] = tk_notes["grid_refined"]
                report["calibration"]["transcribed_note_onsets"] = tk_notes["note_onset_count"]
                report["outputs"]["score_raw_mid"] = tk_notes["raw_midi"]
                report["outputs"]["score_mid"] = tk_notes["quantized_midi"]
                cal_path = out_dir / "stage1_calibration.json"
                cal_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                return report
        else:
            raw_mid_p = None
            tk_notes = []
            chosen_engine = engine

        if raw_mid_p is not None:
            report["transcription_engine"] = chosen_engine
            note_onsets = np.asarray([n["start_sec"] for n in tk_notes], dtype=np.float64)
            # P0-2 guard: never leave notes more than 1 bar before first_downbeat (tempo-map aware)
            if len(note_onsets) > 0 and downbeat_override is None:
                min_note_t = float(np.min(note_onsets))
                if bpm_info["tempo_mode"] == "tempo-map" and len(quarter_beats) >= 2:
                    min_q = pre_tmap.sec_to_q(min_note_t)
                    if min_q < -float(beats_per_bar_quarter) * 1.05:
                        shift_bars = int(math.floor(-min_q / float(beats_per_bar_quarter)))
                        new_fd = max(0.0, float(pre_tmap.q_to_sec(-shift_bars * float(beats_per_bar_quarter))))
                        first_downbeat = round(new_fd, 4)
                        report["calibration"]["first_downbeat"] = first_downbeat
                        report["tempo_map"]["first_downbeat"] = first_downbeat
                else:
                    bar_s_approx = beats_per_bar_quarter * (60.0 / max(1e-6, quarter_bpm))
                    if min_note_t < first_downbeat - bar_s_approx * 1.05:
                        shift_bars = int(math.floor((first_downbeat - min_note_t) / bar_s_approx))
                        first_downbeat = round(max(0.0, first_downbeat - shift_bars * bar_s_approx), 4)
                        report["calibration"]["first_downbeat"] = first_downbeat
                        report["tempo_map"]["first_downbeat"] = first_downbeat

            bar_map = build_bar_map(
                beats=quarter_beats,
                bpm=sel_bpm,
                beats_per_bar=sel_bpb,
                beat_type=sel_btype,
                first_downbeat=first_downbeat,
                first_note_sec=first_note_sec,
                dur_s=dur_s,
                mode=bpm_info["tempo_mode"],
                grid=int(grid_override or 4),
                phase_shifts=meter_info.get("phase_shifts", []),
            )
            report["bar_map"] = bar_map
            report["calibration"]["pickup_sec"] = bar_map["pickup_sec"]
            report["calibration"]["pickup_quarters"] = bar_map["pickup_quarters"]
            report["calibration"]["bass_parity_8bar_check"] = check_8bar_bass_parity(bar_map, feats["times"], feats["bass_flux"], chroma_flux=feats["chroma_flux"], full_flux=feats["full_flux"])
            tmap_s1 = _tempo_map_from_bar_map(bar_map, sel_bpm, sel_bpb, sel_btype, first_downbeat) or TempoMap(
                bpm=sel_bpm,
                beats_per_bar=sel_bpb,
                beat_type=sel_btype,
                first_downbeat=first_downbeat,
                mode="fixed-tempo",
                bar_map=bar_map,
            )
            grid_refined = select_quantization_grid(
                onset_times=note_onsets,
                quarter_bpm=quarter_bpm,
                first_downbeat=first_downbeat,
                beat_type=sel_btype,
                grid_override=grid_override,
                tempo_map=tmap_s1,
            )
            cc64_events = read_midi_cc64_events_sec(raw_mid_p, pad_sec=0.0) if raw_mid_p.is_file() else []
            pedal_spans_obj = extract_pedal_spans_from_cc64(cc64_events, tmap_s1, dur_s=dur_s)
            pedal_spans_path = out_dir / "pedal_spans.json"
            pedal_spans_path.write_text(json.dumps(pedal_spans_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            q_res = quantize_performance_midi(
                note_events=tk_notes,
                tempo_map=tmap_s1,
                grid=int(grid_refined["grid"]),
                beats_per_bar=sel_bpb,
                beat_type=sel_btype,
                out_mid=quant_mid_path,
                trim_leading_bars=True,
                cc64_events=cc64_events,
            )
            report["calibration"]["has_pickup"] = bool(q_res["has_pickup"])
            report["calibration"]["bar1_offset_quarters"] = float(q_res.get("bar1_offset_quarters", 0.0))
            report["calibration"]["cc64_down_ratio"] = float(pedal_spans_obj["cc64_down_ratio"])
            report["calibration"]["pedal_span_count"] = int(pedal_spans_obj["span_count"])
            report["calibration"]["grid"] = grid_refined["grid"]
            report["calibration"]["grid_post_transcription"] = grid_refined
            report["calibration"]["transcribed_note_onsets"] = int(len(note_onsets))
            report["outputs"]["pedal_spans_json"] = str(pedal_spans_path)
            report["outputs"]["score_raw_mid"] = str(raw_mid_p)
            report["outputs"]["score_mid"] = str(quant_mid_path)

    cal_path = out_dir / "stage1_calibration.json"
    cal_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(
        description="Stage 1: beat_this + circular BPM/meter/downbeat/grid calibration + MuScriptor baseline MIDI/MusicXML"
    )
    ap.add_argument("--audio", required=True, help="Input solo piano audio (WAV/MP3/FLAC)")
    ap.add_argument("--out-dir", required=True, help="Output directory for calibration JSON, score.mid, score.musicxml")
    ap.add_argument("--triage", default=None, help="Optional Stage 0 audio_triage.json (auto-triggers 2s leading silence guard)")
    ap.add_argument("--config", default=None, help="Optional config.json path")
    ap.add_argument("--engine", default="auto", choices=("auto", "transkun", "muscriptor"), help="Transcription engine (auto prefers MIT TransKun v2, falls back to MuScriptor)")
    ap.add_argument("--model", default=None, help="Optional model weight path/dir/name (TransKun .pt or MuScriptor model dir)")
    ap.add_argument("--instruments", default="acoustic_piano", help="Comma-separated MuScriptor instrument names (empty/'all' disables filter)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--mode", default="auto", choices=("auto", "fixed-tempo", "tempo-map"))
    ap.add_argument("--bpm", type=float, default=None, help="Manual beat-unit BPM override")
    ap.add_argument("--beats-per-bar", type=int, default=None, help="Manual beats-per-bar override (e.g. 3, 4, 6)")
    ap.add_argument("--beat-type", type=int, default=None, choices=(4, 8), help="Manual time-signature denominator (4 or 8)")
    ap.add_argument("--first-downbeat", type=float, default=None, help="Manual Bar 1 downbeat timestamp in seconds")
    ap.add_argument("--grid", type=int, default=None, choices=(2, 3, 4), help="Manual quantization subdivisions per quarter note")
    ap.add_argument("--pad-leading-silence", type=float, default=-1.0, help="Seconds of leading silence before transcription (-1=auto 2.0s if first_note<0.15s, 0=off)")
    ap.add_argument("--musescore", default=None, help="Optional MuseScore 4 binary path")
    ap.add_argument("--analyze-only", action="store_true", help="Run beat_this + calibration only (skip MuScriptor & MusicXML)")
    ap.add_argument("--skip-musicxml", action="store_true", help="Skip MuseScore baseline MusicXML export")
    args = ap.parse_args()

    plugin_root = find_plugin_root()
    cfg = load_config(plugin_root, args.config)
    apply_cache_env(plugin_root, cfg)

    audio_path = Path(args.audio).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    mono, sr = load_audio_mono(audio_path)
    dur_s = len(mono) / float(sr)

    feats = extract_onset_features(mono, sr)
    first_note_sec = float(feats["first_note_sec"])
    if args.triage and Path(args.triage).is_file():
        triage = json.loads(Path(args.triage).read_text(encoding="utf-8"))
        rec_name = triage.get("recommended_filename")
        cand = next((c for c in triage.get("candidates", []) if c.get("filename") == rec_name), None)
        if cand and "first_note_sec" in cand:
            first_note_sec = float(cand["first_note_sec"])

    pad_sec = (2.0 if first_note_sec < 0.15 else 0.0) if args.pad_leading_silence < 0 else max(0.0, float(args.pad_leading_silence))

    print(f"[Stage 1] Running beat_this on {audio_path.name} (sr={sr}, dur={dur_s:.2f}s, device={device})...")
    bt_info = run_beat_this(mono, sr, device=device)

    def _cli_transcribe(
        *,
        bpm_info: dict,
        sel_bpb: int,
        sel_btype: int,
        quarter_bpm: float,
        beats_per_bar_quarter: int,
        first_downbeat: float,
        quarter_beats: np.ndarray,
    ):
        chosen_engine = resolve_transcription_engine(args.engine)
        if chosen_engine == "transkun":
            print(
                f"[Stage 1] Running TransKun v2 (MIT, zero-HF-login, device={device}, "
                f"pad={pad_sec:.1f}s, mode={bpm_info['tempo_mode']})..."
            )
            raw_mid_path = out_dir / "score_raw.mid"
            tk_notes = run_transkun_transcribe(
                audio_path=audio_path,
                out_raw_mid=raw_mid_path,
                device=device,
                pad_sec=pad_sec,
                weight_path=args.model,
            )
            return raw_mid_path, tk_notes, chosen_engine
        inst_raw = (args.instruments or "").strip()
        instruments = None if (not inst_raw or inst_raw.lower() == "all") else [x.strip() for x in inst_raw.split(",") if x.strip()]
        weights_path = resolve_muscriptor_weights(plugin_root, cfg, args.model)
        print(
            f"[Stage 1] Running MuScriptor (weights={weights_path or 'HF default'}, "
            f"instruments={instruments or 'auto'}, pad={pad_sec:.1f}s, mode={bpm_info['tempo_mode']})..."
        )
        tr_out = transcribe_with_muscriptor(
            audio_path=audio_path,
            weights_path=weights_path,
            device=device,
            instruments=instruments,
            pad_sec=pad_sec,
            quarter_bpm=quarter_bpm,
            beats_per_bar_quarter=beats_per_bar_quarter,
            first_downbeat=first_downbeat,
            beats_array=quarter_beats,
            tempo_mode=bpm_info["tempo_mode"],
            grid_override=args.grid,
            beat_type=sel_btype,
            out_dir=out_dir,
        )
        return Path(tr_out["raw_midi"]), tr_out, chosen_engine

    report = calibrate_and_quantize_stage1(
        feats=feats,
        dur_s=dur_s,
        first_note_sec=first_note_sec,
        bt_info=bt_info,
        out_dir=out_dir,
        audio_path=audio_path,
        sr=sr,
        pad_sec=pad_sec,
        device=device,
        bpm_override=args.bpm,
        mode_arg=args.mode,
        bpb_override=args.beats_per_bar,
        beat_type_override=args.beat_type,
        downbeat_override=args.first_downbeat,
        grid_override=args.grid,
        analyze_only=args.analyze_only,
        engine=args.engine,
        transcribe_fn=_cli_transcribe,
    )
    sel_bpm = float(report["calibration"]["bpm"])
    sel_bpb = int(report["calibration"]["beats_per_bar"])
    sel_btype = int(report["calibration"]["beat_type"])
    first_downbeat = float(report["calibration"]["first_downbeat"])

    if not args.analyze_only:
        tr_out = {"quantized_midi": report["outputs"]["score_mid"]}
        if not args.skip_musicxml:
            ms = find_musescore(args.musescore, cfg)
            if not ms:
                raise FileNotFoundError(
                    "MuseScore 4 binary not found for baseline MusicXML export; "
                    "pass --musescore, set MUSCRIPTOR_MUSESCORE, or pass --skip-musicxml."
                )
            xml_path = export_baseline_musicxml(Path(tr_out["quantized_midi"]), out_dir / "score.musicxml", ms)
            report["outputs"]["score_musicxml"] = str(xml_path)

    final_grid = report["calibration"]["grid"]
    cal_path = out_dir / "stage1_calibration.json"
    baseline_xml = out_dir / "score.musicxml"
    baseline_mid = out_dir / "score.mid"
    pitch_audit_out = out_dir.parent / "analysis" / "pitch_audit.json"
    study_xml = out_dir.parent / "score" / "score_learning.musicxml"
    study_pdf = out_dir.parent / "score" / "score_learning.pdf"
    report["next_commands"] = {
        "stage2_pitch_audit": (
            f'python skills/piano-score-studio/scripts/stage2_pitch_audit.py '
            f'--audio "{audio_path}" --xml "{baseline_xml}" '
            f'--bpm {sel_bpm} --beats-per-bar {sel_bpb} --beat-type {sel_btype} '
            f'--first-downbeat {first_downbeat} --stage1-cal "{cal_path}" '
            f'--out "{pitch_audit_out}"'
        ),
        "stage3_engrave": (
            f'python skills/piano-score-studio/scripts/stage3_engrave_study_score.py '
            f'--midi "{baseline_mid}" --audio "{audio_path}" '
            f'--bpm {sel_bpm} --beats-per-bar {sel_bpb} --beat-type {sel_btype} '
            f'--grid {final_grid} --first-downbeat {first_downbeat} --stage1-cal "{cal_path}" '
            f'--out-xml "{study_xml}" --out-pdf "{study_pdf}"'
        ),
    }
    cal_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Stage 1 Complete: BPM={sel_bpm} ({sel_bpb}/{sel_btype}), downbeat={first_downbeat:.3f}s, "
        f"|R|={report['calibration']['circular_R']:.3f}, drift={report['calibration']['max_abs_drift_ms']:.1f}ms "
        f"({report['calibration']['tempo_mode']}), grid={final_grid} -> {cal_path}"
    )


if __name__ == "__main__":
    main()
