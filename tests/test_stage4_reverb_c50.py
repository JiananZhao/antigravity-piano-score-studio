"""PR #22 Unit Tests: Decoupled RT60 estimation, closed-loop C50 wet_mix search, and 200 Hz wet HPF."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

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


def test_release_windows_detected() -> None:
    """PR #22: find_clean_release_windows returns 2 clean pedal-release gaps and skips 1 held-note gap."""
    am = _load_script("audio_match.py")
    notes = [
        {"st": 0.5, "et": 1.8},  # released before CC64 up @ 2.0
        {"st": 3.0, "et": 4.9},  # STILL HELD across CC64 up @ 4.0 -> must be skipped!
        {"st": 5.5, "et": 6.8},  # released before CC64 up @ 7.0
        {"st": 8.2, "et": 9.0},
    ]
    cc64 = [
        (0.4, 127), (2.0, 0),   # clean gap 2.0..3.0 (1.0s)
        (2.9, 127), (4.0, 0),   # held note -> skip!
        (5.4, 127), (7.0, 0),   # clean gap 7.0..8.2 (1.2s)
        (8.1, 127),
    ]
    wins = am.find_clean_release_windows(notes, cc64, min_gap=0.5)
    assert len(wins) == 2
    assert abs(wins[0][0] - 2.0) < 1e-3 and abs(wins[1][0] - 7.0) < 1e-3


def test_room_rt60_from_release_windows() -> None:
    """PR #22: estimate_room_rt60 recovers RT60=2.5s within 20% from 3 clean release windows."""
    am = _load_script("audio_match.py")
    sr = 24000
    rng = np.random.default_rng(31)
    dur_s = 12.0
    n_tot = int(sr * dur_s)
    dry = np.zeros((n_tot, 2), dtype=np.float64)
    # 3 short damped bursts ending at t=1.0, 5.0, 9.0 with fast 0.25s dry decay
    windows = []
    for t_rel in (1.0, 5.0, 9.0):
        i0 = int((t_rel - 0.3) * sr)
        i1 = int((t_rel + 0.5) * sr)
        t_loc = np.arange(i1 - i0) / float(sr)
        env = np.where(t_loc < 0.3, 1.0, np.exp(-6.9078 * (t_loc - 0.3) / 0.25))
        dry[i0:i1] += rng.standard_normal((i1 - i0, 2)) * env[:, None] * 0.2
        windows.append((t_rel, t_rel + 2.5))

    # Convolve dry with synthetic RT60=2.5s exponential noise IR
    rt_true = 2.5
    ir_len = int(sr * 3.0)
    t_ir = np.arange(ir_len) / float(sr)
    ir = rng.standard_normal((ir_len, 2)) * np.exp(-6.9078 * t_ir / rt_true)[:, None]
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-12
    n_fft = 1 << (n_tot + ir_len - 1).bit_length()
    orig = np.zeros_like(dry)
    for ch in range(2):
        orig[:, ch] = np.fft.irfft(np.fft.rfft(dry[:, ch], n=n_fft) * np.fft.rfft(ir[:, ch], n=n_fft), n=n_fft)[:n_tot]

    rt_est = am.estimate_room_rt60(orig, dry, sr, windows, band=(300.0, 2000.0))
    assert rt_est is not None
    assert abs(rt_est - rt_true) / rt_true <= 0.20


def test_ending_diff_no_extra_reverb() -> None:
    """PR #22: When orig and dry decay at the same speed at the ending, fallback uses rt60=1.5 (ending_diff)."""
    am = _load_script("audio_match.py")
    sr = 24000
    rng = np.random.default_rng(37)
    t = np.arange(sr * 4, dtype=np.float64) / sr
    sig = rng.standard_normal((len(t), 2)) * np.exp(-6.9078 * t / 4.0)[:, None]
    rt_used, source, _, _ = am.estimate_rt60_ending_diff(sig, sig, sr, sr, 0.0, 3.8)
    assert source == "ending_diff"
    assert abs(rt_used - 1.5) < 1e-6


def test_c50_closed_loop_recovers_wet() -> None:
    """PR #22: Closed-loop C50 search recovers w=0.15 within +/-0.03 when orig = dry + 0.15*wet."""
    am = _load_script("audio_match.py")
    s4 = _load_script("stage4_render_calibrated.py")
    sr = 24000
    rng = np.random.default_rng(41)
    n_tot = int(sr * 10.0)
    dry = np.zeros((n_tot, 2), dtype=np.float64)
    onsets = [0.5 + i * 0.9 for i in range(10)]
    for tc in onsets:
        i0 = int(tc * sr)
        i1 = i0 + int(0.08 * sr)
        t_loc = np.arange(i1 - i0) / float(sr)
        dry[i0:i1] += rng.standard_normal((i1 - i0, 2)) * np.exp(-t_loc / 0.025)[:, None] * 0.3

    wet = s4.compute_natural_hall_wet(dry, sr, rt60_sec=2.0, wet_hp_hz=200.0, wet_lp_hz=2600.0)
    w_true = 0.15
    orig = float(np.sqrt(1.0 - w_true * w_true)) * dry + w_true * wet
    c50_orig = am.c50_db(orig, sr, onsets)
    w_found, _, _ = am.search_optimal_wet_mix(dry, wet, sr, onsets, c50_orig, cc64_down_ratio=0.0)
    assert abs(w_found - w_true) <= 0.03


def test_c50_dry_already_wet() -> None:
    """PR #22: When dry is already wetter (lower C50) than orig, wet_mix clamps to 0.06."""
    am = _load_script("audio_match.py")
    s4 = _load_script("stage4_render_calibrated.py")
    sr = 24000
    rng = np.random.default_rng(43)
    n_tot = int(sr * 6.0)
    sig = np.zeros((n_tot, 2), dtype=np.float64)
    onsets = [0.5 + i * 0.6 for i in range(8)]
    for tc in onsets:
        i0 = int(tc * sr)
        i1 = i0 + int(0.30 * sr)
        sig[i0:i1] += rng.standard_normal((i1 - i0, 2)) * 0.2
    wet = s4.compute_natural_hall_wet(sig, sr, rt60_sec=2.0)
    c50_dry = am.c50_db(sig, sr, onsets)
    # Pretend orig is crisper (higher C50) than dry
    w_found, _, _ = am.search_optimal_wet_mix(sig, wet, sr, onsets, c50_orig_db=c50_dry + 4.0)
    assert abs(w_found - 0.06) < 1e-6


def test_c50_high_pedal_cap() -> None:
    """PR #22: When cc64_down_ratio = 0.9 and orig is very wet, searched w is capped at <= 0.20."""
    am = _load_script("audio_match.py")
    s4 = _load_script("stage4_render_calibrated.py")
    sr = 24000
    rng = np.random.default_rng(47)
    n_tot = int(sr * 6.0)
    dry = np.zeros((n_tot, 2), dtype=np.float64)
    onsets = [0.5 + i * 0.6 for i in range(8)]
    for tc in onsets:
        i0 = int(tc * sr)
        i1 = i0 + int(0.06 * sr)
        dry[i0:i1] += rng.standard_normal((i1 - i0, 2)) * 0.3
    wet = s4.compute_natural_hall_wet(dry, sr, rt60_sec=2.5)
    # Very wet orig (C50 = -6 dB) with 90% pedal usage
    w_found, _, _ = am.search_optimal_wet_mix(dry, wet, sr, onsets, c50_orig_db=-6.0, cc64_down_ratio=0.9)
    assert w_found <= 0.20


def test_wet_highpass_200hz() -> None:
    """PR #22: Wet-only hall impulse response attenuates 100 Hz band by >= 15 dB relative to 1 kHz band."""
    s4 = _load_script("stage4_render_calibrated.py")
    sr = 48000
    imp = np.zeros((sr * 2, 2), dtype=np.float64)
    imp[100, :] = 1.0
    wet = s4.compute_natural_hall_wet(imp, sr, rt60_sec=2.0, wet_hp_hz=200.0, wet_lp_hz=2600.0)
    n_fft = 1 << (len(wet) - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    psd = 0.5 * (np.abs(np.fft.rfft(wet[:, 0], n=n_fft)) ** 2 + np.abs(np.fft.rfft(wet[:, 1], n=n_fft)) ** 2)
    e_100 = float(np.mean(psd[(freqs >= 80.0) & (freqs <= 120.0)]))
    e_1k = float(np.mean(psd[(freqs >= 850.0) & (freqs <= 1150.0)]))
    diff_db = 10.0 * float(np.log10(max(e_1k, 1e-18) / max(e_100, 1e-18)))
    assert diff_db >= 15.0, f"Expected >= 15 dB attenuation at 100 Hz vs 1 kHz, got {diff_db:.2f} dB"
