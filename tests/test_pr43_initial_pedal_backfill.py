"""PR #43 regression tests: Stage 4 Initial Sustain Pedal Backfill.

Covers:
1. Positive case (arpeggio intro with delayed first CC64=127): verifies CC64=127 backfills to
   ~t_earliest_on - 0.015s, redundant original CC64=127 is removed, and intro notes are covered.
2. Stereo out-of-phase immunity (L = -R, mono sum == 0): verifies stereo non-cancelling power
   spectrum detects opening resonance accurately.
3. Negative case 1 (dry staccato intro): notes decay > 22 dB after release -> no backfill.
4. Negative case 2 (harmony change before first pedal): earlier bass note decays > 18 dB when
   new harmony enters -> backfills only to the new harmony onset, never muddying prior harmony.
5. Negative case 3 (dry/unpedaled piece with cc64_down_ratio < 0.25): skipped cleanly.
6. Stage 4 pipeline wiring check: backfill runs before closed-loop velocity calibration and logs
   `initial_pedal_backfilled_sec` and `initial_pedal_backfill_notes` in the render report.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
for _mod in ("soundfile", "mido"):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            sys.modules[_mod] = types.ModuleType(_mod)

import initial_pedal_backfill as ipb


def _synth_piano_note(
    sr: int,
    t_arr: np.ndarray,
    t0: float,
    decay_tau: float,
    midi: int,
    amp: float = 0.30,
    hard_stop_at: float | None = None,
) -> np.ndarray:
    """Synthesize a piano-like decaying tone with optional damper cutoff."""
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    sig = np.zeros_like(t_arr)
    mask = t_arr >= t0
    if hard_stop_at is not None:
        mask &= t_arr < (hard_stop_at + 0.03)
    if not np.any(mask):
        return sig
    tau = t_arr[mask] - t0
    env = np.minimum(1.0, tau / 0.008) * np.exp(-tau / max(0.02, decay_tau))
    if hard_stop_at is not None:
        damp = np.where(
            t_arr[mask] >= hard_stop_at,
            np.exp(-(t_arr[mask] - hard_stop_at) / 0.006),
            1.0,
        )
        env = env * damp
    sig[mask] = amp * env * (
        0.78 * np.sin(2.0 * np.pi * f0 * tau)
        + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0 * tau)
    )
    return sig


def test_initial_pedal_backfill_positive_arpeggio_and_out_of_phase_stereo():
    """Arpeggio intro (1.19s C3/G3/D4 resonating to 3.5s+, delayed CC64=127 @ 2.193s)
    must backfill CC64=127 to ~1.178s even under 100% out-of-phase stereo (L = -R).
    """
    sr = 24000
    dur = 6.0
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(43)
    mono = rng.normal(0.0, 1e-4, size=len(t))

    # Sustained Cm9 arpeggio resonance matching Ashbound Lullaby opening pattern
    for t0, midi, amp in [
        (1.190, 75, 0.22),  # Eb5
        (1.193, 48, 0.35),  # C3
        (1.470, 55, 0.32),  # G3
        (1.726, 62, 0.28),  # D4
        (1.930, 63, 0.26),  # Eb4
        (2.171, 67, 0.25),  # G4
    ]:
        mono += _synth_piano_note(sr, t, t0, decay_tau=2.2, midi=midi, amp=amp)

    # Pure out-of-phase stereo: L = +mono, R = -mono (mono downmix cancels identically to 0!)
    stereo_inv = np.stack([mono, -mono], axis=1)
    assert float(np.max(np.abs(stereo_inv.mean(axis=1)))) < 1e-12

    notes = [
        {"st": 1.190, "et": 2.171, "pitch": 75, "staff": 1, "calc_vel": 50},
        {"st": 1.193, "et": 1.428, "pitch": 48, "staff": 2, "calc_vel": 38},
        {"st": 1.470, "et": 1.729, "pitch": 55, "staff": 2, "calc_vel": 39},
        {"st": 1.726, "et": 1.950, "pitch": 62, "staff": 2, "calc_vel": 54},
        {"st": 1.930, "et": 2.287, "pitch": 63, "staff": 1, "calc_vel": 55},
        {"st": 2.171, "et": 2.379, "pitch": 67, "staff": 1, "calc_vel": 67},
    ]
    rate = 48000
    real_pedals = [
        {"sample": int(round(2.193 * rate)), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(round(5.050 * rate)), "channel": 1, "controller": 64, "value": 0},
        {"sample": int(round(5.095 * rate)), "channel": 1, "controller": 64, "value": 127},
    ]

    bf_sec, bf_notes = ipb.backfill_initial_sustain_pedal(
        notes, real_pedals, stereo_inv, sr, orig_dur_sec=dur, rate=rate
    )
    assert bf_sec > 0.95, f"Expected ~1.015s initial pedal backfill, got {bf_sec}"
    assert bf_notes >= 4, f"Expected >=4 intro notes covered, got {bf_notes}"

    cc64_times = [(round(c["sample"] / float(rate), 3), c["value"]) for c in real_pedals if c["controller"] == 64]
    assert cc64_times[0][1] == 127
    assert 1.16 <= cc64_times[0][0] <= 1.20, f"Expected first CC64=127 near 1.178s, got {cc64_times}"
    # Redundant 2.193s CC64=127 must be removed; later 5.050s/5.095s re-pedal preserved
    assert all(abs(t_c - 2.193) > 0.05 for t_c, _ in cc64_times), f"Redundant 2.193s CC64 not removed: {cc64_times}"
    assert (5.050, 0) in cc64_times and (5.095, 127) in cc64_times


def test_initial_pedal_backfill_negative_dry_staccato_intro():
    """Genuine dry/staccato intro (notes decay > 22 dB within 0.15s after release) must NOT backfill."""
    sr = 24000
    dur = 6.0
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(101)
    audio = rng.normal(0.0, 1e-4, size=(len(t), 2))

    # Crisp staccato notes damped immediately at key release
    for t0, t_off, midi in [
        (0.50, 0.62, 48),  # C3 staccato
        (0.90, 1.02, 55),  # G3 staccato
        (1.30, 1.42, 60),  # C4 staccato
    ]:
        sig = _synth_piano_note(sr, t, t0, decay_tau=0.5, midi=midi, amp=0.35, hard_stop_at=t_off)
        audio[:, 0] += sig
        audio[:, 1] += sig

    notes = [
        {"st": 0.50, "et": 0.62, "pitch": 48, "staff": 2, "calc_vel": 68},
        {"st": 0.90, "et": 1.02, "pitch": 55, "staff": 2, "calc_vel": 68},
        {"st": 1.30, "et": 1.42, "pitch": 60, "staff": 1, "calc_vel": 70},
        {"st": 2.00, "et": 3.50, "pitch": 53, "staff": 2, "calc_vel": 72},
    ]
    rate = 48000
    real_pedals = [
        {"sample": int(round(2.00 * rate)), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(round(5.50 * rate)), "channel": 1, "controller": 64, "value": 0},
    ]
    orig_snapshot = [dict(c) for c in real_pedals]

    bf_sec, bf_notes = ipb.backfill_initial_sustain_pedal(
        notes, real_pedals, audio, sr, orig_dur_sec=dur, rate=rate
    )
    assert bf_sec == 0.0 and bf_notes == 0, f"Dry staccato intro must NOT backfill, got ({bf_sec}, {bf_notes})"
    assert real_pedals == orig_snapshot


def test_initial_pedal_backfill_negative_harmony_change_stops_at_new_bass():
    """0.5s C3 decays away before harmony changes to sustained 1.5s G2 (CC64=127 @ 2.2s):
    must backfill ONLY to ~1.485s (G2), NOT to 0.5s (C3).
    """
    sr = 24000
    dur = 6.0
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(202)
    audio = rng.normal(0.0, 1e-4, size=(len(t), 2))

    # 0.50s C3: resonates briefly past 0.70s release, then cleanly damped at 1.45s before harmony change
    sig_c3 = _synth_piano_note(sr, t, 0.50, decay_tau=1.2, midi=48, amp=0.35, hard_stop_at=1.45)
    # 1.50s G2: new harmony, sustained continuously through 2.20s+
    sig_g2 = _synth_piano_note(sr, t, 1.50, decay_tau=2.5, midi=43, amp=0.35)
    audio[:, 0] += sig_c3 + sig_g2
    audio[:, 1] += sig_c3 + sig_g2

    notes = [
        {"st": 0.50, "et": 0.70, "pitch": 48, "staff": 2, "calc_vel": 65},
        {"st": 1.50, "et": 1.75, "pitch": 43, "staff": 2, "calc_vel": 68},
        {"st": 2.20, "et": 3.00, "pitch": 55, "staff": 1, "calc_vel": 70},
    ]
    rate = 48000
    real_pedals = [
        {"sample": int(round(2.20 * rate)), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(round(5.50 * rate)), "channel": 1, "controller": 64, "value": 0},
    ]

    bf_sec, bf_notes = ipb.backfill_initial_sustain_pedal(
        notes, real_pedals, audio, sr, orig_dur_sec=dur, rate=rate
    )
    assert bf_sec > 0.60, f"Expected backfill to G2 @ ~1.485s, got bf_sec={bf_sec}"
    first_t = real_pedals[0]["sample"] / float(rate)
    assert 1.45 <= first_t <= 1.52, f"Pedal must stop at harmony change G2 (~1.485s), not C3 (0.5s); got {first_t:.3f}s"
    assert bf_notes == 1


def test_initial_pedal_backfill_skips_low_pedal_ratio_piece():
    """Dry piece with cc64_down_ratio < 0.25 must never trigger initial pedal backfill."""
    sr = 24000
    dur = 20.0
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    audio = np.zeros((len(t), 2), dtype=np.float64)
    sig = _synth_piano_note(sr, t, 1.0, decay_tau=2.5, midi=48, amp=0.35)
    audio[:, 0] += sig
    audio[:, 1] += sig

    notes = [{"st": 1.0, "et": 1.25, "pitch": 48, "staff": 2, "calc_vel": 65}]
    rate = 48000
    # Pedal only down for 1.0s out of 20.0s -> ratio = 0.05 < 0.25
    real_pedals = [
        {"sample": int(round(2.0 * rate)), "channel": 1, "controller": 64, "value": 127},
        {"sample": int(round(3.0 * rate)), "channel": 1, "controller": 64, "value": 0},
    ]
    bf_sec, bf_notes = ipb.backfill_initial_sustain_pedal(
        notes, real_pedals, audio, sr, orig_dur_sec=dur, rate=rate
    )
    assert bf_sec == 0.0 and bf_notes == 0


def test_stage4_wiring_backfill_precedes_closed_loop_and_logs_report_fields():
    """Verify stage4_render_calibrated.py invokes backfill before closed-loop calibration and logs metrics."""
    s4_src = (SCRIPTS_DIR / "stage4_render_calibrated.py").read_text(encoding="utf-8")
    idx_bf = s4_src.find("backfill_initial_sustain_pedal(")
    idx_cl = s4_src.find("closed_loop_velocity_calibration(")
    assert idx_bf != -1 and idx_cl != -1 and idx_bf < idx_cl, (
        "backfill_initial_sustain_pedal must run before closed_loop_velocity_calibration"
    )
    assert '"initial_pedal_backfilled_sec"' in s4_src
    assert '"initial_pedal_backfill_notes"' in s4_src


if __name__ == "__main__":
    for fn in [
        test_initial_pedal_backfill_positive_arpeggio_and_out_of_phase_stereo,
        test_initial_pedal_backfill_negative_dry_staccato_intro,
        test_initial_pedal_backfill_negative_harmony_change_stops_at_new_bass,
        test_initial_pedal_backfill_skips_low_pedal_ratio_piece,
        test_stage4_wiring_backfill_precedes_closed_loop_and_logs_report_fields,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL PR #43 INITIAL PEDAL BACKFILL TESTS PASSED!")
