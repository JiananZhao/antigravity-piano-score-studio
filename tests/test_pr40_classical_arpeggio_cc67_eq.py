"""PR #40 regression tests: classical arpeggio overlap guard, CC67 una-corda sanitizer,
zero-padded apply_eq_fft, classical_romantic brittle-spike guard, and classical style detection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "piano-score-studio" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from audio_match import apply_eq_fft
from pedal_and_velocity import (
    sanitize_soft_pedal_events,
    shape_arpeggio_clusters,
)
from style_analyzer import classify_style_profile, extract_musical_dna


def test_shape_arpeggio_clusters_skips_classical_scale_runs_and_shapes_rolled_chords() -> None:
    # 1. Fast classical 16th-note legato scale run (non-overlapping tail + stepwise intervals):
    #    MUST NOT be warped by shape_arpeggio_clusters().
    scale_run = [
        {"st": 1.000, "et": 1.090, "pitch": 67, "staff": 1, "calc_vel": 68},
        {"st": 1.080, "et": 1.170, "pitch": 69, "staff": 1, "calc_vel": 70},
        {"st": 1.160, "et": 1.250, "pitch": 70, "staff": 1, "calc_vel": 72},
        {"st": 1.240, "et": 1.350, "pitch": 72, "staff": 1, "calc_vel": 74},
    ]
    orig_sts = [n["st"] for n in scale_run]
    orig_vels = [n["calc_vel"] for n in scale_run]
    c_cnt, n_cnt = shape_arpeggio_clusters(scale_run, rh_cap=98, lh_cap=96)
    assert c_cnt == 0
    assert n_cnt == 0
    assert [n["st"] for n in scale_run] == orig_sts
    assert [n["calc_vel"] for n in scale_run] == orig_vels

    # 2. Fast broken-chord staccato run (wide intervals, but notes do NOT sustain/overlap final onset):
    #    MUST NOT be warped.
    staccato_arpeggio = [
        {"st": 2.000, "et": 2.050, "pitch": 55, "staff": 2, "calc_vel": 68},
        {"st": 2.080, "et": 2.130, "pitch": 62, "staff": 1, "calc_vel": 70},
        {"st": 2.160, "et": 2.210, "pitch": 67, "staff": 1, "calc_vel": 72},
        {"st": 2.240, "et": 2.300, "pitch": 74, "staff": 1, "calc_vel": 74},
    ]
    c_stac, n_stac = shape_arpeggio_clusters(staccato_arpeggio, rh_cap=98, lh_cap=96)
    assert c_stac == 0
    assert n_stac == 0

    # 3. Genuine rolled chord (wide chordal intervals AND earlier notes sustain past final onset):
    #    MUST still be shaped cleanly.
    rolled = [
        {"st": 4.000, "et": 4.650, "pitch": 48, "staff": 2, "calc_vel": 66},
        {"st": 4.020, "et": 4.650, "pitch": 55, "staff": 2, "calc_vel": 82},
        {"st": 4.100, "et": 4.650, "pitch": 60, "staff": 1, "calc_vel": 79},
        {"st": 4.140, "et": 4.800, "pitch": 64, "staff": 1, "calc_vel": 70},
    ]
    c_roll, n_roll = shape_arpeggio_clusters(rolled, rh_cap=98, lh_cap=96)
    assert c_roll == 1
    assert n_roll == 4
    assert rolled[1]["calc_vel"] < 76
    assert rolled[3]["calc_vel"] > max(rolled[1]["calc_vel"], rolled[2]["calc_vel"])


def test_sanitize_soft_pedal_events_filters_hallucinations_and_keeps_real_una_corda() -> None:
    rate = 48000
    # Case A: Global recording-EQ false positive (>50% CC67 coverage on an energetic allegro, median vel=68)
    loud_notes = [
        {"st": float(i) * 0.5, "et": float(i) * 0.5 + 0.45, "pitch": 64, "staff": 1, "calc_vel": 68}
        for i in range(20)
    ]
    raw_spans = [(0.5, 4.0), (4.5, 8.0)]  # 7.0s / 10.0s = 0.70
    raw_events = [
        {"sample": int(a * rate), "channel": 1, "controller": 67, "value": 127}
        for a, _ in raw_spans
    ] + [
        {"sample": int(b * rate), "channel": 1, "controller": 67, "value": 0}
        for _, b in raw_spans
    ]
    ev_a, sp_a, stats_a = sanitize_soft_pedal_events(raw_events, raw_spans, loud_notes, orig_dur_sec=10.0, rate=rate)
    assert ev_a == []
    assert sp_a == []
    assert stats_a["global_suppressed"] is True
    assert stats_a["clean_soft_ratio"] == 0.0

    # Case B: Mixed genuine soft passage (vel=46) + micro-flicker (0.15s) + loud false span (vel=84)
    mixed_notes = [
        {"st": 1.0, "et": 2.5, "pitch": 67, "staff": 1, "calc_vel": 46},  # real pp/p passage
        {"st": 4.0, "et": 5.5, "pitch": 67, "staff": 1, "calc_vel": 84},  # loud f passage
        {"st": 7.0, "et": 9.0, "pitch": 60, "staff": 1, "calc_vel": 66},  # normal mf passage
    ]
    mixed_spans = [(1.0, 2.5), (3.0, 3.15), (4.0, 5.5)]  # 3.15s / 10.0s = 0.315 (< 0.50 global cap)
    mixed_events = [{"sample": 48000, "channel": 1, "controller": 67, "value": 127}]
    ev_b, sp_b, stats_b = sanitize_soft_pedal_events(mixed_events, mixed_spans, mixed_notes, orig_dur_sec=10.0, rate=rate)
    assert sp_b == [(1.0, 2.5)]
    assert len(ev_b) == 2
    assert stats_b["global_suppressed"] is False
    assert stats_b["kept_spans"] == 1
    assert stats_b["dropped_spans"] == 2


def test_apply_eq_fft_no_circular_wraparound_bleed_into_silence() -> None:
    sr = 48000
    n = sr * 2  # 2 seconds
    sig = np.zeros((n, 2), dtype=np.float64)
    # Leading 1.0s is pure silence; loud 440 Hz tone near track end (1.7s..2.0s)
    t_tail = np.arange(int(0.3 * sr), dtype=np.float64) / sr
    tone = 0.8 * np.sin(2.0 * np.pi * 440.0 * t_tail)
    sig[-len(tone):, 0] = tone
    sig[-len(tone):, 1] = tone

    bands = np.array([50.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0], dtype=np.float64)
    gains = np.array([-3.0, -1.5, 0.0, 2.5, 3.0, 1.5, -2.0, -4.0], dtype=np.float64)
    out = apply_eq_fft(sig, sr, bands, gains)
    assert out.shape == sig.shape
    # First 0.25s must stay near digital silence (no circular tail wrap-around)
    lead_peak = float(np.max(np.abs(out[: int(0.25 * sr)])))
    assert lead_peak < 1e-4, f"Detected circular FFT EQ bleed at t=0: peak={lead_peak:.6f}"


def test_classical_romantic_profile_guards_and_steady_sonata_classification() -> None:
    prof = json.loads((ROOT / "skills" / "piano-score-studio" / "profiles" / "classical_romantic.json").read_text(encoding="utf-8"))
    dyn = prof["dynamics"]
    assert dyn["rh_ceiling_vel"] <= 108
    assert dyn["high_register_start_midi"] <= 82
    assert dyn["high_register_vel_cap"] <= 104
    assert dyn["melody_phrase_spike_start_midi"] == 64
    assert dyn["bass_register_end_midi"] == 48
    assert dyn["bass_register_vel_cap"] <= 94

    # Steady-tempo 6/8 classical sonata allegro (exact DNA profile of Piano Sonata No.1 Mov01)
    sonata_dna = {
        "tempo_cv": 0.0,
        "subdivision_density": 0.5579,
        "syncopation_index": 0.6935,
        "chromaticism_rate": 0.1903,
        "polyphony_independence": 0.0508,
        "swing_ratio": 1.0,
        "mean_notes_per_beat": 5.319,
    }
    prof_id, _, scores, _ = classify_style_profile(sonata_dna)
    assert prof_id == "classical_romantic", f"Expected classical_romantic, got {prof_id}: {scores}"

    # Verify canonical Pop Ballad still classifies cleanly as pop_ballad
    pop_notes = []
    for bar in range(8):
        b0 = bar * 4.0
        for p in (48, 55, 60, 64, 67):
            pop_notes.append((p, b0, b0 + 2.0, 80))
        for p in (53, 57, 60, 65, 69):
            pop_notes.append((p, b0 + 2.0, b0 + 4.0, 80))
    dna_pop = extract_musical_dna(pop_notes, tempo_map_dict={"bar_tempos_bpm": [72.0] * 8})
    assert classify_style_profile(dna_pop)[0] == "pop_ballad"
