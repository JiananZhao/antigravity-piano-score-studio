"""Eval Gate Runner: Evaluate all 6 stages against agent/eval_rubric_v2.json and emit eval_report.json."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from tempo_map import TempoMap, load_tempo_map
from style_analyzer import load_style_profile

STEP_MAP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def band_db(sig: np.ndarray, sr: int, t0: float, t1: float, lo: float, hi: float) -> float:
    i0, i1 = max(0, int(t0 * sr)), min(len(sig), int(t1 * sr))
    ch = sig[i0:i1]
    if len(ch) < 64:
        return -80.0
    sp = np.abs(np.fft.rfft(ch * np.hanning(len(ch))))
    fs = np.fft.rfftfreq(len(ch), 1.0 / sr)
    mk = (fs >= lo) & (fs <= hi)
    return 10.0 * np.log10(max(1e-14, float(np.sum(sp[mk] ** 2) / (len(ch) ** 2))))


def measure_tempo_lock(
    mono: np.ndarray,
    sr: int,
    bpm: float,
    first_downbeat: float,
    tempo_map: TempoMap | None = None,
) -> tuple[float, float]:
    """Compute circular resultant |R| and 20s-window max phase drift (ms) from 10ms onset flux.

    When a rubato `tempo_map` (backed by BarMap) is provided, phase is evaluated directly in
    rubato beat coordinates `tempo_map.sec_to_q(t)` instead of a fixed-tempo grid.
    """
    n_fft = 2048
    hop = max(1, int(round(sr * 0.01)))
    nf = (len(mono) - n_fft) // hop + 1
    if nf < 4:
        return 0.0, 999.0

    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= 80.0) & (freqs <= 5120.0)

    flux = np.zeros(nf - 1, dtype=np.float64)
    prev_log: np.ndarray | None = None
    chunk_frames = 2048
    for f0 in range(0, nf, chunk_frames):
        f1 = min(nf, f0 + chunk_frames)
        idx = np.arange(n_fft)[None, :] + np.arange(f0, f1)[:, None] * hop
        frames = mono[idx].astype(np.float32) * win[None, :]
        mag = np.abs(np.fft.rfft(frames, axis=1))[:, band]
        log_mag = np.log1p(1000.0 * mag)
        if prev_log is not None:
            flux[f0 - 1] = float(np.mean(np.maximum(0.0, log_mag[0] - prev_log)))
        if len(log_mag) > 1:
            flux[f0 : f1 - 1] = np.mean(np.maximum(0.0, np.diff(log_mag, axis=0)), axis=1)
        prev_log = log_mag[-1]

    thr = float(np.median(flux) + 1.5 * np.std(flux))
    w = np.where(flux > thr, flux - thr, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return 0.0, 999.0

    times = (np.arange(1, nf) * hop + 0.5 * n_fft) / float(sr)
    beat_s = 60.0 / bpm
    if tempo_map is not None and tempo_map.is_rubato:
        q_pos = np.array([tempo_map.sec_to_q(float(t)) for t in times], dtype=np.float64)
        phi = 2.0 * np.pi * q_pos
    else:
        phi = 2.0 * np.pi * ((times - first_downbeat) / beat_s)
    z_all = np.sum(w * np.exp(1j * phi)) / w_sum
    r_val = float(np.abs(z_all))
    global_ang = float(np.angle(z_all))

    dur_s = len(mono) / float(sr)
    drifts: list[float] = []
    for t0 in range(0, max(20, int(dur_s)), 20):
        m_win = (times >= t0) & (times < t0 + 20.0)
        w_win = float(np.sum(w[m_win]))
        if w_win > 0.02 * w_sum:
            z_w = np.sum(w[m_win] * np.exp(1j * phi[m_win])) / w_win
            ang_diff = float(np.angle(z_w * np.exp(-1j * global_ang)))
            drifts.append(abs(ang_diff) / (2.0 * np.pi) * beat_s * 1000.0)
    max_drift_ms = float(max(drifts)) if drifts else 0.0
    return round(r_val, 3), round(max_drift_ms, 1)


def evaluate_s0_audio_integrity(clips: int, jumps: int, dropouts: int) -> str:
    """Evaluate Stage 0 input-audio integrity.

    - PASS: completely clean input (0 clips, 0 click jumps, 0 dropouts).
    - FAIL: severe input corruption (>500 clips, >=50 dropouts, or >5000 click jumps).
    - WARN: moderate real-world mastering/recording imperfections (reported in `measured`, non-blocking).
    """
    if clips == 0 and jumps == 0 and dropouts == 0:
        return "PASS"
    if clips > 500 or dropouts >= 50 or jumps > 5000:
        return "FAIL"
    return "WARN"


def evaluate_s1_downbeat_status(
    audio_phase_verdict: str,
    pickup_exceeds_half_bar: bool,
    pickup_aligned: bool,
    beat_onsets: list[int],
    require_downbeat_peak: bool = True,
) -> str:
    """Compute s1_downbeat_meter status.

    Odd-beat audio phase misalignment is a blocking FAIL.
    A pickup exceeding half a bar (or an exact 2-beat half-bar shift) is a non-blocking WARN
    so genuine long pickups are not stamped with a DRAFT failure watermark.
    """
    other_beats = beat_onsets[1:] if len(beat_onsets) > 1 else [0]
    if audio_phase_verdict == "FAIL":
        return "FAIL"
    if pickup_exceeds_half_bar or audio_phase_verdict == "WARN":
        return "WARN"
    if not require_downbeat_peak:
        return "PASS" if pickup_aligned else "WARN"
    if pickup_aligned and beat_onsets[0] > max(other_beats):
        return "PASS"
    if pickup_aligned and beat_onsets[0] >= float(np.mean(other_beats)):
        return "WARN"
    return "FAIL"


def evaluate_s4_r1_static_dynamics(
    placeholder_only: bool,
    rh_med: float,
    lh_med: float,
    lh_max: int,
    unclosed_wedges: int,
    eval_rubric: dict | None = None,
) -> str:
    """Evaluate s4_r1_static_dynamics against eval_rubric_v2.json or v3.0 dynamic style profile rubric."""
    if placeholder_only or unclosed_wedges != 0:
        return "FAIL"
    diff = rh_med - lh_med
    if eval_rubric:
        min_diff_pass = float(eval_rubric.get("s4_min_rh_lh_diff_pass", 10.0))
        max_lh_pass = int(eval_rubric.get("s4_max_lh_vel_pass", 90))
        if diff >= min_diff_pass and lh_max <= max_lh_pass:
            return "PASS"
        # P1-5: With real TransKun velocity pass-through, moderate RH-LH gap is WARN, not blocking FAIL
        if diff >= -5.0 and lh_max <= (max_lh_pass + 15):
            return "WARN"
        return "FAIL"
    if diff >= 15.0 and lh_max <= 78:
        return "PASS"
    if diff >= -5.0 and lh_max <= 98:
        return "WARN"
    return "FAIL"


def evaluate_s4_r2_acoustic_match(
    nan_inf: int,
    peak_db: float,
    tail_snr: float,
    env_corr: float,
) -> str:
    """Evaluate Stage 4 acoustic integrity & dynamic contour match for natural reverb mastering (P1-4)."""
    if nan_inf > 0 or peak_db > -0.5 or tail_snr < 45.0:
        return "FAIL"
    if env_corr >= 0.70 and tail_snr >= 60.0:
        return "PASS"
    return "WARN"


def _compute_bass_onset_flux(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute 10 ms bass onset spectral flux (45-260 Hz) for audio-grounded BarMap phase checking."""
    n_fft = 2048
    hop = max(1, int(round(sr * 0.01)))
    nf = (len(mono) - n_fft) // hop + 1
    if nf < 4:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bass_mask = (freqs >= 45.0) & (freqs <= 260.0)
    bass_flux = np.zeros(nf - 1, dtype=np.float64)
    prev_bass: np.ndarray | None = None
    chunk_frames = 2048
    for f0 in range(0, nf, chunk_frames):
        f1 = min(nf, f0 + chunk_frames)
        idx = np.arange(n_fft)[None, :] + np.arange(f0, f1)[:, None] * hop
        frames = mono[idx].astype(np.float32) * win[None, :]
        mag = np.abs(np.fft.rfft(frames, axis=1))[:, bass_mask]
        log_bass = np.log1p(1000.0 * mag)
        if prev_bass is not None:
            bass_flux[f0 - 1] = float(np.mean(np.maximum(0.0, log_bass[0] - prev_bass)))
        if len(log_bass) > 1:
            bass_flux[f0 : f1 - 1] = np.mean(np.maximum(0.0, np.diff(log_bass, axis=0)), axis=1)
        prev_bass = log_bass[-1]
    times = (np.arange(1, nf) * hop + 0.5 * n_fft) / float(sr)
    return times, bass_flux


def _merge_bar_ranges(ranges: list[tuple[int, int]]) -> list[str]:
    if not ranges:
        return []
    ranges = sorted(ranges)
    merged = [list(ranges[0])]
    for s, e in ranges[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [f"bars {s}-{e}" for s, e in merged]


def evaluate_audio_phase_windows(
    mono: np.ndarray,
    sr: int,
    tmap: TempoMap,
    num_full_bars: int,
    stage1_cal: dict | None = None,
    bars_per_window: int = 8,
    half_bar_ratio: float = 1.15,
) -> dict:
    """PR-E1: Compare BarMap Beat 1 bass onset energy vs other beats in 8-bar windows.

    Detects BOTH:
      1. Odd-beat misalignment (in 4/4: Beats 2&4 > Beats 1&3; in other meters: Beat 1 < mean other beats).
      2. Exact 2-beat (half-bar) shift in 4/4 (Beats 1&3 >= Beats 2&4, but Beat 3 > Beat 1 * 1.15).
    Also suggests an actionable `--first-downbeat` candidate when the opening bars are misaligned.
    """
    times, bass_flux = _compute_bass_onset_flux(mono, sr)
    if len(times) < 4 or num_full_bars < 3:
        return {
            "verdict": "PASS",
            "windows": [],
            "misaligned_bar_ranges": [],
            "half_bar_shift_ranges": [],
            "suggested_first_downbeat": None,
        }

    def sample_at(beat_ts: list[float], half_win_s: float = 0.05) -> list[float]:
        out = []
        for tb in beat_ts:
            i0 = int(np.searchsorted(times, tb - half_win_s, side="left"))
            i1 = int(np.searchsorted(times, tb + half_win_s, side="right"))
            out.append(float(np.max(bass_flux[i0:i1])) if i1 > i0 else 0.0)
        return out

    bar_map = (stage1_cal or {}).get("bar_map") or (tmap.bar_map if isinstance(tmap.bar_map, dict) else None)
    bpb_q = max(2, int(round(tmap.bar_quarters)))
    bar_entries: list[tuple[int, list[float]]] = []
    if isinstance(bar_map, dict) and isinstance(bar_map.get("bars"), list) and bar_map["bars"]:
        for b in bar_map["bars"]:
            bts = [float(x) for x in (b.get("beats") or [])]
            if len(bts) == bpb_q:
                bar_entries.append((int(b["bar"]), bts))
    else:
        for m in range(1, num_full_bars + 1):
            t0, t1 = tmap.bar_bounds_sec(m)
            step = (t1 - t0) / float(bpb_q)
            bar_entries.append((m, [t0 + k * step for k in range(bpb_q)]))

    windows: list[dict] = []
    fail_spans: list[tuple[int, int]] = []
    half_bar_spans: list[tuple[int, int]] = []

    for w0 in range(0, len(bar_entries), bars_per_window):
        chunk = bar_entries[w0 : w0 + bars_per_window]
        if len(chunk) < 3:
            continue
        acc = [[] for _ in range(bpb_q)]
        for _, bts in chunk:
            fv = sample_at(bts)
            for k in range(bpb_q):
                acc[k].append(fv[k])
        means = [float(np.mean(v)) for v in acc]
        b_start, b_end = int(chunk[0][0]), int(chunk[-1][0])

        if bpb_q == 4:
            odd_ok = (means[0] + means[2]) >= (means[1] + means[3])
            half_bar = bool(odd_ok and (means[2] > means[0] * half_bar_ratio))
            if not odd_ok:
                win_status = "FAIL"
                fail_spans.append((b_start, b_end))
            elif half_bar:
                win_status = "WARN"
                half_bar_spans.append((b_start, b_end))
            else:
                win_status = "PASS"
        else:
            other_mean = float(np.mean(means[1:])) if len(means) > 1 else 0.0
            if means[0] < other_mean * 0.95:
                win_status = "FAIL"
                fail_spans.append((b_start, b_end))
                half_bar = False
            else:
                win_status = "PASS"
                half_bar = False

        windows.append(
            {
                "bar_start": b_start,
                "bar_end": b_end,
                "beat_bass_means": [round(m, 4) for m in means],
                "status": win_status,
                "half_bar_shift_suspected": half_bar,
            }
        )

    misaligned_ranges = _merge_bar_ranges(fail_spans)
    half_bar_ranges = _merge_bar_ranges(half_bar_spans)
    n_win = max(1, len(windows))
    opening_failed = bool(windows and windows[0]["status"] == "FAIL")

    if opening_failed or len(fail_spans) >= 2 or (len(fail_spans) / n_win) > 0.30:
        verdict = "FAIL"
    elif fail_spans or half_bar_spans:
        verdict = "WARN"
    else:
        verdict = "PASS"

    # Suggest actionable --first-downbeat when phase fails
    suggested_fd: float | None = None
    if verdict == "FAIL":
        first_note_sec = float((stage1_cal or {}).get("first_note_sec", 0.0))
        raw_qb = ((stage1_cal or {}).get("tempo_map") or {}).get("quarter_beats") or []
        if isinstance(raw_qb, list) and len(raw_qb) >= bpb_q * 4:
            qb_arr = np.asarray(raw_qb[: min(len(raw_qb), bpb_q * 8)], dtype=np.float64)
            fv_open = sample_at([float(x) for x in qb_arr])
            med_ibi = float(np.median(np.diff(qb_arr))) if len(qb_arr) >= 2 else tmap.quarter_sec
            best_sc = -1e9
            for p in range(bpb_q):
                t_cand = float(qb_arr[p])
                pq = max(0.0, t_cand - first_note_sec) / max(1e-6, med_ibi)
                if pq > 0.5 * bpb_q + 0.25:
                    continue
                b1 = float(np.mean(fv_open[p::bpb_q]))
                other = [fv_open[i] for i in range(len(fv_open)) if i % bpb_q != p]
                sc = b1 - (float(np.mean(other)) if other else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    suggested_fd = round(t_cand, 2)
        elif bar_entries:
            # Fallback: pick strongest beat in Bar 1
            b1_beats = bar_entries[0][1]
            fv1 = sample_at(b1_beats)
            suggested_fd = round(float(b1_beats[int(np.argmax(fv1))]), 2)

    return {
        "verdict": verdict,
        "windows": windows,
        "misaligned_bar_ranges": misaligned_ranges,
        "half_bar_shift_ranges": half_bar_ranges,
        "suggested_first_downbeat": suggested_fd,
    }


def apply_draft_watermark_to_pdf(pdf_path: Path, label: str = "DRAFT — EVAL FAILED") -> dict:
    """Stamp a visible DRAFT watermark on every page of `pdf_path` when blocking Eval Gates fail.

    Uses pypdf + reportlab when available; falls back to writing a companion DRAFT_WARNING.txt
    if optional PDF libraries are not installed so the blocking gate never crashes.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        return {"watermarked": False, "method": "missing_pdf"}
    try:
        import io
        from pypdf import PdfReader, PdfWriter
        from reportlab.lib.colors import Color
        from reportlab.pdfgen import canvas

        reader = PdfReader(str(pdf_path))
        writer = PdfWriter()
        for page in reader.pages:
            w = float(page.mediabox.width)
            h = float(page.mediabox.height)
            buf = io.BytesIO()
            c = canvas.Canvas(buf, pagesize=(w, h))
            c.saveState()
            c.setFillColor(Color(0.85, 0.1, 0.1, alpha=0.22))
            c.setFont("Helvetica-Bold", 48)
            c.translate(w * 0.5, h * 0.5)
            c.rotate(35)
            c.drawCentredString(0, 0, label)
            c.restoreState()
            c.save()
            buf.seek(0)
            wm_page = PdfReader(buf).pages[0]
            page.merge_page(wm_page)
            writer.add_page(page)
        tmp_out = pdf_path.with_suffix(".draft_tmp.pdf")
        with tmp_out.open("wb") as fh:
            writer.write(fh)
        tmp_out.replace(pdf_path)
        return {"watermarked": True, "method": "pypdf_reportlab", "pages": len(reader.pages)}
    except Exception as exc:
        warn_file = pdf_path.with_name(pdf_path.stem + "_DRAFT_WARNING.txt")
        warn_file.write_text(f"{label}\nPDF watermark fallback ({exc})\n", encoding="utf-8")
        return {"watermarked": False, "method": "sidecar_warning", "warning_file": str(warn_file)}



DIATONIC_STEP_IDX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
PLACEHOLDER_TITLES = {"", "score learning", "piano piece", "untitled", "score"}


def _measure_bar_layout(root: ET.Element, full_bar_units: int) -> tuple[list[tuple[int, int, int, ET.Element]], int]:
    """Return ([(bar_num, bar_global_start, bar_len, m_el), ...], total_end)."""
    measures = root.findall(".//part/measure")
    out: list[tuple[int, int, int, ET.Element]] = []
    if not measures:
        return out, 0
    first_m = measures[0]
    first_is_pickup = (int(first_m.attrib.get("number", "1")) == 0) or (first_m.attrib.get("implicit") == "yes")
    bar1_slot = full_bar_units if first_is_pickup else 0
    for idx, m in enumerate(measures):
        b_num = int(m.attrib.get("number", str(idx + 1)))
        is_pu = (b_num == 0) or (m.attrib.get("implicit") == "yes")
        if is_pu:
            # Determine pickup duration from first voice in Bar 0
            cur = 0
            max_dur = 0
            for el in m:
                if el.tag == "backup":
                    cur -= int(el.findtext("duration", "0"))
                elif el.tag == "forward":
                    cur += int(el.findtext("duration", "0"))
                elif el.tag == "note" and el.find("chord") is None:
                    cur += int(el.findtext("duration", "0"))
                    if cur > max_dur:
                        max_dur = cur
            b_len = max(1, min(full_bar_units, max_dur))
            b_start = max(0, bar1_slot - b_len)
        else:
            b_len = full_bar_units
            b_start = bar1_slot + max(0, b_num - 1) * full_bar_units
        out.append((b_num, b_start, b_len, m))
    total_end = max((bs + bl for _, bs, bl, _ in out), default=0)
    return out, total_end


def evaluate_per_hand_rests(root: ET.Element) -> dict:
    """PR-E2: Count visible rests per bar separately for RH (staff 1) and LH (staff 2)."""
    measures = root.findall(".//part/measure")
    n_bars = max(1, len(measures))
    rh_rests = 0
    lh_rests = 0
    for n in root.findall(".//note"):
        if n.find("rest") is not None and n.attrib.get("print-object") != "no":
            st = n.findtext("staff", "1")
            if st == "2":
                lh_rests += 1
            else:
                rh_rests += 1
    tot = rh_rests + lh_rests
    return {
        "visible_rests": tot,
        "rh_visible_rests": rh_rests,
        "lh_visible_rests": lh_rests,
        "rests_per_bar": round(tot / n_bars, 2),
        "rh_rests_per_bar": round(rh_rests / n_bars, 2),
        "lh_rests_per_bar": round(lh_rests / n_bars, 2),
    }


def detect_audio_sustain_evidence(
    mono: np.ndarray,
    sr: int,
    decay_threshold: float = 0.22,
) -> dict:
    """PR-E4: Audio-independent sustain/pedal resonance detector (does not rely on MIDI CC64).

    Measures energy persistence in the 65-520 Hz piano body band 200-550 ms after local onset peaks
    relative to the initial 0-100 ms attack energy. High persistence ratios indicate sustained/pedaled
    playing even when MIDI CC64 data is missing.
    """
    mono = np.asarray(mono, dtype=np.float64)
    if len(mono) < max(2048, int(sr * 0.8)):
        return {"sustain_detected": False, "median_tail_ratio": 0.0, "peaks_evaluated": 0}

    hop = max(1, int(round(sr * 0.02)))
    n_fft = 2048
    nf = (len(mono) - n_fft) // hop + 1
    if nf < 30:
        return {"sustain_detected": False, "median_tail_ratio": 0.0, "peaks_evaluated": 0}

    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    body_mask = (freqs >= 65.0) & (freqs <= 520.0)

    body_e = np.zeros(nf, dtype=np.float64)
    for i in range(nf):
        seg = mono[i * hop : i * hop + n_fft] * win
        spec = np.abs(np.fft.rfft(seg))
        body_e[i] = float(np.sqrt(np.mean(spec[body_mask] ** 2) + 1e-18))

    flux = np.maximum(0.0, np.diff(body_e, prepend=body_e[0]))
    thr = float(np.median(flux) + 1.5 * np.std(flux))
    if thr <= 1e-9:
        return {"sustain_detected": False, "median_tail_ratio": 0.0, "peaks_evaluated": 0}

    ratios: list[float] = []
    last_pk = -20
    # 10 frames = 200ms, 27 frames = 540ms
    for i in range(2, nf - 28):
        if flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and (i - last_pk) >= 15:
            atk = float(np.max(body_e[i : i + 5]))
            tail = float(np.mean(body_e[i + 10 : i + 28]))
            if atk > 1e-6:
                ratios.append(tail / atk)
                last_pk = i

    if not ratios:
        return {"sustain_detected": False, "median_tail_ratio": 0.0, "peaks_evaluated": 0}
    med_r = float(np.median(ratios))
    return {
        "sustain_detected": bool(med_r >= decay_threshold),
        "median_tail_ratio": round(med_r, 4),
        "peaks_evaluated": len(ratios),
    }


_VEROVIO_SUBPROC_CODE = """
import json, sys, verovio
xml_text = sys.stdin.read()
if hasattr(verovio, "enableLog"):
    verovio.enableLog(verovio.LOG_WARNING)
if hasattr(verovio, "enableLogToBuffer"):
    verovio.enableLogToBuffer(True)
tk = verovio.toolkit()
tk.setOptions({"breaks": "auto", "adjustPageHeight": True})
ok = bool(tk.loadData(xml_text))
pages = int(tk.getPageCount()) if ok else 0
for p in range(1, pages + 1):
    tk.renderToSVG(p)
raw_log = str(tk.getLog()) if hasattr(tk, "getLog") else ""
sys.stdout.write(json.dumps({"ok": ok, "pages": pages, "get_log": raw_log}))
"""


def _parse_verovio_subprocess_result(returncode: int, stdout: str, stderr: str) -> dict:
    """Parse subprocess stdout/stderr from Verovio rendering into a strict PASS/FAIL verdict."""
    pages = 0
    get_log = ""
    parse_err = None
    if stdout.strip():
        try:
            payload = json.loads(stdout.strip().splitlines()[-1])
            pages = int(payload.get("pages", 0))
            get_log = str(payload.get("get_log", ""))
        except Exception as exc:
            parse_err = f"Failed to parse Verovio runner output: {exc}"
    else:
        parse_err = "Verovio runner produced empty stdout"

    seen: set[str] = set()
    all_warnings: list[str] = []
    for raw_block in (stderr, get_log):
        for ln in str(raw_block).splitlines():
            s = ln.strip()
            if s and s not in seen:
                seen.add(s)
                all_warnings.append(s)
    if parse_err and parse_err not in seen:
        all_warnings.append(parse_err)
    if returncode != 0:
        all_warnings.append(f"Verovio subprocess exited with code {returncode}")
    if pages <= 0:
        all_warnings.append("Verovio loaded 0 pages (failed to parse or render MusicXML)")

    pedal_warnings = [
        ln for ln in all_warnings
        if "pedal" in ln.lower() or re.search(r"\bped\b", ln.lower())
    ]
    verdict = "PASS" if (returncode == 0 and pages > 0 and len(pedal_warnings) == 0) else "FAIL"
    return {
        "available": True,
        "verdict": verdict,
        "pedal_warnings": pedal_warnings,
        "all_warnings": all_warnings,
        "page_count": pages,
    }


def verify_musicxml_with_verovio(xml_source: str | Path) -> dict:
    """PR-E4: Verify MusicXML directly with Verovio in a subprocess, capturing OS-level stderr & 0-page failures."""
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("verovio") is None:
        return {
            "available": False,
            "verdict": "SKIPPED",
            "pedal_warnings": [],
            "all_warnings": [],
            "page_count": 0,
        }

    if isinstance(xml_source, Path):
        if not xml_source.exists():
            return {
                "available": True,
                "verdict": "FAIL",
                "pedal_warnings": [],
                "all_warnings": [f"MusicXML file not found: {xml_source}"],
                "page_count": 0,
            }
        xml_text = xml_source.read_text(encoding="utf-8")
    else:
        s_src = str(xml_source)
        if not s_src.lstrip().startswith("<"):
            p = Path(s_src)
            if not p.exists():
                return {
                    "available": True,
                    "verdict": "FAIL",
                    "pedal_warnings": [],
                    "all_warnings": [f"MusicXML file not found: {s_src}"],
                    "page_count": 0,
                }
            xml_text = p.read_text(encoding="utf-8")
        else:
            xml_text = s_src

    proc = subprocess.run(
        [sys.executable, "-c", _VEROVIO_SUBPROC_CODE],
        input=xml_text,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return _parse_verovio_subprocess_result(proc.returncode, proc.stdout, proc.stderr)


def evaluate_xml_pedal_coverage(
    root: ET.Element,
    pedal_spans_slots: list[tuple[int, int]],
    full_bar_units: int,
    pedal_style: str = "legato_harmonic",
    audio_sustain_evidence: dict | None = None,
) -> dict:
    """PR-E2 / PR-E4: Measure <pedal> coverage, sequence validity, and strict real-note renderer anchorability."""
    layout, total_end = _measure_bar_layout(root, full_bar_units)
    xml_events: list[tuple[int, int, str, int, bool]] = []  # (global_slot, bar_num, ptype, anchored_slot, is_unanchored)
    for b_num, b_start, b_len, m in layout:
        # Collect REAL pitched note onsets per staff strictly < b_len (NEVER whole-measure rests or bar_len!)
        note_onsets_by_staff: dict[str, set[int]] = {"1": set(), "2": set()}
        cur_scan = 0
        for el in m:
            if el.tag == "backup":
                cur_scan -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur_scan += int(el.findtext("duration", "0"))
            elif el.tag == "note":
                if el.find("chord") is None:
                    st_txt = (el.findtext("staff") or "1").strip()
                    rest_el = el.find("rest")
                    is_whole_rest = rest_el is not None and rest_el.attrib.get("measure") == "yes"
                    if not is_whole_rest and el.attrib.get("print-object", "yes") != "no" and 0 <= cur_scan < b_len:
                        note_onsets_by_staff.setdefault(st_txt, set()).add(cur_scan)
                    cur_scan += int(el.findtext("duration", "0"))

        cur = 0
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "note":
                if el.find("chord") is None:
                    cur += int(el.findtext("duration", "0"))
            elif el.tag == "direction":
                ped = el.find(".//direction-type/pedal")
                if ped is not None:
                    ptype = str(ped.attrib.get("type", "")).strip().lower()
                    dir_staff = (el.findtext("staff") or "2").strip()
                    staff_notes = note_onsets_by_staff.get(dir_staff, set())
                    local_pos = max(0, min(b_len, cur))
                    off_txt = el.findtext("offset")
                    off_val = int(off_txt) if off_txt is not None else 0
                    g_sl = b_start + max(0, min(b_len, local_pos + off_val))
                    if local_pos in staff_notes:
                        anchored_sl = b_start + local_pos + off_val
                        is_unanchored = False
                    elif not staff_notes and not note_onsets_by_staff["1"] and not note_onsets_by_staff["2"] and local_pos == 0:
                        # Completely silent grand-staff bar: no pitched notes exist anywhere in this measure
                        anchored_sl = b_start + local_pos + off_val
                        is_unanchored = False
                    else:
                        anc_local = max((s for s in staff_notes if s <= local_pos), default=0)
                        anchored_sl = b_start + anc_local
                        is_unanchored = True
                    xml_events.append((g_sl, b_num, ptype, anchored_sl, is_unanchored, dir_staff))

    # Validate strict start -> change* -> stop state machine (raw, renderer-anchored, AND per-staff consistency)
    seq_errors: list[str] = []
    renderer_anchor_errors: list[str] = []
    unanchored_pedal_count = sum(1 for _, _, _, _, u, _ in xml_events if u)
    xml_spans: list[tuple[int, int]] = []
    is_down = False
    cur_start = 0
    cur_anchored_start = -10**9
    cur_staff = "2"
    change_count = 0
    for g_sl, b_num, ptype, anchored_sl, is_unanchored, dir_staff in xml_events:
        if is_unanchored:
            renderer_anchor_errors.append(
                f"bar {b_num}: pedal '{ptype}' is not anchored on a real pitched note onset on its staff"
            )
        if ptype == "start":
            if is_down:
                seq_errors.append(f"bar {b_num}: nested start while pedal down")
                if g_sl > cur_start:
                    xml_spans.append((cur_start, g_sl))
            is_down = True
            cur_start = g_sl
            cur_anchored_start = anchored_sl
            cur_staff = dir_staff
        elif ptype == "change":
            change_count += 1
            if not is_down:
                seq_errors.append(f"bar {b_num}: orphan change without prior start")
                is_down = True
                cur_start = g_sl
                cur_anchored_start = anchored_sl
                cur_staff = dir_staff
            else:
                if dir_staff != cur_staff:
                    renderer_anchor_errors.append(
                        f"bar {b_num}: pedal 'change' on staff {dir_staff} mismatches open pedal on staff {cur_staff}"
                    )
                if anchored_sl <= cur_anchored_start:
                    renderer_anchor_errors.append(
                        f"bar {b_num}: pedal change anchor ({anchored_sl}) <= prior start/change ({cur_anchored_start})"
                    )
                if g_sl > cur_start:
                    xml_spans.append((cur_start, g_sl))
                cur_start = g_sl
                cur_anchored_start = anchored_sl
        elif ptype == "stop":
            if not is_down:
                seq_errors.append(f"bar {b_num}: orphan stop without prior start")
            else:
                if dir_staff != cur_staff:
                    renderer_anchor_errors.append(
                        f"bar {b_num}: pedal 'stop' on staff {dir_staff} mismatches open pedal on staff {cur_staff}"
                    )
                if anchored_sl <= cur_anchored_start:
                    renderer_anchor_errors.append(
                        f"bar {b_num}: pedal stop anchor ({anchored_sl}) <= prior start/change ({cur_anchored_start})"
                    )
                end_sl = min(total_end, max(cur_start + 1, g_sl + 1))
                xml_spans.append((cur_start, end_sl))
                is_down = False
    if is_down:
        seq_errors.append("end of score: unclosed pedal (missing stop)")
        if total_end > cur_start:
            xml_spans.append((cur_start, total_end))

    raw_slots: set[int] = set()
    for a, b in pedal_spans_slots:
        lo = max(0, int(a))
        hi = min(total_end, int(b)) if total_end > 0 else int(b)
        if hi > lo:
            raw_slots.update(range(lo, hi))
    xml_slots: set[int] = set()
    for a, b in xml_spans:
        if b > a:
            xml_slots.update(range(a, b))

    cc64_down_ratio = round(len(raw_slots) / float(max(1, total_end)), 4) if raw_slots else 0.0
    if raw_slots:
        cov = len(raw_slots & xml_slots) / float(len(raw_slots))
    else:
        cov = 1.0 if not xml_events else 0.0
    valid_seq = (len(seq_errors) == 0) and (len(renderer_anchor_errors) == 0)

    missing_cc64_warning = None
    if not raw_slots and pedal_style != "dry_articulated":
        if isinstance(audio_sustain_evidence, dict) and audio_sustain_evidence.get("sustain_detected"):
            missing_cc64_warning = (
                f"Audio shows sustained resonance (tail_ratio={audio_sustain_evidence.get('median_tail_ratio')}) "
                "but MIDI CC64 pedal data is absent; verify sustain pedal capture."
            )

    if not valid_seq:
        verdict = "FAIL"
    elif missing_cc64_warning is not None:
        verdict = "WARN"
    elif pedal_style == "dry_articulated" or cc64_down_ratio < 0.15:
        verdict = "PASS"
    elif cov >= 0.80:
        verdict = "PASS"
    elif cov >= 0.50:
        verdict = "WARN"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "xml_cc64_coverage_ratio": round(cov, 4),
        "cc64_down_ratio": cc64_down_ratio,
        "cc64_present": bool(raw_slots),
        "missing_cc64_warning": missing_cc64_warning,
        "xml_pedal_count": len(xml_events),
        "xml_pedal_change_count": change_count,
        "raw_cc64_span_count": len(pedal_spans_slots),
        "valid_sequence": valid_seq,
        "sequence_errors": seq_errors[:10],
        "unanchored_pedal_count": unanchored_pedal_count,
        "renderer_anchor_errors": renderer_anchor_errors[:10],
    }

def evaluate_sustain_ratio(
    root: ET.Element,
    pedal_spans_slots: list[tuple[int, int]],
    full_bar_units: int,
    divisions: int,
    max_sustain_beats: float = 4.0,
    pedal_style: str = "legato_harmonic",
) -> dict:
    """PR-E2: Ratio of XML notated duration to sounding duration (including sustain pedal) on pedaled bass/inner notes."""
    if pedal_style == "dry_articulated" or max_sustain_beats <= 0.0 or not pedal_spans_slots:
        return {"verdict": "PASS", "sustain_ratio": 1.0, "evaluated_notes": 0, "applicable": False}

    layout, _ = _measure_bar_layout(root, full_bar_units)
    # Reconstruct tied notes in global slot coordinates: list of dict(start, dur, pitch, staff)
    active_ties: dict[tuple[str, int], dict] = {}
    notes_out: list[dict] = []
    for b_num, b_start, _, m in layout:
        cur, last_on = 0, 0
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
                if p is None or dur <= 0:
                    continue
                st = el.findtext("staff", "1")
                midi_p = (int(p.findtext("octave")) + 1) * 12 + STEP_MAP[p.findtext("step")] + int(p.findtext("alter", "0"))
                ts = any(t.attrib.get("type") == "stop" for t in el.findall("tie"))
                te = any(t.attrib.get("type") == "start" for t in el.findall("tie"))
                tkey = (st, midi_p)
                if ts and tkey in active_ties:
                    rec = active_ties[tkey]
                    rec["dur"] += dur
                    if not te:
                        active_ties.pop(tkey, None)
                else:
                    rec = {"start": b_start + on, "dur": dur, "pitch": midi_p, "staff": st, "bar": b_num}
                    notes_out.append(rec)
                    if te:
                        active_ties[tkey] = rec

    if not notes_out:
        return {"verdict": "PASS", "sustain_ratio": 1.0, "evaluated_notes": 0, "applicable": False}

    max_sus_slots = max(divisions, int(round(max_sustain_beats * divisions)))
    by_pitch: dict[int, list[int]] = {}
    for n in notes_out:
        by_pitch.setdefault(n["pitch"], []).append(n["start"])
    for plist in by_pitch.values():
        plist.sort()

    def find_pedal_up(sl: int) -> int | None:
        for p_st, p_en in pedal_spans_slots:
            if (p_st - 1) <= sl < p_en:
                return p_en
        return None

    # Identify LH bass anchors (lowest LH pitch at bar start, half-bar, or earliest LH onset in each bar)
    lh_min_at_slot: dict[int, int] = {}
    lh_earliest_in_bar: dict[int, int] = {}
    bar_start_map = {b_num: b_start for b_num, b_start, _, _ in layout}
    bar_end_map = {b_num: (b_start + b_len) for b_num, b_start, b_len, _ in layout}
    half_bar_units = full_bar_units // 2

    for n in notes_out:
        if n["staff"] == "2":
            prev = lh_min_at_slot.get(n["start"])
            if prev is None or n["pitch"] < prev:
                lh_min_at_slot[n["start"]] = n["pitch"]
            loc = n["start"] - bar_start_map.get(n["bar"], 0)
            prev_e = lh_earliest_in_bar.get(n["bar"])
            if prev_e is None or loc < prev_e:
                lh_earliest_in_bar[n["bar"]] = loc

    num_sum = 0.0
    den_sum = 0.0
    evaluated = 0
    for n in notes_out:
        # Evaluate LH harmonic bass anchors under sustain pedal (not moving upper arpeggio notes in Voice 1)
        if n["staff"] != "2":
            continue
        loc = n["start"] - bar_start_map.get(n["bar"], 0)
        if loc not in (0, half_bar_units, lh_earliest_in_bar.get(n["bar"], -1)):
            continue
        if lh_min_at_slot.get(n["start"]) != n["pitch"]:
            continue

        p_up = find_pedal_up(n["start"])
        if p_up is None or p_up <= n["start"] + divisions:
            continue

        nxt_same = p_up
        for s2 in by_pitch[n["pitch"]]:
            if s2 > n["start"]:
                nxt_same = s2
                break
        b_end = bar_end_map.get(n["bar"], n["start"] + full_bar_units)
        expected_end = min(p_up, nxt_same, b_end, n["start"] + max_sus_slots)
        expected_dur = expected_end - n["start"]
        if expected_dur <= 0:
            continue
        evaluated += 1
        num_sum += float(min(n["dur"], expected_dur))
        den_sum += float(expected_dur)

    if evaluated == 0 or den_sum <= 0.0:
        return {"verdict": "PASS", "sustain_ratio": 1.0, "evaluated_notes": 0, "applicable": False}

    ratio = num_sum / den_sum
    verdict = "PASS" if ratio >= 0.80 else ("WARN" if ratio >= 0.60 else "FAIL")
    return {
        "verdict": verdict,
        "sustain_ratio": round(ratio, 4),
        "evaluated_notes": evaluated,
        "applicable": True,
    }



def evaluate_problematic_clef_changes(root: ET.Element, min_hold_bars: int = 2) -> dict:
    """PR-E8: Count only problematic clef changes:
    1) Mid-bar clef changes (appearing after at least one <note> inside a measure), and
    2) Short-lived barline clef switches held for fewer than `min_hold_bars` measures.
    Valid barline clef switches held >= `min_hold_bars` (e.g. LH treble clef for Bars 5-8) count as 0.
    """
    measures = root.findall(".//part/measure")
    mid_bar_changes = 0
    short_flickers = 0
    total_changes = 0
    active_clef: dict[str, str] = {}
    clef_start_idx: dict[str, int] = {}
    clef_is_initial: dict[str, bool] = {}

    for m_idx, m in enumerate(measures):
        seen_note = False
        for el in list(m):
            if el.tag == "note":
                seen_note = True
            elif el.tag == "attributes":
                for cl in el.findall("clef"):
                    st = (cl.attrib.get("number") or "1").strip()
                    sign = (cl.findtext("sign") or "").strip()
                    if not sign:
                        continue
                    if st not in active_clef:
                        active_clef[st] = sign
                        clef_start_idx[st] = m_idx
                        clef_is_initial[st] = True
                        continue
                    if sign == active_clef[st]:
                        continue
                    total_changes += 1
                    if seen_note:
                        mid_bar_changes += 1
                    else:
                        if not clef_is_initial.get(st, True):
                            held_bars = m_idx - clef_start_idx.get(st, m_idx)
                            if held_bars < int(min_hold_bars):
                                short_flickers += 1
                    active_clef[st] = sign
                    clef_start_idx[st] = m_idx
                    clef_is_initial[st] = False

    problematic = mid_bar_changes + short_flickers
    return {
        "problematic_clef_changes": problematic,
        "mid_bar_clef_changes": mid_bar_changes,
        "short_clef_flickers": short_flickers,
        "total_clef_changes": total_changes,
    }

def evaluate_max_voices_per_hand(root: ET.Element) -> int:
    """Count maximum simultaneous voices per hand across all measures.

    When grand-staff hand voice numbering is present (RH voices 1-4, LH voices 5-8),
    voices are grouped by hand rather than `<staff>` so cross-staff notes (e.g. LH voice 5
    rendered on Staff 1) do not trigger false 3-voice failures, while a genuine 3rd voice on
    either hand (e.g. RH voices 1/2/3 or LH voices 5/6/7) still fails strictly.
    """
    measures = root.findall(".//part/measure")
    if not measures:
        return 1
    has_lh_voices = any(
        (v.text or "").strip().isdigit() and int((v.text or "").strip()) >= 5
        for v in root.findall(".//part/measure/note/voice")
    )
    max_v = 1
    for m in measures:
        vh1, vh2 = set(), set()
        for el in m.findall("note"):
            v_str = (el.findtext("voice") or "1").strip()
            st_str = (el.findtext("staff") or "1").strip()
            if has_lh_voices:
                v_int = int(v_str) if v_str.isdigit() else 1
                hand = 2 if v_int >= 5 else 1
            else:
                hand = 2 if st_str == "2" else 1
            (vh1 if hand == 1 else vh2).add(v_str)
        max_v = max(max_v, len(vh1), len(vh2))
    return max_v


def evaluate_s3_playability_notation(
    unmarked_gt12: int,
    impossible_span_gt16: int,
    unclosed_ties: int,
    ledger_verdict: str,
    overlap_verdict: str,
    span_verdict: str,
    spurious_16_32: int,
    total_syms: int,
    selected_grid: int,
    s3_sp16_pass: int = 0,
    s3_sp16_warn: int = 5,
    s3_sp16_pass_pct: float | None = None,
    s3_sp16_warn_pct: float | None = None,
) -> str:
    """PR #42: Length-aware Stage 3 playability & notation gate.

    On deliberate 16th-note grids (`selected_grid >= 4`), scales the isolated-16th count budget
    proportionally with piece length (`1.0%` PASS / `2.5%` WARN by default) while preserving the
    rubric's absolute floor for short pieces. On 8th-note grids (`selected_grid < 4`), raw counts
    remain strictly enforced.
    """
    if (
        unmarked_gt12 > 0
        or impossible_span_gt16 > 0
        or unclosed_ties > 0
        or ledger_verdict == "FAIL"
        or overlap_verdict == "FAIL"
    ):
        return "FAIL"

    eff_pass = int(s3_sp16_pass)
    eff_warn = int(s3_sp16_warn)
    if int(selected_grid) >= 4:
        pass_pct = 1.0 if s3_sp16_pass_pct is None else float(s3_sp16_pass_pct)
        warn_pct = 2.5 if s3_sp16_warn_pct is None else float(s3_sp16_warn_pct)
        eff_pass = max(eff_pass, int(round(max(1, int(total_syms)) * pass_pct / 100.0)))
        eff_warn = max(eff_warn, int(round(max(1, int(total_syms)) * warn_pct / 100.0)))

    if spurious_16_32 > eff_warn:
        return "FAIL"
    if spurious_16_32 > eff_pass or span_verdict == "WARN" or ledger_verdict == "WARN":
        return "WARN"
    return "PASS"


def count_spurious_16_32_notes(root: ET.Element, selected_grid: int) -> int:
    """Count spurious 16th/32nd notes in MusicXML.

    When Stage 1 deliberately chose a 16th-note grid (`selected_grid >= 4`), only count genuinely
    unbeamed/isolated 16th/32nd notes. In MusicXML, `<beam>` is only written on the primary note
    of a chord, so `<chord/>` notes inherit their parent chord note's beamed status.
    """
    if selected_grid < 4:
        return sum(
            1
            for n in root.findall(".//note")
            if n.find("rest") is None and (n.findtext("type") in ("16th", "32nd"))
        )
    count = 0
    for m in root.findall(".//measure"):
        parent_has_beam = False
        for n in m.findall("note"):
            if n.find("rest") is not None:
                parent_has_beam = False
                continue
            is_chord = n.find("chord") is not None
            if not is_chord:
                parent_has_beam = n.find("beam") is not None
            has_beam = parent_has_beam if is_chord else (n.find("beam") is not None)
            if (n.findtext("type") in ("16th", "32nd")) and not has_beam:
                count += 1
    return count


def evaluate_hand_spans(chords_by_key: dict[tuple[str, str, int], list[tuple[int, bool]]]) -> dict:
    """PR-E2: Evaluate single-hand chord spans INCLUDING arpeggiated chords (>12st and impossible >16st)."""
    unmarked_gt12 = 0
    total_gt12 = 0
    arpeggiated_count = 0
    impossible_gt16 = 0
    max_span = 0
    for grp in chords_by_key.values():
        if len(grp) < 2:
            continue
        pitches = [x[0] for x in grp]
        has_arp = any(x[1] for x in grp)
        span = max(pitches) - min(pitches)
        if span > max_span:
            max_span = span
        if has_arp:
            arpeggiated_count += 1
        if span > 12:
            total_gt12 += 1
            if not has_arp:
                unmarked_gt12 += 1
        if span > 16:
            impossible_gt16 += 1

    total_chords = sum(1 for grp in chords_by_key.values() if len(grp) >= 2)
    arpeggiated_pct = round(arpeggiated_count / float(max(1, total_chords)) * 100.0, 2)
    if unmarked_gt12 > 0 or impossible_gt16 > 0:
        verdict = "FAIL"
    elif arpeggiated_count > 3 and arpeggiated_pct > 5.0:
        verdict = "WARN"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "unmarked_gt12": unmarked_gt12,
        "total_gt12": total_gt12,
        "total_chords": total_chords,
        "arpeggiated_chord_count": arpeggiated_count,
        "arpeggiated_pct": arpeggiated_pct,
        "impossible_span_gt16": impossible_gt16,
        "max_span_semitones": max_span,
    }


def evaluate_ledger_lines_and_octave_shifts(root: ET.Element) -> dict:
    """PR-E2 / PR-C2: Count notes exceeding 3 ledger lines with exact per-note diagnostics.

    Tracks clef changes by time cursor within each bar (handling `<backup>`/`<forward>` cleanly)
    and returns `excess_ledger_details` listing measure, staff, voice, pitch, active clef, and ledger count.
    """
    active_clef: dict[str, tuple[str, int]] = {"1": ("G", 2), "2": ("F", 4)}
    active_shift: dict[str, int] = {"1": 0, "2": 0}
    octave_shift_count = 0
    unclosed_shifts = 0
    notes_gt3_ledger = 0
    total_pitched_notes = 0
    total_measures = 0
    max_ledger = 0
    excess_details: list[dict] = []

    for m in root.findall(".//part/measure"):
        total_measures += 1
        b_num = int(m.attrib.get("number", "0"))
        bar_start_clef = dict(active_clef)
        # First pass: collect timed clef changes (cur_slot, staff, sign, line)
        clef_timeline: dict[str, list[tuple[int, tuple[str, int]]]] = {
            "1": [(0, bar_start_clef["1"])],
            "2": [(0, bar_start_clef["2"])],
        }
        cur = 0
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "note" and el.find("chord") is None:
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "attributes":
                for clef in el.findall("clef"):
                    st = str(clef.attrib.get("number", "1"))
                    sign = (clef.findtext("sign") or "G").strip().upper()
                    line = int(clef.findtext("line") or ("2" if sign == "G" else "4"))
                    clef_timeline.setdefault(st, [(0, bar_start_clef.get(st, ("G", 2)))]).append((max(0, cur), (sign, line)))

        def _clef_at_slot(st: str, sl: int) -> tuple[str, int]:
            best = bar_start_clef.get(st, ("G", 2))
            for t_sl, cl in clef_timeline.get(st, []):
                if t_sl <= sl:
                    best = cl
            return best

        cur = 0
        last_on = 0
        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "direction":
                osh = el.find(".//direction-type/octave-shift")
                if osh is not None:
                    st = (el.findtext("staff") or "1").strip()
                    otype = str(osh.attrib.get("type", "")).strip().lower()
                    size = int(osh.attrib.get("size", "8") or "8")
                    octs = max(1, (size - 1) // 7)
                    if otype == "down":
                        active_shift[st] = -7 * octs
                        octave_shift_count += 1
                    elif otype == "up":
                        active_shift[st] = 7 * octs
                        octave_shift_count += 1
                    elif otype == "stop":
                        active_shift[st] = 0
            elif el.tag == "note":
                is_ch = el.find("chord") is not None
                dur = int(el.findtext("duration", "0"))
                on = last_on if is_ch else cur
                if not is_ch:
                    last_on = cur
                    cur += dur
                p = el.find("pitch")
                if p is None:
                    continue
                total_pitched_notes += 1
                st = (el.findtext("staff") or "1").strip()
                voice = (el.findtext("voice") or "1").strip()
                step = (p.findtext("step") or "C").strip().upper()
                alter = int(p.findtext("alter") or "0")
                octv = int(p.findtext("octave") or "4")
                pos = octv * 7 + DIATONIC_STEP_IDX.get(step, 0) + active_shift.get(st, 0)
                sign, _ = _clef_at_slot(st, max(0, on))
                lo_line, hi_line = (18, 26) if sign == "F" else (30, 38)
                if pos > hi_line:
                    ledgers = (pos - hi_line) // 2
                elif pos < lo_line:
                    ledgers = (lo_line - pos) // 2
                else:
                    ledgers = 0
                if ledgers > max_ledger:
                    max_ledger = ledgers
                if ledgers > 3:
                    notes_gt3_ledger += 1
                    acc_s = "#" if alter == 1 else ("b" if alter == -1 else "")
                    excess_details.append({
                        "measure": b_num,
                        "staff": st,
                        "voice": voice,
                        "pitch": f"{step}{acc_s}{octv}",
                        "clef": sign,
                        "ledger_lines": ledgers,
                    })

        # Carry end-of-bar clef state into the next bar
        for st in ("1", "2"):
            if clef_timeline.get(st):
                active_clef[st] = clef_timeline[st][-1][1]

    for sh in active_shift.values():
        if sh != 0:
            unclosed_shifts += 1

    excess_pct = round(notes_gt3_ledger / float(max(1, total_pitched_notes)) * 100.0, 3)
    excess_per_bar = round(notes_gt3_ledger / float(max(1, total_measures)), 4)
    if unclosed_shifts > 0 or max_ledger > 5 or (notes_gt3_ledger > 6 and excess_pct > 1.0) or (total_pitched_notes >= 100 and excess_pct > 2.0):
        verdict = "FAIL"
    elif notes_gt3_ledger > 0:
        verdict = "WARN"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "notes_gt3_ledger_lines": notes_gt3_ledger,
        "total_pitched_notes": total_pitched_notes,
        "total_measures": total_measures,
        "excess_ledger_pct": excess_pct,
        "excess_ledger_per_bar": excess_per_bar,
        "max_ledger_lines": max_ledger,
        "octave_shift_count": octave_shift_count,
        "unclosed_octave_shifts": unclosed_shifts,
        "excess_ledger_details": excess_details,
    }


def evaluate_note_by_note_ground_truth(
    root: ET.Element,
    gt_notes: list[dict],
    full_bar_units: int,
    slot_tol: int = 1,
) -> dict:
    """PR-E4: True note-by-note ground-truth comparison (pitch + onset F1, hand accuracy, bar accuracy).

    Each item in `gt_notes` has keys: `measure` (int), `slot` (int), `pitch` (int MIDI), `hand` (1=RH, 2=LH).
    Matches against non-tied-continuation pitched attacks in `root` within `±slot_tol` slots.
    """
    est_notes: list[dict] = []
    for m in root.findall(".//part/measure"):
        b_num = int(m.attrib.get("number", "0"))
        cur, last_on = 0, 0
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
                if p is None:
                    continue
                # Skip tie_stop continuations so tied notes are counted once at their attack
                if any(t.attrib.get("type") == "stop" for t in el.findall("tie")):
                    continue
                step = (p.findtext("step") or "C").strip().upper()
                alter = int(p.findtext("alter") or "0")
                octv = int(p.findtext("octave") or "4")
                midi_p = (octv + 1) * 12 + STEP_MAP[step] + alter
                voice = (el.findtext("voice") or "1").strip()
                hand = 2 if voice in ("5", "6") else 1
                est_notes.append({"measure": b_num, "slot": on, "pitch": midi_p, "hand": hand})

    used_est: set[int] = set()
    matched = 0
    hand_correct = 0
    bar_exact = 0
    for gn in gt_notes:
        g_glob = int(gn["measure"]) * full_bar_units + int(gn["slot"])
        best_i = None
        best_d = slot_tol + 1
        for i, en in enumerate(est_notes):
            if i in used_est or en["pitch"] != int(gn["pitch"]):
                continue
            e_glob = int(en["measure"]) * full_bar_units + int(en["slot"])
            d = abs(e_glob - g_glob)
            if d <= slot_tol and d < best_d:
                best_d = d
                best_i = i
        if best_i is not None:
            used_est.add(best_i)
            matched += 1
            if est_notes[best_i]["hand"] == int(gn["hand"]):
                hand_correct += 1
            if est_notes[best_i]["measure"] == int(gn["measure"]):
                bar_exact += 1

    prec = matched / float(max(1, len(est_notes)))
    rec = matched / float(max(1, len(gt_notes)))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    hand_acc = hand_correct / float(max(1, matched))
    bar_acc = bar_exact / float(max(1, matched))
    return {
        "gt_count": len(gt_notes),
        "est_count": len(est_notes),
        "matched_count": matched,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "note_f1": round(f1, 4),
        "hand_accuracy": round(hand_acc, 4),
        "bar_accuracy": round(bar_acc, 4),
    }


def evaluate_cross_hand_same_pitch_overlaps(root: ET.Element) -> dict:
    """Count physically unplayable cross-hand same-pitch overlaps in MusicXML.

    Merges tied note chains into continuous key-hold intervals across measures on an exact
    rational quarter-note timeline, then checks every pair of RH vs LH intervals sharing the
    same MIDI pitch for strict temporal overlap: max(s1, s2) < min(e1, e2).
    """
    from fractions import Fraction

    measures = root.findall(".//part/measure")
    if not measures:
        return {"overlap_count": 0, "affected_bars": [], "examples": [], "verdict": "PASS"}

    has_lh_voices = any(
        (v.text or "").strip().isdigit() and int((v.text or "").strip()) >= 5
        for v in root.findall(".//part/measure/note/voice")
    )

    cur_div = 4
    global_bar_start = Fraction(0, 1)
    bar_bounds: list[tuple[Fraction, Fraction, int]] = []
    # open_spans[(hand, voice_str, midi_p)] = [start_q, end_q, midi_p, bar_num]
    open_spans: dict[tuple[int, str, int], list] = {}
    completed_spans: dict[int, list[tuple[Fraction, Fraction, int, int]]] = {1: [], 2: []}

    for m_idx, m in enumerate(measures):
        raw_num = (m.attrib.get("number") or str(m_idx + 1)).strip()
        try:
            bar_num = int(raw_num)
        except ValueError:
            bar_num = m_idx + 1

        div_el = m.find("./attributes/divisions")
        if div_el is not None and (div_el.text or "").strip().isdigit():
            cur_div = max(1, int(div_el.text.strip()))

        pos = 0
        last_note_pos = 0
        max_pos = 0

        for el in m:
            tag = el.tag
            if tag == "backup":
                d = int((el.findtext("duration") or "0").strip())
                pos = max(0, pos - d)
            elif tag == "forward":
                d = int((el.findtext("duration") or "0").strip())
                pos += d
                if pos > max_pos:
                    max_pos = pos
            elif tag == "note":
                if el.find("grace") is not None:
                    continue
                is_chord = el.find("chord") is not None
                dur = int((el.findtext("duration") or "0").strip())
                note_pos = last_note_pos if is_chord else pos
                if not is_chord:
                    last_note_pos = pos
                    pos += dur
                    if pos > max_pos:
                        max_pos = pos
                if el.find("rest") is not None or dur <= 0:
                    continue
                p_el = el.find("pitch")
                if p_el is None:
                    continue
                step = (p_el.findtext("step") or "").strip()
                oct_txt = (p_el.findtext("octave") or "").strip()
                if step not in STEP_MAP or not oct_txt:
                    continue
                alter = int((p_el.findtext("alter") or "0").strip())
                midi_p = (int(oct_txt) + 1) * 12 + STEP_MAP[step] + alter

                voice_str = (el.findtext("voice") or "1").strip()
                staff_str = (el.findtext("staff") or "1").strip()
                v_int = int(voice_str) if voice_str.isdigit() else 1
                hand = (2 if v_int >= 5 else 1) if has_lh_voices else (2 if staff_str == "2" else 1)

                tie_types = {(t.attrib.get("type") or "").strip().lower() for t in el.findall("tie")}
                has_stop = "stop" in tie_types
                has_start = "start" in tie_types

                g_start = global_bar_start + Fraction(note_pos, cur_div)
                g_end = global_bar_start + Fraction(note_pos + dur, cur_div)
                key = (hand, voice_str, midi_p)

                if has_stop and key in open_spans and open_spans[key][1] == g_start:
                    open_spans[key][1] = g_end
                    if not has_start:
                        sp = open_spans.pop(key)
                        completed_spans[hand].append((sp[0], sp[1], sp[2], sp[3]))
                else:
                    if key in open_spans:
                        sp = open_spans.pop(key)
                        completed_spans[hand].append((sp[0], sp[1], sp[2], sp[3]))
                    if has_start:
                        open_spans[key] = [g_start, g_end, midi_p, bar_num]
                    else:
                        completed_spans[hand].append((g_start, g_end, midi_p, bar_num))

        bar_end_q = global_bar_start + Fraction(max_pos, cur_div)
        bar_bounds.append((global_bar_start, bar_end_q, bar_num))
        global_bar_start = bar_end_q

    for (hand, _v, _p), sp in list(open_spans.items()):
        completed_spans[hand].append((sp[0], sp[1], sp[2], sp[3]))

    def _bar_at(q: Fraction) -> int:
        for b_s, b_e, b_n in bar_bounds:
            if b_s <= q < b_e:
                return b_n
        return bar_bounds[-1][2] if bar_bounds else 1

    rh_by_pitch: dict[int, list[tuple[Fraction, Fraction]]] = {}
    lh_by_pitch: dict[int, list[tuple[Fraction, Fraction]]] = {}
    for s, e, p, _ in completed_spans[1]:
        rh_by_pitch.setdefault(p, []).append((s, e))
    for s, e, p, _ in completed_spans[2]:
        lh_by_pitch.setdefault(p, []).append((s, e))

    overlaps: list[dict] = []
    for p in sorted(set(rh_by_pitch).intersection(lh_by_pitch)):
        rh_list = sorted(rh_by_pitch[p])
        lh_list = sorted(lh_by_pitch[p])
        for s1, e1 in rh_list:
            for s2, e2 in lh_list:
                if e2 <= s1:
                    continue
                if s2 >= e1:
                    break
                ov_start = max(s1, s2)
                overlaps.append(
                    {
                        "bar": _bar_at(ov_start),
                        "pitch": p,
                        "rh_span_q": [round(float(s1), 4), round(float(e1), 4)],
                        "lh_span_q": [round(float(s2), 4), round(float(e2), 4)],
                    }
                )

    overlaps.sort(key=lambda o: (o["bar"], o["pitch"], o["rh_span_q"][0]))
    affected_bars = sorted({o["bar"] for o in overlaps})
    return {
        "overlap_count": len(overlaps),
        "affected_bars": affected_bars,
        "examples": overlaps[:10],
        "verdict": "PASS" if not overlaps else "FAIL",
    }

def evaluate_xml_title_metadata(root: ET.Element) -> dict:
    """PR-E2: Check that MusicXML has a real non-placeholder <work-title>/<movement-title> (or credit title)."""
    work_t = (root.findtext("work/work-title") or "").strip()
    move_t = (root.findtext("movement-title") or "").strip()
    credit_t = ""
    for cr in root.findall("credit"):
        ctype = (cr.findtext("credit-type") or "").strip().lower()
        if ctype == "title":
            credit_t = (cr.findtext("credit-words") or "").strip()
            if credit_t:
                break
    title_text = work_t or move_t or credit_t
    has_wm = bool(work_t or move_t)
    has_credit = bool(credit_t)
    is_placeholder = title_text.strip().lower() in PLACEHOLDER_TITLES

    if has_wm and not is_placeholder:
        verdict = "PASS"
    elif has_credit and not is_placeholder:
        verdict = "WARN"
    else:
        verdict = "FAIL"
    return {
        "verdict": verdict,
        "has_work_or_movement_title": has_wm,
        "has_credit_title": has_credit,
        "title_text": title_text,
        "is_placeholder_title": is_placeholder,
    }


def _load_pedal_spans_for_eval(
    stage1_cal: dict,
    midi_path: Path | None,
    divisions: int,
    bar1_slot: int,
    threshold: int = 64,
) -> list[tuple[int, int]]:
    """Load raw CC64 sustain pedal intervals in global slot coordinates for PR-E2 Eval checks."""
    spans: list[tuple[int, int]] = []
    p_json_str = (stage1_cal.get("outputs") or {}).get("pedal_spans_json")
    if p_json_str and Path(p_json_str).is_file():
        data = json.loads(Path(p_json_str).read_text(encoding="utf-8"))
        for sp in data.get("spans") or []:
            s_sl = max(0, bar1_slot + int(round(float(sp["start_q"]) * divisions)))
            e_sl = max(s_sl, bar1_slot + int(round(float(sp["end_q"]) * divisions)))
            if e_sl > s_sl:
                spans.append((s_sl, e_sl))
        return spans

    cand_mid = None
    score_mid_str = (stage1_cal.get("outputs") or {}).get("score_mid")
    if score_mid_str and Path(score_mid_str).is_file():
        cand_mid = Path(score_mid_str)
    elif midi_path is not None and midi_path.is_file():
        cand_mid = midi_path
    if cand_mid is None:
        return []
    mid = mido.MidiFile(str(cand_mid))
    ticks_per_slot = mid.ticks_per_beat / float(divisions)
    raw_cc: list[tuple[int, int]] = []
    max_tick = 0
    for tr in mid.tracks:
        tk = 0
        for msg in tr:
            tk += msg.time
            if tk > max_tick:
                max_tick = tk
            if msg.type == "control_change" and msg.control == 64:
                raw_cc.append((tk, int(msg.value)))
    raw_cc.sort(key=lambda x: x[0])
    cur_start: int | None = None
    for tk, val in raw_cc:
        sl = max(0, int(round(tk / ticks_per_slot)))
        if val >= threshold:
            if cur_start is None:
                cur_start = sl
        else:
            if cur_start is not None:
                if sl > cur_start:
                    spans.append((cur_start, sl))
                cur_start = None
    if cur_start is not None:
        end_sl = max(cur_start, int(round(max_tick / ticks_per_slot)))
        if end_sl > cur_start:
            spans.append((cur_start, end_sl))
    return spans


def _probe_audio_duration_sec(audio_path: Path) -> float | None:
    """Return audio duration in seconds via soundfile.info(), falling back to ffprobe."""
    if not audio_path.is_file():
        return None
    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        if info.frames > 0 and info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    import shutil
    import subprocess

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


def check_mp3_wav_duration_match(
    wav_path: Path,
    mp3_path: Path | None,
    max_diff_sec: float = 1.5,
) -> dict:
    """Verify sibling MP3 deliverable duration matches WAV within `max_diff_sec` when MP3 exists."""
    if mp3_path is None or not mp3_path.is_file():
        return {"mp3_present": False, "mp3_duration_ok": True, "mp3_dur_sec": None, "wav_dur_sec": None}
    wav_dur = _probe_audio_duration_sec(wav_path)
    mp3_dur = _probe_audio_duration_sec(mp3_path)
    ok = (
        wav_dur is not None
        and mp3_dur is not None
        and abs(mp3_dur - wav_dur) <= max_diff_sec
    )
    return {
        "mp3_present": True,
        "mp3_duration_ok": bool(ok),
        "mp3_dur_sec": round(mp3_dur, 2) if mp3_dur is not None else None,
        "wav_dur_sec": round(wav_dur, 2) if wav_dur is not None else None,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Run full-pipeline Eval Gates against eval_rubric_v2.json")
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--triage", required=True)
    ap.add_argument("--pitch-audit", required=True)
    ap.add_argument("--dynamics-plan", required=True)
    ap.add_argument("--dynamics-csv", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--skip-pdf", action="store_true", help="Allow running all non-PDF Eval Gate checks without a PDF")
    ap.add_argument("--midi", required=True)
    ap.add_argument("--orig-audio", required=True)
    ap.add_argument("--cal-audio", required=True)
    ap.add_argument("--ab-dir", required=False, default="")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--beats-per-bar", type=int, required=True)
    ap.add_argument("--first-downbeat", type=float, required=True)
    ap.add_argument("--stage1-cal", default=None, help="Optional Stage 1 stage1_calibration.json")
    ap.add_argument("--style-profile", default=None, help="Optional v3.0 style profile JSON or ID for dynamic rubric thresholds")
    ap.add_argument("--pdf-visually-inspected", action="store_true")
    ap.add_argument("--rubato-verified", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    triage = json.loads(Path(args.triage).read_text(encoding="utf-8"))
    pitch_audit = json.loads(Path(args.pitch_audit).read_text(encoding="utf-8"))
    stage1_cal = (
        json.loads(Path(args.stage1_cal).read_text(encoding="utf-8"))
        if args.stage1_cal and Path(args.stage1_cal).is_file()
        else {}
    )

    # Stage 0 metrics
    rec_name = triage.get("recommended_filename")
    cand = next((c for c in triage["candidates"] if c["filename"] == rec_name), triage["candidates"][0])
    s0_integrity = evaluate_s0_audio_integrity(
        int(cand["clipping_count"]),
        int(cand["click_jumps_gt_0.1"]),
        int(cand["dropouts_lt_-70dB"]),
    )
    cancel_pct = cand["strong_harmonic_mono_cancel_gt_6dB_pct"]
    s0_mono = "PASS" if cancel_pct < 12.0 else ("WARN" if cancel_pct <= 25.0 else "FAIL")
    pad2s_verified = float(stage1_cal.get("leading_silence_pad_sec", 0.0)) >= 1.5
    s0_lead = "PASS" if (cand["first_note_sec"] >= 0.15 or pad2s_verified) else "WARN"

    # XML audit (Stage 1 & Stage 3 & Stage 4 wedges)
    tree = ET.parse(args.xml)
    root = tree.getroot()
    measures = root.findall(".//part/measure")
    divisions = int(root.findtext(".//attributes/divisions", "2"))
    beat_type = int(root.findtext(".//attributes/time/beat-type", "4"))
    full_bar_units = (args.beats_per_bar * divisions * 4) // beat_type
    beat_units = max(1, (divisions * 4) // beat_type)
    clef_eval = evaluate_problematic_clef_changes(root, min_hold_bars=2)
    mid_clef_changes = int(clef_eval["problematic_clef_changes"])
    visible_rests = sum(1 for n in root.findall(".//note") if n.find("rest") is not None and n.attrib.get("print-object") != "no")
    types = Counter(el.text for el in root.findall(".//note/type"))
    selected_grid = int((stage1_cal.get("calibration") or {}).get("grid", 2))
    spurious_16_32 = count_spurious_16_32_notes(root, selected_grid)
    total_syms = max(1, sum(types.values()))
    spurious_pct = 100.0 * spurious_16_32 / total_syms

    max_voices_per_hand = evaluate_max_voices_per_hand(root)
    dur_errors = 0
    pickup_aligned = True
    pickup_exceeds_half_bar_xml = False
    all_chords: dict[tuple[int, str, str, int], list[tuple[int, bool]]] = {}
    unclosed_ties = 0
    open_ties: dict[tuple[str, int], int] = {}
    beat_onsets = [0] * args.beats_per_bar

    for m in measures:
        m_num = int(m.attrib["number"])
        is_pickup = (m_num == 0) or (m.attrib.get("implicit") == "yes")
        vdur: dict[str, int] = {}
        vh1, vh2 = set(), set()
        chords: dict[tuple[str, str, int], list[tuple[int, bool]]] = {}
        cur, last_on = 0, 0

        for el in m:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "note":
                v = el.findtext("voice", "1")
                st = el.findtext("staff", "1")
                (vh1 if st == "1" else vh2).add(v)
                is_ch = el.find("chord") is not None
                dur = int(el.findtext("duration", "0"))
                on = last_on if is_ch else cur
                if not is_ch:
                    last_on = cur
                    cur += dur
                    vdur[v] = vdur.get(v, 0) + dur
                p = el.find("pitch")
                if p is not None:
                    midi_p = (int(p.findtext("octave")) + 1) * 12 + STEP_MAP[p.findtext("step")] + int(p.findtext("alter", "0"))
                    has_arp = el.find(".//notations/arpeggiate") is not None
                    chords.setdefault((st, v, on), []).append((midi_p, has_arp))
                    ts = any(t.attrib.get("type") == "stop" for t in el.findall("tie"))
                    te = any(t.attrib.get("type") == "start" for t in el.findall("tie"))
                    if not ts and not is_pickup:
                        b_idx = min(args.beats_per_bar - 1, max(0, on // beat_units))
                        beat_onsets[b_idx] += 1
                    tkey = (st, midi_p)
                    if ts:
                        if open_ties.get(tkey, 0) > 0:
                            open_ties[tkey] -= 1
                        else:
                            unclosed_ties += 1
                    if te:
                        open_ties[tkey] = open_ties.get(tkey, 0) + 1

        for (st_k, v_k, on_k), grp in chords.items():
            all_chords[(m_num, st_k, v_k, on_k)] = grp

        # max_voices_per_hand is computed by hand via evaluate_max_voices_per_hand(root)
        if is_pickup:
            uniq = set(vdur.values())
            max_pickup_units = max(1, full_bar_units // 2)
            if not uniq or len(uniq) > 1 or not (0 < next(iter(uniq)) <= full_bar_units):
                dur_errors += 1
                pickup_aligned = False
            elif next(iter(uniq)) > max_pickup_units:
                pickup_exceeds_half_bar_xml = True
        else:
            if any(tot != full_bar_units for tot in vdur.values()):
                dur_errors += 1
    unclosed_ties += sum(open_ties.values())

    wedges = Counter(el.attrib.get("type") for el in root.findall(".//direction-type/wedge"))
    unclosed_wedges = abs((wedges.get("crescendo", 0) + wedges.get("diminuendo", 0)) - wedges.get("stop", 0))

    # MIDI audit (Stage 4 R1)
    mid = mido.MidiFile(args.midi)
    rh_vels, lh_vels = [], []
    for tr in mid.tracks:
        ons = [m.velocity for m in tr if m.type == "note_on" and m.velocity > 0]
        if not ons:
            continue
        if "Left" in tr.name or any(m.type == "control_change" for m in tr):
            lh_vels.extend(ons)
        else:
            rh_vels.extend(ons)
    rh_med = float(np.median(rh_vels)) if rh_vels else 0.0
    lh_med = float(np.median(lh_vels)) if lh_vels else 0.0
    lh_max = int(max(lh_vels)) if lh_vels else 0
    all_vels = rh_vels + lh_vels
    placeholder_only = len(set(all_vels)) <= 1 and (all_vels[0] == 100 if all_vels else True)

    # Acoustic closed-loop audit (Stage 4 R2)
    orig_d, sr_o = sf.read(args.orig_audio, dtype="float64", always_2d=True)
    cal_d, sr_c = sf.read(args.cal_audio, dtype="float64", always_2d=True)
    nan_inf = int(np.sum(np.isnan(cal_d)) + np.sum(np.isinf(cal_d)))
    pk_db = 20.0 * np.log10(float(np.max(np.abs(cal_d))) + 1e-12)
    tail_db = 20.0 * np.log10(float(np.std(cal_d[-int(sr_c * 0.5) :])) + 1e-12)
    tail_snr = float(pk_db - tail_db)

    m_o, m_c = orig_d.mean(axis=1), cal_d.mean(axis=1)
    sp_o = np.abs(np.fft.rfft(m_o))
    fs_o = np.fft.rfftfreq(len(m_o), 1.0 / sr_o)
    sp_c = np.abs(np.fft.rfft(m_c))
    fs_c = np.fft.rfftfreq(len(m_c), 1.0 / sr_c)
    pct_o_150 = 100.0 * float(np.sum(sp_o[(fs_o >= 20) & (fs_o < 150)] ** 2) / (np.sum(sp_o ** 2) + 1e-12))
    pct_c_150 = 100.0 * float(np.sum(sp_c[(fs_c >= 20) & (fs_c < 150)] ** 2) / (np.sum(sp_c ** 2) + 1e-12))
    band_150_diff = abs(pct_c_150 - pct_o_150)

    tmap = load_tempo_map(args.stage1_cal, args.bpm, args.beats_per_bar, beat_type, args.first_downbeat)
    num_full_bars = len(measures) - (1 if int(measures[0].attrib["number"]) == 0 else 0)
    lh_errs, rh_errs = [], []
    orig_env, cal_env = [], []
    for b in range(1, num_full_bars + 1):
        t0, t1 = tmap.bar_bounds_sec(b)
        o_lh = band_db(m_o, sr_o, t0, t1, 45, 350)
        c_lh = band_db(m_c, sr_c, t0, t1, 45, 350)
        o_rh = band_db(m_o, sr_o, t0, t1, 350, 3500)
        c_rh = band_db(m_c, sr_c, t0, t1, 350, 3500)
        lh_errs.append(c_lh - o_lh)
        rh_errs.append(c_rh - o_rh)
        orig_env.append(0.5 * (o_lh + o_rh))
        cal_env.append(0.5 * (c_lh + c_rh))
    med_lh_err = float(np.median(lh_errs)) if lh_errs else 0.0
    med_rh_err = float(np.median(rh_errs)) if rh_errs else 0.0
    if len(orig_env) >= 3 and np.std(orig_env) > 1e-6 and np.std(cal_env) > 1e-6:
        env_corr = float(np.corrcoef(orig_env, cal_env)[0, 1])
    else:
        env_corr = 1.0

    profile = load_style_profile(args.style_profile) if args.style_profile else None
    dyn_rubric = (profile or {}).get("eval_rubric")
    s1_min_r = float((dyn_rubric or {}).get("s1_min_circular_r_pass", 0.70))
    s1_max_drift = float((dyn_rubric or {}).get("s1_max_drift_ms_pass", 30.0))
    s1_req_db_peak = bool((dyn_rubric or {}).get("s1_require_downbeat_peak", True))
    s1_sp16_pass = float((dyn_rubric or {}).get("s1_spurious_16_pass_pct", 2.0))
    s1_sp16_warn = float((dyn_rubric or {}).get("s1_spurious_16_warn_pct", 8.0))
    s3_sp16_pass = int((dyn_rubric or {}).get("s3_max_spurious_16_pass", 0))
    s3_sp16_warn = int((dyn_rubric or {}).get("s3_max_spurious_16_warn", 5))
    s3_sp16_pass_pct = (dyn_rubric or {}).get("s3_spurious_16_pass_pct")
    s3_sp16_warn_pct = (dyn_rubric or {}).get("s3_spurious_16_warn_pct")
    s3_clef_pass = int((dyn_rubric or {}).get("s3_max_mid_clef_changes_pass", 0))
    rest_metrics = evaluate_per_hand_rests(root)
    rests_per_bar = rest_metrics["rests_per_bar"]
    first_is_pickup = bool(measures and (int(measures[0].attrib.get("number", "1")) == 0 or measures[0].attrib.get("implicit") == "yes"))
    bar1_slot_eval = full_bar_units if first_is_pickup else 0
    pedal_style_eval = str(((profile or {}).get("dynamics") or {}).get("pedal_style", "legato_harmonic"))
    eng_cfg_eval = (profile or {}).get("engraving") or {}
    default_sus_cap = 0.0 if pedal_style_eval == "dry_articulated" else (2.0 if pedal_style_eval == "rhythmic_half_pedal" else 4.0)
    max_sus_beats_eval = float(eng_cfg_eval.get("max_pedal_sustain_beats", default_sus_cap))
    eval_pedal_spans = _load_pedal_spans_for_eval(stage1_cal, Path(args.midi), divisions, bar1_slot_eval)
    sustain_eval = evaluate_sustain_ratio(
        root, eval_pedal_spans, full_bar_units, divisions, max_sustain_beats=max_sus_beats_eval, pedal_style=pedal_style_eval
    )
    audio_sustain_ev = detect_audio_sustain_evidence(m_o, sr_o) if (len(m_o) > 0 and sr_o > 0) else None
    pedal_eval = evaluate_xml_pedal_coverage(
        root,
        eval_pedal_spans,
        full_bar_units,
        pedal_style=pedal_style_eval,
        audio_sustain_evidence=audio_sustain_ev,
    )
    span_eval = evaluate_hand_spans(all_chords)
    unmarked_gt12 = span_eval["unmarked_gt12"]
    ledger_eval = evaluate_ledger_lines_and_octave_shifts(root)
    overlap_eval = evaluate_cross_hand_same_pitch_overlaps(root)
    title_eval = evaluate_xml_title_metadata(root)

    if dyn_rubric:
        rpb_pass = float(dyn_rubric.get("s3_max_rests_per_bar_pass", 2.5))
        rpb_warn = float(dyn_rubric.get("s3_max_rests_per_bar_warn", 4.0))
        base_rests_status = "PASS" if (dur_errors == 0 and rests_per_bar <= rpb_pass) else ("WARN" if dur_errors == 0 and rests_per_bar <= rpb_warn else "FAIL")
    else:
        base_rests_status = "PASS" if (dur_errors == 0 and visible_rests <= 100) else ("WARN" if dur_errors == 0 and visible_rests <= 160 else "FAIL")
    if "FAIL" in (base_rests_status, sustain_eval["verdict"], pedal_eval["verdict"]):
        s3_rests_status = "FAIL"
    elif "WARN" in (base_rests_status, sustain_eval["verdict"], pedal_eval["verdict"]):
        s3_rests_status = "WARN"
    else:
        s3_rests_status = "PASS"

    # Real Stage 1 tempo & downbeat checks (profile-aware)
    r_val, max_drift_ms = measure_tempo_lock(m_o, sr_o, args.bpm, args.first_downbeat, tempo_map=tmap)
    rubato_ok = bool(args.rubato_verified) or tmap.is_rubato
    if r_val >= s1_min_r and max_drift_ms <= s1_max_drift:
        s1_tempo_status = "PASS"
    elif rubato_ok or (r_val >= max(0.35, s1_min_r - 0.20) and max_drift_ms <= max(60.0, s1_max_drift * 2.0)):
        s1_tempo_status = "WARN"
    else:
        s1_tempo_status = "FAIL"

    # Check BarMap pickup <= half bar as well as XML Bar 0
    bm_pickup_q = float(((stage1_cal.get("bar_map") or {}).get("pickup_quarters", 0.0)) or 0.0)
    pickup_exceeds_half_bar = bool(bm_pickup_q > 0.5 * tmap.bar_quarters + 1e-6) or pickup_exceeds_half_bar_xml

    audio_phase = evaluate_audio_phase_windows(
        mono=m_o,
        sr=sr_o,
        tmap=tmap,
        num_full_bars=num_full_bars,
        stage1_cal=stage1_cal,
    )

    s1_downbeat_status = evaluate_s1_downbeat_status(
        audio_phase_verdict=audio_phase["verdict"],
        pickup_exceeds_half_bar=pickup_exceeds_half_bar,
        pickup_aligned=pickup_aligned,
        beat_onsets=beat_onsets,
        require_downbeat_peak=s1_req_db_peak,
    )

    s3_play_status = evaluate_s3_playability_notation(
        unmarked_gt12=unmarked_gt12,
        impossible_span_gt16=span_eval["impossible_span_gt16"],
        unclosed_ties=unclosed_ties,
        ledger_verdict=ledger_eval["verdict"],
        overlap_verdict=overlap_eval["verdict"],
        span_verdict=span_eval["verdict"],
        spurious_16_32=spurious_16_32,
        total_syms=total_syms,
        selected_grid=selected_grid,
        s3_sp16_pass=s3_sp16_pass,
        s3_sp16_warn=s3_sp16_warn,
        s3_sp16_pass_pct=s3_sp16_pass_pct,
        s3_sp16_warn_pct=s3_sp16_warn_pct,
    )

    pdf_ok = bool(args.pdf) and Path(args.pdf).is_file() and Path(args.pdf).stat().st_size > 1000
    xml_ok = Path(args.xml).is_file() and Path(args.xml).stat().st_size > 200
    midi_ok = Path(args.midi).is_file() and Path(args.midi).stat().st_size > 100
    cal_wav_ok = Path(args.cal_audio).is_file() and Path(args.cal_audio).stat().st_size > 1000
    cal_mp3_path = Path(args.cal_audio).with_suffix(".mp3") if cal_wav_ok else None
    mp3_dur_check = check_mp3_wav_duration_match(Path(args.cal_audio), cal_mp3_path)
    plan_ok = Path(args.dynamics_plan).is_file() and Path(args.dynamics_csv).is_file()
    ab_ok = bool(args.ab_dir) and Path(args.ab_dir).is_dir() and any(Path(args.ab_dir).glob("AB_*.wav"))

    statuses = {
        "s0_audio_integrity": (s0_integrity, {"clips": cand["clipping_count"], "jumps": cand["click_jumps_gt_0.1"], "dropouts": cand["dropouts_lt_-70dB"]}),
        "s0_mono_coherence": (s0_mono, {"mono_cancel_gt6dB_pct": cancel_pct, "selected": rec_name}),
        "s0_leading_note": (s0_lead, {"first_note_sec": cand["first_note_sec"], "pad2s_verified": pad2s_verified}),
        "s1_tempo_lock": (s1_tempo_status, {"bpm": args.bpm, "tempo_mode": tmap.mode, "circular_R": r_val, "max_drift_ms": max_drift_ms}),
        "s1_downbeat_meter": (
            s1_downbeat_status,
            {
                "beats_per_bar": args.beats_per_bar,
                "beat_type": beat_type,
                "beat_onsets": beat_onsets,
                "pickup_aligned": pickup_aligned,
                "pickup_exceeds_half_bar": pickup_exceeds_half_bar,
                "audio_phase_verdict": audio_phase["verdict"],
                "misaligned_bar_ranges": audio_phase["misaligned_bar_ranges"],
                "half_bar_shift_ranges": audio_phase["half_bar_shift_ranges"],
                "suggested_first_downbeat": audio_phase["suggested_first_downbeat"],
            },
        ),
        "s1_grid_cleanliness": ("PASS" if spurious_pct < s1_sp16_pass else ("WARN" if spurious_pct <= s1_sp16_warn else "FAIL"), {"spurious_16_32_pct": round(spurious_pct, 2)}),
        "s2_clash_ghost_audit": ("PASS" if pitch_audit["confirmed_ghost_count"] == 0 else "FAIL", {"confirmed_ghosts": pitch_audit["confirmed_ghost_count"]}),
        "s2_out_of_scale_verify": ("PASS" if pitch_audit["out_of_scale_checked_pct"] == 100.0 else "FAIL", {"oos_count": pitch_audit["out_of_scale_count"], "weak_oos": pitch_audit["weak_out_of_scale_count"]}),
        "s3_r1_clefs_voices": ("PASS" if (mid_clef_changes <= s3_clef_pass and max_voices_per_hand <= 2) else ("WARN" if mid_clef_changes <= max(4, s3_clef_pass + 2) and max_voices_per_hand <= 2 else "FAIL"), {"mid_clef_changes": mid_clef_changes, "mid_bar_clef_changes": clef_eval["mid_bar_clef_changes"], "short_clef_flickers": clef_eval["short_clef_flickers"], "total_clef_changes": clef_eval["total_clef_changes"], "max_voices_per_hand": max_voices_per_hand}),
        "s3_r1_rests_durations": (
            s3_rests_status,
            {
                "dur_errors": dur_errors,
                "visible_rests": rest_metrics["visible_rests"],
                "rh_visible_rests": rest_metrics["rh_visible_rests"],
                "lh_visible_rests": rest_metrics["lh_visible_rests"],
                "rests_per_bar": rest_metrics["rests_per_bar"],
                "rh_rests_per_bar": rest_metrics["rh_rests_per_bar"],
                "lh_rests_per_bar": rest_metrics["lh_rests_per_bar"],
                "sustain_ratio": sustain_eval["sustain_ratio"],
                "sustain_status": sustain_eval["verdict"],
                "xml_cc64_coverage_ratio": pedal_eval["xml_cc64_coverage_ratio"],
                "xml_pedal_count": pedal_eval["xml_pedal_count"],
                "xml_pedal_valid_sequence": pedal_eval["valid_sequence"],
                "raw_cc64_span_count": pedal_eval["raw_cc64_span_count"],
                "pedal_status": pedal_eval["verdict"],
                "audio_sustain_detected": bool((audio_sustain_ev or {}).get("sustain_detected", False)),
                "audio_sustain_tail_ratio": float((audio_sustain_ev or {}).get("median_tail_ratio", 0.0)),
                "missing_cc64_warning": pedal_eval.get("missing_cc64_warning"),
            },
        ),
        "s3_r1_playability_notation": (
            s3_play_status,
            {
                "unmarked_gt12": unmarked_gt12,
                "total_gt12": span_eval["total_gt12"],
                "arpeggiated_chord_count": span_eval["arpeggiated_chord_count"],
                "impossible_span_gt16": span_eval["impossible_span_gt16"],
                "max_span_semitones": span_eval["max_span_semitones"],
                "unclosed_ties": unclosed_ties,
                "spurious_16_32": spurious_16_32,
                "spurious_16_32_pct": round(spurious_pct, 2),
                "notes_gt3_ledger_lines": ledger_eval["notes_gt3_ledger_lines"],
                "max_ledger_lines": ledger_eval["max_ledger_lines"],
                "octave_shift_count": ledger_eval["octave_shift_count"],
                "unclosed_octave_shifts": ledger_eval["unclosed_octave_shifts"],
                "ledger_status": ledger_eval["verdict"],
                "cross_hand_same_pitch_overlaps": overlap_eval["overlap_count"],
                "cross_hand_overlap_bars": overlap_eval["affected_bars"],
                "cross_hand_overlap_status": overlap_eval["verdict"],
            },
        ),
        "s3_r2_pdf_visual": (
            "FAIL" if (not (pdf_ok or args.skip_pdf) or title_eval["verdict"] == "FAIL") else ("PASS" if (pdf_ok and args.pdf_visually_inspected and title_eval["verdict"] == "PASS") else "WARN"),
            {
                "pdf_exists": pdf_ok,
                "pdf_skipped": bool(args.skip_pdf),
                "visually_inspected": args.pdf_visually_inspected,
                "title_status": title_eval["verdict"],
                "title_text": title_eval["title_text"],
                "has_work_or_movement_title": title_eval["has_work_or_movement_title"],
            },
        ),
        "s4_plan_before_exec": ("PASS" if plan_ok else "FAIL", {"plan_md": Path(args.dynamics_plan).is_file(), "envelope_csv": Path(args.dynamics_csv).is_file()}),
        "s4_r1_static_dynamics": (evaluate_s4_r1_static_dynamics(placeholder_only, rh_med, lh_med, lh_max, unclosed_wedges, eval_rubric=dyn_rubric), {"rh_med": rh_med, "lh_med": lh_med, "lh_max": lh_max, "unclosed_wedges": unclosed_wedges}),
        "s4_r2_acoustic_match": (evaluate_s4_r2_acoustic_match(nan_inf, pk_db, tail_snr, env_corr), {"nan_inf": nan_inf, "peak_dBFS": round(pk_db, 2), "tail_snr_dB": round(tail_snr, 1), "envelope_corr_r": round(env_corr, 3), "median_lh_err_dB": round(med_lh_err, 2), "median_rh_err_dB": round(med_rh_err, 2), "band_20_150_pct_diff": round(band_150_diff, 2)}),
        "s5_deliverables_complete": (
            "FAIL" if (mp3_dur_check["mp3_present"] and not mp3_dur_check["mp3_duration_ok"])
            else (
                "PASS" if ((pdf_ok or args.skip_pdf) and xml_ok and midi_ok and cal_wav_ok and ab_ok)
                else ("WARN" if ((pdf_ok or args.skip_pdf) and xml_ok and midi_ok and cal_wav_ok) else "FAIL")
            ),
            {
                "pdf_ok": pdf_ok,
                "pdf_skipped": bool(args.skip_pdf),
                "xml_ok": xml_ok,
                "midi_ok": midi_ok,
                "cal_wav_ok": cal_wav_ok,
                "ab_excerpts_ok": ab_ok,
                **mp3_dur_check,
            },
        ),
    }

    blocking_fails = []
    out_stages = []
    for st in rubric["stages"]:
        checks_out = []
        for chk in st["checks"]:
            cid = chk["id"]
            status, measured = statuses[cid]
            if status == "FAIL" and chk.get("blocking", True):
                blocking_fails.append(cid)
            checks_out.append({"id": cid, "status": status, "blocking": chk.get("blocking", True), "measured": measured})
        out_stages.append({"stage_id": st["stage_id"], "name": st["name"], "checks": checks_out})

    summary = {
        "schema_version": "3.0",
        "style_profile": (profile or {}).get("profile_id", "default"),
        "overall_verdict": "PASS" if not blocking_fails else "FAIL",
        "blocking_fails": blocking_fails,
        "stages": out_stages,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Eval Gate Runner Verdict: {summary['overall_verdict']} (blocking_fails={len(blocking_fails)})")
    for st in out_stages:
        for c in st["checks"]:
            print(f"  [{c['status']:4s}] {c['id']:28s} -> {c['measured']}")
    if blocking_fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
