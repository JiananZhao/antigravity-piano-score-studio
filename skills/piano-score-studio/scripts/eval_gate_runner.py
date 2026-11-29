"""Eval Gate Runner: Evaluate all 6 stages against agent/eval_rubric_v2.json and emit eval_report.json."""

from __future__ import annotations

import argparse
import json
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
    s0_integrity = "PASS" if (cand["clipping_count"] == 0 and cand["click_jumps_gt_0.1"] == 0 and cand["dropouts_lt_-70dB"] == 0) else (
        "WARN" if (cand["clipping_count"] <= 3 and cand["dropouts_lt_-70dB"] == 0) else "FAIL"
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
    clefs = root.findall(".//clef")
    mid_clef_changes = max(0, len(clefs) - 2)
    visible_rests = sum(1 for n in root.findall(".//note") if n.find("rest") is not None and n.attrib.get("print-object") != "no")
    types = Counter(el.text for el in root.findall(".//note/type"))
    selected_grid = int((stage1_cal.get("calibration") or {}).get("grid", 2))
    if selected_grid >= 4:
        # P1-6: when Stage 1 deliberately chose a 16th-note grid, only count isolated/unbeamed 16th/32nd notes
        spurious_16_32 = sum(
            1
            for n in root.findall(".//note")
            if n.find("rest") is None
            and (n.findtext("type") in ("16th", "32nd"))
            and n.find("beam") is None
        )
    else:
        spurious_16_32 = types.get("16th", 0) + types.get("32nd", 0)
    total_syms = max(1, sum(types.values()))
    spurious_pct = 100.0 * spurious_16_32 / total_syms

    max_voices_per_hand = 1
    dur_errors = 0
    pickup_aligned = True
    pickup_exceeds_half_bar_xml = False
    unmarked_gt12 = 0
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

        for grp in chords.values():
            if len(grp) >= 2:
                pitches = [x[0] for x in grp]
                if (max(pitches) - min(pitches)) > 12 and not any(x[1] for x in grp):
                    unmarked_gt12 += 1

        max_voices_per_hand = max(max_voices_per_hand, len(vh1), len(vh2))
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
    s3_clef_pass = int((dyn_rubric or {}).get("s3_max_mid_clef_changes_pass", 0))
    n_measures_total = max(1, len(measures))
    rests_per_bar = visible_rests / n_measures_total
    if dyn_rubric:
        rpb_pass = float(dyn_rubric.get("s3_max_rests_per_bar_pass", 2.5))
        rpb_warn = float(dyn_rubric.get("s3_max_rests_per_bar_warn", 4.0))
        s3_rests_status = "PASS" if (dur_errors == 0 and rests_per_bar <= rpb_pass) else ("WARN" if dur_errors == 0 and rests_per_bar <= rpb_warn else "FAIL")
    else:
        s3_rests_status = "PASS" if (dur_errors == 0 and visible_rests <= 100) else ("WARN" if dur_errors == 0 and visible_rests <= 160 else "FAIL")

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

    if unmarked_gt12 > 0 or unclosed_ties > 0:
        s3_play_status = "FAIL"
    elif spurious_16_32 <= s3_sp16_pass:
        s3_play_status = "PASS"
    elif spurious_16_32 <= s3_sp16_warn:
        s3_play_status = "WARN"
    else:
        s3_play_status = "FAIL"

    pdf_ok = bool(args.pdf) and Path(args.pdf).is_file() and Path(args.pdf).stat().st_size > 1000
    xml_ok = Path(args.xml).is_file() and Path(args.xml).stat().st_size > 200
    midi_ok = Path(args.midi).is_file() and Path(args.midi).stat().st_size > 100
    cal_wav_ok = Path(args.cal_audio).is_file() and Path(args.cal_audio).stat().st_size > 1000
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
        "s3_r1_clefs_voices": ("PASS" if (mid_clef_changes <= s3_clef_pass and max_voices_per_hand <= 2) else ("WARN" if mid_clef_changes <= max(4, s3_clef_pass + 2) and max_voices_per_hand <= 2 else "FAIL"), {"mid_clef_changes": mid_clef_changes, "max_voices_per_hand": max_voices_per_hand}),
        "s3_r1_rests_durations": (s3_rests_status, {"dur_errors": dur_errors, "visible_rests": visible_rests, "rests_per_bar": round(rests_per_bar, 2)}),
        "s3_r1_playability_notation": (s3_play_status, {"unmarked_gt12": unmarked_gt12, "unclosed_ties": unclosed_ties, "spurious_16_32": spurious_16_32}),
        "s3_r2_pdf_visual": ("PASS" if (pdf_ok and args.pdf_visually_inspected) else ("WARN" if (pdf_ok or args.skip_pdf) else "FAIL"), {"pdf_exists": pdf_ok, "pdf_skipped": bool(args.skip_pdf), "visually_inspected": args.pdf_visually_inspected}),
        "s4_plan_before_exec": ("PASS" if plan_ok else "FAIL", {"plan_md": Path(args.dynamics_plan).is_file(), "envelope_csv": Path(args.dynamics_csv).is_file()}),
        "s4_r1_static_dynamics": (evaluate_s4_r1_static_dynamics(placeholder_only, rh_med, lh_med, lh_max, unclosed_wedges, eval_rubric=dyn_rubric), {"rh_med": rh_med, "lh_med": lh_med, "lh_max": lh_max, "unclosed_wedges": unclosed_wedges}),
        "s4_r2_acoustic_match": (evaluate_s4_r2_acoustic_match(nan_inf, pk_db, tail_snr, env_corr), {"nan_inf": nan_inf, "peak_dBFS": round(pk_db, 2), "tail_snr_dB": round(tail_snr, 1), "envelope_corr_r": round(env_corr, 3), "median_lh_err_dB": round(med_lh_err, 2), "median_rh_err_dB": round(med_rh_err, 2), "band_20_150_pct_diff": round(band_150_diff, 2)}),
        "s5_deliverables_complete": (
            "PASS" if ((pdf_ok or args.skip_pdf) and xml_ok and midi_ok and cal_wav_ok and ab_ok)
            else ("WARN" if ((pdf_ok or args.skip_pdf) and xml_ok and midi_ok and cal_wav_ok) else "FAIL"),
            {"pdf_ok": pdf_ok, "pdf_skipped": bool(args.skip_pdf), "xml_ok": xml_ok, "midi_ok": midi_ok, "cal_wav_ok": cal_wav_ok, "ab_excerpts_ok": ab_ok},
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
