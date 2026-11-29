#!/usr/bin/env python3
"""Piano Score Studio (v3.0) — One-Command Solo Piano Audio-to-Score & Calibrated Render CLI.

Usage:
    python piano_studio.py input.wav -o output/my_song
    python piano_studio.py input_dir/ -o output/my_song --engine transkun --skip-render
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "skills" / "piano-score-studio" / "scripts"
REFS_DIR = ROOT / "skills" / "piano-score-studio" / "references"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from project_manifest import (  # noqa: E402
    compute_run_params_hash,
    create_manifest,
    invalidate_stale_stages,
    is_stage_done,
    load_manifest,
    save_manifest,
    set_stage_status,
)


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")
    return cleaned or "PianoPiece"


def _run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== [{label}] ===")
    print("  $", " ".join(str(x) for x in cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"Stage '{label}' failed with exit code {proc.returncode}.")


def _count_full_bars_from_xml(xml_path: Path) -> int:
    root = ET.parse(xml_path).getroot()
    measures = root.findall(".//part/measure")
    if not measures:
        return 1
    return max(1, len(measures) - (1 if int(measures[0].attrib.get("number", "1")) == 0 else 0))


def build_stage3_engrave_cmd(
    *,
    py: str,
    scripts_dir: Path,
    midi_path: Path,
    audio_path: Path,
    title: str,
    bpm: str | float,
    beats_per_bar: str | int,
    beat_type: str | int,
    grid: str | int,
    first_downbeat: str | float,
    key_fifths: str | int,
    style_profile: str,
    out_xml: Path,
    stage1_cal: Path | None = None,
    dynamics_csv: Path | None = None,
    pedal_spans_json: Path | None = None,
    bar_overrides: Path | None = None,
    composer: str | None = None,
    tempo_text: str | None = None,
    out_pdf: Path | None = None,
    musescore: str | None = None,
) -> list[str]:
    """Build the canonical Stage 3 engraving CLI command shared by production and benchmarks."""
    cmd = [
        py,
        str(scripts_dir / "stage3_engrave_study_score.py"),
        "--midi", str(midi_path),
        "--audio", str(audio_path),
        "--title", str(title),
        "--bpm", str(bpm),
        "--beats-per-bar", str(beats_per_bar),
        "--beat-type", str(beat_type),
        "--grid", str(grid),
        "--first-downbeat", str(first_downbeat),
        "--key-fifths", str(key_fifths),
        "--style-profile", str(style_profile),
        "--out-xml", str(out_xml),
    ]
    if stage1_cal is not None and Path(stage1_cal).is_file():
        cmd.extend(["--stage1-cal", str(stage1_cal)])
    if dynamics_csv is not None and Path(dynamics_csv).is_file():
        cmd.extend(["--dynamics-csv", str(dynamics_csv)])
    if pedal_spans_json is not None and Path(pedal_spans_json).is_file():
        cmd.extend(["--pedal-spans", str(pedal_spans_json)])
    if bar_overrides is not None and Path(bar_overrides).is_file():
        cmd.extend(["--bar-overrides", str(bar_overrides)])
    if composer:
        cmd.extend(["--composer", str(composer)])
    if tempo_text:
        cmd.extend(["--tempo-text", str(tempo_text)])
    if out_pdf is not None:
        cmd.extend(["--out-pdf", str(out_pdf)])
    if musescore:
        cmd.extend(["--musescore", str(musescore)])
    return cmd


def run_production_score_pipeline(
    *,
    raw_midi_path: Path,
    raw_beats,
    duration_sec: float,
    bpm: float,
    first_note_sec: float,
    out_dir: Path,
    audio_path: Path | None = None,
    first_downbeat: float | None = None,
    title: str = "Piano Piece",
    composer: str | None = None,
    tempo_text: str | None = None,
    beats_per_bar: int = 4,
    beat_type: int = 4,
    grid: int = 4,
    key_fifths: int | None = None,
    style_profile: str = "pop_ballad",
    preserved_onsets: list[float] | None = None,
    tempo_mode: str = "tempo-map",
    run_stage2: bool = True,
) -> dict:
    """Unified production Stage 1 (calibration + quantization) -> Stage 2 (pitch audit) -> Stage 3 entrypoint.

    Shared by production runs (`piano_studio.py`) and end-to-end benchmarks so tests exercise the
    exact same calibration, Stage 2 cleaning, manifest persistence, and Stage 3 engraving codepath:
    - When `first_downbeat` is None, runs real `stage1_tempo_and_transcribe.calibrate_meter_and_downbeat`
      on the audio/onset features rather than requiring a pre-computed downbeat.
    - Runs `clean_beat_sequence` -> `build_bar_map` -> `extract_pedal_spans_from_cc64` ->
      `quantize_performance_midi` and writes `stage1_calibration.json` + `pedal_spans.json`.
    - Optionally runs Stage 1.5 style/key analysis when `key_fifths is None` or `style_profile == "auto"`.
    - Runs Stage 2 (`stage2_pitch_audit.py`) to produce `score_cleaned.mid` when `run_stage2=True`.
    - Runs Stage 3 (`stage3_engrave_study_score.py`) via the canonical command builder with
      `--composer`, `--tempo-text`, `--pedal-spans`, and `--stage1-cal`.
    """
    import numpy as np
    import soundfile as sf
    import stage1_tempo_and_transcribe as s1
    import stage2_pitch_audit as s2
    import stage3_engrave_study_score as s3
    import style_analyzer as sa
    import tempo_map as tm
    import transcription_engines as te

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi_path = Path(raw_midi_path)

    if audio_path is not None and Path(audio_path).is_file():
        best_audio = Path(audio_path)
        mono, sr_audio = s1.load_audio_mono(best_audio)
        onset_feats = s1.extract_onset_features(mono, sr_audio)
        times = onset_feats["times"]
        full_flux = onset_feats["full_flux"]
    else:
        best_audio = out_dir / "silence.wav"
        sr_audio = 4000
        sf.write(
            str(best_audio),
            np.zeros((int(sr_audio * (float(duration_sec) + 5.0)), 2), dtype=np.float32),
            sr_audio,
            subtype="PCM_16",
        )
        times = np.arange(0.0, float(duration_sec), 0.01)
        full_flux = np.full_like(times, 0.15)
        for t_real in (preserved_onsets or []):
            full_flux[np.abs(times - float(t_real)) < 0.03] = 0.95
        onset_feats = {
            "times": times,
            "full_flux": full_flux,
            "bass_flux": full_flux.copy(),
            "chroma_flux": full_flux.copy(),
        }

    cleaned_beats, _ = s1.clean_beat_sequence(
        np.asarray(raw_beats, dtype=np.float64),
        times=times,
        full_flux=full_flux,
        return_details=True,
    )

    if first_downbeat is None:
        meter_info = s1.calibrate_meter_and_downbeat(
            times=onset_feats["times"],
            full_flux=onset_feats["full_flux"],
            bass_flux=onset_feats["bass_flux"],
            chroma_flux=onset_feats.get("chroma_flux", onset_feats["full_flux"]),
            dur_s=float(duration_sec),
            first_note_sec=float(first_note_sec),
            bpm_info={"bpm": float(bpm), "tempo_mode": tempo_mode},
            bt_info={"beats": cleaned_beats, "downbeats": []},
            bpb_override=beats_per_bar,
            beat_type_override=beat_type,
            downbeat_override=None,
        )
        resolved_first_downbeat = float(meter_info["first_downbeat"])
        resolved_bpb = int(meter_info.get("beats_per_bar", beats_per_bar))
        resolved_btype = int(meter_info.get("beat_type", beat_type))
    else:
        resolved_first_downbeat = float(first_downbeat)
        resolved_bpb = int(beats_per_bar)
        resolved_btype = int(beat_type)

    bar_map = tm.build_bar_map(
        beats=cleaned_beats,
        bpm=float(bpm),
        beats_per_bar=resolved_bpb,
        beat_type=resolved_btype,
        first_downbeat=resolved_first_downbeat,
        first_note_sec=float(first_note_sec),
        dur_s=float(duration_sec),
        mode=tempo_mode,
        grid=grid,
    )
    tmap = tm._tempo_map_from_bar_map(bar_map, float(bpm), resolved_bpb, resolved_btype, resolved_first_downbeat)

    cal_json = out_dir / "stage1_calibration.json"
    cal_payload = {
        "calibration": {
            "bpm": float(bpm),
            "quarter_bpm": float(bpm) * (4.0 / float(resolved_btype)),
            "beats_per_bar": resolved_bpb,
            "beat_type": resolved_btype,
            "first_downbeat": resolved_first_downbeat,
            "grid": int(grid),
            "tempo_mode": tempo_mode,
        },
        "bar_map": bar_map,
    }
    cal_json.write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    perf_notes = te.read_midi_note_events_sec(raw_midi_path, pad_sec=0.0)
    cc64_evs = te.read_midi_cc64_events_sec(raw_midi_path, pad_sec=0.0)
    ped_obj = te.extract_pedal_spans_from_cc64(cc64_evs, tmap, float(duration_sec))
    ped_json = out_dir / "pedal_spans.json"
    ped_json.write_text(json.dumps(ped_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    q_mid = out_dir / "score.mid"
    q_res = te.quantize_performance_midi(
        perf_notes,
        tmap,
        grid=grid,
        beats_per_bar=resolved_bpb,
        beat_type=resolved_btype,
        out_mid=q_mid,
        cc64_events=cc64_evs,
    )

    resolved_key_fifths = key_fifths
    resolved_style = style_profile
    if resolved_key_fifths is None or resolved_style == "auto":
        style_json = out_dir / "style_analysis.json"
        old_argv = sys.argv
        try:
            sys.argv = [
                "style_analyzer.py",
                "--midi", str(q_mid),
                "--stage1-cal", str(cal_json),
                "--beats-per-bar", str(resolved_bpb),
                "--beat-type", str(resolved_btype),
                "--style", str(style_profile),
                "--out", str(style_json),
            ]
            sa.main()
        finally:
            sys.argv = old_argv
        st_data = json.loads(style_json.read_text(encoding="utf-8"))
        if resolved_style == "auto":
            resolved_style = st_data.get("profile_path") or st_data.get("selected_profile") or "pop_ballad"
        if resolved_key_fifths is None:
            resolved_key_fifths = int((st_data.get("detected_key") or {}).get("key_fifths", 0))

    midi_for_stage3 = q_mid
    cleaned_mid = out_dir / "score_cleaned.mid"
    pitch_audit_json = out_dir / "pitch_audit.json"
    if run_stage2:
        old_argv = sys.argv
        try:
            sys.argv = [
                "stage2_pitch_audit.py",
                "--audio", str(best_audio),
                "--midi", str(q_mid),
                "--raw-midi", str(raw_midi_path),
                "--bpm", str(bpm),
                "--beats-per-bar", str(resolved_bpb),
                "--beat-type", str(resolved_btype),
                "--first-downbeat", str(resolved_first_downbeat),
                "--stage1-cal", str(cal_json),
                "--clean-midi", str(cleaned_mid),
                "--style-profile", str(resolved_style),
                "--key-fifths", str(resolved_key_fifths),
                "--out", str(pitch_audit_json),
            ]
            s2.main()
        finally:
            sys.argv = old_argv
        if cleaned_mid.is_file():
            midi_for_stage3 = cleaned_mid

    out_xml = out_dir / "study.musicxml"
    s3_cmd = build_stage3_engrave_cmd(
        py=sys.executable,
        scripts_dir=SCRIPTS_DIR,
        midi_path=midi_for_stage3,
        audio_path=best_audio,
        title=title,
        bpm=bpm,
        beats_per_bar=resolved_bpb,
        beat_type=resolved_btype,
        grid=grid,
        first_downbeat=resolved_first_downbeat,
        key_fifths=resolved_key_fifths,
        style_profile=str(resolved_style),
        out_xml=out_xml,
        stage1_cal=cal_json,
        pedal_spans_json=ped_json,
        composer=composer,
        tempo_text=tempo_text,
    )
    old_argv = sys.argv
    try:
        sys.argv = [Path(s3_cmd[1]).name, *s3_cmd[2:]]
        s3.main()
    finally:
        sys.argv = old_argv

    manifest = create_manifest(
        inputs=[str(best_audio)],
        out_dir=out_dir,
        song_name=_slugify(title),
        title=title,
        composer=composer,
        tempo_text=tempo_text,
    )
    manifest["stage1_calibration"] = cal_payload["calibration"]
    manifest["artifacts"].update({
        "score_raw_mid": str(raw_midi_path),
        "score_mid": str(q_mid),
        "cleaned_mid": str(cleaned_mid) if cleaned_mid.is_file() else None,
        "pitch_audit_json": str(pitch_audit_json) if pitch_audit_json.is_file() else None,
        "pedal_spans_json": str(ped_json),
        "stage1_cal_json": str(cal_json),
        "study_xml": str(out_xml),
    })
    manifest_path = out_dir / "project_manifest.json"
    save_manifest(manifest_path, manifest)

    return {
        "bar_map": bar_map,
        "tempo_map": tmap,
        "quantize_result": q_res,
        "first_downbeat": resolved_first_downbeat,
        "score_mid": q_mid,
        "cleaned_mid": cleaned_mid if cleaned_mid.is_file() else None,
        "pitch_audit_json": pitch_audit_json if pitch_audit_json.is_file() else None,
        "pedal_spans_json": ped_json,
        "stage1_cal_json": cal_json,
        "study_xml": out_xml,
        "manifest_path": manifest_path,
        "manifest": manifest,
    }


def run_stage1_downbeat_autorepair(
    *,
    py: str,
    scripts_dir: Path,
    best_audio: Path,
    baseline_dir: Path,
    baseline_mid: Path,
    cleaned_mid: Path,
    triage_json: Path,
    cal_json: Path,
    pitch_audit_json: Path,
    dynamics_csv: Path,
    study_xml: Path,
    study_pdf: Path,
    manifest: dict,
    manifest_path: Path,
    eval_cmd: list[str],
    sfd_str: str,
    title: str,
    bpm: str,
    composer: str | None = None,
    tempo_text: str | None = None,
    bpb: str,
    btype: str,
    grid: str,
    key_fifths: str,
    style_profile_arg: str,
    engine: str,
    device: str,
    mode: str,
    bpm_arg=None,
    bpb_arg=None,
    beat_type_arg=None,
    skip_pdf: bool = False,
    musescore: str | None = None,
    baseline_xml: Path | None = None,
    est_bars: int | None = None,
    run_step_fn=None,
    subprocess_run_fn=None,
    save_manifest_fn=None,
) -> tuple[subprocess.CompletedProcess, Path, list[str]]:
    """Re-run Stage 1 -> Stage 2 -> Stage 3 -> Eval after a suggested first-downbeat repair.

    Ensures stale pre-repair score_cleaned.mid is invalidated before Stage 2 runs so Stage 3
    always consumes MIDI quantized on the newly calibrated barlines.
    """
    _step = run_step_fn or _run_step
    _sub_run = subprocess_run_fn or subprocess.run
    _save_mf = save_manifest_fn or save_manifest

    print(f"Auto-repair: re-running Stage 1 -> Stage 2 -> Stage 3 with --first-downbeat {sfd_str} ...")
    s1_retry = [
        py, str(scripts_dir / "stage1_tempo_and_transcribe.py"),
        "--audio", str(best_audio), "--out-dir", str(baseline_dir),
        "--triage", str(triage_json), "--engine", engine,
        "--device", device, "--mode", mode,
        "--first-downbeat", sfd_str, "--skip-musicxml",
    ]
    if bpm_arg is not None:
        s1_retry.extend(["--bpm", str(bpm_arg)])
    if bpb_arg is not None:
        s1_retry.extend(["--beats-per-bar", str(bpb_arg)])
    if beat_type_arg is not None:
        s1_retry.extend(["--beat-type", str(beat_type_arg)])
    _step("Stage 1 (Auto-Repair First Downbeat)", s1_retry)

    # Invalidate stale pre-repair cleaned_mid before Stage 2 regenerates it on the new barlines
    if cleaned_mid.is_file():
        cleaned_mid.unlink()

    midi_for_stage3 = baseline_mid
    if baseline_mid.is_file():
        s2_retry = [
            py, str(scripts_dir / "stage2_pitch_audit.py"),
            "--audio", str(best_audio),
            "--midi", str(baseline_mid),
            "--bpm", bpm,
            "--beats-per-bar", bpb,
            "--beat-type", btype,
            "--first-downbeat", sfd_str,
            "--stage1-cal", str(cal_json),
            "--clean-midi", str(cleaned_mid),
            "--style-profile", str(style_profile_arg),
            "--key-fifths", key_fifths,
            "--out", str(pitch_audit_json),
        ]
        raw_mid_for_s2 = (manifest.get("artifacts") or {}).get("score_raw_mid")
        if raw_mid_for_s2 and Path(raw_mid_for_s2).is_file():
            s2_retry.extend(["--raw-midi", str(raw_mid_for_s2)])
        if baseline_xml and Path(baseline_xml).is_file():
            s2_retry.extend(["--xml", str(baseline_xml)])
        _step("Stage 2 (Auto-Repair First Downbeat)", s2_retry)
        if cleaned_mid.is_file():
            midi_for_stage3 = cleaned_mid
            manifest.setdefault("artifacts", {})["cleaned_mid"] = str(cleaned_mid)
        manifest.setdefault("artifacts", {})["pitch_audit_json"] = str(pitch_audit_json)
        set_stage_status(manifest, "stage2_pitch_audit", "done")
        _save_mf(manifest_path, manifest)

    # Re-run Stage 4.1 Dynamics Plan on the new barlines so dynamic markings match new bar numbers
    dyn_out_dir = dynamics_csv.parent
    bars_for_dyn = est_bars if est_bars is not None else max(
        4,
        int(
            round(
                (float(((manifest.get("stage0_triage") or {}).get("duration_sec", 60.0)) or 60.0) - float(sfd_str))
                / max(1e-6, float(bpb) * 60.0 / float(bpm))
            )
        ),
    )
    s41_retry = [
        py, str(scripts_dir / "stage4_dynamics_plan.py"),
        "--audio", str(best_audio),
        "--bpm", bpm,
        "--beats-per-bar", bpb,
        "--beat-type", btype,
        "--first-downbeat", sfd_str,
        "--stage1-cal", str(cal_json),
        "--num-bars", str(bars_for_dyn),
        "--out-dir", str(dyn_out_dir),
    ]
    _step("Stage 4.1 (Auto-Repair First Downbeat)", s41_retry)
    set_stage_status(manifest, "stage4_1_dynamics_plan", "done")
    _save_mf(manifest_path, manifest)

    s3_retry_fd = build_stage3_engrave_cmd(
        py=py,
        scripts_dir=scripts_dir,
        midi_path=midi_for_stage3,
        audio_path=best_audio,
        title=title,
        bpm=bpm,
        beats_per_bar=bpb,
        beat_type=btype,
        grid=grid,
        first_downbeat=sfd_str,
        key_fifths=key_fifths,
        style_profile=str(style_profile_arg),
        out_xml=study_xml,
        stage1_cal=cal_json,
        dynamics_csv=dynamics_csv,
        composer=composer,
        tempo_text=tempo_text,
        out_pdf=None if skip_pdf else study_pdf,
        musescore=musescore,
    )
    _step("Stage 3 (Auto-Repair First Downbeat)", s3_retry_fd)

    eval_cmd_retry = [
        (sfd_str if i > 0 and eval_cmd[i - 1] == "--first-downbeat" else tok)
        for i, tok in enumerate(eval_cmd)
    ]
    proc = _sub_run(eval_cmd_retry)
    set_stage_status(manifest, "stage5_ab_and_eval", "done" if proc.returncode == 0 else "failed")
    _save_mf(manifest_path, manifest)
    return proc, midi_for_stage3, eval_cmd_retry


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(
        prog="piano_studio.py",
        description="One-command solo piano audio-to-score (PDF/MusicXML) & calibrated Salamander audio pipeline.",
    )
    ap.add_argument("inputs", nargs="+", help="Input solo piano audio file(s) or directory (WAV/MP3/FLAC)")
    ap.add_argument("-o", "--out-dir", default=None, help="Output project directory (default: output/<song_name>)")
    ap.add_argument("--title", default=None, help="Score title printed on Page 1")
    ap.add_argument("--composer", default=None, help="Optional composer/artist name for MusicXML metadata & manifest")
    ap.add_argument("--tempo-text", default=None, help="Optional explicit tempo expression text override (e.g. 'Adagio espressivo')")
    ap.add_argument("--song-name", default=None, help="File stem for deliverables (default: derived from input)")
    ap.add_argument("--engine", default="auto", choices=("auto", "transkun", "muscriptor"), help="Transcription engine (auto prefers MIT TransKun v2)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"), help="Inference device")
    ap.add_argument("--mode", default="auto", choices=("auto", "fixed-tempo", "tempo-map"), help="Tempo alignment mode")
    ap.add_argument("--bpm", type=float, default=None, help="Optional manual beat-unit BPM override")
    ap.add_argument("--beats-per-bar", type=int, default=None, help="Optional manual beats-per-bar override")
    ap.add_argument("--beat-type", type=int, default=None, choices=(4, 8), help="Optional time-signature denominator")
    ap.add_argument("--first-downbeat", type=float, default=None, help="Optional Bar 1 downbeat timestamp (sec)")
    ap.add_argument("--grid", type=int, default=None, choices=(2, 3, 4), help="Optional quantization grid (2/3/4)")
    ap.add_argument("--style", default="auto", choices=("auto", "pop_ballad", "classical_romantic", "baroque_polyphonic", "jazz_groove"), help="Style profile (default: auto via 6-dim Musical DNA)")
    ap.add_argument("--key-fifths", type=int, default=None, help="Optional manual key signature fifths (-7..+7); auto-detected via Krumhansl-Schmuckler when omitted")
    ap.add_argument("--config", default=None, help="Optional config.json path")
    ap.add_argument("--musescore", default=None, help="Optional MuseScore 4 binary path")
    ap.add_argument("--analyze-only", action="store_true", help="Stop after Stage 0 triage + Stage 1 calibration")
    ap.add_argument("--skip-pdf", action="store_true", help="Skip MuseScore PDF export (MusicXML only)")
    ap.add_argument("--skip-render", action="store_true", help="Skip Stage 4 Salamander audio render & Stage 5 A/B")
    ap.add_argument("--resume", action="store_true", help="Resume from existing project_manifest.json in --out-dir")
    ap.add_argument("--auto-repair", action="store_true", help="Run 1 bounded local bar_overrides repair pass if Eval Gate flags repairable bar issues")
    args = ap.parse_args()

    first_in = Path(args.inputs[0])
    default_stem = first_in.stem if first_in.is_file() else first_in.name
    song_name = _slugify(args.song_name or default_stem)
    title = args.title or default_stem.replace("_", " ").replace("-", " ").strip() or "Piano Piece"
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "output" / song_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_params = {
        "inputs": [str(Path(x).resolve()) for x in args.inputs],
        "engine": args.engine,
        "device": args.device,
        "bpm": args.bpm,
        "time_sig": (args.beats_per_bar, args.beat_type),
        "tempo_mode": args.mode,
        "first_downbeat": args.first_downbeat,
        "subdivision": args.grid,
        "style": args.style,
        "key_fifths": args.key_fifths,
        "title": title,
        "composer": args.composer,
        "tempo_text": args.tempo_text,
        "skip_pdf": bool(args.skip_pdf),
        "auto_repair": bool(args.auto_repair),
    }

    manifest_path = out_dir / "project_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = load_manifest(manifest_path)
        invalidated = invalidate_stale_stages(manifest, run_params)
        if invalidated:
            print(f"Resuming from {manifest_path} (parameters changed; invalidating: {', '.join(invalidated)})")
            save_manifest(manifest_path, manifest)
        else:
            print(f"Resuming from {manifest_path} (params hash={manifest.get('run_params_hash')})")
    else:
        manifest = create_manifest(
            inputs=args.inputs,
            out_dir=out_dir,
            song_name=song_name,
            title=title,
            engine=args.engine,
            device=args.device,
            composer=args.composer,
            tempo_text=args.tempo_text,
        )
        manifest["run_params"] = run_params
        manifest["run_params_hash"] = compute_run_params_hash(run_params)
        save_manifest(manifest_path, manifest)

    py = sys.executable
    analysis_dir = out_dir / "analysis"
    baseline_dir = out_dir / "baseline"
    score_dir = out_dir / "score"
    deliverables_dir = out_dir / "deliverables"

    triage_json = analysis_dir / "audio_triage.json"
    cal_json = baseline_dir / "stage1_calibration.json"
    pitch_audit_json = analysis_dir / "pitch_audit.json"
    cleaned_mid = baseline_dir / "score_cleaned.mid"
    dynamics_md = analysis_dir / "dynamics_plan.md"
    dynamics_csv = analysis_dir / "bar_lh_rh_envelope.csv"
    study_xml = score_dir / "score_learning.musicxml"
    study_pdf = score_dir / "score_learning.pdf"

    # Stage 0: Audio Triage & Source Selection
    if not (args.resume and is_stage_done(manifest, "stage0_triage") and triage_json.is_file()):
        _run_step(
            "Stage 0: Audio Triage",
            [py, str(SCRIPTS_DIR / "stage0_audio_triage.py"), "--inputs", *args.inputs, "--out", str(triage_json)],
        )
        triage_data = json.loads(triage_json.read_text(encoding="utf-8"))
        rec_name = triage_data.get("recommended_filename")
        cand = next((c for c in triage_data["candidates"] if c["filename"] == rec_name), triage_data["candidates"][0])
        manifest["stage0_triage"] = {
            "recommended_source": triage_data["recommended_source"],
            "recommended_filename": rec_name,
            "first_note_sec": cand["first_note_sec"],
            "duration_sec": cand["duration_sec"],
            "report_path": str(triage_json),
        }
        manifest["artifacts"]["triage_json"] = str(triage_json)
        set_stage_status(manifest, "stage0_triage", "done")
        save_manifest(manifest_path, manifest)

    best_audio = Path(manifest["stage0_triage"]["recommended_source"])

    # Stage 1: Beat Tracking, Calibration & Transcription
    if not (args.resume and is_stage_done(manifest, "stage1_calibrate_transcribe") and cal_json.is_file()):
        s1_cmd = [
            py,
            str(SCRIPTS_DIR / "stage1_tempo_and_transcribe.py"),
            "--audio",
            str(best_audio),
            "--triage",
            str(triage_json),
            "--out-dir",
            str(baseline_dir),
            "--engine",
            args.engine,
            "--device",
            args.device,
            "--mode",
            args.mode,
        ]
        if args.config:
            s1_cmd.extend(["--config", args.config])
        if args.musescore:
            s1_cmd.extend(["--musescore", args.musescore])
        if args.bpm is not None:
            s1_cmd.extend(["--bpm", str(args.bpm)])
        if args.beats_per_bar is not None:
            s1_cmd.extend(["--beats-per-bar", str(args.beats_per_bar)])
        if args.beat_type is not None:
            s1_cmd.extend(["--beat-type", str(args.beat_type)])
        if args.first_downbeat is not None:
            s1_cmd.extend(["--first-downbeat", str(args.first_downbeat)])
        if args.grid is not None:
            s1_cmd.extend(["--grid", str(args.grid)])
        if args.analyze_only:
            s1_cmd.append("--analyze-only")
        if args.skip_pdf:
            s1_cmd.append("--skip-musicxml")
        _run_step("Stage 1: Tempo/Meter Calibration & Transcription", s1_cmd)

        cal_data = json.loads(cal_json.read_text(encoding="utf-8"))
        cal = cal_data["calibration"]
        manifest["engines"]["transcription_engine_used"] = cal_data.get("transcription_engine", args.engine)
        manifest["stage1_calibration"] = {
            "bpm": cal["bpm"],
            "quarter_bpm": cal["quarter_bpm"],
            "beats_per_bar": cal["beats_per_bar"],
            "beat_type": cal["beat_type"],
            "first_downbeat": cal["first_downbeat"],
            "grid": cal["grid"],
            "tempo_mode": cal["tempo_mode"],
            "key_fifths": args.key_fifths,
            "report_path": str(cal_json),
        }
        manifest["artifacts"].update(cal_data.get("outputs") or {})
        manifest["artifacts"]["stage1_cal_json"] = str(cal_json)
        set_stage_status(manifest, "stage1_calibrate_transcribe", "done")
        save_manifest(manifest_path, manifest)

    if args.analyze_only:
        print(f"\nAnalyze-only complete. Manifest saved to: {manifest_path}")
        return

    s1 = manifest["stage1_calibration"]
    bpm = str(s1["bpm"])
    bpb = str(s1["beats_per_bar"])
    btype = str(s1["beat_type"])
    t0 = str(s1["first_downbeat"])
    grid = str(s1["grid"])
    baseline_mid = Path(manifest["artifacts"]["score_mid"])
    baseline_xml = manifest["artifacts"].get("score_musicxml")

    # Stage 1.5: Auto Key Detection (Krumhansl-Schmuckler) & 6-Dim Musical DNA Style Analysis
    style_json = analysis_dir / "style_analysis.json"
    if not (args.resume and is_stage_done(manifest, "stage1_5_style_analysis") and style_json.is_file()):
        _run_step(
            "Stage 1.5: Key Detection & 6-Dim Musical DNA Style Analysis",
            [
                py,
                str(SCRIPTS_DIR / "style_analyzer.py"),
                "--midi",
                str(baseline_mid),
                "--stage1-cal",
                str(cal_json),
                "--beats-per-bar",
                bpb,
                "--beat-type",
                btype,
                "--style",
                args.style,
                "--out",
                str(style_json),
            ],
        )
        st_data = json.loads(style_json.read_text(encoding="utf-8"))
        manifest["style_profile"] = st_data["selected_profile"]
        manifest["style_profile_path"] = st_data["profile_path"]
        manifest["musical_dna"] = st_data["musical_dna"]
        manifest["detected_key"] = st_data["detected_key"]
        manifest["artifacts"]["style_analysis_json"] = str(style_json)
        set_stage_status(manifest, "stage1_5_style_analysis", "done")
        save_manifest(manifest_path, manifest)

    style_profile_arg = manifest.get("style_profile_path") or manifest.get("style_profile") or "pop_ballad"
    resolved_key_fifths = args.key_fifths if args.key_fifths is not None else int((manifest.get("detected_key") or {}).get("key_fifths", 0))
    key_fifths = str(resolved_key_fifths)

    # Stage 2: Harmonic Pitch & Ghost Audit (+ automatic --clean-midi)
    # P1-5: Reads score.mid + TempoMap directly without MuseScore MIDI->MusicXML round-trip
    midi_for_stage3 = baseline_mid
    if baseline_mid.is_file():
        if not (args.resume and is_stage_done(manifest, "stage2_pitch_audit") and pitch_audit_json.is_file()):
            s2_cmd = [
                py,
                str(SCRIPTS_DIR / "stage2_pitch_audit.py"),
                "--audio",
                str(best_audio),
                "--midi",
                str(baseline_mid),
                "--bpm",
                bpm,
                "--beats-per-bar",
                bpb,
                "--beat-type",
                btype,
                "--first-downbeat",
                t0,
                "--stage1-cal",
                str(cal_json),
                "--clean-midi",
                str(cleaned_mid),
                "--style-profile",
                str(style_profile_arg),
                "--key-fifths",
                key_fifths,
                "--out",
                str(pitch_audit_json),
            ]
            raw_mid_for_s2 = manifest["artifacts"].get("score_raw_mid")
            if raw_mid_for_s2 and Path(raw_mid_for_s2).is_file():
                s2_cmd.extend(["--raw-midi", str(raw_mid_for_s2)])
            if baseline_xml and Path(baseline_xml).is_file():
                s2_cmd.extend(["--xml", str(baseline_xml)])
            _run_step("Stage 2: Harmonic Pitch Audit & Ghost Cleaning", s2_cmd)
            manifest["artifacts"]["pitch_audit_json"] = str(pitch_audit_json)
            manifest["artifacts"]["cleaned_mid"] = str(cleaned_mid)
            set_stage_status(manifest, "stage2_pitch_audit", "done")
            save_manifest(manifest_path, manifest)
        if cleaned_mid.is_file():
            midi_for_stage3 = cleaned_mid
    else:
        print("[SKIPPED] Stage 2 Pitch Audit: baseline score.mid not found")
        set_stage_status(manifest, "stage2_pitch_audit", "skipped")
        save_manifest(manifest_path, manifest)

    # Stage 4.1: Two-Band Dynamics Plan (run before Stage 3 so dynamics embed into Study Score)
    est_bars = max(4, int(round((manifest["stage0_triage"]["duration_sec"] - float(t0)) / (float(bpb) * 60.0 / float(bpm)))))
    if not (args.resume and is_stage_done(manifest, "stage4_1_dynamics_plan") and dynamics_csv.is_file()):
        _run_step(
            "Stage 4.1: Two-Band Dynamics Plan",
            [
                py,
                str(SCRIPTS_DIR / "stage4_dynamics_plan.py"),
                "--audio",
                str(best_audio),
                "--bpm",
                bpm,
                "--beats-per-bar",
                bpb,
                "--beat-type",
                btype,
                "--first-downbeat",
                t0,
                "--stage1-cal",
                str(cal_json),
                "--num-bars",
                str(est_bars),
                "--out-dir",
                str(analysis_dir),
            ],
        )
        manifest["artifacts"]["dynamics_plan_md"] = str(dynamics_md)
        manifest["artifacts"]["dynamics_csv"] = str(dynamics_csv)
        set_stage_status(manifest, "stage4_1_dynamics_plan", "done")
        save_manifest(manifest_path, manifest)

    # Stage 3: Study Score Engraving (MusicXML + optional MuseScore 4 PDF)
    if not (args.resume and is_stage_done(manifest, "stage3_engrave_score") and study_xml.is_file()):
        s3_cmd = build_stage3_engrave_cmd(
            py=py,
            scripts_dir=SCRIPTS_DIR,
            midi_path=midi_for_stage3,
            audio_path=best_audio,
            title=title,
            bpm=bpm,
            beats_per_bar=bpb,
            beat_type=btype,
            grid=grid,
            first_downbeat=t0,
            key_fifths=key_fifths,
            style_profile=str(style_profile_arg),
            out_xml=study_xml,
            stage1_cal=cal_json,
            dynamics_csv=dynamics_csv,
            bar_overrides=manifest_path,
            composer=args.composer,
            tempo_text=args.tempo_text,
            out_pdf=None if args.skip_pdf else study_pdf,
            musescore=args.musescore,
        )
        _run_step("Stage 3: Study Score Engraving", s3_cmd)
        manifest["artifacts"]["study_xml"] = str(study_xml)
        if not args.skip_pdf and study_pdf.is_file():
            manifest["artifacts"]["study_pdf"] = str(study_pdf)
        set_stage_status(manifest, "stage3_engrave_score", "done")
        save_manifest(manifest_path, manifest)

    if args.skip_render:
        set_stage_status(manifest, "stage4_render_audio", "skipped")
        set_stage_status(manifest, "stage5_ab_and_eval", "skipped")
        save_manifest(manifest_path, manifest)
        print(f"\nScore engraving complete (--skip-render). Manifest: {manifest_path}")
        return

    # Stage 4.2-4.4: Calibrated Salamander Grand Piano Render
    cal_mid = deliverables_dir / f"{song_name}_Full_Calibrated_Salamander.mid"
    cal_wav = deliverables_dir / f"{song_name}_Full_Calibrated_Salamander.wav"
    if not (args.resume and is_stage_done(manifest, "stage4_render_audio") and cal_wav.is_file()):
        s4_cmd = [
            py,
            str(SCRIPTS_DIR / "stage4_render_calibrated.py"),
            "--xml",
            str(study_xml),
            "--orig-audio",
            str(best_audio),
            "--bpm",
            bpm,
            "--beats-per-bar",
            bpb,
            "--first-downbeat",
            t0,
            "--stage1-cal",
            str(cal_json),
            "--key-fifths",
            key_fifths,
            "--song-name",
            song_name,
            "--style-profile",
            str(style_profile_arg),
            "--transkun-midi",
            str(Path(manifest["artifacts"].get("score_raw_mid") or baseline_mid)),
            "--out-dir",
            str(deliverables_dir),
        ]
        if pitch_audit_json.is_file():
            s4_cmd.extend(["--pitch-audit", str(pitch_audit_json)])
        if args.config:
            s4_cmd.extend(["--config", args.config])
        _run_step("Stage 4: Calibrated Salamander Render", s4_cmd)
        manifest["artifacts"]["calibrated_mid"] = str(cal_mid)
        manifest["artifacts"]["calibrated_wav"] = str(cal_wav)
        cal_mp3 = deliverables_dir / f"{song_name}_Full_Calibrated_Salamander.mp3"
        if cal_mp3.is_file():
            manifest["artifacts"]["calibrated_mp3"] = str(cal_mp3)
        set_stage_status(manifest, "stage4_render_audio", "done")
        save_manifest(manifest_path, manifest)

    # Stage 5: A/B Excerpts + Eval Gate Runner
    ab_dir = deliverables_dir / "ab_excerpts"
    eval_json = deliverables_dir / "eval_report.json"
    if not (args.resume and is_stage_done(manifest, "stage5_ab_and_eval") and eval_json.is_file()):
        _run_step(
            "Stage 5.1: A/B Comparison Excerpts",
            [
                py,
                str(SCRIPTS_DIR / "stage5_ab_excerpts.py"),
                "--orig",
                str(best_audio),
                "--calibrated",
                str(cal_wav),
                "--bpm",
                bpm,
                "--beats-per-bar",
                bpb,
                "--first-downbeat",
                t0,
                "--out-dir",
                str(ab_dir),
            ],
        )
        manifest["artifacts"]["ab_dir"] = str(ab_dir)
        if pitch_audit_json.is_file() and (study_pdf.is_file() or args.skip_pdf):
            eval_cmd = [
                py,
                str(SCRIPTS_DIR / "eval_gate_runner.py"),
                "--rubric",
                str(REFS_DIR / "eval_rubric_v2.json"),
                "--triage",
                str(triage_json),
                "--pitch-audit",
                str(pitch_audit_json),
                "--dynamics-plan",
                str(dynamics_md),
                "--dynamics-csv",
                str(dynamics_csv),
                "--xml",
                str(study_xml),
                *(["--pdf", str(study_pdf)] if study_pdf.is_file() else ["--skip-pdf"]),
                "--midi",
                str(cal_mid),
                "--orig-audio",
                str(best_audio),
                "--cal-audio",
                str(cal_wav),
                "--ab-dir",
                str(ab_dir),
                "--bpm",
                bpm,
                "--beats-per-bar",
                bpb,
                "--first-downbeat",
                t0,
                "--stage1-cal",
                str(cal_json),
                "--style-profile",
                str(style_profile_arg),
                "--out",
                str(eval_json),
            ]
            # Run eval gate without aborting manifest save on FAIL so user can inspect eval_report.json
            print("\n=== [Stage 5.2: Eval Gate Runner] ===")
            proc = subprocess.run(eval_cmd)
            manifest["artifacts"]["eval_report_json"] = str(eval_json)
            set_stage_status(manifest, "stage5_ab_and_eval", "done" if proc.returncode == 0 else "failed")
            save_manifest(manifest_path, manifest)
            if proc.returncode != 0 and args.auto_repair:
                print("\n=== [Phase 3 Local Repair Loop: Proposing bar_overrides] ===")
                _run_step(
                    "Bar Repair Proposal",
                    [
                        py,
                        str(SCRIPTS_DIR / "bar_repair_loop.py"),
                        "--manifest",
                        str(manifest_path),
                        "--eval-report",
                        str(eval_json),
                        "--pitch-audit",
                        str(pitch_audit_json),
                        "--xml",
                        str(study_xml),
                        "--write",
                    ],
                )
                manifest = load_manifest(manifest_path)
                s1_prop = manifest.get("stage1_repair_proposal")
                if (
                    isinstance(s1_prop, dict)
                    and s1_prop.get("suggested_first_downbeat") is not None
                    and args.first_downbeat is None
                ):
                    sfd_str = f"{float(s1_prop['suggested_first_downbeat']):.2f}"
                    t0 = sfd_str
                    proc, midi_for_stage3, eval_cmd = run_stage1_downbeat_autorepair(
                        py=py,
                        scripts_dir=SCRIPTS_DIR,
                        best_audio=best_audio,
                        baseline_dir=baseline_dir,
                        baseline_mid=baseline_mid,
                        cleaned_mid=cleaned_mid,
                        triage_json=triage_json,
                        cal_json=cal_json,
                        pitch_audit_json=pitch_audit_json,
                        dynamics_csv=dynamics_csv,
                        study_xml=study_xml,
                        study_pdf=study_pdf,
                        manifest=manifest,
                        manifest_path=manifest_path,
                        eval_cmd=eval_cmd,
                        sfd_str=sfd_str,
                        title=title,
                        bpm=bpm,
                        composer=args.composer,
                        tempo_text=args.tempo_text,
                        bpb=bpb,
                        btype=btype,
                        grid=grid,
                        key_fifths=key_fifths,
                        style_profile_arg=str(style_profile_arg),
                        engine=args.engine,
                        device=args.device,
                        mode=args.mode,
                        bpm_arg=args.bpm,
                        bpb_arg=args.beats_per_bar,
                        beat_type_arg=args.beat_type,
                        skip_pdf=args.skip_pdf,
                        musescore=args.musescore,
                        baseline_xml=baseline_xml,
                        est_bars=est_bars,
                    )

                if proc.returncode != 0 and manifest.get("bar_overrides"):
                    print("Re-engraving Stage 3 & re-evaluating with local bar_overrides...")
                    s3_retry = build_stage3_engrave_cmd(
                        py=py,
                        scripts_dir=SCRIPTS_DIR,
                        midi_path=midi_for_stage3,
                        audio_path=best_audio,
                        title=title,
                        bpm=bpm,
                        beats_per_bar=bpb,
                        beat_type=btype,
                        grid=grid,
                        first_downbeat=t0,
                        key_fifths=key_fifths,
                        style_profile=str(style_profile_arg),
                        out_xml=study_xml,
                        stage1_cal=cal_json,
                        dynamics_csv=dynamics_csv,
                        bar_overrides=manifest_path,
                        composer=args.composer,
                        tempo_text=args.tempo_text,
                        out_pdf=None if args.skip_pdf else study_pdf,
                        musescore=args.musescore,
                    )
                    _run_step("Stage 3 (Local Repair Pass)", s3_retry)
                    proc = subprocess.run(eval_cmd)
                    set_stage_status(manifest, "stage5_ab_and_eval", "done" if proc.returncode == 0 else "failed")
                    save_manifest(manifest_path, manifest)
            if proc.returncode != 0:
                # Blocking Eval Gate failure: stamp DRAFT watermark on PDF & surface actionable fix
                if study_pdf.is_file():
                    from eval_gate_runner import apply_draft_watermark_to_pdf
                    wm_res = apply_draft_watermark_to_pdf(study_pdf)
                    manifest["artifacts"]["pdf_draft_watermark"] = wm_res
                    save_manifest(manifest_path, manifest)
                    print(f"[BLOCKING GATE] Stamped DRAFT watermark on {study_pdf} ({wm_res.get('method')}).")
                if eval_json.is_file():
                    from bar_repair_loop import propose_stage1_repairs
                    s1_hint = propose_stage1_repairs(json.loads(eval_json.read_text(encoding="utf-8")))
                    if s1_hint:
                        print(f"[ACTIONABLE FIX] 建议重跑 Stage 1: {s1_hint['cli_flag']} (错位区间: {s1_hint['misaligned_bar_ranges']})")
                print(f"\nPipeline halted by blocking Eval Gate FAIL. Inspect: {eval_json}")
                sys.exit(proc.returncode or 1)
        else:
            reason = "missing_study_pdf" if not study_pdf.is_file() else "missing_pitch_audit"
            print(f"\n[SKIPPED] Stage 5.2 Eval Gate skipped ({reason}).")
            manifest["stage5_eval_skip_reason"] = reason
            set_stage_status(manifest, "stage5_ab_and_eval", "skipped")
            save_manifest(manifest_path, manifest)

    print(f"\nPiano Score Studio v3.0 complete! Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
