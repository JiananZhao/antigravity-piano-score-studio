"""Shared TempoMap helper for fixed-tempo and rubato (tempo-map) alignment across Stages 1-5."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np


@dataclasses.dataclass
class TempoMap:
    """Maps between musical quarter-note positions (Bar 1 beat 1 == q 0.0) and wall-clock seconds."""

    bpm: float
    beats_per_bar: int
    beat_type: int
    first_downbeat: float
    mode: str = "fixed-tempo"
    q_grid: np.ndarray | None = None
    t_grid: np.ndarray | None = None
    bar_map: dict | None = None

    @property
    def quarter_bpm(self) -> float:
        return self.bpm * (4.0 / float(self.beat_type))

    @property
    def quarter_sec(self) -> float:
        return 60.0 / self.quarter_bpm

    @property
    def bar_quarters(self) -> float:
        return float(self.beats_per_bar) * (4.0 / float(self.beat_type))

    @property
    def is_rubato(self) -> bool:
        return (
            self.mode == "tempo-map"
            and self.q_grid is not None
            and self.t_grid is not None
            and len(self.q_grid) >= 2
            and len(self.t_grid) == len(self.q_grid)
        )

    def _clamped_period(self, dt: float) -> float:
        q_s = self.quarter_sec
        return float(np.clip(dt, 0.5 * q_s, 2.0 * q_s))

    def q_to_sec(self, q: float) -> float:
        """Convert musical quarter-note offset (relative to Bar 1 beat 1 = 0.0) to seconds."""
        if not self.is_rubato:
            return float(self.first_downbeat + q * self.quarter_sec)
        assert self.q_grid is not None and self.t_grid is not None
        if q <= float(self.q_grid[0]):
            dt0 = self._clamped_period(float(self.t_grid[1] - self.t_grid[0]))
            return float(self.t_grid[0] + (q - float(self.q_grid[0])) * dt0)
        if q >= float(self.q_grid[-1]):
            dt1 = self._clamped_period(float(self.t_grid[-1] - self.t_grid[-2]))
            return float(self.t_grid[-1] + (q - float(self.q_grid[-1])) * dt1)
        return float(np.interp(q, self.q_grid, self.t_grid))

    def sec_to_q(self, t_sec: float) -> float:
        """Inverse mapping from wall-clock seconds to musical quarter-note offset."""
        if not self.is_rubato:
            return float((t_sec - self.first_downbeat) / self.quarter_sec)
        assert self.q_grid is not None and self.t_grid is not None
        if t_sec <= float(self.t_grid[0]):
            dt0 = self._clamped_period(float(self.t_grid[1] - self.t_grid[0]))
            return float(self.q_grid[0] + (t_sec - float(self.t_grid[0])) / dt0)
        if t_sec >= float(self.t_grid[-1]):
            dt1 = self._clamped_period(float(self.t_grid[-1] - self.t_grid[-2]))
            return float(self.q_grid[-1] + (t_sec - float(self.t_grid[-1])) / dt1)
        return float(np.interp(t_sec, self.t_grid, self.q_grid))

    def slot_to_sec(self, slot_rel_bar1: float, divisions: int) -> float:
        """Convert MusicXML slot offset relative to Bar 1 beat 1 into wall-clock seconds."""
        return self.q_to_sec(float(slot_rel_bar1) / float(divisions))

    def bar_bounds_sec(self, bar_num: int) -> tuple[float, float]:
        """Return (t_start, t_end) in seconds for 1-indexed full bar `bar_num` (or Bar 0)."""
        if self.bar_map and isinstance(self.bar_map.get("bars"), list) and bar_num >= 1:
            bars = self.bar_map["bars"]
            idx = bar_num - 1
            if 0 <= idx < len(bars) and int(bars[idx].get("bar", -1)) == bar_num:
                return float(bars[idx]["start_sec"]), float(bars[idx]["end_sec"])
        q0 = (bar_num - 1) * self.bar_quarters
        q1 = bar_num * self.bar_quarters
        return self.q_to_sec(q0), self.q_to_sec(q1)

    def midi_tempo_segments(
        self,
        ticks_per_beat: int,
        q_origin: float = 0.0,
        q_end: float | None = None,
    ) -> list[tuple[int, float, int]]:
        """Build piecewise-constant MIDI tempo segments: [(start_tick, start_sec, tempo_us_per_quarter)].

        MIDI tick 0 corresponds to wall-clock `t_origin = max(0.0, q_to_sec(q_origin))` when fixed,
        or to `t = 0.0` via a leading tempo segment so every event at `t_sec >= 0` maps accurately.
        """
        if not self.is_rubato:
            us = max(100_000, min(2_500_000, int(round(60_000_000.0 / self.quarter_bpm))))
            return [(0, 0.0, us)]

        assert self.q_grid is not None and self.t_grid is not None
        # Anchor tick 0 at wall-clock t = 0.0 so MIDI time == audio time
        q_at_zero = self.sec_to_q(0.0)
        q_hi = float(self.q_grid[-1]) if q_end is None else max(float(q_end), float(self.q_grid[-1]))

        # Collect knot points in quarter-notes starting strictly at q_at_zero
        knots_q = [q_at_zero]
        for qv in self.q_grid:
            if float(qv) > q_at_zero + 1e-6:
                knots_q.append(float(qv))
        if q_hi > knots_q[-1] + 1e-6:
            knots_q.append(q_hi)

        segments: list[tuple[int, float, int]] = []
        for i in range(len(knots_q) - 1):
            qa, qb = knots_q[i], knots_q[i + 1]
            dq = qb - qa
            if dq <= 1e-6:
                continue
            ta = max(0.0, self.q_to_sec(qa))
            tb = max(ta + 1e-4, self.q_to_sec(qb))
            dt_per_q = self._clamped_period((tb - ta) / dq)
            us = max(100_000, min(2_500_000, int(round(dt_per_q * 1_000_000.0))))
            tick_a = max(0, int(round((qa - q_at_zero) * ticks_per_beat)))
            if not segments or tick_a > segments[-1][0]:
                segments.append((tick_a, ta, us))
        if not segments:
            us = max(100_000, min(2_500_000, int(round(60_000_000.0 / self.quarter_bpm))))
            segments.append((0, 0.0, us))
        return segments

    def sec_to_tick(
        self,
        t_sec: float,
        ticks_per_beat: int,
        segments: list[tuple[int, float, int]] | None = None,
    ) -> int:
        """Convert wall-clock seconds to exact MIDI tick using piecewise tempo segments."""
        t_clamped = max(0.0, float(t_sec))
        if not self.is_rubato:
            ticks_per_sec = float(ticks_per_beat) * (self.quarter_bpm / 60.0)
            return max(0, int(round(t_clamped * ticks_per_sec)))

        segs = segments if segments is not None else self.midi_tempo_segments(ticks_per_beat)
        # Walk segments using their exact MIDI tempo durations so tick->sec round-trip is exact
        cur_t = 0.0
        for idx, (tk0, _, us) in enumerate(segs):
            sec_per_tick = (us / 1_000_000.0) / float(ticks_per_beat)
            if idx + 1 < len(segs):
                tk1 = segs[idx + 1][0]
                seg_dur = (tk1 - tk0) * sec_per_tick
                if t_clamped <= cur_t + seg_dur + 1e-9:
                    return max(0, int(round(tk0 + (t_clamped - cur_t) / sec_per_tick)))
                cur_t += seg_dur
            else:
                return max(0, int(round(tk0 + (t_clamped - cur_t) / sec_per_tick)))
        return 0


def build_bar_map(
    beats: np.ndarray | list[float],
    bpm: float,
    beats_per_bar: int,
    beat_type: int,
    first_downbeat: float,
    first_note_sec: float,
    dur_s: float,
    mode: str = "tempo-map",
    grid: int = 4,
) -> dict:
    """Build unified single-source-of-truth BarMap (per-bar boundaries & pickup_quarters).

    Every full bar (except Bar 0 pickup and an incomplete final bar) contains exact
    `round(beats_per_bar * 4 / beat_type)` quarter-note beats.
    """
    quarter_bpm = float(bpm) * (4.0 / float(beat_type))
    quarter_sec = 60.0 / max(1e-6, quarter_bpm)
    bar_quarters = float(beats_per_bar) * (4.0 / float(beat_type))
    bpb_q = max(1, int(round(bar_quarters)))
    fd = max(0.0, float(first_downbeat))

    beat_arr = np.asarray(beats, dtype=np.float64) if beats is not None else np.array([], dtype=np.float64)
    if len(beat_arr) >= 2:
        # Enforce strictly increasing timestamps
        keep = [0]
        for i in range(1, len(beat_arr)):
            if beat_arr[i] > beat_arr[keep[-1]] + 1e-4:
                keep.append(i)
        beat_arr = beat_arr[keep]

    use_rubato = (mode == "tempo-map") and len(beat_arr) >= 2
    bars: list[dict] = []

    if use_rubato:
        # Anchor Bar 1 strictly at `fd` without snapping `fd` to a distant beat.
        after_mask = beat_arr >= fd - 0.02
        tail = beat_arr[after_mask]
        if len(tail) > 0 and abs(float(tail[0]) - fd) <= 0.02:
            b_seq = [fd] + [float(t) for t in tail[1:]]
        else:
            # Drop any beat closer than 0.35 quarter after fd to avoid double-triggering Beat 1
            b_seq = [fd] + [float(t) for t in beat_arr if float(t) > fd + 0.35 * quarter_sec]

        if len(b_seq) < 2:
            use_rubato = False
        else:
            med_dt = float(np.median(np.diff(b_seq)))
            med_dt = float(np.clip(med_dt, 0.5 * quarter_sec, 2.0 * quarter_sec))
            bar_num = 1
            for idx in range(0, len(b_seq), bpb_q):
                chunk = b_seq[idx : idx + bpb_q]
                start_s = float(chunk[0])
                if idx + bpb_q < len(b_seq):
                    end_s = float(b_seq[idx + bpb_q])
                else:
                    last_dt = (chunk[-1] - chunk[-2]) if len(chunk) >= 2 else med_dt
                    last_dt = float(np.clip(last_dt, 0.5 * quarter_sec, 2.0 * quarter_sec))
                    end_s = float(chunk[-1] + last_dt)
                bars.append(
                    {
                        "bar": bar_num,
                        "start_sec": round(start_s, 4),
                        "end_sec": round(end_s, 4),
                        "beats": [round(float(t), 4) for t in chunk],
                    }
                )
                bar_num += 1
            local_q_sec = float(np.clip(b_seq[1] - b_seq[0], 0.5 * quarter_sec, 2.0 * quarter_sec))

    if not use_rubato:
        bar_s = bar_quarters * quarter_sec
        total_bars = max(1, int(np.ceil(max(0.0, float(dur_s) - fd) / max(1e-6, bar_s))))
        for m in range(1, total_bars + 1):
            start_s = fd + (m - 1) * bar_s
            end_s = fd + m * bar_s
            chunk = [start_s + k * quarter_sec for k in range(bpb_q)]
            bars.append(
                {
                    "bar": m,
                    "start_sec": round(start_s, 4),
                    "end_sec": round(end_s, 4),
                    "beats": [round(float(t), 4) for t in chunk],
                }
            )
        local_q_sec = quarter_sec

    raw_pickup_sec = max(0.0, fd - float(first_note_sec))
    q_step = 1.0 / float(max(1, int(grid)))
    if raw_pickup_sec < 0.25 * local_q_sec:
        pickup_sec = 0.0
        pickup_quarters = 0.0
    else:
        pickup_sec = round(raw_pickup_sec, 4)
        pq = round((raw_pickup_sec / local_q_sec) / q_step) * q_step
        pickup_quarters = round(max(q_step, pq), 4)

    return {
        "mode": "tempo-map" if use_rubato else "fixed-tempo",
        "beats_per_bar": int(beats_per_bar),
        "beat_type": int(beat_type),
        "bar_quarters": round(bar_quarters, 4),
        "first_downbeat": round(fd, 4),
        "pickup_sec": pickup_sec,
        "pickup_quarters": pickup_quarters,
        "bar_count": len(bars),
        "bars": bars,
    }


def _tempo_map_from_bar_map(
    bar_map: dict,
    bpm: float,
    beats_per_bar: int,
    beat_type: int,
    fallback_first_downbeat: float,
) -> TempoMap | None:
    """Construct TempoMap directly from a Stage 1 `bar_map` without any nearest-beat snapping."""
    bars = bar_map.get("bars")
    if not isinstance(bars, list) or not bars:
        return None
    bm_mode = str(bar_map.get("mode") or "fixed-tempo")
    bm_fd = float(bar_map.get("first_downbeat", fallback_first_downbeat))
    bar_q = float(bar_map.get("bar_quarters", float(beats_per_bar) * (4.0 / float(beat_type))))

    if bm_mode != "tempo-map":
        return TempoMap(
            bpm=float(bpm),
            beats_per_bar=int(beats_per_bar),
            beat_type=int(beat_type),
            first_downbeat=bm_fd,
            mode="fixed-tempo",
            bar_map=bar_map,
        )

    q_pts: list[float] = []
    t_pts: list[float] = []
    for b in bars:
        b_num = int(b["bar"])
        q0 = (b_num - 1) * bar_q
        b_beats = b.get("beats") or [b["start_sec"]]
        for j, bt in enumerate(b_beats):
            qv = q0 + float(j)
            tv = float(bt)
            if not t_pts or (tv > t_pts[-1] + 1e-4 and qv > q_pts[-1] + 1e-6):
                q_pts.append(qv)
                t_pts.append(tv)
    # Include end_sec of final bar so bar_bounds_sec / interpolation stays exact to song end
    last_bar = bars[-1]
    last_bnum = int(last_bar["bar"])
    last_beats = last_bar.get("beats") or [last_bar["start_sec"]]
    last_q_end = (last_bnum - 1) * bar_q + float(len(last_beats))
    last_t_end = float(last_bar["end_sec"])
    if t_pts and last_t_end > t_pts[-1] + 1e-4 and last_q_end > q_pts[-1] + 1e-6:
        q_pts.append(last_q_end)
        t_pts.append(last_t_end)

    if len(t_pts) < 2:
        return TempoMap(
            bpm=float(bpm),
            beats_per_bar=int(beats_per_bar),
            beat_type=int(beat_type),
            first_downbeat=bm_fd,
            mode="fixed-tempo",
            bar_map=bar_map,
        )

    return TempoMap(
        bpm=float(bpm),
        beats_per_bar=int(beats_per_bar),
        beat_type=int(beat_type),
        first_downbeat=bm_fd,
        mode="tempo-map",
        q_grid=np.asarray(q_pts, dtype=np.float64),
        t_grid=np.asarray(t_pts, dtype=np.float64),
        bar_map=bar_map,
    )


def load_tempo_map(
    stage1_cal_path: str | Path | None,
    bpm: float,
    beats_per_bar: int,
    beat_type: int,
    first_downbeat: float,
) -> TempoMap:
    """Load TempoMap directly from `bar_map` in stage1_calibration.json (with legacy fallback, no beat snapping)."""
    base = TempoMap(
        bpm=float(bpm),
        beats_per_bar=int(beats_per_bar),
        beat_type=int(beat_type),
        first_downbeat=float(first_downbeat),
        mode="fixed-tempo",
    )
    if not stage1_cal_path:
        return base
    p = Path(stage1_cal_path)
    if not p.is_file():
        return base
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return base

    cal = data.get("calibration") or {}
    # Primary path (PR-A): read unified BarMap directly without snapping first_downbeat
    bar_map = data.get("bar_map") or cal.get("bar_map")
    if isinstance(bar_map, dict) and bar_map.get("bars"):
        bm_tmap = _tempo_map_from_bar_map(
            bar_map=bar_map,
            bpm=float(bpm),
            beats_per_bar=int(beats_per_bar),
            beat_type=int(beat_type),
            fallback_first_downbeat=float(first_downbeat),
        )
        if bm_tmap is not None:
            return bm_tmap

    # Legacy fallback (no bar_map in older stage1_calibration.json): anchor directly at ref_db via linear interpolation
    tmap = data.get("tempo_map") or cal.get("tempo_map") or {}
    mode = str(tmap.get("mode") or cal.get("tempo_mode") or "fixed-tempo")
    raw_beats = tmap.get("quarter_beats")
    if mode != "tempo-map" or not isinstance(raw_beats, list) or len(raw_beats) < 2:
        return base

    t_arr = np.asarray(raw_beats, dtype=np.float64)
    keep = [0]
    for i in range(1, len(t_arr)):
        if t_arr[i] > t_arr[keep[-1]] + 1e-4:
            keep.append(i)
    if len(keep) < 2:
        return base
    t_arr = t_arr[keep]

    ref_db = float(tmap.get("first_downbeat", first_downbeat))
    idx_arr = np.arange(len(t_arr), dtype=np.float64)
    if ref_db <= float(t_arr[0]):
        dt0 = max(1e-4, float(t_arr[1] - t_arr[0]))
        q_ref = (ref_db - float(t_arr[0])) / dt0
    elif ref_db >= float(t_arr[-1]):
        dt1 = max(1e-4, float(t_arr[-1] - t_arr[-2]))
        q_ref = float(idx_arr[-1]) + (ref_db - float(t_arr[-1])) / dt1
    else:
        q_ref = float(np.interp(ref_db, t_arr, idx_arr))
    q_arr = idx_arr - q_ref
    return TempoMap(
        bpm=float(bpm),
        beats_per_bar=int(beats_per_bar),
        beat_type=int(beat_type),
        first_downbeat=ref_db,
        mode="tempo-map",
        q_grid=q_arr,
        t_grid=t_arr,
    )
