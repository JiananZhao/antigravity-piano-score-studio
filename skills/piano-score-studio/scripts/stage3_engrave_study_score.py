"""Stage 3: Generalized pedagogical piano score engraver (MusicXML + MuseScore 4 PDF).

Produces a clean, human-readable study edition for any solo piano MIDI/audio:
- Proper anacrusis (Bar 0 implicit=yes) or full-bar start
- Ledger-line-driven LH clef switching with hysteresis and 8va/8vb octave shifts
- Viterbi DP temporal hand splitting (configurable span limit, hand-crossing & LH melody aware)
- Max 2 voices per hand, hidden structural spacer rests, audio-aware legato gap fill
- Configurable quantization grid (8th / triplet-8th / 16th) & simple/compound meters (beat-type 4 or 8)
- Beat-grouped beaming and key-consistent enharmonic spelling
- Phrase dynamics derived automatically from bar_lh_rh_envelope.csv (when provided)
- Balanced A4 4-bar phrase pagination
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import shutil
import subprocess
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
from bar_repair_loop import apply_bar_overrides_to_notes, load_bar_overrides

DIVISIONS = 2  # Default divisions per quarter note (2 = eighth-note grid)

SHARP_PC_SPELLING = {
    0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("D", 1), 4: ("E", 0), 5: ("F", 0),
    6: ("F", 1), 7: ("G", 0), 8: ("G", 1), 9: ("A", 0), 10: ("A", 1), 11: ("B", 0),
}
FLAT_PC_SPELLING = {
    0: ("C", 0), 1: ("D", -1), 2: ("D", 0), 3: ("E", -1), 4: ("E", 0), 5: ("F", 0),
    6: ("F", 1), 7: ("G", 0), 8: ("A", -1), 9: ("A", 0), 10: ("B", -1), 11: ("B", 0),
}
SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]


def key_sig_alter(fifths: int) -> dict[str, int]:
    if fifths > 0:
        return {s: 1 for s in SHARP_ORDER[:fifths]}
    if fifths < 0:
        return {s: -1 for s in FLAT_ORDER[:-fifths]}
    return {}


@dataclasses.dataclass
class RawNote:
    start_slot: int
    dur: int
    pitch: int
    hand: int = 1
    arpeggiate: bool = False


@dataclasses.dataclass
class BarSegment:
    bar: int
    slot: int
    dur: int
    pitch: int
    hand: int
    tie_stop: bool = False
    tie_start: bool = False
    arpeggiate: bool = False


@dataclasses.dataclass
class ChordEvent:
    slot: int
    dur: int
    segs: list[BarSegment]


@dataclasses.dataclass
class RenderedAtom:
    slot: int
    dur: int
    type_str: str
    dotted: bool
    is_rest: bool
    print_object: bool
    pitches: list[tuple[int, bool, bool, bool]]
    beam1: str | None = None
    beam2: str | None = None
    tuplet: tuple[int, int] | None = None


def compute_grid_metrics(beats_per_bar: int, beat_type: int, grid: int) -> tuple[int, int, int, int]:
    """Return (divisions, bar_slots, beat_slots, beam_group_slots)."""
    divisions = grid  # MusicXML divisions = slots per quarter note (2=8th, 3=triplet-8th, 4=16th)
    if beat_type == 8 and divisions == 3:
        raise ValueError("--grid 3 (quarter-note triplets) is only valid with --beat-type 4; use --grid 2 or 4 for 6/8.")
    bar_slots = (beats_per_bar * divisions * 4) // beat_type
    if beat_type == 8 and beats_per_bar % 3 == 0:
        beat_slots = 3 * (divisions // 2)  # compound dotted-quarter beat (3 eighths)
    else:
        beat_slots = divisions if beat_type == 4 else max(1, divisions // 2)
    beam_group_slots = beat_slots
    return divisions, bar_slots, beat_slots, beam_group_slots


def load_midi_notes(path: Path, divisions: int, bar_slots: int, has_pickup: bool | None = None) -> tuple[list[RawNote], int]:
    """Load MIDI notes quantized to the chosen division grid; detect Bar 0 pickup if first bar is partial."""
    mid = mido.MidiFile(path)
    ticks_per_slot = mid.ticks_per_beat / float(divisions)
    notes: list[RawNote] = []
    for tr in mid.tracks:
        t = 0
        active: dict[int, int] = {}
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in active:
                    st = active.pop(msg.note)
                    if t > st:
                        notes.append(
                            RawNote(
                                int(round(st / ticks_per_slot)),
                                max(1, int(round((t - st) / ticks_per_slot))),
                                msg.note,
                            )
                        )
                active[msg.note] = t
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    st = active.pop(msg.note)
                    if t > st:
                        notes.append(
                            RawNote(
                                int(round(st / ticks_per_slot)),
                                max(1, int(round((t - st) / ticks_per_slot))),
                                msg.note,
                            )
                        )
    notes.sort(key=lambda n: (n.start_slot, n.pitch))
    if not notes:
        return notes, 0
    first_slot = notes[0].start_slot
    if has_pickup is False:
        pickup_start = 0
    else:
        pickup_start = first_slot if (0 < first_slot < bar_slots) else 0
    return notes, pickup_start


def load_slot_rms_db(
    audio_path: Path,
    bpm: float,
    beat_type: int,
    divisions: int,
    first_downbeat: float,
    bar1_slot: int,
    total_slots: int,
    tempo_map: TempoMap | None = None,
) -> np.ndarray:
    data, sr = sf.read(str(audio_path), dtype="float64", always_2d=True)
    mono = data.mean(axis=1)
    quarter_s = (60.0 / bpm) * (beat_type / 4.0)
    slot_s = quarter_s / float(divisions)
    dbs = np.full(total_slots, -60.0, dtype=np.float64)
    for s in range(total_slots):
        if tempo_map is not None and tempo_map.is_rubato:
            t0 = tempo_map.slot_to_sec(s - bar1_slot, divisions)
            t1 = tempo_map.slot_to_sec(s + 1 - bar1_slot, divisions)
        else:
            t0 = first_downbeat + (s - bar1_slot) * slot_s
            t1 = t0 + slot_s
        i0, i1 = max(0, int(round(t0 * sr))), min(len(mono), int(round(t1 * sr)))
        if i1 > i0:
            dbs[s] = 20.0 * np.log10(float(np.sqrt(np.mean(mono[i0:i1] ** 2))) + 1e-12)
    return dbs


DIATONIC_STEP_IDX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}


def count_ledger_lines(
    midi_pitch: int,
    pc_table: dict[int, tuple[str, int]],
    clef_sign: str = "G",
    octave_shift_diatonic: int = 0,
) -> tuple[int, int]:
    """Return (signed_ledgers, abs_ledgers) for a sounding MIDI pitch on treble ('G') or bass ('F') clef.

    Positive signed_ledgers = above staff; negative = below staff.
    `octave_shift_diatonic` is -7 for 8va (type='down') and +7 for 8vb (type='up').
    """
    step, _ = pc_table[midi_pitch % 12]
    octv = (midi_pitch // 12) - 1
    pos = octv * 7 + DIATONIC_STEP_IDX[step] + octave_shift_diatonic
    lo_line, hi_line = (18, 26) if clef_sign == "F" else (30, 38)
    if pos > hi_line:
        n = (pos - hi_line) // 2
        return n, n
    if pos < lo_line:
        n = (lo_line - pos) // 2
        return -n, n
    return 0, 0


def split_hands(
    notes: list[RawNote],
    split_center: float = 63.5,
    lh_max_pitch: int = 65,
    rh_min_pitch: int = 58,
    max_hand_span: int = 12,
    allow_hand_crossing: bool = True,
    lh_hard_ceiling: int | None = None,
    rh_hard_floor: int | None = None,
) -> None:
    """PR-C: Viterbi DP temporal hand-splitting with configurable max hand span.

    Optimizes hand assignment jointly over time rather than greedily per onset:
    - Enforces human hand-span feasibility (`max_hand_span`, heavily penalizing >16st impossible spans)
    - Preserves temporal voice continuity (supporting LH melody above C4 and hand crossing)
    - Uses a soft register comfort prior instead of hard pitch walls
    """
    if not notes:
        return

    by_slot: dict[int, list[RawNote]] = {}
    for n in notes:
        n.arpeggiate = False
        by_slot.setdefault(n.start_slot, []).append(n)

    slots = sorted(by_slot.keys())
    beam_k = 12
    impossible_span = max(16, max_hand_span + 4)
    all_pitches = [n.pitch for n in notes]
    p25 = float(np.percentile(all_pitches, 25))
    p75 = float(np.percentile(all_pitches, 75))
    eff_lh_ceil = float(lh_hard_ceiling) if lh_hard_ceiling is not None else min(78.0, max(split_center + 6.0, p75 + 4.0))
    eff_rh_floor = float(rh_hard_floor) if rh_hard_floor is not None else max(42.0, min(split_center - 10.0, p25 - 4.0))

    def _span_cost(pitches: list[int]) -> float:
        if len(pitches) < 2:
            return 0.0
        sp = pitches[-1] - pitches[0]
        if sp <= max_hand_span:
            return 0.6 * max(0, sp - 10)
        if sp <= impossible_span:
            return 35.0 * float((sp - max_hand_span) ** 2)
        return 400.0 * float((sp - max_hand_span) ** 2)

    def _static_cost(lh_p: list[int], rh_p: list[int]) -> float:
        cost = _span_cost(lh_p) + _span_cost(rh_p)
        # Soft linear register comfort prior (never overrides span feasibility or strong voice continuity)
        for p in lh_p:
            if p > split_center:
                cost += 0.50 * (p - split_center)
            if p > lh_max_pitch:
                cost += 0.90 * (p - lh_max_pitch)
            if p > eff_lh_ceil:
                cost += 2.5 * (p - eff_lh_ceil)
        for p in rh_p:
            if p < split_center:
                cost += 0.50 * (split_center - p)
            if p < rh_min_pitch:
                cost += 0.90 * (rh_min_pitch - p)
            if p < eff_rh_floor:
                cost += 2.5 * (eff_rh_floor - p)
        # Gentle hand-crossing penalty (allowed when musically optimal or required by span)
        if lh_p and rh_p and lh_p[-1] > rh_p[0]:
            cost += 8.0 + 1.2 * float(lh_p[-1] - rh_p[0])
        return cost

    def _candidates(grp: list[RawNote]) -> list[tuple[tuple[int, ...], float, list[int], list[int]]]:
        k = len(grp)
        cands: list[tuple[tuple[int, ...], float, list[int], list[int]]] = []
        if k == 1:
            p = grp[0].pitch
            cands.append(((2,), _static_cost([p], []), [p], []))
            cands.append(((1,), _static_cost([], [p]), [], [p]))
            return cands

        if allow_hand_crossing and k <= 6:
            # Enumerate all 2^k hand masks (<= 64) to allow hand-crossing and LH melody above C4
            for mask in range(1 << k):
                lh_p: list[int] = []
                rh_p: list[int] = []
                hands: list[int] = []
                for idx in range(k):
                    if (mask >> idx) & 1:
                        rh_p.append(grp[idx].pitch)
                        hands.append(1)
                    else:
                        lh_p.append(grp[idx].pitch)
                        hands.append(2)
                cands.append((tuple(hands), _static_cost(lh_p, rh_p), lh_p, rh_p))
        else:
            for s in range(k + 1):
                lh_p = [x.pitch for x in grp[:s]]
                rh_p = [x.pitch for x in grp[s:]]
                hands = [2] * s + [1] * (k - s)
                cands.append((tuple(hands), _static_cost(lh_p, rh_p), lh_p, rh_p))

        cands.sort(key=lambda item: item[1])
        return cands[:beam_k]

    # Viterbi state: (lh_centroid, rh_centroid, cum_cost, back_idx, hands_tuple)
    init_lh_c = 50.0
    init_rh_c = 72.0
    layers: list[list[tuple[float, float, float, int, tuple[int, ...]]]] = []
    prev_slot = slots[0]

    for s_idx, t in enumerate(slots):
        grp = sorted(by_slot[t], key=lambda x: x.pitch)
        cands = _candidates(grp)
        layer: list[tuple[float, float, float, int, tuple[int, ...]]] = []

        if s_idx == 0:
            for hands, e_cost, lh_p, rh_p in cands:
                lh_c = (sum(lh_p) / len(lh_p)) if lh_p else init_lh_c
                rh_c = (sum(rh_p) / len(rh_p)) if rh_p else init_rh_c
                layer.append((lh_c, rh_c, e_cost, -1, hands))
        else:
            dt = max(1, t - prev_slot)
            w_cont = 1.8 / (1.0 + 0.12 * dt)
            prev_layer = layers[-1]
            for hands, e_cost, lh_p, rh_p in cands:
                cur_lh_c = (sum(lh_p) / len(lh_p)) if lh_p else None
                cur_rh_c = (sum(rh_p) / len(rh_p)) if rh_p else None
                best_tot = float("inf")
                best_prev = 0
                best_lh_out = init_lh_c
                best_rh_out = init_rh_c

                for p_idx, (p_lh, p_rh, p_cost, _, p_hands) in enumerate(prev_layer):
                    tr_cost = 0.0
                    prev_had_lh = 2 in p_hands
                    prev_had_rh = 1 in p_hands
                    if cur_lh_c is not None:
                        tr_cost += w_cont * abs(cur_lh_c - p_lh)
                    elif prev_had_lh and dt <= 6 and len(rh_p) >= 2 and abs(min(rh_p) - p_lh) <= 4:
                        # Avoid dropping an active LH voice mid-phrase into RH when pitch is continuous with LH
                        tr_cost += 24.0 * (w_cont / 1.8)
                    if cur_rh_c is not None:
                        tr_cost += w_cont * abs(cur_rh_c - p_rh)
                    elif prev_had_rh and dt <= 6 and len(lh_p) >= 2 and abs(max(lh_p) - p_rh) <= 4:
                        tr_cost += 24.0 * (w_cont / 1.8)
                    tot = p_cost + e_cost + tr_cost
                    if tot < best_tot:
                        best_tot = tot
                        best_prev = p_idx
                        best_lh_out = cur_lh_c if cur_lh_c is not None else (0.88 * p_lh + 0.12 * init_lh_c)
                        best_rh_out = cur_rh_c if cur_rh_c is not None else (0.88 * p_rh + 0.12 * init_rh_c)
                layer.append((best_lh_out, best_rh_out, best_tot, best_prev, hands))

        layers.append(layer)
        prev_slot = t

    # Backtrack optimal assignment
    best_last = min(range(len(layers[-1])), key=lambda idx: layers[-1][idx][2])
    chosen_hands: list[tuple[int, ...]] = [()] * len(slots)
    cur_idx = best_last
    for s_idx in range(len(slots) - 1, -1, -1):
        chosen_hands[s_idx] = layers[s_idx][cur_idx][4]
        cur_idx = layers[s_idx][cur_idx][3]

    # Apply hands and mark <arpeggiate/> only on chords still exceeding max_hand_span
    for s_idx, t in enumerate(slots):
        grp = sorted(by_slot[t], key=lambda x: x.pitch)
        hands = chosen_hands[s_idx]
        lh_notes: list[RawNote] = []
        rh_notes: list[RawNote] = []
        for note, h in zip(grp, hands):
            note.hand = h
            if h == 2:
                lh_notes.append(note)
            else:
                rh_notes.append(note)
        if len(rh_notes) >= 2 and (rh_notes[-1].pitch - rh_notes[0].pitch) > max_hand_span:
            for x in rh_notes:
                x.arpeggiate = True
        if len(lh_notes) >= 2 and (lh_notes[-1].pitch - lh_notes[0].pitch) > max_hand_span:
            for x in lh_notes:
                x.arpeggiate = True


def plan_staff_clefs(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    staff: int,
    start_bar: int,
    max_bar: int,
    pc_table: dict[int, tuple[str, int]],
    bar_slots: int = 16,
    beat_slots: int = 4,
    default_clef: str | None = None,
    min_hold_beats: float = 4.0,
    switch_cost: float = 6.0,
) -> dict[tuple[int, int], str]:
    """PR-C2: Beat-level ledger-line-driven clef switching ('F' vs 'G') with time-based hysteresis for RH or LH.

    - Counts ALL actively sounding notes across ALL voices on this staff in every beat window
      (not just notes with onsets in that window), so a sustained Voice 2 bass note is never
      ignored when planning a mid-bar clef switch.
    - Strictly forbids switching clef at any beat boundary spanned by a sustaining note in any
      voice (`ev.slot < bs < ev.slot + ev.dur`, or an incoming cross-bar `tie_stop` at `bs == 0`).
    """
    def_clef = default_clef or ("G" if staff == 1 else "F")
    alt_clef = "F" if def_clef == "G" else "G"
    bstep = max(1, int(beat_slots))

    # Build chronological beat windows across the entire piece: (bar, beat_slot, sounding_pitches, switch_blocked)
    windows: list[tuple[int, int, list[int], bool]] = []
    for b in range(start_bar, max_bar + 1):
        v1, v2 = bar_voices.get((b, staff), ([], None))
        evs = list(v1) + (list(v2) if v2 else [])
        if not evs:
            windows.append((b, 0, [], False))
            continue
        max_ev_end = max(ev.slot + ev.dur for ev in evs)
        n_beats = max(1, (max(bar_slots if b > 0 else max_ev_end, max_ev_end) + bstep - 1) // bstep)
        for bi in range(n_beats):
            bs = bi * bstep
            be = bs + bstep
            sounding: list[int] = []
            blocked = False
            for ev in evs:
                ev_end = ev.slot + ev.dur
                if ev.slot < be and ev_end > bs:
                    for seg in ev.segs:
                        sounding.append(seg.pitch)
                # Forbid clef switch if any note in any voice is sustaining across this beat boundary
                if ev.slot < bs < ev_end:
                    blocked = True
                elif bs == 0 and ev.slot == 0 and any(seg.tie_stop for seg in ev.segs):
                    blocked = True
            windows.append((b, bs, sounding, blocked))

    if not windows:
        return {}

    def _win_cost(pitches: list[int], clef_sign: str) -> float:
        if not pitches:
            return 0.0
        cost = 0.0
        for p in pitches:
            _, abs_l = count_ledger_lines(p, pc_table, clef_sign=clef_sign)
            cost += float(abs_l) + 3.5 * float(max(0, abs_l - 2))
        if clef_sign != def_clef:
            cost += 0.25
        return cost

    states = ("F", "G")
    dp: list[dict[str, tuple[float, str]]] = []
    for idx, (_, _, pitches, blocked) in enumerate(windows):
        row: dict[str, tuple[float, str]] = {}
        for st in states:
            em = _win_cost(pitches, st)
            if idx == 0:
                init_pen = 0.0 if st == def_clef else switch_cost
                row[st] = (em + init_pen, st)
            else:
                best_c = float("inf")
                best_p = def_clef
                for pst in states:
                    if pst != st and blocked:
                        continue
                    tr = 0.0 if pst == st else switch_cost
                    tot = dp[-1][pst][0] + tr + em
                    if tot < best_c:
                        best_c = tot
                        best_p = pst
                row[st] = (best_c, best_p)
        dp.append(row)

    cur = min(states, key=lambda s: dp[-1][s][0])
    seq = [""] * len(windows)
    for idx in range(len(windows) - 1, -1, -1):
        seq[idx] = cur
        cur = dp[idx][cur][1]

    # Enforce time-based hysteresis (`min_hold_beats`) on short alt_clef islands
    # (only revert islands whose endpoints don't violate a blocked boundary)
    if min_hold_beats > 0.0:
        beats_per_bar_f = max(1.0, float(bar_slots) / float(bstep))
        i = 0
        while i < len(seq):
            if seq[i] == alt_clef:
                j = i
                while j < len(seq) and seq[j] == alt_clef:
                    j += 1
                t0 = windows[i][0] * beats_per_bar_f + (windows[i][1] / float(bstep))
                t1 = (
                    windows[j][0] * beats_per_bar_f + (windows[j][1] / float(bstep))
                    if j < len(windows)
                    else (windows[j - 1][0] + 1) * beats_per_bar_f
                )
                if (t1 - t0) < min_hold_beats and j < len(seq):
                    for k in range(i, j):
                        seq[k] = def_clef
                i = j
            else:
                i += 1

    return {(b, bs): st for (b, bs, _, _), st in zip(windows, seq)}


def plan_lh_clefs(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    start_bar: int,
    max_bar: int,
    pc_table: dict[int, tuple[str, int]],
    min_hold_bars: int = 2,
    switch_cost: float = 6.0,
) -> dict[int, str]:
    """Backwards-compatible bar-level wrapper around `plan_staff_clefs` for Staff 2 (LH)."""
    beat_map = plan_staff_clefs(
        bar_voices,
        staff=2,
        start_bar=start_bar,
        max_bar=max_bar,
        pc_table=pc_table,
        bar_slots=16,
        beat_slots=4,
        default_clef="F",
        min_hold_beats=float(min_hold_bars * 4),
        switch_cost=switch_cost,
    )
    return {b: beat_map.get((b, 0), "F") for b in range(start_bar, max_bar + 1)}


def resolve_display_staff(
    pitches: list[int],
    native_staff: int,
    native_clef: str,
    other_clef: str,
    pc_table: dict[int, tuple[str, int]],
) -> int:
    """PR-C2: Cross-staff engraving decision for intra-bar wide arpeggios / register excursions.

    When an LH note/chord in Bass clef exceeds 2 ledger lines above the staff (or an RH note/chord
    in Treble clef exceeds 2 ledger lines below the staff), render it cross-staff on the opposite
    staff (while keeping its native `<voice>`) if doing so strictly reduces ledger lines.
    """
    if not pitches or native_clef == other_clef:
        return native_staff
    if native_staff == 2 and native_clef == "F" and other_clef == "G":
        max_native = max(count_ledger_lines(p, pc_table, "F")[0] for p in pitches)
        if max_native > 2:
            # Check if writing on Treble staff strictly reduces worst-case abs ledger lines
            worst_f = max(count_ledger_lines(p, pc_table, "F")[1] for p in pitches)
            worst_g = max(count_ledger_lines(p, pc_table, "G")[1] for p in pitches)
            if worst_g < worst_f and min(count_ledger_lines(p, pc_table, "G")[0] for p in pitches) >= -2:
                return 1
    elif native_staff == 1 and native_clef == "G" and other_clef == "F":
        min_native = min(count_ledger_lines(p, pc_table, "G")[0] for p in pitches)
        if min_native < -2:
            worst_g = max(count_ledger_lines(p, pc_table, "G")[1] for p in pitches)
            worst_f = max(count_ledger_lines(p, pc_table, "F")[1] for p in pitches)
            if worst_f < worst_g and max(count_ledger_lines(p, pc_table, "F")[0] for p in pitches) <= 2:
                return 2
    return native_staff


def select_tempo_expression(
    bpm: float,
    profile: dict | None = None,
    explicit_text: str | None = None,
) -> str:
    """PR-D: Derive standard tempo expression text from BPM and style profile (no hardcoded 'Moderato')."""
    if explicit_text and explicit_text.strip():
        return explicit_text.strip()
    eng = (profile or {}).get("engraving") or {}
    if eng.get("tempo_text"):
        return str(eng["tempo_text"]).strip()
    pid = str((profile or {}).get("profile_id", "")).lower()
    if "jazz" in pid:
        if bpm < 80:
            return "Slow Jazz Ballad"
        if bpm < 120:
            return "Medium Swing"
        return "Up-Tempo Swing"
    if bpm < 56.0:
        return "Largo espressivo"
    if bpm < 68.0:
        return "Adagio espressivo"
    if bpm < 80.0:
        return "Andante espressivo"
    if bpm < 100.0:
        return "Moderato espressivo"
    if bpm < 120.0:
        return "Allegretto"
    if bpm < 144.0:
        return "Allegro"
    return "Vivace"


def plan_grouped_cross_staff(
    atoms: list[RenderedAtom],
    native_staff: int,
    bar: int,
    rh_clef_map: dict[tuple[int, int], str],
    lh_clef_map: dict[tuple[int, int], str],
    beat_slots: int,
    beam_group_slots: int,
    pc_table: dict[int, tuple[str, int]],
) -> list[int]:
    """PR-D: Plan cross-staff display per contiguous beamed/arpeggio group rather than per single note.

    Groups consecutive non-rest atoms within the same beam/beat group (or connected beam run) and
    decides cross-staff placement jointly for the group when crossing strictly reduces worst-case
    ledger lines without pushing other notes in the group past 2 ledger lines.
    """
    n = len(atoms)
    result = [native_staff] * n
    if n == 0:
        return result

    def _clef_at_local(cmap: dict[tuple[int, int], str], sl: int, fallback: str) -> str:
        bs = (sl // max(1, beat_slots)) * max(1, beat_slots)
        if (bar, bs) in cmap:
            return cmap[(bar, bs)]
        cands = [s for (bb, s) in cmap if bb == bar and s <= sl]
        return cmap[(bar, max(cands))] if cands else cmap.get((bar, 0), fallback)

    # Partition non-rest atoms into contiguous beam/beat groups
    groups: list[list[int]] = []
    cur_grp: list[int] = []
    for idx, at in enumerate(atoms):
        if at.is_rest or not at.pitches:
            if cur_grp:
                groups.append(cur_grp)
                cur_grp = []
            continue
        if not cur_grp:
            cur_grp = [idx]
        else:
            prev_at = atoms[cur_grp[-1]]
            same_beam_grp = (at.slot // max(1, beam_group_slots)) == (prev_at.slot // max(1, beam_group_slots))
            contiguous = at.slot == (prev_at.slot + prev_at.dur)
            if same_beam_grp and contiguous:
                cur_grp.append(idx)
            else:
                groups.append(cur_grp)
                cur_grp = [idx]
    if cur_grp:
        groups.append(cur_grp)

    for grp in groups:
        # Evaluate per-atom desired staff and group-level feasibility
        desired = []
        grp_pitches: list[int] = []
        for idx in grp:
            at = atoms[idx]
            ps = [p[0] for p in at.pitches]
            grp_pitches.extend(ps)
            c_rh = _clef_at_local(rh_clef_map, at.slot, "G")
            c_lh = _clef_at_local(lh_clef_map, at.slot, "F")
            nat_c, oth_c = (c_rh, c_lh) if native_staff == 1 else (c_lh, c_rh)
            desired.append(resolve_display_staff(ps, native_staff, nat_c, oth_c, pc_table))

        other_staff = 1 if native_staff == 2 else 2
        n_cross = sum(1 for d in desired if d == other_staff)
        if n_cross == 0:
            continue
        # If >= half the group wants cross-staff and the whole group is readable on other_staff,
        # move the entire group together to avoid flickering; otherwise keep individual decisions
        # only for atoms that truly exceed 3 ledger lines on native staff.
        c_rh0 = _clef_at_local(rh_clef_map, atoms[grp[0]].slot, "G")
        c_lh0 = _clef_at_local(lh_clef_map, atoms[grp[0]].slot, "F")
        oth_c0 = c_rh0 if other_staff == 1 else c_lh0
        nat_c0 = c_lh0 if native_staff == 2 else c_rh0
        whole_readable = (
            all(count_ledger_lines(p, pc_table, oth_c0)[1] <= 2 for p in grp_pitches)
            and max(count_ledger_lines(p, pc_table, oth_c0)[1] for p in grp_pitches)
            < max(count_ledger_lines(p, pc_table, nat_c0)[1] for p in grp_pitches)
        )
        if n_cross * 2 >= len(grp) and whole_readable:
            for idx in grp:
                result[idx] = other_staff
        else:
            for idx, d in zip(grp, desired):
                result[idx] = d

    return result


def plan_score_octave_shifts(
    timeline: list[tuple[int, int, int, list[int], str, bool]],
    pc_table: dict[int, tuple[str, int]],
) -> tuple[dict[tuple[int, int, int], str], dict[tuple[int, int, int], str]]:
    """PR-C2: Score-wide cross-bar 8va ('down') / 8vb ('up') planner with gap hysteresis.

    `timeline` is a chronological list of `(bar, voice_slot_id, atom_idx, pitches, clef_sign, has_v2_conflict)`
    for a single display staff. Allows a single continuous 8va/8vb bracket to span multiple bars
    (and brief readable dips), avoiding repeated per-bar open/close brackets while guaranteeing
    every shift is strictly closed (`unclosed_octave_shifts == 0`).
    """
    starts: dict[tuple[int, int, int], str] = {}
    stops: dict[tuple[int, int, int], str] = {}
    if not timeline:
        return starts, stops

    n = len(timeline)
    need_8va = [False] * n
    need_8vb = [False] * n
    can_hold_8va = [False] * n
    can_hold_8vb = [False] * n

    for i, (_, _, _, pitches, csign, _) in enumerate(timeline):
        if not pitches:
            continue
        if csign == "G":
            need_8va[i] = (
                any(count_ledger_lines(p, pc_table, "G")[0] > 3 for p in pitches)
                and all(count_ledger_lines(p, pc_table, "G", octave_shift_diatonic=-7)[1] <= 3 for p in pitches)
            )
            can_hold_8va[i] = all(count_ledger_lines(p, pc_table, "G", octave_shift_diatonic=-7)[0] >= -2 for p in pitches)
        else:
            need_8vb[i] = (
                any(count_ledger_lines(p, pc_table, "F")[0] < -3 for p in pitches)
                and all(count_ledger_lines(p, pc_table, "F", octave_shift_diatonic=7)[1] <= 3 for p in pitches)
            )
            can_hold_8vb[i] = all(count_ledger_lines(p, pc_table, "F", octave_shift_diatonic=7)[0] <= 2 for p in pitches)

    active: str | None = None
    last_key: tuple[int, int, int] | None = None
    last_bar: int | None = None

    for i, (b, v_id, a_idx, pitches, csign, has_v2_conflict) in enumerate(timeline):
        key = (b, v_id, a_idx)
        # If previous bar had a low V2 conflict on this staff, close before crossing into new bar
        if active is not None and last_bar is not None and b != last_bar and has_v2_conflict:
            if last_key is not None:
                stops[last_key] = "stop"
            active = None

        if active is None:
            if need_8va[i]:
                starts[key] = "down"
                active = "down"
            elif need_8vb[i]:
                starts[key] = "up"
                active = "up"
        elif active == "down":
            # Look ahead up to 6 note events to bridge brief dips inside a continuous 8va phrase
            upcoming_8va = any(need_8va[j] for j in range(i + 1, min(n, i + 7)))
            stay = need_8va[i] or (can_hold_8va[i] and (upcoming_8va or any(count_ledger_lines(p, pc_table, "G")[0] >= 2 for p in pitches)))
            if not stay:
                if last_key is not None:
                    stops[last_key] = "stop"
                active = None
                if need_8vb[i]:
                    starts[key] = "up"
                    active = "up"
        elif active == "up":
            upcoming_8vb = any(need_8vb[j] for j in range(i + 1, min(n, i + 7)))
            stay = need_8vb[i] or (can_hold_8vb[i] and (upcoming_8vb or any(count_ledger_lines(p, pc_table, "F")[0] <= -2 for p in pitches)))
            if not stay:
                if last_key is not None:
                    stops[last_key] = "stop"
                active = None
                if need_8va[i]:
                    starts[key] = "down"
                    active = "down"

        last_key = key
        last_bar = b

    if active is not None and last_key is not None:
        stops[last_key] = "stop"

    return starts, stops

def load_pedal_spans_slots(
    midi_path: Path | None,
    divisions: int,
    bar1_slot: int,
    pedal_spans_json: Path | None = None,
    stage1_cal: dict | None = None,
    threshold: int = 64,
) -> list[tuple[int, int]]:
    """Load sustain pedal (CC64) down intervals in global slot coordinates (PR-B).

    Prefers BarMap-aligned `pedal_spans.json` (explicit or referenced by `stage1_cal`),
    and falls back to reading CC64 control changes directly from `midi_path`.
    """
    spans: list[tuple[int, int]] = []
    p_json = pedal_spans_json
    if p_json is None and isinstance(stage1_cal, dict):
        cand = (stage1_cal.get("outputs") or {}).get("pedal_spans_json")
        if cand and Path(cand).is_file():
            p_json = Path(cand)
    if p_json is not None and p_json.is_file():
        data = json.loads(p_json.read_text(encoding="utf-8"))
        for sp in data.get("spans") or []:
            s_sl = max(0, bar1_slot + int(round(float(sp["start_q"]) * divisions)))
            e_sl = max(s_sl, bar1_slot + int(round(float(sp["end_q"]) * divisions)))
            if e_sl > s_sl:
                spans.append((s_sl, e_sl))
    elif midi_path is not None and midi_path.is_file():
        mid = mido.MidiFile(str(midi_path))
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

    if not spans:
        return []
    spans.sort()
    merged: list[list[int]] = [list(spans[0])]
    for s_sl, e_sl in spans[1:]:
        if s_sl < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e_sl)
        else:
            merged.append([s_sl, e_sl])
    return [(a, b) for a, b in merged if b > a]


def compute_notated_sustain_durations(
    notes: list[RawNote],
    pedal_spans_slots: list[tuple[int, int]],
    divisions: int,
    bar_slots: int,
    bar1_slot: int,
    max_sustain_beats: float = 4.0,
) -> int:
    """Extend bass and inner sustained voices under CC64 pedal without smearing RH melody (PR-B).

    Notated end = min(pedal_up, next_same_pitch_onset, harmony_segment_end, cap_end).
    Melody (top RH voice) retains its original release duration.
    Returns count of notes whose notated duration was extended.
    """
    if max_sustain_beats <= 0.0 or not pedal_spans_slots or not notes:
        return 0

    max_sustain_slots = max(divisions, int(round(max_sustain_beats * divisions)))

    # 1. Index next same-pitch onset for every pitch
    by_pitch: dict[int, list[int]] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n.start_slot)
    for plist in by_pitch.values():
        plist.sort()

    # 2. Identify RH melody notes (top pitch at each RH onset slot)
    rh_top_at_slot: dict[int, int] = {}
    for n in notes:
        if n.hand == 1:
            prev = rh_top_at_slot.get(n.start_slot)
            if prev is None or n.pitch > prev:
                rh_top_at_slot[n.start_slot] = n.pitch

    # 3. Identify harmony segment boundaries: pedal lifts + LH bass-root changes
    lh_by_slot: dict[int, list[int]] = {}
    for n in notes:
        if n.hand == 2:
            lh_by_slot.setdefault(n.start_slot, []).append(n.pitch)
    lh_slots = sorted(lh_by_slot)
    harmony_bounds: set[int] = set()
    for _, p_end in pedal_spans_slots:
        harmony_bounds.add(p_end)

    prev_bass_pc: int | None = None
    prev_bass_pitch: int | None = None
    prev_bass_slot = -999
    for sl in lh_slots:
        low_p = min(lh_by_slot[sl])
        pc = low_p % 12
        is_barline = (sl >= bar1_slot) and ((sl - bar1_slot) % bar_slots == 0)
        is_beat = (sl >= bar1_slot) and ((sl - bar1_slot) % divisions == 0)
        # Upper arpeggio notes (> 12 semitones above the current bass root) belong to the same harmony
        is_bass_register = (prev_bass_pitch is None) or (low_p <= prev_bass_pitch + 12) or (low_p <= 52)
        new_root = (
            prev_bass_pc is not None
            and is_bass_register
            and is_beat
            and pc != prev_bass_pc
            and (sl - prev_bass_slot) >= (2 * divisions)
        )
        if prev_bass_pc is not None and (is_barline or new_root):
            harmony_bounds.add(sl)
        if is_barline or prev_bass_pc is None or new_root:
            prev_bass_pc = pc
            prev_bass_pitch = low_p
            prev_bass_slot = sl
    sorted_hbounds = sorted(harmony_bounds)

    def find_pedal_up(start_sl: int) -> int | None:
        for p_st, p_end in pedal_spans_slots:
            if (p_st - 1) <= start_sl < p_end:
                return p_end
        return None

    extended = 0
    for n in notes:
        # Keep top RH melody at its original release duration
        if n.hand == 1 and rh_top_at_slot.get(n.start_slot) == n.pitch:
            continue

        p_up = find_pedal_up(n.start_slot)
        if p_up is None or p_up <= n.start_slot + n.dur:
            continue

        # Next same-pitch onset
        same_p = by_pitch[n.pitch]
        nxt_same = p_up
        for s2 in same_p:
            if s2 > n.start_slot:
                nxt_same = s2
                break

        # Next harmony boundary strictly after start_slot
        harm_end = p_up
        for hb in sorted_hbounds:
            if hb > n.start_slot:
                harm_end = hb
                break

        # Cap at bar end if note starts inside a full bar and didn't already cross the barline
        if n.start_slot >= bar1_slot:
            bar_idx = (n.start_slot - bar1_slot) // bar_slots
            cur_bar_end = bar1_slot + (bar_idx + 1) * bar_slots
        else:
            cur_bar_end = bar1_slot
        orig_end = n.start_slot + n.dur
        bar_cap = cur_bar_end if orig_end <= cur_bar_end else (cur_bar_end + bar_slots)

        cap_end = n.start_slot + max(n.dur, max_sustain_slots)
        notated_end = min(p_up, nxt_same, harm_end, cap_end, bar_cap)
        if notated_end > orig_end:
            n.dur = notated_end - n.start_slot
            extended += 1

    return extended


def plan_bar_pedal_directions(
    pedal_spans_slots: list[tuple[int, int]],
    start_bar: int,
    max_bar: int,
    bar_slots: int,
    bar1_slot: int,
    pickup_start: int,
    beat_slots: int,
    pedal_style: str = "legato_harmonic",
) -> tuple[dict[int, list[tuple[int, str]]], dict]:
    """Quantize CC64 pedal spans to beat-aligned MusicXML `<pedal type="start/change/stop">` events (PR-B).

    Limits pedal changes to at most 1 per bar while preserving >= 80% coverage of CC64-down time.
    Returns `(bar_pedal_events, stats)` where `bar_pedal_events[bar] = [(slot_in_bar, ptype), ...]`.
    """
    if pedal_style == "dry_articulated" or not pedal_spans_slots:
        return {}, {"cc64_coverage_ratio": 0.0, "pedal_event_count": 0}

    min_slot = pickup_start if start_bar == 0 else bar1_slot
    total_end = bar1_slot + max_bar * bar_slots
    beat_step = max(1, int(beat_slots))

    def snap_beat(sl: int) -> int:
        return max(min_slot, min(total_end, int(round(sl / float(beat_step))) * beat_step))

    # 1. Quantize spans to beat boundaries and discard sub-beat flickers
    q_spans: list[list[int]] = []
    for s_sl, e_sl in pedal_spans_slots:
        if e_sl <= min_slot:
            continue
        qs = snap_beat(max(min_slot, s_sl))
        qe = snap_beat(e_sl)
        if qe <= qs:
            qe = min(total_end, qs + beat_step)
        if qe > qs:
            q_spans.append([qs, qe])
    if not q_spans:
        return {}, {"cc64_coverage_ratio": 0.0, "pedal_event_count": 0}

    # 2. Enforce at most 1 pedal lift/change per bar by merging multiple splits inside the same bar
    def slot_to_bar(sl: int) -> int:
        if pickup_start > 0 and sl < bar1_slot:
            return 0
        return ((sl - bar1_slot) // bar_slots) + 1

    consolidated: list[list[int]] = [q_spans[0]]
    last_change_bar = -999
    for qs, qe in q_spans[1:]:
        _prev_s, prev_e = consolidated[-1]
        gap = qs - prev_e
        b_cur = slot_to_bar(qs)
        if gap < 0:
            consolidated[-1][1] = max(prev_e, qe)
        elif gap == 0:
            # Touching boundary -> pedal change (allow at most 1 change per bar)
            if b_cur == last_change_bar:
                consolidated[-1][1] = max(prev_e, qe)
            else:
                consolidated.append([qs, qe])
                last_change_bar = b_cur
        elif gap < beat_step:
            # Sub-beat gap -> coalesce into continuous or single change
            if b_cur == last_change_bar:
                consolidated[-1][1] = max(prev_e, qe)
            else:
                consolidated.append([prev_e, qe])
                last_change_bar = b_cur
        else:
            consolidated.append([qs, qe])
            last_change_bar = b_cur

    # 3. Emit start / change / stop events placed in bars
    bar_events: dict[int, list[tuple[int, str]]] = {}

    def add_ev(global_sl: int, ptype: str) -> None:
        g = max(pickup_start if start_bar == 0 else bar1_slot, min(total_end - 1, global_sl))
        b = slot_to_bar(g)
        if b < start_bar or b > max_bar:
            return
        b_start = pickup_start if b == 0 else (bar1_slot + (b - 1) * bar_slots)
        sl_in_bar = max(0, g - b_start)
        bar_events.setdefault(b, []).append((sl_in_bar, ptype))

    # Filter out degenerate spans whose clamped stop would not be strictly after start
    valid_spans = [(s_sl, e_sl) for s_sl, e_sl in consolidated if min(total_end - 1, e_sl - 1) > max(min_slot, s_sl)]
    for idx, (s_sl, e_sl) in enumerate(valid_spans):
        prev_e = valid_spans[idx - 1][1] if idx > 0 else -1
        if idx > 0 and s_sl == prev_e:
            add_ev(s_sl, "change")
        else:
            add_ev(s_sl, "start")
        nxt_s = valid_spans[idx + 1][0] if (idx + 1 < len(valid_spans)) else -1
        if nxt_s != e_sl:
            add_ev(e_sl - 1, "stop")

    for b in bar_events:
        bar_events[b].sort(key=lambda x: x[0])

    # 4. Measure exact coverage of raw CC64-down slots by notated pedal spans
    raw_slots: set[int] = set()
    for a, b in pedal_spans_slots:
        raw_slots.update(range(a, min(total_end, b)))
    notated_slots: set[int] = set()
    for a, b in consolidated:
        notated_slots.update(range(a, min(total_end, b)))
    cov = len(raw_slots & notated_slots) / float(len(raw_slots)) if raw_slots else 0.0
    ev_cnt = sum(len(v) for v in bar_events.values())
    return bar_events, {"cc64_coverage_ratio": round(cov, 4), "pedal_event_count": ev_cnt}


def slice_into_bars(
    notes: list[RawNote], pickup_start: int, bar_slots: int
) -> tuple[dict[tuple[int, int], list[BarSegment]], int]:
    bar1_slot = bar_slots if pickup_start > 0 else 0
    max_end = max(n.start_slot + n.dur for n in notes)
    max_bar = max(1, (max_end - bar1_slot + bar_slots - 1) // bar_slots)
    bars: dict[tuple[int, int], list[BarSegment]] = {}
    for n in notes:
        cur, rem, first = n.start_slot, n.dur, True
        while rem > 0:
            if pickup_start > 0 and cur < bar_slots:
                bar, b_start, b_end = 0, pickup_start, bar_slots
            else:
                bar = ((cur - bar1_slot) // bar_slots) + 1
                b_start = bar1_slot + (bar - 1) * bar_slots
                b_end = b_start + bar_slots
            if bar > max_bar:
                break
            take = min(rem, b_end - cur)
            bars.setdefault((bar, n.hand), []).append(
                BarSegment(
                    bar=bar, slot=cur - b_start, dur=take, pitch=n.pitch, hand=n.hand,
                    tie_stop=not first, tie_start=(rem > take) and (bar < max_bar),
                    arpeggiate=n.arpeggiate if first else False,
                )
            )
            cur += take
            rem -= take
            first = False
    return bars, max_bar


def bridge_gaps(
    events: list[ChordEvent],
    bar_global_start: int,
    bar_len: int,
    slot_rms: np.ndarray,
    divisions: int,
    enable_gap_bridging: bool = True,
    bridge_rms_db: float = -38.0,
    pedal_covered_slots: set[int] | None = None,
) -> None:
    if not enable_gap_bridging:
        return
    eighth_slots = max(1, divisions // 2)
    quarter_slots = divisions
    ped = pedal_covered_slots or set()
    for i, ev in enumerate(events):
        end_sl = ev.slot + ev.dur
        if i + 1 < len(events):
            nxt = events[i + 1].slot
            if nxt > end_sl:
                if ped and all(s in ped for s in range(end_sl, nxt)):
                    ev.dur = nxt - ev.slot
                elif (nxt - end_sl) <= eighth_slots and all(
                    (bar_global_start + s) < len(slot_rms) and slot_rms[bar_global_start + s] > bridge_rms_db
                    for s in range(end_sl, nxt)
                ):
                    ev.dur = nxt - ev.slot
        else:
            gap = bar_len - end_sl
            if gap > 0:
                if ped and all(s in ped for s in range(end_sl, bar_len)):
                    ev.dur = bar_len - ev.slot
                elif gap <= quarter_slots and all(
                    slot_rms[bar_global_start + s] > bridge_rms_db
                    for s in range(end_sl, bar_len)
                    if bar_global_start + s < len(slot_rms)
                ):
                    ev.dur = bar_len - ev.slot


def simplify_bar_hand(
    segs: list[BarSegment],
    bar: int,
    bar_global_start: int,
    bar_len: int,
    slot_rms: np.ndarray,
    divisions: int,
    enable_gap_bridging: bool = True,
    bridge_rms_db: float = -38.0,
    anchor_min_dur_beats: float = 1.5,
    hand: int = 1,
    pedal_covered_slots: set[int] | None = None,
) -> tuple[list[ChordEvent], list[ChordEvent] | None]:
    """Pack per-bar segments into up to 2 clean voices without truncating sustained bass/inner voices (PR-B).

    - LH (`hand == 2`): sustained bass notes on harmony/beat anchors move to Voice 2 (stems down) while
      upper arpeggio/accompaniment notes ride in Voice 1 (stems up).
    - RH (`hand == 1`): melody stays in Voice 1 (stems up); sustained inner chord tones (or cross-bar held
      notes) move to Voice 2 (stems down).
    - Chord durations use `max(dur)` bounded by next onset (never `min(dur)`), and pedal-covered gaps are
      bridged so visible rests only appear where the piano is genuinely silent.
    """
    if not segs:
        return [], None
    by_s: dict[int, list[BarSegment]] = {}
    for s in segs:
        by_s.setdefault(s.slot, []).append(s)
    slots = sorted(by_s)

    anchor_min_dur = int(round(anchor_min_dur_beats * divisions))
    anchor_segs: list[BarSegment] = []
    anchor_is_lower = True

    if hand == 2:
        # LH: promote sustained bass notes (lowest note at slot, dur >= 1 beat, overlapping >= 1 later onset)
        # without letting higher arpeggio notes truncate an already-sustaining Voice 2 bass anchor.
        v2_busy_until = -1
        for sl in slots:
            if sl < v2_busy_until:
                continue
            grp_sl = sorted(by_s[sl], key=lambda x: x.pitch)
            bass = grp_sl[0]
            later = [s2 for s2 in slots if sl < s2 < sl + bass.dur]
            if later and (bass.dur >= divisions or bass.tie_start):
                later_pitches = [x.pitch for s2 in later for x in by_s[s2]]
                if bass.pitch <= min(later_pitches):
                    anchor_segs.append(bass)
                    anchor_is_lower = True
                    v2_busy_until = sl + bass.dur
    else:
        for sl in slots:
            grp_sl = sorted(by_s[sl], key=lambda x: x.pitch)
            top_p = grp_sl[-1].pitch
            for seg in grp_sl:
                later = [s2 for s2 in slots if sl < s2 < sl + seg.dur]
                if not later:
                    continue
                lp = [x.pitch for s2 in later for x in by_s[s2]]
                if seg.tie_start:
                    # P1-1: promote cross-bar held notes to second voice so they are not truncated
                    anchor_segs.append(seg)
                    anchor_is_lower = seg.pitch < (sum(lp) / len(lp))
                elif seg.dur >= anchor_min_dur:
                    if seg.pitch < top_p and seg.pitch <= min(lp):
                        # Sustained inner RH voice beneath moving melody
                        anchor_segs.append(seg)
                        anchor_is_lower = True
                    elif len(later) >= 2 and seg.pitch < min(lp):
                        anchor_segs.append(seg)
                        anchor_is_lower = True
                    elif len(later) >= 2 and seg.pitch > max(lp):
                        anchor_segs.append(seg)
                        anchor_is_lower = False

    if anchor_segs:
        a_ids = {id(s) for s in anchor_segs}
        v_a = [s for s in segs if id(s) in a_ids]
        v_m = [s for s in segs if id(s) not in a_ids]
        if v_a and v_m:
            def pack(vsegs: list[BarSegment]) -> list[ChordEvent]:
                vb: dict[int, list[BarSegment]] = {}
                for x in vsegs:
                    vb.setdefault(x.slot, []).append(x)
                vslots = sorted(vb)
                out = []
                for idx, sl in enumerate(vslots):
                    g = sorted(vb[sl], key=lambda x: x.pitch)
                    nxt = vslots[idx + 1] if idx + 1 < len(vslots) else bar_len
                    d = (bar_len - sl) if (nxt == bar_len and any(x.tie_start for x in g)) else min(max(x.dur for x in g), nxt - sl)
                    out.append(ChordEvent(sl, max(1, d), g))
                return out
            eva, evm = pack(v_a), pack(v_m)
            bridge_gaps(
                evm, bar_global_start, bar_len, slot_rms, divisions,
                enable_gap_bridging=enable_gap_bridging, bridge_rms_db=bridge_rms_db,
                pedal_covered_slots=pedal_covered_slots,
            )
            bridge_gaps(
                eva, bar_global_start, bar_len, slot_rms, divisions,
                enable_gap_bridging=enable_gap_bridging, bridge_rms_db=bridge_rms_db,
                pedal_covered_slots=pedal_covered_slots,
            )
            return (evm, eva) if anchor_is_lower else (eva, evm)

    v1 = []
    for i, sl in enumerate(slots):
        grp = sorted(by_s[sl], key=lambda x: x.pitch)
        nxt = slots[i + 1] if i + 1 < len(slots) else bar_len
        d = (bar_len - sl) if (nxt == bar_len and any(x.tie_start for x in grp)) else min(max(x.dur for x in grp), nxt - sl)
        v1.append(ChordEvent(sl, max(1, d), grp))
    bridge_gaps(
        v1, bar_global_start, bar_len, slot_rms, divisions,
        enable_gap_bridging=enable_gap_bridging, bridge_rms_db=bridge_rms_db,
        pedal_covered_slots=pedal_covered_slots,
    )
    return v1, None


def reconcile_cross_bar_ties(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    start_bar: int,
    max_bar: int,
    bar_slots: int,
    pickup_start: int,
) -> None:
    """Guarantee zero orphaned cross-bar tie_start/tie_stop pairs after per-bar simplification."""
    for staff in (1, 2):
        prev_outgoing: set[int] = set()
        for b in range(start_bar, max_bar + 1):
            bar_len = (bar_slots - pickup_start) if b == 0 else bar_slots
            v1, v2 = bar_voices.get((b, staff), ([], None))
            all_evs = list(v1) + (list(v2) if v2 else [])

            # 1. Prune any orphan tie_stop segment not backed by an actual outgoing tie_start from bar b-1
            #    (Never strip tie_stop=False, which would fabricate a phantom re-struck note!)
            matched_incoming: set[int] = set()

            def _prune_orphan_stops(ev_list: list[ChordEvent]) -> list[ChordEvent]:
                cleaned: list[ChordEvent] = []
                for ev in ev_list:
                    kept_segs: list[BarSegment] = []
                    for seg in ev.segs:
                        if seg.tie_stop:
                            if ev.slot == 0 and seg.pitch in prev_outgoing:
                                matched_incoming.add(seg.pitch)
                                kept_segs.append(seg)
                            # else: drop orphan continuation tail rather than turning it into a new attack
                        else:
                            kept_segs.append(seg)
                    if kept_segs:
                        ev.segs = kept_segs
                        cleaned.append(ev)
                return cleaned

            v1 = _prune_orphan_stops(list(v1))
            v2 = _prune_orphan_stops(list(v2)) if v2 else None
            if v2 is not None and not v2:
                v2 = None
            bar_voices[(b, staff)] = (v1, v2)
            all_evs = list(v1) + (list(v2) if v2 else [])

            # 2. If bar b-1 emitted a tie_start whose pitch vanished in bar b, clear it retroactively
            unmatched_prev = prev_outgoing - matched_incoming
            if unmatched_prev and b > start_bar:
                pv1, pv2 = bar_voices.get((b - 1, staff), ([], None))
                for pev in list(pv1) + (list(pv2) if pv2 else []):
                    for pseg in pev.segs:
                        if pseg.pitch in unmatched_prev and pseg.tie_start:
                            pseg.tie_start = False

            # 3. Record pitches that genuinely reach bar_len with tie_start=True
            cur_outgoing: set[int] = set()
            for ev in all_evs:
                reaches_end = (ev.slot + ev.dur == bar_len)
                for seg in ev.segs:
                    if seg.tie_start and not reaches_end:
                        seg.tie_start = False
                    elif seg.tie_start and reaches_end:
                        cur_outgoing.add(seg.pitch)
            prev_outgoing = cur_outgoing

        # 4. Final bar cannot have outgoing tie_start
        if prev_outgoing:
            lv1, lv2 = bar_voices.get((max_bar, staff), ([], None))
            for lev in list(lv1) + (list(lv2) if lv2 else []):
                for lseg in lev.segs:
                    if lseg.tie_start:
                        lseg.tie_start = False


def split_duration(
    slot: int,
    dur: int,
    is_rest: bool,
    divisions: int,
    beat_slots: int,
) -> list[tuple[int, int, str, bool, tuple[int, int] | None]]:
    """Split arbitrary slot duration into MusicXML-valid rhythmic atoms aligned to beat boundaries."""
    if divisions == 2:
        table = [
            (8, "whole", False, None, lambda c: c == 0),
            (6, "half", True, None, lambda c: (not is_rest or beat_slots == 3) and c == 0),
            (4, "half", False, None, lambda c: c % 2 == 0 and beat_slots != 3),
            (3, "quarter", True, None, lambda c: (c % beat_slots == 0) if (not is_rest or beat_slots == 3) else False),
            (2, "quarter", False, None, lambda c: (c % 2 == 0) or (not is_rest and beat_slots == 3 and (c % 3) in (0, 1))),
            (1, "eighth", False, None, lambda c: True),
        ]
    elif divisions == 4:
        table = [
            (16, "whole", False, None, lambda c: c == 0),
            (12, "half", True, None, lambda c: (not is_rest or beat_slots == 6) and c == 0),
            (8, "half", False, None, lambda c: c % 4 == 0 and beat_slots != 6),
            (6, "quarter", True, None, lambda c: (c % 2 == 0) if not is_rest else (beat_slots == 6 and c % 6 == 0)),
            (4, "quarter", False, None, lambda c: (c % 4 == 0) or (not is_rest and beat_slots == 6 and (c % 6) in (0, 2))),
            (3, "eighth", True, None, lambda c: (not is_rest) and c % 2 == 0),
            (2, "eighth", False, None, lambda c: c % 2 == 0),
            (1, "16th", False, None, lambda c: True),
        ]
    else:  # divisions == 3 (eighth-note triplets per quarter beat)
        table = [
            (12, "whole", False, None, lambda c: c == 0),
            (9, "half", True, None, lambda c: (not is_rest) and c == 0),
            (6, "half", False, None, lambda c: c % 3 == 0),
            (3, "quarter", False, None, lambda c: c % 3 == 0),
            (2, "quarter", False, (3, 2), lambda c: (not is_rest) and c % 3 == 0),
            (1, "eighth", False, (3, 2), lambda c: True),
        ]

    out: list[tuple[int, int, str, bool, tuple[int, int] | None]] = []
    c, rem = slot, dur
    while rem > 0:
        max_step = (beat_slots - (c % beat_slots)) if (c % beat_slots != 0) else rem
        limit = min(rem, max_step)
        for step, tp, dot, tup, ok in table:
            if step <= limit and ok(c):
                out.append((c, step, tp, dot, tup))
                c += step
                rem -= step
                break
    return out


def build_voice_atoms(
    events: list[ChordEvent],
    bar_len: int,
    other: list[ChordEvent] | None,
    divisions: int,
    beat_slots: int,
    beam_group_slots: int,
    hide_all_rests: bool = False,
) -> list[RenderedAtom]:
    if not events:
        return []
    covered = {s for oe in (other or []) for s in range(oe.slot, oe.slot + oe.dur)}
    atoms: list[RenderedAtom] = []
    cur = 0
    for ev in events:
        if ev.slot > cur:
            for ps, pd, pt, pdot, ptup in split_duration(cur, ev.slot - cur, True, divisions, beat_slots):
                hide = hide_all_rests or (other is not None and all(s in covered for s in range(ps, ps + pd)))
                atoms.append(RenderedAtom(ps, pd, pt, pdot, True, not hide, [], tuplet=ptup))
        pieces = split_duration(ev.slot, ev.dur, False, divisions, beat_slots)
        for idx, (ps, pd, pt, pdot, ptup) in enumerate(pieces):
            is_f, is_l = (idx == 0), (idx == len(pieces) - 1)
            ev_span = (max(s.pitch for s in ev.segs) - min(s.pitch for s in ev.segs)) if len(ev.segs) >= 2 else 0
            plist = []
            for seg in ev.segs:
                t_stop = seg.tie_stop if is_f else True
                t_start = True if not is_l else (seg.tie_start if ev.slot + ev.dur == bar_len else False)
                plist.append((seg.pitch, t_stop, t_start, (seg.arpeggiate or ev_span > 12) and is_f))
            atoms.append(RenderedAtom(ps, pd, pt, pdot, False, True, plist, tuplet=ptup))
        cur = ev.slot + ev.dur
    if cur < bar_len:
        for ps, pd, pt, pdot, ptup in split_duration(cur, bar_len - cur, True, divisions, beat_slots):
            hide = hide_all_rests or (other is not None and all(s in covered for s in range(ps, ps + pd)))
            atoms.append(RenderedAtom(ps, pd, pt, pdot, True, not hide, [], tuplet=ptup))

    beamable = {"eighth", "16th"}
    run: list[RenderedAtom] = []

    def flush_run() -> None:
        if len(run) >= 2:
            for i, at in enumerate(run):
                at.beam1 = "begin" if i == 0 else ("end" if i == len(run) - 1 else "continue")
                if at.type_str == "16th":
                    prev_16 = i > 0 and run[i - 1].type_str == "16th"
                    next_16 = i + 1 < len(run) and run[i + 1].type_str == "16th"
                    if prev_16 and next_16:
                        at.beam2 = "continue"
                    elif next_16:
                        at.beam2 = "begin"
                    elif prev_16:
                        at.beam2 = "end"
                    else:
                        at.beam2 = "forward hook" if i == 0 else "backward hook"
        run.clear()

    prev_grp = -1
    for at in atoms:
        grp = at.slot // beam_group_slots
        if (not at.is_rest) and (at.type_str in beamable) and (not run or (grp == prev_grp and at.slot == run[-1].slot + run[-1].dur)):
            run.append(at)
            prev_grp = grp
        else:
            flush_run()
            if (not at.is_rest) and (at.type_str in beamable):
                run.append(at)
                prev_grp = grp
            else:
                prev_grp = -1
    flush_run()
    return atoms


def derive_dynamics_from_csv(csv_path: Path | None, max_bar: int) -> dict[int, list[tuple[str, str]]]:
    """Build sparse phrase dynamics (pp..f) at 4-bar boundaries from bar_lh_rh_envelope.csv."""
    out: dict[int, list[tuple[str, str]]] = {}
    if not csv_path or not csv_path.is_file():
        return out
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    if not rows:
        return out
    prev = None
    for i in range(0, len(rows), 4):
        ch = rows[i : i + 4]
        b = int(ch[0]["bar"])
        votes = Counter(r["suggested_dynamic"] for r in ch)
        dyn = votes.most_common(1)[0][0]
        if dyn != prev and b <= max_bar:
            out.setdefault(b, []).append(("dyn", dyn))
            prev = dyn
    return out


def find_musescore(explicit: str | None) -> str | None:
    if explicit and Path(explicit).is_file():
        return explicit
    plugin_root = Path(__file__).resolve().parents[3]
    cfg_path = plugin_root / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_ms = cfg.get("musescore_exe")
        if cfg_ms and Path(cfg_ms).is_file():
            return str(Path(cfg_ms))
    env_p = os.environ.get("MUSCRIPTOR_MUSESCORE")
    if env_p and Path(env_p).is_file():
        return env_p
    for name in ("mscore", "musescore", "MuseScore4", "musescore4"):
        h = shutil.which(name)
        if h:
            return h
    for p in (
        Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"),
        Path(r"C:\Program Files (x86)\MuseScore 4\bin\MuseScore4.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "MuseScore 4" / "bin" / "MuseScore4.exe",
        Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore"),
    ):
        if p.is_file():
            return str(p)
    return None




def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Stage 3 generalized pedagogical piano score engraver")
    ap.add_argument("--midi", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--title", default="Piano Piece")
    ap.add_argument("--subtitle", default="Piano Solo (Study Edition)")
    ap.add_argument("--composer", default=None, help="Optional composer/artist name for MusicXML metadata")
    ap.add_argument("--tempo-text", default=None, help="Optional tempo expression text override (auto-derived from BPM/profile if omitted)")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--beats-per-bar", type=int, required=True)
    ap.add_argument("--beat-type", type=int, default=4, choices=(4, 8), help="Time signature denominator (4 or 8)")
    ap.add_argument("--grid", type=int, default=DIVISIONS, choices=(2, 3, 4), help="Subdivisions per quarter note (2=8th, 3=triplet-8th, 4=16th)")
    ap.add_argument("--first-downbeat", type=float, required=True)
    ap.add_argument("--stage1-cal", default=None, help="Optional Stage 1 stage1_calibration.json for rubato tempo-map alignment")
    ap.add_argument("--key-fifths", type=int, default=0)
    ap.add_argument("--dynamics-csv", default=None)
    ap.add_argument("--style-profile", default=None, help="Optional v3.0 style profile JSON or ID")
    ap.add_argument("--bar-overrides", default=None, help="Optional project_manifest.json or bar_overrides JSON for local per-bar fixes")
    ap.add_argument("--pedal-spans", default=None, help="Optional BarMap-aligned pedal_spans.json from Stage 1")
    ap.add_argument("--musescore", default=None)
    ap.add_argument("--out-xml", required=True)
    ap.add_argument("--out-pdf", default=None)
    args = ap.parse_args()

    divisions, bar_slots, beat_slots, beam_group_slots = compute_grid_metrics(args.beats_per_bar, args.beat_type, args.grid)
    cal_has_pickup = None
    cal_obj: dict = {}
    if args.stage1_cal and Path(args.stage1_cal).is_file():
        cal_obj = json.loads(Path(args.stage1_cal).read_text(encoding="utf-8"))
        hp = (cal_obj.get("calibration") or {}).get("has_pickup")
        if hp is not None:
            cal_has_pickup = bool(hp)
    notes, pickup_start = load_midi_notes(Path(args.midi), divisions, bar_slots, has_pickup=cal_has_pickup)
    if not notes:
        raise ValueError(f"No playable notes found in MIDI: {args.midi}")
    bar1_slot = bar_slots if pickup_start > 0 else 0
    total_slots = max(n.start_slot + n.dur for n in notes) + bar_slots
    tmap = load_tempo_map(args.stage1_cal, args.bpm, args.beats_per_bar, args.beat_type, args.first_downbeat)
    slot_rms = load_slot_rms_db(Path(args.audio), args.bpm, args.beat_type, divisions, args.first_downbeat, bar1_slot, total_slots, tempo_map=tmap)
    profile = load_style_profile(args.style_profile) if args.style_profile else None
    eng_cfg = (profile or {}).get("engraving", {})
    split_hands(
        notes,
        split_center=float(eng_cfg.get("split_center", 63.5)),
        lh_max_pitch=int(eng_cfg.get("lh_max_pitch", 65)),
        rh_min_pitch=int(eng_cfg.get("rh_min_pitch", 58)),
        max_hand_span=int(eng_cfg.get("max_hand_span", 12)),
    )
    enable_gap_bridging = bool(eng_cfg.get("enable_gap_bridging", True))
    bridge_rms_db = float(eng_cfg.get("bridge_rms_db", -38.0))
    anchor_min_dur_beats = float(eng_cfg.get("anchor_min_dur_beats", 1.5))
    bar_overrides = load_bar_overrides(args.bar_overrides)
    if bar_overrides:
        ov_stats = apply_bar_overrides_to_notes(notes, bar_slots, pickup_start, bar_overrides)
        if ov_stats["dropped"] or ov_stats["rehanded"]:
            print(f"Stage 3 applied bar_overrides: dropped={ov_stats['dropped']}, rehanded={ov_stats['rehanded']}")
    pedal_style = str(((profile or {}).get("dynamics") or {}).get("pedal_style", "legato_harmonic"))
    default_sustain_cap = 0.0 if pedal_style == "dry_articulated" else (2.0 if pedal_style == "rhythmic_half_pedal" else 4.0)
    max_pedal_sustain_beats = float(eng_cfg.get("max_pedal_sustain_beats", default_sustain_cap))
    pedal_spans_slots = load_pedal_spans_slots(
        Path(args.midi),
        divisions=divisions,
        bar1_slot=bar1_slot,
        pedal_spans_json=Path(args.pedal_spans) if args.pedal_spans else None,
        stage1_cal=cal_obj,
    )
    n_ext = compute_notated_sustain_durations(
        notes,
        pedal_spans_slots=pedal_spans_slots,
        divisions=divisions,
        bar_slots=bar_slots,
        bar1_slot=bar1_slot,
        max_sustain_beats=max_pedal_sustain_beats,
    )
    if n_ext:
        print(f"Stage 3 sustain notation: extended {n_ext} bass/inner notes (cap={max_pedal_sustain_beats:.1f} beats, spans={len(pedal_spans_slots)})")
    bars_map, max_bar = slice_into_bars(notes, pickup_start, bar_slots)

    pc_table = FLAT_PC_SPELLING if args.key_fifths <= 0 else SHARP_PC_SPELLING
    k_alter = key_sig_alter(args.key_fifths)
    dyns = derive_dynamics_from_csv(Path(args.dynamics_csv) if args.dynamics_csv else None, max_bar)

    root = ET.Element("score-partwise", version="4.0")
    work_el = ET.SubElement(root, "work")
    ET.SubElement(work_el, "work-title").text = args.title
    ET.SubElement(root, "movement-title").text = args.title
    ident = ET.SubElement(root, "identification")
    if args.composer and args.composer.strip():
        ET.SubElement(ident, "creator", type="composer").text = args.composer.strip()
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "Piano Score Studio Engraver v2"
    for el_name in ("accidental", "beam", "stem"):
        ET.SubElement(enc, "supports", element=el_name, type="yes")
    for attr_name in ("new-page", "new-system"):
        ET.SubElement(enc, "supports", element="print", attribute=attr_name, type="yes", value="yes")

    defaults = ET.SubElement(root, "defaults")
    sc = ET.SubElement(defaults, "scaling")
    ET.SubElement(sc, "millimeters").text = "7"
    ET.SubElement(sc, "tenths").text = "40"
    pl = ET.SubElement(defaults, "page-layout")
    ET.SubElement(pl, "page-height").text = "1697.14"
    ET.SubElement(pl, "page-width").text = "1200"
    for mtype in ("even", "odd"):
        pm = ET.SubElement(pl, "page-margins", type=mtype)
        for tag, val in (("left-margin", "80"), ("right-margin", "80"), ("top-margin", "75"), ("bottom-margin", "75")):
            ET.SubElement(pm, tag).text = val
    ET.SubElement(ET.SubElement(defaults, "system-layout"), "system-distance").text = "112"
    ET.SubElement(ET.SubElement(defaults, "staff-layout"), "staff-distance").text = "82"

    cr1 = ET.SubElement(root, "credit", page="1")
    ET.SubElement(cr1, "credit-type").text = "title"
    ET.SubElement(cr1, "credit-words", {"default-x": "600", "default-y": "1615", "justify": "center", "valign": "top", "font-size": "24", "font-weight": "bold"}).text = args.title
    cr2 = ET.SubElement(root, "credit", page="1")
    ET.SubElement(cr2, "credit-type").text = "subtitle"
    ET.SubElement(cr2, "credit-words", {"default-x": "600", "default-y": "1565", "justify": "center", "valign": "top", "font-size": "13", "font-style": "italic"}).text = args.subtitle
    if args.composer and args.composer.strip():
        cr3 = ET.SubElement(root, "credit", page="1")
        ET.SubElement(cr3, "credit-type").text = "composer"
        ET.SubElement(cr3, "credit-words", {"default-x": "1120", "default-y": "1525", "justify": "right", "valign": "top", "font-size": "11"}).text = args.composer.strip()

    plist = ET.SubElement(root, "part-list")
    sp = ET.SubElement(plist, "score-part", id="P1")
    ET.SubElement(sp, "part-name", {"print-object": "no"}).text = "Piano"
    ET.SubElement(ET.SubElement(sp, "score-instrument", id="P1-I1"), "instrument-name").text = "Piano"

    part = ET.SubElement(root, "part", id="P1")
    start_bar = 0 if pickup_start > 0 else 1
    sys_count = 0
    bar_pedal_events, pedal_stats = plan_bar_pedal_directions(
        pedal_spans_slots=pedal_spans_slots,
        start_bar=start_bar,
        max_bar=max_bar,
        bar_slots=bar_slots,
        bar1_slot=bar1_slot,
        pickup_start=pickup_start,
        beat_slots=beat_slots,
        pedal_style=pedal_style,
    )
    if pedal_stats["pedal_event_count"] > 0:
        print(
            f"Stage 3 pedal notation: {pedal_stats['pedal_event_count']} <pedal> marks "
            f"(CC64 coverage={pedal_stats['cc64_coverage_ratio'] * 100:.1f}%)"
        )

    def _bar_pedal_slots(b_global: int, b_len: int) -> set[int]:
        if max_pedal_sustain_beats <= 0.0 or not pedal_spans_slots:
            return set()
        covered: set[int] = set()
        b_end = b_global + b_len
        for p_st, p_en in pedal_spans_slots:
            lo = max(b_global, p_st)
            hi = min(b_end, p_en)
            if hi > lo:
                covered.update(range(lo - b_global, hi - b_global))
        return covered

    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]] = {}
    for b in range(start_bar, max_bar + 1):
        bar_len_pre = (bar_slots - pickup_start) if b == 0 else bar_slots
        b_global_pre = pickup_start if b == 0 else (bar1_slot + (b - 1) * bar_slots)
        bar_ov = bar_overrides.get(b, {})
        bar_bridge = bool(bar_ov.get("enable_gap_bridging", enable_gap_bridging))
        b_ped_slots = _bar_pedal_slots(b_global_pre, bar_len_pre)
        bar_voices[(b, 1)] = simplify_bar_hand(
            bars_map.get((b, 1), []), b, b_global_pre, bar_len_pre, slot_rms, divisions,
            enable_gap_bridging=bar_bridge, bridge_rms_db=bridge_rms_db,
            anchor_min_dur_beats=anchor_min_dur_beats, hand=1, pedal_covered_slots=b_ped_slots,
        )
        bar_voices[(b, 2)] = simplify_bar_hand(
            bars_map.get((b, 2), []), b, b_global_pre, bar_len_pre, slot_rms, divisions,
            enable_gap_bridging=bar_bridge, bridge_rms_db=bridge_rms_db,
            anchor_min_dur_beats=anchor_min_dur_beats, hand=2, pedal_covered_slots=b_ped_slots,
        )
    reconcile_cross_bar_ties(bar_voices, start_bar, max_bar, bar_slots, pickup_start)
    min_hold_beats = float(eng_cfg.get("min_clef_hold_beats", int(eng_cfg.get("min_clef_hold_bars", 2)) * args.beats_per_bar))
    rh_clef_map = plan_staff_clefs(
        bar_voices, staff=1, start_bar=start_bar, max_bar=max_bar, pc_table=pc_table,
        bar_slots=bar_slots, beat_slots=beat_slots, default_clef="G", min_hold_beats=min_hold_beats,
    )
    lh_clef_map = plan_staff_clefs(
        bar_voices, staff=2, start_bar=start_bar, max_bar=max_bar, pc_table=pc_table,
        bar_slots=bar_slots, beat_slots=beat_slots, default_clef="F", min_hold_beats=min_hold_beats,
    )

    def _clef_at(cmap: dict[tuple[int, int], str], bar_n: int, sl: int, fallback: str) -> str:
        bs = (sl // max(1, beat_slots)) * max(1, beat_slots)
        if (bar_n, bs) in cmap:
            return cmap[(bar_n, bs)]
        cands = [s for (bb, s) in cmap if bb == bar_n and s <= sl]
        return cmap[(bar_n, max(cands))] if cands else cmap.get((bar_n, 0), fallback)

    # Pre-build all voice atoms across bars so cross-staff & cross-bar 8va/8vb can be planned globally
    bar_atoms_cache: dict[tuple[int, int], tuple[list[RenderedAtom], list[RenderedAtom]]] = {}
    bar_display_staff: dict[tuple[int, int, int], int] = {}
    staff1_tl: list[tuple[int, int, int, list[int], str, bool]] = []
    staff2_tl: list[tuple[int, int, int, list[int], str, bool]] = []

    for b in range(start_bar, max_bar + 1):
        bar_len_b = (bar_slots - pickup_start) if b == 0 else bar_slots
        for st_native, v1_id, v2_id in ((1, 1, 2), (2, 5, 6)):
            v1_evs, v2_evs = bar_voices[(b, st_native)]
            v1_at = build_voice_atoms(v1_evs, bar_len_b, v2_evs, divisions, beat_slots, beam_group_slots) if v1_evs else []
            v2_at = build_voice_atoms(v2_evs, bar_len_b, v1_evs, divisions, beat_slots, beam_group_slots, hide_all_rests=True) if v2_evs else []
            bar_atoms_cache[(b, st_native)] = (v1_at, v2_at)

            # Check if V2 in this bar has low notes that would conflict with an active 8va on V1
            has_v2_conflict = bool(v2_at)
            for v_id, atoms_list in ((v1_id, v1_at), (v2_id, v2_at)):
                disp_list = plan_grouped_cross_staff(
                    atoms_list, st_native, b, rh_clef_map, lh_clef_map, beat_slots, beam_group_slots, pc_table
                )
                for a_idx, at in enumerate(atoms_list):
                    disp_st = disp_list[a_idx]
                    bar_display_staff[(b, v_id, a_idx)] = disp_st
                    if at.is_rest or not at.pitches:
                        continue
                    ps = [p[0] for p in at.pitches]
                    c_rh = _clef_at(rh_clef_map, b, at.slot, "G")
                    c_lh = _clef_at(lh_clef_map, b, at.slot, "F")
                    disp_clef = c_rh if disp_st == 1 else c_lh
                    if disp_st == 1:
                        staff1_tl.append((b, v_id, a_idx, ps, disp_clef, has_v2_conflict))
                    else:
                        staff2_tl.append((b, v_id, a_idx, ps, disp_clef, has_v2_conflict))

    s1_oct_starts, s1_oct_stops = plan_score_octave_shifts(staff1_tl, pc_table)
    s2_oct_starts, s2_oct_stops = plan_score_octave_shifts(staff2_tl, pc_table)
    oct_starts_all = {**s1_oct_starts, **s2_oct_starts}
    oct_stops_all = {**s1_oct_stops, **s2_oct_stops}
    prev_rh_clef = "G"
    prev_lh_clef = "F"

    for b in range(start_bar, max_bar + 1):
        bar_len = (bar_slots - pickup_start) if b == 0 else bar_slots
        m_el = ET.SubElement(part, "measure", number=str(b))
        if b == 0:
            m_el.set("implicit", "yes")

        # 4-bar systems; 4 systems on Page 1, 5 systems on subsequent pages
        if b == start_bar:
            pr = ET.SubElement(m_el, "print")
            ET.SubElement(ET.SubElement(pr, "system-layout"), "top-system-distance").text = "165"
            ET.SubElement(ET.SubElement(pr, "staff-layout", number="2"), "staff-distance").text = "82"
        elif (b - 1) % 4 == 0 and b > 1 and (max_bar - b >= 2):
            sys_count += 1
            pr = ET.SubElement(m_el, "print")
            if sys_count in (4,) or (sys_count > 4 and (sys_count - 4) % 5 == 0):
                pr.set("new-page", "yes")
            else:
                pr.set("new-system", "yes")

        if b == start_bar:
            attr = ET.SubElement(m_el, "attributes")
            ET.SubElement(attr, "divisions").text = str(divisions)
            ET.SubElement(ET.SubElement(attr, "key"), "fifths").text = str(args.key_fifths)
            tm = ET.SubElement(attr, "time")
            ET.SubElement(tm, "beats").text = str(args.beats_per_bar)
            ET.SubElement(tm, "beat-type").text = str(args.beat_type)
            ET.SubElement(attr, "staves").text = "2"
            init_rh_clef = rh_clef_map.get((b, 0), "G")
            c1 = ET.SubElement(attr, "clef", number="1")
            ET.SubElement(c1, "sign").text = init_rh_clef; ET.SubElement(c1, "line").text = ("2" if init_rh_clef == "G" else "4")
            prev_rh_clef = init_rh_clef
            init_lh_clef = lh_clef_map.get((b, 0), "F")
            c2 = ET.SubElement(attr, "clef", number="2")
            ET.SubElement(c2, "sign").text = init_lh_clef; ET.SubElement(c2, "line").text = ("2" if init_lh_clef == "G" else "4")
            prev_lh_clef = init_lh_clef

            d_top = ET.SubElement(m_el, "direction", placement="above", system="only-top")
            tempo_label = select_tempo_expression(args.bpm, profile=profile, explicit_text=args.tempo_text)
            ET.SubElement(ET.SubElement(d_top, "direction-type"), "words", {"font-weight": "bold", "font-size": "11", "relative-y": "24"}).text = tempo_label
            met = ET.SubElement(ET.SubElement(d_top, "direction-type"), "metronome", {"parentheses": "no", "relative-y": "24", "default-x": "12"})
            ET.SubElement(met, "beat-unit").text = "eighth" if args.beat_type == 8 else "quarter"
            ET.SubElement(met, "per-minute").text = str(int(round(args.bpm)))
            ET.SubElement(d_top, "staff").text = "1"
            quarter_bpm = args.bpm * (4.0 / args.beat_type)
            ET.SubElement(d_top, "sound", tempo=str(round(quarter_bpm, 2)))

        if b == 1 and pedal_style != "dry_articulated" and not bar_pedal_events:
            dp = ET.SubElement(m_el, "direction", placement="below")
            ET.SubElement(ET.SubElement(dp, "direction-type"), "words", {"font-style": "italic", "font-size": "10", "relative-y": "-14"}).text = "con pedale"
            ET.SubElement(dp, "staff").text = "2"

        cur_rh_clef = rh_clef_map.get((b, 0), prev_rh_clef)
        cur_lh_clef = lh_clef_map.get((b, 0), prev_lh_clef)
        if b != start_bar and (cur_rh_clef != prev_rh_clef or cur_lh_clef != prev_lh_clef):
            attr_c = ET.SubElement(m_el, "attributes")
            if cur_rh_clef != prev_rh_clef:
                c1_chg = ET.SubElement(attr_c, "clef", number="1")
                ET.SubElement(c1_chg, "sign").text = cur_rh_clef
                ET.SubElement(c1_chg, "line").text = "2" if cur_rh_clef == "G" else "4"
                prev_rh_clef = cur_rh_clef
            if cur_lh_clef != prev_lh_clef:
                c2_chg = ET.SubElement(attr_c, "clef", number="2")
                ET.SubElement(c2_chg, "sign").text = cur_lh_clef
                ET.SubElement(c2_chg, "line").text = "2" if cur_lh_clef == "G" else "4"
                prev_lh_clef = cur_lh_clef

        for _, val in dyns.get(b, []):
            dd = ET.SubElement(m_el, "direction", placement="below")
            ET.SubElement(ET.SubElement(ET.SubElement(dd, "direction-type"), "dynamics", {"relative-y": "-18"}), val)
            ET.SubElement(dd, "staff").text = "1"

        rh_v1, rh_v2 = bar_voices[(b, 1)]
        lh_v1, lh_v2 = bar_voices[(b, 2)]

        def emit_staff(v1: list[ChordEvent], v2: list[ChordEvent] | None, staff: int, v_id1: int, v_id2: int) -> None:
            acc_state: dict[tuple[str, int], int] = {}
            if not v1 and not v2:
                if b == 0:
                    for _, pd, pt, pdot, ptup in split_duration(0, bar_len, True, divisions, beat_slots):
                        n = ET.SubElement(m_el, "note")
                        ET.SubElement(n, "rest")
                        ET.SubElement(n, "duration").text = str(pd)
                        ET.SubElement(n, "voice").text = str(v_id1)
                        ET.SubElement(n, "type").text = pt
                        if pdot:
                            ET.SubElement(n, "dot")
                        if ptup:
                            tmod = ET.SubElement(n, "time-modification")
                            ET.SubElement(tmod, "actual-notes").text = str(ptup[0])
                            ET.SubElement(tmod, "normal-notes").text = str(ptup[1])
                        ET.SubElement(n, "staff").text = str(staff)
                else:
                    n = ET.SubElement(m_el, "note")
                    ET.SubElement(n, "rest", measure="yes")
                    ET.SubElement(n, "duration").text = str(bar_len)
                    ET.SubElement(n, "voice").text = str(v_id1)
                    ET.SubElement(n, "staff").text = str(staff)
                return

            def write_atoms(
                atoms: list[RenderedAtom],
                voice: int,
                stem: str | None,
            ) -> None:
                nonlocal prev_rh_clef, prev_lh_clef
                for at_idx, at in enumerate(atoms):
                    # Mid-bar beat-level clef change when planned on this staff's primary voice
                    if voice in (1, 5):
                        target_c = _clef_at(rh_clef_map if staff == 1 else lh_clef_map, b, at.slot, prev_rh_clef if staff == 1 else prev_lh_clef)
                        cur_c = prev_rh_clef if staff == 1 else prev_lh_clef
                        if target_c != cur_c:
                            attr_mb = ET.SubElement(m_el, "attributes")
                            c_mb = ET.SubElement(attr_mb, "clef", number=str(staff))
                            ET.SubElement(c_mb, "sign").text = target_c
                            ET.SubElement(c_mb, "line").text = "2" if target_c == "G" else "4"
                            if staff == 1:
                                prev_rh_clef = target_c
                            else:
                                prev_lh_clef = target_c
                    disp_st = bar_display_staff.get((b, voice, at_idx), staff)
                    akey = (b, voice, at_idx)
                    if akey in oct_starts_all:
                        otype = oct_starts_all[akey]
                        odir = ET.SubElement(m_el, "direction", placement=("above" if otype == "down" else "below"))
                        ET.SubElement(ET.SubElement(odir, "direction-type"), "octave-shift", type=otype, size="8")
                        ET.SubElement(odir, "staff").text = str(disp_st)
                    if at.is_rest:
                        n = ET.SubElement(m_el, "note")
                        if not at.print_object:
                            n.set("print-object", "no")
                        ET.SubElement(n, "rest")
                        ET.SubElement(n, "duration").text = str(at.dur)
                        ET.SubElement(n, "voice").text = str(voice)
                        ET.SubElement(n, "type").text = at.type_str
                        if at.dotted:
                            ET.SubElement(n, "dot")
                        if at.tuplet:
                            tmod = ET.SubElement(n, "time-modification")
                            ET.SubElement(tmod, "actual-notes").text = str(at.tuplet[0])
                            ET.SubElement(tmod, "normal-notes").text = str(at.tuplet[1])
                        ET.SubElement(n, "staff").text = str(staff)
                    else:
                        for idx, (midi, ts, te, arp) in enumerate(at.pitches):
                            n = ET.SubElement(m_el, "note")
                            if idx > 0:
                                ET.SubElement(n, "chord")
                            step, alter = pc_table[midi % 12]
                            octv = (midi // 12) - 1
                            pe = ET.SubElement(n, "pitch")
                            ET.SubElement(pe, "step").text = step
                            if alter != 0:
                                ET.SubElement(pe, "alter").text = str(alter)
                            ET.SubElement(pe, "octave").text = str(octv)
                            ET.SubElement(n, "duration").text = str(at.dur)
                            if ts:
                                ET.SubElement(n, "tie", type="stop")
                            if te:
                                ET.SubElement(n, "tie", type="start")
                            ET.SubElement(n, "voice").text = str(voice)
                            ET.SubElement(n, "type").text = at.type_str
                            if at.dotted:
                                ET.SubElement(n, "dot")
                            cur_st = acc_state.get((step, octv), k_alter.get(step, 0))
                            if not ts and alter != cur_st:
                                ET.SubElement(n, "accidental").text = {-1: "flat", 0: "natural", 1: "sharp"}[alter]
                                acc_state[(step, octv)] = alter
                            elif not ts:
                                acc_state[(step, octv)] = alter
                            if at.tuplet:
                                tmod = ET.SubElement(n, "time-modification")
                                ET.SubElement(tmod, "actual-notes").text = str(at.tuplet[0])
                                ET.SubElement(tmod, "normal-notes").text = str(at.tuplet[1])
                            if stem:
                                ET.SubElement(n, "stem").text = stem
                            ET.SubElement(n, "staff").text = str(disp_st)
                            if idx == 0 and at.beam1:
                                ET.SubElement(n, "beam", number="1").text = at.beam1
                            if idx == 0 and at.beam2:
                                ET.SubElement(n, "beam", number="2").text = at.beam2
                            tup_start = bool(at.tuplet and idx == 0 and (at.slot % beat_slots == 0))
                            tup_stop = bool(at.tuplet and idx == 0 and ((at.slot + at.dur) % beat_slots == 0))
                            if ts or te or arp or tup_start or tup_stop:
                                nts = ET.SubElement(n, "notations")
                                if ts:
                                    ET.SubElement(nts, "tied", type="stop")
                                if te:
                                    ET.SubElement(nts, "tied", type="start")
                                if arp:
                                    ET.SubElement(nts, "arpeggiate")
                                if tup_start:
                                    ET.SubElement(nts, "tuplet", type="start")
                                if tup_stop:
                                    ET.SubElement(nts, "tuplet", type="stop")
                    if akey in oct_stops_all:
                        odir_s = ET.SubElement(m_el, "direction", placement="above")
                        ET.SubElement(ET.SubElement(odir_s, "direction-type"), "octave-shift", type="stop", size="8")
                        ET.SubElement(odir_s, "staff").text = str(disp_st)

            v1_atoms, v2_atoms = bar_atoms_cache[(b, staff)]
            write_atoms(v1_atoms, v_id1, "up" if v2_atoms else None)
            if v2_atoms:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_len)
                write_atoms(v2_atoms, v_id2, "down")

        emit_staff(rh_v1, rh_v2, 1, 1, 2)
        ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_len)
        emit_staff(lh_v1, lh_v2, 2, 5, 6)

        # Emit beat-aligned <pedal> directions independently via <backup>/<forward> so empty LH bars never drop marks
        bar_peds = bar_pedal_events.get(b, [])
        if bar_peds:
            ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_len)
            ped_cursor = 0
            for p_sl, ptype in sorted(bar_peds, key=lambda x: x[0]):
                target = max(0, min(bar_len, int(p_sl)))
                if target > ped_cursor:
                    ET.SubElement(ET.SubElement(m_el, "forward"), "duration").text = str(target - ped_cursor)
                    ped_cursor = target
                dp = ET.SubElement(m_el, "direction", placement="below")
                dt = ET.SubElement(dp, "direction-type")
                ET.SubElement(dt, "pedal", type=ptype, line="yes")
                ET.SubElement(dp, "staff").text = "2"
            if ped_cursor < bar_len:
                ET.SubElement(ET.SubElement(m_el, "forward"), "duration").text = str(bar_len - ped_cursor)

        if b == max_bar:
            ET.SubElement(ET.SubElement(m_el, "barline", location="right"), "bar-style").text = "light-heavy"

    out_xml = Path(args.out_xml)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    out_xml.write_text(header + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    print(f"Stage 3 MusicXML written: {out_xml} (measures={max_bar - start_bar + 1})")

    if args.out_pdf:
        ms = find_musescore(args.musescore)
        if not ms:
            raise FileNotFoundError("MuseScore 4 binary not found; pass --musescore or set MUSCRIPTOR_MUSESCORE")
        out_pdf = Path(args.out_pdf)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([ms, "-o", str(out_pdf), str(out_xml)], capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not out_pdf.is_file():
            raise RuntimeError(f"MuseScore failed: {proc.stderr or proc.stdout}")
        print(f"Stage 3 PDF rendered: {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
