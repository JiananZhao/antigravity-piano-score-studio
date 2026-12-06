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
    trill_mark: bool = False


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
    trill_mark: bool = False
    trill_wavy: str | None = None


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
    trill_mark: bool = False
    trill_wavy: str | None = None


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
        lh_span = (lh_p[-1] - lh_p[0]) if len(lh_p) >= 2 else 0
        rh_span = (rh_p[-1] - rh_p[0]) if len(rh_p) >= 2 else 0
        # When both hands play together with comfortable <= 9th (14st) spans, soften the upper-register
        # LH prior so upper-register accompaniment (e.g. LH in treble clef) is not forced into RH.
        two_hand_comfortable = bool(lh_p and rh_p and lh_span <= 14 and rh_span <= 14)
        lh_reg_scale = 0.35 if two_hand_comfortable else 1.0
        # Soft linear register comfort prior (never overrides span feasibility or strong voice continuity)
        for p in lh_p:
            if p > split_center:
                cost += 0.50 * lh_reg_scale * (p - split_center)
            if p > lh_max_pitch:
                cost += 0.90 * lh_reg_scale * (p - lh_max_pitch)
            if p > eff_lh_ceil:
                cost += 2.5 * (p - eff_lh_ceil)
        for p in rh_p:
            if p < split_center:
                cost += 0.50 * (split_center - p)
            if p < rh_min_pitch:
                cost += 0.90 * (rh_min_pitch - p)
            if p < eff_rh_floor:
                cost += 2.5 * (eff_rh_floor - p)
        # Penalize cramming a wide (>= 9st) multi-note chord solely into RH while leaving LH idle
        # (close-position RH triads <= 7st are untouched).
        if not lh_p and len(rh_p) >= 2 and rh_span >= 9:
            cost += 2.2 * float(rh_span - 7) + (3.5 if len(rh_p) >= 3 else 0.0)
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

    def _reposition_dist(dp: float) -> float:
        """Sublinear piano arm-reposition cost: linear within-hand reach (<=7st), moderate stretch (7-12st),
        saturating full-arm reposition (>12st) so LH arpeggio tops are not stolen by RH to avoid bar-reset jumps."""
        d = abs(dp)
        if d <= 7.0:
            return d
        if d <= 12.0:
            return 7.0 + 0.65 * (d - 7.0)
        return 10.25 + 0.15 * (d - 12.0)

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
                        tr_cost += w_cont * _reposition_dist(cur_lh_c - p_lh)
                    elif prev_had_lh and dt <= 8 and len(rh_p) >= 2 and abs(min(rh_p) - p_lh) <= 6:
                        # Avoid dropping an active LH voice mid-phrase into RH when pitch is continuous with LH
                        tr_cost += 24.0 * (w_cont / 1.8)
                    if cur_rh_c is not None:
                        tr_cost += w_cont * _reposition_dist(cur_rh_c - p_rh)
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

    # Apply hands, hard-split any impossible single-hand chord (> impossible_span, i.e. > 16st),
    # and mark <arpeggiate/> only on chords still exceeding max_hand_span.
    for s_idx, t in enumerate(slots):
        grp = sorted(by_slot[t], key=lambda x: x.pitch)
        hands = list(chosen_hands[s_idx])
        lh_notes = [n for n, h in zip(grp, hands) if h == 2]
        rh_notes = [n for n, h in zip(grp, hands) if h == 1]
        lh_sp = (lh_notes[-1].pitch - lh_notes[0].pitch) if len(lh_notes) >= 2 else 0
        rh_sp = (rh_notes[-1].pitch - rh_notes[0].pitch) if len(rh_notes) >= 2 else 0
        if (lh_sp > impossible_span or rh_sp > impossible_span) and len(grp) >= 2:
            best_split: tuple[float, int, list[int]] | None = None
            for s in range(len(grp) + 1):
                cand_lh = [x.pitch for x in grp[:s]]
                cand_rh = [x.pitch for x in grp[s:]]
                c_lh_sp = (cand_lh[-1] - cand_lh[0]) if len(cand_lh) >= 2 else 0
                c_rh_sp = (cand_rh[-1] - cand_rh[0]) if len(cand_rh) >= 2 else 0
                if c_lh_sp <= impossible_span and c_rh_sp <= impossible_span:
                    cand_h = [2] * s + [1] * (len(grp) - s)
                    sc = _static_cost(cand_lh, cand_rh)
                    flips = sum(1 for a, b in zip(hands, cand_h) if a != b)
                    key = (sc, flips, cand_h)
                    if best_split is None or key[:2] < best_split[:2]:
                        best_split = key
            if best_split is not None:
                hands = best_split[2]
                lh_notes = [n for n, h in zip(grp, hands) if h == 2]
                rh_notes = [n for n, h in zip(grp, hands) if h == 1]
        for note, h in zip(grp, hands):
            note.hand = h
        if len(rh_notes) >= 2 and (rh_notes[-1].pitch - rh_notes[0].pitch) > max_hand_span:
            for x in rh_notes:
                x.arpeggiate = True
        if len(lh_notes) >= 2 and (lh_notes[-1].pitch - lh_notes[0].pitch) > max_hand_span:
            for x in lh_notes:
                x.arpeggiate = True



def enforce_max_single_hand_chord_span(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    start_bar: int,
    max_bar: int,
    impossible_span: int = 16,
    max_hand_span: int = 12,
) -> int:
    """PR-E8 final pre-MusicXML playability guard: eliminate any single-voice chord spanning > impossible_span.

    Handles both 3-register simultaneous clusters (e.g. Lake Bar 14 {F2, F4, Eb7} where no static
    two-hand partition fits <=16st) and any >16st chords formed after split_hands (sustain/merging):
      1) First try moving the outlier group to the opposite hand if it fits <= impossible_span with no overlap.
      2) Otherwise, if dur >= 2 and tie boundaries allow, roll the bass and upper groups into two
         consecutive sub-events preserving total duration.
      3) Fallback (dur == 1 or tied): move the outlier group into the secondary voice (v2) of the same hand.
    """
    fixed = 0

    def _split_at_widest_gap(segs: list[NoteSeg]) -> tuple[list[NoteSeg], list[NoteSeg]]:
        ordered = sorted(segs, key=lambda s: s.pitch)
        best_i = 1
        best_gap = -1
        for i in range(1, len(ordered)):
            gap = ordered[i].pitch - ordered[i - 1].pitch
            if gap > best_gap:
                best_gap = gap
                best_i = i
        return ordered[:best_i], ordered[best_i:]

    def _clear_arp_if_ok(segs: list[NoteSeg]) -> None:
        if len(segs) < 2 or (max(s.pitch for s in segs) - min(s.pitch for s in segs)) <= max_hand_span:
            for s in segs:
                s.arpeggiate = False

    for b in range(start_bar, max_bar + 1):
        for st in (2, 1):
            v1, v2 = bar_voices.get((b, st), ([], None))
            opp_st = 1 if st == 2 else 2
            opp_v1, opp_v2 = bar_voices.get((b, opp_st), ([], None))

            def _process_voice(evs: list[ChordEvent], is_v1: bool) -> list[ChordEvent]:
                nonlocal fixed, v2, opp_v1
                out: list[ChordEvent] = []
                queue = list(evs)
                while queue:
                    ev = queue.pop(0)
                    if len(ev.segs) < 2:
                        out.append(ev)
                        continue
                    pitches = [s.pitch for s in ev.segs]
                    if (max(pitches) - min(pitches)) <= impossible_span:
                        out.append(ev)
                        continue

                    low_segs, high_segs = _split_at_widest_gap(ev.segs)
                    move_segs = high_segs if st == 2 else low_segs
                    keep_segs = low_segs if st == 2 else high_segs

                    # 1) Try moving outlier group to opposite staff's v1 if matching slot & <= impossible_span
                    moved_opp = False
                    opp_match = next((oe for oe in opp_v1 if oe.slot == ev.slot and oe.dur == ev.dur), None)
                    if opp_match is not None:
                        opp_p = {s.pitch for s in opp_match.segs}
                        mv_p = {s.pitch for s in move_segs}
                        comb_p = opp_p | mv_p
                        if not (opp_p & mv_p) and (max(comb_p) - min(comb_p)) <= impossible_span:
                            for s in move_segs:
                                s.hand = opp_st
                            opp_match.segs.extend(move_segs)
                            opp_match.segs.sort(key=lambda s: s.pitch)
                            _clear_arp_if_ok(keep_segs)
                            _clear_arp_if_ok(opp_match.segs)
                            fixed += 1
                            moved_opp = True
                            queue.insert(0, ChordEvent(slot=ev.slot, dur=ev.dur, segs=keep_segs))
                    if moved_opp:
                        continue

                    # 2) Roll into two consecutive sub-events if dur >= 2 and ties remain valid
                    if ev.dur >= 2:
                        step = max(1, ev.dur // 2)
                        rem = ev.dur - step
                        low_has_tstart = any(s.tie_start for s in low_segs)
                        high_has_tstop = any(s.tie_stop for s in high_segs)
                        low_has_tstop = any(s.tie_stop for s in low_segs)
                        high_has_tstart = any(s.tie_start for s in high_segs)
                        if not high_has_tstop and not low_has_tstart:
                            _clear_arp_if_ok(low_segs)
                            _clear_arp_if_ok(high_segs)
                            ev1 = ChordEvent(slot=ev.slot, dur=step, segs=low_segs)
                            ev2 = ChordEvent(slot=ev.slot + step, dur=rem, segs=high_segs)
                            fixed += 1
                            queue.insert(0, ev2)
                            queue.insert(0, ev1)
                            continue
                        if not low_has_tstop and not high_has_tstart:
                            _clear_arp_if_ok(low_segs)
                            _clear_arp_if_ok(high_segs)
                            ev1 = ChordEvent(slot=ev.slot, dur=step, segs=high_segs)
                            ev2 = ChordEvent(slot=ev.slot + step, dur=rem, segs=low_segs)
                            fixed += 1
                            queue.insert(0, ev2)
                            queue.insert(0, ev1)
                            continue

                    # 3) Fallback (dur == 1 or tied): split smaller/outlier group into v2 if free at ev.slot
                    if is_v1:
                        v2_busy = any(
                            o.slot < ev.slot + ev.dur and (o.slot + o.dur) > ev.slot
                            for o in (v2 or [])
                        )
                        if not v2_busy:
                            if v2 is None:
                                v2 = []
                            _clear_arp_if_ok(keep_segs)
                            _clear_arp_if_ok(move_segs)
                            v2.append(ChordEvent(slot=ev.slot, dur=ev.dur, segs=move_segs))
                            v2.sort(key=lambda x: x.slot)
                            fixed += 1
                            queue.insert(0, ChordEvent(slot=ev.slot, dur=ev.dur, segs=keep_segs))
                            continue

                    out.append(ev)
                return out

            new_v1 = _process_voice(v1, is_v1=True)
            new_v2 = _process_voice(v2, is_v1=False) if v2 is not None else None
            bar_voices[(b, st)] = (new_v1, new_v2)
            bar_voices[(b, opp_st)] = (opp_v1, opp_v2)

    return fixed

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
    barline_only: bool = True,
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
        if barline_only:
            sounding_bar: list[int] = []
            blocked_bar = False
            for ev in evs:
                for seg in ev.segs:
                    sounding_bar.append(seg.pitch)
                if ev.slot == 0 and any(seg.tie_stop for seg in ev.segs):
                    if any(
                        count_ledger_lines(seg.pitch, pc_table, "F")[1] > 1
                        or count_ledger_lines(seg.pitch, pc_table, "G")[1] > 1
                        for seg in ev.segs
                    ):
                        blocked_bar = True
            windows.append((b, 0, sounding_bar, blocked_bar))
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
                # Forbid clef switch if any sustaining note crossing this beat boundary would need
                # >1 ledger line in either clef (allows textbook tie-across-clef only in the shared A3..D4 zone)
                if ev.slot < bs < ev_end:
                    if any(
                        count_ledger_lines(seg.pitch, pc_table, "F")[1] > 1
                        or count_ledger_lines(seg.pitch, pc_table, "G")[1] > 1
                        for seg in ev.segs
                    ):
                        blocked = True
                elif bs == 0 and ev.slot == 0 and any(seg.tie_stop for seg in ev.segs):
                    if any(
                        count_ledger_lines(seg.pitch, pc_table, "F")[1] > 1
                        or count_ledger_lines(seg.pitch, pc_table, "G")[1] > 1
                        for seg in ev.segs
                    ):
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
            cost += float(abs_l) + 4.5 * float(max(0, abs_l - 2) ** 2)
            # In barline_only mode, never switch an entire bar to alt_clef if doing so pushes
            # opposite-register notes past 3 ledger lines (e.g. D2 in G clef = 7 ledgers);
            # staying in def_clef lets cross-staff DP place the excursion cleanly on the other staff.
            if barline_only and clef_sign == alt_clef and abs_l > 3:
                cost += 200.0 * float(abs_l - 2)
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
                # In barline_only mode, enforce >= min_hold_beats strictly unless default clef
                # would cause extreme (> 4) ledger lines AND alt_clef keeps all notes <= 3 ledgers.
                excess_thr = 4 if barline_only else 3
                alt_clean = all(
                    count_ledger_lines(p, pc_table, alt_clef)[1] <= 3
                    for k in range(i, j)
                    for p in windows[k][2]
                )
                def_has_excess = alt_clean and any(
                    count_ledger_lines(p, pc_table, def_clef)[1] > excess_thr
                    and count_ledger_lines(p, pc_table, alt_clef)[1] <= 2
                    for k in range(i, j)
                    for p in windows[k][2]
                )
                allow_revert = (j < len(seq)) or barline_only
                if (t1 - t0) < min_hold_beats and allow_revert and not def_has_excess:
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


def plan_cross_staff_dp(
    items: list[tuple[int, int, int, list[int]]],
    native_staff: int,
    rh_clef_map: dict[tuple[int, int], str],
    lh_clef_map: dict[tuple[int, int], str],
    bar_slots: int,
    beat_slots: int,
    beam_group_slots: int,
    pc_table: dict[int, tuple[str, int]],
    opp_onset_map: dict[tuple[int, int], list[int]] | None = None,
    opp_sounding_by_bar: dict[int, list[tuple[int, int, int]]] | None = None,
) -> list[int]:
    """PR-E3: Phrase-level cost-function DP for cross-staff engraving.

    Balances:
    - Ledger-line cost on native vs opposite staff (strongly penalizing >3 ledger lines)
    - Opposite-hand collision & register-overlap cost (penalizing same-onset 2nds/unisons and
      vertical pitch overlap with the other hand on the target staff)
    - Native-staff preference (prefers native-staff clef switch over cross-staff jumping)
    - Smooth switching cost (higher inside contiguous beam groups, lower across rests/phrases)
    """
    n = len(items)
    if n == 0:
        return []
    other_staff = 1 if native_staff == 2 else 2
    opp_onsets = opp_onset_map or {}
    opp_sounding = opp_sounding_by_bar or {}

    def _clef_at_local(cmap: dict[tuple[int, int], str], bar_n: int, sl: int, fallback: str) -> str:
        bs = (sl // max(1, beat_slots)) * max(1, beat_slots)
        if (bar_n, bs) in cmap:
            return cmap[(bar_n, bs)]
        cands = [s for (bb, s) in cmap if bb == bar_n and s <= sl]
        return cmap[(bar_n, max(cands))] if cands else cmap.get((bar_n, 0), fallback)

    def _emission_cost(bar_n: int, slot: int, dur: int, pitches: list[int], target_st: int) -> float:
        c_rh = _clef_at_local(rh_clef_map, bar_n, slot, "G")
        c_lh = _clef_at_local(lh_clef_map, bar_n, slot, "F")
        nat_c = c_rh if native_staff == 1 else c_lh
        oth_c = c_lh if native_staff == 1 else c_rh
        clef = c_rh if target_st == 1 else c_lh

        signed_leds = [count_ledger_lines(p, pc_table, clef)[0] for p in pitches]
        abs_leds = [abs(x) for x in signed_leds]
        max_led = max(abs_leds)
        excess_sq = sum(max(0, x - 2) ** 2 for x in abs_leds)
        cost = 1.2 * float(max_led) + 6.0 * float(excess_sq)

        if target_st == other_staff:
            # Never cross-staff if native staff already switched to the same clef
            if nat_c == oth_c:
                return cost + 100.0
            # Guard against crossing into the wrong direction past 2 ledger lines
            if other_staff == 1 and clef == "G" and min(signed_leds) < -2:
                return cost + 100.0
            if other_staff == 2 and clef == "F" and max(signed_leds) > 2:
                return cost + 100.0
            # Native-staff preference bias (only cross when genuinely saving >=3 ledgers)
            cost += 4.5

            # Opposite-hand same-onset collision penalty (e.g. LH G5 vs RH A5 on same beat)
            opp_at = opp_onsets.get((bar_n, slot), [])
            if opp_at:
                min_dist = min(abs(p - q) for p in pitches for q in opp_at)
                if min_dist <= 2:
                    cost += 50.0
                elif min_dist <= 4:
                    cost += 20.0
                elif min_dist <= 7:
                    cost += 8.0

            # Opposite-hand register overlap / encroachment penalty:
            # strong penalty when overlapping a simultaneous attack, milder when merely passing under a sustained note
            lo_p, hi_p = min(pitches), max(pitches)
            if opp_at:
                lo_a, hi_a = min(opp_at), max(opp_at)
                if lo_p <= hi_a and hi_p >= lo_a:
                    cost += 24.0
                elif other_staff == 1 and hi_p >= lo_a - 2:
                    cost += 18.0
                elif other_staff == 2 and lo_p <= hi_a + 2:
                    cost += 18.0
            end_sl = slot + dur
            opp_snd = [q for (s0, e0, q) in opp_sounding.get(bar_n, []) if s0 < end_sl and e0 > slot]
            if opp_snd:
                lo_o, hi_o = min(opp_snd), max(opp_snd)
                if lo_p <= hi_o and hi_p >= lo_o:
                    cost += 6.0
                elif other_staff == 1 and hi_p >= lo_o - 2:
                    cost += 4.0
                elif other_staff == 2 and lo_p <= hi_o + 2:
                    cost += 4.0
        return cost

    def _transition_cost(i_prev: int, i_cur: int, s_prev: int, s_cur: int) -> float:
        if s_prev == s_cur:
            return 0.0
        b0, sl0, d0, _ = items[i_prev]
        b1, sl1, _d1, _ = items[i_cur]
        same_bar = (b0 == b1)
        if same_bar:
            same_beam = (sl0 // max(1, beam_group_slots)) == (sl1 // max(1, beam_group_slots))
            contiguous = (sl1 == sl0 + d0)
            if same_beam and contiguous:
                return 5.0
            gap = sl1 - (sl0 + d0)
            return 4.5 if gap <= beat_slots else 0.5
        if b1 == b0 + 1 and (sl0 + d0) >= bar_slots - 1 and sl1 <= beat_slots:
            return 4.5
        return 0.5

    states = (native_staff, other_staff)
    dp: list[dict[int, tuple[float, int]]] = []
    for i, (b, sl, dur, ps) in enumerate(items):
        row: dict[int, tuple[float, int]] = {}
        for st in states:
            em = _emission_cost(b, sl, dur, ps, st)
            if i == 0:
                row[st] = (em, st)
            else:
                best_c = float("inf")
                best_p = native_staff
                for pst in states:
                    tot = dp[-1][pst][0] + _transition_cost(i - 1, i, pst, st) + em
                    if tot < best_c:
                        best_c = tot
                        best_p = pst
                row[st] = (best_c, best_p)
        dp.append(row)

    cur_st = min(states, key=lambda s: dp[-1][s][0])
    out = [native_staff] * n
    for i in range(n - 1, -1, -1):
        out[i] = cur_st
        cur_st = dp[i][cur_st][1]
    return out


def plan_grouped_cross_staff(
    atoms: list[RenderedAtom],
    native_staff: int,
    bar: int,
    rh_clef_map: dict[tuple[int, int], str],
    lh_clef_map: dict[tuple[int, int], str],
    beat_slots: int,
    beam_group_slots: int,
    pc_table: dict[int, tuple[str, int]],
    opp_onset_map: dict[tuple[int, int], list[int]] | None = None,
    opp_sounding_by_bar: dict[int, list[tuple[int, int, int]]] | None = None,
    bar_slots: int = 16,
) -> list[int]:
    """Single-bar wrapper around `plan_cross_staff_dp` for backward compatibility."""
    n = len(atoms)
    result = [native_staff] * n
    non_rest_indices: list[int] = []
    items: list[tuple[int, int, int, list[int]]] = []
    for idx, at in enumerate(atoms):
        if not at.is_rest and at.pitches:
            non_rest_indices.append(idx)
            items.append((bar, at.slot, at.dur, [p[0] for p in at.pitches]))
    if not items:
        return result
    chosen = plan_cross_staff_dp(
        items=items,
        native_staff=native_staff,
        rh_clef_map=rh_clef_map,
        lh_clef_map=lh_clef_map,
        bar_slots=bar_slots,
        beat_slots=beat_slots,
        beam_group_slots=beam_group_slots,
        pc_table=pc_table,
        opp_onset_map=opp_onset_map,
        opp_sounding_by_bar=opp_sounding_by_bar,
    )
    for idx, st in zip(non_rest_indices, chosen):
        result[idx] = st
    return result

def plan_score_octave_shifts(
    timeline: list[tuple],
    pc_table: dict[int, tuple[str, int]],
) -> tuple[dict[tuple[int, int, int], str], dict[tuple[int, int, int], str]]:
    """PR-C2 / PR-E4: Score-wide cross-bar 8va ('down') / 8vb ('up') planner with gap hysteresis & tie-lock.

    `timeline` items are `(bar, voice_slot_id, atom_idx, pitches, clef_sign, has_v2_conflict)` or
    7-tuples `(..., tie_locked)` where `tie_locked` is `(in_active_tie_span, atom_is_tie_stop)` or bool.
    Never starts or stops an 8va/8vb bracket mid-tie so tied bass/treble notes stay inside a single
    continuous bracket. Guarantees every shift is strictly closed (`unclosed_octave_shifts == 0`).
    """
    starts: dict[tuple[int, int, int], str] = {}
    stops: dict[tuple[int, int, int], str] = {}
    if not timeline:
        return starts, stops

    norm_tl: list[tuple[int, int, int, list[int], str, object, bool, bool]] = []
    for item in timeline:
        b, v_id, a_idx, pitches, csign, has_v2 = item[:6]
        t_raw = item[6] if len(item) >= 7 else False
        if isinstance(t_raw, tuple):
            in_tie_span, is_tie_stop = bool(t_raw[0]), bool(t_raw[1])
        else:
            in_tie_span, is_tie_stop = bool(t_raw), bool(t_raw)
        norm_tl.append((b, v_id, a_idx, pitches, csign, has_v2, in_tie_span, is_tie_stop))

    n = len(norm_tl)
    need_8va = [False] * n
    need_15ma = [False] * n
    need_8vb = [False] * n
    need_15mb = [False] * n
    can_hold_8va = [False] * n
    can_hold_15ma = [False] * n
    can_hold_8vb = [False] * n
    can_hold_15mb = [False] * n

    for i, (_, _, _, pitches, csign, _, _, _) in enumerate(norm_tl):
        if not pitches:
            continue
        need_15ma[i] = (
            any(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-7)[0] > 3 for p in pitches)
            and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-14)[1] <= 3 for p in pitches)
        )
        need_8va[i] = (
            not need_15ma[i]
            and any(count_ledger_lines(p, pc_table, csign)[0] > 3 for p in pitches)
            and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-7)[1] <= 3 for p in pitches)
        )
        can_hold_8va[i] = all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-7)[1] <= 2 for p in pitches)
        can_hold_15ma[i] = all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-14)[1] <= 2 for p in pitches)
        need_15mb[i] = (
            any(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=7)[0] < -3 for p in pitches)
            and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=14)[1] <= 3 for p in pitches)
        )
        need_8vb[i] = (
            not need_15mb[i]
            and any(count_ledger_lines(p, pc_table, csign)[0] < -3 for p in pitches)
            and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=7)[1] <= 3 for p in pitches)
        )
        can_hold_8vb[i] = all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=7)[1] <= 2 for p in pitches)
        can_hold_15mb[i] = all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=14)[1] <= 2 for p in pitches)

    def _stop_tok(st: str) -> str:
        return "stop15" if st.endswith("15") else "stop"

    def _start_needed(idx: int) -> str | None:
        if need_15ma[idx]:
            return "down15"
        if need_8va[idx]:
            return "down"
        if need_15mb[idx]:
            return "up15"
        if need_8vb[idx]:
            return "up"
        return None

    active: str | None = None
    last_key: tuple[int, int, int] | None = None
    last_bar: int | None = None

    for i, (b, v_id, a_idx, pitches, csign, has_v2_conflict, in_tie_span, is_tie_stop) in enumerate(norm_tl):
        key = (b, v_id, a_idx)
        # Only break a cross-bar 8va/8vb/15ma/15mb bracket when V2 actually conflicts AND we are not mid-tie
        if isinstance(has_v2_conflict, tuple):
            v2_blocks_active = (has_v2_conflict[0] if (active or "").startswith("down") else has_v2_conflict[1])
        else:
            v2_blocks_active = bool(has_v2_conflict)
        if active is not None and last_bar is not None and b != last_bar and v2_blocks_active and not in_tie_span:
            if last_key is not None:
                stops[last_key] = _stop_tok(active)
            active = None

        if active is None:
            nxt = _start_needed(i)
            if nxt is not None:
                starts[key] = nxt
                active = nxt
        elif active == "down":
            upcoming_8va = any(need_8va[j] for j in range(i + 1, min(n, i + 7)))
            stay = (
                need_8va[i]
                or (in_tie_span and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-7)[1] <= 3 for p in pitches))
                or (not need_15ma[i] and can_hold_8va[i] and (upcoming_8va or any(count_ledger_lines(p, pc_table, csign)[0] >= 2 for p in pitches)))
            )
            if not stay:
                if last_key is not None:
                    stops[last_key] = _stop_tok(active)
                active = None
                nxt = _start_needed(i)
                if nxt is not None:
                    starts[key] = nxt
                    active = nxt
        elif active == "down15":
            upcoming_15ma = any(need_15ma[j] for j in range(i + 1, min(n, i + 7)))
            stay = (
                need_15ma[i]
                or (in_tie_span and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=-14)[1] <= 3 for p in pitches))
                or (can_hold_15ma[i] and upcoming_15ma)
            )
            if not stay:
                if last_key is not None:
                    stops[last_key] = _stop_tok(active)
                active = None
                nxt = _start_needed(i)
                if nxt is not None:
                    starts[key] = nxt
                    active = nxt
        elif active == "up":
            upcoming_8vb = any(need_8vb[j] for j in range(i + 1, min(n, i + 7)))
            stay = (
                need_8vb[i]
                or (in_tie_span and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=7)[1] <= 3 for p in pitches))
                or (not need_15mb[i] and can_hold_8vb[i] and (upcoming_8vb or any(count_ledger_lines(p, pc_table, csign)[0] <= -2 for p in pitches)))
            )
            if not stay:
                if last_key is not None:
                    stops[last_key] = _stop_tok(active)
                active = None
                nxt = _start_needed(i)
                if nxt is not None:
                    starts[key] = nxt
                    active = nxt
        elif active == "up15":
            upcoming_15mb = any(need_15mb[j] for j in range(i + 1, min(n, i + 7)))
            stay = (
                need_15mb[i]
                or (in_tie_span and all(count_ledger_lines(p, pc_table, csign, octave_shift_diatonic=14)[1] <= 3 for p in pitches))
                or (can_hold_15mb[i] and upcoming_15mb)
            )
            if not stay:
                if last_key is not None:
                    stops[last_key] = _stop_tok(active)
                active = None
                nxt = _start_needed(i)
                if nxt is not None:
                    starts[key] = nxt
                    active = nxt

        last_key = key
        last_bar = b

    if active is not None and last_key is not None:
        stops[last_key] = _stop_tok(active)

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


def detect_harmony_change_slots(
    notes: list[RawNote],
    bar_slots: int,
    bar1_slot: int,
    pickup_start: int,
    beat_slots: int,
) -> set[int]:
    """Detect mid-bar harmony-change beat slots from bass pitch-class shift + chord pitch-class dissimilarity."""
    if not notes or beat_slots <= 0 or bar_slots <= beat_slots:
        return set()
    beat_pcs: dict[int, set[int]] = {}
    beat_bass: dict[int, int] = {}
    for n in notes:
        b_idx = int(n.start_slot // beat_slots)
        beat_pcs.setdefault(b_idx, set()).add(int(n.pitch) % 12)
        prev_low = beat_bass.get(b_idx)
        if prev_low is None or int(n.pitch) < prev_low:
            beat_bass[b_idx] = int(n.pitch)

    harm_slots: set[int] = set()
    sorted_beats = sorted(beat_pcs.keys())
    for idx in range(1, len(sorted_beats)):
        b_prev, b_cur = sorted_beats[idx - 1], sorted_beats[idx]
        if b_cur - b_prev > 2:
            continue
        sl = b_cur * beat_slots
        # Only mark mid-bar harmony changes (not beat 1 of a bar)
        if pickup_start > 0 and sl < bar1_slot:
            continue
        rel_in_bar = (sl - bar1_slot) % bar_slots
        if rel_in_bar == 0:
            continue
        pcs_prev = beat_pcs[b_prev]
        pcs_cur = beat_pcs[b_cur]
        if len(pcs_prev) < 2 or len(pcs_cur) < 2:
            continue
        bass_prev = beat_bass[b_prev] % 12
        bass_cur = beat_bass[b_cur] % 12
        union = pcs_prev | pcs_cur
        jaccard = len(pcs_prev & pcs_cur) / float(len(union)) if union else 1.0
        if bass_cur != bass_prev and jaccard < 0.45:
            harm_slots.add(sl)
    return harm_slots


def plan_bar_pedal_directions(
    pedal_spans_slots: list[tuple[int, int]],
    start_bar: int,
    max_bar: int,
    bar_slots: int,
    bar1_slot: int,
    pickup_start: int,
    beat_slots: int,
    pedal_style: str = "legato_harmonic",
    max_changes_per_bar: int = 1,
    harmony_change_slots: set[int] | None = None,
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

    max_chg = max(1, int(max_changes_per_bar))
    harm_slots = harmony_change_slots or set()
    consolidated: list[list[int]] = [q_spans[0]]
    changes_in_bar: dict[int, int] = {}
    for qs, qe in q_spans[1:]:
        _prev_s, prev_e = consolidated[-1]
        gap = qs - prev_e
        b_cur = slot_to_bar(qs)
        cur_cnt = changes_in_bar.get(b_cur, 0)
        is_harm_change = any(abs(qs - hs) <= beat_step // 2 for hs in harm_slots)
        bar_limit = max(max_chg, 2) if is_harm_change else max_chg
        if gap < 0:
            consolidated[-1][1] = max(prev_e, qe)
        elif gap == 0:
            if cur_cnt >= bar_limit:
                consolidated[-1][1] = max(prev_e, qe)
            else:
                consolidated.append([qs, qe])
                changes_in_bar[b_cur] = cur_cnt + 1
        elif gap < beat_step:
            if cur_cnt >= bar_limit:
                consolidated[-1][1] = max(prev_e, qe)
            else:
                consolidated.append([prev_e, qe])
                changes_in_bar[b_cur] = cur_cnt + 1
        else:
            consolidated.append([qs, qe])
            changes_in_bar[b_cur] = cur_cnt + 1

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



def align_pedal_events_to_staff_anchors(
    bar_pedal_events: dict[int, list[tuple[int, str]]],
    staff2_onsets_by_bar: dict[int, list[int]],
    bar_lengths: dict[int, int],
    start_bar: int,
    max_bar: int,
    staff1_onsets_by_bar: dict[int, list[int]] | None = None,
) -> dict[int, list[tuple[int, str, int, int]]]:
    """PR-E4: Align `<pedal>` chains (start -> change* -> stop) onto a SINGLE consistent staff.

    Verovio pairs pedal start/change/stop events per staff; splitting a chain across Staff 1 and
    Staff 2 causes Verovio to ignore unmatched starts/stops. Therefore each contiguous pedal chain
    is assigned as a whole to Staff 2 if all its events can anchor on real Staff-2 pitched note
    onsets (< bar_len), else as a whole to Staff 1 if all its events can anchor on real Staff-1
    pitched note onsets, else to whichever single staff covers more events in the chain.

    Returns `aligned[bar] = [(emit_slot, ptype, offset_divs, anchor_staff), ...]`.
    """
    bar_starts: dict[int, int] = {}
    cur_g = 0
    for b in range(start_bar, max_bar + 1):
        bar_starts[b] = cur_g
        cur_g += int(bar_lengths.get(b, 16))

    _order_rank = {"stop": 0, "change": 1, "start": 2}
    flat: list[tuple[int, int, str, int]] = []
    for b in range(start_bar, max_bar + 1):
        bar_len = int(bar_lengths.get(b, 16))
        evs = sorted(bar_pedal_events.get(b, []), key=lambda x: (int(x[0]), _order_rank.get(x[1], 1)))
        for p_sl, ptype in evs:
            t_loc = max(0, min(max(0, bar_len - 1), int(p_sl)))
            flat.append((b, t_loc, ptype, bar_starts[b] + t_loc))

    if not flat:
        return {}

    # Partition flat events into contiguous pedal chains [start, change*, stop]
    chains: list[list[int]] = []
    cur_chain: list[int] = []
    for idx, (_b, _t, ptype, _g) in enumerate(flat):
        if ptype == "start":
            if cur_chain:
                chains.append(cur_chain)
            cur_chain = [idx]
        else:
            cur_chain.append(idx)
            if ptype == "stop":
                chains.append(cur_chain)
                cur_chain = []
    if cur_chain:
        chains.append(cur_chain)

    s1_map = staff1_onsets_by_bar or {}

    def _pick_on_staff(
        note_onsets: list[int],
        target: int,
        ptype: str,
        lo_local: int,
        hi_local: int,
        min_emit_loc: int,
        b_start: int,
        last_eff_global: int,
    ) -> tuple[int, int, bool]:
        valid = [a for a in note_onsets if lo_local <= a <= hi_local and a >= min_emit_loc]
        if target in valid:
            return target, 0, True
        if ptype == "stop":
            fwd = [a for a in valid if a >= target]
            if fwd:
                return fwd[0], 0, True
            eff_t = max(lo_local, min(hi_local, target))
            prev_c = [a for a in note_onsets if min_emit_loc <= a <= eff_t]
            if prev_c:
                ep = prev_c[-1]
                off = eff_t - ep
                if (b_start + ep + off) <= last_eff_global:
                    off = max(0, (last_eff_global + 1) - (b_start + ep))
                return ep, off, True
            return -1, 0, False
        else:
            near = [a for a in valid if abs(a - target) <= 2]
            if near:
                ep = min(near, key=lambda a: (abs(a - target), a))
                return ep, 0, True
            eff_t = max(lo_local, min(hi_local, target))
            prev_c = [a for a in note_onsets if min_emit_loc <= a <= eff_t]
            if prev_c:
                ep = prev_c[-1]
                return ep, eff_t - ep, True
            if valid:
                return valid[0], 0, True
            return -1, 0, False

    def _is_bar_both_silent(bar_n: int) -> bool:
        bl = int(bar_lengths.get(bar_n, 16))
        has_s2 = any(0 <= int(s) < bl for s in staff2_onsets_by_bar.get(bar_n, []))
        has_s1 = any(0 <= int(s) < bl for s in s1_map.get(bar_n, []))
        return (not has_s2) and (not has_s1)

    def _align_chain_on_staff(
        chain_indices: list[int],
        target_staff: int,
        init_last_eff: int,
        init_last_emit: dict[int, int],
    ) -> tuple[list[tuple[int, int, str, int, int]], int, int, dict[int, int]]:
        onsets_map = staff2_onsets_by_bar if target_staff == 2 else s1_map
        last_eff = init_last_eff
        last_emit = dict(init_last_emit)
        out: list[tuple[int, int, str, int, int]] = []
        anchored_cnt = 0

        for pos_in_chain, idx in enumerate(chain_indices):
            b, target, ptype, _g_target = flat[idx]
            bar_len = int(bar_lengths.get(b, 16))
            b_start = bar_starts[b]
            notes_on_staff = sorted(set(int(s) for s in onsets_map.get(b, []) if 0 <= int(s) < bar_len))
            both_silent = _is_bar_both_silent(b)

            # PR #45: Never emit an unanchored <pedal> on a staff that has zero pitched notes in a
            # non-silent bar (which would fall into leftover_peds and fail xml_pedal_valid_sequence).
            if not notes_on_staff and not both_silent:
                if ptype == "change":
                    # Keep pedal down across the silent-staff bar until the next anchorable change/stop.
                    continue
                if ptype == "start":
                    # Defer start to the next anchorable event in this chain.
                    continue
                if ptype == "stop":
                    # Pull terminal stop back onto the last already-anchored bar/note of this chain
                    # with a strictly advancing positive offset so anchored_sl > cur_anchored_start.
                    if out:
                        prev_b, prev_ep, _prev_pt, prev_off, prev_st = out[-1]
                        prev_bl = int(bar_lengths.get(prev_b, 16))
                        prev_bs = bar_starts[prev_b]
                        prev_notes = sorted(set(int(s) for s in onsets_map.get(prev_b, []) if 0 <= int(s) < prev_bl))
                        stop_ep = prev_notes[-1] if prev_notes else prev_ep
                        min_eff = last_eff + 1
                        stop_off = max(0, min_eff - (prev_bs + stop_ep))
                        if prev_bs + stop_ep + stop_off <= last_eff:
                            stop_off = (last_eff + 1) - (prev_bs + stop_ep)
                        out.append((prev_b, stop_ep, "stop", stop_off, prev_st))
                        last_eff = prev_bs + stop_ep + stop_off
                        last_emit[prev_b] = max(last_emit.get(prev_b, -1), stop_ep)
                    continue

            # If a deferred start arrives on a subsequent "change", promote it to "start".
            eff_ptype = "start" if (not out and ptype == "change") else ptype
            if not out and eff_ptype == "stop":
                # Entire chain had no anchorable start before stop; drop degenerate chain.
                continue

            # Prefer strictly advancing emit_pos past any previous pedal event in the same bar so
            # Verovio never binds start/change and stop to the same note onset.
            prev_emit_loc = last_emit.get(b, 0)
            strict_min_loc = (last_emit[b] + 1) if b in last_emit else 0
            lo_global = (last_eff + 1) if eff_ptype in ("stop", "change") else max(last_eff + 1, b_start)
            lo_local = max(0, lo_global - b_start)

            nxt = flat[chain_indices[pos_in_chain + 1]] if (pos_in_chain + 1 < len(chain_indices)) else None
            if nxt is not None and nxt[0] == b:
                hi_local = max(lo_local, nxt[1] - 1)
            else:
                hi_local = max(lo_local, bar_len - 1)

            if notes_on_staff:
                ep, off, ok = _pick_on_staff(
                    notes_on_staff, target, eff_ptype, max(strict_min_loc, lo_local), hi_local, strict_min_loc, b_start, last_eff
                )
                if ok:
                    anchored_cnt += 1
                    emit_pos, offset = ep, off
                else:
                    ep_fb, off_fb, ok_fb = _pick_on_staff(
                        notes_on_staff, target, eff_ptype, lo_local, hi_local, prev_emit_loc, b_start, last_eff
                    )
                    if ok_fb:
                        emit_pos, offset = ep_fb, off_fb
                    else:
                        # Anchor strictly on a real pitched note on this staff with positive offset
                        emit_pos = notes_on_staff[-1]
                        eff_t = max(lo_local, min(hi_local, target))
                        offset = max(0, eff_t - emit_pos)
                        if b_start + emit_pos + offset <= last_eff:
                            offset = (last_eff + 1) - (b_start + emit_pos)
            else:
                # Completely silent grand-staff bar: anchor at slot 0 with offset (explicitly valid)
                emit_pos = 0
                eff_t = max(lo_local, min(hi_local, target))
                offset = max(0, eff_t)
                if b_start + emit_pos + offset <= last_eff:
                    offset = (last_eff + 1) - b_start

            if b_start + emit_pos + offset <= last_eff:
                offset = (last_eff + 1) - (b_start + emit_pos)

            out.append((b, emit_pos, eff_ptype, offset, target_staff))
            last_eff = b_start + emit_pos + offset
            last_emit[b] = max(last_emit.get(b, -1), emit_pos)

        # Invariant guard: a valid emitted chain must start with "start", end with "stop", and have >= 2 events.
        if len(out) < 2 or out[0][2] != "start" or out[-1][2] != "stop":
            return [], 0, init_last_eff, dict(init_last_emit)

        return out, anchored_cnt, last_eff, last_emit

    aligned: dict[int, list[tuple[int, str, int, int]]] = {}
    last_eff_global = -10**9
    last_emit_in_bar: dict[int, int] = {}
    bars_with_staff2: set[int] = set()

    for chain in chains:
        chain_bars = {flat[i][0] for i in chain}
        # PR #45: Staff 1 always serializes before Staff 2 in MusicXML; if any bar in this chain
        # already emitted an earlier pedal event on Staff 2, forbid Staff 1 so XML document order
        # never inverts (preventing nested-start / staff-mismatch sequence errors).
        forbid_staff1 = bool(chain_bars & bars_with_staff2)

        out2, cnt2, eff2, emit2 = _align_chain_on_staff(chain, 2, last_eff_global, last_emit_in_bar)
        if forbid_staff1 or (out2 and cnt2 == len(chain)):
            chosen_out, last_eff_global, last_emit_in_bar = out2, eff2, emit2
        else:
            out1, cnt1, eff1, emit1 = _align_chain_on_staff(chain, 1, last_eff_global, last_emit_in_bar)
            if out1 and (not out2 or cnt1 == len(chain) or cnt1 > cnt2):
                chosen_out, last_eff_global, last_emit_in_bar = out1, eff1, emit1
            else:
                chosen_out, last_eff_global, last_emit_in_bar = out2, eff2, emit2

        for b, emit_pos, ptype, offset, anchor_staff in chosen_out:
            aligned.setdefault(b, []).append((emit_pos, ptype, offset, anchor_staff))
            if anchor_staff == 2:
                bars_with_staff2.add(b)

    return aligned



def should_condense_trill_runs(profile: dict | None) -> bool:
    """PR #45: Profile-controlled gate for `<trill-mark/>` condensation.

    Defaults to True (preserving classical/romantic/baroque/jazz ornament notation);
    `pop_ballad` sets `engraving.enable_trill_condensation = false` so 16th-note
    repeated pop/OST motifs (e.g. Eb5-D5-Eb5-D5) remain written out explicitly.
    """
    eng = (profile or {}).get("engraving") or {}
    return bool(eng.get("enable_trill_condensation", True))


def condense_trill_runs_to_ornaments(
    notes: list[RawNote],
    divisions: int,
    max_step_slots: int | None = None,
    min_alternations: int = 4,
) -> int:
    """PR #42: Condense rapid 1-2 semitone alternating trill runs into sustained main notes with `tr` mark.

    Preserves closing turn notes (outside `{p_main, p_aux}`) and simultaneous accompaniment notes.
    Stage 4 audio continues rendering the full expanded trill from `score_raw.mid` + `pitch_audit.json`.
    Returns the number of condensed trill runs.
    """
    if len(notes) < int(min_alternations):
        return 0
    step_cap = int(max_step_slots) if max_step_slots is not None else max(2, int(divisions) // 2)
    dur_cap = max(2, step_cap)
    condensed_runs = 0

    for hand_id in (1, 2):
        # Pick the top note at each slot on this hand as the melodic trill candidate line
        by_slot: dict[int, list[RawNote]] = {}
        for n in notes:
            if n.hand == hand_id:
                by_slot.setdefault(n.start_slot, []).append(n)
        if len(by_slot) < int(min_alternations):
            continue
        slots_sorted = sorted(by_slot.keys())
        mel_line = [max(by_slot[s], key=lambda x: x.pitch) for s in slots_sorted]

        to_remove: set[int] = set()
        to_add: list[RawNote] = []
        i = 0
        m_len = len(mel_line)
        while i + int(min_alternations) <= m_len:
            n0, n1 = mel_line[i], mel_line[i + 1]
            dp = abs(n1.pitch - n0.pitch)
            dt0 = n1.start_slot - n0.start_slot
            if not (1 <= dp <= 2 and 1 <= dt0 <= step_cap and n0.dur <= dur_cap and n1.dur <= dur_cap):
                i += 1
                continue
            pair = {n0.pitch, n1.pitch}
            run = [n0, n1]
            j = i + 2
            while j < m_len:
                nj = mel_line[j]
                prev = run[-1]
                dt = nj.start_slot - prev.start_slot
                if (
                    nj.pitch in pair
                    and nj.pitch != prev.pitch
                    and 1 <= dt <= step_cap
                    and nj.dur <= dur_cap
                ):
                    run.append(nj)
                    j += 1
                else:
                    break

            if len(run) >= int(min_alternations):
                p_main = min(pair)
                s_start = run[0].start_slot
                s_end = max(r.start_slot + r.dur for r in run)
                # Do not overlap the next melodic note (e.g., closing turn note)
                if j < m_len:
                    s_end = min(s_end, mel_line[j].start_slot)
                eff_dur = max(1, s_end - s_start)
                for r in run:
                    to_remove.add(id(r))
                to_add.append(
                    RawNote(
                        start_slot=s_start,
                        dur=eff_dur,
                        pitch=p_main,
                        hand=hand_id,
                        arpeggiate=False,
                        trill_mark=True,
                    )
                )
                condensed_runs += 1
                i = j
            else:
                i += 1

        if to_remove:
            notes[:] = [n for n in notes if id(n) not in to_remove]
            notes.extend(to_add)

    if condensed_runs:
        notes.sort(key=lambda n: (n.start_slot, n.pitch))
    return condensed_runs


def mark_cross_voice_arpeggiate_atoms(
    bar_atoms_cache: dict[tuple[int, int], tuple[list[RenderedAtom], list[RenderedAtom]]],
    bar_display_staff: dict[tuple[int, int, int], int],
    start_bar: int,
    max_bar: int,
    max_hand_span: int = 12,
    impossible_span: int = 16,
) -> int:
    """PR #42: Eliminate `unmarked_gt12` across multi-voice / cross-staff chords on the same staff.

    Groups all simultaneous pitched atoms by `(bar, display_staff, slot)`:
      1. If a non-tied cross-staff atom (`disp_st != st_native`) creates an impossible span
         `> impossible_span`, reverts it to `st_native`.
      2. If the combined span on `(bar, display_staff, slot)` still exceeds `max_hand_span` (12st),
         sets `arpeggiate=True` on all pitched notes at that slot so `unmarked_gt12 == 0`.
    """
    marked = 0
    for b in range(start_bar, max_bar + 1):
        # Collect all pitched atoms by (disp_st, slot)
        def _group_bar() -> dict[tuple[int, int], list[tuple[int, int, int, RenderedAtom]]]:
            grp: dict[tuple[int, int], list[tuple[int, int, int, RenderedAtom]]] = {}
            for st_native, v1_id, v2_id in ((1, 1, 2), (2, 5, 6)):
                v1_at, v2_at = bar_atoms_cache.get((b, st_native), ([], []))
                for v_id, atoms_list in ((v1_id, v1_at), (v2_id, v2_at)):
                    for a_idx, at in enumerate(atoms_list):
                        if at.is_rest or not at.pitches:
                            continue
                        disp_st = bar_display_staff.get((b, v_id, a_idx), st_native)
                        grp.setdefault((disp_st, at.slot), []).append((st_native, v_id, a_idx, at))
            return grp

        grp = _group_bar()
        reverted = False
        for (disp_st, _sl), entries in grp.items():
            all_p = [p[0] for (_, _, _, at) in entries for p in at.pitches]
            if len(all_p) >= 2 and (max(all_p) - min(all_p)) > int(impossible_span):
                for st_native, v_id, a_idx, at in entries:
                    if disp_st != st_native and not any(p[1] or p[2] for p in at.pitches):
                        bar_display_staff[(b, v_id, a_idx)] = st_native
                        reverted = True
        if reverted:
            grp = _group_bar()

        for (_disp_st, _sl), entries in grp.items():
            all_p = [p[0] for (_, _, _, at) in entries for p in at.pitches]
            if len(all_p) < 2 or (max(all_p) - min(all_p)) <= int(max_hand_span):
                continue
            already_arp = any(p[3] for (_, _, _, at) in entries for p in at.pitches)
            if not already_arp:
                for _, _, _, at in entries:
                    at.pitches = [(p, ts, te, True) for (p, ts, te, _arp) in at.pitches]
                marked += 1
    return marked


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
            is_last_bar_seg = (rem <= take) or (bar >= max_bar)
            tr_wavy = None
            if n.trill_mark:
                if first and is_last_bar_seg:
                    tr_wavy = "both"
                elif first:
                    tr_wavy = "start"
                elif is_last_bar_seg:
                    tr_wavy = "stop"
            bars.setdefault((bar, n.hand), []).append(
                BarSegment(
                    bar=bar, slot=cur - b_start, dur=take, pitch=n.pitch, hand=n.hand,
                    tie_stop=not first, tie_start=(rem > take) and (bar < max_bar),
                    arpeggiate=n.arpeggiate if first else False,
                    trill_mark=n.trill_mark if first else False,
                    trill_wavy=tr_wavy,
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




def snap_sustained_16th_tie_stubs(
    notes: list[RawNote],
    divisions: int,
    beat_slots: int,
) -> int:
    """PR-E8: Clean 1-slot (16th) tie-stub jitter created on sustained notes after pedal extension.

    Only touches sustained notes (`dur >= beat_slots + 1`, leaving all real short melodic 16th
    notes/groups untouched):
      1) Leading 1-slot stub (`start_slot % beat_slots == beat_slots - 1`): snap start +1 onto the beat.
      2) Trailing 1-slot stub (`start_slot % 2 == 0` and `(start_slot + dur) % 2 == 1`): extend +1
         onto the clean 8th/beat boundary when free (never shrinking sustain), or trim -1 if overhanging
         by 1 slot past a beat boundary.
    """
    if divisions < 4 or beat_slots < 4 or not notes:
        return 0
    occupied: set[tuple[int, int]] = {(n.start_slot, n.pitch) for n in notes}
    cleaned = 0
    for n in notes:
        if n.dur < beat_slots + 1:
            continue
        if (n.start_slot % beat_slots) == (beat_slots - 1):
            nxt_st = n.start_slot + 1
            if (nxt_st, n.pitch) not in occupied:
                occupied.discard((n.start_slot, n.pitch))
                n.start_slot = nxt_st
                n.dur -= 1
                occupied.add((n.start_slot, n.pitch))
                cleaned += 1
        if n.dur >= beat_slots + 1 and (n.start_slot % 2) == 0 and ((n.start_slot + n.dur) % 2) == 1:
            end_sl = n.start_slot + n.dur
            if (end_sl, n.pitch) not in occupied:
                n.dur += 1
                cleaned += 1
            elif (end_sl % beat_slots) == 1:
                n.dur -= 1
                cleaned += 1
    return cleaned


def resolve_cross_hand_same_pitch_overlaps_notes(notes: list[RawNote]) -> int:
    """Prevent physically unplayable cross-hand same-pitch key overlaps on RawNotes.

    When one hand strikes pitch p at slot t while the opposite hand is still holding
    the same pitch p (start < t < end), truncate the earlier held note so end <= t.
    If both hands strike the exact same pitch at the exact same slot, keep RH and drop
    the LH duplicate.
    """
    from bisect import bisect_right

    fixed = 0
    # 1. Deduplicate exact same (start_slot, pitch) across opposite hands (keep RH)
    seen_rh: set[tuple[int, int]] = {(n.start_slot, n.pitch) for n in notes if n.hand == 1}
    deduped: list[RawNote] = []
    for n in notes:
        if n.hand == 2 and (n.start_slot, n.pitch) in seen_rh:
            fixed += 1
            continue
        deduped.append(n)
    if len(deduped) != len(notes):
        notes[:] = deduped

    # 2. Truncate held notes that extend past an opposite-hand strike of the same pitch
    onsets_by_hp: dict[tuple[int, int], list[int]] = {}
    for n in notes:
        onsets_by_hp.setdefault((n.hand, n.pitch), []).append(n.start_slot)
    for lst in onsets_by_hp.values():
        lst.sort()

    for n in notes:
        opp = 2 if n.hand == 1 else 1
        opp_onsets = onsets_by_hp.get((opp, n.pitch))
        if not opp_onsets:
            continue
        idx = bisect_right(opp_onsets, n.start_slot)
        if idx < len(opp_onsets):
            t_opp = opp_onsets[idx]
            if n.start_slot < t_opp < n.start_slot + n.dur:
                n.dur = max(1, t_opp - n.start_slot)
                fixed += 1
    return fixed


def resolve_cross_hand_same_pitch_overlaps_bars(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    start_bar: int,
    max_bar: int,
    bar_slots: int,
    pickup_start: int,
) -> int:
    """Eliminate cross-hand same-pitch overlaps introduced by chord max-duration packing or gap bridging.

    Must run right before reconcile_cross_bar_ties() so any broken incoming tie_stop
    automatically clears its matching outgoing tie_start in the preceding bar.
    """
    fixed = 0
    for b in range(start_bar, max_bar + 1):
        for _ in range(4):
            changed = False
            v1_rh, v2_rh = bar_voices.get((b, 1), ([], None))
            v1_lh, v2_lh = bar_voices.get((b, 2), ([], None))
            rh_lists = [v1_rh] + ([v2_rh] if v2_rh else [])
            lh_lists = [v1_lh] + ([v2_lh] if v2_lh else [])

            # Step A: Exact same-slot same-pitch collisions across hands
            rh_at_slot: dict[tuple[int, int], list[tuple[ChordEvent, BarSegment]]] = {}
            for ev_list in rh_lists:
                for ev in ev_list:
                    for seg in ev.segs:
                        rh_at_slot.setdefault((ev.slot, seg.pitch), []).append((ev, seg))
            lh_at_slot: dict[tuple[int, int], list[tuple[ChordEvent, BarSegment]]] = {}
            for ev_list in lh_lists:
                for ev in ev_list:
                    for seg in ev.segs:
                        lh_at_slot.setdefault((ev.slot, seg.pitch), []).append((ev, seg))

            drop_segs: set[int] = set()
            for key in set(rh_at_slot).intersection(lh_at_slot):
                rh_pairs = rh_at_slot[key]
                lh_pairs = lh_at_slot[key]
                rh_all_tied = all(seg.tie_stop for _, seg in rh_pairs)
                lh_all_tied = all(seg.tie_stop for _, seg in lh_pairs)
                if rh_all_tied and not lh_all_tied:
                    # Break incoming RH tie at this slot so LH can strike cleanly
                    for _, seg in rh_pairs:
                        drop_segs.add(id(seg))
                elif lh_all_tied and not rh_all_tied:
                    # Break incoming LH tie at this slot so RH can strike cleanly
                    for _, seg in lh_pairs:
                        drop_segs.add(id(seg))
                else:
                    # Both new attacks or both tied: keep RH, drop LH duplicate
                    for _, seg in lh_pairs:
                        drop_segs.add(id(seg))

            if drop_segs:
                for h_idx in (1, 2):
                    hv1, hv2 = bar_voices.get((b, h_idx), ([], None))
                    def _filter_evs(evs: list[ChordEvent]) -> list[ChordEvent]:
                        out: list[ChordEvent] = []
                        for ev in evs:
                            kept = [s for s in ev.segs if id(s) not in drop_segs]
                            if kept:
                                ev.segs = kept
                                out.append(ev)
                        return out
                    nhv1 = _filter_evs(list(hv1))
                    nhv2 = _filter_evs(list(hv2)) if hv2 else None
                    if nhv2 is not None and not nhv2:
                        nhv2 = None
                    bar_voices[(b, h_idx)] = (nhv1, nhv2)
                fixed += len(drop_segs)
                changed = True
                continue

            # Step B: Staggered overlaps (one hand holds pitch p across opposite hand's onset).
            # For multi-note chords where only a subset of pitches collide, split the colliding pitch(es)
            # into the opposite voice of the same hand when free on [ev.slot, cur_end) so non-colliding
            # chord tones keep their full duration without adding unnecessary visible rests.
            opp_slots: dict[int, dict[int, list[int]]] = {1: {}, 2: {}}
            for h_idx, ev_lists in ((1, rh_lists), (2, lh_lists)):
                for ev_list in ev_lists:
                    for ev in ev_list:
                        for seg in ev.segs:
                            opp_slots[h_idx].setdefault(seg.pitch, []).append(ev.slot)

            for h_idx in (1, 2):
                opp = 2 if h_idx == 1 else 1
                opp_map = opp_slots[opp]
                hv1, hv2 = bar_voices.get((b, h_idx), ([], None))
                hv1 = list(hv1)
                hv2_list = list(hv2) if hv2 else []
                hand_changed = False

                for v_role in (1, 2):
                    cur_v = hv1 if v_role == 1 else hv2_list
                    other_v = hv2_list if v_role == 1 else hv1
                    for idx_ev, ev in enumerate(list(cur_v)):
                        cur_end = ev.slot + ev.dur
                        seg_cuts: dict[int, int] = {}
                        for seg in ev.segs:
                            c_min = cur_end
                            for t_opp in opp_map.get(seg.pitch, ()):
                                if ev.slot < t_opp < c_min:
                                    c_min = t_opp
                            seg_cuts[id(seg)] = c_min

                        colliding = [s for s in ev.segs if seg_cuts[id(s)] < cur_end]
                        if not colliding:
                            continue
                        surviving = [s for s in ev.segs if seg_cuts[id(s)] == cur_end]
                        min_coll_cut = min(seg_cuts[id(s)] for s in colliding)

                        other_free = not any(
                            oe.slot < cur_end and (oe.slot + oe.dur) > ev.slot
                            for oe in other_v
                        )
                        if surviving and other_free:
                            coll_dur = max(1, min_coll_cut - ev.slot)
                            for s in colliding:
                                s.tie_start = False
                            ev_surv = ChordEvent(ev.slot, ev.dur, surviving)
                            ev_coll = ChordEvent(ev.slot, coll_dur, colliding)
                            avg_surv = sum(s.pitch for s in surviving) / float(len(surviving))
                            avg_coll = sum(s.pitch for s in colliding) / float(len(colliding))
                            upper_ev, lower_ev = (ev_surv, ev_coll) if avg_surv >= avg_coll else (ev_coll, ev_surv)
                            if v_role == 1:
                                hv1[idx_ev] = upper_ev
                                hv2_list.append(lower_ev)
                                hv2_list.sort(key=lambda x: x.slot)
                            else:
                                hv2_list[idx_ev] = lower_ev
                                hv1.append(upper_ev)
                                hv1.sort(key=lambda x: x.slot)
                            fixed += 1
                            hand_changed = True
                            changed = True
                            break
                        else:
                            ev.dur = max(1, min_coll_cut - ev.slot)
                            for seg in ev.segs:
                                seg.tie_start = False
                            fixed += 1
                            hand_changed = True
                            changed = True
                    if hand_changed:
                        break

                if hand_changed:
                    bar_voices[(b, h_idx)] = (hv1, hv2_list if hv2_list else None)

            if not changed:
                break
    return fixed

def enforce_tie_locked_cross_staff(
    bar_atoms_cache: dict[tuple[int, int], tuple[list[RenderedAtom], list[RenderedAtom]]],
    bar_display_staff: dict[tuple[int, int, int], int],
    start_bar: int,
    max_bar: int,
) -> int:
    """Lock bar_display_staff across every active tie chain so no tied note switches <staff> mid-tie."""
    locked = 0
    for st_native, v1_id, v2_id in ((1, 1, 2), (2, 5, 6)):
        for v_idx, v_id in ((0, v1_id), (1, v2_id)):
            open_tie_staff: dict[int, int] = {}
            for b in range(start_bar, max_bar + 1):
                pair = bar_atoms_cache.get((b, st_native))
                if not pair:
                    continue
                atoms_list = pair[v_idx]
                for a_idx, at in enumerate(atoms_list):
                    if at.is_rest or not at.pitches:
                        continue
                    key = (b, v_id, a_idx)
                    disp_st = bar_display_staff.get(key, st_native)
                    locked_st: int | None = None
                    for p_tup in at.pitches:
                        p_midi, t_stop = p_tup[0], p_tup[1]
                        if t_stop and p_midi in open_tie_staff:
                            locked_st = open_tie_staff[p_midi]
                            break
                    if locked_st is not None and disp_st != locked_st:
                        bar_display_staff[key] = locked_st
                        disp_st = locked_st
                        locked += 1
                    for p_tup in at.pitches:
                        p_midi, t_stop, t_start = p_tup[0], p_tup[1], p_tup[2]
                        if t_stop and not t_start:
                            open_tie_staff.pop(p_midi, None)
                        if t_start:
                            open_tie_staff[p_midi] = disp_st
    return locked


def reconcile_cross_bar_ties(
    bar_voices: dict[tuple[int, int], tuple[list[ChordEvent], list[ChordEvent] | None]],
    start_bar: int,
    max_bar: int,
    bar_slots: int,
    pickup_start: int,
) -> None:
    """Guarantee zero orphaned or cross-voice cross-bar tie_start/tie_stop pairs."""

    def _try_move_seg_between_voices(
        src_list: list[ChordEvent],
        dst_list: list[ChordEvent],
        ev: ChordEvent,
        seg: BarSegment,
        allow_empty_src: bool,
    ) -> bool:
        if not allow_empty_src and len(src_list) == 1 and len(ev.segs) == 1:
            return False
        same_span_ev: ChordEvent | None = None
        for dev in dst_list:
            if dev.slot == ev.slot and dev.dur == ev.dur:
                if any(ds.pitch == seg.pitch for ds in dev.segs):
                    return False
                same_span_ev = dev
                break
            if not (dev.slot + dev.dur <= ev.slot or ev.slot + ev.dur <= dev.slot):
                return False
        if same_span_ev is not None:
            same_span_ev.segs.append(seg)
            same_span_ev.segs.sort(key=lambda s: s.pitch)
        else:
            # Never split a lone 1-slot (16th/32nd) segment into an isolated voice event
            # where it would become an unbeamed spurious short note.
            if ev.dur <= 1 and not any(
                dev.slot + dev.dur == ev.slot or ev.slot + ev.dur == dev.slot
                for dev in dst_list
            ):
                return False
            dst_list.append(ChordEvent(slot=ev.slot, dur=ev.dur, segs=[seg]))
            dst_list.sort(key=lambda e: e.slot)
        ev.segs.remove(seg)
        if not ev.segs:
            src_list.remove(ev)
        return True

    for staff in (1, 2):
        # Track outgoing ties strictly per (voice_idx, pitch) where voice_idx 0=v1, 1=v2
        prev_outgoing: set[tuple[int, int]] = set()
        for b in range(start_bar, max_bar + 1):
            bar_len = (bar_slots - pickup_start) if b == 0 else bar_slots
            v1_raw, v2_raw = bar_voices.get((b, staff), ([], None))
            v1: list[ChordEvent] = list(v1_raw)
            v2_list: list[ChordEvent] = list(v2_raw) if v2_raw else []

            # 0. Cross-voice alignment: if bar b has a tie_stop at slot 0 in cur_v_idx whose
            #    pitch has an outgoing tie_start in the opposite voice of bar b-1, align voices
            #    (either moving bar b's tie_stop to prev_v_idx, or moving bar b-1's tie_start
            #    to cur_v_idx when free/mergeable without breaking chained ties or emptying v1).
            if b > start_bar and prev_outgoing:
                prev_bar_len = (bar_slots - pickup_start) if (b - 1) == 0 else bar_slots
                for cur_v_idx in (0, 1):
                    src_list = v1 if cur_v_idx == 0 else v2_list
                    dst_list = v2_list if cur_v_idx == 0 else v1
                    opp_v_idx = 1 - cur_v_idx
                    for ev in list(src_list):
                        if ev.slot != 0:
                            continue
                        for seg in list(ev.segs):
                            if not seg.tie_stop:
                                continue
                            if (cur_v_idx, seg.pitch) in prev_outgoing:
                                continue
                            if (opp_v_idx, seg.pitch) not in prev_outgoing:
                                continue
                            # Option (a): move bar b's tie_stop segment into opp_v_idx
                            if _try_move_seg_between_voices(
                                src_list, dst_list, ev, seg, allow_empty_src=(cur_v_idx == 1)
                            ):
                                continue
                            # Option (b): move bar b-1's outgoing tie_start into cur_v_idx
                            pv1_raw, pv2_raw = bar_voices.get((b - 1, staff), ([], None))
                            pv1 = list(pv1_raw)
                            pv2_list = list(pv2_raw) if pv2_raw else []
                            p_src = pv1 if opp_v_idx == 0 else pv2_list
                            p_dst = pv2_list if opp_v_idx == 0 else pv1
                            moved_prev = False
                            for pev in list(p_src):
                                if pev.slot + pev.dur != prev_bar_len:
                                    continue
                                for pseg in list(pev.segs):
                                    if (
                                        pseg.pitch == seg.pitch
                                        and pseg.tie_start
                                        and not pseg.tie_stop
                                    ):
                                        if _try_move_seg_between_voices(
                                            p_src, p_dst, pev, pseg, allow_empty_src=(opp_v_idx == 1)
                                        ):
                                            moved_prev = True
                                            break
                                if moved_prev:
                                    break
                            if moved_prev:
                                bar_voices[(b - 1, staff)] = (pv1, pv2_list if pv2_list else None)
                                prev_outgoing.discard((opp_v_idx, seg.pitch))
                                prev_outgoing.add((cur_v_idx, seg.pitch))

            # 1. Prune any orphan or still-cross-voice tie_stop not backed by same-voice outgoing tie_start
            #    (Never strip tie_stop=False, which would fabricate a phantom re-struck note!)
            matched_incoming: set[tuple[int, int]] = set()

            def _prune_orphan_stops(ev_list: list[ChordEvent], v_idx: int) -> list[ChordEvent]:
                cleaned: list[ChordEvent] = []
                for ev in ev_list:
                    kept_segs: list[BarSegment] = []
                    for seg in ev.segs:
                        if seg.tie_stop:
                            if ev.slot == 0 and (v_idx, seg.pitch) in prev_outgoing:
                                matched_incoming.add((v_idx, seg.pitch))
                                kept_segs.append(seg)
                            # else: drop orphan continuation tail rather than turning it into a new attack
                        else:
                            kept_segs.append(seg)
                    if kept_segs:
                        ev.segs = kept_segs
                        cleaned.append(ev)
                return cleaned

            v1 = _prune_orphan_stops(v1, 0)
            v2_list = _prune_orphan_stops(v2_list, 1)
            if not v1 and v2_list and not any(seg.tie_stop for ev in v2_list for seg in ev.segs):
                v1, v2_list = v2_list, []
            v2 = v2_list if v2_list else None
            bar_voices[(b, staff)] = (v1, v2)

            # 2. If bar b-1 emitted a tie_start whose (voice, pitch) vanished in bar b, clear it retroactively
            unmatched_prev = prev_outgoing - matched_incoming
            if unmatched_prev and b > start_bar:
                pv1, pv2 = bar_voices.get((b - 1, staff), ([], None))
                for pv_idx, pev_list in ((0, list(pv1)), (1, list(pv2) if pv2 else [])):
                    for pev in pev_list:
                        for pseg in pev.segs:
                            if (pv_idx, pseg.pitch) in unmatched_prev and pseg.tie_start:
                                pseg.tie_start = False

            # 3. Record (voice_idx, pitch) pairs that genuinely reach bar_len with tie_start=True
            cur_outgoing: set[tuple[int, int]] = set()
            for v_idx, ev_list in ((0, v1), (1, v2 if v2 else [])):
                for ev in ev_list:
                    reaches_end = (ev.slot + ev.dur == bar_len)
                    for seg in ev.segs:
                        if seg.tie_start and not reaches_end:
                            seg.tie_start = False
                        elif seg.tie_start and reaches_end:
                            cur_outgoing.add((v_idx, seg.pitch))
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
    opp_hand_pitch_slots: dict[int, set[int]] | None = None,
) -> list[RenderedAtom]:
    if not events:
        return []
    covered = {s for oe in (other or []) for s in range(oe.slot, oe.slot + oe.dur)}
    atoms: list[RenderedAtom] = []
    cur = 0
    for ev_idx, ev in enumerate(events):
        eff_dur = ev.dur
        if divisions == 4:
            next_slot = events[ev_idx + 1].slot if (ev_idx + 1 < len(events)) else bar_len
            prev_end = (events[ev_idx - 1].slot + events[ev_idx - 1].dur) if ev_idx > 0 else -1
            has_out_tie = any(s.tie_start for s in ev.segs)
            if (not has_out_tie) and ev.slot % 2 == 0 and (ev.slot + eff_dur) < next_slot:
                ext_slot = ev.slot + eff_dur
                opp_blocks_ext = bool(
                    opp_hand_pitch_slots
                    and any(ext_slot in opp_hand_pitch_slots.get(s.pitch, ()) for s in ev.segs)
                )
                if not opp_blocks_ext:
                    # Rule S3-A: absorb trailing 16th tie before a rest (e.g., dur=5 -> 6 dotted quarter)
                    if eff_dur >= 3 and eff_dur % 2 == 1 and ((ev.slot + eff_dur) % beat_slots != 0):
                        eff_dur += 1
                    # Rule S3-B: extend isolated even-slot 16th note followed by rest to an 8th note
                    elif eff_dur == 1 and prev_end < ev.slot and (ev.slot + 2) <= next_slot:
                        eff_dur = 2
        if ev.slot > cur:
            for ps, pd, pt, pdot, ptup in split_duration(cur, ev.slot - cur, True, divisions, beat_slots):
                hide = hide_all_rests or (other is not None and all(s in covered for s in range(ps, ps + pd)))
                atoms.append(RenderedAtom(ps, pd, pt, pdot, True, not hide, [], tuplet=ptup))
        pieces = split_duration(ev.slot, eff_dur, False, divisions, beat_slots)
        has_trill_seg = any(s.trill_mark for s in ev.segs)
        wavy_modes = [s.trill_wavy for s in ev.segs if s.trill_wavy]
        seg_wavy = wavy_modes[0] if wavy_modes else None
        for idx, (ps, pd, pt, pdot, ptup) in enumerate(pieces):
            is_f, is_l = (idx == 0), (idx == len(pieces) - 1)
            ev_span = (max(s.pitch for s in ev.segs) - min(s.pitch for s in ev.segs)) if len(ev.segs) >= 2 else 0
            plist = []
            for seg in ev.segs:
                t_stop = seg.tie_stop if is_f else True
                t_start = True if not is_l else (seg.tie_start if ev.slot + eff_dur == bar_len else False)
                plist.append((seg.pitch, t_stop, t_start, (seg.arpeggiate or ev_span > 12) and is_f))
            at_trill = has_trill_seg and is_f
            at_wavy = None
            if seg_wavy == "both":
                at_wavy = "both" if (is_f and is_l) else ("start" if is_f else ("stop" if is_l else None))
            elif seg_wavy == "start" and is_f:
                at_wavy = "start"
            elif seg_wavy == "stop" and is_l:
                at_wavy = "stop"
            atoms.append(
                RenderedAtom(ps, pd, pt, pdot, False, True, plist, tuplet=ptup, trill_mark=at_trill, trill_wavy=at_wavy)
            )
        cur = ev.slot + eff_dur
    if cur < bar_len:
        for ps, pd, pt, pdot, ptup in split_duration(cur, bar_len - cur, True, divisions, beat_slots):
            hide = hide_all_rests or (other is not None and all(s in covered for s in range(ps, ps + pd)))
            atoms.append(RenderedAtom(ps, pd, pt, pdot, True, not hide, [], tuplet=ptup))

    beamable = {"eighth", "16th"}
    if divisions == 4 and beam_group_slots >= 4 and len(atoms) >= 2:
        # Rule S3-C: when an isolated odd-slot 16th is immediately followed by a quarter (dur=4)
        # inside the same beam group (e.g., 6/8 beat: 16th-rest, 16th, quarter), split the quarter
        # into two tied eighths so the 16th beams cleanly across the beat.
        rebuilt_atoms: list[RenderedAtom] = []
        i_at = 0
        while i_at < len(atoms):
            at = atoms[i_at]
            rebuilt_atoms.append(at)
            if (
                (not at.is_rest)
                and at.type_str == "16th"
                and at.dur == 1
                and (at.slot % 2 == 1)
                and (i_at + 1 < len(atoms))
            ):
                prev_at = rebuilt_atoms[-2] if len(rebuilt_atoms) >= 2 else None
                has_beamable_prev = (
                    prev_at is not None
                    and (not prev_at.is_rest)
                    and (prev_at.type_str in beamable)
                    and (prev_at.slot // beam_group_slots == at.slot // beam_group_slots)
                    and (prev_at.slot + prev_at.dur == at.slot)
                )
                nxt = atoms[i_at + 1]
                same_grp = (
                    (nxt.slot // beam_group_slots == at.slot // beam_group_slots)
                    and ((nxt.slot + nxt.dur - 1) // beam_group_slots == at.slot // beam_group_slots)
                )
                if (
                    (not has_beamable_prev)
                    and (not nxt.is_rest)
                    and nxt.type_str == "quarter"
                    and nxt.dur == 4
                    and (not nxt.dotted)
                    and nxt.tuplet is None
                    and nxt.slot == at.slot + 1
                    and same_grp
                ):
                    p1 = [(p, t_stop, True, arp) for (p, t_stop, _t_start, arp) in nxt.pitches]
                    p2 = [(p, True, t_start, False) for (p, _t_stop, t_start, _arp) in nxt.pitches]
                    rebuilt_atoms.append(RenderedAtom(nxt.slot, 2, "eighth", False, False, True, p1))
                    rebuilt_atoms.append(RenderedAtom(nxt.slot + 2, 2, "eighth", False, False, True, p2))
                    i_at += 2
                    continue
            i_at += 1
        atoms = rebuilt_atoms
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
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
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
    ap.add_argument("--max-pedal-changes-per-bar", type=int, default=None, help="Optional max pedal changes per bar (default: profile or 1)")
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
    if should_condense_trill_runs(profile):
        n_trill_runs = condense_trill_runs_to_ornaments(notes, divisions=divisions)
        if n_trill_runs:
            print(f"Stage 3 trill notation: condensed {n_trill_runs} rapid trill run(s) into `tr` ornaments")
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
    snap_sustained_16th_tie_stubs(notes, divisions=divisions, beat_slots=beat_slots)
    n_ch_notes = resolve_cross_hand_same_pitch_overlaps_notes(notes)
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
    max_ped_chg = int(args.max_pedal_changes_per_bar) if args.max_pedal_changes_per_bar is not None else int(eng_cfg.get("max_pedal_changes_per_bar", 1))
    harm_change_slots = detect_harmony_change_slots(
        notes=notes,
        bar_slots=bar_slots,
        bar1_slot=bar1_slot,
        pickup_start=pickup_start,
        beat_slots=beat_slots,
    )
    bar_pedal_events, pedal_stats = plan_bar_pedal_directions(
        pedal_spans_slots=pedal_spans_slots,
        start_bar=start_bar,
        max_bar=max_bar,
        bar_slots=bar_slots,
        bar1_slot=bar1_slot,
        pickup_start=pickup_start,
        beat_slots=beat_slots,
        pedal_style=pedal_style,
        max_changes_per_bar=max_ped_chg,
        harmony_change_slots=harm_change_slots,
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
    n_ch_bars = resolve_cross_hand_same_pitch_overlaps_bars(bar_voices, start_bar, max_bar, bar_slots, pickup_start)
    if n_ch_notes or n_ch_bars:
        print(f"Stage 3 cross-hand playability: resolved {n_ch_notes} note-level and {n_ch_bars} bar-level same-pitch overlaps")
    n_span_fixed = enforce_max_single_hand_chord_span(
        bar_voices, start_bar, max_bar, impossible_span=max(16, int(eng_cfg.get("max_hand_span", 12)) + 4), max_hand_span=int(eng_cfg.get("max_hand_span", 12))
    )
    if n_span_fixed:
        print(f"Stage 3 chord-span playability: resolved {n_span_fixed} impossible >16st single-hand chord(s)")
    n_ch_bars_post = resolve_cross_hand_same_pitch_overlaps_bars(bar_voices, start_bar, max_bar, bar_slots, pickup_start)
    if n_ch_bars_post:
        print(f"Stage 3 post-span cross-hand guard: resolved {n_ch_bars_post} additional same-pitch overlap(s)")
    reconcile_cross_bar_ties(bar_voices, start_bar, max_bar, bar_slots, pickup_start)
    min_hold_beats = max(
        float(2 * args.beats_per_bar),
        float(eng_cfg.get("min_clef_hold_beats", int(eng_cfg.get("min_clef_hold_bars", 2)) * args.beats_per_bar)),
    )
    rh_clef_map = plan_staff_clefs(
        bar_voices, staff=1, start_bar=start_bar, max_bar=max_bar, pc_table=pc_table,
        bar_slots=bar_slots, beat_slots=beat_slots, default_clef="G", min_hold_beats=min_hold_beats,
        barline_only=True,
    )
    lh_clef_map = plan_staff_clefs(
        bar_voices, staff=2, start_bar=start_bar, max_bar=max_bar, pc_table=pc_table,
        bar_slots=bar_slots, beat_slots=beat_slots, default_clef="F", min_hold_beats=min_hold_beats,
        barline_only=True,
    )

    def _clef_at(cmap: dict[tuple[int, int], str], bar_n: int, sl: int, fallback: str) -> str:
        bs = (sl // max(1, beat_slots)) * max(1, beat_slots)
        if (bar_n, bs) in cmap:
            return cmap[(bar_n, bs)]
        cands = [s for (bb, s) in cmap if bb == bar_n and s <= sl]
        return cmap[(bar_n, max(cands))] if cands else cmap.get((bar_n, 0), fallback)

    # Pre-build all voice atoms across bars so cross-staff DP, cross-bar 8va/8vb & pedal anchors can be planned globally
    bar_atoms_cache: dict[tuple[int, int], tuple[list[RenderedAtom], list[RenderedAtom]]] = {}
    bar_display_staff: dict[tuple[int, int, int], int] = {}
    bar_lengths_map: dict[int, int] = {}
    staff2_onsets_by_bar: dict[int, list[int]] = {}

    # Pass 1: Build atoms & collect per-hand onset/sounding maps for opposite-hand collision awareness
    hand_onsets: dict[int, dict[tuple[int, int], list[int]]] = {1: {}, 2: {}}
    hand_sounding: dict[int, dict[int, list[tuple[int, int, int]]]] = {1: {}, 2: {}}
    voice_items: dict[tuple[int, int], list[tuple[int, int, int, list[int]]]] = {
        (1, 1): [], (1, 2): [], (2, 5): [], (2, 6): [],
    }
    voice_item_keys: dict[tuple[int, int], list[tuple[int, int, int]]] = {
        (1, 1): [], (1, 2): [], (2, 5): [], (2, 6): [],
    }

    for b in range(start_bar, max_bar + 1):
        bar_len_b = (bar_slots - pickup_start) if b == 0 else bar_slots
        bar_lengths_map[b] = bar_len_b
        for st_native, v1_id, v2_id in ((1, 1, 2), (2, 5, 6)):
            v1_evs, v2_evs = bar_voices[(b, st_native)]
            opp_v1, opp_v2 = bar_voices[(b, 2 if st_native == 1 else 1)]
            opp_pslots: dict[int, set[int]] = {}
            for oev in list(opp_v1) + (list(opp_v2) if opp_v2 else []):
                for oseg in oev.segs:
                    opp_pslots.setdefault(oseg.pitch, set()).update(range(oev.slot, oev.slot + oev.dur))
            v1_at = build_voice_atoms(v1_evs, bar_len_b, v2_evs, divisions, beat_slots, beam_group_slots, opp_hand_pitch_slots=opp_pslots) if v1_evs else []
            v2_at = build_voice_atoms(v2_evs, bar_len_b, v1_evs, divisions, beat_slots, beam_group_slots, hide_all_rests=True, opp_hand_pitch_slots=opp_pslots) if v2_evs else []
            bar_atoms_cache[(b, st_native)] = (v1_at, v2_at)
            for v_id, atoms_list in ((v1_id, v1_at), (v2_id, v2_at)):
                for a_idx, at in enumerate(atoms_list):
                    bar_display_staff[(b, v_id, a_idx)] = st_native
                    if not at.is_rest and at.pitches:
                        ps = [p[0] for p in at.pitches]
                        hand_onsets[st_native].setdefault((b, at.slot), []).extend(ps)
                        for p_midi in ps:
                            hand_sounding[st_native].setdefault(b, []).append((at.slot, at.slot + at.dur, p_midi))
                        voice_items[(st_native, v_id)].append((b, at.slot, at.dur, ps))
                        voice_item_keys[(st_native, v_id)].append((b, v_id, a_idx))

    # Pass 2: Phrase-level cost-function DP for cross-staff placement (aware of opposite hand collisions)
    for st_native, v_id in ((1, 1), (1, 2), (2, 5), (2, 6)):
        opp_st = 2 if st_native == 1 else 1
        items_v = voice_items[(st_native, v_id)]
        if not items_v:
            continue
        chosen_st = plan_cross_staff_dp(
            items=items_v,
            native_staff=st_native,
            rh_clef_map=rh_clef_map,
            lh_clef_map=lh_clef_map,
            bar_slots=bar_slots,
            beat_slots=beat_slots,
            beam_group_slots=beam_group_slots,
            pc_table=pc_table,
            opp_onset_map=hand_onsets[opp_st],
            opp_sounding_by_bar=hand_sounding[opp_st],
        )
        for key_bva, disp_st in zip(voice_item_keys[(st_native, v_id)], chosen_st):
            bar_display_staff[key_bva] = disp_st

    # Pass 2b: Tie-locked cross-staff invariant — a tied note chain must never switch <staff>
    # mid-tie (otherwise eval_gate_runner's (staff, pitch) tie matcher & engraving renderers see
    # an unclosed tie_start on the old staff and an orphan tie_stop on the new staff).
    enforce_tie_locked_cross_staff(bar_atoms_cache, bar_display_staff, start_bar, max_bar)
    n_xvoice_arp = mark_cross_voice_arpeggiate_atoms(
        bar_atoms_cache,
        bar_display_staff,
        start_bar,
        max_bar,
        max_hand_span=int(eng_cfg.get("max_hand_span", 12)),
        impossible_span=max(16, int(eng_cfg.get("max_hand_span", 12)) + 4),
    )
    if n_xvoice_arp:
        print(f"Stage 3 cross-voice span guard: marked {n_xvoice_arp} >12st chord(s) with <arpeggiate/>")

    # Pass 3: Collect real pitched note onsets on Staff 1 & Staff 2 for renderer-safe pedal anchoring,
    #         tied-note spans for tie-locked 8va/8vb planning, and precise V2 conflict flags per bar & staff.
    staff1_onsets_by_bar: dict[int, list[int]] = {}
    bar_pedal_voice: dict[tuple[int, int], int] = {}
    v2_bar_conflicts: dict[tuple[int, int], tuple[bool, bool]] = {}
    tied_spans_by_bar_staff: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for b in range(start_bar, max_bar + 1):
        voice_ons: dict[tuple[int, int], list[int]] = {(1, 1): [], (1, 2): [], (2, 5): [], (2, 6): []}
        v2_notes_on_staff: dict[int, list[tuple[int, str]]] = {1: [], 2: []}
        for st_native, v1_id, v2_id in ((1, 1, 2), (2, 5, 6)):
            v1_at, v2_at = bar_atoms_cache[(b, st_native)]
            for v_id, atoms_list in ((v1_id, v1_at), (v2_id, v2_at)):
                for a_idx, at in enumerate(atoms_list):
                    disp_st = bar_display_staff.get((b, v_id, a_idx), st_native)
                    if not at.is_rest and at.pitches:
                        if (disp_st, v_id) in voice_ons:
                            voice_ons[(disp_st, v_id)].append(at.slot)
                        # Track active tie spans so 8va/8vb never toggles mid-tie
                        if any(p[1] or p[2] for p in at.pitches):
                            tied_spans_by_bar_staff.setdefault((b, disp_st), []).append((at.slot, at.slot + at.dur))
                    if v_id in (2, 6) and not at.is_rest and at.pitches:
                        c_rh = _clef_at(rh_clef_map, b, at.slot, "G")
                        c_lh = _clef_at(lh_clef_map, b, at.slot, "F")
                        disp_clef = c_rh if disp_st == 1 else c_lh
                        for p_tup in at.pitches:
                            v2_notes_on_staff[disp_st].append((p_tup[0], disp_clef))
        n_ped_b = len(bar_pedal_events.get(b, []))
        for st_k, v_prim, v_sec in ((1, 1, 2), (2, 5, 6)):
            o_prim = sorted(set(voice_ons[(st_k, v_prim)]))
            o_sec = sorted(set(voice_ons[(st_k, v_sec)]))
            if len(o_prim) >= max(1, n_ped_b) or len(o_prim) >= len(o_sec):
                chosen_v, chosen_ons = v_prim, o_prim
            else:
                chosen_v, chosen_ons = v_sec, o_sec
            bar_pedal_voice[(b, st_k)] = chosen_v
            if st_k == 1:
                staff1_onsets_by_bar[b] = chosen_ons
            else:
                staff2_onsets_by_bar[b] = chosen_ons
        for dst in (1, 2):
            v2_8va = any(
                count_ledger_lines(p, pc_table, "G", octave_shift_diatonic=-7)[1] > 2
                for p, c in v2_notes_on_staff[dst] if c == "G"
            )
            v2_8vb = any(
                count_ledger_lines(p, pc_table, "F", octave_shift_diatonic=7)[1] > 2
                for p, c in v2_notes_on_staff[dst] if c == "F"
            )
            v2_bar_conflicts[(b, dst)] = (v2_8va, v2_8vb)

    aligned_bar_pedal_events = align_pedal_events_to_staff_anchors(
        bar_pedal_events=bar_pedal_events,
        staff2_onsets_by_bar=staff2_onsets_by_bar,
        bar_lengths=bar_lengths_map,
        start_bar=start_bar,
        max_bar=max_bar,
        staff1_onsets_by_bar=staff1_onsets_by_bar,
    )

    staff1_raw: list[tuple[int, int, int, int, list[int], str, tuple[bool, bool], tuple[bool, bool]]] = []
    staff2_raw: list[tuple[int, int, int, int, list[int], str, tuple[bool, bool], tuple[bool, bool]]] = []
    for b in range(start_bar, max_bar + 1):
        for st_native, v1_id, v2_id in ((1, 1, 2), (2, 5, 6)):
            v1_at, v2_at = bar_atoms_cache[(b, st_native)]
            for v_id, atoms_list in ((v1_id, v1_at), (v2_id, v2_at)):
                for a_idx, at in enumerate(atoms_list):
                    if at.is_rest or not at.pitches:
                        continue
                    disp_st = bar_display_staff.get((b, v_id, a_idx), st_native)
                    ps = [p[0] for p in at.pitches]
                    c_rh = _clef_at(rh_clef_map, b, at.slot, "G")
                    c_lh = _clef_at(lh_clef_map, b, at.slot, "F")
                    disp_clef = c_rh if disp_st == 1 else c_lh
                    v2_conf = v2_bar_conflicts.get((b, disp_st), (False, False))
                    is_tstop = any(p[1] for p in at.pitches)
                    spans_here = tied_spans_by_bar_staff.get((b, disp_st), [])
                    in_tspan = is_tstop or any(s0 < at.slot < e0 for (s0, e0) in spans_here)
                    tie_lock = (in_tspan, is_tstop)
                    if disp_st == 1:
                        staff1_raw.append((b, at.slot, v_id, a_idx, ps, disp_clef, v2_conf, tie_lock))
                    else:
                        staff2_raw.append((b, at.slot, v_id, a_idx, ps, disp_clef, v2_conf, tie_lock))
    # PR #42: Sort in exact MusicXML document emission order (bar, voice_id, atom_idx)
    # so <octave-shift> start/stop pairs never leak across <backup> voice boundaries.
    staff1_raw.sort(key=lambda x: (x[0], x[2], x[3]))
    staff2_raw.sort(key=lambda x: (x[0], x[2], x[3]))
    staff1_tl = [(b, v_id, a_idx, ps, dc, vc, tl) for (b, _sl, v_id, a_idx, ps, dc, vc, tl) in staff1_raw]
    staff2_tl = [(b, v_id, a_idx, ps, dc, vc, tl) for (b, _sl, v_id, a_idx, ps, dc, vc, tl) in staff2_raw]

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

        # 4-bar systems; let MuseScore/Verovio auto-paginate vertically (avoid orphan 1-system pages)
        if b == start_bar:
            pr = ET.SubElement(m_el, "print")
            ET.SubElement(ET.SubElement(pr, "system-layout"), "top-system-distance").text = "165"
            ET.SubElement(ET.SubElement(pr, "staff-layout", number="2"), "staff-distance").text = "82"
        elif (b - 1) % 4 == 0 and b > 1 and (max_bar - b >= 2):
            sys_count += 1
            pr = ET.SubElement(m_el, "print")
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

        # Prepare inline <pedal> map keyed by (voice, slot, staff) so Verovio anchors every pedal to its exact <note>
        bar_peds_raw = list(aligned_bar_pedal_events.get(b, []))
        inline_peds: dict[tuple[int, int, int], list[tuple[str, int, int]]] = {}
        for p_sl, ptype, p_off, p_staff in bar_peds_raw:
            pv = bar_pedal_voice.get((b, int(p_staff)), 1 if int(p_staff) == 1 else 5)
            inline_peds.setdefault((pv, int(p_sl), int(p_staff)), []).append((ptype, int(p_off), int(p_staff)))
        emitted_inline_peds = 0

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
                nonlocal prev_rh_clef, prev_lh_clef, emitted_inline_peds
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
                    if not at.is_rest:
                        pkey = (voice, at.slot, disp_st)
                        if pkey in inline_peds:
                            for ptype, p_off, p_staff in inline_peds.pop(pkey):
                                # Emit explicit stop+start pairs instead of type="change" for Verovio 6.4.1 & MuseScore compatibility
                                emit_types = ("stop", "start") if ptype == "change" else (ptype,)
                                for etype in emit_types:
                                    dp = ET.SubElement(m_el, "direction", placement="below")
                                    dt = ET.SubElement(dp, "direction-type")
                                    ET.SubElement(dt, "pedal", type=etype, line="yes")
                                    if p_off:
                                        ET.SubElement(dp, "offset").text = str(int(p_off))
                                    ET.SubElement(dp, "staff").text = str(int(p_staff))
                                    emitted_inline_peds += 1
                    if akey in oct_starts_all:
                        otok = oct_starts_all[akey]
                        otype = "down" if otok.startswith("down") else "up"
                        osize = "15" if otok.endswith("15") else "8"
                        odir = ET.SubElement(m_el, "direction", placement=("above" if otype == "down" else "below"))
                        ET.SubElement(ET.SubElement(odir, "direction-type"), "octave-shift", type=otype, size=osize)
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
                            is_top_chord_note = (idx == len(at.pitches) - 1)
                            emit_trill = bool(at.trill_mark and is_top_chord_note)
                            emit_wavy = at.trill_wavy if is_top_chord_note else None
                            if ts or te or arp or tup_start or tup_stop or emit_trill or emit_wavy:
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
                                if emit_trill or emit_wavy:
                                    orns = ET.SubElement(nts, "ornaments")
                                    if emit_trill:
                                        ET.SubElement(orns, "trill-mark")
                                    if emit_wavy == "both":
                                        ET.SubElement(orns, "wavy-line", type="start", number="1")
                                        ET.SubElement(orns, "wavy-line", type="stop", number="1")
                                    elif emit_wavy in ("start", "stop"):
                                        ET.SubElement(orns, "wavy-line", type=emit_wavy, number="1")
                    if akey in oct_stops_all:
                        stok = oct_stops_all[akey]
                        osize = "15" if stok.endswith("15") else "8"
                        odir_s = ET.SubElement(m_el, "direction", placement="above")
                        ET.SubElement(ET.SubElement(odir_s, "direction-type"), "octave-shift", type="stop", size=osize)
                        ET.SubElement(odir_s, "staff").text = str(disp_st)

            v1_atoms, v2_atoms = bar_atoms_cache[(b, staff)]
            if v1_atoms:
                write_atoms(v1_atoms, v_id1, "up" if v2_atoms else None)
                if v2_atoms:
                    ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_len)
                    write_atoms(v2_atoms, v_id2, "down")
            elif v2_atoms:
                write_atoms(v2_atoms, v_id2, "down")

        emit_staff(rh_v1, rh_v2, 1, 1, 2)
        ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_len)
        emit_staff(lh_v1, lh_v2, 2, 5, 6)

        # Fallback <backup>/<forward> emission ONLY for any remaining pedals in completely silent bars
        leftover_peds: list[tuple[int, str, int, int]] = []
        for (_pv, p_sl, _pst), ev_list in sorted(inline_peds.items(), key=lambda kv: kv[0][1]):
            for ptype, p_off, p_staff in ev_list:
                leftover_peds.append((p_sl, ptype, p_off, p_staff))
        if leftover_peds:
            ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_len)
            ped_cursor = 0
            for p_sl, ptype, p_off, p_staff in leftover_peds:
                target = max(0, min(bar_len, int(p_sl)))
                if target > ped_cursor:
                    ET.SubElement(ET.SubElement(m_el, "forward"), "duration").text = str(target - ped_cursor)
                    ped_cursor = target
                emit_types = ("stop", "start") if ptype == "change" else (ptype,)
                for etype in emit_types:
                    dp = ET.SubElement(m_el, "direction", placement="below")
                    dt = ET.SubElement(dp, "direction-type")
                    ET.SubElement(dt, "pedal", type=etype, line="yes")
                    if p_off:
                        ET.SubElement(dp, "offset").text = str(int(p_off))
                    ET.SubElement(dp, "staff").text = str(int(p_staff))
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
            print(
                f"[WARN] MuseScore 4 binary not found; skipping PDF export (MusicXML written to {out_xml}). "
                "Install MuseScore 4, pass --musescore, or set MUSCRIPTOR_MUSESCORE to render PDF."
            )
        else:
            out_pdf = Path(args.out_pdf)
            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run([ms, "-o", str(out_pdf), str(out_xml)], capture_output=True, text=True, timeout=120)
            if proc.returncode != 0 or not out_pdf.is_file():
                raise RuntimeError(f"MuseScore failed: {proc.stderr or proc.stdout}")
            print(f"Stage 3 PDF rendered: {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()