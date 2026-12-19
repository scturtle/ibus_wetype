"""Beam sources, quotas and pruning."""

import math
import struct
from dataclasses import dataclass, replace
from itertools import islice

from .ltr import _f32 as f
from .parameters import Parameters
from .pathscore import Edge, PathState


@dataclass(frozen=True)
class ColumnPath:
    """Supplied full string (+0x78 along the chain, with any native spaces).

    trace is opaque; equal text must not destroy alternative segmentations.
    """
    state: PathState
    text: str
    trace: object = None

    @property
    def beam(self):
        return self.state.beam


@dataclass(frozen=True)
class Column:
    count: int
    flag19: bool
    flag18: bool = False

    @classmethod
    def saved(cls, count, width, *, flag18):
        # 0x18059b51a..563: after any optional filtering. Not just count < width.
        return cls(count, count != width, flag18)


@dataclass(frozen=True)
class Source:
    """One edge descriptor, in native visitation order, not a word candidate.

    available is the iterator result *after* any lookup/filter. For nonzero
    field10 it means 0x1802a6130 returned an entry; supply its +0x3c too.
    field28 is the pair of flags at +0x28/29, codes the edge's uint16 list.
    """
    column: int
    edge: Edge
    field10: int
    field28: int
    flag84: bool
    codes: tuple
    available: bool
    entry3c: int | None = None

    @classmethod
    def pinyin(cls, column, records, *, codes, available):
        """0x1802a4ad0 / 0x1802a4d20 -> 0x1802a69b0, before later flag overrides."""
        codes = tuple(codes)
        if any(type(code) is not int or not 0 <= code <= 0xffff for code in codes):
            raise ValueError('expected uint16 dictionary codes')
        edge = Edge.from_records(records)
        c = edge.counts
        flag84 = bool(c[1] and not c[0] and not any(c[2:9]))
        field28 = 0x101 if any(128 <= code <= 255 for code in codes) else 0
        return cls(column, edge, 0, field28, flag84, codes, available)


def route_sources(sources, history, *, beam_start):
    """0x180599860..599d6e. Return four sets of source indices and column +0x18.

    These are inputs to four heap builders, NOT the already ranked streams
    accepted by select(). Neither edge type nor flags are guessed from keys.
    """
    groups = {name: [] for name in ('split', 'completion', 'related', 'basic')}
    flag18 = start_hit = False
    for i, src in enumerate(sources):
        if src.column < 0 or not 0 <= src.field28 <= 0xffff:
            raise ValueError('invalid source column or flags')
        parent = history[src.column]
        if not parent.count or not src.available:
            continue
        if src.field10:
            if src.entry3c is None:
                raise ValueError('expected English entry field3c')
            if src.entry3c != 130:
                groups['completion'].append(i)
            continue
        clean = src.edge.clean
        linked = clean and parent.flag18
        if src.field28 >> 8 and src.field28 & 255:
            if not clean:
                continue
            groups['related'].append(i)
        elif not src.column and not clean and (src.flag84 or 10 in src.codes):
            groups['split'].append(i)
        elif src.column == beam_start or not start_hit or linked:
            groups['basic'].append(i)
        # 0x180595370: these are accumulated on iterator hit, before pruning.
        flag18 |= linked
        if src.column == beam_start:
            start_hit |= linked
    return groups, flag18


def adjusted_width(width, column, history, *, threshold):
    """0x180599e2c. history[i] is the saved column i, including the start column.

    threshold models +0x230 with +0x240 set; zero disables the adjustment
    (also the empty-setting fallback '0,1' for mmkb_cli_engine_beam_shrink).
    """
    if width <= 0 or column < 0 or threshold < 0:
        raise ValueError('invalid Beam width, column or shrink threshold')
    largest = 0
    if threshold:
        for i in range(column - 1, 1, -1):
            prev = history[i]
            if not prev.flag19:
                break
            largest = max(largest, prev.count)
    return largest if threshold < largest < width else width


@dataclass(frozen=True)
class Quotas:
    width: int
    split: int
    completion: int
    related: int

    def __post_init__(self):
        if any(type(n) is not int or not 0 < n < 2**31 for n in vars(self).values()):
            raise ValueError('expected positive Beam width and quotas')

    @classmethod
    def read(cls, data, width, *, t9, split_ratio=None):
        """Use an already adjusted width. Only the first ratio has a pre-sort override."""
        hp = Parameters(data)
        if type(width) is not int or not 0 < width < 2**31 or type(t9) is not bool:
            raise ValueError('expected a positive width and a boolean layout')

        def count(index, fallback, override=None):
            # 0x180599f83..59a094: three independent floors, each at least one.
            ratio, = struct.unpack_from('<f', data, hp.slot(index if t9 else index + 1, 1))
            if override is not None:
                ratio = f(override)
            if not math.isfinite(ratio):
                raise ValueError('non-finite Beam ratio')
            if ratio < f(.0001):
                ratio = f(fallback)
            return max(1, int(f(ratio * f(width))))

        return cls(width, count(20, .1, split_ratio), count(33, .1), count(29, .06))


def select(quotas, *, split, completion, related, basic):
    """0x18059a430..59b066: consume ordered ColumnPath iterables, before sort.

    No text deduplication or global top-k. The split iterator can be shared
    with the caller's lazy basic merge, which starts after the initial quota.
    """
    rows = list(islice(split, quotas.split))
    # 0x18059a79f: if the initial tranche has no +0x228, the first marked
    # row in the next tranche replaces the last selected one.
    marked = False
    for i, row in enumerate(islice(completion, 2 * quotas.completion)):
        if i < quotas.completion:
            rows.append(row)
            marked |= row.beam.flag228
        elif not marked and row.beam.flag228:
            rows[-1] = row
            break

    # 0x18059aa44 stops on the first unmarked row (not a filter).
    reserve = []
    for row in islice(related, min(10, quotas.related)):
        if not row.beam.flag228:
            break
        reserve.append(row)

    used = 0
    for row in basic:
        if row.beam.flag1f8:
            if used >= quotas.related:
                continue
            used += 1
            if not reserve:
                rows.append(row)
                # This branch jumps to 0x18059ad86, bypassing the width test.
                continue
            if row.beam.search_score <= reserve[0].beam.search_score:
                row = reserve.pop(0)
        rows.append(row)
        if len(rows) + min(quotas.related - used, len(reserve)) >= quotas.width:
            break
    rows.extend(reserve[:max(0, quotas.width - len(rows))])
    return rows


def sort_column(rows):
    """0x18059b267..488: stable small-column sorts around the +0x26c bonus."""
    if len(rows) > 32:
        raise ValueError('only the small Beam sort is implemented')
    if not rows:
        return []
    if any(p.beam.field268 is None or not math.isfinite(p.beam.search_score) for p in rows):
        raise ValueError('expected known +0x268 and finite Beam scores')
    ordered = sorted(rows, key=lambda p: p.beam.search_score, reverse=True)
    ref = max(ordered, key=lambda p: p.beam.field268).beam
    changed = False
    for i, path in enumerate(ordered):
        row = path.beam
        if (row.field268 + 2 == ref.field268 and row.field244 == ref.field244 + 1
                and row.field234 + 2 == ref.field234):
            boosted = replace(row, field26c=f(f(row.field26c) + f(1.2)))
            ordered[i] = replace(path, state=replace(path.state, beam=boosted))
            changed = True
    if changed:
        ordered.sort(key=lambda p: p.beam.search_score, reverse=True)
    return ordered


def shrink_indices(paths):
    """0x18059d8e0 ShrinkBeamDuplicatedBiGram, only when +0x240 and +0x238 & 1.

    Input: ColumnPaths with full strings from 0x180333c80, in sorted order.
    The full string counts distinct paths, but the class map keys on the LAST
    word. Return indices so that callers retain the original parent links.
    """
    seen = {}
    distinct = set()
    kept = []
    clean = first_hit = False
    for i, path in enumerate(paths):
        state, text, row = path.state, path.text, path.beam
        if not isinstance(text, str) or row.depth < 1 or not math.isfinite(row.field1dc):
            raise ValueError('expected a linked path, finite probability and path string')
        if len(kept) < 3:
            first_hit |= state.flag1fa
        if not row.flag1f8 and row.depth >= 2:
            category = 0 if row.flag228 else (2 if row.field238 else 1)
            previous, count = seen.get(state.word, (3, 0))
            if (previous <= category and (count > 1 or len(distinct) > 3)
                    and (clean or len(distinct) > 4 or (previous, category) != (1, 2))):
                continue
            # The probability gate is AFTER this write, even for dropped rows.
            seen[state.word] = category, count + 1
            if (not state.flag1fa and first_hit and len(kept) >= 3
                    and f(row.field1dc) < -5.):
                continue
        if len(distinct) <= 4:
            distinct.add(text)
        clean |= row.flag228
        kept.append(i)
    return kept


def prune(quotas, *, split, completion, related, basic, shrink):
    """Run one column after heap ordering. shrink is independent of threshold."""
    if type(shrink) is not bool:
        raise ValueError('specify whether to run ShrinkBeamDuplicatedBiGram')
    selected = select(quotas, split=split, completion=completion, related=related, basic=basic)
    ordered = sort_column(selected)
    if shrink:
        kept = shrink_indices(ordered)
        ordered = [ordered[i] for i in kept]
    return ordered
