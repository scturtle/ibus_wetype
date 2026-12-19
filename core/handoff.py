"""Select terminal links and count the prepass independently of display order."""

import struct
from collections import Counter
from dataclasses import dataclass

from .ltr import _f32 as f
from .parameters import Parameters


@dataclass(frozen=True)
class TerminalLimits:
    prefix_floor: float
    floor: float
    gap: float
    adjust: float
    budget: int
    reserve: int
    special_cap: int
    long_penalty: float
    long_cost: int
    fallback_take: int
    take: int
    alt_reserve: int
    alt_budget: int

    @classmethod
    def read(cls, data):
        # Slot 8 mixes float32 scores with uint32 counts.
        offset = Parameters(data).slot(8, 8)
        values = struct.unpack_from('<15f', data, offset)
        counts = struct.unpack_from('<15I', data, offset)

        def count(i, default):
            return counts[i] if 0 < counts[i] < 2**31 else default

        return cls(values[0], values[1], values[2], values[3], counts[4], count(5, 5), count(8, 1),
                   values[9] if values[9] > .0001 else -3., count(10, 3), count(11, 1),
                   count(12, 2), count(13, 15), count(14, 10))


def sent_among_words(word_count, depth, field238):
    return word_count >= 3 and depth > 1 and not field238


def stage1_multihop_veto(depth, field268, flag1fa):
    return depth > 1 and field268 == 2 and not flag1fa


def _bucket(path):
    b = path.beam
    if b.field22c:
        return 0xffff
    if b.flag228:
        return 0
    correction, completion = b.field234, b.field238
    if correction:
        if correction == 1 and completion <= 1 and path.trace[-1].span.records[-5:-4] == b'\x03':
            return 6 if completion else 1
        return 7 if completion else 3
    if completion:
        return 4 if completion == 1 else 5
    return 8 if b.field23c else 0xffff


def _score(b):
    base = b.field1e4 if b.flag1ec else b.field1d4
    return f(f(f(base) + f(b.field210)) + f(b.field26c))


def _cost(path):
    return sum(1 if link.entry.tag == 2 else len(link.entry.text) for link in path.trace)


def _fallback(path, budget):
    b = path.beam
    if not b.flag228 or b.field234 or _cost(path) > budget:
        return False
    last = path.trace[-1]
    spelling = last.span.spelling
    return path.state.flag1fa or (last.entry.tag != 2 and (not spelling or spelling[0] >= 'a'))


def _alternates(paths, limits, best):
    """Yield (physical slot, eligible for prepass). Never re-emit the reference."""
    ref = paths[best]
    b = ref.beam
    latched = b.flag228 and not b.field234
    shallow = latched and (b.depth <= 1 or (ref.state.flag252 and b.depth == 2))
    alternate = b.depth > 1 and not ref.state.flag252 and (_bucket(ref) == 1 or b.field238 > 0)
    take = limits.fallback_take if shallow else limits.take
    floor = min(f(_score(b) - limits.gap), limits.floor)
    penalty = limits.long_penalty if _cost(ref) >= limits.long_cost else 0.
    boundary = f(floor + min(f(f(limits.floor - floor) + penalty), 0.))

    buckets = Counter()
    skipped = special_count = 0
    for i, path in enumerate(paths):
        b = path.beam
        if i == best:
            buckets[_bucket(path)] += 1
            continue
        if b.flag1f8 and b.depth == 1:
            skipped += 1
            continue
        value = f(_score(b) + f((i - skipped) * limits.adjust))
        if value < boundary:
            # Only one fallback can be handed off, even if later rows qualify.
            if not latched:
                cap = limits.alt_reserve if alternate else limits.reserve
                budget = limits.alt_budget if alternate else limits.budget
                for j in range(i, len(paths)):
                    if j - skipped >= cap:
                        break
                    if _fallback(paths[j], budget):
                        yield j, True
                        break
                    skipped += paths[j].beam.flag1f8
            return

        skipped += b.flag1f8
        cost = _cost(path)
        if b.flag1f8:
            if special_count >= limits.special_cap:
                continue
        elif cost > limits.budget:
            continue

        bucket = _bucket(path)
        ordinary = b.flag228 and not b.field234 and not b.flag1f8
        reserve = not latched and ordinary and i - skipped < limits.reserve
        emit = b.flag1f8 or value >= floor or reserve
        if not emit:
            if not path.state.flag252 or b.depth > 2:
                continue
            if bucket and (cost < limits.long_cost or buckets[bucket] >= take):
                continue
        latched |= ordinary
        alternate &= b.depth > 1 and not path.state.flag252 and (bucket == 1 or b.field238 > 0)
        special_count += b.flag1f8
        buckets[bucket] += 1
        yield i, emit


def terminal_batches(paths, limits, *, require_emit=False):
    """Keep repeated calls in both feeds. Only the prepass deduplicates text."""
    if not paths:
        return [], [], 0
    best = next((i for i, p in enumerate(paths) if not p.beam.flag1f8), 0)
    first = [best]
    visits = {paths[best].text: paths[best].beam}
    for i, emit in _alternates(paths, limits, best):
        path = paths[i]
        b = path.beam
        if emit:
            visits.setdefault(path.text, b)
        elif require_emit:
            return None
        if not stage1_multihop_veto(b.depth, b.field268, path.state.flag1fa):
            first.append(i)
    second = []
    for i, path in enumerate(paths):
        b = path.beam
        if b.depth == 1 and not b.flag1f8:
            second.append(i)
            visits.setdefault(path.text, b)
    count = sum(b.depth == 1 and not b.field238 and not b.flag1f8
                for b in list(visits.values())[:5])
    return first, second, count


def terminal_handoff(paths, limits):
    first, second, count = terminal_batches(paths, limits)
    return first + second, count
