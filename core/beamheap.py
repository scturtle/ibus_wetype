"""Merge model-scored streams and select a column."""

import math
from dataclasses import dataclass

from .beamcut import ColumnPath, prune, route_sources
from .ltr import _f32 as f


def rejects_tail(records, *, flag208):
    """0x1805a0906 -> 0x1802a68d0. Searcher +0x208, NOT Beam +0x208."""
    if type(flag208) is not bool or not isinstance(records, (bytes, bytearray)) or len(records) % 5:
        raise ValueError('expected flag208 and packed records')
    if not flag208 or records[-10::5] != b'\x07\x01':
        return False

    def mapped(c):
        # 0x1808eedb0: this caller only enters with the mapping enabled.
        if 97 <= c <= 122:
            return b'22233344455566677778889999'[c - 97]
        return c if 48 <= c <= 57 else 49

    return mapped(records[-9]) == mapped(records[-4])


@dataclass(frozen=True)
class _Item:
    parent: int
    word: int
    path: ColumnPath
    score: float


def _rise(heap, i, item):
    # 0x18058fe70: only strictly better scores move up.
    while i:
        parent = (i - 1) // 2
        if item.score <= heap[parent].score:
            break
        heap[i] = heap[parent]
        i = parent
    heap[i] = item


def _pop(heap):
    # 0x18058f570: first move the hole all the way down, right child wins
    # ties. Stopping when the tail ties a child would change later tie order.
    result = heap[0]
    tail = heap.pop()
    if heap:
        i = 0
        while (child := 2 * i + 1) < len(heap):
            if child + 1 < len(heap) and heap[child + 1].score >= heap[child].score:
                child += 1
            heap[i] = heap[child]
            i = child
        _rise(heap, i, tail)
    return result


@dataclass(frozen=True)
class _Head:
    index: int
    value: object
    score: float | tuple


def _push(heap, head):
    heap.append(head)
    _rise(heap, len(heap) - 1, head)


def sort_scored(rows):
    """Descending by row[0], unstable above 32. 0x180590590 and 0x1805a62c0."""
    def swap(i, j):
        rows[i], rows[j] = rows[j], rows[i]

    def median(a, b, c):
        if rows[b][0] > rows[a][0]:
            swap(a, b)
        if rows[c][0] > rows[b][0]:
            swap(b, c)
            if rows[b][0] > rows[a][0]:
                swap(a, b)

    def sort(lo, hi, budget):
        n = hi - lo
        if n <= 32:
            rows[lo:hi] = sorted(rows[lo:hi], key=lambda row: row[0], reverse=True)
            return
        if budget <= 0:
            raise ValueError('source sort heap fallback is not implemented')
        # 0x18058eef0: median of three, or median of three medians.
        mid, end = lo + n//2, hi - 1
        if n > 41:
            d = n//8
            median(lo, lo+d, lo+2*d)
            median(mid-d, mid, mid+d)
            median(end-2*d, end-d, end)
            median(lo+d, mid, end-d)
        else:
            median(lo, mid, end)
        pivot = rows[mid][0]
        # [a,b) is the equal band. Scan outward, rotating it when only
        # one side still has misplaced rows (0x18058f31b..394).
        a, b = mid, mid+1
        while a > lo and rows[a-1][0] == pivot:
            a -= 1
        while b < hi and rows[b][0] == pivot:
            b += 1
        left, right = a, b
        while True:
            while right < hi and rows[right][0] <= pivot:
                if rows[right][0] == pivot:
                    swap(b, right)
                    b += 1
                right += 1
            while left > lo and rows[left-1][0] >= pivot:
                left -= 1
                if rows[left][0] == pivot:
                    a -= 1
                    swap(a, left)
            if left == lo:
                if right == hi:
                    break
                if b != right:
                    swap(a, b)
                swap(a, right)
                a, b, right = a+1, b+1, right+1
            elif right == hi:
                left, a, b = left-1, a-1, b-1
                swap(left, a)
                swap(a, b)
            else:
                left -= 1
                swap(left, right)
                right += 1
        budget = budget//2 + budget//4
        sort(lo, a, budget)
        sort(b, hi, budget)

    sort(0, len(rows), len(rows))


def chunks(indices, sources, params, *, single=False):
    """0x18059df30: yield groups of (source index, unmodified edge cost)."""
    by_column = {}
    for i in indices:
        src = sources[i]
        # 0x180595299: no parent counters here, even for a nonzero column.
        cost = src.edge.cost(params)
        if not math.isfinite(cost):
            raise ValueError('non-finite source cost')
        many = sum(src.edge.counts[1:10]) > (1 if src.column else 2)
        by_column.setdefault(src.column, []).append((-999. if many else cost, i, cost))
    for column in sorted(by_column):
        group = by_column[column]
        sort_scored(group)
        pos = number = 0
        while pos < len(group):
            first = pos
            pos += 1
            if not single:
                # 0x18059e299: compare to the first, not the preceding item.
                # After 3 (column zero) or 2 chunks the rest share one heap.
                if number >= (2 if column else 3):
                    pos = len(group)
                else:
                    while pos < len(group) and abs(f(group[first][0] - group[pos][0])) < .0001:
                        pos += 1
            yield [(i, cost) for _, i, cost in group[first:pos]]
            number += 1


def word_stream(chunk, sources, entries):
    """Merge a chunk's cursors, returning combine() records (column, (i, entry))."""
    cursors = {}
    heap = []

    def fetch(i, cost):
        entry = next(cursors[i], None)
        if entry is not None:
            prob = f(entry.prob)
            if not math.isfinite(prob):
                raise ValueError('non-finite entry probability')
            # 0x180590160 / 0x1805a02a0: lexicographic, NOT cost + prob.
            _push(heap, _Head(i, entry, (cost, prob)))

    for i, cost in chunk:
        cursors[i] = iter(entries[i])
        fetch(i, cost)
    while heap:
        head = _pop(heap)
        # 0x18059d101: advance only the popped source, before handing it off.
        fetch(head.index, head.score[0])
        yield sources[head.index].column, (head.index, head.value)


def combine(columns, records, extend):
    """Yield ColumnPaths, given already sorted parents and ordered word records.

    extend(parent, record) supplies the result of 0x1805a08d0 (including any
    enabled adjustments), or None for a rejected expansion. The callback can
    use PathState.advance; its raw result alone need not be the adjusted score.
    """
    stream = iter(records)
    words = []
    seen = set()
    heap = []

    def offer(word, parent, column, record):
        key = word, parent, column
        if key in seen or parent >= len(columns[column]):
            return False
        seen.add(key)  # 0x1805924b0 / 0x180592620, before attempting scoring
        path = extend(columns[column][parent], record)
        if path is None:
            return False
        score = path.beam.search_score
        if not math.isfinite(score):
            raise ValueError('non-finite heap score')
        _push(heap, _Item(parent, word, path, score))
        return True

    def first(word):
        if word < len(words):
            offer(word, 0, *words[word])
            return
        # 0x18059bb40: cache a new index only on successful insertion.
        # A rejected record from the same column has already marked its key.
        for column, record in stream:
            if column < 0 or not columns[column]:
                raise ValueError('expected a populated parent column')
            if offer(word, 0, column, record):
                words.append((column, record))
                return

    first(0)
    while heap:
        # 0x18059ce32..59cfa9: expand BEFORE the pop. If the root changed,
        # the first closure still captures the original word index by address.
        root = heap[0]
        offer(root.word, root.parent + 1, *words[root.word])
        first(root.word + 1)
        popped = _pop(heap)
        if popped.parent != root.parent:
            offer(root.word, popped.parent + 1, *words[root.word])
        if popped.word != root.word:
            first(popped.word + 1)
        yield popped.path


def merge(streams, *, prefetch):
    """Prime one path per stream now. Drain the separate prefix heap first."""
    if type(prefetch) is not int or prefetch < 0:
        raise ValueError('expected non-negative prefetch')
    streams = list(map(iter, streams))
    pending, prefix = [], []

    def refill(i):
        path = next(streams[i], None)
        if path is not None:
            score = path.beam.search_score
            if not math.isfinite(score):
                raise ValueError('non-finite heap score')
            _push(pending, _Head(i, path, score))

    def take():
        head = _pop(pending)
        refill(head.index)
        return head

    for i in range(len(streams)):
        refill(i)
    for _ in range(prefetch):
        if not pending:
            break
        _push(prefix, take())  # 0x180593247..2b5, another max heap, not FIFO

    def drain():
        while prefix:
            yield _pop(prefix).value
        while pending:
            yield take().value

    return drain()


def generate(quotas, columns, history, sources, entries, extend, *, params, beam_start, shrink):
    """One new column. extend(parent, (source_index, entry)) must be independent
    across chunks. entries[i] is a post-filter source cursor, not a pooled list.
    """
    groups, flag18 = route_sources(sources, history, beam_start=beam_start)

    def lane(name, quota):
        parts = chunks(groups[name], sources, params, single=name == 'completion')
        streams = (combine(columns, word_stream(part, sources, entries), extend) for part in parts)
        return merge(streams, prefetch=quota + 1 if 1 <= quota <= 3 else 0)

    split = lane('split', quotas.split)
    related = lane('related', quotas.related)
    completion = lane('completion', quotas.completion)
    ordinary = lane('basic', 0)

    def basic():
        # 0x18059aafa..59abb7: initialize ONLY after select consumed split.
        # Ordinary is inserted before the remaining split, including on ties.
        yield from merge((ordinary, split), prefetch=0)

    rows = prune(quotas, split=split, completion=completion, related=related,
                 basic=basic(), shrink=shrink)
    return rows, flag18
