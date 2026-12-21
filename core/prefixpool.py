"""Settle prefix hints and restore protected positions."""

from dataclasses import dataclass
from itertools import islice, pairwise

from .beamcut import Column, ColumnPath
from .beamheap import sort_scored
from .edges import Span, english_edges, letter_column
from .graph import Live
from .handoff import terminal_batches
from .ltr import _f32 as f
from .mixrank import v3_filter_adjust
from .pathscore import LengthParams, PathState


def settled_prefix(search, keys, first, history, longer, english):
    """Recheck proper four-key links, without changing the parent's LM state.

    A hit in the English resource is not sufficient. The second iterator
    needs a hint from a full ForWin cursor (even a pruned one) and a
    surviving single-link row. The one-letter parent and exact triples
    also compete here. Keep the actual historical column for future keys.
    """
    if len(keys) <= 4 or not (any(x.end == 4 for x in english) or search.english.exact(keys[1:4])):
        return longer, english
    graph = Live(search)
    for key in keys[:5]:
        saved, _, blocked = graph.append(key)
    root = ColumnPath(PathState.start(flag228=True), '', ())
    letters, letter_state = letter_column(search, keys[0], root)
    columns = [[root], letters, first, []]
    states = [history[0], letter_state, history[2], Column(0, True)]
    incoming = []
    for start, group in sorted(saved.items()):
        if not columns[start] or (start, 4) in blocked:
            continue
        for cursor in group:
            spelling = cursor.spelling(search.trie.names)
            entries = search.main.cursor(spelling)
            if entries is not None:
                incoming.append((Span(start, 4, spelling, cursor.records(), cursor), entries))
    hinted = any(span.start == 0 for span, _ in incoming)
    incoming.extend((span, [entry]) for start in (0, 1)
                    for span, entry in english_edges(search.english, keys[:4], start, align=True)
                    if not span.completion)
    # Columns._column supplies the exact two-letter suffix once.
    _, paths, _ = search._column(keys[:5], 4, incoming, columns, states)
    roots = {(p.text, p.trace[0].entry.dict_id) for p in paths if p.beam.depth == 1}
    longer = [row for row in longer if row[0] != 4 or (row[1], 0) in roots]
    english = [x for x in english if x.end != 4 or (hinted and (x.text, 1) in roots)]
    return longer, english


def initial_secondary(search, keys, rows, earlier, words, secondary, english):
    """Project the SLWD subsequence of the initial Sentence permutation.

    The two terminal iterators may visit one link twice. Shorter links are
    still present before the producer's quota, and independent full Word
    supplements enter *after* the SLWD cursors. Only the relative order
    of tied secondary words is needed by Ranking._rank_open().
    """
    n = len(keys)
    if n not in (5, 7, 9) or len({p for _, p in secondary}) == len(secondary):
        return secondary

    first, second, _ = terminal_batches(rows, search.terminal_limits)
    links = [rows[i] for i in first + second]
    seen = {p.text for p in links}
    bias = search.length.bias
    full = bias(n, n)
    partial = full + search.params.weights[1]
    slots = [(f(p.beam.search_score + full), None) for p in links]
    for end in range(n - 1, 2, -2):
        length = bias(end, n)
        slots.extend((p.beam.search_score + length, None) for p in earlier[end] if p.beam.depth == 1)
    slots.extend((e.prior + bias(e.end, n), None) for e in english)
    slots.extend((f(partial + item[1] - 1.4), item) for item in secondary)
    supplements = islice((w for w in words if w.text not in seen), 5)
    slots.extend((f(partial + w.prob), None) for w in supplements)
    if len(slots) <= 32:  # stable insertion sort; the cursor heap already orders by weight
        return secondary
    sort_scored(slots)
    return [item for _, item in slots if item is not None]


@dataclass(frozen=True)
class PrefixScatter:
    """Estimate the word partition at 0x180608310 for tied single characters.

    Preserve admission and continuation order. A full-span physical word may move
    the quicksort pivot even when its text is later hidden.
    """

    length: LengthParams
    total: int
    tail_penalty: float
    full_weights: tuple[float, ...]
    leaders: frozenset[tuple[int, str]]
    word_head: bool
    neural: tuple[float, ...]
    shared_word: bool

    def combine(self, longer, singles, ranked=()):
        """Merge across spans without undoing a protected within-span order.

        With a restored Sentence group, Word's protected singles keep
        their *positions* against the penalized Sentence tail, not their
        identities. Otherwise the common scatter compares bias + K39.
        """
        bias = self.length.bias
        single = bias(2, self.total)
        scores = [single + e.prob for e in singles]
        penalty = 0.
        if self.word_head:
            penalty = self.tail_penalty
            scores = sorted((score for score, _ in ranked), reverse=True)
        slots = [(bias(n, self.total) + prob - penalty, n) for n, _, prob in longer]
        slots.extend((score, 2) for score in scores)
        slots.sort(key=lambda row: -row[0])
        texts = {2: iter(e.text for e in singles)}
        for n in {n for n, _, _ in longer}:
            texts[n] = iter([text for end, text, _ in longer if end == n])
        return [(next(texts[end]), end) for _, end in slots]

    def _protected(self, words, history, count):
        """Word identities skipped by the K25/boost mask in the initial head."""
        room = 4 - count
        if room <= 0:
            return set()
        active = list(self.neural)
        links = []
        for n, text, _ in words[:room]:
            path, value = history.get((n, text), (None, 0.))
            if value:
                active.append(value)
                links.append((text, path, value))
        peak = max(active) if len(active) > 2 else None
        return {text for text, path, value in links if path.beam.flag220 or value == peak}

    def protect(self, model, words, batch, scores, offset):
        """Scatter the remaining K39 order *around* a protected prefix position."""
        room = model.post.head_size - offset
        if room < 2 or not words or not batch:
            return
        end = words[0][0]
        active = [*self.neural, *(x.neural for x in batch[:room] if x.neural)]
        peak = max(active) if len(active) > 2 else None
        order = sorted(range(len(batch)), key=scores.__getitem__, reverse=True)[:room]
        for i in order:
            if batch[i].neural == peak:
                scores[i] += model.post.best25_bonus
        order.sort(key=scores.__getitem__, reverse=True)
        head = [batch[i] for i in order if batch[i].source == 0 and batch[i].end == end]
        fixed = {i: x.text for i, x in enumerate(head) if x.neural
                 and (x.neural == peak or x.path.beam.flag220)}
        if not fixed:
            return
        positions = [i for i, x in enumerate(words) if x[0] == end]
        selected = {words[i][1]: words[i] for i in positions}
        pending = iter([words[i] for i in positions if words[i][1] not in fixed.values()])
        for j, i in enumerate(positions):
            words[i] = selected[fixed[j]] if j in fixed else next(pending)

    def restore(self, active, prior, history, longer, *, count, english, head_scores):
        if len({x.prob for x in active}) == len(active):
            return active
        bias = self.length.bias
        length = bias(2, self.total)
        rounded = f(length)

        # Linked Sentence construction adds the double length term; the
        # independent Word constructor adds its already rounded copy.
        def initial(entry):
            offset = length if (2, entry.text) in history else rounded
            return f(offset + prior[entry.text])

        singles = sorted(active, key=initial, reverse=True)
        tails = {x.text: f(initial(x) - self.tail_penalty) for x in singles}
        # The protected Word head uses the actual predicted score, not
        # a penalized prior. It can change a tie by one ulp on recovery.
        tied = {x.prob for x, y in pairwise(active) if x.prob == y.prob}
        if any(x.prob in tied for x in singles[:4]):
            tails.update(head_scores(singles, rounded))
        # Before K39 scatter, an English tail crosses the singles in the
        # initial unstable sort. The earlier full rows count for its pivot.
        if (len(english) == 1 and english[0].end == 2
                and (not self.word_head or self.total % 2)):
            physical = [(bias(self.total, self.total), None)] * count
            physical.extend((bias(n, self.total) + prob, None) for n, _, prob in longer)
            physical.append((length + english[0].prior - self.tail_penalty, None))
            physical.extend((tails[x.text], x) for x in singles)
            sort_scored(physical)
            singles = [x for _, x in physical if x is not None]
        slots = []
        if not self.word_head or all(end != 3 for end, _, _ in longer):
            full = bias(self.total, self.total)
            slots.extend((f(full + p), None) for p in self.full_weights)
        skipped = self._protected(longer, history, count)
        slots.extend((f(bias(end, self.total) + p), None) for end, text, p in longer if text not in skipped)
        for x in singles:
            # Do not simplify to bias + K39: cancellation can reverse a
            # one-ulp lead (including in columns too small for quicksort).
            restored, _ = v3_filter_adjust(tails[x.text], 0., rounded, k39=x.prob, special=False)
            slots.append((restored, x.text))
        sort_scored(slots)
        position = {text: i for i, (_, text) in enumerate(slots) if text is not None}
        return sorted(active, key=lambda x: (-x.prob, position[x.text]))
