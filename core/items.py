"""Candidate identity, model inputs and scores within a coverage group."""

from dataclasses import dataclass

from .beamcut import ColumnPath
from .ltr import _f32 as f
from .mixrank import Candidate, WritebackInput, predict_batch, writeback


@dataclass(frozen=True)
class Item:
    text: str
    end: int
    source: int
    prior: float
    prob: float = 0.
    lm: float = 0.
    path: ColumnPath | None = None
    neural: float = 0.
    english_tail: bool = False

    def candidate(self, model, total, among=False, english_head=(), path_fields=False):
        # Clean path class 0; only blank-context scalar features. K12 and
        # K13 are key offsets, K3 (when present) counts output characters.
        row = dict.fromkeys(model.columns, 0.)
        row.update({'12': self.end, '13': total, '11': self.source, '39': self.prob,
                    '2': self.lm, '14': self.lm, '8': int(self.source != 15)})
        if path_fields and self.source == 0 and self.path is None and self.end == 2:
            row['8'] = 0
        if self.end in english_head:
            row['35'] = 65535
        if self.source == 1:
            row.update({'7': 1, '36': 65535})
        if self.path is not None:
            b = self.path.beam
            if b.depth > 1:
                row['14'] = b.search_score
                row['sent_among_words'] = int(among)
            if path_fields:
                # 0x1805b4340: the multi-link term starts from +1d4, not
                # the later search_score selector. No context or edits here.
                row['14'] = (f(b.field1d4 + b.field210) if b.depth > 1
                             else f(self.lm + b.field1e0))
            if self.neural:
                row['25'] = self.neural
            if self.neural or (path_fields and b.depth > 1 and self.end == total):
                row.update({'3': len(self.text), '6': int(b.depth > 1),
                            '27': int(self.path.state.flag252), '28': b.depth})
        if total % 2 and self.end == total and self.source != 1:
            if self.path is None:
                row['8'] = 0
                row['14'] = self.prior
                row['35'] = 0
            elif self.path.beam.field234:
                row['17'] = self.path.beam.field234
                row['36'] = 2 if total == 1 else 3
                if not row.get('35'):
                    row['35'] = row['36']
            elif total == 1:
                row['35'] = 2
        if self.english_tail:
            # The source stays Sentence (65535). The last Latin link
            # consumes one unit, not the number of bytes in its spelling.
            units = sum(1 if link.entry.tag == 2 else len(link.entry.text) for link in self.path.trace)
            row.update({'3': units, '7': 1, '25': 0., '35': 65535, '36': 65535})
        return Candidate(self.text, self.source, self.prior, row)


def relative_scores(model, items, total, *, among=False, english_head=(),
                    path_fields=False, project=None):
    """One ordered batch, with +0x19c removed but the position term retained.

    Directly comparable only for equal coverage. The prefix merge adds
    length bias per row and accounts for earlier full-key positions.
    """
    batch = [item.candidate(model, total, among, english_head, path_fields) if project is None
             else project(item) for item in items]
    pred = predict_batch(model, batch, context_length=0)
    sides = [WritebackInput(x.source, 0., 0., 0., True) for x in items]
    writes = writeback(model, sides, pred)
    return [writes[i].field18c if i in writes else float('-inf') for i in range(len(items))]


def sentence_paths(rows, n, neural, *, multihop_slots=None):
    """Retain original K25 indices; optional handoff replaces the alternate heuristic."""
    if not rows:
        return []
    best = rows[0].beam
    paths = []
    for i, r in enumerate(rows):
        b = r.beam
        if b.depth == 1:
            lm = b.field1dc if b.flag208 else b.field1d8
            paths.append(Item(r.text, n, 0, b.search_score, b.field1dc, lm, r, neural.get(i, 0.)))
            continue
        if i and multihop_slots is not None:
            if i not in multihop_slots:
                continue
        elif i:
            if n > 10:
                continue
            near = i <= 2 and best.search_score - b.search_score < (.6 if i == 1 else .2)
            # Differential cutoffs, not decoded configuration fields.
            direct = b.depth == 2 and r.state.flag252 and (
                n == 6 or (n in (5, 7, 9) and i == 1)
                or (n == 4 and b.search_score > -7 + .4 * i))
            if not (direct or (near and (n >= 5 or best.depth > 1 or r.state.flag252))):
                continue
        paths.append(Item(r.text, n, 65535, b.search_score, 0., b.field1d8, r, neural.get(i, 0.)))
    return paths


def english_lengths(n, mixed):
    """English candidate prefixes queried by this decoder, longest first."""
    if 5 <= n <= 9 and n % 2:
        yield n
    if n >= 4:
        yield 4
    if n == 3 or (n > 3 and mixed):
        yield 3
    if n >= 2:
        yield 2


def word_frequencies(words, secondary):
    freq = {e.text: e.prob for e in words}
    for text, p in secondary:
        freq[text] = max(freq.get(text, p), p)
    return freq


def full_words(head, scores, secondary, slots):
    """Approximate independent whole-key insertion, never add to the LM path.

    SLWD supplies log10 probabilities. CKVD's numeric leaf instead behaves
    like a one-based position. This is an output hypothesis, not LambdaRank.
    """
    ranked = dict(zip(head, scores, strict=True))
    for word, score in secondary:
        ranked[word] = max(ranked.get(word, score), score)
    return insert_slots(sorted(ranked, key=ranked.get, reverse=True), slots)


def display_choices(visible, keys, limit, hints=(), position=4):
    """Keep the consumed key count of the first occurrence of each displayed text."""
    n = len(keys)
    visible.setdefault(keys, n)
    if hints and position < limit:
        rows = list(visible.items())
        rows[position:position] = [(text, n) for text in hints]
        visible = {}
        for text, end in rows:
            visible.setdefault(text, end)
    return list(visible.items())[:limit]


def insert_slots(words, slots):
    # Move an already generated sentence instead of duplicating it.
    ordered = list(words)
    for slot, word in sorted(slots, key=lambda x: x[0]):
        if word in ordered:
            ordered.remove(word)
        ordered.insert(slot - 1, word)
    return ordered


def restore_words(ordered, eligible):
    """Scatter the frequency-sorted word subset into its original positions."""
    positions = [i for i, x in enumerate(ordered) if eligible(x)]
    restored = ordered.copy()
    for dest, src in zip(positions, sorted(positions, key=lambda i: -ordered[i].prob)):
        restored[dest] = ordered[src]
    return restored
