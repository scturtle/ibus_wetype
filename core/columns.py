"""Build and prune columns without mutating earlier paths."""

from dataclasses import replace
from itertools import tee

from .beamcut import ColumnPath, Quotas
from .beamheap import generate, rejects_tail
from .edges import (
    Span,
    Step,
    block_open_tail,
    english_edges,
    exact_english_suffix,
    letter_column,
    letter_edges,
    terminal_competition,
)


def _literal_leader(rows):
    if not rows or rows[0].beam.depth < 2:
        return False
    last = rows[0].trace[-1]
    return last.entry.dict_id == 0 and last.span.spelling.isupper()


def _english_leader(rows):
    return bool(rows and rows[0].trace[-1].entry.dict_id == 1)


class Columns:
    def _short_terminal(self, keys, stop):
        return stop == len(keys) == 3 and keys[:2] in self.prefix_words.symbols

    def _quotas(self, keys, stop, width):
        q = Quotas.read(self.hp, width, t9=False)
        if stop == 2 and len(keys) > 2:
            reserve = len(self.english.exact(keys[:2]))
            return replace(q, width=max(1, width - reserve))
        if stop == 3 and not self._short_terminal(keys, stop):
            # Approximate completion-lane occupancy, not extra English text
            # injected into the Chinese LM. The last letter may itself be a
            # ForWin word; English can also cross the syllable boundary.
            letters = self.main.lookup(keys[2].upper())
            count = len(letters) + len(self.english.exact(keys[1:3])) + len(self.english.exact(keys[:3]))
            return replace(q, width=max(1, q.width - min(count, q.completion)))
        return q

    def _column(self, keys, stop, incoming, columns, history):
        if stop == len(keys) == 1:
            incoming.extend((span, [entry]) for span, entry in english_edges(self.english, keys, 0))
        # Rebuild settled columns separately. Do not create a historical
        # sixth column solely from English when Mandarin has no source.
        if (len(keys) == stop + 1 and (stop == 4 or (stop == 6 and incoming))
                and columns[stop - 2]):
            incoming.extend(exact_english_suffix(self.english, keys[:stop]))
        if stop == 4 and len(keys) == 5 and not any(span.start == 0 for span, _ in incoming):
            # Even without a ForWin root cursor (and thus no four-key
            # prefix hint), an exact English edge may seed later sentences.
            incoming.extend((span, [entry]) for span, entry in
                            english_edges(self.english, keys[:4], 0, align=True) if not span.completion)
        if stop == len(keys) and stop > 10:
            # Session already supplies exact pairs, triples and
            # one-letter endings after odd parents. Fill only missing
            # open edges. Do not replace the mixed leaders or parent lanes.
            for size in (1, 2, 4):
                start = stop - size
                if columns[start] and (size != 1 or start % 2 == 0):
                    incoming.extend((span, [entry]) for span, entry in
                                    english_edges(self.english, keys, start, align=True)
                                    if span.completion or size == 4)
        if stop != len(keys) or not 5 <= stop <= 10:
            return self._with_letters(keys, stop, incoming, columns, history)
        edges, parents, saved = terminal_competition(self, keys, columns, history)
        if stop == 5 and self.english.exact(keys):
            # A ForWin letter is not an ID-1 edge. Only project this
            # mixed branch when the literal actually wins the open column.
            letter = keys[-1].upper()
            entries = self.main.cursor(letter)
            if entries is not None:
                record = bytes((27, ord(keys[-1]), 0, 0, 0))
                literal = Span(stop - 1, stop, letter, record)
                trial, live = [], []
                for span, stream in incoming:
                    left, right = tee(stream)
                    trial.append((span, left))
                    live.append((span, right))
                incoming = live
                _, probe, _ = self._with_letters(keys, stop, trial + [(literal, entries)] + edges,
                                              parents, saved)
                if _literal_leader(probe):
                    incoming.append((literal, self.main.cursor(letter)))
        width, rows, flag = self._with_letters(keys, stop, incoming + edges, parents, saved)
        # Consume the completion quota before shrink. On a Chinese-led
        # column project only the Chinese feed for the downstream ranker;
        # an English-led mixed path instead needs its own constructor.
        if edges and not _english_leader(rows):
            rows = [p for p in rows if p.trace[-1].entry.dict_id != 1]
        return width, rows, flag

    def _with_letters(self, keys, stop, incoming, columns, history):
        if self._short_terminal(keys, stop):
            literals = list(letter_edges(self, keys))
            block_open_tail(incoming, literals)
            incoming.extend((span, [entry]) for start in range(stop)
                            for span, entry in english_edges(self.english, keys, start))
            incoming.extend(literals)

            # Restore just the Latin-letter parents needed at the first-letter
            # boundary. Neither insert nor keep them in Session.columns[1].
            columns, history = columns.copy(), history.copy()
            columns[1], history[1] = letter_column(self, keys[0], columns[0][0])
        return self._expand(keys, stop, incoming, columns, history)


class Beam:
    """Expand Chinese and English sources with a scheme-specific quota."""

    def _quotas(self, keys, stop, width):
        return Quotas.read(self.hp, width, t9=False)

    def _expand(self, keys, stop, incoming, columns, history):
        width = self.scheduler.width(stop, beam_start=0)
        quotas = self._quotas(keys, stop, width)
        spans, sources, entries = [], [], []
        for span, cursor in incoming:
            if columns[span.start]:
                spans.append(span)
                sources.append(span.source())
                entries.append(cursor)

        def extend(parent, record):
            i, entry = record
            span = spans[i]
            if rejects_tail(span.records, flag208=False):
                return None
            state = parent.state.advance(
                self.lm, self.params, entry.text, prob=entry.prob, dict_id=entry.dict_id,
                tag=entry.tag, flag3f0=False, has_key1=1 in entry.tags, edge=sources[i].edge,
                wsd=self.wsd, spelling=span.spelling)
            return ColumnPath(state, parent.text + entry.text, parent.trace + (Step(span, entry),))

        rows, flag = generate(quotas, columns, history, sources, entries, extend,
                              params=self.params, beam_start=0, shrink=True)
        return width, rows, flag
