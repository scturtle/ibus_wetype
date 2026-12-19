"""Convert graph edges and transient English proposals into beam sources."""

from dataclasses import dataclass
from math import log10

from .beamcut import Column, ColumnPath, Source
from .cursor import Cursor
from .graph import nodes
from .lexicon import MainEntry
from .ltr import _f32 as f
from .pathscore import Edge


@dataclass(frozen=True)
class Span:
    start: int
    stop: int
    spelling: str
    records: bytes
    cursor: Cursor | None = None

    def source(self):
        if self.cursor is not None:
            return Source.pinyin(self.start, self.records, codes=(0,), available=True)
        return Source(self.start, Edge.from_records(self.records), 0, 0, False, (), True)


@dataclass(frozen=True)
class Step:
    span: Span
    entry: MainEntry


class _EnglishEntry(MainEntry):
    dict_id = 1
    tag = 2


class _EnglishSpan(Span):
    def source(self):
        # Model the admitted exact-English source in route_sources(); this is
        # not the raw iterator's field3c nor a replacement for its filters.
        return Source(self.start, Edge.from_records(self.records), field10=1, field28=0,
                      flag84=False, codes=(1,), available=True, entry3c=1)


def exact_english_suffix(english, keys):
    """Exact two-key English source for an open or rebuilt column.

    The caller chooses the endpoint and checks the parent. No completions.
    """
    letters = keys[-2:]
    words = [_EnglishEntry(row.text, row.weight, f(log10(row.weight / english.total)), ())
             for row in english.exact(letters)]
    if words:
        records = b''.join(bytes((1, c, 0, 0, 0)) for c in letters.encode('ascii'))
        yield _EnglishSpan(len(keys)-2, len(keys), letters, records), words


@dataclass(frozen=True)
class _ShortEnglishSpan(Span):
    completion: int = 0
    alignment: float | None = None

    def source(self):
        # Same counters as typed Latin records plus one insertion count per
        # untyped letter. Already-admitted ID-1 source, not raw iterator flags.
        typed = self.stop - self.start
        counts = (typed, self.completion) + (0,) * 12 + (typed, 0)
        return Source(self.start, Edge(counts, alignment=self.alignment), 1, 0, False, (1,), True, 1)


def english_edges(lexicon, keys, start, *, only_letter=False, align=False):
    """Marked English offers, with the single-English completion gate.

    An exact one-letter hit can be a transient parent at offset one. As an
    end edge of the three-key lookup, a one-key hit must add letters.
    """
    key = keys[start:]
    for row in lexicon.marked_group(key):
        added = len(row.text) - len(key)
        if only_letter and (len(key) != 1 or added):
            continue
        if not only_letter and len(key) == 1 and not added:
            continue
        span = _ShortEnglishSpan(start, len(keys), row.text, b'', completion=added,
                                 alignment=row.alignment(len(key)) if align else None)
        entry = _EnglishEntry(row.text, row.weight, f(log10(row.weight / lexicon.total)), ())
        yield span, entry


def terminal_competition(search, keys, columns, history):
    """Project marked ID-1 endings at an open 5..10-key boundary.

    The normal even history has no Latin parents at odd starts. Build just
    the one-letter fallback from the preceding live column when needed.
    Neither the fallback nor the marked offers become saved parent lanes.
    """
    end = len(keys)
    parents, saved = columns.copy(), history.copy()
    edges = []
    for start in range(end - 1, end - 5, -1):
        offers = [(span, [entry]) for span, entry in english_edges(search.english, keys, start, align=True)]
        if not offers:
            continue
        if start >= 3 and start % 2 and parents[start-1]:
            letters = [(span, [entry]) for span, entry in
                       english_edges(search.english, keys[:start], start-1, only_letter=True)]
            if letters:
                width, rows, flag = search._column(keys, start, letters, parents, saved)
                parents[start] = rows
                saved[start] = Column.saved(len(rows), width, flag18=flag)
        if parents[start]:
            edges.extend(offers)
    return edges, parents, saved


def letter_parent_edges(search, key):
    """ForWin letter entries take precedence over the English hash hit."""
    spelling = key.upper()
    span = Span(0, 1, spelling, bytes((27, ord(key), 0, 0, 0)))
    literal = [e for e in search.main.cursor(spelling) or () if e.text.lower() == key]
    if literal:
        for entry in literal:
            yield span, entry
    else:
        yield from english_edges(search.english, key, 0, only_letter=True)


def letter_column(search, key, parent):
    """Transient Latin parents at the first boundary, never session history."""
    first = []
    for span, entry in letter_parent_edges(search, key):
        state = parent.state.advance(search.lm, search.params, entry.text, prob=entry.prob,
                                     dict_id=entry.dict_id, tag=entry.tag, flag3f0=False,
                                     has_key1=1 in entry.tags, edge=span.source().edge,
                                     wsd=search.wsd, spelling=span.spelling)
        first.append(ColumnPath(state, entry.text, (Step(span, entry),)))
    return sorted(first, key=lambda row: -row.beam.search_score), Column(len(first), True, False)


def letter_edges(search, keys):
    """Exact ForWin uppercase + pair and one-letter tail, not ID-1 English."""
    n = len(keys)
    letter = bytes((27, ord(keys[0]), 0, 0, 0))
    for symbol in search.prefix_words.symbols.get(keys[1:], ()):
        spelling = f'{keys[0].upper()},{search.trie.names[symbol]}'
        entries = search.main.cursor(spelling)
        if entries is not None:
            pair = nodes(n, keys[1:], (symbol,))[0]
            yield Span(0, n, spelling, letter + pair.records), entries
    spelling = keys[2].upper()
    entries = search.main.cursor(spelling)
    if entries is not None:
        record = bytes((27, ord(keys[2]), 0, 0, 0))
        yield Span(2, n, spelling, record), entries


def block_open_tail(incoming, literals):
    """Re-evaluate the short v8 span test when an exact mixed cell is added.

    From a complete mixed path with zero cost, a two-link path via the
    two-key parent and a Prism initial spends 50 + 30 against threshold 51
    (see v8cursor.blocked_spans). Leave the exact and English lanes intact.
    """
    exact_full = (any(s.start == 0 for s, _ in literals) or
                  any(s.start == 0 and ',' in s.spelling and s.spelling.rpartition(',')[2].isupper()
                      for s, _ in incoming))
    if exact_full:
        incoming[:] = [(s, entries) for s, entries in incoming
                       if s.start != 2 or s.records[-5:-4] != b'\x19']
