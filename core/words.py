"""ForWin merge cursors, PCC annotations and continuation."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from .lexicon import cursor_spelling


def split_hints(entries, names, spelling, initials):
    """PCC component readings, not the ordinary pronunciation annotations.

    Match all complete pairs and optionally an open final syllable via the
    same Prism sets as PairGraph. In particular s can complete sh.
    """
    first = defaultdict(list)
    for key, symbols in initials.items():
        for symbol in symbols:
            first[names[symbol]].append(key)
    matches = defaultdict(list)
    for word, code, freq, reading, _ in entries:
        if not reading:
            continue
        *prefix, final = code.split()
        start = ''.join(spelling[name] for name in prefix)
        for suffix in (spelling[final], *first[final]):
            matches[start + suffix].append((freq, word))
    return {keys: [word for _, word in sorted(group, key=lambda pair: -pair[0])]
            for keys, group in matches.items()}


def initial_annotations(entries, names, initials):
    """Ordinary PCC pronunciation annotations on one open syllable only.

    The separate component/split records do not enter this Word stream.
    Preserve the dict spelling and weight until the one-key Prism lookup.
    """
    by_symbol = defaultdict(list)
    for text, code, freq, split, _ in entries:
        if not split and ' ' not in code:
            by_symbol[code].append((text, freq))
    return {key: [text for text, _ in sorted(
                    (entry for symbol in symbols for entry in by_symbol.get(names[symbol], ())),
                    key=lambda pair: -pair[1])]
            for key, symbols in initials.items()}


def pcc_four_rows(resources, keys, symbols, names):
    """Full-span ID 29 pronunciations, independent of the ForWin cursor.

    Restrict this projection to two complete Natural Code pairs. Component
    hints are not in WordResources.pcc; ASCII fallback edges are not queried.
    Yield (spelling, text, frequency), in resource order.
    """
    if len(keys) != 4:
        return
    yield from _pcc_pairs(resources, symbols.get(keys[:2], ()), symbols.get(keys[2:], ()), names)


def pcc_three_rows(resources, keys, symbols, initials, names):
    """ID 29 for an exact pair plus a Prism initial, without requiring a
    matching main-lexicon word. No odd-start or fallback spellings here.
    """
    if len(keys) == 3:
        rows = _pcc_pairs(resources, symbols.get(keys[:2], ()), initials.get(keys[2], ()), names)
        # Stream 8 merges the open syllable's pronunciations by frequency.
        yield from sorted(rows, key=lambda row: -row[2])


def _pcc_pairs(resources, first, second, names):
    spellings = dict.fromkeys(f'{names[a]},{names[b]}' for a, b in product(first, second))
    for spelling in spellings:
        for text, prob in resources.get(spelling, ()):
            yield spelling, text, prob


def _pass_rows(rows, seen, limit, text):
    n = 0
    for row in rows:
        already = text(row) in seen
        yield row, n, already, not already and n < limit
        if not already:
            n += 1
            if n >= limit:
                return


@dataclass(frozen=True)
class WordEdge:
    start: int
    end: int
    spelling: str


@dataclass(frozen=True)
class WordHead:
    seed: int
    edge: WordEdge
    text: str
    prob: float


class ForWinMerge:
    """Lazy frequency heap: 6be1c0 initializes, 6bfdc0 pops, 6bfc10 refills.

    The constructor reverses the edge vector (6bd190) then removes repeated
    *spellings*, not equal texts. A strict sift-up keeps equal scores in place;
    adjust-heap moves the right child on
    a tie before pushing the last row toward the root. Cursor index is not a
    score tie-breaker. Scope: the two ungrouped, source-0 passes.
    """

    def __init__(self, main, edges):
        self.cursors, self.heap = [], []
        for edge in self._unique(reversed(tuple(edges))):
            self._append(edge, main.cursor(edge.spelling) if edge.spelling else None)

    def _append(self, edge, cursor):
        self.cursors.append((edge, iter(cursor or ())))
        self._advance(len(self.cursors)-1)

    @classmethod
    def from_groups(cls, groups, end):
        """Already ordered, distinct cursors (no ForWin seed reversal)."""
        stream = cls(None, ())
        for spelling, entries in groups.items():
            stream._append(WordEdge(0, end, spelling), entries)
        return stream

    @staticmethod
    def _unique(edges):
        seen = set()
        for edge in edges:
            if edge.spelling not in seen:
                seen.add(edge.spelling)
                yield edge

    def _push(self, slot, head):
        h = self.heap
        while slot:
            parent = (slot - 1) // 2
            if not h[parent].prob < head.prob:
                break
            h[slot] = h[parent]
            slot = parent
        h[slot] = head

    def _advance(self, i):
        edge, cursor = self.cursors[i]
        e = next(cursor, None)
        if e is not None:
            head = WordHead(i, edge, e.text, e.prob)
            self.heap.append(head)
            self._push(len(self.heap)-1, head)

    def __iter__(self):
        h = self.heap
        while h:
            head = h[0]
            last = h.pop()
            if h:
                slot = 0
                while (left := 2*slot + 1) < len(h):
                    right = left + 1
                    child = right if right < len(h) and h[left].prob <= h[right].prob else left
                    h[slot] = h[child]
                    slot = child
                self._push(slot, last)
            self._advance(head.seed)
            yield head


def word_pass(heads, seen, limit):
    """Yield popped rows and decisions; consume no more after the cap."""
    return _pass_rows(heads, seen, limit, lambda h: h.text)


def keyed_edges(search, graph):
    """Independent seed proposal for the fixed clean profile, not the Beam.

    An uppercase one-key arc can precede an exact pair starting at offset
    one. Keep this path scoped to the supplemental stream. Graph iteration
    order for several completions is not yet the native edge-vector order.
    """
    keys, terminal = graph.keys, len(graph.keys)
    names, symbols = search.trie.names, search.prefix_words.symbols
    single = (names[i] for i in reversed(symbols.get(keys[:2], ()))) if terminal > 1 else graph.words.get(1, ())
    edges = [WordEdge(0, min(2, terminal), sp) for sp in single
             if ',' not in sp and search.main.cursor(sp) is not None]
    multi = [sp for sp in graph.words.get(terminal, ()) if ',' in sp]
    if terminal == 3:
        multi.extend(cursor_spelling(f'{keys[0].upper()} {names[i]}') for i in symbols.get(keys[1:], ()))
    full = [WordEdge(0, terminal, sp) for sp in dict.fromkeys(multi) if search.main.cursor(sp) is not None]
    return edges, full


def continuation_heads(main, key, full, prefix):
    """Resource order for the observed clean four-key continuation.

    Restart the full-span and prefix cursors, then the first-key literal
    cursor. This does not predict whether a cursor is reached or which of
    its rows survive outer dedup. Use `continuation_yields` for state order.
    """
    if len(key) != 1 or not 'a' <= key <= 'z':
        raise ValueError('expected a lowercase first key')
    for edges in (full, prefix, (WordEdge(0, 1, key.upper()),)):
        yield from ForWinMerge(main, edges)


def continuation_yields(main, key, full, prefix):
    """V3 states 12 then 18, for an exhausted clean four-key source-0 pool.

    Full-span words bypass the strict -7.5 prefix gate (0x1805de24c,
    0x1805de28b). Weaker prefix and first-key rows are queued in arrival
    order and yielded later. No outer dedup, paging or other lanes here.
    """
    deferred = []
    for head in continuation_heads(main, key, full, prefix):
        if head.edge.end < 4 and head.prob < -7.5:
            deferred.append(head)
        else:
            yield 12, head
    for head in deferred:
        yield 18, head


def admits_two_key_prefix(keys, edges):
    """Three-key step-2 routing hypothesis, separate from seed generation.

    With an exact pair at the head, a dictionary path ending in an exact
    letter can replace the prefix column's entire admission stream. A letter
    at the beginning of a full path is not the same condition. A one-key
    fallback head does not supply the exact two-key prefix column either.
    """
    if len(keys) != 3:
        raise ValueError('three-key prefix admission only')
    single, multi = edges
    return (any(e.end == 2 for e in single) and
            not any(e.end == 3 and e.spelling.rpartition(',')[2].isupper() for e in multi))
