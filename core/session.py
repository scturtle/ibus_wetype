"""Incremental decoding. Only settled columns become parents."""

from .beamcut import Column, ColumnPath
from .edges import Span, english_edges, exact_english_suffix
from .graph import Live, PairGraph
from .pathscore import PathState


class Session:
    def __init__(self, search, model):
        self.search = search
        self.model = model
        self.clear()

    def clear(self):
        self.graph = PairGraph(self.search)
        self.columns = [[ColumnPath(PathState.start(flag228=True), '', ())]]
        self.history = [Column(1, False, True)]
        self.neural = {}
        self.live = Live(self.search)

    def backspace(self):
        # Lookahead changes the preceding column, so merely popping is incorrect.
        remaining = self.keys[:-1]
        self.clear()
        for key in remaining:
            self.advance(key)

    @property
    def keys(self):
        return self.graph.keys

    def advance(self, key):
        """Append a key, or return False at the 60-key input boundary."""
        if len(self.keys) == 60:
            return False
        settled, terminal, blocked = self.live.append(key)
        if len(self.keys) < 10:
            self._advance_short(key)
        else:
            n = len(self.keys)
            self.graph.append(key)
            self.columns.append([])
            self.history.append(Column(0, True))
            self._dual_column(n, settled, blocked, settle=True)
            self._dual_column(n + 1, terminal, blocked)
        return True

    def _advance_short(self, key):
        terminal, blocked = self.graph.append(key)
        n = len(self.graph.keys)
        self.columns.append([])
        self.history.append(Column(0, True))
        if n % 2 and n > 1:
            # Only this previous column gains one key of lookahead. Older
            # parent links, LM states and neural scores stay unchanged.
            self._column(n-1, self.graph.last, blocked, settle=True)
        if n % 2 == 0:
            self.columns[n-1] = []
            self.history[n-1] = Column(0, True)
        self._column(n, terminal, blocked)

    def _column(self, end, terminal, blocked, *, settle=False):
        incoming = self._incoming(end, terminal, blocked)
        self._apply_column(end, incoming, settle=settle)

    def _incoming(self, end, terminal, blocked):
        s = self.search
        incoming = []
        for start, group in sorted(terminal.items()):
            if not self.columns[start] or (start, end) in blocked:
                continue
            for cursor in group:
                spelling = cursor.spelling(s.trie.names)
                entries = s.main.cursor(spelling)
                if entries is not None:
                    incoming.append((Span(start, end, spelling, cursor.records(), cursor), entries))
        return incoming

    def _dual_column(self, end, terminal, blocked, *, settle=False, extra_edges=()):
        s = self.search
        keys = self.keys[:end]
        incoming = self._incoming(end, terminal, blocked)
        fallback = not incoming
        for start in range(max(0, end-3), end):
            if not self.columns[start]:
                continue
            size = end-start
            if size == 2:
                incoming.extend(exact_english_suffix(s.english, keys))
            elif size == 3:
                incoming.extend((span, (entry,)) for span, entry in english_edges(s.english, keys, start, align=True)
                                if not settle or not span.completion)
            elif settle and fallback:
                # A literal English letter seeds a linked column when the
                # screened ForWin stream has no edge. It isn't an extra
                # completion competitor for every complete Mandarin column.
                incoming.extend((edge, (row,)) for edge, row in english_edges(s.english, keys, start, only_letter=True))
            elif not settle and start % 2:
                incoming.extend((edge, (row,)) for edge, row in english_edges(s.english, keys, start))
        incoming.extend(extra_edges)
        # Rank historical paths on either phase, but keep the old even-only
        # cache passed to independent Word display.
        self._apply_column(end, incoming, settle=settle, remember_neural=end % 2 == 0)

    def _apply_column(self, end, incoming, *, settle=False, remember_neural=True):
        s = self.search
        width, rows, flag = s._column(self.graph.keys, end, incoming, self.columns, self.history)
        if settle and rows:
            scores = {}
            if remember_neural:
                self.neural[end] = scores
            rows = s.boost.rank(rows, self.model, neural=scores, score_shared=True)
        self.columns[end] = rows
        self.history[end] = Column.saved(len(rows), width, flag18=flag)

    def candidates(self, limit=45):
        if limit < 1:
            raise ValueError('expected a positive limit')
        if not self.keys:
            return []
        texts = self.search._results(self, limit)
        hints = self.search.hints.get(self.graph.keys)
        if hints and limit > 4:
            # Observed display insertion, not part of the suspended Beam pool.
            # Most start at rank 5. Other special groups can move that boundary.
            texts = list(dict.fromkeys(texts[:4] + hints + texts[4:]))[:limit]
        return texts
