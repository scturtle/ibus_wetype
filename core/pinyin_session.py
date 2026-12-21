"""Incremental pinyin columns and neural ranking."""

from itertools import accumulate

from .beamcut import Column, ColumnPath
from .edges import Span, english_edges
from .jianpin import InitialSpan
from .nnlm import VocabularyBoost
from .pathscore import PathState
from .pinyin_graph import build_graph

MAX_KEYS = 60


def completions(path):
    """Tag 3 describes the typed fragment, not the missing letters."""
    for link in path.trace:
        pos = link.span.start
        records = link.span.records
        for i in range(0, len(records), 5):
            tag = records[i]
            if tag == 3:
                size = records[i+3] & 63
                yield pos, records[i+1:i+1+size].decode('ascii')
                pos += size
            elif tag not in (0, 2):
                pos += 2 if tag == 23 else 1


def path_class(path, end):
    """K36 for unedited ordinary T26, including mixed English paths."""
    if any(link.entry.dict_id == 1 for link in path.trace):
        return 65535
    if not path.beam.field234:
        return 0
    parts = list(completions(path))
    if len(path.text) == end or sum(len(t) for _, t in parts) == end:
        return 2
    if len(parts) == 1 and parts[0][0] + len(parts[0][1]) == end:
        return 1
    return 3


def column_class(rows, end):
    """Test consensus over three, mixed classes over five."""
    kinds = [path_class(p, end) for p in rows[:5]]
    head = set(kinds[:3])
    leader = head.pop() if len(head) == 1 else 65535
    if leader in (1, 65535) and set(kinds) == {0, 1}:
        return 11
    return leader


class PinyinBoost(VocabularyBoost):
    """Unlike the double-pinyin gate, plain tag-3 completions compete for K25."""

    def eligible(self, rows, *, initial=False, cap=None):
        if not rows:
            return []
        first = rows[0].beam
        size = len(rows[0].text)
        if first.depth < 2 or size > self.max_chars or first.flag1f8 or not (first.flag228 or first.field234):
            return []
        width = 5 if cap is None else cap
        # The ordinary records have zero tolerance for
        # differences in +234 and +24c, and for a depth increase.
        return [i for i, path in enumerate(rows[:width])
                if path.beam.field234 == first.field234 and not path.beam.field238
                and path.beam.depth <= first.depth and len(path.text) == size
                and not (path.beam.depth > 1 and path.beam.flag1f8 and path.beam.flag1f9)]

    def promote(self, rows, model, leader):
        # A pair-hit leader selects the
        # three-row record for classes 0/1/2, not for mixed or unknown.
        cap = 3 if rows and rows[0].state.flag252 and leader in (0, 1, 2) else 5
        scores = {}
        ranked = self.rank(rows, model, cap=cap, neural=scores, score_shared=True)
        if not scores and self.eligible(rows, cap=cap) and all(c in model.ids for c in rows[0].text):
            scores[0] = model.score([rows[0].text], streaming=True)[0]
        # A multi-link English leader can be scanned even when it has
        # no vocabulary score. An English word counts as one unit.
        mixed = (rows and rows[0].beam.field22c and rows[0].beam.depth > 1
                 and rows[0].beam.field268 <= self.max_chars)
        if scores or mixed:
            # Visited but rejected by the depth/length test: K3/6/27/28
            # survive even though no K25 was computed for this path.
            for i in range(min(cap, len(rows))):
                scores.setdefault(i, 0.)
        return ranked, scores


class PinyinSession:
    """Build one new column per key, not all historical columns from the final graph.

    E.g. the 'weix' parent of an English 'in' is still 微信 when the open
    'weixin' graph no longer has a partial x at that position. All prior
    columns stay immutable, so popping a key also restores the NNLM order.
    """

    def __init__(self, search, model):
        self.search, self.model = search, model
        self.clear()

    def clear(self):
        self.keys = ''
        self.breaks = ()
        self.columns = [[ColumnPath(PathState.start(flag228=True), '', ())]]
        self.history = [Column(1, False, True)]
        self.neural = [{}]
        self.leaders = [0]
        self.graph = None

    def accepts(self, code):
        """Apply the same forced syllable boundaries to auxiliary dictionaries."""
        return not self.breaks or set(self.breaks).issubset(accumulate(map(len, code.split())))

    def _incoming(self, keys, screened):
        s, end = self.search, len(keys)
        seen = set()
        for start, group in enumerate(screened):
            for stop, cursor in group:
                if stop != end:
                    continue
                spelling = cursor.spelling(s.trie.names)
                entries = s.main.cursor(spelling)
                if entries is not None:
                    seen.add(spelling)
                    yield Span(start, stop, spelling, cursor.records(), cursor), entries
        # ID 1 consumes the completion quota before shrink, even if the
        # eventual mixed-language path never reaches either output batch.
        last_break = self.breaks[-1] if self.breaks else 0
        for start in range(max(last_break, end - s.english_limit), end):
            if self.columns[start]:
                for span, entry in english_edges(s.english, keys, start, align=True):
                    seen.add(span.spelling)
                    yield span, [entry]

        # Initials are a separate stream. Only earlier dictionary and
        # English edges suppress a reading; preserve ties within this stream.
        for start in range(max(0, end - s.associations.max_length), end):
            for hit in s.associations.completions(keys[start:]):
                if hit.spelling not in seen:
                    entries = s.main.cursor(hit.spelling)
                    if entries is not None:
                        yield InitialSpan(start, end, hit.spelling, hit.records()), entries

    def advance(self, key, *, separate=False):
        if not isinstance(key, str) or len(key) != 1 or not 'a' <= key <= 'z':
            raise ValueError('expected one lowercase T26 key')
        if len(self.keys) == MAX_KEYS:
            return False
        keys = self.keys + key
        if separate and self.keys:
            self.breaks += (len(self.keys),)
        graph = build_graph(keys, self.search, self.breaks)
        incoming = self._incoming(keys, graph[1])
        width, rows, flag = self.search._expand(keys, len(keys), incoming, self.columns, self.history)
        leader = column_class(rows, len(keys))
        ranked, scores = self.search.boost.promote(rows, self.model, leader)
        self.keys, self.graph = keys, graph
        self.columns.append(ranked)
        self.history.append(Column.saved(len(ranked), width, flag18=flag))
        self.leaders.append(leader)
        self.neural.append(scores)
        return True

    def backspace(self):
        if not self.keys:
            return False
        self.keys = self.keys[:-1]
        if self.breaks and self.breaks[-1] == len(self.keys):
            self.breaks = self.breaks[:-1]
        self.columns.pop()
        self.history.pop()
        self.leaders.pop()
        self.neural.pop()
        self.graph = None
        return True

    def candidates(self, limit=45):
        return [text for text, _ in self.choices(limit)]

    def choices(self, limit=45):
        """Return (text, consumed keys) in lookup-table order."""
        if type(limit) is not int or limit < 1:
            raise ValueError('expected a positive limit')
        if not self.keys:
            return []
        if self.graph is None:
            self.graph = build_graph(self.keys, self.search, self.breaks)
        arcs, screened = self.graph
        return self.search._results(self, arcs, screened[0], min(limit, 45))
