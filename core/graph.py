"""Independent word cursors and the overlapping beam frontier."""

from dataclasses import replace

from .cursor import Cursor, Node, SpanStats, blocked_spans, ordered_nodes


def validate(keys):
    if not (isinstance(keys, str) and keys.isascii() and keys.isalpha() and keys.islower()):
        raise ValueError('expected lowercase ASCII letters')


def nodes(end, typed, symbols):
    """Ordinary uncommitted keys only, +0xf8 boundary zero. No corrections."""
    validate(typed)
    if len(typed) > 2 or end < len(typed):
        raise ValueError('expected one initial or one complete pair')
    partial = len(typed) == 1
    # 0x1802ac6b0 / 0x1802ac5e0. The unused byte in tag 25 is normalized to 0.
    record = bytes([25 if partial else 24]) + typed.encode('ascii').ljust(4, b'\0')
    return [Node(end - len(typed), end, symbol, 30 if partial else 0, record,
                 'initial' if partial else 'exact', -1, field8=int(partial))
            for symbol in symbols]


class PairGraph:
    """Live exact cursors per even start. No general odd-start segmentation."""

    def __init__(self, search):
        self.search = search
        self.keys = ''
        self.live = {}
        self.stats = {}
        self.words = {}
        self.last = {}


    def _letters(self, start):
        """Exact single-letter IDs, not the pronunciation of a Latin key."""
        s = self.search
        for cur in self.live.get(0, ()):
            for i in range(start, len(self.keys)):
                key = self.keys[i]
                symbol = s.trie.names.index(key.upper())
                letter = Node(i, i+1, symbol, 0, bytes((27, ord(key), 0, 0, 0)), 'letter', -1, field8=0)
                cur = cur.advance(s.trie, letter)
                if cur is None:
                    break
            if cur and cur.eligible(t9=False, flag_e3=s.cursor_e3):
                yield cur

    def append(self, key):
        if len(key) != 1 or not 'a' <= key <= 'z' or len(self.keys) == 60:
            raise ValueError('expected one lowercase letter within the 60-key window')
        s = self.search
        self.keys += key
        n = len(self.keys)
        odd = n % 2
        if odd:
            self.live[n-1] = [Cursor(0, s.trie.sizes[0])]
            current = nodes(n, key, s.initials[key])

        else:
            pair = self.keys[-2:]
            current = nodes(n, pair, s.prefix_words.symbols.get(pair, ()))


            self.words.pop(n-1, None)

        following, terminal = {}, {}
        for start, parents in self.live.items():
            rows = [c for node in current for p in parents
                    if (c := p.advance(s.trie, node)) is not None]
            ready = [c for c in rows if c.eligible(t9=False, flag_e3=s.cursor_e3)]
            if ready:
                terminal[start] = s.limits.trim(ready, terminal=True)
            if not odd:
                live = [c for c in s.limits.trim(rows, terminal=False) if c.children]
                if live:
                    following[start] = live
        letters = list(self._letters(n-1)) if odd else []
        if letters:
            terminal.setdefault(0, [])[:0] = letters
        cells = {(i, n): SpanStats.collect(group) for i, group in terminal.items()}
        if not odd:
            self.stats.update(cells)
        blocked = blocked_spans(self.keys, self.stats | cells)
        # Mixed Chinese + two letters has a separate terminal. As in V8, it
        # is not used as a pinyin span in the backward feasibility test.
        if n == 4:
            for cur in self._letters(2):
                terminal.setdefault(0, []).append(cur)
        if not odd:
            self.live = following
        if terminal.get(0):
            self.words[n] = [c.spelling(s.trie.names) for c in terminal[0]]
        if n == 3 and 2 in self.words:
            self.words[2] = self.words[2][-1:]  # independent prefix Word stream
        if not odd:
            self.last = terminal
        return terminal, blocked


def _outgoing(keys, i, ids, symbols, initials):
    letter = keys[i]
    pair = keys[i:i+2]
    # 0x18069fdf0 maps spellings, not the raw keys in the tag 24 record.
    lookup = letter + 'u' if letter in 'jqxy' and pair[1:] == 'v' else pair
    exact = symbols.get(lookup, ()) if len(pair) == 2 else ()
    end = i + 1
    rows = [Node(i, end, ids[letter.upper()], 0, bytes((27, ord(letter), 0, 0, 0)),
                 'letter', -1, field8=0)]
    if exact:
        rows.extend(nodes(i+2, pair, exact))
    else:
        cost = 1 if end == len(keys) else 30
        rows.extend(replace(n, field_c=cost) for n in nodes(end, letter, initials[letter]))
    return ordered_nodes(rows)


class Live:
    """Incremental equivalent of the cold Python cells (not native caching).

    On append, resolve the old last start's outgoing edges. Keep pending pair
    arrivals separate from the last key's provisional initials/Latin edges so
    the provisional cursor table is never reused as a parent.
    """

    def __init__(self, search):
        self.search = search
        self.keys = ''
        self.ids = {name: i for i, name in enumerate(search.trie.names)}
        self.root = Cursor(0, search.trie.sizes[0])
        self.frontier = {0: (self.root,)}
        self.pending = {}
        self.stats = {}

    def _edges(self, i):
        s = self.search
        return _outgoing(self.keys, i, self.ids, s.prefix_words.symbols, s.initials)

    def _advance(self, table, frontier, node):
        for start, parents in frontier.items():
            for parent in parents:
                child = parent.advance(self.search.trie, node)
                if child is None:
                    continue
                group = table.setdefault(start, {})
                previous = group.get(child.symbols)
                if previous is None or child.remaining >= previous.remaining:
                    group[child.symbols] = child

    def _terminal(self, table):
        s = self.search
        terminal = {}
        for start, group in table.items():
            rows = [c for c in group.values() if c.eligible(t9=False, flag_e3=s.cursor_e3)]
            if rows:
                terminal[start] = s.limits.trim(rows, terminal=True)
        return terminal

    def append(self, letter):
        if len(letter) != 1 or not 'a' <= letter <= 'z' or len(self.keys) == 60:
            raise ValueError('expected one lowercase letter within the 60-key window')
        self.keys += letter
        end = len(self.keys)
        settled = {}
        if end > 1:
            table = self.pending
            self.pending = {}
            for node in self._edges(end-2):
                self._advance(table if node.stop == end-1 else self.pending, self.frontier, node)
            settled = self._terminal(table)
            self.stats.update({(i, end-1): SpanStats.collect(rows) for i, rows in settled.items()})
            self.frontier = {i: self.search.limits.trim(list(group.values()), terminal=False)
                             for i, group in table.items()}
            self.frontier[end-1] = (self.root,)
        open_table = {i: group.copy() for i, group in self.pending.items()}
        for node in self._edges(end-1):
            self._advance(open_table, self.frontier, node)
        terminal = self._terminal(open_table)
        current = {(i, end): SpanStats.collect(rows) for i, rows in terminal.items()}
        return settled, terminal, blocked_spans(self.keys, self.stats | current)
