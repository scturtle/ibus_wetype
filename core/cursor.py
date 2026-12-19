"""Natural Code graph nodes, trie cursors and span screening."""

import struct
from dataclasses import dataclass, replace

from .lexicon import cursor_spelling
from .parameters import Parameters


@dataclass(frozen=True)
class Node:
    start: int
    stop: int
    symbol: int
    field_c: int
    records: bytes
    operation: str
    pos: int  # edit offset within the typed span, -1 if not applicable
    flag2: bool = False
    field8: int | None = None  # +8..+b, not part of the set comparator

    @property
    def key(self):
        # 0x1802ac4d0 / 0x1802ac3c0: signed int32s, then unsigned tags.
        # The other four bytes of each record do NOT break ties.
        return self.symbol, self.field_c, self.records[::5]


def ordered_nodes(nodes):
    """First equivalent insertion wins within each [start, stop) set."""
    unique = {}
    for node in nodes:
        unique.setdefault((node.start, node.stop, node.key), node)
    return [unique[k] for k in sorted(unique)]


@dataclass(frozen=True)
class Limits:
    terminal: int
    forward: int
    reserve: int
    single: int

    @classmethod
    def read(cls, data, *, t9, field330):
        if type(t9) is not bool or type(field330) is not int:
            raise ValueError('expected layout and session field330')
        hp = Parameters(data)
        # 0x18073ce80, 73ce20 and 73cee0 are different hp views.
        terminal, = struct.unpack_from('<I', data, hp.slot(12, 1) + 4*t9)
        forward, = struct.unpack_from('<I', data, hp.slot(7, 2) + 8*t9)
        reserve, single = struct.unpack_from('<II', data, hp.slot(13, 2))
        if field330 > 0:
            forward = 30 if t9 else 50
        return cls(terminal or 100, forward or (30 if t9 else 100), reserve or 20, single or 30)

    def trim(self, rows, *, terminal):
        """0x1806e3010. Input is a sequence of distinct cursors in table order."""
        limit = self.terminal if terminal else self.forward
        if len(rows) <= limit:
            return rows  # even leaves remain in a small forward table
        exact, single, other = [], [], []
        for row in rows:
            if not terminal and not row.children:
                continue
            if row.remaining == 61:
                exact.append(row)
            elif len(row.symbols) == 1 and row.completions:
                single.append(row)
            else:
                other.append(row)

        def take(group, count):
            if len(group) <= count:
                return group
            # nth_element followed by sorting the retained prefix. Symbols
            # uniquely identify rows within the table, so there are no ties.
            def key(row):
                priority = row.word_priority if terminal else row.child_priority
                return -priority, -row.remaining, row.symbols
            return sorted(group, key=key)[:count]

        spare = limit - len(exact) - len(single)
        if spare < self.reserve:
            if not terminal:
                single = take(single, self.single)
            spare = self.reserve
        return take(other, spare) + single + exact


@dataclass(frozen=True)
class Cursor:
    first: int
    children: int
    size: int = 0
    word_priority: int = 0
    child_priority: int = 0
    symbols: tuple[int, ...] = ()
    nodes: tuple[Node, ...] = ()
    remaining: int = 61  # +0x68, NOT a Beam score
    completions: int = 0
    corrections: int = 0
    field72: int = 0
    all_initials: bool = True
    all_pinyin: bool = True

    def accepts(self, node):
        """0x18069de70, before even attempting the v8 lookup."""
        if node.field8 is None:
            raise ValueError('missing cursor node flags')
        if not 0 <= node.field_c <= self.remaining:
            return False
        if node.field8 >> 24 and (self.field72 > 1 or self.completions or self.corrections):
            return False
        if node.field8 & 0x00ff00ff and self.field72:
            return False
        return node.symbol != -1 or bool(self.symbols)

    def advance(self, trie, node):
        if not self.accepts(node):
            return None
        nodes = self.nodes + (node,)
        if node.symbol == -1:
            return replace(self, nodes=nodes)  # separator does not consume a symbol
        if not self.children:
            return None
        result = trie.seek(len(self.symbols), self.first, self.children, node.symbol)
        if result is None:
            return None
        word, child, _, size, first, children = result
        flags = node.field8
        completion = bool(flags & 0xff)
        return Cursor(first, children, size, word, child, self.symbols + (node.symbol,), nodes,
                      self.remaining - node.field_c, self.completions + completion,
                      self.corrections + (not completion and bool(flags & 0x10000)),
                      self.field72 + bool(flags >> 24), self.all_initials and bool(flags & 0x100),
                      self.all_pinyin and node.symbol < 409)

    def eligible(self, *, t9, flag_e3):
        # 0x18069c1e7..21a. Screening the word does not block its children.
        if not self.size or (not t9 and self.all_initials and len(self.symbols) != 1):
            return False
        return not (flag_e3 and not self.all_pinyin and self.completions)

    @property
    def edits(self):
        return tuple(n for n in self.nodes if n.field8 & 0x10000)

    def spelling(self, names):
        return cursor_spelling(' '.join(names[i] for i in self.symbols))

    def records(self):
        """0x18069d430: leading tag 0, tag 2 between symbols, explicit breaks."""
        if not self.symbols:
            raise ValueError('empty v8 cursor')
        out = bytearray(5)
        for node in self.nodes:
            if node.symbol == -1:
                if len(out) > 5:
                    del out[-5:]
                out.extend(node.records[-5:])
            else:
                out.extend(node.records)
                out.extend(b'\x02\0\0\0\0')
        del out[-5:]
        last = self.nodes[-1]
        if last.symbol == -1 and last.records[2] & 2:
            out.extend(last.records)
        return bytes(out)


@dataclass(frozen=True)
class SpanStats:
    """Nonempty +0x220 cell. Cost is the negation of the signed field +0x1c."""
    cost: int
    has_pinyin: bool  # +0x18, ANY pinyin symbol, not cursor.all_pinyin

    @classmethod
    def collect(cls, cursors):
        # 0x18069c437..4c8: independent reductions AFTER terminal trimming.
        return cls(61 - max(c.remaining for c in cursors),
                   any(i < 409 for c in cursors for i in c.symbols))


def blocked_spans(keys, cells, *, start=0, history_end=None):
    """Return +0x1a marks for nonempty, freshly built v8 cells (not +0x240).

    cells[(i,j)] describes keys[i:j]. history_end is the last deque boundary
    only when +0x128 >= 2. No history is assumed for a cold search.
    """
    n = len(keys)
    if not 0 <= start < n or (history_end is not None and not 0 <= history_end <= n):
        raise ValueError('invalid span search boundary')
    rows = [[] for _ in keys]
    for (i, j), cell in cells.items():
        if not start <= i < j <= n or not 0 <= cell.cost <= 61:
            raise ValueError('invalid v8 span or cost')
        rows[i].append(j)

    for stops in rows:
        stops.sort()

    # 0x180546638..674b, 69a510/5a0/540. Minimize word count first, then
    # spent cursor budget. The last boundary has a separate global record.
    blocked = set()
    forward = {start: (0, 0)}
    for i in range(start, n):
        left = forward.get(i)
        for j in rows[i]:
            if (left is None or (n in forward and left[0] - 1 > forward[n][0])
                    or (j < n and keys[j] in "',")):
                blocked.add((i, j))
                continue
            cell = cells[i, j]
            if not cell.has_pinyin and (history_end is None or j > history_end):
                continue  # No forward update; NOT a +0x1a mark.
            path = left[0] + 1, left[1] + cell.cost
            if j not in forward or path < forward[j]:
                forward[j] = path

    # 0x1805432d0: never recheck the first row. 69a6b0 updates the suffix
    # BEFORE 69a450 tests this span, even if that test subsequently rejects it.
    if n not in forward:  # +0x24 stays zero, so no later row can pass.
        return blocked | {(i, j) for i, j in cells if i > start}
    count, cost = forward[n]
    ceiling = count + (2 if 2 <= count <= 4 else 1)
    threshold = 51 if count == 1 else 75
    suffix = {n: (0, 0)}
    for i in range(n - 1, start, -1):
        for j in rows[i]:
            if (i, j) in blocked:
                continue
            if j not in suffix:
                blocked.add((i, j))
                continue
            right = suffix[j]
            tail = right[0] + 1, right[1] + cells[i, j].cost
            if i not in suffix or tail < suffix[i]:
                suffix[i] = tail
            left = forward[i]
            words = left[0] + tail[0]
            delta = (words - count) * 50 + left[1] + tail[1] - cost
            if words > ceiling or (words != count and abs(delta) >= threshold):
                blocked.add((i, j))
    return blocked
