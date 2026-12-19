"""Binary dictionary primitives and PCC readings."""

import math
import string
import struct
from bisect import bisect_left
from dataclasses import dataclass

from .ltr import _f32


def u32(data, pos):
    return struct.unpack_from('<I', data, pos)[0]


def trie_keys(data, start):
    """Yield (node id, terminal key) from the breadth-first prefix tree."""
    pos = start
    vectors = []
    for i in range(10):
        if i == 4:
            pos += 8  # node and terminal counts
        size, = struct.unpack_from('<Q', data, pos)
        pos += 8
        if size > len(data) - pos:
            raise ValueError('invalid trie vector size')
        vectors.append(memoryview(data)[pos:pos + size])
        pos += (size + 7) & ~7
    children, _, parents, terminals, _, _, _, labels, lengths, ends = vectors
    if len(parents) != 4 * len(children) or len(ends) != len(parents):
        raise ValueError('inconsistent trie layout')
    keys = [b'']
    for i in range(1, len(children)):
        end = u32(ends, 4 * i)
        key = keys[u32(parents, 4 * i)] + labels[end - lengths[i]:end]
        keys.append(key)
        if terminals[i // 8] & (1 << (i % 8)):
            yield i, key


def syllables(data):
    records = 12 + u32(data, 4)
    names = sorted(key.decode('ascii') for i, key in trie_keys(data, 12)
                   if u32(data, records + 9 * (i - 1)) != 0xffffffff)
    if len(names) != 409 or names[338] != 'wei' or names[349] != 'xin':
        raise ValueError('unexpected prism_v2 syllable table')
    return names + list(string.ascii_uppercase)


def cursor_spelling(code):
    """Convert space-separated dictionary symbols, not raw keys or double pinyin."""
    symbols = code.split()
    if not all(s.isascii() and s.isalpha() and (s.islower() or len(s) == 1)
               for s in symbols):
        raise ValueError('expected lowercase syllables or uppercase letter symbols')
    # 0x180799438..507: adjacent letter IDs (409..434) omit the comma.
    return ''.join(('' if i == 0 or (symbols[i - 1].isupper() and s.isupper()) else ',') + s
                   for i, s in enumerate(symbols))


def integers(blob):
    """Group Varint: each control byte gives the widths of four integers."""
    pos = 0
    while pos < len(blob):
        control = blob[pos]
        pos += 1
        for _ in range(4):
            end = pos + 1 + (control & 3)
            if end > len(blob):
                raise ValueError('truncated group varint')
            yield blob[pos] if end == pos + 1 else int.from_bytes(blob[pos:end], 'little')
            if end == len(blob):
                return
            pos = end
            control >>= 2


def word_records(blob, main=False):
    """Preserve the main dictionary's integer tag set for entry construction."""
    fields = iter(integers(blob))
    try:
        for _ in range(next(fields)):
            chars = [chr(next(fields)) for _ in range(next(fields))]
            freq = next(fields)
            tags = ()
            if main:
                count = next(fields)
                if count:
                    tags = tuple([next(fields) for _ in range(count)])
                if next(fields):  # optional extra field
                    next(fields)
            yield ''.join(chars), freq, tags
    except StopIteration as exc:
        raise ValueError('incomplete word record') from exc
    if next(fields, None) is not None:
        raise ValueError('unrecognized trailing fields')


def _groups(data, names, *, chars_only=False, pcc=False):
    """Walk the shared v8/v4 syllable index without assuming a value codec."""
    tag = u32(data, len(data) - 32)
    if pcc and (tag != 4 or data[4] != 5):
        raise ValueError('unexpected PCC dictionary')
    if chars_only and tag != 50:
        raise ValueError('single characters require the v8 main dictionary')
    if tag == 50:  # bwcnmacv8: 28-byte nodes throughout
        depth, pos, values = struct.unpack_from('<III', data, 8)
        if not 1 <= depth <= 64 or pos != 40 + 8 * depth:
            raise ValueError('unexpected v8 header')
        sizes = struct.unpack_from(f'<{depth}Q', data, 40)
        end = pos + 28 * sum(sizes)
    elif tag == 4 and (not data[4] or pcc):  # cell: implicit root symbols, then u16 IDs
        values, pos, depth = struct.unpack_from('<IIB', data, 25)
        sizes = (u32(data, 13), *struct.unpack_from(f'<{depth}I', data, 38))
        end = pos + 16 * sizes[0] + 18 * sum(sizes[1:])
    else:
        raise ValueError(f'unsupported dictionary tag={tag}, flags={data[4]}')
    if sizes[0] != len(names) or end != values or end > len(data) - 32:
        raise ValueError('unexpected dictionary layout')

    parents = []
    for level, size in enumerate(sizes):
        if level and chars_only:
            break
        if level and size != len(parents):
            raise ValueError('incomplete child ranges')
        children = []
        for i in range(size):
            if tag == 50:
                symbol, _, _, offset, length, first, count = struct.unpack_from('<7I', data, pos)
                pos += 28
            else:
                symbol = i
                if level:
                    symbol, = struct.unpack_from('<H', data, pos)
                    pos += 2
                offset, length, first, count = struct.unpack_from('<4I', data, pos)
                pos += 16
            code = parents[i] + ' ' + names[symbol] if level else names[symbol]
            if count:
                if (first != len(children) or level + 1 == len(sizes)
                        or first + count > sizes[level + 1]):
                    raise ValueError('invalid child range')
                children.extend([code] * count)
            # v8 uses byte lengths even at the root; v4 root lengths are counts.
            if length and (level or chars_only or pcc):
                if pcc and not level:
                    # The next offset delimits the group, including at the
                    # transition from implicit roots to explicit u16 symbols.
                    length = u32(data, pos + (2 if i + 1 == size else 0)) - offset
                begin = values + offset
                if length <= 0 or begin + length > len(data) - 32:
                    raise ValueError('invalid word group offset')
                yield code, data[begin:begin + length], tag
        parents = children


def packed_text(fields):
    """Byte length followed by little-endian u32 chunks (PCC and jianpin)."""
    size = next(fields)
    if not 1 <= size <= 256:
        raise ValueError('invalid packed string length')
    raw = bytearray()
    while len(raw) < size:
        raw.extend(next(fields).to_bytes(4, 'little'))
    return raw[:size].decode('utf-8')


def pcc_entries(data, names):
    """PCC lookup keys can be misreadings or component names, not pronunciations."""
    for code, blob, _ in _groups(data, names, pcc=True):
        fields = integers(blob)
        try:
            for _ in range(next(fields)):
                word = ''.join([chr(next(fields)) for _ in range(next(fields))])
                freq, version, flag, split = [next(fields) for _ in range(4)]
                if version != 1 or flag not in (0, 1) or split not in (0, 1):
                    raise ValueError('unknown PCC entry type')
                if split:
                    reading = packed_text(fields)
                    count = 1
                else:
                    if next(fields) != 0:
                        raise ValueError('unknown PCC extension')
                    reading = ''
                    count = next(fields)
                notes = []
                for _ in range(count):
                    # Byte range in UTF-8, e.g. 0x0306 identifies the second Han.
                    start, end = divmod(next(fields), 256)
                    if start % 3 or end != start + 3 or end > 3 * len(word):
                        raise ValueError('invalid PCC annotation range')
                    notes.append((start // 3, packed_text(fields)))
                yield word, code, freq, reading, notes
        except StopIteration as exc:
            raise ValueError('incomplete PCC record') from exc
        if next(fields, None) is not None:
            raise ValueError('unrecognized PCC fields')


def fingerprint(key):
    """0x1801a22ee and 0x1801a2470. Enumeration doesn't require cityhash."""
    from cityhash import CityHash32, CityHash64WithSeed

    return CityHash32(key), CityHash64WithSeed(key, 0x1dbba5) & 0xffffffff


class HashTable:
    """An index over the original bytes, without materializing all records."""

    def __init__(self, data):
        if len(data) < 8 or u32(data, 0) != 0x80000001:
            raise ValueError('unsupported hash table version')
        count = u32(data, 4)
        if not 0 < count <= (len(data) - 8) // 8:
            raise ValueError('invalid bucket count')
        self.count = count
        self.data = data
        self.offsets = struct.unpack_from(f'<{count}I', data, 8) + (len(data),)
        if self.offsets[0] != 8 + count * 4:
            raise ValueError('invalid first bucket offset')
        for i in range(count):
            start, stop = self.offsets[i:i + 2]
            if not start + 4 <= stop <= len(data):
                raise ValueError('invalid bucket bounds')
            n = u32(data, start)
            if start + 4 + n * 6 > stop:
                raise ValueError('invalid bucket index size')
            if self._end(start, n, n) != stop:
                raise ValueError('invalid bucket payload size')

    def _end(self, start, n, j):
        # Cumulative byte ends, relative to the first payload in this bucket.
        ends = start + 4 + n * 4
        base = ends + 2 * n
        if not j:
            return base
        return base + struct.unpack_from('<H', self.data, ends + 2 * (j - 1))[0]

    def lookup(self, key):
        """0x1801a24d9: lower bound in the selected bucket, no stored key text."""
        bucket, target = fingerprint(key)
        i = bucket % self.count
        start, stop = self.offsets[i:i + 2]
        n = u32(self.data, start)

        def at(j):
            return u32(self.data, start + 4 + 4 * j)

        j = bisect_left(range(n), target, key=at)
        if j == n or at(j) != target:
            return None
        lo, hi = self._end(start, n, j), self._end(start, n, j + 1)
        if not start + 4 + n * 6 <= lo < hi <= stop:
            raise ValueError('invalid hash record bounds')
        return self.data[lo:hi]

    def records(self):
        """Scan and check every fingerprint and offset, including unqueried ones."""
        for i in range(self.count):
            start, stop = self.offsets[i:i + 2]
            n = u32(self.data, start)
            lo = self._end(start, n, 0)
            prev = -1
            for j in range(n):
                key = u32(self.data, start + 4 + 4 * j)
                hi = self._end(start, n, j + 1)
                if key <= prev or not lo < hi <= stop:
                    raise ValueError('invalid hash record order or bounds')
                yield i, key, self.data[lo:hi]
                prev, lo = key, hi


@dataclass(frozen=True)
class MainEntry:
    text: str
    weight: int
    prob: float
    tags: tuple

    # 0x1802cbb3c / 0x1807b6037 and the output variant at 0x1807b7776.
    dict_id = 0
    tag = 3


class MainLexicon:
    def __init__(self, data):
        # 0x1807b63c2..401. High-bit totals have an additional trailer word;
        # reject that layout rather than reading the wrong pointer/version.
        if len(data) < 61 or struct.unpack_from('<II', data, len(data) - 32) != (3, 1):
            raise ValueError('invalid bwcnmac footer')
        self.total, = struct.unpack_from('<Q', data, len(data) - 48)
        if not 0 < self.total < 2**63 or data[-49] != 17:
            raise ValueError('unsupported bwcnmac layout')
        start = u32(data, len(data) - 53)
        if not 0 < start < len(data) - 53:
            raise ValueError('invalid bwcnmac hash offset')
        self.table = HashTable(memoryview(data)[start:-53])

    def _entries(self, raw):
        # One counter per iterator, NOT the absolute row position. The base
        # log score is narrowed before the double-precision subtraction.
        low = 0
        for text, weight, tags in word_records(raw, main=True):
            if not text or not weight:
                raise ValueError('invalid bwcnmac word or weight')
            prob = _f32(math.log10(weight / self.total))
            if weight == 1:
                low += 1
                prob = _f32(prob - low * 1e-5)
            yield MainEntry(text, weight, prob, tags)

    def cursor(self, spelling):
        """Independent file-order iterator or None on miss; decode on demand."""
        raw = self.table.lookup(spelling.encode('ascii'))
        return self._entries(raw) if raw else None

    def lookup(self, spelling):
        """Exact, case-sensitive spelling, e.g. 'wei,xin'. Preserve file order."""
        return tuple(self.cursor(spelling) or ())
