"""Second-level words and fixed-position CKVD candidates."""

import math
import struct

from .lexicon import u32

MISSING = 0xffffffff


def _vectors(data, layout):
    """Read aligned byte vectors. Bitmap vectors also carry counts and rank indexes."""
    pos = 0
    def vector():
        nonlocal pos
        if pos + 8 > len(data):
            raise ValueError('missing SLWD vector')
        size, = struct.unpack_from('<Q', data, pos)
        pos += 8
        if size > len(data) - pos:
            raise ValueError('truncated SLWD vector')
        vec = data[pos:pos + size]
        pos += (size + 7) & ~7
        return vec

    for kind in layout:
        vec = vector()
        if kind == 'b':
            if pos + 8 > len(data) or u32(data, pos) > len(vec) * 8:
                raise ValueError('invalid SLWD bitmap')
            pos += 8
            for _ in range(3):  # auxiliary rank/select tables
                vector()
        yield vec
    if pos != len(data):
        raise ValueError('unexpected SLWD vector layout')


def _bit(bits, i):
    return (bits[i // 8] >> (i % 8)) & 1


def _codebook(data, parse_symbol):
    edges, text, lengths, ends = _vectors(data, 'vvvv')
    count = len(lengths)
    if not 3 <= count <= 1_000_000 or len(edges) != 8 * count or len(ends) != 4 * count:
        raise ValueError('invalid Huffman codebook size')
    nodes = list(struct.iter_unpack('<II', edges))
    symbols = [None] * count
    pos = 0
    for i, (left, right) in enumerate(nodes):
        end = u32(ends, 4 * i)
        if end != pos + lengths[i] or end > len(text):
            raise ValueError('invalid Huffman symbol offset')
        if left or right:
            if not i < left < right < count or end != pos:
                raise ValueError('invalid Huffman branch')
            continue
        raw = bytes(text[pos:end])
        pos = end
        if raw.isdigit() and 1 <= int(raw) <= 65535:
            symbols[i] = int(raw)
        else:
            symbols[i] = parse_symbol(raw)
    if pos != len(text) or symbols[0] is not None:
        raise ValueError('unused Huffman symbol data')

    # Resolve the first 12 bits in one lookup. Longer codes resume at a subtree.
    prefix = []
    for bits in range(4096):
        node = 0
        for shift in range(11, -1, -1):
            node = nodes[node][(bits >> shift) & 1]
            if symbols[node] is not None:
                break
        prefix.append((12 - shift, node, symbols[node]))
    return nodes, symbols, prefix


def _decode(blob, codec):
    nodes, symbols, prefix = codec
    size = len(blob)
    if not 0 < size < 16384:
        raise ValueError('invalid Huffman block length')
    # First three bits give the trailing zero count. Append 12 lookup bits.
    padding = blob[0] >> 5
    bits = int.from_bytes(blob, 'big') << 12
    shift = size * 8 - 3
    if shift <= padding or bits & ((1 << (12 + padding)) - 1):
        raise ValueError('invalid Huffman padding')
    word = ''
    code = []
    while shift > padding:
        width, node, symbol = prefix[(bits >> shift) & 4095]
        shift -= width
        while symbol is None:
            if shift <= padding:
                raise ValueError('truncated Huffman code')
            shift -= 1
            node = nodes[node][(bits >> (shift + 12)) & 1]
            symbol = symbols[node]
        if isinstance(symbol, int):  # numeric leaf terminates a word
            if not word or shift < padding:
                raise ValueError('invalid Huffman word boundary')
            yield word, ' '.join(code), symbol
            word = ''
            code = []
        else:
            word += symbol[0]
            code.append(symbol[1])
    if word or shift != padding:
        raise ValueError('incomplete Huffman block')


def _slwd_symbol(raw, names):
    # UTF-8 Han character + base-255 syllable ID (high digit is ASCII).
    if len(raw) < 3 or raw[-2] == 255 or raw[-1] not in b'01':
        raise ValueError('unknown SLWD symbol')
    idx = raw[-2] + 255 * (raw[-1] - ord('0'))
    char = raw[:-2].decode('utf-8')
    if len(char) != 1 or idx >= len(names):
        raise ValueError('invalid SLWD character or syllable')
    return char, names[idx]


def _ckvd_symbol(raw):
    char, _, code = raw.partition(b'\x01')
    char = char.decode('utf-8')
    if len(char) != 1 or not code.isalpha() or not code.islower():
        raise ValueError('invalid CKVD character or syllable')
    return char, code.decode('ascii')


class CompactKV:
    """CompactKVLargeDict v38. Query by concatenated lowercase pinyin, not ZRM."""

    _digits = str.maketrans('abcdefghijklmnopqrstuvwxyz', '22233344455566677778889999')

    def __init__(self, data):
        limit = len(data) - 32
        if limit < 20 or u32(data, 0) != 1 or u32(data, limit) != 38:
            raise ValueError('unexpected CKVD header or version')
        self.count = u32(data, 8)
        tree = 16 + 4 * self.count
        if not self.count or tree > limit or 8 + u32(data, tree - 4) != limit:
            raise ValueError('invalid CKVD offset table')
        self.first = 8 + u32(data, 12)
        if not tree < self.first < limit:
            raise ValueError('invalid CKVD codebook offset')
        self.data = memoryview(data)[:limit]
        self.codec = _codebook(self.data[tree:self.first], _ckvd_symbol)

    def _bucket(self, index):
        # Both offsets are relative to byte 8. Empty buckets are legal.
        start = 8 + u32(self.data, 12 + 4 * index)
        end = 8 + u32(self.data, 16 + 4 * index)
        if not self.first <= start <= end <= len(self.data):
            raise ValueError('invalid CKVD bucket offset')
        if start < end:
            yield from _decode(self.data[start:end], self.codec)

    def _index(self, key):
        from cityhash import CityHash32

        # 0x1807ba557..5f6 shifts the alphabetic key on a T9 collision.
        i = CityHash32(key) % self.count
        if CityHash32(key.translate(self._digits)) % self.count == i:
            i = (i + 1) % self.count
        return i

    def lookup(self, key):
        if not (key.isascii() and key.isalpha() and key.islower()):
            raise ValueError('expected unseparated lowercase CKVD pinyin')
        for word, code, weight in self._bucket(self._index(key)):
            # 0x1807ba823..8e5 strips delimiters, then checks length and bytes.
            if code.replace(' ', '') == key:
                yield word, code, weight


class SecondLevelDict:
    def __init__(self, data, names):
        if (len(data) < 48 or struct.unpack_from('<II', data, len(data) - 32) != (42, 1)
                or u32(data, 0) != 1):
            raise ValueError('unsupported SLWD header')
        self.total = u32(data, 4)
        data = memoryview(data)[:-32]
        pos = 12 + u32(data, 8)
        if pos + 4 > len(data):
            raise ValueError('truncated SLWD trie')
        end = pos + 4 + u32(data, pos)
        if end >= len(data):
            raise ValueError('truncated SLWD codebook')
        (self.exact, _, counts, self.last, self.labels, self.low,
         self.lengths, self.ends, self.offsets) = _vectors(data[12:pos], 'bbvvvbvvv')
        self.nodes = len(counts)
        if (not self.nodes or len(self.exact) * 8 < self.nodes or len(self.lengths) != self.nodes
                or len(self.low) * 8 < len(self.labels)
                or any(len(v) != self.nodes * 4 for v in (self.last, self.ends, self.offsets))
                or u32(self.last, 4 * (self.nodes - 1)) != self.nodes - 1
                or u32(self.ends, 4 * (self.nodes - 1)) != len(self.labels)):
            raise ValueError('invalid SLWD trie dimensions')
        self.names = names
        self.codec = _codebook(data[pos + 4:end], lambda raw: _slwd_symbol(raw, names))
        self.values = data[end:]

    def entry_prob(self, weight):
        """0x1807e1deb: SLWD tag 3 probability, not a CKVD or main-table score."""
        if not self.total:
            raise ValueError('invalid SLWD probability denominator')
        if type(weight) is not int or not 1 <= weight <= 65535:
            raise ValueError('expected a positive uint16 SLWD weight')
        return struct.unpack('<f', struct.pack('<f', math.log10(weight / self.total)))[0]

    def _block(self, offset):
        size = 0
        for shift in range(0, 35, 7):
            if offset >= len(self.values):
                raise ValueError('missing SLWD block length')
            b = self.values[offset]
            offset += 1
            size |= (b & 127) << shift
            if b < 128:
                break
        else:
            raise ValueError('invalid SLWD block length')
        if not size or offset + size > len(self.values):
            raise ValueError('invalid SLWD block size')
        return self.values[offset:offset + size], offset + size

    def _edge(self, node):
        end = u32(self.ends, node * 4)
        start = end - self.lengths[node]
        if not 0 <= start < end <= len(self.labels):
            raise ValueError('invalid SLWD edge')
        edge = tuple(self.labels[i] + (0 if _bit(self.low, i) else 255) for i in range(start, end))
        if max(edge) >= len(self.names):
            raise ValueError('invalid SLWD edge syllable')
        return edge

    def matches(self, keys, spelling, *, completions=None):
        """Prefix matches; optional final syllable set consumes the last key.

        Completion mode asks for full coverage only, at a single open end.
        The compressed edge and the actual bucket entry need separate checks.
        """
        def match(names, pos):
            if completions is not None and names and names[-1] in completions:
                prefix = ''.join(spelling[s] for s in names[:-1])
                if pos + len(prefix) == len(keys) - 1 and keys.startswith(prefix, pos):
                    return len(keys)
            edge = ''.join(spelling[s] for s in names)
            return pos + len(edge) if keys.startswith(edge, pos) else None

        stack = [(0, 0)]
        while stack:
            node, pos = stack.pop()
            first = u32(self.last, (node - 1) * 4) + 1 if node else 1
            last = u32(self.last, node * 4)
            if not node < first <= last + 1 <= self.nodes:
                raise ValueError('invalid SLWD child span')
            for child in range(first, last + 1):
                stop = match([self.names[i] for i in self._edge(child)], pos)
                if stop is None:
                    continue
                if stop < len(keys):
                    stack.append((child, stop))
                # Buckets may contain words longer than the compressed trie path.
                offset = u32(self.offsets, child * 4)
                if offset != MISSING:
                    blob, _ = self._block(offset)
                    for word, code, prob in _decode(blob, self.codec):
                        end = match(code.split(), 0)
                        if end is not None and (completions is None or end == len(keys)):
                            yield word, code, prob

    def lookup(self, code):
        """Exact space-separated prism syllables, in file order, not model-ranked."""
        code = ' '.join(code.split())
        spelling = {s: s + ' ' for s in self.names}
        for row in self.matches(code + ' ', spelling):
            if row[1] == code:
                yield row
