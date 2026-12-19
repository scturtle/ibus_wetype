"""Natural Code key pairs and the two syllable indexes."""

import struct
from bisect import bisect_left
from dataclasses import dataclass
from heapq import merge

from .lexicon import cursor_spelling, syllables, trie_keys, u32

# Natural Code finals as used by rime_frost_double_pinyin.
FINALS = dict(zip(('iu', 'ia', 'uan', 'ue', 'ing', 'uo', 'un', 'iong', 'iang', 'en', 'eng',
                   'ang', 'ian', 'an', 'iao', 'ao', 'ai', 'ei', 'ie', 'ui', 'ou', 'in'),
                  'qwrtyopsdfghmjcklzxvbn', strict=True))
FINALS.update(ua='w', uai='y', ong='s', uang='d')


def natural(s):
    if not s.islower() or s == 'er':
        return s
    if s[0] in 'aeo':
        head, tail = s[0], s
    elif s[:2] in ('zh', 'ch', 'sh'):
        head, tail = {'zh': 'v', 'ch': 'i', 'sh': 'u'}[s[:2]], s[2:]
    else:
        head, tail = s[0], s[1:]
    return head + FINALS.get(tail, tail)


def zrm(s):
    if s in ('ai', 'an', 'ao', 'ei', 'en', 'er', 'ou'):
        return s
    return natural({'lve': 'lue', 'nve': 'nue'}.get(s, s))


class MainDict:
    """Seek directly in bwcnmacv8 without materializing a Python word index."""

    def __init__(self, data, names):
        if len(data) < 72 or u32(data, len(data) - 32) != 50:
            raise ValueError('not a v8 dictionary')
        depth, pos, self.values = struct.unpack_from('<III', data, 8)
        if not 1 <= depth <= 64 or pos != 40 + 8 * depth:
            raise ValueError('invalid v8 header')
        self.sizes = struct.unpack_from(f'<{depth}Q', data, 40)
        self.bases = []
        for count in self.sizes:
            self.bases.append(pos)
            pos += 28 * count
        if pos != self.values or pos > len(data) - 32 or self.sizes[0] != len(names):
            raise ValueError('invalid v8 node ranges')
        self.data = data
        self.names = names

    def seek(self, level, first, count, symbol):
        """Return the two v8 cursor priorities, then payload and child ranges."""
        pos = self._find(level, first, count, symbol)
        return None if pos is None else struct.unpack_from('<6I', self.data, pos + 4)

    def _find(self, level, first, count, symbol):
        if not 0 <= level < len(self.sizes) or first < 0 or not 0 <= count <= self.sizes[level] - first:
            raise ValueError('invalid v8 child span')
        base = self.bases[level]
        idx = bisect_left(range(first, first + count), symbol,
                          key=lambda i: u32(self.data, base + 28 * i))
        p = base + 28 * (first + idx)
        if idx == count or u32(self.data, p) != symbol:
            return None
        return p


@dataclass(frozen=True)
class Prefix:
    symbol: int  # -1 for an incomplete syllable
    longer: range  # strict descendants, not including symbol


class Prism:
    def __init__(self, data):
        if len(data) != 11994 or 12 + u32(data, 4) != 7584:
            raise ValueError('expected bundled prism_v2 layout')
        self.names = syllables(data)
        self.prefixes = {}
        exact = {s: i for i, s in enumerate(self.names[:409])}
        descendants = {}
        for s, i in exact.items():
            for size in range(1, len(s)):
                descendants.setdefault(s[:size], []).append(i)
        for node, raw in trie_keys(data, 12):
            if not 1 <= node <= 490:
                raise ValueError('invalid prism node index')
            word = raw.decode('ascii')
            symbol, first, count = struct.unpack_from('<iIB', data, 7584 + 9*(node - 1))
            longer = range(first, first + count)
            if (not word or word in self.prefixes or symbol != exact.get(word, -1)
                    or (not count and first != 0xffffffff)
                    or list(longer) != descendants.get(word, [])):
                raise ValueError('invalid prism completion range')
            self.prefixes[word] = Prefix(symbol, longer)
        if set(self.prefixes) != exact.keys() | descendants.keys():
            raise ValueError('incomplete prism prefixes')


class PrefixWords:
    def __init__(self, trie, main, spelling):
        self.trie = trie
        self.main = main
        self.symbols = {}
        for symbol, name in enumerate(trie.names):
            if name.islower():  # the trailing A..Z IDs are not pinyin
                code = spelling[name]
                if len(code) != 2:
                    raise ValueError('expected Natural Code two-key syllables')
                self.symbols.setdefault(code, []).append(symbol)

    def words(self, keys, groups, limit, allowed):
        seen = set()
        for end, spellings in reversed(groups):
            if len(seen) == limit:
                break
            # V5: only proper multi-syllable prefixes compete with Beam paths.
            # A missing column does not authorize the whole dictionary stream.
            screened = allowed is not None and 2 < end < len(keys)
            if screened and not allowed.get(end):
                continue
            # Preserve the file order of each stream. For collisions compare
            # only the current heads; ties follow the trie symbol order.
            streams = [self.main.cursor(spelling) or () for spelling in spellings]
            for entry in merge(*streams, key=lambda e: e.prob, reverse=True):
                if entry.text in seen or (screened and entry.text not in allowed[end]):
                    continue
                seen.add(entry.text)
                yield end, entry
                if len(seen) == limit:
                    return

    def mixed_entries(self, keys):
        # An English letter consumes ONE key. For a 3-key mixed prefix the
        # next exact syllable starts at key 3, not on the usual pair grid.
        if keys[3:5] not in self.symbols:
            return
        for symbol in self.symbols.get(keys[:2], ()):
            spelling = cursor_spelling(self.trie.names[symbol] + ' ' + keys[2].upper())
            yield from self.main.cursor(spelling) or ()
