"""Short English lookups and marked completions."""

import struct
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

from .lexicon import HashTable, u32
from .ltr import _f32 as f

_SHORT_KEY = str.maketrans('', '', "'-")


@dataclass(frozen=True)
class EnglishEntry:
    text: str
    weight: int
    # (input length, byte at iterator +0x133, byte at +0x132)
    marks: tuple[tuple[int, int, int], ...]

    dict_id = 1

    def matches(self, key):
        return self.text.lower() == key and any(n == len(key) for n, _, _ in self.marks)

    def alignment(self, n):
        """Optional score input of a coverage-marked English Beam edge."""
        for length, kind, value in self.marks:
            if length == n:
                if kind == 255 and value == 0:
                    return None  # 0x180594830: absent only when both are unset
                # 0x1807c8d49..da0: signed byte, two float multiplies,
                # then truncate to the low fixed-point word of attribute 0x10.
                signed = value if value < 128 else value - 256
                packed = int(f(f(signed * f(.01)) * 65534.0))
                return f(packed / 65534.0)
        return None


def records(raw):
    """0x1807c8724 and 0x1807c8bd0: u16 count, per-word marks, text, weight, flag."""
    if len(raw) < 2:
        raise ValueError('missing English record count')
    count, = struct.unpack_from('<H', raw)
    pos = 2
    for _ in range(count):
        if pos >= len(raw):
            raise ValueError('missing English entry')
        end = pos + 1 + 3 * raw[pos]
        if end >= len(raw):
            raise ValueError('truncated English marks')
        marks = tuple(struct.iter_unpack('<BBB', raw[pos+1:end]))
        if not marks or not marks[0][0] or any(a[0] >= b[0] for a, b in pairwise(marks)):
            raise ValueError('invalid English prefix lengths')
        pos = end + 1 + raw[end]
        if not raw[end] or pos + 5 > len(raw):
            raise ValueError('invalid English text length')
        text = bytes(raw[end+1:pos]).decode('ascii')
        weight, flag = struct.unpack_from('<IB', raw, pos)
        if not weight or flag:
            raise ValueError('unsupported English weight or flag')
        yield EnglishEntry(text, weight, marks)
        pos += 5
    if pos != len(raw):
        raise ValueError('trailing English payload')


class EnglishLexicon:
    def __init__(self, data):
        # 0x1807c7a10 -> 0x1807c7c90. +0x44 is the trie threshold,
        # not a cap on valid words. The long completion trie isn't decoded here.
        if len(data) < 60 or struct.unpack_from('<II', data, len(data) - 32) != (46, 1):
            raise ValueError('invalid bwcnenmac footer')
        start = u32(data, len(data) - 52)
        self.threshold, self.total, version = struct.unpack_from('<IQI', data, len(data) - 48)
        if not (0 < start < len(data) - 52 and self.total and self.threshold == 4 and version == 1):
            raise ValueError('unsupported bwcnenmac layout')
        self.table = HashTable(memoryview(data)[start:-52])

    def _group(self, key):
        if not (key.isascii() and key.isalpha() and key.islower()):
            raise ValueError('expected lowercase English keys')
        raw = self.table.lookup(key.encode('ascii'))
        return () if raw is None else records(raw)

    def exact(self, key):
        """Preserve case variants and file order, never substitute a completion."""
        return tuple(entry for entry in self._group(key) if entry.matches(key))

    def short_group(self, key):
        """Marked coverage of a short hash hit, including longer spellings.

        Apostrophes and hyphens do not consume a key in the hash lookup
        (e.g. im → I'm, aok → A-OK). Keep the original spelling and its
        full byte length for path cost. A group hit is not display admission.
        At the trie threshold, callers must use a different iterator.
        """
        if len(key) >= self.threshold:
            raise ValueError('expected a key shorter than the English trie threshold')
        return tuple(entry for entry in self._group(key) if
                     entry.text.lower().translate(_SHORT_KEY).startswith(key)
                     and any(n == len(key) for n, _, _ in entry.marks))

    @cached_property
    def _marked_words(self):
        # Recover the *set* of marked long completions from the word payloads.
        # This is not a decoding of the DLL's trie nodes or visitation order.
        unique = {entry for _, _, raw in self.table.records() for entry in records(raw)
                  if entry.marks[-1][0] >= self.threshold}
        ordered = []
        for entry in unique:
            key = entry.text.lower().translate(_SHORT_KEY)
            if key.isascii() and key.isalpha():
                ordered.append((key, entry))
        ordered.sort(key=lambda row: (row[0], row[1].text, row[1].weight, row[1].marks))
        return tuple(k for k, _ in ordered), tuple(e for _, e in ordered)

    def marked_group(self, key):
        """Coverage-marked word resources, without iterator admission/order.

        The longer prefix may not be a hash key (e.g. bikr → Bikram). Only
        single ASCII words and the already verified apostrophe/hyphen
        normalization are in scope; space-bearing phrases are not indexed.
        """
        if len(key) < self.threshold:
            return self.short_group(key)
        if not (key.isascii() and key.isalpha() and key.islower()):
            raise ValueError('expected lowercase English keys')
        names, entries = self._marked_words
        n = len(key)
        lo, hi = bisect_left(names, key), bisect_left(names, key + '{')
        return tuple(dict.fromkeys(e for e in entries[lo:hi] if any(k == n for k, _, _ in e.marks)))
