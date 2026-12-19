"""Initials map to readings, not candidate words. Look up each reading in the main dictionary."""

import struct
from dataclasses import dataclass

from .beamcut import Source
from .edges import Span
from .lexicon import HashTable, integers, packed_text, trie_keys, u32
from .parameters import Parameters


class InitialSpan(Span):
    def source(self):
        return Source.pinyin(self.start, self.records, codes=(10,), available=True)


@dataclass(frozen=True)
class Association:
    spelling: str
    weight: int

    def records(self):
        """Each syllable consumes one key, even for multi-letter initials."""
        out = bytearray(5)
        for pos, symbol in enumerate(self.spelling.split(',')):
            if pos:
                out.extend((2, 0, 0, 0, pos))
            # Unlike ordinary Prism completion, the length field is always 1.
            exact = len(symbol) == 1
            out.extend((1 if exact else 3, ord(symbol[0]), 0, int(not exact), pos))
        return bytes(out)


def decode(blob):
    """Count, then packed spelling and unsigned weight."""
    fields = integers(blob)
    try:
        result = [Association(packed_text(fields), next(fields)) for _ in range(next(fields))]
    except StopIteration as exc:
        raise ValueError('incomplete syllable association') from exc
    if not result or next(fields, None) is not None:
        raise ValueError('invalid syllable association count')
    if any(not s.isascii() or not s.isalpha() for row in result for s in row.spelling.split(',')):
        raise ValueError('invalid syllable association spelling')
    return tuple(result)


class Associations:
    def __init__(self, data, hp):
        self.limit = u32(hp, Parameters(hp).slot(19, 1)) or 10
        # Trie and hash are relative to file +4.
        if (len(data) < 48 or u32(data, 0) != 0 or
                struct.unpack_from('<II', data, len(data)-32) != (13, 1)):
            raise ValueError('invalid bwcjp header or footer')
        offset = 4 + u32(data, len(data)-36)
        if not 4 < offset < len(data)-36:
            raise ValueError('invalid bwcjp hash offset')
        self.table = HashTable(memoryview(data)[offset:-36])
        self.keys = frozenset(key for _, key in trie_keys(memoryview(data)[:offset], 4))
        self.max_length = max(map(len, self.keys))

    def lookup(self, keys):
        key = keys.encode('ascii')
        if key not in self.keys:
            return ()
        raw = self.table.lookup(key)
        if raw is None:
            raise ValueError('missing bwcjp terminal payload')
        return decode(raw)

    def completions(self, keys):
        # Filter by symbol count BEFORE the per-span limit.
        # Sort only on overflow. All shipped lists already descend.
        hits = [row for row in self.lookup(keys) if row.spelling.count(',') + 1 == len(keys)]
        if len(hits) > self.limit:
            hits.sort(key=lambda row: row.weight, reverse=True)
            del hits[self.limit:]
        return hits
