"""Bigram transitions and syllable disambiguation."""

import math
import struct
from dataclasses import dataclass
from typing import NamedTuple

from .lexicon import HashTable
from .ltr import _f32


@dataclass(frozen=True)
class Transition:
    score: float
    pair_hit: bool       # result +4
    current_oov: bool    # result +5: set only on fallback with missing right unigram


def _decode(raw):
    if len(raw) not in (2, 4):
        raise ValueError('expected one or two binary16 scores')
    values = struct.unpack('<e' if len(raw) == 2 else '<ee', raw)
    if not all(map(math.isfinite, values)):
        raise ValueError('non-finite bigram table value')
    return values


class Bigram:
    """Direct lookups are separate from the scoring wrapper's backoff policy."""

    def __init__(self, data):
        self.table = HashTable(data)
        # 0x1801a7540: use the file's own unknown-word probability and backoff.
        self.unknown = self.unigram('<unk>')
        if self.unknown is None:
            raise ValueError('missing <unk> unigram')

    def unigram(self, word):
        """Return (score, backoff) or None, as in 0x18019bf50."""
        raw = self.table.lookup(word.encode()[::-1])  # reverse BYTES, not characters
        if raw is None:
            return None
        values = _decode(raw)
        if len(values) < 2 or values[0] > 0.:
            return None
        return values

    def pair(self, previous, current):
        """0x18019c270: raw hit only; do not use a backoff for context K30."""
        raw = self.table.lookup(previous.encode() + b'\0' + current.encode())
        return None if raw is None else _decode(raw)[0]

    def transition(self, previous, current):
        """0x1801a77d0. A missing left word does not set current_oov."""
        hit = self.pair(previous, current)
        if hit is not None:
            return Transition(hit, True, False)
        left = self.unigram(previous) or self.unknown
        right = self.unigram(current)
        return Transition(_f32(left[1] + (right or self.unknown)[0]), False, right is None)


class Reading(NamedTuple):
    syllable_text: float  # +0, weighted by hp +0x28
    text_syllable: float  # +4, weighted by hp +0x24 (zero in both layouts)
    count: int           # +8, >1 sets the Beam's +0x208 flag


def _reading(raw):
    if len(raw) != 12:
        raise ValueError('invalid word-syllable payload size')
    result = Reading(*struct.unpack('<ffI', raw))
    if not math.isfinite(result.syllable_text) or not math.isfinite(result.text_syllable):
        raise ValueError('non-finite word-syllable score')
    return result


class WordSyllable:
    def __init__(self, data):
        if len(data) < 41 or struct.unpack_from('<II', data, len(data) - 32) != (30, 1):
            raise ValueError('invalid word-syllable footer')
        # 0x18081549b / 0x1808155e2: not part of the hash payload or footer.
        self.version = data[-33]
        if self.version not in (0, 1):
            raise ValueError('unsupported word-syllable reader version')
        self.table = HashTable(data[:-33])

    def lookup(self, word, spelling):
        """Beam spelling at edge +0x38 (e.g. 'an,bo'), not a list of keys."""
        if not spelling.isascii():
            raise ValueError('expected ASCII edge spelling')
        # 0x1806b7f13..24 lowercases only the edge, 0x180815a1f..88 joins
        # the two byte strings with NO separator, unlike the bigram table.
        raw = self.table.lookup(word.encode() + spelling.lower().encode('ascii'))
        if self.version == 1 and not spelling:
            return Reading(-10., -10., 0)
        if raw is not None:
            return _reading(raw)
        return Reading(0., -10000., 0) if self.version else Reading(-10., -10., 0)
