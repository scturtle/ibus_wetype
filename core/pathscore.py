"""State carried by each path and its transition score."""

import math
import struct
from dataclasses import dataclass

from .ltr import _f32 as f
from .parameters import Parameters


@dataclass(frozen=True)
class LengthParams:
    matched: float  # config data +0, float
    remaining: float  # +4, float
    offset: float  # +8, double

    def bias(self, covered, total):
        """0x1805b3a70, also called by the separate Word constructor."""
        if not 0 < covered <= total:
            raise ValueError('expected 0 < covered <= total')
        ratio = (covered - self.offset) / total
        if not 0. < ratio < 1. or not all(map(math.isfinite, (self.matched, self.remaining))):
            raise ValueError('expected finite weights and both log2 arguments positive')
        # Keep the double for +0x188; +0x19c receives a separately rounded copy.
        return f(self.matched) * math.log2(ratio) - f(self.remaining) * math.log2(1. - ratio)


@dataclass(frozen=True)
class Beam:
    depth: int  # number of non-null +0x260 links
    field1d4: float  # base path score
    field1d8: float  # accumulated LM score
    field1dc: float  # prob from the last entry
    field1e0: float = 0.
    field1e4: float = 0.
    field1e8: float = 0.
    flag1ec: bool = False
    flag1f8: bool = False
    flag1f9: bool = False
    field1fc: float = 0.
    parent1fc: float = 0.
    flag208: bool = False
    field20c: float = 0.
    field210: float = 0.
    field214: float = 0.
    rank21c: int = 0
    flag220: bool = False
    flag228: bool = False
    field22c: int = 0
    field234: int = 0
    field238: int = 0
    field23c: int = 0
    field26c: float = 0.
    parent_has_text: bool = False  # parent +0x88, for a one-link path
    field244: int = 0  # cumulative exchange count
    field268: int | None = None  # cumulative 1 + comma count per edge

    @property
    def search_score(self):
        """Before Sentence length/context terms; also used in GenerateBeamsV2."""
        selected = self.field1e4 if self.flag1ec else self.field1d4
        return f(f(f(selected) + f(self.field210)) + f(self.field26c))


@dataclass(frozen=True)
class PathParams:
    weights: tuple  # indexed by byte offset / 4 in the selected 19-word struct
    length: LengthParams
    upper: float
    lower: float

    @classmethod
    def read(cls, data, *, t9):
        """Only the single-segment hpmac_base.bin schema shipped with 3.0.4.16."""
        if type(t9) is not bool:
            raise ValueError('expected a boolean layout')
        slot = Parameters(data).slot

        # 0x18073d020, 0x18073cd80, 0x18073d070. Not every word is a float.
        weights = struct.unpack_from('<38f', data, slot(2 if t9 else 0, 19))
        length = LengthParams(*struct.unpack_from('<ffd', data, slot(4, 2)))
        upper, lower = struct.unpack_from('<ff', data, slot(5, 9) + 8)
        values = [upper, lower, *vars(length).values()]
        values.extend(v for i, v in enumerate(weights) if i not in (21, 28, 29))
        if not all(map(math.isfinite, values)) or not 0 < length.offset < 1:
            raise ValueError('invalid hp parameters')
        # These multipliers vanish in both bundled layouts. This allows us to
        # omit the session +0x2e0 argument and the second lookup channel.
        if (any(weights[i] for i in (7, 9, 11, 12)) or not lower < upper < 0
                or weights[19] >= 0 or abs(weights[33]) <= .0001):
            raise ValueError('unsupported hp scoring configuration')
        return cls(weights, length, upper, lower)


@dataclass(frozen=True)
class Edge:
    """16 uint16 counters in memory order; counts[i] is at byte offset 2*i.

    lookup is the optional 0x180815960 result (+0 float, +8 count), not a
    guess from typed letters. alignment is the optional +0x4c value after
    the 0x1802a6130 and sentinel checks. Modes 5/6's extra layout test is
    outside this interface.
    """
    counts: tuple = (0,) * 16
    lookup: tuple | None = None
    alignment: float | None = None

    @classmethod
    def edits(cls, *, completion=0, insertion=0, deletion=0, replacements=0,
              exchange=0, fuzzy=0, shift=0):
        """Only the counters named in 0x1806b8f43..0x1806b916e; others zero."""
        return cls((0, completion, insertion, deletion, replacements, exchange,
                    0, 0, 0, fuzzy, shift, 0, 0, 0, 0, 0))

    @classmethod
    def from_records(cls, records):
        """Fold packed five-byte AugmentRecords into 16 uint16 counters.

        0x1802a40f0 / 0x1802a7fe0 count by variant. A separate classifier
        at 0x1802a6460 can additionally increment c[9] for the same record.
        This does not decide which records a search is allowed to emit.
        """
        if not isinstance(records, (bytes, bytearray)) or len(records) % 5:
            raise ValueError('expected packed five-byte augment records')
        c = [0] * 16
        for tag, _, b, d, _ in struct.iter_unpack('<5B', records):
            if tag in (0, 2, 22, 23):
                continue
            if tag in (1, 27):
                c[0] += 1
                c[14] += 1
            elif tag == 3:
                c[1] += 1
                c[14] += d & 63
            elif tag in (4, 5, 6, 7, 21, 30):
                index = {4: 5, 5: 8 if d & 1 else 4, 6: 2, 7: 3, 21: 10, 30: 2}[tag]
                c[index] += 1
                c[14] += 1
            elif 8 <= tag <= 20:
                c[14] += (0, 1, 1, 3, 1, 5, 4, 2, 3, 2, 4, 2, 3)[tag - 8]
            elif tag == 24:
                c[11] += 1
            elif tag == 25:
                if b & 2:
                    c[9] += 1
                    c[13] += 1
                else:
                    c[12] += 1
            elif tag == 26:
                c[11] += 1
                c[13] += 1
            elif tag == 28:
                c[4] += 1
                c[15] += 1
                c[14] += 2
            elif tag == 29:
                # EditPinyinOnce: replacement and extra key are NOT ordinary
                # keyboard-neighbour and skip-input records.
                kind = (b >> 4) & 3
                if kind not in (0, 2):
                    raise ValueError('unsupported edit-pinyin operation')
                c[7 if kind == 0 else 6] += 1
                c[14] += 1
            else:
                raise ValueError('unknown augment record')
            if 8 <= tag <= 20 or tag == 26:
                c[9] += 1
        return cls(tuple(x & 0xffff for x in c))

    def __post_init__(self):
        if (not isinstance(self.counts, tuple) or len(self.counts) != 16 or
                any(type(n) is not int or not 0 <= n <= 65535 for n in self.counts)):
            raise ValueError('expected 16 uint16 edge counters')
        if self.lookup is not None:
            value, count = self.lookup
            if not math.isfinite(value) or type(count) is not int or not 0 <= count < 2**32:
                raise ValueError('invalid edge lookup')
        if self.alignment is not None and not math.isfinite(self.alignment):
            raise ValueError('invalid alignment')

    @property
    def clean(self):
        # 0x180570490: +0x16 switches to a shorter predicate.
        c = self.counts
        return not (c[12] or c[13] or c[15]) and (bool(c[11]) or not any(c[1:11]))

    def cost(self, params, *, field234=0, field238=0, field240=0):
        """0x1802a6b80, r8b=1. The three arguments are PARENT totals."""
        c, w = self.counts, params.weights
        mixed = c[1] + c[2] + c[3] + c[5] + c[6] + c[7] + c[12]
        score = 0.
        for count, i in ((c[4] if field238 - field240 + field234 > 0 else 0, 30),
                         (mixed if field240 > 0 else 0, 31),
                         (max(c[4], mixed) if c[4] and mixed else 0, 32)):
            if abs(w[i]) > .0001:
                score = f(score + f(count * w[i]))
        for count, i in ((c[4], 4), (c[3], 3), (c[2], 2), (c[6], 36), (c[7], 37)):
            score = f(score + f(count * w[i]))
        # 0x1802a6f3f: keep the accumulator in double, products still float.
        score -= 2.5 * c[8]
        for count, i in ((c[9], 6), (c[5], 5), (c[1] + c[12], 1), (c[10], 4),
                         (int(self.clean), 7), (max(c[4] - 1, 0), 20)):
            score += f(count * w[i])
        return f(score)


def left_pair(lm, left, word):
    """First direct hit at 0x1806b8340..8599, not the Sentence K29/K30 probe."""
    if not left:
        return None
    # Split on UTF-8 characters (not bytes or grapheme clusters). The native
    # set also contains '……', already handled by the single '…' member.
    size = 0
    for ch in reversed(left):
        if ch in '，。？！?,.!…;；:：' or size == 6:
            break
        size += 1
    # Short spans try exactly once, including an empty slice after punctuation.
    # Longer spans shorten only while the *combined* length exceeds three.
    minimum = size if size <= 3 else max(1, 4 - len(word))
    for n in range(size, minimum - 1, -1):
        suffix = left[-n:] if n else ''
        score = lm.pair(suffix, word)
        if score is not None:
            return suffix, score
    return None


def _blend(old, new, weight):
    return f(f(f(1. - weight) * old) + f(weight * new))


@dataclass(frozen=True)
class PathState:
    """Last word and fields needed for another step or beam.sentence_fields."""
    word: str
    beam: Beam
    field240: int = 0
    field224: float = 0.
    field204: float = 0.
    field1f0: float = 0.
    flag1fa: bool = False
    last_c4: int = 0
    flag229: bool = False
    flag252: bool = False
    field1f4: float = 0.

    @classmethod
    def start(cls, *, flag228):
        """Synthetic empty parent. Do not infer the session's initial flag."""
        return cls('', Beam(0, 0., 0., 0., flag228=flag228, field268=0))

    def _correct(self, lm, tr, w, prob, special, flag3f0, left):
        # 0x1806b7150 / 0x1806b73d0. The latter distinguishes an enabled
        # gate with an empty string from a disabled gate.
        parent = self.beam
        old = tr.score
        total = f(parent.field1d8 + old) if self.word else old
        if flag3f0 and not left and parent.depth == 1 and abs(self.field224) > 1e-6:
            total = f(total - f(parent.field1d8 - self.field224))
        if not special:
            return old, total, 0., 0.
        target = prob
        # For a first word this uses the entire input, NOT the matched suffix.
        previous = self.word or (left if flag3f0 else None)
        if previous:
            target = f(prob + (lm.unigram(previous) or lm.unknown)[1])
        if target <= old:
            return old, total, 0., 0.
        # The BOS branch leaves sil clear even on a direct <s> hit.
        direct = bool(self.word) and tr.pair_hit
        weight = w[15 if direct else 16 if tr.current_oov else 14]
        weight = min(1., weight) if weight > 0 else (1. if direct or tr.current_oov else .5)
        alternate = 0.
        if flag3f0 and (left is not None or not tr.current_oov):
            if tr.current_oov:  # 0x1806b768c, after testing target > old
                old = f(old + 4.)
                weight = f(weight * .5)
            reduced = f(weight / 2.5)
            alternate = _blend(old, target, reduced)
            if parent.depth or left:
                weight = reduced
        corrected = _blend(old, target, weight)
        ref = _blend(old, target, min(1., w[17]) if w[17] > 0 else f(.1))
        # This write replaces, rather than increments, the +0x224 adjustment.
        total = f(corrected + (parent.field1d8 if self.word else 0.))
        return corrected, total, f(ref - corrected), alternate

    def advance(self, lm, params, word, *, prob, dict_id, tag, flag3f0, has_key1,
                edge=Edge(), entry108=0, wsd=None, spelling=None, left=None):
        """Score one supplied edge, without merging paths with equal output text.

        tag and entry108 are input entry +0x128 and +0x108. has_key1 is
        membership in the entry's attribute map, not a projected feature.
        flag3f0 selects the correction routine, not a dictionary property.
        Supply wsd and spelling (edge +0x38) together for a native lookup,
        or pass a precomputed Edge.lookup. English entries bypass the table.
        left=None disables the probe, left='' enables it with empty text.
        Pass the same left argument on subsequent steps for +0x3f0 correction.
        """
        if (not isinstance(word, str) or not word or not math.isfinite(prob)
                or type(dict_id) is not int or not 0 <= dict_id <= 65535
                or type(tag) is not int or not 1 <= tag <= 7
                or type(entry108) is not int or not 0 <= entry108 <= 255
                or type(flag3f0) is not bool or type(has_key1) is not bool):
            raise ValueError('invalid path entry')
        if left is not None and not isinstance(left, str):
            raise ValueError('expected left text or None')
        if (wsd is None) != (spelling is None):
            raise ValueError('supply both wsd and edge spelling')
        if edge.lookup is not None and (tag == 2 or wsd is not None):
            raise ValueError('unexpected precomputed edge lookup')
        parent, w, c = self.beam, params.weights, edge.counts
        tr = lm.transition(self.word or '<s>', word)
        prob = f(prob)
        special = 128 <= dict_id <= 255
        hit = left_pair(lm, left, word) if not self.word and left else None
        # 0x1806b8719: signed difference against uncorrected BOS, not an
        # addition to either the path or the accumulated LM.
        left_delta = f(hit[1] - tr.score) if hit is not None else 0.
        step, total, delta, alternate = self._correct(lm, tr, w, prob, special, flag3f0, left)
        flag1f9 = parent.flag1f8 and parent.flag1f9
        if special:
            # Legacy routine overwrites the inherited flag; the other ORs it.
            flag1f9 = (flag3f0 and flag1f9) or (tag == 3 and bool(entry108 & 2))
        if tag != 2 and wsd is not None:
            reading = wsd.lookup(word, spelling)
            lookup, count = reading.syllable_text, reading.count
        else:
            lookup, count = edge.lookup or (0., 1)
        lookup = f(lookup)
        lookup_term = f(w[10] * lookup)
        scaled = f(.4343 * lookup)
        extra = scaled
        field20c = 0.
        if count > 1:
            uni = lm.unigram(word)
            if uni is not None:
                extra = f(extra + f(uni[0] - tr.score))
            field20c = f(extra + parent.field20c) if self.word else extra
        residual = f(prob - tr.score) if not self.word and dict_id == 0 else 0.
        cost = edge.cost(params, field234=parent.field234, field238=parent.field238,
                         field240=self.field240)
        # 0x1806b8c6d..0x1806b8d66: path uses the per-step score, NOT total.
        num2 = parent.field22c + (tag == 2)
        suffix = max(0, len(word.encode()) - c[0]) if tag == 2 else 0
        penalty = w[19] if has_key1 else 0.
        score = f(parent.field1d4 + f(w[0] * step))
        for term in (cost, f(w[33] * suffix), f(w[8] * num2), lookup_term, penalty):
            score = f(score + term)
        if edge.alignment is not None:
            score = f(score + f(2. * f(f(edge.alignment) - .25)))
        # 0x1805947c2: count commas in the actual edge spelling, not text.
        symbols = None
        if spelling is not None and parent.field268 is not None:
            symbols = parent.field268 + 1 + spelling.count(',')
        row = Beam(parent.depth + 1, score, total, prob, field1e0=cost,
                   field1e8=left_delta, flag1f8=parent.flag1f8 or special, flag1f9=flag1f9,
                   field1fc=delta, parent1fc=parent.field1fc,
                   flag208=parent.flag208 or count > 1, field20c=field20c,
                   field214=f(residual - lookup_term), rank21c=-1,
                   flag228=parent.flag228 and edge.clean, field22c=num2,
                   field234=parent.field234 + c[1] + c[12],
                   field238=parent.field238 + sum(c[2:9]), field23c=parent.field23c + c[9],
                   field244=parent.field244 + c[5], field268=symbols,
                   parent_has_text=bool(self.word))
        return PathState(word, row, field240=self.field240 + c[4], field224=alternate,
                         field204=f(self.field204 + penalty), field1f0=f(self.field1f0 + scaled),
                         flag1fa=bool(self.word) and tr.pair_hit, last_c4=c[4],
                         # 0x180594635 and 0x1805943de: adjacent edges, not
                         # the cumulative replacement count or any bigram hit.
                         flag229=self.flag229 or bool(parent.depth and self.last_c4 and c[4]),
                         flag252=not parent.depth or (self.flag252 and bool(self.word) and tr.pair_hit))
