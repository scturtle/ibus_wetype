"""Resource directory and beam-width scheduling."""

import math
import struct
from dataclasses import dataclass

from .ltr import _f32 as f


class Parameters:
    def __init__(self, data):
        if len(data) != 1872 or struct.unpack_from('<IIiHH', data) != (0, 233, 0, 0, 40):
            raise ValueError('expected bundled hp schema')
        self.data = data

    def slot(self, index, words, pointers=0):
        return self.target(16 + 8 * index, words, pointers)

    def target(self, pos, words, pointers=0):
        rel, n, m = struct.unpack_from('<iHH', self.data, pos)
        start = pos + 8 + (rel >> 2) * 8
        if (rel & 3 or (n, m) != (words, pointers)
                or not 336 <= start <= len(self.data) - 8 * (n + m)):
            raise ValueError('invalid hp parameter pointer')
        return start


def _sequence(kind, initial, minimum, rate, peak, warm):
    # 0x180326ce0, 0x180337744, 0x18032b030, 0x18032b2d0. Sequence
    # schedulers stop at the FIRST minimum (even during warmup), or 100.
    last = initial
    for i in range(100):
        if kind == 2:
            # The previous *integer* width, not the initial value.
            value = int(f(f(last) * f(math.exp(f(-rate * i)))))
        elif kind in (5, 6) and i <= warm:
            value = initial + (peak - initial) * i // warm
        elif kind == 6:
            scale = f(2. - f(math.exp(f((i - warm) * rate))))
            # The DLL converts to uint64. Do not turn negative widths into
            # huge allocations or quietly clamp them to minimum.
            value = int(f(f(peak) * scale))
            if value < 0:
                raise ValueError('negative exponential width outside supported range')
        else:
            value = int((.5 * math.cos((i - warm) * (math.pi / rate)) + .5) * peak)
        last = max(minimum, value)
        yield last
        if last == minimum:
            break


@dataclass(frozen=True)
class Scheduler:
    kind: int
    initial: int
    minimum: int
    rate: float = 0.
    pivot: int = 0
    sequence: tuple = ()

    @classmethod
    def _make(cls, kind, initial, minimum, rate=0., pivot=0, peak=None):
        if peak is None:
            peak = initial
        if not (0 < minimum <= initial <= peak < 2**31 and 0 <= pivot < 2**31
                and math.isfinite(rate) and rate >= 0 and (rate or kind not in (4, 5))):
            raise ValueError('unsupported Beam scheduler parameters')
        sequence = ()
        if kind in (2, 4, 5, 6):
            warm = max(1, pivot) if kind in (5, 6) else 0
            sequence = tuple(_sequence(kind, initial, minimum, rate, peak, warm))
        return cls(kind, initial, minimum, rate, pivot, sequence)

    @classmethod
    def read(cls, data, *, field330):
        """0x1803318e5: fallback when neither injected nor AB scheduler wins."""
        if type(field330) is not int:
            raise ValueError('expected explicit session field330')
        hp = Parameters(data)
        pos = hp.slot(17, 1, 1)  # 0x18073bcd3 -> Impl +0x2f8 -> 0x18073cc70
        kind, = struct.unpack_from('<H', data, pos)
        if kind not in (0, 1, 2, 3):
            raise ValueError('unknown hp Beam scheduler')
        values = hp.target(pos + 8, 2)
        initial, minimum, rate, pivot = struct.unpack_from('<IIfI', data, values)
        if kind == 0:
            return cls._make(0, initial, initial)
        if kind == 1 and field330 == 2:
            initial >>= 1
        return cls._make(kind, initial, minimum, rate, pivot if kind == 3 else 0)

    def width(self, column, *, beam_start):
        """0x1805ba108: already populated columns bypass this call entirely."""
        if type(beam_start) is not int or type(column) is not int or not 0 <= beam_start <= column < 2**31:
            raise ValueError('expected a column at or after beam_start')
        i = column - beam_start
        if self.kind == 0:
            return self.initial
        if self.sequence:
            return self.sequence[min(i, len(self.sequence) - 1)]
        # 0x18033c9e0 and 0x18033cab0: compare in float32 BEFORE truncating.
        drop = f(f(i) * self.rate)
        if f(f(self.minimum) + drop) >= f(self.initial):
            return self.minimum
        if self.kind == 3 and i < self.pivot:
            drop = f(f(2 * self.pivot - i) * self.rate)
        return max(self.minimum, self.initial - int(drop))
