"""Read and evaluate the bundled LambdaRank forests."""

import json
import math
import struct
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise

ROUTES = (('t26', False, 2), ('t9', False, 0), ('t26', True, 3), ('t9', True, 1))


def model_slot(keyboard, *, e2e):
    """Resolve an effective session route, not resource availability or AB flags."""
    for slot, (layout, enabled, _) in enumerate(ROUTES):
        if keyboard == layout and e2e is enabled:
            return slot
    raise ValueError('expected t26/t9 and a boolean E2E flag')


def _f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def _check(ok):
    if not ok:
        raise ValueError('invalid or unsupported WeType LTR model')


def _list(segment, pos):
    # Cap'n Proto byte list, relative to the word after the pointer.
    offset, size = struct.unpack_from('<iI', segment, pos)
    _check(offset & 3 == 1 and size & 7 == 2)
    start = pos + 8 + (offset >> 2) * 8
    end = start + (size >> 3)
    _check(0 <= start <= end <= len(segment))
    return segment[start:end]


def _columns(raw):
    # Eight decimal digits count characters, not packed bytes. The last byte is NUL.
    _check(len(raw) >= 9 and raw[:8].isdigit() and raw[-1] == 0)
    n = int(raw[:8])
    _check(0 < n <= 65536 and len(raw) == 9 + (7 * n + 7) // 8)
    bits = ''.join(f'{v:08b}' for v in raw[8:-1])
    _check('1' not in bits[7 * n:])
    mapping = json.loads(''.join(chr(int(bits[i:i + 7], 2)) for i in range(0, 7 * n, 7)))
    _check(isinstance(mapping, dict) and mapping and all(type(i) is int for i in mapping.values())
           and sorted(mapping.values()) == list(range(len(mapping))))
    return tuple(sorted(mapping, key=mapping.get))


@dataclass(frozen=True)
class WritebackParams:
    t9: bool
    last_trigger_index: int
    indexed_penalty: float
    fixed_penalty: float


@dataclass(frozen=True)
class PostParams:
    weight: float
    near_anchor: float
    head_size: int
    tail_penalty: float
    best25_bonus: float
    class7_penalty: float
    exact_margin: float


def _slots(data):
    # Only the 3.0.4.16 four-segment schema. Two slots share the last segment.
    count, *sizes, pad = struct.unpack_from('<6I', data)
    _check(count == 3 and not pad and len(data) == 24 + 8 * sum(sizes))
    segments = []
    pos = 24
    for size in sizes:
        segments.append(data[pos:pos + size * 8])
        pos += size * 8
    root = segments[0]
    _check(struct.unpack_from('<IHHQ', root) == (0, 1, 6, 1))
    columns = None
    slots = []
    for i in range(6):
        ptr = 16 + 8 * i
        offset, words, pointers = struct.unpack_from('<iHH', root, ptr)
        _check(offset & 3 == 0)
        start = ptr + 8 + (offset >> 2) * 8
        _check(0 <= start and start + (words + pointers) * 8 <= len(root))
        if i in (1, 4):
            _check((words, pointers) == (0, 1))
            names = _columns(_list(root, start))
            _check(columns is None or columns == names)
            columns = names
        else:
            _check((words, pointers) == (8, 2))
            far, segment = struct.unpack_from('<II', root, start + 64)
            _check(far & 7 == 2 and 0 < segment < len(segments))
            label = _list(root, start + 72)
            _check(label.endswith(b'\0'))
            # 0x1806f1e20: +8 -> limit at +0x34; +16 -> duplicate value at +0x30.
            limit, last, duplicate = struct.unpack_from('<iif', root, start + 8)
            # 0x1806f1fd9/207e/209a: runtime fields +0x38, +0x50 and +0x54.
            scale, fixed = struct.unpack_from('<ff', root, start + 48)
            _check(limit > 0 and last >= 0 and all(map(math.isfinite, (duplicate, scale, fixed))))
            params = WritebackParams(ROUTES[len(slots)][0] == 't9', last, scale, fixed)
            weight, near = struct.unpack_from('<ff', root, start)
            tail, bonus, margin = struct.unpack_from('<fff', root, start + 20)
            class7, = struct.unpack_from('<f', root, start + 56)
            _check(all(map(math.isfinite, (weight, near, tail, bonus, class7, margin))))
            post = PostParams(weight, near, last, tail, bonus, class7, margin)
            slots.append((label[:-1].decode('ascii'), _list(segments[segment], far & ~7),
                          limit, duplicate, bool(root[start + 44] & 1), params, post))
    return columns, slots


@dataclass(frozen=True)
class Tree:
    feature: tuple
    threshold: tuple
    decision: tuple
    left: tuple
    right: tuple
    leaves: tuple
    masks: tuple

    def predict(self, row):
        node = 0
        while node >= 0:
            x = row[self.feature[node]]
            threshold = self.threshold[node]
            if self.decision[node] & 1:
                category = int(x)
                mask = self.masks[int(threshold)]
                left = 0 <= category < len(mask) * 32 and mask[category // 32] & (1 << (category % 32))
            else:
                left = x <= threshold
            node = self.left[node] if left else self.right[node]
        return self.leaves[~node]


@dataclass(frozen=True)
class Model:
    label: str
    columns: tuple
    trees: tuple
    batch_limit: int | None = None
    duplicate_value: float | None = None
    keep_dict1_key11: bool = False
    writeback: WritebackParams | None = None
    post: PostParams | None = None

    def score(self, row):
        """LightGBM raw sum, not the client's candidate score. No default feature values."""
        if len(row) != len(self.columns) or not all(math.isfinite(x) for x in row):
            raise ValueError('expected a complete finite feature vector')
        return sum(tree.predict(row) for tree in self.trees)


class _Reader(BytesIO):
    def unpack(self, fmt):
        fmt = '<' + fmt
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))

    def expect(self, blob):
        _check(self.read(len(blob)) == blob)

    def vector(self, n, fmt):
        _check(self.unpack('I')[0] == n)
        return self.unpack(f'{n}{fmt}')

    def tree(self, width):
        tag, leaves, cats = self.unpack('BII')
        _check(tag == 22 and 2 <= leaves <= 64 and cats < leaves)
        n = leaves - 1
        feature = self.vector(n, 'I')
        self.vector(n, 'f')  # split gain
        threshold = self.vector(n, 'd')
        decision = self.vector(n, 'B')
        left, right = self.vector(n, 'i'), self.vector(n, 'i')
        values = self.vector(leaves, 'd')
        self.vector(leaves, 'd')  # leaf weights and counts, then internal statistics
        self.vector(leaves, 'i')
        self.vector(n, 'd')
        self.vector(n, 'd')
        self.vector(n, 'i')
        _check(max(feature) < width and set(decision) <= {1, 2, 9})
        _check(all(math.isfinite(x) for x in threshold + values))
        _check(sorted(left + right) == list(range(-leaves, 0)) + list(range(1, n)))
        _check(all(child < 0 or child > i for side in (left, right) for i, child in enumerate(side)))
        _check(sorted(t for t, flag in zip(threshold, decision) if flag & 1) == list(range(cats)))
        masks = []
        if cats:
            bounds = self.vector(cats + 1, 'I')
            _check(bounds[0] == 0 and all(0 < b - a <= 2048 for a, b in pairwise(bounds)))
            # Run lengths count uint32 words, not bits or categories.
            words = []
            while len(words) < bounds[-1]:
                count, word = self.unpack('II')
                _check(0 < count <= bounds[-1] - len(words))
                words.extend([word] * count)
            masks = [tuple(words[a:b]) for a, b in pairwise(bounds)]
        self.expect(b'\x00\x17')
        _check(0 < self.unpack('d')[0] <= 1)  # shrinkage is already incorporated in leaf values
        return Tree(feature, threshold, decision, left, right, values, tuple(masks))

    def forest(self, width):
        for tag, value in ((41, 1), (42, 1), (43, 0), (44, width - 1), (45, 10)):
            _check(self.unpack('BI') == (tag, value))
        self.expect(b'lambdarank\x37\0')
        _check(self.unpack('BI') == (46, width))
        for i in range(width):
            self.expect(f'Column_{i} '.encode())
        self.expect(b'\x38\0\0\0\0')
        _check(self.unpack('BI') == (47, width))
        for _ in range(width):  # space-terminated feature ranges, including 'none'
            while True:
                char = self.read(1)
                if char == b' ':
                    break
                _check(b'!' <= char <= b'~')
        tag, count = self.unpack('BI')
        _check(tag == 49 and 0 < count <= 4096)
        trees = tuple(self.tree(width) for _ in range(count))
        tag, size = self.unpack('BI')
        _check(tag == 57 and size <= 65536)
        params = self.read(size)
        _check(len(params) == size and b'[objective: lambdarank]' in params)
        self.expect(b'\x3c\0\0\0\0')
        _check(not self.read(1))
        return trees


def read_models(data):
    """Return four models in root pointer order, retaining duplicate slots."""
    try:
        columns, slots = _slots(data)
        cache = {}
        models = []
        for label, blob, *params in slots:
            if blob not in cache:
                cache[blob] = _Reader(blob).forest(len(columns))
            models.append(Model(label, columns, cache[blob], *params))
        return tuple(models)
    except struct.error as exc:
        raise ValueError('truncated LTR model') from exc
