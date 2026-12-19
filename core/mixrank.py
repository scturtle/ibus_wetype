"""Batch feature projection, scoring and float32 writeback."""

import math
from dataclasses import dataclass

from .ltr import _f32

EPS = _f32(1e-6)


E2E_DICTS = (71, 88, 98)


def candidate_features(features, *, dict_id, e2e_word=False, keep_dict1_key11=False):
    """Numeric part of GetRankFeat, after projection of the sparse feature map.

    Both bundled files have root bit 0 set and all slot +0x2c low bits clear.
    Only the derived fields and modified inputs are added; this does not invent
    the rest of the 179/210 columns. Missing numeric operands read as zero.
    """
    if not 0 <= dict_id <= 0xffff or (e2e_word and dict_id not in E2E_DICTS):
        raise ValueError('invalid dictionary ID for candidate group')
    row = {key: _f32(value) for key, value in features.items()}

    def get(key):
        return row.get(key, 0.)

    # 0x18055b395: keys 12 and 13 feed columns 0 and 1, not columns 12 and 13.
    a, b, lm, other = get('12'), get('13'), get('2'), get('14')
    if abs(b) > EPS:
        ratio = _f32(a / b)
        row['ratio'] = ratio
        row['dif'] = _f32(a - b)
        row['14_ratio'] = _f32(other * ratio)
        row['2_ratio'] = _f32(lm * ratio)
        row['ratio3'] = _f32(get('16') / b)
    row['len1'] = _f32(get('17') + a)
    row['len2'] = _f32(get('17') + b)
    if abs(row['len2']) > EPS:
        row['ratio2'] = _f32(row['len1'] / row['len2'])
    row['10'] = _f32(get('10') / 100.)
    row['9'] = _f32(get('9') / 1000.)
    if e2e_word:
        row['11'] = 71.
    elif dict_id == 1 and not keep_dict1_key11:
        row['11'] = 0.

    # 0x18055b4be..0x18055b9d0. For masked rows the client subtracts the
    # original inputs *after* rounding both sums; it does not recompute them.
    row['sum1_lm'] = _f32(get('4') + lm)
    row['sum2_lm'] = _f32(get('4') + other)
    row['sum3_lm'] = _f32(get('30') + row['sum1_lm'])
    row['sum4_lm'] = _f32(get('30') + row['sum2_lm'])
    row['sum5_lm'] = _f32(other + get('24'))
    if dict_id in (128, 130) or (not get('6') and dict_id <= 0xfffd and dict_id not in E2E_DICTS):
        row['sum1_lm'] = row['sum2_lm'] = get('4')
        row['sum3_lm'] = _f32(row['sum3_lm'] - lm)
        row['sum4_lm'] = _f32(row['sum4_lm'] - other)
        row['sum5_lm'] = get('24')
        row['2'] = row['14'] = row['2_ratio'] = row['14_ratio'] = 0.
    return row


def _write_ranks(rows, name, scores):
    valid = []
    for row, score in zip(rows, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError('non-finite rank input')
        if score > -100.:
            valid.append((score, row))
        else:
            row[name + '_rank'] = 100.
            row[name + '_delta'] = -100.
    valid.sort(key=lambda pair: pair[0], reverse=True)
    for rank, (score, row) in enumerate(valid):
        row[name + '_rank'] = float(rank)
        row[name + '_delta'] = _f32(score - valid[0][0])


def group_features(rows, *, context_length):
    """Apply columns 172..178 to one already-selected, deduplicated model batch.

    Call separately for Sentence, Word and (if enabled) E2E Word. Unlike
    nnlm_deltas, these ranks use the projected, possibly masked feature values.
    """
    result = [dict(row, context_has=float(context_length > 0)) for row in rows]
    for key in ('39', '25', '2'):
        scores = []
        for row in result:
            score = _f32(row.get(key, 0.))
            if abs(_f32(row.get('ratio', 0.)) - 1.) >= EPS or abs(score) <= EPS:
                score = -100.
            scores.append(score)
        _write_ranks(result, key, scores)
    return result


@dataclass(frozen=True)
class Candidate:
    text: str
    dict_id: int
    field188: float  # Score before MixRank; used in adjacent duplicate detection.
    features: dict[str, float]  # Complete projected row before GetRankFeat arithmetic.


@dataclass(frozen=True)
class Preselection:
    mask: tuple[bool, ...]
    duplicates: tuple[bool, ...]
    swaps: tuple[tuple[int, int], ...]  # (promoted, displaced), in pairing order

    @property
    def active_mask(self):
        # +0x30 is set only after at least one replacement. The callback at
        # 0x1805562e8 can still see the provisional mask when this is None.
        return self.mask if self.swaps else None


@dataclass(frozen=True)
class Predictions:
    raw: dict[int, float]
    duplicates: frozenset[int]


def predict_batch(model, candidates, *, context_length, e2e_word=False, selected=None):
    """As score_batch, also retaining the duplicate indices for writeback."""
    if isinstance(selected, Preselection):
        if len(selected.mask) != len(candidates):
            raise ValueError('preselection must match candidate count')
        selected = selected.active_mask
    if selected is not None and len(selected) != len(candidates):
        raise ValueError('selection mask must match candidate count')
    if model.batch_limit is None:
        raise ValueError('expected a bundled model with slot parameters')
    previous = None
    kept = {}
    duplicates = set()
    for i, candidate in enumerate(candidates):
        if selected is not None:
            if not selected[i]:
                continue
        elif len(kept) >= model.batch_limit and candidate.dict_id not in (128, 130):
            continue

        # Require explicit values even for fields the caller thinks are absent.
        # An offline dictionary prior cannot fill a native LM column.
        if candidate.features.keys() != set(model.columns):
            raise ValueError('expected a complete projected row keyed by model column names')
        row = candidate_features(candidate.features, dict_id=candidate.dict_id, e2e_word=e2e_word,
                                 keep_dict1_key11=model.keep_dict1_key11)
        marker = _f32(candidate.field188)
        if not math.isfinite(marker) or not all(map(math.isfinite, row.values())):
            raise ValueError('non-finite candidate feature')
        if previous is not None:
            text, last_marker, last_row = previous
            if candidate.text == text and (marker == last_marker or row == last_row):
                duplicates.add(i)
                continue
        previous = (candidate.text, marker, row)
        kept[i] = row

    rows = group_features(kept.values(), context_length=context_length)
    raw = {i: model.score([row[name] for name in model.columns]) for i, row in zip(kept, rows)}
    return Predictions(raw, frozenset(duplicates))


@dataclass(frozen=True)
class WritebackInput:
    """Native side inputs, separate from the projected LightGBM feature row."""
    dict_id: int
    field190: float
    field19c: float
    field1a0: float
    flag259: bool
    key36: int = 0
    key21: dict[int, int] | None = None
    skip_word: bool = False  # Word-only exclusion lookup at 0x18077a3c0


@dataclass(frozen=True)
class Writeback:
    position: int
    field190: float
    field18c: float


def candidate_class(row, key23=0):
    """0x18055bff0: native classification, not the model's dictionary ID."""
    if row.dict_id not in (128, 130) or row.key21 is None:
        return 8
    if not {0, 1, 3, 4} <= row.key21.keys():
        raise ValueError('incomplete key 21 map')
    subkey = {0: 0, 8: 0, 1: 3, 4: 4, 2: 1}.get(row.key36)
    if subkey is None or not row.key21[subkey]:
        return 7
    return subkey if (key23 & 255) == subkey else 6


def writeback(model, inputs, predictions, *, swaps=()):
    """0x180556924..0x180556db4. Return writes only, keyed by original index.

    Pass preselection.swaps only if the position-swap option (+0x268) is on.
    This is before Sentence/Word postprocessing, not the final candidate order.
    """
    params = model.writeback
    if params is None or model.duplicate_value is None:
        raise ValueError('model has no writeback parameters')
    raw, duplicates = predictions.raw, predictions.duplicates
    if raw.keys() & duplicates or any(not 0 <= i < len(inputs) for i in raw.keys() | duplicates):
        raise ValueError('inconsistent batch indices')
    if not all(math.isfinite(x) for x in raw.values()):
        raise ValueError('non-finite prediction')
    # At this point the earlier duplicate path has already written -50 to +0x190.
    positions = {}
    for i, row in enumerate(inputs):
        if not all(map(math.isfinite, (row.field190, row.field19c, row.field1a0))):
            raise ValueError('non-finite writeback input')
        if i not in duplicates and abs(_f32(row.field190)) <= EPS and not row.skip_word:
            positions[i] = len(positions)
    for new, old in swaps:
        if not (0 <= new < len(inputs) and 0 <= old < len(inputs)):
            raise ValueError('invalid swap indices')
        if new in positions and old in positions:
            positions[new], positions[old] = positions[old], positions[new]

    indexed = any(inputs[i].dict_id not in (128, 130) and inputs[i].flag259
                  and _f32(inputs[i].field19c) > 1000.
                  for i in sorted(raw)[:params.last_trigger_index + 1])
    result = {}
    for i, pos in positions.items():
        row = inputs[i]
        score = _f32(raw.get(i, model.duplicate_value))
        bonus = _f32(1. - pos * .1)
        if not params.t9:
            bonus = _f32(bonus * 5.)
        value = _f32(_f32(score + _f32(row.field19c)) + bonus)
        if row.key36 and candidate_class(row) == 7:
            penalty = (_f32(i * params.indexed_penalty)
                       if indexed and row.key36 == 1 else params.fixed_penalty)
            value = _f32(value - penalty)
        value = _f32(value + .5 * _f32(row.field1a0))
        result[i] = Writeback(pos, score, value)
    return result


def v3_filter_adjust(score, adjustment, length, family_score=None, k39=None, *, special):
    """Scalar kernel of 0x180608310 at 0x18060883e..0x1806088f9.

    Caller supplies the old fields of a row that reached the update branch.
    None represents a flag-disabled/absent K39, not a zero-valued K39.
    Each instruction rounds to binary32; the final threshold is binary64.
    """
    delta = 0.
    base = family_score if special and family_score is not None and abs(family_score) > _f32(1e-6) else None
    if not special:
        base = k39
    if base is not None:
        delta = _f32(_f32(_f32(base - score) + length) - adjustment)
    updated = _f32(delta + adjustment)
    return (_f32(score + updated) if abs(updated) > .0001 else score), updated


def v3_first_eligible(tag, gate):
    """0x18055c410: Can this variant participate in the priority first pop?

    gate comes from candidate +0x20/0x80/0x88/0x40 for tags 0/13/14/16.
    This predicate does not rebuild the per-text map in its 0x180607d40 caller.
    """
    if not 0 <= tag < 32 or not 0 <= gate < 256:
        raise ValueError('unsupported candidate variant or gate byte')
    bit = {0: 1, 13: 2, 14: 2, 16: 1}.get(tag)
    return bit is None or bool(gate & (1 << bit))


@dataclass(frozen=True)
class PccPriorityRow:
    position: int
    used: int
    cover: int
    source: int
    tag: int
    gate: int
    extra: int = 0  # tag-selected +0x50/+0x70/+0x64


def pcc_first_priority(rows):
    """0x180605b90 on visible rows in the post-filter index order.

    Return the ordinary competitor that blocks the first PCC row for the
    priority pop, not a delete, score change or physical-slot swap. The
    caller must have skipped +0x360 rows, and supply the real K13/12/11 and
    the tag-selected field where read. Only position zero can arm the gate.
    """
    armed = False
    ordinary = None
    for r in rows:
        if r.used != r.cover:
            return ordinary if armed else None
        if r.position == 0:
            if r.source != 29:
                return None
            armed = True
        elif armed and ordinary is None and r.tag in (0, 16, 23) and not r.extra and r.source == 0:
            if not v3_first_eligible(r.tag, r.gate):
                return None
            ordinary = r.position
    return None  # reaching the end is not the same as finding a shorter row


def pcc_full_order(rows):
    """0x180605640, projected onto the leading visible full-coverage run.

    Input is (text, K11) in index order, stopping before K13 != K12.
    A later annotation overwrites the earlier position for the same text.
    Non-PCC matches set +0x360 except at position zero: swap the two
    indices there, then process the displaced row at its new position.
    Return original indices; the physical pool and LTR counts do not shrink.
    """
    annotations = {text: i for i, (text, source) in enumerate(rows) if source == 29}
    order = list(range(len(rows)))
    visible = []
    for i, slot in enumerate(order):
        text, source = rows[slot]
        if source != 29 and text in annotations:
            if i:
                continue
            other = annotations[text]
            order[i], order[other] = order[other], slot
        visible.append(order[i])
    return visible
