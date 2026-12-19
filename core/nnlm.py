"""Streaming LiteRT model and vocabulary-aware path promotion."""

import json
import math
import struct
from collections import defaultdict
from dataclasses import dataclass, replace

from .lexicon import HashTable, fingerprint, integers, u32
from .ltr import _f32 as f
from .parameters import Parameters


def unpack_model(data, *, check_hashes=False):
    if not data or data[0] != 1:
        raise ValueError('unsupported NNLM container')
    pos = 1
    sections = []
    for _ in range(4):
        if pos + 4 > len(data):
            raise ValueError('missing NNLM section')
        size = u32(data, pos)
        pos += 4
        if not size or size > len(data) - pos:
            raise ValueError('invalid NNLM section length')
        sections.append(data[pos:pos + size])
        pos += size
    model, config, vocab, initial = sections
    if pos != len(data) or model[4:8] != b'TFL3' or len(config) != 80:
        raise ValueError('unsupported NNLM layout')
    words = vocabulary(vocab, u32(config, 44), check_hashes=check_hashes)
    return model, words, json.loads(initial)


def vocabulary(data, count, *, check_hashes=False):
    """Enumerate tokens without dependencies; optionally verify both hash directions."""
    if count <= 0 or len(data) < 17 or u32(data, 4) != count or data[-9:] != struct.pack('<BQ', 0, count):
        raise ValueError('invalid NNLM vocabulary header')
    words = {}
    verified = set()
    for bucket, stored, blob in HashTable(data[:-9]).records():
        fields = list(integers(blob))
        if len(fields) < 3 or fields[0] != len(fields) - 2 or fields[-1] >= count:
            raise ValueError('invalid NNLM token')
        word = ''.join(chr(c) for c in fields[1:-1])
        token = fields[-1]
        if check_hashes:
            # Each payload occurs twice: UTF-8 -> id and DEL + decimal id -> UTF-8.
            for raw in (word.encode(), b'\x7f' + str(token).encode()):
                h, key = fingerprint(raw)
                if (h % count, key) == (bucket, stored):
                    verified.add(raw)
                    break
            else:
                raise ValueError('NNLM token hash mismatch')
        if word in words and words[word] != token:
            raise ValueError('conflicting NNLM token')
        words[word] = token
    if check_hashes and len(verified) != 2 * count:
        raise ValueError('incomplete NNLM reverse index')
    if len(words) != count or len(set(words.values())) != count or '<unk>' not in words:
        raise ValueError('incomplete NNLM vocabulary')
    return words


def streaming_score(ids, first, predictions, *, cached=0., scored=None):
    """0x1806f8834..0x1806f88f1 for a single row of already computed tensors.

    `scored` counts trailing tokens to add to a cached score. Token 0 uses
    the cache's distribution; token j > 0 uses output position j - 1.
    No cache lookup, tokenization or normalization is assumed here.
    """
    n = len(ids)
    if scored is None:
        scored = n
    if (not n or not 0 <= scored <= n or not math.isfinite(cached)
            or (scored and len(predictions) < n - 1)):
        raise ValueError('invalid streaming score window')
    score = f(cached)
    for j in range(n - scored, n):
        source = first if j == 0 else predictions[j - 1]
        token = ids[j]
        if not 0 <= token < len(source) or not math.isfinite(source[token]):
            raise ValueError('invalid token or non-finite log probability')
        score = f(score + f(source[token]))
    return score


class LanguageModel:
    """Run the original local model, not the client's final ranking policy."""

    def __init__(self, data):
        import numpy as np
        from ai_edge_litert.interpreter import Interpreter

        model, self.ids, initial = unpack_model(data)
        self.unknown = self.ids['<unk>']
        self.past = np.asarray(initial['start_cache'], np.float32).reshape(initial['shape'])
        self.first = np.asarray(initial['log_softmax'], np.float32)
        self.runtime = Interpreter(model_content=model, num_threads=1)
        self.inputs = {t['name']: t['index'] for t in self.runtime.get_input_details()}
        self.outputs = {t['name']: t['index'] for t in self.runtime.get_output_details()}
        if (self.past.shape != (3, 2, 1, 4, 1, 64) or self.first.shape != (len(self.ids),)
                or set(self.inputs) != {'input_ids', 'past', 'z_flag'}
                or not {'Identity', 'Identity_1'} <= self.outputs.keys()):
            raise ValueError('unexpected GPT-2 signature')

    def _run(self, ids, past, *, keep_cache=False):
        import numpy as np

        t = self.runtime
        for name, tensor in [('input_ids', ids), ('past', past)]:
            t.resize_tensor_input(self.inputs[name], tensor.shape, strict=True)
        t.allocate_tensors()
        t.set_tensor(self.inputs['input_ids'], ids)
        t.set_tensor(self.inputs['past'], past)
        t.set_tensor(self.inputs['z_flag'], np.zeros(1, np.int32))
        t.invoke()
        # Identity_1 already includes the input cache. Do not append it twice.
        cache = t.get_tensor(self.outputs['Identity_1']) if keep_cache else None
        return t.get_tensor(self.outputs['Identity']), cache

    def score(self, texts, context='', *, streaming=False):
        """Exclude context and EOS. Opt in to sequential client float32 additions.

        This changes only the reduction, not the prototype's cache or OOV policy.
        """
        import numpy as np

        def encode(text):
            return [self.ids.get(c, self.unknown) for c in text]

        if len(context) > 100 or any(not 1 <= len(t) <= 100 for t in texts):
            raise ValueError('use 1–100 character candidates and at most 100 context characters')
        past, first = self.past, self.first
        if context:
            y, past = self._run(np.array([encode(context)], np.int32), past, keep_cache=True)
            first = y[0, -1]
        groups = defaultdict(list)
        for i, text in enumerate(texts):
            groups[len(text)].append(i)
        scores = [0.] * len(texts)
        for length, group in groups.items():
            for start in range(0, len(group), 16):
                batch = group[start:start + 16]
                ids = np.array([encode(texts[i]) for i in batch], np.int32)
                if length == 1:
                    for j, i in enumerate(batch):
                        scores[i] = float(first[ids[j, 0]])
                    continue
                y, _ = self._run(ids[:, :-1], np.repeat(past, len(batch), axis=2))
                if streaming:
                    for j, i in enumerate(batch):
                        scores[i] = streaming_score(ids[j], first, y[j])
                    continue
                values = first[ids[:, 0]].astype(np.float64)
                values += np.take_along_axis(y, ids[:, 1:, None], axis=2).sum(axis=(1, 2))
                for i, value in zip(batch, values):
                    scores[i] = float(value)
        return scores


@dataclass(frozen=True)
class Boost:
    max_chars: int
    thresholds: tuple[float, float, float]
    levels: tuple[float, float, float]
    ceiling: float
    knee: float

    @classmethod
    def read(cls, data):
        # 0x18073cf50 (+0x688) and 0x18073d070 (+0x148).
        hp = Parameters(data)
        nn = hp.slot(32, 7)
        limit = struct.unpack_from('<i', data, nn + 12)[0]
        values = (struct.unpack_from('<6f', data, nn + 20)
                  + struct.unpack_from('<2f', data, hp.slot(5, 9) + 8))
        defaults = (1., 3., 6., 1., 2., 3., -2., -3.)
        values = tuple(v if abs(v) > .0001 else d for v, d in zip(values, defaults))
        if (not all(map(math.isfinite, values)) or not values[0] < values[1] < values[2]
                or not values[3] < values[4] < values[5] or values[6] <= values[7]):
            raise ValueError('invalid NNLM boost parameters')
        return cls(limit if limit > 0 else 8, values[:3], values[3:6], *values[6:])

    def gain(self, neural, baseline, lm, length):
        """0x1805841b0, ranker +0xa2 clear. Caller checks for a better NNLM.

        The bottom segment really compares the *raw* negative log score to
        the first threshold in this branch. The two inverse slopes are formed
        with a double denominator, then narrowed before the float division.
        """
        if length <= 0 or not all(map(math.isfinite, (neural, baseline, lm))):
            raise ValueError('expected a positive length and finite scores')
        neural, lm = f(neural), f(lm)
        delta = f(f(neural - f(baseline)) / length)
        if length > 1:
            a, b, c = self.thresholds
            x, y, z = self.levels
            if delta > c:
                delta = z
            elif delta > b:
                slope = f(f(c - b) / (f(z - y) + 1e-8))
                delta = f(f(f(delta - b) / slope) + y)
            elif neural > a:
                slope = f(f(b - a) / (f(y - x) + 1e-8))
                delta = f(f(f(delta - a) / slope) + x)
        total = f(delta + lm)
        if total > self.knee:
            offset = f(f(1. / f(self.ceiling - self.knee)) - self.knee)
            delta = f(f(self.ceiling - f(1. / f(offset + total))) - lm)
        return max(0., delta)

    def eligible(self, rows, *, initial=False, cap=None):
        """Indices in a sorted, shrink-filtered column, before text dedup.

        0x180586810 -> 0x1808fbe30 -> 0x18057de00. Only path class 0,
        no edits/completion by default. V10 explicitly permits tag 25.
        No special dictionary leader. The two T26
        records start with 3 or 5; the allowed positive depth delta is 0.
        """
        if not rows:
            return []
        def valid(path):
            b = path.beam
            # V10 experiment: a single terminal double-pinyin initial can
            # have K25. Do not treat generic T26 completions as clean paths.
            return b.flag228 or (initial and b.field234 == 1 and not b.field238
                                 and bool(path.trace) and path.trace[-1].span.records[-5:-4] == bytes([25]))

        first = rows[0]
        size = len(first.text)  # +0x24c for ordinary Chinese words
        if (first.beam.depth < 2 or size > self.max_chars or first.beam.flag1f8
                or not valid(first)):
            return []
        if cap is None:
            cap = 3 if first.state.flag252 else 5
        return [i for i, row in enumerate(rows[:cap])
                if valid(row) and row.beam.depth <= first.beam.depth
                and len(row.text) == size and not (row.beam.depth > 1
                and row.beam.flag1f8 and row.beam.flag1f9)]

    def rank(self, rows, model, *, neural=None, score_shared=False, initial=False, cap=None):
        """0x1805877b0: give only the winning path +0x210, then rotate.

        Later columns see this order, not a new LM prior. Equal texts may
        share one model invocation but must keep separate links and scores.
        Pass a fresh dict as neural to collect K25 by returned path index.
        Paths not scored by this call have no entry.
        """
        ids = self.eligible(rows, initial=initial, cap=cap)
        texts = list(dict.fromkeys(rows[i].text for i in ids))
        # Distinct segmentations can share one surface and still carry
        # K25 into a later prefix batch, even when promotion is impossible.
        if len(texts) < 2 and not (score_shared and len(ids) > 1):
            return rows
        scores = dict(zip(texts, model.score(texts, streaming=True), strict=True))
        if neural is not None:
            # V7 uses K25 on the actual eligible paths, not every homograph.
            neural.update((i, scores[rows[i].text]) for i in ids)
        baseline = scores[texts[0]]
        if baseline >= f(-1e-5):
            return rows
        best, winner = rows[0], 0
        for i in ids[1:]:
            row = rows[i]
            score = scores[row.text]
            if not baseline < score < f(-1e-5):
                continue
            extra = self.gain(score, baseline, row.beam.field1d8, len(row.text))
            if f(row.beam.search_score + extra) > best.beam.search_score:
                beam = replace(row.beam, field210=extra, flag220=extra > f(1e-6))
                best = replace(row, state=replace(row.state, beam=beam))
                winner = i
        if not winner:
            return rows
        if neural is not None:
            promoted = neural.pop(winner)
            for i in reversed(range(winner)):
                if i in neural:
                    neural[i + 1] = neural.pop(i)
            neural[0] = promoted
        return [best, *rows[:winner], *rows[winner + 1:]]


class VocabularyBoost(Boost):
    """V10 empty-context gate, for both the settled and open columns."""

    def rank(self, rows, model, **kwargs):
        # An unknown token in the reference text is not a low-scoring
        # baseline against which an in-vocabulary alternate can win.
        # Leave the generic streaming scorer and other decoders unchanged.
        if rows and any(c not in model.ids for c in rows[0].text):
            return rows
        return super().rank(rows, model, **kwargs)
