"""Admit shorter candidates, restore protected words and continue the cursor."""

from dataclasses import dataclass, replace

from .items import Item, relative_scores
from .ltr import _f32 as f
from .shortpool import EvenFeed, zero_position
from .words import continuation_yields


@dataclass(frozen=True)
class RootFeed:
    english_used: int


class Prefixes:
    sentence_cap = 10

    @staticmethod
    def _word_links(columns, neural, longer):
        links = {}
        for end, scores in neural.items():
            for i, path in enumerate(columns[end]):
                if path.beam.depth == 1:
                    links.setdefault((end, path.text), (path, scores.get(i, 0.)))
        # On exactly equal K39, try the original Beam visit order.
        order = {key: i for i, key in enumerate(links)}
        longer.sort(key=lambda x: (-x[0], -x[2], order.get(x[:2], len(order))))
        return links

    @staticmethod
    def _prefix_paths(columns, neural, allowed):
        # Differential hypothesis: non-leading strong paths can also
        # compete at a proper prefix with a retained single-word path.
        # For two pairs require a direct bigram as well.
        return [Item(p.text, end, 65535, p.beam.search_score, 0., p.beam.field1d8,
                     p, neural[end].get(i, 0.))
                for end, words in allowed.items() if words
                for i, p in enumerate(columns[end]) if i and p.beam.depth > 1
                and (end > 4 or p.state.flag252) and p.beam.search_score > -5.]

    def _english_suffixes(self, keys, columns, spans):
        # K35 describes competing paths ending at this boundary. An English
        # last edge need not start at key zero. Only compute the flag here;
        # do not turn this shortcut into a new Chinese/English sentence.
        for end in spans:
            scores = [p.beam.search_score for p in columns.get(end, ())]
            # A sparse column has a free head slot. Permit an odd start
            # here as a reachability estimate, not a scored odd column.
            if len(scores) < 3:
                if any(self.english.exact(keys[start:end])
                       for start in range(max(1, end - 4), end - 1)):
                    yield end
                continue
            for start in range(max(2, end - 4 + end % 2), end - 1, 2):
                if self._suffix_in_head(keys[start:end], columns[start], scores):
                    yield end
                    break

    def _suffix_in_head(self, suffix, parents, scores):
        for entry in self.english.exact(suffix):
            mark = next(v for n, _, v in entry.marks if n == len(suffix))
            cost = self.params.weights[8] + (.02 * (mark - 25) if mark else 0.)
            for parent in parents:
                tr = self.lm.transition(parent.state.word, entry.text)
                prior = parent.beam.search_score + tr.score + cost
                if sum(score > prior for score in scores) < 3:
                    return True
        return False

    def _with_fields(self, item, keys, history):
        if item.source != 0:
            return item
        path, neural = history.get((item.end, item.text), (None, 0.))
        if path is not None:
            b = path.beam
            lm = b.field1dc if b.flag208 else b.field1d8
            if b.flag208:
                item = replace(item, prior=f(b.search_score + b.field20c))
        elif item.end == 2:
            # Independent Word with no Beam link (K8=0).
            lm = item.prob
        else:
            # Three-key mixed word absent from the even-key graph.
            name = self.trie.names[self.prefix_words.symbols[keys[:2]][-1]]
            spelling = name + ',' + keys[2:item.end].upper()
            polyphonic = self.wsd.lookup(item.text, spelling).count > 1
            lm = item.prob if polyphonic else self.lm.transition('<s>', item.text).score
        return replace(item, lm=lm, path=path, neural=neural)

    @staticmethod
    def _admission_prior(row, history):
        # The producer consumes the initial order, before K39 restoration.
        end, text, prob = row
        path, _ = history.get((end, text), (None, 0.))
        if path is not None and path.beam.flag208:
            return f(path.beam.search_score + path.beam.field20c)
        return prob

    def _occupied(self, keys, count, slots, longer, english, extra):
        if slots is None or len(keys) < 5 or not longer:
            return count
        # Zero-score duplicates sort *after* positive +18c rows. They
        # consume capacity only if they precede the HIGH tail gate.
        pos = zero_position(self, len(keys), count, longer, english, extra)
        return count + min(slots - count, max(0, self.sentence_cap - pos))

    @classmethod
    def _admit(cls, count, longer, english, history, extra):
        # Inferred from snapshots, not recovered DLL parameters. Up to ten
        # Sentence rows including full, duplicate and English paths. Strong
        # Chinese links can survive beyond the ordinary frequency cutoff.
        budget = max(0, cls.sentence_cap - count - len(extra))
        candidates = [(row[0], cls._admission_prior(row, history), i)
                      for i, row in enumerate(longer)]
        candidates.extend((x.end, x.prior, len(longer)+i) for i, x in enumerate(english))
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        chosen = {i for _, _, i in candidates[:budget]}
        words = []
        for i, item in enumerate(longer):
            path, _ = history.get(item[:2], (None, 0.))
            if i in chosen or (path is not None and path.beam.search_score > -6.):
                words.append(item)
        return words, [x for i, x in enumerate(english, len(longer)) if i in chosen]

    def _join(self, keys, count, longer, singles, first, english, english_head,
              history, extra, *, sentence_slots=None, scatter=None):
        # Long SLWD and the same sentence are separate physical rows.
        # If the word and the remaining prefix links fill the protected
        # group, an English tail recovers K39 rather than its LM prior.
        restore = bool(scatter and len(keys) > 10 and scatter.shared_word and not extra
                       and count + len(longer) >= self.ltr.post.head_size and len(english) == 1)
        used = 0
        if isinstance(sentence_slots, RootFeed):
            used = sentence_slots.english_used
            sentence_slots = None
        if isinstance(sentence_slots, EvenFeed):
            # A clean restored Sentence head can change a short English
            # tail's score to K39. Do not change its LTR or admission prior.
            restore = (sentence_slots.restore and not extra
                       and count + len(longer) >= self.ltr.post.head_size
                       and (len({e.end for e in english}) == 1 or (len(keys) >= 6 and scatter.word_head)))
            sentence_slots = sentence_slots.slots
        prefix = self._join_prefixes(keys, count, longer, singles, first, english, english_head,
                               history, extra, sentence_slots=sentence_slots, restore_english=restore,
                               scatter=scatter)
        if len(keys) == 3 and len(english) > 1 and self.english.exact(keys):
            used = 1
        if used and english:
            variants = {x.text for x in english}
            keep = list(dict.fromkeys(t for t, _ in prefix if t in variants))[:2 - used]
            prefix = [(t, end) for t, end in prefix if t not in variants or t in keep]
        return prefix

    def _join_prefixes(self, keys, count, longer, singles, first, english, english_head,
              history, extra, *, sentence_slots=None, restore_english=False, scatter=None):
        # Short English entries take slots at the two-key boundary even
        # when later excluded by the Sentence quota. Rank the bounded group
        # BEFORE continuing with the remainder of the single-character stream.
        size = max(0, 29 - sum(x.end == 2 for x in english))
        if (sentence_slots is not None and len(keys) == 4 and not longer and not extra
                and all(e.end == 2 for e in english)):
            # Short ID-1 tails (tag 0, gate 4, detail 65535) set their
            # own block latch at the HIGH producer cap. Physical slots
            # include duplicates and zero rows, unlike the LTR offset.
            _, delivered = self._admit(sentence_slots, (), english, history, ())
        else:
            # Repeated constructor calls may use multiple producer slots
            # without adding rows to the projected LTR group below.
            occupied = self._occupied(keys, count, sentence_slots, longer, english, extra)
            longer, english = self._admit(occupied, longer, english, history, extra)
            delivered = english
        active = singles[:size]
        prior = {x.text: x.prior for x in self._single_pool(active, first)}
        order = {p.text: j for j, p in enumerate(first)}
        active.sort(key=lambda x: (-x.prob, -prior[x.text], order.get(x.text, len(first))))
        if scatter is not None:
            def head_scores(entries, bias):
                # Separate Word batch, starting at position zero.
                pool = [self._with_fields(Item(x.text, 2, 0, prior[x.text], x.prob), keys, history)
                        for x in entries[:self.ltr.batch_limit]]
                scores = relative_scores(self.ltr, pool, len(keys), path_fields=True, english_head=english_head)
                top = sorted(range(len(pool)), key=scores.__getitem__, reverse=True)[:self.ltr.post.head_size]
                return {pool[i].text: f(bias + scores[i]) for i in top}

            active = scatter.restore(active, prior, history, longer, count=count,
                                     english=delivered, head_scores=head_scores)
        prefix = self._prefix(keys, count, longer, active, first, english, english_head, history, extra, delivered=delivered if delivered is not english else None,
                              restore_english=restore_english, scatter=scatter)
        # Two captures had three short English variants in the ordinary pool
        # but only the first two were emitted. Do not count raw fallback keys.
        if len(delivered) > 2:
            variants = {e.text for e in delivered}
            keep = list(dict.fromkeys(t for t, _ in prefix if t in variants))[:2]
            prefix = [(t, end) for t, end in prefix if t not in variants or t in keep]
        prefix.extend(self._continuation(keys, singles, size))
        return prefix

    @staticmethod
    def _single_pool(singles, first):
        # The prefix adds field20c to polyphonic paths, while unambiguous
        # entries restore the dictionary probability via field214.
        paths = {r.text: r.beam for r in first if r.beam.flag208}
        for e in singles:
            b = paths.get(e.text)
            pre = f(b.search_score + b.field20c) if b else e.prob
            yield Item(e.text, 2, 0, pre, e.prob)

    @staticmethod
    def _chinese(longer, singles):
        return [(t, end) for end, t, _ in longer] + [(e.text, 2) for e in singles]

    def _prefix(self, keys, count, longer, singles, first, english, english_head,
                history=None, extra=(), *, delivered=None, restore_english=False, scatter=None):
        protect = (scatter is not None and not extra and longer and
                   (longer[0][:2] in scatter.leaders or
                    (not scatter.word_head and count <= 2 and any(
                        history.get(row[:2], (None, 0.))[1] for row in longer))))
        if protect:
            longer = list(longer)  # the filter permutes display positions, not constructor input
        cross = scatter is not None and len(keys) >= 6 and longer and singles and not extra
        if not english and not extra and not protect:
            if not cross:
                return self._chinese(longer, singles)
            if not scatter.word_head:
                return scatter.combine(longer, singles)
        # English belongs to the sentence batch. Singles restart at position
        # zero in a separate Word batch; compare the two heads before restore.
        single = sorted(self._single_pool(singles, first), key=lambda x: x.prior, reverse=True)
        n = len(keys)
        model = self.ltr
        multi = [Item(t, size, 0, prob, prob) for size, t, prob in longer]
        if history is not None:
            multi = [self._with_fields(item, keys, history) for item in multi]
            if scatter is not None:
                # A promoted single-link prefix keeps its gain in the
                # constructor order; K39 and the history LM stay unchanged.
                multi = [replace(x, prior=f(x.prior + x.path.beam.field210))
                         if x.path and x.path.beam.flag220 and not x.path.beam.flag208 else x
                         for x in multi]
        multi.extend(english)
        multi.extend(extra)
        bias = {size: self.length.bias(size, n) for size in {2, *(x.end for x in multi)}}
        multi.sort(key=lambda x: bias[x.end] + x.prior, reverse=True)

        def merge_scores(pool, offset, *, word_batch=False):
            limit = max(0, model.batch_limit - offset)
            batch = pool[:limit]
            if history is not None and word_batch:
                batch = [self._with_fields(item, keys, history) for item in batch]
            values = relative_scores(model, batch, n, english_head=english_head,
                                     path_fields=True)
            predicted = [bias[x.end] + v - .5 * offset for x, v in zip(pool, values)]
            if protect and not word_batch:
                scatter.protect(model, longer, batch, predicted, offset)
            if extra and not word_batch:
                # Like the full group, estimate the K25 head bonus only
                # where a sentence competes with dictionary words.
                peak = max((x.neural for x in batch if x.neural), default=None)
                for i, x in enumerate(batch):
                    if x.neural == peak:
                        predicted[i] += model.post.best25_bonus
            order = sorted(range(len(predicted)), key=predicted.__getitem__, reverse=True)
            keep = set(order[:max(0, model.post.head_size - offset)])
            for i, x in enumerate(pool):
                prior = x.prob if restore_english and x.source == 1 else x.prior
                yield (predicted[i] if i in keep else bias[x.end] + prior - model.post.tail_penalty), x

        # The number of Chinese rows ahead of an English item is determined
        # before the frequency restore. Their own order comes from K39.
        ranked_words = list(merge_scores(single, 0, word_batch=True))
        ranked = sorted([*ranked_words, *merge_scores(multi, count)], key=lambda pair: pair[0], reverse=True)
        chinese = iter(scatter.combine(longer, singles, ranked_words) if cross else
                       self._chinese(longer, singles))
        # Tail rejection is after prediction. Keep rejected rows through
        # the LTR batch, but don't let them consume a Chinese position.
        return [(x.text, x.end) if x.source else next(chinese) for _, x in ranked
                if delivered is None or x.source != 1 or x in delivered]

    def _continuation(self, keys, singles, size):
        if not self._four_pairs(keys) or self.english.marked_group(keys):
            yield from ((e.text, 2) for e in singles[size:])
            if keys[0] in "aeiuv":
                yield keys[0].upper(), 1
                yield keys[0], 1
            return
        prefix, full = self._word_edges(keys)
        for _, head in continuation_yields(self.main, keys[0], full, prefix):
            yield head.text, head.edge.end
