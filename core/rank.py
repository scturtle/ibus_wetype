"""Full-span candidate ranking for odd and even endpoints."""

from dataclasses import replace

from .columns import _english_leader, _literal_leader
from .handoff import sent_among_words, terminal_batches, terminal_handoff
from .items import Item, full_words, relative_scores, restore_words, sentence_paths, word_frequencies
from .ltr import _f32 as f
from .prefixes import RootFeed
from .shortpool import (
    EvenFeed,
    feed_slots,
    initial_pool,
    mixed_even,
    mixed_head,
    pair_pool,
    positive_links,
    repeated_slots,
    six_feed,
)
from .threepool import ThreeLayout, supplement_initial
from .words import pcc_three_rows


def _mark_english(items):
    return [replace(x, english_tail=True) if x.path.trace[-1].entry.dict_id == 1 else x
            for x in items]


class Ranking:
    def _root_sentences(self, keys, model, rows, neural):
        """An English first link can compete without being a prefix hint.

        Only project the long, sentence-only feed. Keep a Chinese leader's
        K25 even if it was the sole eligible row and could not be promoted.
        """
        n = len(keys)
        first, second, _ = terminal_batches(rows, self.terminal_limits)
        if second:
            return None
        mixed = {i for i in first if rows[i].trace[0].entry.dict_id == 1
                 and rows[i].trace[0].span.stop == 4}
        if not mixed:
            return None
        if (not neural and 0 not in mixed and self.boost.eligible(rows, initial=bool(n % 2)) == [0]
                and all(c in model.ids for c in rows[0].text)):
            neural = {0: model.score([rows[0].text], streaming=True)[0]}
        group = sentence_paths(rows, n, neural, multihop_slots=set(first))
        group = [replace(x, english_tail=True) if x.path.trace[0].entry.dict_id == 1 else x
                 for x in group]
        scores = relative_scores(self.ltr, group, n, path_fields=True, english_head={n})
        order = sorted(range(len(group)), key=scores.__getitem__, reverse=True)
        # The two-variant limit is at delivery, not preselection. Its
        # remaining capacity is shared with the shorter English offers.
        kept = set()
        head = []
        for i in order:
            item = group[i]
            if item.english_tail:
                if len(kept) == 2:
                    continue
                kept.add(item.text)
            head.append(item.text)
        return head, len(group), RootFeed(len(kept))

    def _rank_full(self, keys, model, rows, neural, words, secondary, english, english_head):
        if len(keys) == 1:
            return initial_pool(self, keys, rows, neural, words)
        n = len(keys)
        if n == 2:
            pool = pair_pool(self, keys, rows, words, english, english_head)
            if pool is not None:
                return pool
        if n == 3 and rows and self._short_terminal(keys, n):
            edges = self._word_edges(keys)
            if not self.english.marked_group(keys):
                words = supplement_initial(self, rows, n, edges[1], words)
            layout = ThreeLayout.build(self, keys, edges, rows, english)
            head, count = self._full(keys, rows, neural, words, secondary, english, english_head, layout=layout)
            return head, count, None
        if n == 4 and rows and self._unique_pairs(keys):
            return self._rank_four(keys, model, rows, neural, words, secondary, english, english_head)
        if n > 10 and not words and not secondary and any(p.trace[0].entry.dict_id == 1 for p in rows):
            root = self._root_sentences(keys, model, rows, neural)
            if root is not None:
                return root
        if 5 <= n <= 10 and _english_leader(rows):
            english_head = english_head | {n}
        ordinary = n in (6, 8, 10) and bool(rows) and all(
            link.entry.dict_id == 0 and link.span.spelling.islower() for p in rows for link in p.trace)
        if ordinary:
            first, second, among = terminal_batches(rows, self.terminal_limits)
            paths = sentence_paths(rows, n, neural, multihop_slots=set(first + second))
            sources = {x.source for x in paths}
        if (ordinary and sources == {65535} and not words
                and len(secondary) >= self.ltr.post.head_size):
            # The entire predicted head may come from SLWD even when
            # every Beam path is multi-link. Restore the group before
            # merging the sentence tails, not just the word subsequence.
            items, _, top, _ = mixed_head(self.ltr, n, paths, rows, neural, secondary,
                                           english_head, among)
            if all(x.source == 15 for x in top):
                order = sorted(items, key=lambda x: -(x.prob if x.source == 15 else x.prior))
                head = list(dict.fromkeys(x.text for x in order))
                count, slots = six_feed(paths, rows, secondary, first, second, len(items), self.ltr.batch_limit)
                return head, count, EvenFeed(slots, True)
        if ordinary and sources == {0, 65535}:
            head, count, restore = mixed_even(self, n, paths, rows, neural, words, secondary,
                                               english_head, among)
            slots = None
        else:
            head, count, slots = self._handoff(keys, model, rows, neural, words, secondary, english,
                                                   english_head)
            restore = ordinary and sources == {0}
        if (n == 5 or n > 10) and rows:
            slots = feed_slots(rows, self.terminal_limits, count, words, secondary)
        if 7 <= n <= 10:
            slots = repeated_slots(rows, self.terminal_limits, count, len(secondary))
        if ordinary:
            if n == 6:
                count, slots = six_feed(paths, rows, secondary, first, second, count, self.ltr.batch_limit)
            slots = EvenFeed(slots, restore)
        return head, count, slots

    def _default_rank(self, keys, model, rows, neural, words, secondary, english, english_head):
        head, count = self._full(keys, rows, neural, words, secondary, english, english_head)
        return head, count, None  # physical Sentence prefix offset not projected

    def _full(self, keys, rows, neural, *args, **kwargs):
        if self._short_terminal(keys, len(keys)):
            # No English-path constructor/dispatch yet. Do not expose newly
            # selected ID-1 slots as Chinese predictions or double-count the
            # independent exact English stream. The Beam quota stays used.
            keep = [(i, row) for i, row in enumerate(rows) if row.trace[-1].entry.dict_id != 1]
            rows = [row for _, row in keep]
            neural = {j: neural[i] for j, (i, _) in enumerate(keep) if i in neural}
        return self._rank_open(keys, rows, neural, *args, **kwargs)

    def _rank_open(self, keys, rows, neural, words, secondary, english, english_head, *, layout=None):
        n = len(keys)
        if not n % 2 or n > 10:
            return self._rank_words(keys, rows, neural, words, secondary, english, english_head)
        # Preserve duplicate paths. The partial cost is already in the
        # search score, not in the independent Word or SLWD probability.
        paths, word_count = self._odd_paths(keys, rows, neural)
        items = [replace(x, prior=f(x.prior + x.path.beam.field20c)) if x.source == 0 else x
                 for x in paths]
        linked = {x.text for x in items if x.source == 0}
        remaining = [w for w in words if w.text not in linked and (n > 1 or not w.text.isascii())]
        cost = self.params.weights[1]
        items.extend(Item(w.text, n, 0, f(w.prob + cost), w.prob, w.prob) for w in remaining[:5])
        items.extend(Item(t, n, 15, f(p + cost), p, p) for t, p in secondary)
        items.extend(e for e in english if e.end == n)
        items.extend(self._odd_annotations(keys))
        if not items:
            return [], 0
        if layout is None:
            items.sort(key=lambda x: x.prior - (1.4 if x.source == 15 else 0.), reverse=True)
        else:
            items = layout.initial(items, rows)
        if any(x.source == 1 for x in items[:3]):
            english_head = english_head | {n}

        def loose(x):
            return x.path is None and x.source != 1

        if n == 1:
            # Single letters: keep the linked prediction head ahead of
            # independent words, then interleave the tails by their priors.
            head = [x for x in items if not loose(x)][:self.ltr.post.head_size]
            items = head + [x for x in items if x not in head]
        size = self.ltr.post.head_size
        scores = self._odd_full_scores(keys, rows, neural, items, word_count, english_head)
        top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:size]
        active = [x.neural for x in items[:size] if x.neural]
        if len(active) > 2:
            for i in top:
                if items[i].neural == max(active):
                    scores[i] += self.ltr.post.best25_bonus
            top.sort(key=scores.__getitem__, reverse=True)
        head = [items[i] for i in top]
        tail = [x for i, x in enumerate(items) if i not in top]
        ordered = head + tail
        pool = self._odd_pool(keys, ordered) if layout is None else layout.restore(ordered)
        result = [x.text for x in pool]
        size = len(items)
        if n == 1:
            # The sampled low-prior PCC Word slots drain after this first
            # pool, before resuming the ForWin cursor. No fixed rank/letter.
            annotations = [text for text in self.pcc_initial[keys] if text not in linked]
            result.extend(annotations)
            size += len(annotations)
        result.extend(x.text for x in remaining[5:])
        return result, size

    def _rank_words(self, keys, rows, neural, words, secondary, english, english_head, *, emit=None):
        n = len(keys)
        items = self._sentence_items(keys, rows, neural)
        if n > 10:
            # No attempt to reconstruct a second long sentence here.
            head = full_words([x.text for x in items], [x.prior for x in items], secondary, ())
            return head, len(items) + len(secondary)
        if n >= 6 and not secondary and len(items) <= 1:
            return [x.text for x in items], len(items)
        # A full SLWD word enters independently, not as an extra bigram step.
        if n >= 4:
            items.extend(Item(w, n, 15, p - 1.4, p, p) for w, p in secondary)
        items.extend(e for e in english if e.end == n)
        items.sort(key=lambda x: x.prior, reverse=True)
        if not items:
            return [], 0
        among = any(x.source == 0 for x in items)
        scores = relative_scores(self.ltr, items, n, among=among, english_head=english_head, path_fields=True)
        order = sorted(range(len(items)), key=scores.__getitem__, reverse=True)
        if sum(bool(x.neural) for x in items) > 2:
            peak = max(x.neural for x in items if x.neural)
            for i in order[:self.ltr.post.head_size]:
                if items[i].neural == peak:
                    scores[i] += self.ltr.post.best25_bonus
            order.sort(key=scores.__getitem__, reverse=True)
        if n == 2:
            # At full coverage the singles are not a separate prefix batch.
            # Two promotions and the English floor are still approximations.
            head = [items[i].text for i in order[:2]]
            tail = [x.text for x in words if x.text not in head]
            for e in items:
                if e.source == 1 and e.text not in head:
                    place = sum(x.prior > e.prior for x in items)
                    tail.insert(2 if place < 4 else place - len(head), e.text)
            return head + tail, len(items)
        # Head promotions and the K39 restore are separate. A multi-word
        # sentence has no K39 and cannot be sorted as a dictionary entry.
        top = [items[i] for i in order[:self.ltr.post.head_size]]
        restore = all(x.source in (0, 15) for x in top)
        head = [] if restore else [top[0].text]
        if n == 4 and rows and rows[0].beam.depth > 1:
            head = [rows[0].text]
        freq = word_frequencies(words, secondary)
        if n >= 6 and not among:
            # Restore the word subsequence without displacing sentences.
            words_by_prob = iter(sorted(freq, key=freq.get, reverse=True))
            head = [next(words_by_prob, x.text) if x.source == 15 else x.text
                    for x in (items[i] for i in order)]
        else:
            head.extend(x.text for x in top if x.source in (65535, 1))
        emitted = (emit or self._emit_full)(keys, rows, neural, head, freq, words, secondary, english)

        return emitted, len(items)

    def _odd_annotations(self, keys):
        if len(keys) != 3:
            return
        cost = self.params.weights[1]
        for _, text, prob in pcc_three_rows(self.annotations, keys, self.prefix_words.symbols,
                                           self.initials, self.trie.names):
            yield Item(text, 3, 29, f(f(prob + cost) - 1.5), prob, prob)

    def _sentence_items(self, keys, rows, neural):
        # Short, complete Mandarin pairs only. The alternate continuation
        # for mixed dictionary spellings is not modeled by terminal_handoff.
        if len(keys) == 4 and rows and self._four_pairs(keys):
            items = self._handoff_items(keys, rows, neural)
            # A possible mixed prefix need not prevent the stage-1 veto
            # when the full-span group itself contains a ForWin link.
            if (any(x.source == 0 for x in items) and not self.english.marked_group(keys)
                    and not self._four_annotations(keys)):
                return self._stage1_items(items, rows[0])
            return items
        if len(keys) in (6, 8, 10) and _english_leader(rows):
            return _mark_english(self._handoff_items(keys, rows, neural))
        if len(keys) not in (6, 8, 10) or any(
                link.entry.dict_id != 0 or not link.span.spelling.islower()
                for path in rows for link in path.trace):
            return self._handoff_items(keys, rows, neural)
        calls, _ = terminal_handoff(rows, self.terminal_limits)
        return sentence_paths(rows, len(keys), neural, multihop_slots=set(calls))

    def _odd_paths(self, keys, rows, neural):
        n = len(keys)
        if (n == 3 and self._short_terminal(keys, n)
                and not any(len(e.text) <= n + 1 for e in self.english.marked_group(keys))):
            first, second, count = terminal_batches(rows, self.terminal_limits)
            calls = first + second
            paths = sentence_paths(rows, n, neural, multihop_slots=set(calls))
            return positive_links(paths, rows, calls), count
        if n == 5 and _literal_leader(rows):
            return sentence_paths(rows, n, neural, multihop_slots=set()), 0
        if n in (7, 9) and _english_leader(rows):
            return _mark_english(sentence_paths(rows, n, neural)), None
        if n == 7 and all(link.entry.dict_id == 0 and link.span.spelling.islower()
                          for path in rows for link in path.trace):
            # Reserve/short-marked continuations are not interchangeable
            # with ordinary terminal calls. Keep their old path projection.
            feeds = terminal_batches(rows, self.terminal_limits, require_emit=True)
            if feeds is not None:
                first, second, count = feeds
                return sentence_paths(rows, n, neural, multihop_slots=set(first + second)), count
        if n == 5:
            calls, count = terminal_handoff(rows, self.terminal_limits)
            paths = sentence_paths(rows, n, neural, multihop_slots=set(calls))
            return (_mark_english(paths) if _english_leader(rows) else paths), count
        return sentence_paths(rows, len(keys), neural), None

    def _odd_full_scores(self, keys, rows, neural, items, count, english_head):
        n = len(keys)
        if n == 3 and any(x.source == 1 for x in items) and 3 not in english_head:
            linked = any(x.path is not None and x.source == 0 for x in items)

            def open_word(item):
                candidate = item.candidate(self.ltr, n, linked, english_head, path_fields=True)
                if item.source == 1:
                    return replace(candidate, features=candidate.features | {'35': 3})
                return candidate

            return relative_scores(self.ltr, items, n, project=open_word)
        if count is None or n not in (3, 5, 7, 9):
            return self._score_open(keys, items, english_head)
        if _english_leader(rows):
            return relative_scores(self.ltr, items, n, english_head=english_head, path_fields=True)
        literal = n == 5 and _literal_leader(rows)
        sparse = 0 not in neural and not literal

        def project(item):
            b = item.path.beam if item.path is not None else None
            marked = b is not None and sent_among_words(count, b.depth, b.field238)
            candidate = item.candidate(self.ltr, n, marked, english_head, path_fields=True)
            if literal and item.source == 1:
                # The root competes with an exact ForWin letter, not
                # another Mandarin initial. Its auxiliary map is live.
                return replace(candidate, features=candidate.features | {'3': 1, '27': 1, '28': 1})
            # The blank-context fallback has no path-shape payload. Do
            # not erase it from an unscored alternate when the best path
            # activates the rich auxiliary lane.
            if sparse and not item.neural and b is not None and b.depth > 1:
                return replace(candidate, features=candidate.features | dict.fromkeys(('3', '6', '27', '28'), 0.))
            return candidate

        return relative_scores(self.ltr, items, n, project=project)

    def _score_open(self, keys, items, english_head):
        linked = any(x.source == 0 and x.path is not None for x in items)
        return relative_scores(self.ltr, items, len(keys), among=linked,
                               english_head=english_head, path_fields=True)

    def _odd_pool(self, keys, ordered):
        return restore_words(ordered, lambda x: x.path is None and x.source != 1)
