"""Four-key handoff, PCC competition and group restoration."""

from dataclasses import replace

from .beamcut import Column
from .edges import english_edges, letter_column
from .graph import PairGraph
from .handoff import stage1_multihop_veto, terminal_batches, terminal_handoff
from .items import sentence_paths, word_frequencies
from .ltr import _f32 as f
from .mixrank import PccPriorityRow, pcc_first_priority
from .session import Session
from .shortpool import EvenFeed, mixed_four, mixed_head, pcc_four_pool, positive_links, restore_mixed_four
from .words import ForWinMerge, WordEdge, keyed_edges, pcc_four_rows, word_pass


class FourKeys:
    def _handoff_seen(self, rows, neural, english):
        paths = sentence_paths(rows, 4, neural)
        return {item.text for item in (*paths, *english)}

    def _four_pairs(self, keys):
        return len(keys) == 4 and all(keys[i:i+2] in self.prefix_words.symbols for i in (0, 2))

    def _emit_full(self, keys, rows, neural, head, freq, words, secondary, english, *, seen=None):
        if not self._four_pairs(keys):
            return list(dict.fromkeys(head + sorted(freq, key=freq.get, reverse=True)))

        graph = PairGraph(self)
        for key in keys:
            graph.append(key)
        first, seeds = keyed_edges(self, graph)
        if seen is None:
            seen = self._handoff_seen(rows, neural, english)
        # The ordinary/SLWD rows are separate streams. SLWD does not consume
        # the five unseen ForWin calls, and these calls do not write `seen`.
        supplement = [h for h, _, _, feed in word_pass(ForWinMerge(self.main, seeds), seen, 5) if feed]
        admitted = seen | {h.text for h in supplement}
        kept = [e for e in words if e.text in admitted]
        present = {e.text for e in kept}
        kept.extend(h for h in supplement if h.text not in present)
        ordinary = word_frequencies(kept, secondary)
        annotations = {}
        # The existing multihop sentence head and its scatter against PCC
        # are outside this projection. Do not treat an annotation as a new
        # scored Beam edge or inject it into the original LTR batch.
        ordinary_path = lambda p: p.beam.depth == 1 and p.trace[0].entry.dict_id == 0
        if rows and ordinary_path(rows[0]):
            for seed in seeds:
                for text, prob in self.annotations.get(seed.spelling, ()):
                    if text not in admitted:
                        annotations[text] = prob
        scores = {h.text: h.prob for h in kept} | annotations
        for text, prob in secondary:
            scores[text] = max(scores.get(text, prob), prob)
        displayed = list(dict.fromkeys(head + sorted(scores, key=scores.get, reverse=True)))
        if first and displayed and displayed[0] in annotations and displayed[0] not in ordinary:
            main = list(dict.fromkeys(head + sorted(ordinary, key=ordinary.get, reverse=True)))
            ordinary_paths = {p.text for p in rows if ordinary_path(p)}
            if main and main[0] in ordinary_paths:
                # Project the full group and the boundary to shorter Words.
                # Unresolved candidates between them don't qualify for this
                # narrow priority projection. Do not change residual order.
                used = len(keys)
                projection = []
                for i, text in enumerate(displayed):
                    if text in annotations and text not in ordinary:
                        projection.append(PccPriorityRow(i, used, used, 29, 16, 2))
                    elif text == main[0]:
                        projection.append(PccPriorityRow(i, used, used, 0, 0, 6))
                projection.append(PccPriorityRow(len(displayed), used, first[0].end, 0, 0, 4))
                eligible = pcc_first_priority(projection)
                if eligible is not None:
                    displayed.insert(0, displayed.pop(eligible))
        return displayed

    def _four_scratch(self, keys, model):
        scratch = Session(self, model)
        for key in keys[:3]:
            scratch.advance(key)
        saved, terminal, blocked = scratch.live.append(keys[3])
        scratch.graph.append(keys[3])
        scratch.columns.append([])
        scratch.history.append(Column(0, True))
        scratch._dual_column(3, saved, blocked, settle=True)
        return scratch, terminal, blocked

    def _handoff(self, keys, model, rows, neural, words, secondary, english, english_head):
        if not self._four_pairs(keys) or self.english.marked_group(keys):
            return self._default_rank(keys, model, rows, neural, words, secondary, english, english_head)
        column = self._handoff_column(keys, model)
        seen = self._handoff_seen(column, {}, english)
        words = self._handoff_words(column, words)

        def emit(*args):
            return self._emit_full(*args, seen=seen)

        ranked = self._handoff_mixed(keys, column, rows, neural, words, secondary, english,
                                     english_head, emit)
        if ranked is None:
            ranked = self._rank_words(keys, rows, neural, words, secondary, english, english_head, emit=emit)
        head, count = ranked
        return head, count, self._sentence_slots(keys, model, column, secondary, english)

    def _ordinary_handoff(self, keys):
        if not self._four_pairs(keys) or self.english.marked_group(keys):
            return False
        names, symbols = self.trie.names, self.prefix_words.symbols
        return (next(pcc_four_rows(self.annotations, keys, symbols, names), None) is None
                and not any(self.main.cursor(f'{names[p]},{keys[2].upper()}') is not None for p in symbols[keys[:2]]))

    def _handoff_items(self, keys, rows, neural):
        items = sentence_paths(rows, len(keys), neural)
        if not rows or not self._ordinary_handoff(keys):
            return items
        return self._stage1_items(items, rows[0])

    @staticmethod
    def _stage1_items(items, best):
        return [x for x in items if x.path is best or not stage1_multihop_veto(
            x.path.beam.depth, x.path.beam.field268, x.path.state.flag1fa)]

    def _handoff_column(self, keys, model, *, extra_edges=()):
        scratch, terminal, blocked = self._four_scratch(keys, model)
        # When the last three letters match, a literal parent at offset
        # one can displace a Chinese path *before* the five unseen calls.
        if self.english.marked_group(keys[1:]):
            scratch.columns[1], scratch.history[1] = letter_column(self, keys[0], scratch.columns[0][0])
        scratch._dual_column(4, terminal, blocked, extra_edges=extra_edges)
        return scratch.columns[4]

    def _linked_four(self, keys, model, previous, words, secondary, english, english_head):
        """Rescore the word-led handoff when a sentence or English root competes.

        A path present in the open column need not survive the two actual
        constructor feeds. In particular a rejected alternate must not take
        a batch position from the next word.
        """
        edges = ((span, [entry]) for span, entry in english_edges(self.english, keys, 0, align=True))
        column = self._handoff_column(keys, model, extra_edges=edges)
        neural = {}
        rows = self.boost.rank(column, model, neural=neural)
        if not rows or rows[0].beam.depth != 1 or rows[0].trace[0].entry.dict_id != 0:
            return None
        first, second, among = terminal_batches(rows, self.terminal_limits)
        calls = first + second
        paths = sentence_paths(rows, 4, neural, multihop_slots=set(calls))
        links = positive_links(paths, rows, calls)
        group = [x for x in links if x.path.trace[-1].entry.dict_id == 0]
        mixed = any(x.source == 65535 for x in group)
        exact = [x for x in english if x.end == 4]
        if exact:
            # Project only one trailing root after two Chinese paths.
            # A competing short completion or a repeated leader needs its
            # own physical position before case folding and hiding.
            roots = {x.text: x.path for x in links
                     if x.path.beam.depth == 1 and x.path.trace[0].entry.dict_id == 1}
            if (mixed or len(exact) != 1 or exact[0].text not in roots
                    or any(p.trace[0].span.completion == 1 for p in roots.values())
                    or any(p.trace[-1].entry.dict_id != 0 for p in rows[:2])
                    or any(t == rows[0].text for t, _ in secondary)):
                return None
            group.append(replace(exact[0], path=roots[exact[0].text]))
        elif not mixed and not any(x.source == 65535 for x in previous):
            return None

        freq = word_frequencies(words, secondary)
        pool = self._emit_full(keys, rows, neural, [], freq, words, secondary, english,
                               seen={x.text for x in links})
        # A multi-link sentence sets seen for the independent cursor
        # but does not itself create the homographic single-link word.
        linked = {x.text for x in group if x.source == 0} | {t for t, _ in secondary}
        sentences = {x.text for x in group if x.source == 65535}
        pool = [t for t in pool if t not in sentences or t in linked]
        if any(t not in freq for t in pool):
            return None
        if any(p.trace[-1].entry.dict_id == 1 for p in rows[:3]):
            english_head = english_head | {4}
        args = self.ltr, 4, group, rows, neural, secondary, english_head, among
        # No observations from a speculative branch may leak into the
        # fallback. Unselected exact roots use the separate K39 route.
        items, order, top, peak = mixed_head(*args)
        if exact:
            if not any(x.source == 1 for x in top) or len(pool) < len(top) - 1:
                return None
            leader = top[0].text
            if leader in pool:
                pool.remove(leader)
                pool.insert(0, leader)
            rest = iter(pool)
            result = [x.text if x.source == 1 else next(rest) for x in top]
            result.extend(rest)
        else:
            result = restore_mixed_four(items, order, top, pool, freq, peak)

        return result, len(items), self._sentence_slots(keys, model, rows, secondary, english)

    def _unique_pairs(self, keys):
        return all(len(self.prefix_words.symbols.get(pair, ())) == 1 for pair in (keys[:2], keys[2:]))

    def _four_annotations(self, keys):
        return list(pcc_four_rows(self.annotations, keys, self.prefix_words.symbols, self.trie.names))

    def _completion_feed(self, keys, model, english, secondary, words, head, count):
        """Account for a called root completion even when hidden at display.

        Only the word-led, multiple-linked-word feed is projected here.
        A lone Chinese link can instead expose the completion itself.
        """
        edges = ((span, [entry]) for span, entry in english_edges(self.english, keys, 0, align=True))
        column = self._handoff_column(keys, model, extra_edges=edges)
        rows = self.boost.rank(column, model)
        calls, _ = terminal_handoff(rows, self.terminal_limits)
        if not calls or any(rows[i].beam.depth != 1 for i in calls):
            return None
        group = [rows[i] for i in dict.fromkeys(calls)]
        completions = [p for p in group if p.trace[0].entry.dict_id == 1]
        if (len(completions) != 1 or completions[0].trace[0].span.completion != 1
                or sum(p.trace[0].entry.dict_id == 0 for p in group) < 2):
            return None
        slots = self._sentence_slots(keys, model, column, secondary, english)
        # One more full-coverage position. An unaligned completion still
        # occupies that position but doesn't surface in this projection.
        completion = completions[0]
        prior = completion.beam.search_score
        ahead = sum(p.beam.search_score > prior for p in group)
        ahead += sum(f(prob - 1.4) > prior for _, prob in secondary)
        restored = ahead >= self.ltr.batch_limit
        if completion.trace[0].span.alignment is not None:
            if not restored:
                # An aligned, selected root competes by its own tree score.
                # Do not charge a hidden slot without projecting that row.
                return None
            # Outside the batch this row retains the path prior, unlike
            # the restored words and the exact two-letter English tail.
            scores = word_frequencies(words, secondary)
            if all(t in scores for t in head):
                scores[completion.text] = prior
                head = sorted([*head, completion.text], key=scores.__getitem__, reverse=True)
        return head, count + 1, EvenFeed(slots, restored)

    def _four_word_ties(self, head, rows, words, secondary):
        """Order tied single-link words before the display deduplication.

        The group restore stores bias + K39 at float32 precision. Do not
        borrow a link's position for an independent SLWD homograph.
        """
        bias = f(self.length.bias(4, 4))
        prob = word_frequencies(words, secondary)
        scores = [f(bias + prob[t]) if t in prob else None for t in head]
        if len(set(scores)) == len(scores):
            return head
        linked = {}
        for i, row in enumerate(rows):
            if row.beam.depth == 1 and row.beam.field1dc == prob.get(row.text):
                linked.setdefault(row.text, i)
        result = list(head)
        start = 0
        while start < len(head):
            stop = start + 1
            while stop < len(head) and scores[stop] == scores[start]:
                stop += 1
            tied = head[start:stop]
            if len(tied) > 1 and all(t in linked for t in tied):
                result[start:stop] = sorted(tied, key=linked.__getitem__)
            start = stop
        return result

    def _rank_four(self, keys, model, rows, neural, words, secondary, english, english_head):
        marked = self.english.marked_group(keys)
        annotations = self._four_annotations(keys)
        paths = self._sentence_items(keys, rows, neural)
        if not annotations and rows[0].beam.depth == 1:
            linked = self._linked_four(keys, model, paths, words, secondary, english, english_head)
            if linked is not None:
                return linked
        if annotations and not marked:
            linked = self._stage1_items(paths, rows[0])
            # Do not lose supplements or replace a mixed ForWin/Sentence
            # group with the simpler projection. A pure multihop group
            # can still acquire PCC without any ForWin cursor.
            main = {x.text for x in linked if x.source == 0}
            if main == {w.text for w in words} and not (main and any(x.source == 65535 for x in linked)):
                # A two-letter literal plus a pair is an independent
                # ForWin seed, even when selection discarded its Beam link.
                symbol, = self.prefix_words.symbols[keys[2:]]
                spelling = f'{keys[:2].upper()},{self.trie.names[symbol]}'
                stream = ForWinMerge(self.main, [WordEdge(0, 4, spelling)])
                supplement = [x for x, _, _, feed in word_pass(stream, {x.text for x in linked}, 5) if feed]
                head, count, restore = pcc_four_pool(self, linked, rows, neural, secondary, english_head,
                                                     annotations, supplement)
                column = self._handoff_column(keys, model)
                slots = self._sentence_slots(keys, model, column, secondary, english)
                if slots is not None:
                    slots += len(supplement)
                return head, count, EvenFeed(slots, restore)

        head, count, slots = self._handoff(keys, model, rows, neural, words, secondary, english,
                                               english_head)
        if (not annotations and any(len(e.text) == 5 for e in marked)
                and not self.english.exact(keys) and any(x.end == 2 for x in english)):
            feed = self._completion_feed(keys, model, english, secondary, words, head, count)
            if feed is not None:
                return feed
        if annotations or not paths or any(x.source != 0 for x in paths):
            return head, count, slots
        # No full-span rival to a clean ID 0/15 group. A long completion
        # with no alignment can reach step 2 without an appended row.
        if not marked or all(len(x.text) > 5 and x.alignment(4) is None for x in marked):
            head = self._four_word_ties(head, rows, words, secondary)
            return head, count, EvenFeed(slots, True)

        exact = [x for x in english if x.end == 4]
        if (not exact or count - len(exact) < self.ltr.post.head_size
                or any(x.text in head for x in exact)):
            return head, count, slots
        # A root English row outside the protected head can still survive
        # the group-wide K39 restore. Check its actual scratch-column
        # handoff, not just the resource hit. Leave session history alone.
        edges = ((span, [entry]) for span, entry in english_edges(self.english, keys, 0, align=True))
        column = self._handoff_column(keys, model, extra_edges=edges)
        ranked = self.boost.rank(column, model)
        calls, _ = terminal_handoff(ranked, self.terminal_limits)
        roots = {ranked[i].text for i in calls if ranked[i].beam.depth == 1
                 and ranked[i].trace[0].entry.dict_id == 1}
        if not all(x.text in roots for x in exact):
            return head, count, slots
        freq = word_frequencies(words, secondary)
        freq.update((x.text, x.prob) for x in exact)
        head = sorted(head + [x.text for x in exact], key=lambda t: -freq[t])
        slots = self._sentence_slots(keys, model, column, secondary, english)
        return head, count, EvenFeed(slots, True)

    def _handoff_mixed(self, keys, column, rows, neural, words, secondary, english, english_head, emit):
        if not self._ordinary_handoff(keys) or any(e.end == 4 for e in english):
            return None
        paths = self._sentence_items(keys, rows, neural)
        if not any(x.source == 65535 for x in paths):
            return None
        # A competing English last edge also sets K35 on linked rows.
        # Independent SLWD words have no such auxiliary map.
        if any(p.trace[-1].entry.dict_id == 1 for p in column[:3]):
            english_head = english_head | {4}
        _, count = terminal_handoff(rows, self.terminal_limits)
        return mixed_four(self, keys, paths, rows, neural, words, secondary, english,
                          english_head, count, emit)

    def _word_edges(self, keys):
        graph = PairGraph(self)
        for key in keys:
            graph.append(key)
        return keyed_edges(self, graph)

    def _handoff_words(self, column, words):
        # A single ForWin edge can consume two literal initials before a
        # syllable. PairGraph has no such seed, but the selected scratch
        # path is a real full-span word, not a short English prefix.
        mixed = []
        for path in column:
            if path.beam.depth != 1 or path.beam.flag1f8:
                continue
            link = path.trace[0]
            letters, _, final = link.span.spelling.partition(',')
            if link.entry.dict_id == 0 and len(letters) == 2 and letters.isupper() and final.islower():
                mixed.append(link.entry)
        return [*words, *mixed] if mixed else words

    def _sentence_slots(self, keys, model, column, secondary, english):
        # Two complete pairs. A mixed three-key prefix needs a different merge.
        if not any(e.end == 2 for e in english) or any(e.end == 3 for e in english):
            return None
        paths = self.boost.rank(column, model)
        calls, _ = terminal_handoff(paths, self.terminal_limits)
        if not calls or paths[calls[0]].beam.flag1f8:
            return None
        seen = {paths[i].text for i in calls}
        _, full = self._word_edges(keys)
        supplement = word_pass(ForWinMerge(self.main, full), seen, 5)
        annotations = pcc_four_rows(self.annotations, keys, self.prefix_words.symbols, self.trie.names)
        return (len(calls) + sum(feed for _, _, _, feed in supplement)
                + len(secondary) + sum(1 for _ in annotations))
