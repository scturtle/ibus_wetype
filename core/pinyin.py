"""Full pinyin: merge phrase and character candidates, then resume shorter readings."""

import math
from dataclasses import dataclass, replace
from itertools import islice

from .beamheap import sort_scored
from .decoder import DICTIONARIES, BaseDecoder
from .handoff import stage1_multihop_veto, terminal_batches
from .items import Item, display_choices, insert_slots
from .jianpin import Associations
from .ltr import _f32 as f
from .mixrank import (
    Candidate,
    PccPriorityRow,
    WritebackInput,
    pcc_first_priority,
    pcc_full_order,
    predict_batch,
    v3_filter_adjust,
    writeback,
)
from .pinyin_session import PinyinBoost, PinyinSession, completions, path_class
from .shortpool import restores_group
from .words import ForWinMerge, WordEdge

# These readings participate in prediction but resume through the single-character stream.
EXCEPTION_SPELLINGS = frozenset(('lo', 'fo', 'yo', 'chua'))


def prefix_hints(keys, arcs, starts, initials):
    """Derive prefix hints from clean dictionary spans and viable suffixes.

    A complete single syllable suppresses the shorter prefix feed, NOT
    alternative segmentations covering the same input (xian, xi+an).
    """
    n = len(arcs)
    if any(x.stop == n and x.operation == 'exact' for x in arcs[0]):
        return []
    # A clean multi-symbol cursor may end in a literal letter (jing,C).
    # Only the last clean boundary can use a bare initial as its exit;
    # an earlier one needs a real syllable starting there.
    outgoing = {x.start for group in arcs for x in group if x.operation == 'exact'}
    clean = {end for end, c in starts if c.remaining == 61}
    longest = max(clean, default=0)
    return sorted(end for end in clean if end < n and (
        end in outgoing or (end == longest and keys[end] in initials)))


@dataclass(frozen=True)
class Scanned(Item):
    """A link visited by NNLM; its actual score may still be absent."""

    protected: bool = False


def path_item(path, end, neural=None):
    cls = Scanned if neural is not None else Item
    b = path.beam
    if b.depth > 1:
        return cls(path.text, end, 65535, b.search_score, 0., b.field1d8, path, neural or 0.)
    if path.trace[0].entry.dict_id == 1:
        return cls(path.text, end, 1, b.search_score, b.field1dc, b.field1d8, path, neural or 0.)
    lm = b.field1dc if b.flag208 else b.field1d8
    return cls(path.text, end, 0, f(b.search_score + b.field20c), b.field1dc, lm, path, neural or 0.)


def completion_class(item):
    return path_class(item.path, item.end) if item.path else 0


def completion_features(row, item):
    parts = list(completions(item.path))
    row['c'] = len(parts)
    for start, typed in parts:
        remaining = item.end - start - len(typed)
        for name in (f'P_c_{start}', f'R_c_{remaining}', f'c_{typed}_'):
            if name in row:
                row[name] += 1
    # Two keys inside ONE tag-3 record (z + ho) are not two initials.
    size = len(item.text)
    if row['36'] == 2 and size > 1:
        if (size == len(parts) or size == 2) and all(len(t) == 1 or t in ('sh', 'zh', 'ch') for _, t in parts):
            row['C_fjp_comp'] = len(parts)
        name = 'baseDict_fjp' if item.source == 0 else 'lm_fjp'
        if item.source == 0 or item.path.state.flag252:
            row[name] = min(1., (size - 2) / 2)


def project(item, model, total, leader, among, *, competing=False):
    """Project the ordinary T26 records, without the odd-key ZRM features."""
    row = dict.fromkeys(model.columns, 0.)
    row.update({'2': item.lm, '8': int(item.path is not None or item.source == 1),
                '11': item.source, '12': item.end, '13': total, '14': item.lm,
                '35': leader, '36': completion_class(item), '39': item.prob})
    if isinstance(item, Initial):
        row['17'] = row['c'] = row['P_c_0'] = 1.
        name = f'c_{item.typed}_'
        if name in row:
            row[name] = 1.
    if item.path:
        b = item.path.beam
        row['7'] = b.field22c
        row['17'] = b.field234
        if b.field234 and item.source == 1:
            row['c'] = b.field234
            for name in (f'P_c_{item.end}', 'R_c_0'):
                if name in row:
                    row[name] = 1.
        elif b.field234:
            completion_features(row, item)
        elif item.end == total and item.source == 0 and competing:
            row['baseDict_exact'] = 1.
        row['14'] = f(b.field1d4 + b.field210) if b.depth > 1 else f(item.lm + b.field1e0)
        if b.depth > 1:
            row['sent_among_words'] = int(among)
        if isinstance(item, Scanned):
            row.update({'3': b.field268, '6': int(b.depth > 1), '25': item.neural,
                        '27': int(item.path.state.flag252), '28': b.depth})
    return Candidate(item.text, item.source, item.prior, row)


@dataclass(frozen=True)
class Initial(Item):
    typed: str = ''


class PinyinDecoder(BaseDecoder):
    """Ordinary T26 including initials, mixed readings and English."""

    dictionaries = (*BaseDecoder.dictionaries, 10)
    session_type = PinyinSession
    boost_type = PinyinBoost

    def _configure(self, root, prism, entries):
        self.prism = prism
        self.spelling = {name: name for name in prism.names}
        self.associations = Associations((root / DICTIONARIES[10]).read_bytes(), self.hp)
        self.annotations, self.components = {}, {}
        for text, code, freq, reading, _ in entries:
            keys = code.replace(' ', '')
            if reading:
                self.components.setdefault(keys, []).append((freq, text, code))
            elif freq:
                prob = f(math.log10(freq / self.main.total))
                item = Item(text, len(keys), 29, f(prob - 1.5), prob, prob)
                self.annotations.setdefault(keys, []).append((item, code))
        self.english_limit = max(map(len, self.english._marked_words[0]))
        self.initials = frozenset(x[0] for x in self.trie.names if x.islower())

    def _secondary(self, session):
        keys = session.keys
        # Merge all full-span readings before the stable pool sort. The
        # deeper cursor precedes its shorter homophone at equal frequency.
        rows = [(text, weight) for text, code, weight in self.slwd.matches(keys, self.spelling)
                if len(text) > 1 and len(code.replace(' ', '')) == len(keys) and session.accepts(code)]
        for text, weight in sorted(rows, key=lambda row: (-row[1], -len(row[0]))):
            prob = self.slwd.entry_prob(weight)
            yield Item(text, len(keys), 15, prob - 1.4, prob, prob)

    def _seeds(self, keys, hints, starts, arcs):
        """Separate the single-symbol seeds from full-span dictionary lookups."""
        singles, multi = [], []
        n = len(keys)
        for end, cursor in starts:
            if cursor.remaining != 61 or end not in hints and end != n:
                continue
            edge = WordEdge(0, end, cursor.spelling(self.trie.names))
            if len(cursor.symbols) == 1:
                singles.append(edge)
            elif end == n:
                multi.append(edge)
        if not singles:
            # Without a hinted syllable restart all complete readings
            # together, including the shorter splits inside that syllable.
            singles = [WordEdge(0, x.stop, self.trie.names[x.symbol])
                       for x in arcs[0] if x.operation == 'exact']
        if not singles:
            # All open onsets seed the heap. Reversed spelling dedup keeps
            # the longest edge (e.g. dou at do, not d, inside don).
            singles = [WordEdge(0, x.stop, self.trie.names[x.symbol])
                       for x in arcs[0] if x.operation == 'completion']
        return singles, multi

    def _supplements(self, edges, seen, keys):
        for x in ForWinMerge(self.main, edges):
            if x.text in seen:
                continue
            end = x.edge.end
            if ',' not in x.edge.spelling and len(x.edge.spelling) > end:
                prior = f(x.prob + self.params.weights[1])
                yield Initial(x.text, end, 0, prior, x.prob, x.prob, typed=keys[:end])
            else:
                yield Item(x.text, end, 0, x.prob, x.prob, x.prob)

    def _continuation(self, arcs, hints):
        """Restart hinted cursors before fallback splits, not in global length order.

        A spelling already covered by the terminal completion batch must
        not return via a shorter initial. Weak prefixes wait for state 18.
        """
        n = len(arcs)
        exact = {x.stop for x in arcs[0] if x.operation == 'exact'}
        groups = {}
        seen = set()
        for x in sorted(arcs[0], key=lambda edge: -edge.stop):
            if x.operation == 'letter' and n != 1:
                continue
            if x.symbol in seen:
                continue
            seen.add(x.symbol)
            partial = x.operation == 'completion'
            if partial and n > 1 and (x.stop == n or exact) and x.stop not in exact:
                continue
            fallback = partial or (x.stop != n and x.stop not in hints)
            groups.setdefault((fallback, -x.stop), []).append(WordEdge(0, x.stop, self.trie.names[x.symbol]))
        deferred = []
        for key in sorted(groups):
            for x in ForWinMerge(self.main, groups[key]):
                if x.edge.end < n and x.prob < -7.5:
                    deferred.append((x.text, x.edge.end))
                else:
                    yield x.text, x.edge.end
        yield from deferred

    def _prefix_paths(self, session, hints):
        """Step 1: the prefix floor is fixed, unlike the terminal gate.
        A single-link path belongs to the second pass. Do not deduplicate
        a qualifying multi-link homograph against it before prediction.
        """
        floor, budget = self.terminal_limits.prefix_floor, self.terminal_limits.budget
        # Only hinted columns enter the scan. Slot zero supplies its
        # reference and is not a stage-1 alternate.
        for end in reversed(hints):
            for i, path in enumerate(session.columns[end][1:], 1):
                b = path.beam
                base = b.field1e4 if b.flag1ec else b.field1d4
                if f(f(base + b.field210) + b.field26c) < floor:
                    break
                if b.depth == 1 or not b.flag228 or b.flag1f8 or b.field268 > budget:
                    continue
                if not stage1_multihop_veto(b.depth, b.field268, path.state.flag1fa):
                    yield path_item(path, end, session.neural[end].get(i))

    def _feeds(self, session, hints, starts, arcs):
        n = len(session.keys)
        rows = session.columns[n]
        first, second, count = terminal_batches(rows, self.terminal_limits)
        paths = [path_item(p, n, session.neural[n].get(i)) for i, p in enumerate(rows)]
        # Project competition on both physical feeds, before the route
        # veto or duplicate collapse. A repeated exact path still takes
        # space; an English link can compete without reaching the batch.
        linked = sorted((paths[i] for i in first + second), key=lambda x: -x.prior)
        # A consensus in the original column can break in the two
        # feeds. English links use the wider lookahead.
        kinds = {completion_class(x) for x in linked[:3]}
        competing = (0 in kinds and len(kinds) > 1) or any(
            x.source == 1 for x in linked[:self.ltr.batch_limit])

        # Tag 4 links reach handoff but do not append. An exact spelling
        # can still return through the independent dictionary pass (K8=0).
        def admitted(i):
            x = paths[i]
            if x.source == 0:
                return 4 not in x.path.trace[0].entry.tags
            if x.source == 1 and x.path.trace[0].span.alignment is None:
                return x.path.beam.field234 <= rows[0].beam.field234 + 1
            return True

        full = [paths[i] for i in first if admitted(i)]
        second = [i for i in second if admitted(i)]
        prefix, words = list(self._prefix_paths(session, hints)), []
        single_edges, multi_edges = self._seeds(session.keys, hints, starts, arcs)
        # A real single-syllable prefix (bi in bia) already supplies Word;
        # its competing completion remains eligible in Sentence. An open
        # onset without a clean reading supplies both batches instead.
        clean = {x.stop for x in arcs[0] if x.operation == 'exact'}
        # When a dictionary boundary still has open readings (yo, lo),
        # those readings own Word; exact ones resume on continuation.
        partial = {x.stop for x in arcs[0] if x.operation == 'completion'}
        mixed = n > 1 and n in partial and bool(clean & partial)
        open_word = not clean or mixed
        for i in second:
            x = paths[i]
            if x.source == 0 and len(x.text) == 1:
                if open_word or not x.path.beam.field234:
                    words.append(x)
            else:
                full.append(x)
        for end in reversed(hints):
            for i, path in enumerate(session.columns[end]):
                b = path.beam
                if b.depth != 1 or b.field234 or b.flag1f8:
                    continue
                item = path_item(path, end, session.neural[end].get(i))
                if item.source == 0 and not b.flag208:
                    # Restore the word prior, not the promotion increment.
                    item = replace(item, prior=f(item.prob + b.field210))
                if item.source == 0 and len(item.text) == 1:
                    words.append(item)
                else:
                    prefix.append(item)
        if mixed:
            words = [x for x in words if x.path.beam.field234]
            single_edges = []
        seen = {x.text for x in full + prefix + words}
        words.extend(islice(self._supplements(single_edges, seen, session.keys), 5))
        full.extend(self._secondary(session))
        full.extend(islice(self._supplements(multi_edges, seen, session.keys), 5))
        for item, code in self.annotations.get(session.keys, ()):
            if session.accepts(code):
                (words if len(item.text) == 1 else full).append(item)
        # Conversely, duplicate slots can displace a competitor that
        # was present at K35. Require an actual admitted completion.
        if session.leaders[n] in (11, 65535):
            competing |= any(x.path and x.path.beam.field234 for x in full)
        return full, prefix, words, count, competing

    def _rank(self, items, bias, n, leaders, count, competing, *, word_keys=None):
        """Keep physical duplicates until drain. A skipped adjacent duplicate
        gets no writeback; a repeat after the batch limit still gets -50.
        Both consume a slot in the producer even if the UI drops their text.
        """
        # Linked paths add the double length bias; independent Word
        # supplements use its rounded copy. A one-ulp difference can
        # survive in the initial order when later K39 scores tie.
        def initial(x, prior):
            length = bias[x.end]
            return f((length if x.path else f(length)) + prior)

        pool = sorted(items, key=lambda x: -initial(x, x.prior))
        batch = [project(x, self.ltr, n, leaders[x.end] if x.path else 0,
                         count >= 3 and x.end == n, competing=competing) for x in pool]
        pred = predict_batch(self.ltr, batch, context_length=0)
        # These Word spellings are scored by the trees,
        # but receive no writeback. They resume on the continuation pass.
        def skip(x):
            if not word_keys or x.source or isinstance(x, Initial):
                return False
            spelling = x.path.trace[0].span.spelling if x.path else word_keys[:x.end]
            return spelling in EXCEPTION_SPELLINGS

        sides = [WritebackInput(x.source, 0., bias[x.end], 0., True, skip_word=skip(x)) for x in pool]
        writes = writeback(self.ltr, sides, pred)
        post = self.ltr.post
        order = sorted(range(len(pool)), key=lambda i: -writes[i].field18c if i in writes else 0.)
        head = [i for i in order if i in writes][:post.head_size]
        top = [pool[i] for i in head]
        restore = (n > 1 and restores_group(top) and all(len(x.text.encode()) > 3 and
                   not completion_class(x) and not isinstance(x, Initial) for x in top))
        neural = [pool[i].neural for i in list(writes)[:post.head_size] if pool[i].neural]
        peak = max(neural) if len(neural) > 2 else None
        ranked = []
        for i in order:
            x = pool[i]
            if i not in writes:
                ranked.append(None)
                continue
            if i in head and not restore and not (isinstance(x, Initial) and x.end < n):
                value = writes[i].field18c
                if x.neural == peak:
                    value = f(value + post.best25_bonus)
                if x.end < n and x.neural == peak:
                    x = replace(x, protected=True)
            else:
                prior = x.prior
                if restore and x.source != 65535:
                    prior = x.prob + (x.path.beam.field1e0 if x.path and x.source == 0 else 0.)
                value = f(initial(x, prior) - post.tail_penalty)
            ranked.append((value, x, restore))
        return ranked

    @staticmethod
    def _visible(ordered):
        """Project the English display gate on already admitted physical rows.

        Aligned completions survive independently. The unaligned stream
        hides its first offer and can only resume short completions.
        The two visible ID-1 slots are shared by full and prefix links.
        """
        hidden = False
        english = 0
        for _, x, restored in ordered:
            if x.source == 1:
                if english >= 2:
                    continue
                missing = x.path.beam.field234
                if (missing and x.path.trace[0].span.alignment is None
                        and (not hidden or restored or missing > 2)):
                    hidden = True
                    continue
                english += 1
            yield x

    def _exact_pop(self, ordered, n):
        """Prioritize a complete reading over a near-tied completion.

        The first complete reading within the model's margin gets a
        priority pop, not a change to the writeback score or beam order.
        """
        if not ordered:
            return None
        ref, first, _ = ordered[0]
        if not (first.end == n and first.path and first.source != 1 and first.path.beam.field234):
            return None
        post = self.ltr.post
        for score, x, _ in ordered[1:2 * post.head_size]:
            if x.end != n or x.source == 1 or isinstance(x, Initial):
                continue
            if x.path and not x.path.beam.flag228:
                continue
            # Single-key exact readings have a separate priority gate.
            if n == 1 or 0. < f(ref - score) < post.exact_margin:
                return x
        return None

    def _priority(self, keys, items):
        """Project priority pops after producer admission, not into model scores."""
        n = len(keys)
        if any(x.source == 29 for x in items):
            stop = next((i for i, x in enumerate(items) if x.end != n), len(items))
            # Test priority before homographs. A PCC row that is only
            # brought to the front by the homograph pass cannot arm it.
            winner = None
            if items[0].source == 29:
                rows = [PccPriorityRow(i, n, x.end, x.source, 16 if x.source == 29 else 0,
                                       6 if x.path else 2) for i, x in enumerate(items)]
                winner = pcc_first_priority(rows)
            order = pcc_full_order([(x.text, x.source) for x in items[:stop]])
            if winner in order:
                order.insert(0, order.pop(order.index(winner)))
            items = [items[i] for i in order] + items[stop:]
        # An exact ID 1 with coverage mark kind 0 can precede other
        # prefixes, never a full-coverage competitor of a longer input.
        # Preserve both the producer gate and the order within each lane.
        priority = set()
        for x in items:
            if x.source != 1 or x.path.beam.field234 or x.path.trace[0].span.alignment is None:
                continue
            for entry in self.english.exact(keys[:x.end]):
                if entry.text == x.text and any(k == x.end and kind == 0 for k, kind, _ in entry.marks):
                    priority.add((x.end, x.text))
        if priority:
            items.sort(key=lambda x: (x.end != n, (x.end, x.text) not in priority))
        return items

    def _results(self, session, arcs, starts, limit):
        keys = session.keys
        n = len(keys)
        hints = prefix_hints(keys, arcs, starts, self.initials)
        full, prefix, words, count, competing = self._feeds(session, hints, starts, arcs)
        leaders = session.leaders
        bias = {x.end: self.length.bias(x.end, n) for x in full + prefix + words}
        singles = any(x.end == n and x.path for x in words)
        sentence = self._rank(full + prefix, bias, n, leaders, count, competing)
        word = self._rank(words, bias, n, leaders, 0, competing, word_keys=keys)
        # Only weak, nonterminal paths in the late Sentence slots are
        # blocked. Word has a separate iterator.
        active = []
        for i, pair in enumerate(sentence):
            if pair is not None:
                _, x, _ = pair
                if x.end == n or i < 10 or x.source == 0 and x.lm > -6.:
                    active.append(pair)
        active.extend(pair for pair in word if pair is not None)
        sort_scored(active)
        combined = active
        # After the first sort only eligible Chinese slots are scattered.
        # English and incomplete paths retain positions, not identities.
        keep = 2 if singles else 0
        if keep and len(combined) > 1 and combined[0][1].text == combined[1][1].text:
            keep = next((i+1 for i, (_, x, _) in enumerate(combined)
                         if x.text != combined[0][1].text), len(combined))
        eligible = [i for i, (_, x, restored) in enumerate(combined)
                    if not restored and i >= keep and x.source in (0, 15)
                    # A promoted link keeps its physical position even
                    # outside the prediction head, across both groups.
                    and not (x.path and x.path.beam.flag220)
                    and not (isinstance(x, Scanned) and x.protected)
                    and not completion_class(x) and not isinstance(x, Initial) and n > 1]

        def recovered(i):
            score, x, _ = combined[i]
            return v3_filter_adjust(score, 0., f(bias[x.end]), k39=x.prob, special=False)[0]

        # The restore pass sorts the movable positions, not the entire
        # pool. Its MSVC partition is unstable above 32 physical slots.
        moves = [(recovered(i), i) for i in eligible]
        sort_scored(moves)
        ordered = combined.copy()
        for i, (_, j) in zip(eligible, moves, strict=True):
            ordered[i] = combined[j]
        # CKVD slots address the deduplicated full-span group.
        visible = {}
        exact = self._exact_pop(ordered, n)
        if exact:
            visible[exact.text] = n
        items = list(self._visible(ordered))
        for x in self._priority(keys, items):
            visible.setdefault(x.text, x.end)
        slots = [(slot, text) for text, code, slot in self.ckvd.lookup(keys) if session.accepts(code)]
        if slots:
            whole = [text for text, end in visible.items() if end == n]
            full_span = dict.fromkeys(insert_slots(whole, slots), n)
            visible = full_span | {text: end for text, end in visible.items() if text not in full_span}
        if len(visible) < limit:
            for text, end in self._continuation(arcs, hints):
                visible.setdefault(text, end)
                if len(visible) == limit:
                    break
        # Component readings are display hints, not scored ID 29 annotations.
        group = sorted(self.components.get(keys, ()), key=lambda pair: -pair[0])
        components = [text for _, text, code in group if session.accepts(code)]
        return display_choices(visible, keys, limit, components, self.ltr.post.head_size)
