"""Three-key layout and independent word supplements."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

from .beamheap import sort_scored
from .handoff import terminal_batches
from .items import Item
from .ltr import _f32 as f
from .mixrank import pcc_full_order
from .words import ForWinMerge, admits_two_key_prefix, word_pass


def secondary_initial(search, keys):
    """SLWD per-spelling streams in trie encounter order, not a stable flat sort."""
    groups = defaultdict(list)
    endings = {search.trie.names[i] for i in search.initials[keys[-1]]}
    for text, code, weight in search.slwd.matches(keys, search.spelling, completions=endings):
        groups[code].append(Item(text, len(keys), 15, 0., search.slwd.entry_prob(weight)))
    return [(x.text, x.prob) for x in ForWinMerge.from_groups(groups, len(keys))]


def supplement_initial(search, rows, end, edges, words):
    """The initial seen map includes the first iterator's multi-link calls.

    A spelling cursor may yield the same text twice before the five unseen
    words run out. Preserve those slots; continuation deduplicates later.
    """
    first, second, _ = terminal_batches(rows, search.terminal_limits)
    seen = {rows[i].text for i in first + second}
    stream = ForWinMerge(search.main, edges)
    early = [x for x, _, _, feed in word_pass(stream, seen, 5) if feed]
    seen.update(x.text for x in early)
    return early + [x for x in words if x.text not in seen]


def _word_slot(item):
    if item.path is None:
        return item.source in (0, 15)
    # A ForWin literal followed by a syllable can scatter even when linked.
    links = item.path.trace
    return (len(links) == 1 and links[0].entry.dict_id == 0
            and any(c.isupper() for c in links[0].span.spelling))


@dataclass
class ThreeLayout:
    search: object
    raw: list
    completions: list
    short: list
    singles: list

    @classmethod
    def build(cls, search, keys, edges, rows, english):
        # Keep full-span competitors until after the physical sort. Do not
        # expose an English completion as a Chinese word or a visible root.
        completions = [Item(p.text, 3, 1, p.beam.search_score) for p in rows
                       if p.beam.depth == 1 and p.trace[0].entry.dict_id == 1 and len(p.text) == 4]
        prefix = admits_two_key_prefix(keys, edges)
        short = [x for x in english if x.end == 2] if prefix else []
        # The single-character feed shares the filter permutation with
        # the full words. An excluded prefix leaves just the supplement.
        count = 29 - len(short) if prefix else 5
        singles = list(islice(ForWinMerge(search.main, edges[0]), count))
        return cls(search, rows, completions, short, singles)

    def initial(self, items, rows):
        """Reassemble the two call sequences before the unstable initial sort."""
        first, second, _ = terminal_batches(rows, self.search.terminal_limits)
        linked = {id(x.path): x for x in items if x.path is not None}
        physical = [linked[id(rows[i])] for i in first if id(rows[i]) in linked]
        english = {x.text: x for x in items if x.source == 1}
        english.update((x.text, x) for x in self.completions)
        second_ids = {id(rows[i]) for i in second}
        # The saved column may still carry the unadjusted ID-1 score.
        # Merge the aligned roots into the second feed without changing
        # Chinese visitation order, the first feed or the next column.
        roots = [english.pop(p.text) for p in self.raw if p.beam.depth == 1
                 and p.trace[0].entry.dict_id == 1 and p.text in english]
        roots.sort(key=lambda x: x.prior)
        for p in self.raw:
            if id(p) in second_ids and id(p) in linked:
                while roots and roots[-1].prior > p.beam.search_score:
                    physical.append(roots.pop())
                physical.append(linked[id(p)])
        physical.extend(reversed(roots))
        called = {id(x.path) for x in physical}
        physical.extend(x for x in items if x.path is not None and id(x.path) not in called)
        physical.extend(english.values())
        physical.extend(self.short)
        for source in (15, 0, 29):
            physical.extend(x for x in items if x.path is None and x.source == source)

        def prior(x):
            return f(x.prior - (1.4 if x.source == 15 else 0.))

        bias = self.search.length.bias

        def initial_score(x):
            # The unlinked Word constructor adds the partial cost to
            # the length term before merging in the dictionary weight.
            if x.path is None and x.source == 0:
                return f(f(bias(3, 3) + self.search.params.weights[1]) + x.prob)
            return f(bias(x.end, 3) + prior(x))

        scored = [(initial_score(x), x) for x in physical]
        sort_scored(scored)
        wanted = {id(x) for x in items}
        result = []
        for _, x in scored:
            if id(x) in wanted and (not result or x.path is None or x.path is not result[-1].path):
                result.append(x)
        # Ambiguous yields and unmodeled repeats must not create extra
        # candidates merely to reproduce a sort permutation.
        return result if len(result) == len(items) else sorted(items, key=prior, reverse=True)

    def restore(self, ordered):
        slots = [i for i, x in enumerate(ordered) if _word_slot(x)]
        bias = self.search.length.bias
        # 0x180608310: one scatter including the prefix slots. Their
        # length bias keeps them below the full group, but adding them
        # after the sort instead changes which tied words trade places.
        full_bias, prefix_bias = f(bias(3, 3)), f(bias(2, 3))
        scored = [(f(full_bias + ordered[i].prob), ordered[i]) for i in slots]
        scored.extend((f(prefix_bias + x.prob), x) for x in self.singles)
        sort_scored(scored)
        pool = ordered.copy()
        for dest, (_, item) in zip(slots, scored):
            pool[dest] = item
        visible = pcc_full_order([(x.text, x.source) for x in pool])
        return [pool[i] for i in visible]
