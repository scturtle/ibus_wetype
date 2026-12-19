"""Initial, two-key and mixed candidate batches."""

from dataclasses import dataclass, replace

from .beamcut import Column, ColumnPath
from .beamheap import sort_scored
from .edges import english_edges, letter_column
from .handoff import sent_among_words, terminal_batches
from .items import Item, relative_scores, sentence_paths, word_frequencies
from .ltr import _f32 as f
from .mixrank import PccPriorityRow, pcc_first_priority, pcc_full_order
from .pathscore import PathState


def initial_pool(search, key, rows, neural, words):
    """One initial: score Sentence and Word separately before merging.

    Short English completions compete for Beam slots. Their downstream
    constructor is not projected here; the single-letter ForWin entries
    are real Word candidates and must not be excluded along with them.
    """
    main = [(i, row) for i, row in enumerate(rows) if row.trace[0].entry.dict_id == 0]
    paths = [row for _, row in main]
    scores = {j: neural[i] for j, (i, _) in enumerate(main) if i in neural}
    first, second, _ = terminal_batches(paths, search.terminal_limits)
    items = [replace(x, prior=f(x.prior + x.path.beam.field20c)) for x in sentence_paths(paths, 1, scores)]
    seen = {x.text for x in items}
    remaining = [w for w in words if w.text not in seen and not w.text.isascii()]
    cost = search.params.weights[1]
    singles = [items[i] for i in second]
    singles.extend(Item(w.text, 1, 0, f(w.prob + cost), w.prob, w.prob) for w in remaining[:5])

    def ranked(batch):
        batch.sort(key=lambda x: -x.prior)
        values = relative_scores(search.ltr, batch, 1, among=True, path_fields=True)
        post = search.ltr.post
        active = set(sorted(range(len(batch)), key=values.__getitem__, reverse=True)[:post.head_size])
        return [(values[i] if i in active else x.prior - post.tail_penalty, x.text)
                for i, x in enumerate(batch)]

    pool = ranked([items[i] for i in first]) + ranked(singles)
    pool.sort(key=lambda pair: -pair[0])
    result = [text for _, text in pool]
    result.extend(text for text in search.pcc_initial[key] if text not in seen)
    count = len(result)
    result.extend(w.text for w in remaining[5:])
    return result, count, None


def pair_column(search, keys, span):
    """Rebuild a single reading with English competitors, without saving parents."""
    root = ColumnPath(PathState.start(flag228=True), '', ())
    first, history = letter_column(search, keys[0], root)
    incoming = [(span, search.main.cursor(span.spelling))]
    incoming.extend((edge, [entry]) for start in (0, 1)
                    for edge, entry in english_edges(search.english, keys, start, align=True))
    _, column, _ = search._column(keys, 2, incoming, [[root], first], [Column(1, False, True), history])
    return column


def pair_pool(search, keys, rows, words, english, english_head):
    """Rank two independent feeds before restoring the full-pair Word slots."""
    if len(search.prefix_words.symbols.get(keys, ())) != 1 or not rows:
        return None
    span = rows[0].trace[0].span
    paths = pair_column(search, keys, span)
    first, second, _ = terminal_batches(paths, search.terminal_limits)
    linked = {}
    for i, path in enumerate(paths):
        if path.beam.depth == 1 and path.trace[0].entry.dict_id == 0:
            item, = sentence_paths([path], 2, {})
            linked[i] = replace(item, prior=f(item.prior + path.beam.field20c))
    seen = {paths[i].text for i in second if i in linked}
    prob = {w.text: w.prob for w in words}
    if not seen or not seen <= prob.keys():
        return None

    sent = [linked[i] for i in first if i in linked] + list(english)
    batch = [linked[i] for i in second if i in linked]
    remaining = [w for w in words if w.text not in seen]
    batch.extend(Item(w.text, 2, 0, w.prob, w.prob, w.prob) for w in remaining[:5])
    for text, value in search.annotations.get(span.spelling, ()):
        batch.append(Item(text, 2, 29, value - 1.5, value, value))

    # Only the competing one-letter completions have a visible survivor
    # in the unique-pair sweep. They still compete before the first hides.
    completions = []
    for i in second:
        p = paths[i]
        if p.beam.depth == 1 and p.trace[0].entry.dict_id == 1 and len(p.text) == 3:
            completions.append(Item(p.text, 2, 1, p.beam.search_score, p.beam.field1dc, p.beam.field1d8))
    sent.extend(completions)
    bias = f(search.length.bias(2, 2))

    def ranked(items):
        items.sort(key=lambda x: -x.prior)
        scores = relative_scores(search.ltr, items, 2, english_head=english_head, path_fields=True)
        order = sorted(range(len(items)), key=scores.__getitem__, reverse=True)
        head = search.ltr.post.head_size
        return [(f(bias + (scores[i] if j < head else items[i].prior - search.ltr.post.tail_penalty)),
                 items[i].text) for j, i in enumerate(order)]

    # +18c orders each feed; initial sorting uses the rounded +188.
    # A repeated Word can straddle the English slot after restoration.
    pool = ranked(sent) + ranked(batch)
    sort_scored(pool)
    leaders = list(dict.fromkeys(text for _, text in pool))[:2]
    tail = [text for _, text in pool if text not in leaders]
    # At this bias adjacent weight-one cursor perturbations can disappear.
    restored = iter(sorted((x for x in tail if x in prob), key=lambda x: -f(bias + prob[x])))
    result = leaders + [next(restored) if x in prob else x for x in tail]
    if completions:
        names = {x.text for x in completions}
        result.remove(next(x for x in result if x in names))
    result.extend(w.text for w in remaining[5:])
    result.extend(w.text for w in search.main.cursor(keys[0].upper()) or ())
    return result, len(pool), None


def mixed_four(search, keys, paths, rows, neural, words, secondary, english,
               english_head, count, emit):
    """Two pairs: preserve the scored sentence slots across word restoration.

    Ordinary ForWin + SLWD only. The selected Beam paths and the emitter's
    admitted word stream have different membership, even for the same text.
    """
    items, order, top, peak = mixed_head(search.ltr, 4, paths, rows, neural, secondary,
                                         english_head, count)
    freq = word_frequencies(words, secondary)
    pool = emit(keys, rows, neural, [], freq, words, secondary, english)
    result = restore_mixed_four(items, order, top, pool, freq, peak)

    return result, len(items)


def mixed_head(model, end, paths, rows, neural, secondary, english_head, count):
    """Score linked paths, optional PCC annotations and SLWD before K39 scatter."""
    items = paths + [Item(t, end, 15, p - 1.4, p, p) for t, p in secondary]
    items.sort(key=lambda x: -x.prior)

    def project(item):
        path = item.path
        mark = path is not None and sent_among_words(count, path.beam.depth, path.beam.field238)
        candidate = item.candidate(model, end, mark, english_head if path else (), path_fields=True)
        if item.source == 29 or (item.source == 0 and path is None):
            return replace(candidate, features=candidate.features | {'8': 0.})
        if (item.source == 65535 and not item.neural and 0 not in neural
                and (end == 4 or rows[0].beam.depth == 1)):
            return replace(candidate, features=candidate.features | dict.fromkeys(('3', '6', '27', '28'), 0.))
        return candidate

    scores = relative_scores(model, items, end, project=project)
    size = model.post.head_size
    # 0x180555a70 reads the first active rows *before* the score sort.
    active = [x.neural for x in items[:size] if x.neural]
    peak = max(active, default=None)
    order = sorted(range(len(items)), key=scores.__getitem__, reverse=True)
    if len(active) > 2:
        for i in order[:size]:
            if items[i].neural == peak:
                scores[i] += model.post.best25_bonus
        order[:size] = sorted(order[:size], key=scores.__getitem__, reverse=True)
    return items, order, [items[i] for i in order[:size]], peak


def restores_group(top):
    # Ordinary subset of 0x1805613d0. A sentence can share a word already
    # in the head, but a later homograph cannot retroactively qualify it.
    known = set()
    for item in top:
        if item.source in (0, 15):
            known.add(item.text)
        elif item.source != 65535 or item.text not in known:
            return False
    return True


def restore_mixed_four(items, order, top, pool, freq, peak):
    if restores_group(top):
        # Group-wide restore: K39 for words, original prior for unlinked
        # sentences. Even a path outside the selected head survives here.
        scores = {t: freq[t] for t in pool}
        for item in items:
            if item.source == 65535:
                scores[item.text] = max(scores.get(item.text, float('-inf')), item.prior)
        return sorted(scores, key=scores.get, reverse=True)

    # 0x180608310 scatters only eligible word positions. Project the
    # protected leading best-K25 word; other words follow the emitter.
    leader = top[0]
    if leader.source == 0 and leader.neural == peak and leader.text in pool:
        pool = [leader.text] + [t for t in pool if t != leader.text]
    selected = set(order[:len(top)])
    tail = [x for i, x in enumerate(items) if i not in selected]
    for pos, item in enumerate(top + tail):
        if item.source == 65535:
            pool.insert(pos, item.text)
    return list(dict.fromkeys(pool))


@dataclass(frozen=True)
class EvenFeed:
    slots: int | None
    restore: bool


def positive_links(paths, rows, calls):
    """Project the positive writes, preserving the order of equal-score calls.

    A repeated path gets suppressed only when adjacent after initial sorting.
    A,B,A,B at the same prior fills four positions before the PCC row.
    Decline to expand an incomplete handoff.
    """
    linked = {id(item.path): item for item in paths}
    sequence = [linked[id(rows[i])] for i in calls if id(rows[i]) in linked]
    if {id(x.path) for x in sequence} != linked.keys():
        return list(paths)
    sequence.sort(key=lambda x: -x.prior)
    return [x for i, x in enumerate(sequence) if not i or x is not sequence[i-1]]


def pcc_four_pool(search, paths, rows, neural, secondary, english_head, annotations, supplement):
    """Four-key Sentence group with all ForWin words accounted for by links.

    PCC is an independent, unlinked word, even if a linked word has the
    same text. Only a Sentence (65535) can pass the homograph restore gate.
    """
    first, second, count = terminal_batches(rows, search.terminal_limits)
    items = positive_links(paths, rows, first + second)
    items.extend(Item(x.text, 4, 0, x.prob, x.prob, x.prob) for x in supplement)
    for _, text, prob in annotations:
        items.append(Item(text, 4, 29, f(prob - 1.5), prob, prob))
    items, order, top, peak = mixed_head(search.ltr, 4, items, rows, neural, secondary,
                                         english_head, count)
    restore = restores_group(top)
    if restore:
        pool = sorted(items, key=lambda x: -(x.prior if x.source == 65535 else x.prob))
    else:
        words = sorted((x for x in items if x.source in (0, 15)), key=lambda x: -x.prob)
        leader = top[0]
        if leader.source == 0 and peak is not None and leader.neural == peak:
            words.remove(leader)
            words.insert(0, leader)
        # Only Word positions scatter. The PCC and Sentence positions
        # survive even if the same text appears earlier in the group.
        selected = set(order[:len(top)])
        tail = [x for i, x in enumerate(items) if i not in selected]
        stream = iter(words)
        pool = [next(stream) if x.source in (0, 15) else x for x in top + tail]

    visible = [pool[i] for i in pcc_full_order([(x.text, x.source) for x in pool])]
    # Priority on a leading annotation, not a homograph swapped into
    # slot zero. The next short Word supplies the coverage boundary.
    if pool[0].source == 29 and rows[0].beam.depth == 1:
        candidates = [PccPriorityRow(i, 4, 4, x.source, 16 if x.source == 29 else 0,
                                     6 if x.path is not None else 2) for i, x in enumerate(visible)]
        candidates.append(PccPriorityRow(len(visible), 4, 2, 0, 0, 4))
        promote = pcc_first_priority(candidates)
        if promote is not None:
            visible.insert(0, visible.pop(promote))
    return list(dict.fromkeys(x.text for x in visible)), len(items), restore


def mixed_even(search, end, paths, rows, neural, words, secondary, english_head, count):
    """Ordinary 6/8/10-key mix. Keep coincident ID 0/15 slots until scatter."""
    items, order, top, peak = mixed_head(search.ltr, end, paths, rows, neural, secondary,
                                         english_head, count)
    pool = [x.text for x in sorted(items, key=lambda x: -x.prob) if x.source in (0, 15)]
    if peak is not None and top[0].source == 0 and top[0].neural == peak:
        pool.remove(top[0].text)
        pool.insert(0, top[0].text)
    freq = word_frequencies(words, secondary)
    result = restore_mixed_four(items, order, top, pool, freq, None)
    # A full spelling in the independent stream can share a sentence's
    # text without having a linked ID-0 slot (e.g. multiple readings).
    result = list(dict.fromkeys(result + [x.text for x in words]))

    return result, len(items), restores_group(top) and (rows[0].beam.depth == 1 or bool(neural))


def six_feed(paths, rows, secondary, first, second, count, limit):
    """A late duplicate beyond the LTR batch is an unselected nonzero write.

    Only adjacent repeats of an accounted-for ordinary path are modeled.
    The second copy needs remaining selection capacity to become a zero.
    """
    repeated = set(first).intersection(second)
    if not repeated or len(set(first + second)) + len(secondary) != count:
        return count, None
    priors = [x.prior for x in paths] + [p - 1.4 for _, p in secondary]
    late = sum(sum(p > rows[i].beam.search_score for p in priors) >= limit - 1 for i in repeated)
    return count + late, count + len(repeated)


def zero_position(search, end, count, longer, english, extra):
    """Estimate how many positive Sentence writes precede a skipped duplicate.

    Full spans and selected ordinary Chinese prefixes have positive +18c
    in this lane. For the rest use the unselected writeback, not the final
    +188 or the number of unique texts. Slots are zero-based.
    """
    covers = [n for n, _, _ in longer] + [x.end for x in (*english, *extra)]
    positive = count
    for pos, cover in enumerate(sorted(covers, reverse=True), count):
        bias = f(search.length.bias(cover, end))
        if pos >= search.ltr.batch_limit and f(f(bias + search.ltr.duplicate_value) + f(5. - .5 * pos)) <= 0:
            break
        positive += 1
    return positive


def feed_slots(rows, config, count, words, secondary):
    """Count a repeated ForWin link only in a fully explained terminal feed.

    Non-delivered mixed paths may still be present in the Beam. Conversely
    an independent supplement uses a real slot without a Beam link.
    """
    first, second, _ = terminal_batches(rows, config)
    repeats = set(first).intersection(second)
    if not repeats or any(rows[i].trace[-1].entry.dict_id != 0 for i in repeats):
        return None
    links = set(first + second)
    seen = {rows[i].text for i in links}
    supplements = sum(w.text not in seen for w in words)
    if len(links) + len(secondary) + supplements != count:
        return None
    return count + len(repeats)


def repeated_slots(rows, config, count, secondary=0):
    """Physical size only for an ordinary, fully accounted-for terminal feed."""
    if not rows or any(
            link.entry.dict_id != 0 or not link.span.spelling.islower()
            for path in rows for link in path.trace):
        return None
    first, second, _ = terminal_batches(rows, config)
    repeats = set(first).intersection(second)
    if len(set(first + second)) + secondary != count or not repeats:
        return None
    # An early repeat of the leading sentence occupies a physical zero slot.
    if (not secondary and rows[0].beam.depth != 1
            and any(rows[i].text != rows[0].text for i in repeats)):
        return None
    return len(first) + len(second) + secondary
