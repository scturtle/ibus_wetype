"""Full pinyin: syllable boundaries, open readings and dictionary spans."""

from .cursor import Cursor, Node, SpanStats, blocked_spans, ordered_nodes


def _spellings(typed):
    # Add the ü spelling without suppressing ordinary v.
    if typed[1:2] == 'v':
        if typed[0] in 'jqxy':
            yield typed[0] + 'u' + typed[2:], 22
        elif typed[0] in 'ln' and typed[2:3] == 'e':
            yield typed[0] + 'u' + typed[2:], 23
    yield typed, 0


def _letters(word):
    return b''.join(bytes((1, ord(c), 0, 0, 0)) for c in word)


def _exact(word, variant):
    if not variant:
        return _letters(word)
    # Tag 23 consumes both the substituted u and the following e.
    tail = word[3 if variant == 23 else 2:]
    return _letters(word[:1]) + bytes((variant, 0, 0, 0, 0)) + _letters(tail)


def _partial(word):
    # One completion per syllable. Short fragments share a single record.
    head, tail = (word[:-1], word[-1:]) if len(word) > 2 else ('', word)
    return _letters(head) + bytes((3, ord(tail[0]), ord(tail[1]) if len(tail) == 2 else 0, len(tail), 0))


def _allow(word, covered, final):
    if not covered or word in ('lo', 'yo'):
        return True
    if word in ('a', 'o', 'e'):
        return False
    return final and (len(word) == 1 or word in ('ch', 'sh', 'zh'))


def syllable_arcs(keys, prism, breaks=()):
    """Keep alternative splits (xian and xi+an) before masking partials."""
    n = len(keys)
    covered, longest = [False] * n, [0] * n
    exact, partial, pending = [], [], []
    for i, ch in enumerate(keys):
        # An uppercase dictionary symbol still carries the typed lowercase key.
        symbol = 409 + ord(ch) - ord('a')
        record = bytes((27, ord(ch), 0, 0, 0))
        exact.append(Node(i, i+1, symbol, 0, record, 'letter', -1, field8=0))
        for j in range(i+1, min(i+6, n)+1):
            # A word may span an apostrophe, but one syllable cannot.
            if j > i + 1 and j - 1 in breaks:
                break
            for word, variant in _spellings(keys[i:j]):
                prefix = prism.prefixes.get(word)
                if not prefix:
                    continue
                if prefix.symbol >= 0:
                    exact.append(Node(i, j, prefix.symbol, 0, _exact(word, variant), 'exact', -1, field8=0))
                    if j > i+1:
                        covered[i:j] = [True] * (j-i)
                        longest[i] = j
                if prefix.longer:
                    pending.append((i, j, word, prefix.longer))

    for i, j, word, longer in pending:
        # A single letter consults all covering spans, longer fragments
        # only consult exact readings with the same start.
        single = j == i+1
        if _allow(word, covered[i] if single else longest[i] >= j, j == n):
            record = _partial(word)
            partial.extend(Node(i, j, symbol, 1, record, 'completion', -1, field8=257 if single else 1)
                           for symbol in longer)
    arcs = [[] for _ in keys]
    for layer in (exact, partial):
        for node in ordered_nodes(layer):
            arcs[node.start].append(node)
    return arcs


def _prefixes(arcs, trie, start, limits):
    pending = {start: {(): Cursor(0, trie.sizes[0])}}
    for pos in range(start, len(arcs)+1):
        if not pending:
            break
        table = pending.pop(pos, None)
        if not table:
            continue
        rows = list(table.values())
        terminal = [c for c in rows if c.eligible(t9=False, flag_e3=False)]
        for cur in limits.trim(terminal, terminal=True):
            # Literal + completion can close the current column (wx),
            # but must not shorten the interior span budget (wxfyu).
            if pos == len(arcs) or not cur.completions or cur.all_pinyin:
                yield pos, cur
        if pos == len(arcs):
            break
        live = limits.trim(rows, terminal=False)
        for node in arcs[pos]:
            for parent in live:
                child = parent.advance(trie, node)
                if child is not None:
                    dest = pending.setdefault(node.stop, {})
                    previous = dest.get(child.symbols)
                    if previous is None or child.remaining >= previous.remaining:
                        dest[child.symbols] = child


def build_graph(keys, search, breaks=()):
    arcs = syllable_arcs(keys, search.prism, breaks)
    groups = {}
    for start in range(len(keys)):
        for end, cur in _prefixes(arcs, search.trie, start, search.limits):
            groups.setdefault((start, end), []).append(cur)
    cells = {span: SpanStats.collect(group) for span, group in groups.items()}
    blocked = blocked_spans(keys, cells)
    rows = [[] for _ in keys]
    for (start, end), group in groups.items():
        if (start, end) not in blocked:
            rows[start].extend((end, cur) for cur in group)
    return arcs, rows
