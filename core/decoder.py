"""End-to-end decoding: session, full-span ranking, prefix pools and delivery."""

import json
import struct
from collections import defaultdict
from itertools import product
from math import log10
from pathlib import Path

from .columns import Beam, Columns, _english_leader, _literal_leader
from .context import Bigram, WordSyllable
from .cursor import Limits
from .english import EnglishLexicon
from .four import FourKeys
from .graph import validate
from .handoff import TerminalLimits
from .items import Item, display_choices, english_lengths, insert_slots
from .lexicon import MainLexicon, cursor_spelling, pcc_entries
from .ltr import _f32 as f
from .ltr import model_slot, read_models
from .nnlm import LanguageModel, VocabularyBoost
from .parameters import Parameters, Scheduler
from .pathscore import LengthParams, PathParams
from .prefixes import Prefixes
from .prefixpool import PrefixScatter, initial_secondary, settled_prefix
from .rank import Ranking
from .session import Session
from .shortpool import pair_pool
from .slwd import CompactKV, SecondLevelDict
from .spelling import MainDict, PrefixWords, Prism, zrm
from .threepool import secondary_initial, supplement_initial
from .words import ForWinMerge, initial_annotations, split_hints, word_pass

V10_REVISION = 'order-scatter'


DICTIONARIES = {0: 'bwcnmac.bin', 1: 'bwcnenmac.bin', 10: 'bwcjpmac_jianpin.bin',
                15: 'slwd_pc_second_level.bin',
                42: 'prism_v2.bin', 45: 'bwcnmacv8.bin', 86: 'ckvdmac.bin'}


def check_dictionaries(index, required):
    """Match the required dictionary IDs to the installed resource index."""
    for key in required:
        names = [row['name'] for row in index if row['type'] == 0x10000 + key]
        if names != [DICTIONARIES[key]]:
            raise ValueError(f'expected one {DICTIONARIES[key]} for dictionary ID {key}')


class BaseDecoder(Beam):
    """Shared dictionaries and models. Sessions own their composition state."""

    dictionaries = (0, 1, 15, 42, 45, 86)

    def __init__(self, root):
        root = Path(root)
        check_dictionaries(json.loads((root / 'index.json').read_bytes()), self.dictionaries)
        self.hp = (root / 'hpmac_base.bin').read_bytes()
        self.params = PathParams.read(self.hp, t9=False)
        self.scheduler = Scheduler.read(self.hp, field330=0)
        self.limits = Limits.read(self.hp, t9=False, field330=0)
        self.terminal_limits = TerminalLimits.read(self.hp)
        self.length = LengthParams(*struct.unpack_from('<ffd', self.hp, Parameters(self.hp).slot(4, 2)))

        prism = Prism((root / DICTIONARIES[42]).read_bytes())
        names = prism.names
        self.trie = MainDict((root / DICTIONARIES[45]).read_bytes(), names)
        self.main = MainLexicon((root / DICTIONARIES[0]).read_bytes())
        self.english = EnglishLexicon((root / DICTIONARIES[1]).read_bytes())
        self.slwd = SecondLevelDict((root / DICTIONARIES[15]).read_bytes(), names)
        self.ckvd = CompactKV((root / DICTIONARIES[86]).read_bytes())
        entries = pcc_entries((root / 'pcc.bin').read_bytes(), names)
        self._configure(root, prism, entries)

        self.lm = Bigram((root / 'lmcnmac.bin').read_bytes())
        self.wsd = WordSyllable((root / 'wsd.bin').read_bytes())
        self.boost = self.boost_type.read(self.hp)
        self.ltr = read_models((root / 'mdltrpc.bin').read_bytes())[model_slot('t26', e2e=False)]
        self.model = LanguageModel((root / 'nlrgpt2_nnlm.bin').read_bytes())

    def session(self):
        return self.session_type(self, self.model)

    def decode(self, keys, limit=45):
        validate(keys)
        session = self.session()
        for key in keys[:60]:
            session.advance(key)
        return session.candidates(limit)


class Decoder(Columns, FourKeys, Ranking, Prefixes, BaseDecoder):
    """Natural Code double pinyin."""

    session_type = Session
    boost_type = VocabularyBoost
    word_scan = 90
    cursor_e3 = True

    def _configure(self, root, prism, entries):
        names = prism.names
        self.spelling = {name: zrm(name) for name in names}
        self.prefix_words = PrefixWords(self.trie, self.main, self.spelling)
        self.initials = {}
        for key in 'abcdefghijklmnopqrstuvwxyz':
            initial = {'v': 'zh', 'i': 'ch', 'u': 'sh'}.get(key, key)
            prefix = prism.prefixes[initial]
            exact = (prefix.symbol,) if prefix.symbol >= 0 else ()
            self.initials[key] = exact + tuple(prefix.longer)

        entries = tuple(entries)
        self.hints = split_hints(entries, names, self.spelling, self.initials)
        self.pcc_initial = initial_annotations(entries, names, self.initials)
        self.annotations = defaultdict(list)
        for text, code, weight, split, _ in entries:
            if weight and not split:
                self.annotations[cursor_spelling(code)].append((text, f(log10(weight / self.main.total))))

    def _results(self, session, limit):
        keys = session.keys
        prefix_neural = session.neural
        groups = list(session.graph.words.items())
        n = len(keys)
        allowed, early = {}, {}
        for end, rows in enumerate(session.columns[1:], 1):
            if end % 2 == 0 or end == n:
                early[end] = rows
            if 2 < end < n and end % 2 == 0:
                allowed[end] = {r.text for r in rows if r.beam.depth == 1}
        neural = {}
        rows = session.columns[-1]
        ranked = self.boost.rank(rows, self.model, neural=neural, initial=bool(n % 2),
                                 cap=self._terminal_cap(keys, rows))
        full, longer, singles = [], [], []
        for size, entry in self.prefix_words.words(keys, groups, max(self.word_scan, limit), allowed):
            if size == n:
                full.append(entry)
            elif size == 2:
                singles.append(entry)
            else:
                longer.append((size, entry.text, entry.prob))
        mixed = list(self._mixed_entries(keys))
        longer.extend((3, entry.text, entry.prob) for entry in mixed)
        en = list(self._english(keys, mixed))
        secondary = self._secondary_words(keys)
        # Inferred K35=65535 when an English path reaches the first three
        # spots for a span. Only V10 supplies an open final column.
        # K36 belongs to the current item instead.
        english_head = {e.end for e in en
                        if sum(r.beam.search_score > e.prior for r in early.get(e.end, ())) < 3}

        spans = {size for size, _, _ in longer}
        if n <= 10:
            spans.add(n)
        english_head.update(self._english_suffixes(keys, early, spans - english_head))
        full, secondary, scatter = self._prepare_pool(keys, ranked, neural, early, full, secondary, en)
        pair = pair_pool(self, keys, ranked, full, en, english_head) if n == 2 else None
        head, count, slots = pair or self._rank_full(keys, self.model, ranked, neural, full, secondary,
                                                     en, english_head)
        # CKVD positions are relative to full coverage, not the final list.
        if not n % 2:
            head = insert_slots(head, self._slots(keys))
        visible = dict.fromkeys(head, n)
        if pair:
            # The literal fallback consumes one letter, not the entire pair.
            for entry in self.main.cursor(keys[0].upper()) or ():
                visible.setdefault(entry.text, 1)
        if n > 2:
            extra = self._prefix_paths(early, prefix_neural, allowed)
            history = self._word_links(early, prefix_neural, longer)
            longer, short = settled_prefix(self, keys, early[2], session.history, longer, [e for e in en if e.end < n])
            prefix = self._join(keys, count, longer, singles, early[2],
                                short, english_head, history, extra,
                                sentence_slots=slots, scatter=scatter)
            for text, end in prefix:
                visible.setdefault(text, end)
        return display_choices(visible, keys, limit, self.hints.get(keys))

    def _prepare_pool(self, keys, rows, neural, earlier, words, secondary, english):
        n = len(keys)
        if n < 4:
            return words, secondary, None
        if n == 5 and rows and words and not self.english.marked_group(keys):
            words = supplement_initial(self, rows, n, self._word_edges(keys)[1], words)
        weights = tuple(prob for _, prob in secondary)
        # Projection of the eligible 0/15 partition, not the number of
        # visible texts. A clean restored head stays outside 0x180608310.
        group = (self._odd_paths(keys, rows, neural)[0] if n in (5, 7, 9)
                 else self._sentence_items(keys, rows, neural))
        word_head = bool(rows) and (rows[0].beam.depth == 1 or any(t == rows[0].text for t, _ in secondary))
        size = self.ltr.post.head_size
        active = [x.neural for x in group[:size] if x.neural]
        mixed = any(x.source == 65535 for x in group)
        if n == 4 or (n in (6, 8, 10) and mixed):
            if mixed:
                # A best-K25 link in the active head has mask 0x20. If
                # another path shares its text, neither consumes a scatter slot.
                best = max(active) if len(active) > 2 else None
                weights += tuple(x.prob for x in group if x.source == 0 and x.neural != best)
                if (n == 4 and rows[0].beam.depth == 1 and self._four_pairs(keys)
                        and not self.english.marked_group(keys)):
                    seen = {x.text for x in group}
                    stream = ForWinMerge(self.main, self._word_edges(keys)[1])
                    weights += tuple(w.prob for w, _, _, feed in word_pass(stream, seen, 5) if feed)
            else:
                weights = ()
        leaders = frozenset((end, col[0].text) for end, col in earlier.items()
                            if 2 < end < n and col and col[0].beam.depth > 1)
        scatter = PrefixScatter(self.length, n, self.ltr.post.tail_penalty, weights, leaders, word_head,
                                tuple(active), bool(secondary and rows and
                                                    any(t == rows[0].text for t, _ in secondary)))
        return words, initial_secondary(self, keys, rows, earlier, words, secondary, english), scatter

    def _mixed_entries(self, keys):
        # A four-letter English root without a ForWin cursor still leaves
        # the pair + literal hint. It need not be followed by an exact
        # shifted pair. Use the actual mixed spelling, not the whole set
        # of completions of an open three-key column.
        symbols = self.prefix_words.symbols
        if (len(keys) > 4 and keys[3:5] not in symbols and self.english.exact(keys[:4])
                and not self._word_edges(keys[:4])[1]):
            for symbol in symbols.get(keys[:2], ()):
                spelling = self.trie.names[symbol] + ',' + keys[2].upper()
                yield from self.main.cursor(spelling) or ()
        else:
            yield from self.prefix_words.mixed_entries(keys)

    def _terminal_cap(self, keys, rows=()):
        if 5 <= len(keys) <= 10 and (_english_leader(rows) or (len(keys) == 5 and _literal_leader(rows))):
            return 0
        # An open initial uses five paths even when the leader has
        # flag252. This does not change the settled parent detector.
        return 5 if len(keys) in (5, 7, 9) else None

    def _english(self, keys, mixed):
        for size in english_lengths(len(keys), mixed):
            for e in self.english.exact(keys[:size]):
                lm = self.lm.transition('<s>', e.text).score
                mark = next(v for n, _, v in e.marks if n == size)
                adjustment = .02 * (mark - 25) if mark else 0.
                yield Item(e.text, size, 1, lm - .752 + adjustment,
                           f(log10(e.weight / self.english.total)), lm)

    def _secondary_words(self, keys):
        if len(keys) in (3, 5, 7, 9):
            return secondary_initial(self, keys)
        n = len(keys)
        partial = {self.trie.names[i] for i in self.initials[keys[-1]]} if n % 2 else None
        return [] if n == 1 else [
            (word, self.slwd.entry_prob(weight))
            for word, code, weight in self.slwd.matches(keys, self.spelling, completions=partial)
            if partial is not None or ''.join(self.spelling[name] for name in code.split()) == keys]

    def _slots(self, keys):
        # Longest entry in the shipped CKVD has 15 syllables. Use the graph's
        # readings, not nova-eval labels; preserve lo/luo and syllable boundaries.
        if len(keys) > 30:
            return
        ids = self.prefix_words.symbols
        for path in product(*(ids.get(keys[i:i + 2], ()) for i in range(0, len(keys), 2))):
            names = [self.trie.names[symbol] for symbol in path]
            for word, code, slot in self.ckvd.lookup(''.join(names)):
                if code.split() == names:
                    yield slot, word
