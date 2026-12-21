"""Editable preedit. Only the pending letters go to the decoder."""

from .core.jianpin import InitialSpan
from .core.pinyin_session import PinyinSession


def _boundaries(session, first):
    """Syllable starts in typed letters, not characters of the candidate."""
    rows = session.columns[-1]
    if not rows or first.isascii():
        return
    path = next((row for row in rows if row.text == first), rows[0])
    for step in path.trace:
        span = step.span
        if span.cursor:
            for node in span.cursor.nodes:
                yield node.start
        elif isinstance(span, InitialSpan):
            yield from range(span.start, span.stop)
        else:
            yield span.start  # English words stay together.


class Composition:
    def __init__(self, decoder):
        self.search = decoder
        self.session = decoder.session()
        self.pinyin = isinstance(self.session, PinyinSession)
        self.clear()

    def clear(self):
        self.selected = []  # (confirmed text, original keys including any separator)
        self.keys = ''
        self.cursor = 0
        self.just_selected = False
        self.session.clear()

    @property
    def prefix(self):
        return ''.join(word for word, _ in self.selected)

    @property
    def full(self):
        # Undo can restore every selected segment to the same 60-letter session.
        count = len(self.keys) - self.keys.count("'")
        return count + sum(len(raw) - raw.count("'") for _, raw in self.selected) >= 60

    def __bool__(self):
        return bool(self.keys or self.selected)

    def _append(self, key, separate):
        if self.pinyin:
            self.session.advance(key, separate=separate)
        else:
            self.session.advance(key)

    def _replace(self, keys, cursor):
        """Replay after a non-tail edit. Never reuse columns across a changed boundary."""
        self.keys, self.cursor = keys, cursor
        self.just_selected = False
        self.session.clear()
        for i, key in enumerate(keys):
            if key == "'":
                # An explicitly closed single initial shifts the subsequent
                # Natural Code pair grid. Select this segment before resuming.
                if not self.pinyin and len(self.session.keys) % 2:
                    break
                continue
            self._append(key, i > 0 and keys[i-1] == "'")

    def insert(self, key):
        i = self.cursor
        if key == "'" and (not i or self.keys[i-1] == "'" or self.keys[i:i+1] == "'"):
            return
        if i == len(self.keys) and (self.pinyin or "'" not in self.keys):
            if key != "'":
                self._append(key, self.keys.endswith("'"))
            self.keys += key
            self.cursor += 1
            self.just_selected = False
        else:
            self._replace(self.keys[:i] + key + self.keys[i:], i + 1)

    def _undo(self, at_boundary):
        _, raw = self.selected.pop()
        keys = raw + self.keys
        self._replace(keys, len(raw) if at_boundary else len(keys))
        self.just_selected = not at_boundary and bool(self.selected)

    def move(self, pos):
        if pos < 0 and self.selected:
            self._undo(at_boundary=True)
            return True
        self.cursor = max(0, min(pos, len(self.keys)))
        self.just_selected = False
        return False

    def delete(self, *, backward):
        if backward and self.selected and (self.just_selected or not self.cursor):
            self._undo(at_boundary=not self.just_selected)
            return
        i = self.cursor - int(backward)
        if not 0 <= i < len(self.keys):
            return
        if i == len(self.keys) - 1 and "'" not in self.keys:
            self.session.backspace()
            self.keys = self.keys[:-1]
            self.cursor = i
            self.just_selected = False
            return
        left, right = self.keys[:i], self.keys[i+1:]
        if not left or left.endswith("'"):
            right = right.lstrip("'")
        self._replace(left + right, i)

    def choices(self):
        rows = self.session.choices()
        if "'" not in self.keys:
            return rows
        # Ends index letters. Consume any separator immediately following
        # the selected syllable, keeping it in the undo record.
        offsets = [i for i, key in enumerate(self.keys) if key != "'"] + [len(self.keys)]
        return [(word, offsets[end]) for word, end in rows]

    def select(self, word, end):
        if end == len(self.keys):
            return self.prefix + word
        self.selected.append((word, self.keys[:end]))
        remaining = self.keys[end:]
        self._replace(remaining, len(remaining))
        self.just_selected = True
        return None

    def preedit(self, first):
        prefix = self.prefix
        if prefix and self.keys:
            prefix += ' '
        starts = set(_boundaries(self.session, first)) if first else set()
        parts = []
        letters = 0
        caret = len(prefix) + self.cursor
        for i, key in enumerate(self.keys):
            if key != "'":
                if i and self.keys[i-1] != "'" and letters in starts:
                    parts.append(' ')
                    if i <= self.cursor:
                        caret += 1
                letters += 1
            parts.append(key)
        return prefix + ''.join(parts), caret
