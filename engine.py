"""IBus owns the candidate cursor; the decoder owns candidate order."""

import gi

gi.require_version('IBus', '1.0')
from gi.repository import IBus

from .config import settings
from .decoder import load

PUNCTUATION = dict(zip(',.?!;:()', '，。？！；：（）'))
MOD = IBus.ModifierType
SHORTCUT = MOD.CONTROL_MASK | MOD.MOD1_MASK | MOD.SUPER_MASK | MOD.META_MASK | MOD.HYPER_MASK
SHIFT = (IBus.KEY_Shift_L, IBus.KEY_Shift_R)
text = IBus.Text.new_from_string


def _toggle(key, label, enabled):
    return IBus.Property(key=key, prop_type=IBus.PropType.TOGGLE, label=text(label),
                         visible=True, sensitive=True,
                         state=IBus.PropState.CHECKED if enabled else IBus.PropState.UNCHECKED)


class Engine(IBus.Engine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = settings()
        self.composition = load(self.config).session()
        self.table = IBus.LookupTable.new(self.config.page_size, 0, True, False)
        self.horizontal_prop = _toggle('HorizontalCandidates', '横排候选词', self.config.horizontal_candidates)
        self.punctuation_prop = _toggle('ChinesePunctuation', '中文标点', self.config.chinese_punctuation)
        self._apply_orientation()
        self.english = False
        self.private = False
        self.shift = None

    def _refresh(self):
        keys = self.composition.keys
        self.table.clear()
        for word in self.composition.candidates():
            self.table.append_candidate(text(word))
        self.update_preedit_text_with_mode(text(keys), len(keys), bool(keys),
                                           IBus.PreeditFocusMode.CLEAR)
        self.update_lookup_table(self.table, bool(self.table.get_number_of_candidates()))

    def do_reset(self):
        self.shift = None
        if self.composition.keys:
            self.composition.clear()
            self._refresh()

    def _input_mode(self):
        # GNOME Shell uses the InputMode symbol for its top-bar indicator.
        return IBus.Property(key='InputMode', symbol=text('A' if self.english else '微'),
                             label=text('英文' if self.english else '中文'),
                             visible=True, sensitive=False)

    def _apply_orientation(self):
        horizontal = self.horizontal_prop.get_state() == IBus.PropState.CHECKED
        self.table.set_orientation(IBus.Orientation.HORIZONTAL if horizontal else IBus.Orientation.VERTICAL)

    def do_focus_in(self):
        properties = IBus.PropList.new()
        properties.append(self._input_mode())
        properties.append(self.horizontal_prop)
        properties.append(self.punctuation_prop)
        self.register_properties(properties)

    def do_property_activate(self, name, state):
        if name == self.horizontal_prop.get_key():
            self.horizontal_prop.set_state(state)
            self._apply_orientation()
            self.update_property(self.horizontal_prop)
            if self.table.get_number_of_candidates():
                self.update_lookup_table(self.table, True)
        elif name == self.punctuation_prop.get_key():
            self.punctuation_prop.set_state(state)
            self.update_property(self.punctuation_prop)

    def do_focus_out(self):
        self.do_reset()

    def do_disable(self):
        self.do_reset()

    def do_set_content_type(self, purpose, hints):
        self.private = (purpose in (IBus.InputPurpose.PASSWORD, IBus.InputPurpose.PIN)
                        or bool(hints & IBus.InputHints.PRIVATE))
        if self.private:
            self.do_reset()

    def _commit(self, value):
        self.do_reset()
        self.commit_text(text(value))

    def _current(self):
        if not self.table.get_number_of_candidates():
            return self.composition.keys
        return self.table.get_candidate(self.table.get_cursor_pos()).get_text()

    def _select(self, offset):
        start = self.table.get_cursor_pos() - self.table.get_cursor_in_page()
        if 0 <= offset < self.config.page_size and start + offset < self.table.get_number_of_candidates():
            self._commit(self.table.get_candidate(start + offset).get_text())

    def do_candidate_clicked(self, index, button, state):
        self._select(index)

    def _move(self, action):
        if action():
            self.update_lookup_table(self.table, True)

    def do_page_up(self):
        self._move(self.table.page_up)

    def do_page_down(self):
        self._move(self.table.page_down)

    def do_cursor_up(self):
        self._move(self.table.cursor_up)

    def do_cursor_down(self):
        self._move(self.table.cursor_down)

    def do_process_key_event(self, key, code, state):
        if self.private:
            return False
        if state & MOD.RELEASE_MASK:
            if key == self.shift:
                self.shift = None
                if self.composition.keys:
                    self._commit(self.composition.keys)
                self.english = not self.english
                self.update_property(self._input_mode())
                return True
            return False

        self.shift = None
        if state & SHORTCUT:
            if (state & (SHORTCUT | MOD.SHIFT_MASK) == MOD.CONTROL_MASK
                    and key in (IBus.KEY_n, IBus.KEY_p) and self.table.get_number_of_candidates()):
                self._move(self.table.cursor_down if key == IBus.KEY_n else self.table.cursor_up)
                return True
            return False
        if key in SHIFT:
            self.shift = key
            return False
        if self.english:
            return False
        return self._type(key, state)

    def _type(self, key, state):
        comp = self.composition
        if IBus.KEY_a <= key <= IBus.KEY_z and not state & (MOD.SHIFT_MASK | MOD.LOCK_MASK):
            if not comp.advance(chr(key)):  # 60-key boundary
                self._commit(self._current())
                comp.advance(chr(key))
            self._refresh()
            return True

        char = IBus.keyval_to_unicode(key)
        if char in PUNCTUATION and self.punctuation_prop.get_state() == IBus.PropState.CHECKED:
            self._commit(self._current() + PUNCTUATION[char])
            return True
        if not comp.keys:
            return False

        if key == IBus.KEY_BackSpace:
            comp.backspace()
            self._refresh()
        elif key == IBus.KEY_Escape:
            self.do_reset()
        elif key in (IBus.KEY_Return, IBus.KEY_KP_Enter):
            self._commit(comp.keys)
        elif key == IBus.KEY_space:
            self._commit(self._current())
        elif '1' <= char <= '9' and int(char) <= self.config.page_size:
            self._select(int(char) - 1)
        elif key in (IBus.KEY_Page_Up, IBus.KEY_minus):
            self.do_page_up()
        elif key in (IBus.KEY_Page_Down, IBus.KEY_equal):
            self.do_page_down()
        elif key == IBus.KEY_Up:
            self.do_cursor_up()
        elif key == IBus.KEY_Down:
            self.do_cursor_down()
        elif char and char.isprintable():
            self._commit(self._current() + char)
        else:
            return False
        return True
