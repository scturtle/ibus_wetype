"""Synthetic key events on a private D-Bus, never the desktop's input context."""

import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

try:
    import gi
    gi.require_version('IBus', '1.0')
except (ImportError, ValueError) as exc:
    raise unittest.SkipTest(f'IBus integration dependencies unavailable: {exc}')

from gi.repository import Gio

from .config import Config, settings
from .engine import MOD, Engine, IBus


@unittest.skipUnless(find_spec('ai_edge_litert') and settings().bundle.is_dir(),
                     'requires LiteRT and WeType resources')
class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        IBus.init()
        cls.enterClassContext(patch.dict(os.environ))
        bus = Gio.TestDBus.new(Gio.TestDBusFlags.NONE)
        bus.up()
        cls.addClassCleanup(bus.down)
        flags = Gio.DBusConnectionFlags
        cls.connection = Gio.DBusConnection.new_for_address_sync(
            bus.get_bus_address(), flags.AUTHENTICATION_CLIENT | flags.MESSAGE_BUS_CONNECTION, None)
        cls.addClassCleanup(cls.connection.close_sync)

    def setUp(self):
        self.start()

    def start(self, **options):
        config = Config(settings().bundle, **options)
        self.enterContext(patch('ibus_wetype.engine.settings', return_value=config))
        self.engine = Engine(connection=self.connection, object_path='/test/WeType', engine_name='wetype')
        self.addCleanup(self.engine.destroy)
        self.commits = []
        self.engine.commit_text = lambda value: self.commits.append(value.get_text())

    def key(self, key, state=0):
        return self.engine.do_process_key_event(key, 0, state)

    def type_keys(self, keys):
        for letter in keys:
            self.assertTrue(self.key(ord(letter)))

    def test_selection(self):
        self.type_keys('nihk wzxn2nihk=1')
        self.assertEqual(self.commits, ['你好', '威信', '你'])
        self.type_keys('nihk')
        self.key(IBus.KEY_Down)
        self.type_keys(' ')
        self.assertEqual(self.commits[-1], '泥嚎')
        self.assertFalse(self.key(IBus.KEY_space))

    def test_page_click_and_last_page(self):
        self.type_keys('wzxn=')
        self.engine.do_candidate_clicked(1, 1, 0)
        self.assertEqual(self.commits, ['微芯'])
        self.type_keys('jj=5')
        self.assertEqual(self.engine.composition.keys, 'jj')
        self.assertEqual(self.commits, ['微芯'])

    def test_backspace_replays_prefix(self):
        self.type_keys('wouiyigea')
        self.key(IBus.KEY_BackSpace)
        comp = self.engine.composition
        expected = comp.search.decode('wouiyige')
        table = self.engine.table
        actual = [table.get_candidate(i).get_text() for i in range(table.get_number_of_candidates())]
        self.assertEqual(actual, expected)
        self.type_keys('.')
        self.assertEqual(self.commits, ['我是一个。'])

    def test_reset_and_raw_input(self):
        self.type_keys('ni')
        self.key(IBus.KEY_Escape)
        self.type_keys('hk')
        self.engine.do_focus_out()
        self.type_keys('wzxn')
        self.key(IBus.KEY_Return)
        self.assertEqual(self.commits, ['wzxn'])

    def test_shift_and_shortcuts(self):
        self.assertFalse(self.key(IBus.KEY_a, MOD.CONTROL_MASK))
        self.key(IBus.KEY_Shift_L)
        self.assertFalse(self.key(IBus.KEY_A, MOD.SHIFT_MASK))
        self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK)
        self.type_keys('ni')
        self.key(IBus.KEY_Shift_L)
        self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK)
        self.assertEqual(self.commits, ['ni'])
        self.assertFalse(self.key(IBus.KEY_a))

    def test_full_buffer_starts_a_new_composition(self):
        self.type_keys('wouiyige' * 7 + 'nihk' + 'w')
        self.assertEqual(self.commits, ['我是一个' * 7 + '你好'])
        self.assertEqual(self.engine.composition.keys, 'w')

    def test_custom_interface(self):
        self.doCleanups()
        self.start(max_candidates=5, page_size=3, chinese_punctuation=False, shift_toggle=False)
        self.key(IBus.KEY_Shift_L)
        self.assertFalse(self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK))
        self.assertFalse(self.key(IBus.KEY_period))
        self.type_keys('wzxn')
        self.assertEqual(self.engine.table.get_number_of_candidates(), 5)
        expected = self.engine.composition.candidates()[4]
        self.type_keys('=2nihk.')
        self.assertEqual(self.commits, [expected, '你好.'])

    def test_private_context(self):
        self.type_keys('ni')
        self.engine.do_set_content_type(IBus.InputPurpose.PASSWORD, 0)
        self.assertFalse(self.key(IBus.KEY_a))
        self.assertFalse(self.engine.composition.keys)
        self.engine.do_set_content_type(IBus.InputPurpose.FREE_FORM, IBus.InputHints.PRIVATE)
        self.assertFalse(self.key(IBus.KEY_period))
        self.assertFalse(self.commits)
