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
from .download import JIANPIN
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
        self.preedit = ('', 0)
        self.engine.update_preedit_text_with_mode = self.record_preedit
        self.engine.commit_text = lambda value: self.commits.append(value.get_text())

    def record_preedit(self, value, cursor, visible, mode):
        self.assertEqual(bool(value.get_text()), visible)
        self.assertEqual(mode, IBus.PreeditFocusMode.CLEAR)
        self.preedit = value.get_text(), cursor

    def key(self, key, state=0):
        return self.engine.do_process_key_event(key, 0, state)

    def type_keys(self, keys):
        for letter in keys:
            self.assertTrue(self.key(ord(letter)))

    def test_selection(self):
        self.type_keys('nihk wzxn2wzxn7nihk=1')
        self.assertEqual(self.commits, ['你好', '威信', '微芯'])
        self.assertEqual(self.preedit, ('拟 hk', 4))
        self.assertEqual(self.engine.composition.keys, 'hk')
        self.key(IBus.KEY_Escape)
        self.type_keys('nihk')
        self.key(IBus.KEY_Down)
        self.type_keys(' ')
        self.assertEqual(self.commits[-1], '泥嚎')
        self.assertFalse(self.key(IBus.KEY_space))

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_pinyin(self):
        self.doCleanups()
        self.start(scheme='pinyin', chinese_punctuation=True)
        self.type_keys('weixin2wx weix wxin nihaoshijie.')
        self.assertEqual(self.commits, ['威信', '微信', '微信', '微信', '你好世界。'])
        self.type_keys('weixina')
        self.key(IBus.KEY_BackSpace)
        self.type_keys('=2')
        self.assertEqual(self.commits[-1], '伟鑫')
        self.type_keys('xian')
        self.key(IBus.KEY_Return)
        self.assertEqual(self.commits[-1], 'xian')

    def assert_remaining(self, keys):
        comp, table = self.engine.composition, self.engine.table
        self.assertEqual(comp.keys, keys)
        self.assertEqual(table.get_cursor_pos(), 0)
        actual = [table.get_candidate(i).get_text() for i in range(table.get_number_of_candidates())]
        self.assertEqual(actual, comp.search.decode(keys) if keys else [])

    def test_select_prefix_then_keep_selecting(self):
        self.type_keys('ybnaxxdlzode')
        self.assertEqual(self.preedit, ('yb na xx dl zo de', 17))
        self.type_keys('2')
        self.assertFalse(self.commits)
        self.assertEqual(self.preedit, ('有哪些 dl zo de', 12))
        self.assert_remaining('dlzode')
        self.type_keys('4')
        self.assertFalse(self.commits)
        self.assertEqual(self.preedit, ('有哪些代做 de', 8))
        self.assert_remaining('de')
        self.type_keys(' ')
        self.assertEqual(self.commits, ['有哪些代做的'])
        self.assertEqual(self.preedit, ('', 0))
        self.assert_remaining('')

    def test_prefix_with_cursor_and_click(self):
        self.type_keys('ybnaxxdlzode')
        self.key(IBus.KEY_Down)
        self.type_keys(' ')
        self.assert_remaining('dlzode')
        self.engine.do_candidate_clicked(6, 1, 0)
        self.assert_remaining('zode')
        self.type_keys(' ')
        self.assertEqual(self.commits, ['有哪些带做的'])
        self.assert_remaining('')

    def test_space_on_second_page_then_cancel_suffix(self):
        self.doCleanups()
        self.start(page_size=5)
        self.type_keys('nihk= ')
        self.assertEqual(self.preedit, ('你 hk', 4))
        self.assert_remaining('hk')
        self.key(IBus.KEY_Escape)
        self.assert_remaining('')
        self.assertFalse(self.commits)

    def test_prefix_on_second_page(self):
        self.type_keys('nihk=')
        self.engine.do_candidate_clicked(0, 1, 0)
        self.assertFalse(self.commits)
        self.assert_remaining('hk')
        self.type_keys('a')
        self.key(IBus.KEY_BackSpace)
        self.assert_remaining('hk')
        self.key(IBus.KEY_BackSpace)
        self.assert_remaining('h')
        self.type_keys('k')
        self.key(IBus.KEY_Return)
        self.assertEqual(self.commits, ['拟hk'])
        self.assert_remaining('')

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_pinyin_variable_length_prefix(self):
        self.doCleanups()
        self.start(scheme='pinyin')
        self.type_keys('nihaoshijie3')
        self.assertFalse(self.commits)
        self.assertEqual(self.preedit, ('你好 shi jie', 10))
        self.assert_remaining('shijie')
        self.type_keys(' demobiao3')
        self.assertEqual(self.commits, ['你好世界'])
        self.assertEqual(self.preedit, ('demo biao', 9))
        self.assert_remaining('biao')
        self.key(IBus.KEY_Escape)
        self.assert_remaining('')

    def test_undo_partial_selections(self):
        self.type_keys('ybnaxxdlzode24')
        self.key(IBus.KEY_BackSpace)
        self.assert_remaining('dlzode')
        self.assertEqual(self.preedit, ('有哪些 dl zo de', 12))
        self.key(IBus.KEY_BackSpace)
        self.assert_remaining('ybnaxxdlzode')
        self.assertFalse(self.commits)
        self.type_keys(' ')
        self.assertEqual(self.commits, ['有哪些带做的'])

    def test_edit_in_middle(self):
        self.type_keys('nahk')
        self.key(IBus.KEY_Home)
        self.assertEqual(self.preedit, ('na hk', 0))
        self.key(IBus.KEY_Right)
        self.key(IBus.KEY_Delete)
        self.assert_remaining('nhk')
        self.type_keys('i')
        self.assert_remaining('nihk')
        self.assertEqual(self.preedit, ('ni hk', 3))
        self.key(IBus.KEY_End)
        self.assertEqual(self.preedit, ('ni hk', 5))
        self.key(IBus.KEY_Left)
        self.key(IBus.KEY_BackSpace)
        self.assert_remaining('nik')
        self.type_keys('h ')
        self.assertEqual(self.commits, ['你好'])

    def test_edit_across_selection(self):
        self.type_keys('nihk6')
        self.key(IBus.KEY_Home)
        self.key(IBus.KEY_Left)
        self.assert_remaining('nihk')
        self.assertEqual(self.preedit, ('ni hk', 3))
        self.key(IBus.KEY_BackSpace)
        self.type_keys('a')
        self.assert_remaining('nahk')
        self.key(IBus.KEY_Escape)
        self.assertFalse(self.commits)

    def test_zrm_separator_and_reset(self):
        self.assertFalse(self.key(IBus.KEY_apostrophe))
        self.type_keys("ni'hk n'hk1")
        self.assertEqual(self.commits, ['你好'])
        self.assertEqual(self.preedit, ('你 hk', 4))
        self.key(IBus.KEY_BackSpace)
        self.assertEqual(self.preedit, ("n'hk", 4))
        self.type_keys('1')
        self.engine.do_focus_out()
        self.assertEqual(self.preedit, ('', 0))
        self.assertFalse(self.key(IBus.KEY_space))

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_apostrophe_changes_segmentation(self):
        self.doCleanups()
        self.start(scheme='pinyin')
        self.type_keys('xian')
        self.assertEqual(self.engine.choices[0], ('先', 4))
        self.key(IBus.KEY_Left)
        self.key(IBus.KEY_Left)
        self.type_keys("''")
        self.assertEqual(self.preedit, ("xi'an", 3))
        self.assertEqual(self.engine.choices[0], ('西安', 5))
        self.assertNotIn('先', dict(self.engine.choices))
        self.key(IBus.KEY_BackSpace)
        self.assertEqual(self.engine.choices[0], ('先', 4))
        self.type_keys("' fan'gan fang'an ")
        self.assertEqual(self.commits, ['西安', '反感', '方案'])

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_apostrophe_offsets_and_undo(self):
        self.doCleanups()
        self.start(scheme='pinyin')
        self.type_keys("xi'an'ren2")
        self.assert_remaining('ren')
        self.assertEqual(self.preedit, ('西安 ren', 6))
        self.key(IBus.KEY_BackSpace)
        self.assertEqual(self.preedit, ("xi'an'ren", 9))
        self.key(IBus.KEY_Return)
        self.assertEqual(self.commits, ["xi'an'ren"])
        self.type_keys('nihaoshijie')
        self.assertEqual(self.preedit, ('ni hao shi jie', 14))

    def test_finish_or_cancel_selected_prefix(self):
        self.type_keys('nihk6')
        self.key(IBus.KEY_Down)
        self.type_keys('.')
        self.assertEqual(self.commits, ['你号.'])
        self.type_keys('nihk6')
        self.key(IBus.KEY_Home)
        self.key(IBus.KEY_Delete)
        self.key(IBus.KEY_Delete)
        self.assertEqual(self.preedit, ('你', 1))
        self.type_keys(' ')
        self.assertEqual(self.commits, ['你号.', '你'])
        self.type_keys('nihk6')
        self.engine.do_set_content_type(IBus.InputPurpose.PASSWORD, 0)
        self.assertEqual(self.preedit, ('', 0))
        self.assertFalse(self.key(IBus.KEY_BackSpace))
        self.assertEqual(self.commits, ['你号.', '你'])

    def test_ctrl_candidate_navigation(self):
        ctrl = MOD.CONTROL_MASK
        self.assertFalse(self.key(IBus.KEY_n, ctrl))
        self.assertFalse(self.key(IBus.KEY_p, ctrl))
        self.type_keys('wzxn=')
        self.assertFalse(self.key(IBus.KEY_p, ctrl | MOD.SHIFT_MASK))
        self.assertFalse(self.key(IBus.KEY_n, ctrl | MOD.MOD1_MASK))
        self.assertTrue(self.key(IBus.KEY_p, ctrl))
        self.assertFalse(self.key(IBus.KEY_p, ctrl | MOD.RELEASE_MASK))
        self.assertEqual(self.engine.table.get_cursor_pos(), 6)
        self.assertTrue(self.key(IBus.KEY_n, ctrl))
        self.assertEqual(self.engine.table.get_cursor_pos(), 7)
        self.type_keys(' ')
        self.assertEqual(self.commits, ['维新'])
        self.assertFalse(self.key(IBus.KEY_n, ctrl))

    def test_page_click_and_last_page(self):
        self.type_keys('wzxn=')
        self.engine.do_candidate_clicked(1, 1, 0)
        self.assertEqual(self.commits, ['伟鑫'])
        self.type_keys('jj=7')
        self.assertEqual(self.engine.composition.keys, 'jj')
        self.assertEqual(self.commits, ['伟鑫'])

    def test_backspace_replays_prefix(self):
        self.type_keys('wouiyigea')
        self.key(IBus.KEY_BackSpace)
        comp = self.engine.composition
        expected = comp.search.decode('wouiyige')
        table = self.engine.table
        actual = [table.get_candidate(i).get_text() for i in range(table.get_number_of_candidates())]
        self.assertEqual(actual, expected)
        self.type_keys('.')
        self.assertEqual(self.commits, ['我是一个.'])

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

    def test_input_mode_indicator(self):
        modes = []

        def record(prop):
            self.assertEqual(prop.get_key(), 'InputMode')
            self.assertTrue(prop.get_visible())
            modes.append(prop.get_symbol().get_text())

        self.engine.register_properties = lambda props: record(props.get(0))
        self.engine.update_property = record
        self.engine.do_focus_in()
        self.key(IBus.KEY_Shift_L)
        self.key(IBus.KEY_A, MOD.SHIFT_MASK)
        self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK)
        self.assertEqual(modes, ['微'])

        self.key(IBus.KEY_Shift_L)
        self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK)
        self.engine.do_focus_out()
        self.engine.do_focus_in()
        self.key(IBus.KEY_Shift_R)
        self.key(IBus.KEY_Shift_R, MOD.RELEASE_MASK)
        self.assertEqual(modes, ['微', 'A', 'A', '微'])

    def test_candidate_orientation_switch(self):
        registered = []
        self.engine.register_properties = registered.append
        self.engine.do_focus_in()
        switch = registered[-1].get(1)
        self.assertEqual(switch.get_prop_type(), IBus.PropType.TOGGLE)
        self.assertEqual(switch.get_state(), IBus.PropState.UNCHECKED)
        self.type_keys('wzxn=')
        table = self.engine.table
        self.assertEqual(table.get_orientation(), IBus.Orientation.VERTICAL)
        self.engine.do_property_activate(switch.get_key(), IBus.PropState.CHECKED)
        self.assertEqual(table.get_orientation(), IBus.Orientation.HORIZONTAL)
        self.type_keys('2')
        self.assertEqual(self.commits, ['伟鑫'])
        self.engine.do_focus_out()
        self.engine.do_focus_in()
        self.assertEqual(registered[-1].get(1).get_state(), IBus.PropState.CHECKED)
        self.engine.do_property_activate(switch.get_key(), IBus.PropState.UNCHECKED)
        self.assertEqual(table.get_orientation(), IBus.Orientation.VERTICAL)

    def test_chinese_punctuation_switch(self):
        registered = []
        self.engine.register_properties = registered.append
        self.engine.do_focus_in()
        switch = registered[-1].get(2)
        self.assertEqual(switch.get_prop_type(), IBus.PropType.TOGGLE)
        self.assertEqual(switch.get_state(), IBus.PropState.UNCHECKED)
        self.assertFalse(self.key(IBus.KEY_period))
        self.type_keys('nihk')
        self.engine.do_property_activate(switch.get_key(), IBus.PropState.CHECKED)
        self.type_keys('.,')
        self.assertEqual(self.commits, ['你好。', '，'])
        self.engine.do_focus_out()
        self.engine.do_focus_in()
        self.assertEqual(registered[-1].get(2).get_state(), IBus.PropState.CHECKED)
        self.key(IBus.KEY_Shift_L)
        self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK)
        self.assertFalse(self.key(IBus.KEY_period))
        self.key(IBus.KEY_Shift_L)
        self.key(IBus.KEY_Shift_L, MOD.RELEASE_MASK)
        self.engine.do_property_activate(switch.get_key(), IBus.PropState.UNCHECKED)
        self.assertFalse(self.key(IBus.KEY_period))

    def test_full_buffer_starts_a_new_composition(self):
        self.type_keys('wouiyige' * 7 + 'nihk' + 'w')
        self.assertEqual(self.commits, ['我是一个' * 7 + '你好'])
        self.assertEqual(self.engine.composition.keys, 'w')

    def test_custom_interface(self):
        self.doCleanups()
        self.start(page_size=3, chinese_punctuation=True, horizontal_candidates=True)
        self.assertTrue(self.key(IBus.KEY_period))
        self.type_keys('wzxn')
        self.assertEqual(self.engine.table.get_orientation(), IBus.Orientation.HORIZONTAL)
        self.assertEqual(self.engine.table.get_number_of_candidates(), 45)
        expected = self.engine.table.get_candidate(4).get_text()
        self.type_keys('=2nihk.')
        self.assertEqual(self.commits, ['。', expected, '你好。'])

    def test_private_context(self):
        self.type_keys('ni')
        self.engine.do_set_content_type(IBus.InputPurpose.PASSWORD, 0)
        self.assertFalse(self.key(IBus.KEY_a))
        self.assertFalse(self.engine.composition.keys)
        self.engine.do_set_content_type(IBus.InputPurpose.FREE_FORM, IBus.InputHints.PRIVATE)
        self.assertFalse(self.key(IBus.KEY_period))
        self.assertFalse(self.commits)
