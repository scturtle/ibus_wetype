"""Isolated path resolution and resource installation, without network access."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import download
from .config import TEMPLATE, Config, config_path, read_config


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {'HOME': str(self.home)}, clear=True))

    def test_defaults(self):
        user = self.home / '.local/share/ibus-wetype/BuildIn'
        self.assertEqual(config_path(), self.home / '.config/ibus-wetype/config.toml')
        self.assertEqual(read_config(), Config(user))
        self.assertFalse(read_config().chinese_punctuation)
        self.assertFalse(user.exists())

    def test_xdg_and_legacy_decoder_options_ignored(self):
        os.environ.update(XDG_CONFIG_HOME=str(self.home / 'config'), XDG_DATA_HOME=str(self.home / 'data'))
        path = config_path()
        self.assertEqual(path, self.home / 'config/ibus-wetype/config.toml')
        path.parent.mkdir(parents=True)
        path.write_text(TEMPLATE)
        bundle = self.home / 'data/ibus-wetype/BuildIn'
        self.assertEqual(read_config(), Config(bundle))
        path.write_text('[decoder]\nbundle="resources"\nmax_candidates=8\n'
                        '[interface]\npage_size=3\nchinese_punctuation=true\n'
                        'horizontal_candidates=true')
        self.assertEqual(read_config(), Config(bundle, page_size=3, chinese_punctuation=True,
                                               horizontal_candidates=True))

    def test_legacy_shift_toggle_is_ignored(self):
        default = read_config()
        path = config_path()
        path.parent.mkdir(parents=True)
        path.write_text('[interface]\nshift_toggle=false')
        self.assertEqual(read_config(), default)

    def test_invalid_options(self):
        path = config_path()
        path.parent.mkdir(parents=True)
        for option in ('[decoder]\nscheme="other"', '[interface]\npage_size=0',
                       '[interface]\npage_size=10', '[interface]\nchinese_punctuation=0',
                       '[interface]\nhorizontal_candidates=1', '[interface]\npage_siz=5', '[broken'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, 'config.toml'):
                path.write_text(option)
                read_config()

    def test_existing_directory_is_not_overwritten(self):
        root = read_config().bundle
        root.mkdir(parents=True)
        index = root / 'index.json'
        index.write_text('existing data')
        with self.assertRaisesRegex(ValueError, '未覆盖'):
            download.install(root)
        self.assertEqual(index.read_text(), 'existing data')

    def test_invalid_installer_is_not_extracted(self):
        exe = self.home / 'bad.exe'
        exe.write_bytes(b'invalid')
        root = read_config().bundle
        with patch('shutil.which', return_value='/mock'), patch('subprocess.run') as run:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                download.install(root, exe)
            run.assert_not_called()
        self.assertFalse(root.exists())
        self.assertEqual(list(root.parent.iterdir()), [])
