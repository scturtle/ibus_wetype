"""Decoder checks that run without GI, IBus or the original research modules."""

import json
import unittest
from hashlib import sha256
from importlib.util import find_spec

from .config import Config, settings
from .decoder import load
from .download import JIANPIN

# SHA-256 of all prefix candidate lists, in input order.
# This checks the full order, including length and candidates beyond page one.
ZRM = {
    'nihk': 'ccbae6ae6b1aa64bf05dfb48fb3f7003141be044c4f45abbfc630ff8063c58d6',
    'gonz': 'f2d39240d9343f4a5774ff3845bdb824024f6b75b87aaba1b3c00b79679a86f6',
    'taqiu': '797f30858628e8cc0a4bec147de035cf1722ac6f87dae1296a1036b731831617',
    'vuviqd': '0dcce6f3d866a2aab9b5de6092be60982ce40b340aacd819ecdae3bf1bcc9980',
    'posexmzlxdbu': '973aaffb258814b68c4f1e56a8ad1b8fb8e68e7ff730e5b5f741b19de56af88d',
    'wouiyigevsgorf': '069300b4bde57b19cf7bbbbea8698a1cf388dbeac5a447cace1ab266b43f482c',
    'njfhrfbcuibufu': '6aebefa7a6fa363ede6b217f1f8d9d34ddeb85449524b3bbdc7e3ffd61ea9808',
}

PINYIN = {
    'weixin': 'bc49fcd8d23ce09924483ef32e98cb511322bf69d709a6187d1f33fb630d8af1',
    'wx': '111bb6dd0a5a230a746077672c761a3450f1b889c32022c2981c854f8c09e00d',
    'wxin': '5857bbed31ff3d253c8989121b45f19c439e49ec9ec309c18099066d2aae7569',
    'xian': '229b4c6ee2784756d6f65c19e67f996c7a735d0804e831c7f5fd5ad19a46f5c0',
    'fangan': '0d1a6aeb5e92b3c6fec4278ec2aab38b1a075ac1a8044f191489a1cf42e68b77',
    'wxfyu': '54b600095fcd8e4a83f241abd6c513553a1c788165a2c2a83cdeeabbaa738171',
    'chua': 'dd80de220ae1337b335b42381d5d513855097838dedd76de1949758cde5acf8e',
    'demobiao': 'f24d4d01f106fd016b318cc5512798b5157128e84c0a295a54ba082a9090eb67',
    'shishi': '619a98c069bf70a76ed73468f1df6605d2a01b73bb3f327a6e65b5f5498b4081',
    'lve': '11976f75186b57cb9a9a491f88111ba9f54425d7dbe5388de54c26f7cadd99d3',
    'nihaoshijie': 'cd3570d862c5a0090cc5f4fd6352c80d44320952cd1598223c8c77fb0e4601c1',
}


@unittest.skipUnless(find_spec('ai_edge_litert') and settings().bundle.is_dir(),
                     'requires LiteRT and WeType resources')
class DecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = load(Config(settings().bundle))
        if (settings().bundle / JIANPIN).is_file():
            cls.pinyin = load(Config(settings().bundle, scheme='pinyin'))

    def test_prefix_order(self):
        self.check_prefixes(self.decoder, ZRM)

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_pinyin(self):
        self.check_prefixes(self.pinyin, PINYIN)
        for keys in ('weixin', 'wx', 'weix', 'wxin'):
            self.assertEqual(self.pinyin.decode(keys, 1), ['微信'])

    def check_prefixes(self, decoder, reference):
        for keys, expected in reference.items():
            with self.subTest(keys=keys):
                session = decoder.session()
                lists = []
                for key in keys:
                    self.assertTrue(session.advance(key))
                    lists.append(session.candidates())
                digest = sha256(json.dumps(lists, ensure_ascii=False).encode()).hexdigest()
                self.assertEqual(digest, expected)
                self.assertEqual(decoder.decode(keys), lists[-1])
                self.assertEqual(session.candidates(5), lists[-1][:5])

    def test_prefix_coverage(self):
        session = self.decoder.session()
        for key in 'ybnaxxdlzode':
            session.advance(key)
        self.assertEqual(session.choices(3), [('有哪些带做的', 12), ('有哪些', 6), ('有那', 4)])
        self.assertIn(('有', 2), session.choices())
        for keys, expected in [('ei', ('E', 1)), ('elhk', ('El', 2)), ('elhk', ('elhk', 4))]:
            session.clear()
            for key in keys:
                session.advance(key)
            self.assertIn(expected, session.choices())

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_pinyin_coverage(self):
        for keys, word, end in [('wx', '微信', 2), ('weix', '微信', 4), ('weixin', '微信', 6),
                                ('xian', '西安', 4), ('shishi', '祘', 6), ('fangan', '放', 4),
                                ('nihaoshijie', '你哈', 4), ('nihaoshijie', '你好', 5)]:
            with self.subTest(keys=keys, word=word):
                session = self.pinyin.session()
                for key in keys:
                    session.advance(key)
                self.assertIn((word, end), session.choices())

    def test_interleaved_sessions_and_backspace(self):
        left, right = self.decoder.session(), self.decoder.session()
        for a, b in zip('wouiyigevsgorf', 'njfhrfbcuibufu', strict=True):
            left.advance(a)
            right.advance(b)
        expected = right.candidates()
        for _ in range(5):
            left.backspace()
            self.assertEqual(left.candidates(), self.decoder.decode(left.keys))
        left.clear()
        self.assertEqual(left.candidates(), [])
        self.assertEqual(right.candidates(), expected)

    @unittest.skipUnless((settings().bundle / JIANPIN).is_file(), 'requires the initials dictionary')
    def test_pinyin_backspace_and_retype(self):
        left, right = self.pinyin.session(), self.pinyin.session()
        for a, b in zip('weixin', 'fangan', strict=True):
            left.advance(a)
            right.advance(b)
        expected = right.candidates()
        for _ in range(3):
            self.assertTrue(left.backspace())
            self.assertEqual(left.candidates(), self.pinyin.decode(left.keys))
        for key in 'xiao':
            left.advance(key)
        self.assertEqual(left.candidates(), self.pinyin.decode('weixiao'))
        self.assertEqual(right.candidates(), expected)
        left.clear()
        self.assertFalse(left.backspace())
        self.assertEqual(left.candidates(), [])
        self.check_bounds(left)

    def test_input_bounds(self):
        self.check_bounds(self.decoder.session())

    def check_bounds(self, session):
        for key in ('', 'A', 'ab', '1'):
            with self.assertRaises(ValueError):
                session.advance(key)
        self.assertEqual(session.keys, '')
        for _ in range(60):
            self.assertTrue(session.advance('a'))
        self.assertFalse(session.advance('b'))
        self.assertEqual(session.keys, 'a' * 60)
        with self.assertRaises(ValueError):
            session.candidates(0)
