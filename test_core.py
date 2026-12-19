"""Decoder checks that run without GI, IBus or the original research modules."""

import json
import unittest
from hashlib import sha256
from importlib.util import find_spec

from .config import settings
from .core import Decoder
from .decoder import load

# SHA-256 of all prefix candidate lists from Python V10 order-scatter.
# This checks the full order, including length and candidates beyond page one.
REFERENCE = {
    'nihk': 'ccbae6ae6b1aa64bf05dfb48fb3f7003141be044c4f45abbfc630ff8063c58d6',
    'gonz': 'f2d39240d9343f4a5774ff3845bdb824024f6b75b87aaba1b3c00b79679a86f6',
    'taqiu': '797f30858628e8cc0a4bec147de035cf1722ac6f87dae1296a1036b731831617',
    'vuviqd': '0dcce6f3d866a2aab9b5de6092be60982ce40b340aacd819ecdae3bf1bcc9980',
    'posexmzlxdbu': '973aaffb258814b68c4f1e56a8ad1b8fb8e68e7ff730e5b5f741b19de56af88d',
    'wouiyigevsgorf': '069300b4bde57b19cf7bbbbea8698a1cf388dbeac5a447cace1ab266b43f482c',
    'njfhrfbcuibufu': '6aebefa7a6fa363ede6b217f1f8d9d34ddeb85449524b3bbdc7e3ffd61ea9808',
}


@unittest.skipUnless(find_spec('ai_edge_litert') and settings().bundle.is_dir(),
                     'requires LiteRT and WeType resources')
class DecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder: Decoder = load()

    def test_prefix_order(self):
        for keys, expected in REFERENCE.items():
            with self.subTest(keys=keys):
                session = self.decoder.session()
                lists = []
                for key in keys:
                    self.assertTrue(session.advance(key))
                    lists.append(session.candidates())
                digest = sha256(json.dumps(lists, ensure_ascii=False).encode()).hexdigest()
                self.assertEqual(digest, expected)
                self.assertEqual(self.decoder.decode(keys), lists[-1])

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

    def test_input_bounds(self):
        session = self.decoder.session()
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
