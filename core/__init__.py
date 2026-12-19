"""Standalone Natural Code and full pinyin decoders. No IBus or desktop dependencies."""

from .decoder import V10_REVISION, Decoder
from .pinyin import PinyinDecoder

__all__ = ['V10_REVISION', 'Decoder', 'PinyinDecoder']
