"""The IBus process shares one decoder across its input contexts."""

from functools import cache

from .config import settings
from .core import Decoder, PinyinDecoder


def load(config=None):
    config = config or settings()
    return _load(config.bundle, config.scheme)


@cache
def _load(bundle, scheme):
    cls, warmup = {'zrm': (Decoder, 'nihk'), 'pinyin': (PinyinDecoder, 'nihao')}[scheme]
    try:
        decoder = cls(bundle)
    except FileNotFoundError as exc:
        raise SystemExit(f'找不到 {exc.filename}，请运行 ibus-wetype-download 安装词库和模型。') from exc
    decoder.decode(warmup)  # Build lazy indexes before the first real key.
    return decoder
