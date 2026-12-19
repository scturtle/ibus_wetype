"""The IBus process shares one decoder across its input contexts."""

from functools import cache

from .config import settings
from .core import Decoder


@cache
def load():
    try:
        decoder = Decoder(settings().bundle)
    except FileNotFoundError as exc:
        raise SystemExit(f'找不到 {exc.filename}，请运行 ibus-wetype-download 或设置 WETYPE_BUNDLE。') from exc
    decoder.decode('nihk')  # Build lazy indexes before the first real key.
    return decoder
