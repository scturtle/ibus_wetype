"""Shared XDG paths and settings for the offline engine and resource installer."""

import os
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DEFAULT_PAGE_SIZE = 7
TEMPLATE = f"""[decoder]
scheme = "zrm"  # zrm 自然码双拼，pinyin 全拼

[interface]
page_size = {DEFAULT_PAGE_SIZE}
horizontal_candidates = false  # true 横排，false 竖排
chinese_punctuation = false
"""


def _xdg(name, default):
    path = Path(os.environ.get(name, ''))
    return (path if path.is_absolute() else Path.home() / default) / 'ibus-wetype'


def config_path():
    return _xdg('XDG_CONFIG_HOME', '.config') / 'config.toml'


@dataclass(frozen=True)
class Config:
    bundle: Path
    page_size: int = DEFAULT_PAGE_SIZE
    chinese_punctuation: bool = False
    horizontal_candidates: bool = False
    scheme: str = 'zrm'


def _option(section, key, default, valid=None):
    value = section.pop(key, default)
    if type(value) is not type(default) or (valid is not None and value not in valid):
        raise ValueError(f'{key} 的值无效：{value!r}')
    return value


def read_config():
    path = config_path()
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        decoder = _option(data, 'decoder', {})
        interface = _option(data, 'interface', {})
        # Ignore retired options in existing configurations.
        interface.pop('shift_toggle', None)
        decoder.pop('bundle', None)
        decoder.pop('max_candidates', None)

        config = Config(
            _xdg('XDG_DATA_HOME', '.local/share') / 'BuildIn',
            _option(interface, 'page_size', DEFAULT_PAGE_SIZE, range(1, 10)),
            _option(interface, 'chinese_punctuation', False),
            _option(interface, 'horizontal_candidates', False),
            scheme=_option(decoder, 'scheme', 'zrm', ('zrm', 'pinyin')),
        )
        if unknown := data.keys() | decoder.keys() | interface.keys():
            raise ValueError(f'未知配置项：{", ".join(sorted(unknown))}')
        return config
    except (ValueError, OSError) as exc:
        raise ValueError(f'{path}: {exc}') from exc


@cache
def settings():
    try:
        return read_config()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
