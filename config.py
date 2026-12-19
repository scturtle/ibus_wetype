"""Shared XDG paths and settings for the offline engine and resource installer."""

import os
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

SYSTEM_BUNDLE = Path('/usr/share/ibus-wetype/BuildIn')
TEMPLATE = """[decoder]
scheme = "zrm"
max_candidates = 45
# bundle = "/path/to/BuildIn"

[interface]
page_size = 5
chinese_punctuation = true
shift_toggle = true
"""


def _xdg(name, default):
    path = Path(os.environ.get(name, ''))
    return (path if path.is_absolute() else Path.home() / default) / 'ibus-wetype'


def config_path():
    return _xdg('XDG_CONFIG_HOME', '.config') / 'config.toml'


@dataclass(frozen=True)
class Config:
    bundle: Path
    max_candidates: int = 45
    page_size: int = 5
    chinese_punctuation: bool = True
    shift_toggle: bool = True


def _option(section, key, default, valid=None):
    value = section.pop(key, default)
    if type(value) is not type(default) or (valid is not None and value not in valid):
        raise ValueError(f'{key} 的值无效：{value!r}')
    return value


def read_config(*, install=False):
    path = config_path()
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        decoder = _option(data, 'decoder', {})
        interface = _option(data, 'interface', {})
        _option(decoder, 'scheme', 'zrm', ('zrm',))
        configured = _option(decoder, 'bundle', '')
        if override := os.environ.get('WETYPE_BUNDLE'):
            bundle = Path(override).expanduser()
        elif configured:
            bundle = path.parent / Path(configured).expanduser()
        else:
            bundle = _xdg('XDG_DATA_HOME', '.local/share') / 'BuildIn'
            if not install and not bundle.exists() and SYSTEM_BUNDLE.is_dir():
                bundle = SYSTEM_BUNDLE

        config = Config(
            bundle,
            _option(decoder, 'max_candidates', 45, range(1, 46)),
            _option(interface, 'page_size', 5, range(1, 10)),
            _option(interface, 'chinese_punctuation', True),
            _option(interface, 'shift_toggle', True),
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
