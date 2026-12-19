"""Run WeType on demand from IBus or register it temporarily for testing."""

import argparse

from .decoder import load
from .engine import Engine, IBus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--activate', action='store_true', help='临时注册后立即切换到 WeType')
    mode.add_argument('--ibus', action='store_true', help='由 IBus 组件管理器启动')
    args = parser.parse_args()
    IBus.init()
    bus = IBus.Bus.new()
    if not bus.is_connected():
        raise SystemExit('未连接到 IBus，请先启动 ibus-daemon。')

    load()
    factory = IBus.Factory.new(bus.get_connection())
    factory.add_engine('wetype', Engine)
    name = 'org.freedesktop.IBus.WeType'
    if args.ibus:
        # The daemon already knows the engine from ibus-wetype.xml.
        if bus.request_name(name, 0) != 1:  # DBUS_REQUEST_NAME_REPLY_PRIMARY_OWNER
            raise SystemExit('无法取得 WeType 的 IBus 服务名。')
    else:
        component = IBus.Component(name=name, description='WeType', version='0.1')
        component.add_engine(IBus.EngineDesc(name='wetype', longname='WeType 自然码', language='zh',
                                             layout='default', symbol='微'))
        if not bus.register_component(component):
            raise SystemExit('IBus 注册失败。')
    bus.connect('disconnected', lambda bus: IBus.quit())
    if args.activate:
        # Creating the engine requires this same GLib main loop.
        bus.set_global_engine_async('wetype', -1, None)
    print('WeType 已注册。', flush=True)
    IBus.main()


if __name__ == '__main__':
    main()
