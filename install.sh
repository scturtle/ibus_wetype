#!/usr/bin/env bash
# Ubuntu Desktop: shared IBus descriptor, per-user Python and data.
set -euo pipefail

usage() {
    echo '用法：install.sh [--add-source] [--installer FILE]'
    echo '      install.sh --uninstall [--keep-component]'
    echo '请用普通用户运行。--add-source 将 WeType 追加到当前用户的 GNOME 输入源。'
}

die() { echo "$*" >&2; exit 1; }

src=$(cd -- "$(dirname -- "$0")" && pwd)
venv=${HOME:?}/.local/lib/ibus-wetype
xml=/usr/share/ibus/component/ibus-wetype.xml
marker=$venv/.installed-by-ibus-wetype
add=false remove=false keep=false
download=()
while (($#)); do
    case $1 in
        --add-source) add=true ;;
        --installer) (($# >= 2)) || die '缺少安装包路径'; download=(--installer "$2"); shift ;;
        --uninstall) remove=true ;;
        --keep-component) keep=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
((EUID != 0)) || die '不要 sudo 运行整个脚本；需要系统权限时会单独调用 sudo。'
[[ ! -L $venv && ( ! -e $venv || -f $marker ) ]] || die "拒绝操作非本脚本创建的目录：$venv"

# Use the typed GNOME list, not string substitution on gsettings output.
source_list() {
    /usr/bin/python3 -I -B - "$1" "$venv/.gnome-source" <<'PY'
import sys
from pathlib import Path

from gi.repository import Gio, GLib

schema = 'org.gnome.desktop.input-sources'
if not Gio.SettingsSchemaSource.get_default().lookup(schema, True):
    sys.exit('未找到 GNOME 输入源设置，请通过桌面设置手动管理输入源。')
settings = Gio.Settings.new(schema)
current = settings.get_value('sources').unpack()
entry = ('ibus', 'wetype')
if sys.argv[1] == 'add':
    if not current:
        sys.exit('GNOME 输入源列表为空，请先在设置中添加键盘布局，再添加 WeType。')
    updated = current if entry in current else current + [entry]
else:
    updated = [item for item in current if item != entry]
if updated != current:
    if not settings.set_value('sources', GLib.Variant('a(ss)', updated)):
        sys.exit('GNOME 输入源不可写。')
    Gio.Settings.sync()
    if settings.get_value('sources').unpack() != updated:
        sys.exit('GNOME 未保存输入源设置，请手动检查。')
    if sys.argv[1] == 'add':
        Path(sys.argv[2]).touch()  # Only undo entries added by this script.
PY
}

# Accept earlier names, descriptions and layouts, but reject unrelated changes.
our_component() {
    cmp -s "$src/ibus-wetype.xml" <(sed \
        -e 's|<longname>WeType 自然码</longname>|<longname>WeType</longname>|' \
        -e 's|>Offline Natural Code input<|>Offline full pinyin and Natural Code input<|' \
        -e 's|>离线自然码双拼<|>离线全拼和自然码双拼<|' \
        -e 's|<layout>default</layout>|<layout>us</layout>|' "$xml")
}

if $remove; then
    [[ $add == false && ${#download[@]} == 0 ]] || die '卸载时不能指定安装选项。'
    [[ -f $marker ]] || die '当前用户没有通过此脚本安装 WeType。'
    if [[ -f $venv/.gnome-source ]]; then source_list remove; fi
    if ! $keep && [[ -e $xml ]]; then
        our_component || die "组件文件已更改，未删除。可用 --keep-component 保留 $xml"
        sudo rm -- "$xml"
    fi
    rm -rf -- "$venv"
    echo '已卸载。保留配置、词库及系统依赖，请注销后重新登录。'
    exit 0
fi
$keep && die '--keep-component 仅用于卸载。'
if [[ -e $xml || -L $xml ]]; then
    our_component || die "已有其他组件文件，未覆盖：$xml"
fi
/usr/bin/python3 -I -c 'import sys; sys.exit(sys.version_info < (3, 12))' || die '需要 Ubuntu 24.04 或更新版本的系统 Python 3.12+。'

packages=(ibus python3-gi gir1.2-ibus-1.0 python3-venv curl 7zip osslsigncode)
# cityhash 0.4.10 has no CPython 3.14 Linux wheel. pip builds its C++ extension.
if /usr/bin/python3 -I -c 'import sys; sys.exit(sys.version_info < (3, 14))'; then
    packages+=(python3-dev g++)
fi

missing=()
for pkg in "${packages[@]}"; do
    if [[ $(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null) != installed ]]; then
        missing+=("$pkg")
    fi
done
if ((${#missing[@]})); then sudo apt-get install -y "${missing[@]}"; fi

mkdir -p -- "$venv"
touch "$marker"
/usr/bin/python3 -m venv --system-site-packages "$venv"
python=$venv/bin/python
# Build outside the checkout. Never run pip or the resource downloader as root.
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -r -- "$src"/{core,*.py,pyproject.toml} "$tmp/"
"$python" -I -m pip install --disable-pip-version-check "$tmp"
"$python" -IB -m ibus_wetype.download "${download[@]}"
"$python" -IB -c 'from ibus_wetype.engine import Engine; from ibus_wetype.decoder import load; load()'
if ! cmp -s "$src/ibus-wetype.xml" "$xml"; then sudo install -m 0644 "$src/ibus-wetype.xml" "$xml"; fi
if $add; then source_list add; fi

echo 'WeType 安装完成。请注销并重新登录，之后由 IBus 按需启动，无需保持终端运行。'
if ! $add; then echo '在“设置 → 键盘 → 输入源”中添加“中文 → WeType”。'; fi
