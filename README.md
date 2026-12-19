# ibus-wetype

独立的 Python 自然码解码器和 IBus 前端。`core/` 基于 V10 `order-scatter`，不再导入上级目录的 Python 代码。只读取本地词库和模型，不启动 Wine，不经过 Rime，不读应用左文，不保存输入记录。支持持久安装，也可从源码临时注册。

## Ubuntu 24.04 桌面持久安装（推荐）

以**普通用户**执行，不要给整个脚本加 `sudo`：

```sh
git clone https://github.com/scturtle/ibus_wetype.git
cd ibus_wetype
./install.sh --add-source
```

脚本会安装缺失的 apt 依赖，创建独立的 Python 环境，下载并校验资源，预热解码器，再安装 IBus 组件。只有 apt 和系统组件文件操作需要 sudo。指定 `--add-source` 会把 WeType 追加到当前用户的 GNOME 输入源，保留已有顺序，不主动切换。脚本不改 Rime、系统默认输入框架或快捷键。

安装后**注销并重新登录**，按 Super+空格切换到 WeType。IBus 发现组件后会按需启动引擎，不需要手动运行 Python、保持终端开启或配置登录自启动。不要同时运行临时注册版。如果原先使用 Fcitx 等其他输入框架，需要先自行选用 IBus。持久注册及登录恢复仍需在实际桌面上确认。

- 不想自动修改 GNOME 输入源，或不是 GNOME 桌面：省略 `--add-source`。重新登录后，在“设置 → 键盘 → 输入源”中添加“中文 → WeType 自然码”；其他桌面可用 `ibus-setup`。
- 已有官方安装包时，追加 `--installer /path/to/WeTypeSetup_3.0.4.16_3.exe` 跳过客户端官方下载。已安装的匹配资源会被复用。
- 更新代码后重新运行同一条安装命令。Python 环境在 `~/.local/lib/ibus-wetype/`，不依赖原仓库位置。为避免重登录后失效，安装时忽略临时的 `WETYPE_BUNDLE`；如需持久自定义路径，请使用下文的 `config.toml`。
- 系统共享 `/usr/share/ibus/component/ibus-wetype.xml`，只启动登录用户自己目录下的引擎。其他用户也要各自运行安装脚本才能使用。遇到路径冲突不会覆盖其他组件。
- 排查：重新登录后运行 `ibus list-engine | grep wetype` 检查注册。如果有条目但启动失败，可执行 `~/.local/lib/ibus-wetype/bin/python -IB -c 'from ibus_wetype.decoder import load; load()'` 检查资源和依赖。

卸载前先切回其他输入法。在原仓库中运行：

```sh
./install.sh --uninstall
```

默认删除当前用户的专用 Python 环境、由脚本追加的 GNOME 输入源和匹配的系统组件描述。保留配置、词库和 apt 依赖。若其他用户也在使用，追加 `--keep-component` 保留共享 XML。手动添加的输入源需手动移除。卸载后注销并重新登录。

### Python 3.14：编译 cityhash 时缺少 Python.h

`cityhash 0.4.10` 没有适用于 CPython 3.14 的 Linux wheel。安装脚本在系统 Python 3.14 及以上会额外安装 `python3-dev` 和 `g++`。若使用旧脚本或手动安装，先执行 `sudo apt install python3-dev g++`，再重试原命令；无需删除虚拟环境。使用非系统 Python 时需安装与该解释器版本匹配的开发头文件。

## 仅安装 Python 包（临时注册）

在 Ubuntu 24.04 上进入含 `pyproject.toml` 的目录，用系统 Python 3.12 创建虚拟环境：

```sh
sudo apt install ibus python3-gi gir1.2-ibus-1.0 curl 7zip osslsigncode
uv venv --python /usr/bin/python3 --system-site-packages .venv
uv pip install --python .venv/bin/python .
.venv/bin/ibus-wetype-download
.venv/bin/ibus-wetype --activate
```

仅下载命令需要 curl、7-Zip 和 osslsigncode。启动输入法不会联网、安装 Windows 程序或写入系统组件目录。只用于 Python 解码时可省略系统的 IBus 和 GI 依赖。

## 开发和测试

在仓库根目录使用上节创建的虚拟环境，以可编辑模式安装本项目。测试使用私有 D-Bus，不切换桌面输入法。

```sh
uv pip install --python .venv/bin/python -e .
.venv/bin/ibus-wetype-download
.venv/bin/python -B -m unittest -v ibus_wetype.test_config ibus_wetype.test_core ibus_wetype.test_engine
```

省略 `--activate` 只注册，另开终端用 `ibus engine wetype` 切换。进程需保持运行。退出前先切回原输入法，再按 Ctrl+C。

## 资源与配置

运行 `ibus-wetype-download`（持久安装后位于 `~/.local/lib/ibus-wetype/bin/`）从腾讯官网下载 **Windows 3.0.4.16** 完整安装包，约 213 MiB。脚本先校验固定 SHA-256 和腾讯 Authenticode 签名，再用 7-Zip 仅提取 V10 使用的 12 个 `.bin` 和 `index.json`。逐文件校验后发布整个目录（约 187 MiB），删除临时安装包。不会执行 EXE，不随官网新版自动升级。若已下载同版本安装包，可离线运行：

```sh
ibus-wetype-download --installer /path/to/WeTypeSetup_3.0.4.16_3.exe
```

资源查找顺序如下，显式指定路径错误时不会静默改用其他目录：

1. 环境变量 `WETYPE_BUNDLE`，直接指向 `BuildIn` 目录。
2. `config.toml` 的 `[decoder].bundle`，支持 `~`，相对路径以配置文件所在目录为基准。
3. `$XDG_DATA_HOME/ibus-wetype/BuildIn/`，默认 `~/.local/share/ibus-wetype/BuildIn/`。
4. 用户资源目录不存在时，读取 `/usr/share/ibus-wetype/BuildIn/`。

下载命令只按前三项确定目标，不自动写系统目录。重复运行会校验并复用已有资源；目录非空且校验失败时拒绝覆盖。请先备份并移走旧目录，或指定新路径。安装包、词库和模型不随代码分发。

配置位于 `$XDG_CONFIG_HOME/ibus-wetype/config.toml`，默认是 `~/.config/ibus-wetype/config.toml`。下载成功后仅在文件不存在时创建；没有配置文件也能使用默认值。修改后重启输入法进程。

```toml
[decoder]
scheme = "zrm"           # 目前只支持自然码
max_candidates = 45      # 1–45，仅截取展示列表
# bundle = "/path/to/BuildIn"

[interface]
page_size = 5            # 1–9
chinese_punctuation = true
shift_toggle = true
```

目前不写用户词库或持久索引缓存，因此不创建 `user/` 和 `~/.cache/ibus-wetype/`。

## 默认按键

- 小写字母输入自然码，如 `nihk` → 你好，`wzxn` → 微信。
- 空格提交高亮项，数字 1–5 或点击选择本页候选。↑/↓ 移动，PageUp/PageDown 或 `-`/`=` 翻页。
- 退格删除一键，Esc 取消，Enter 提交原始编码。单击 Shift 切换中英，有组合串时先提交原始编码。
- 中文模式下 `,.?!;:()` 转中文标点。失焦清空组合；应用标记为密码、PIN 或私密的输入框直通。

## 独立解码 API

```python
from ibus_wetype.decoder import load

decoder = load()  # 按上述优先级查找资源；也可直接用 ibus_wetype.core.Decoder(path)
print(decoder.decode('nihk', limit=5))  # 你好、泥嚎、你号、拟好、倪浩

session = decoder.session()
for key in 'wzxn':
    session.advance(key)
    print(session.keys, session.candidates()[:5])
session.backspace()
session.clear()
```

一个 `Decoder` 加载一份资源，可创建多个独立的 `Session`，同一解释器上的推理应串行调用。输入为自然码小写字母。达到 60 键时 `advance()` 返回 `False` 且不改状态，批量 `decode()` 只处理前 60 键。

- `core/decoder.py` 负责资源初始化和候选汇总；`core/session.py` 管理按键、历史列和撤销。
- `core/graph.py`、`cursor.py`、`edges.py` 区分词条游标与 Beam 路径；`columns.py`、`beamheap.py`、`beamcut.py` 完成选宽和裁剪。
- `core/nnlm.py` 处理 GPT-2 推理和晋升，`handoff.py` 区分实际访问与去重预扫，`ltr.py`、`mixrank.py` 处理树预测和写回。
- `core/rank.py`、`four.py`、`prefixes.py` 负责整句、四键特例及前缀排序。前端不干预模型分数。

`test_core.py` 固定了旧 Python V10 七组键串所有前缀的候选列表摘要，验证顺序、数量以及退格和多会话隔离。这个对照不等于 Windows 客户端验收。

## 当前边界

`decoder.py` 在进程内共享词库和模型，逐键增量搜索。退格重放剩余前缀，长串可能有延迟。`engine.py` 只负责交互和展示，不重新排序。默认每页 5 项，最多 45 项；第 61 键先提交高亮项再开新串。选词后清空整串，尚不保留短候选未覆盖的编码。分页和上屏是本前端的行为，不代表原版 Windows 验收。
