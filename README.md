# ibus-wetype

适用于 Linux IBus 的离线输入法，支持自然码双拼和全拼。

## 安装

在 Ubuntu 24.04 及以上的 GNOME 桌面，以普通用户运行：

```sh
git clone https://github.com/scturtle/ibus_wetype.git
cd ibus_wetype
./install.sh --add-source
```

脚本会自动安装依赖和词库，需要系统权限时会提示输入密码。

如果想手动添加输入源，安装时省略 `--add-source`，重新登录后在「设置 → 键盘 → 输入源」中添加「中文 → WeType」。

## 使用

- `空格` 确认高亮候选，`1`–`7` 选择本页候选。
- `↓` 或 `Ctrl+N` 高亮下一个候选，`↑` 或 `Ctrl+P` 高亮上一个候选。
- `-` / `=` 或 `PageUp` / `PageDown` 翻页。
- `Enter` 提交原始编码，`Esc` 取消输入。
- 单按 `Shift` 切换中英文。GNOME 右上角显示当前模式：中文为「微」，英文为「A」。

点击「微」或「A」可切换以下选项。开关即时生效，重启输入法后恢复配置文件中的设置：

- 「横排候选词」：开启时横排，默认竖排。
- 「中文标点」：默认关闭。开启后，中文模式下会把 `,`、`.` 等转换为 `，`、`。`，英文模式不受影响。

## 配置

编辑 `~/.config/ibus-wetype/config.toml`，重启输入法后生效。

- 自然码双拼（默认）：`scheme = "zrm"`，例如 `wzxn` 输入「微信」。
- 全拼：`scheme = "pinyin"`，也支持简拼和混拼，例如 `weixin`、`wx`、`weix` 都能输入「微信」。

```toml
[decoder]
scheme = "zrm"                 # zrm 自然码双拼，pinyin 全拼

[interface]
page_size = 7                  # 1–9
horizontal_candidates = false  # true 横排，false 竖排
chinese_punctuation = false
```

下载器和输入法统一使用用户数据目录 `~/.local/share/ibus-wetype/BuildIn/`。若系统设置了 `XDG_DATA_HOME`，则使用其下的 `ibus-wetype/BuildIn/`。

## 更新与卸载

在仓库目录中更新，脚本会补齐所需词库，保留已有配置：

```sh
git pull
./install.sh --add-source
```

卸载前先切换到其他输入法：

```sh
./install.sh --uninstall
```

卸载会保留配置、词库和模型。若其他用户也在使用，请加 `--keep-component` 保留共享的 IBus 组件。
