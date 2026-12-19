# ibus-wetype

适用于 Linux IBus 的离线自然码双拼输入法。输入时不联网，不读取应用中的上下文，不保存输入记录。

## 安装

在 Ubuntu 24.04 及以上的 GNOME 桌面，以普通用户运行：

```sh
git clone https://github.com/scturtle/ibus_wetype.git
cd ibus_wetype
./install.sh --add-source
```

脚本会安装依赖，从腾讯官网下载并校验微信输入法 Windows 版安装包，只提取词库和模型，不运行安装包。需要系统权限时会提示输入密码。

安装后**注销并重新登录**，按 `Super + 空格` 切换到「WeType 自然码」。IBus 会自动启动引擎，无需保持终端开启。

如果想手动添加输入源，安装时省略 `--add-source`，重新登录后在「设置 → 键盘 → 输入源」中添加「中文 → WeType 自然码」。

## 使用

输入 `nihk` 得到「你好」，输入 `wzxn` 得到「微信」。

- `空格` 确认高亮候选，`1`–`5` 选择本页候选。
- `↑` / `↓` 移动高亮，`-` / `=` 或 `PageUp` / `PageDown` 翻页。
- `Enter` 提交原始编码，`Esc` 取消输入。
- 单按 `Shift` 切换中英文。

## 配置

编辑 `~/.config/ibus-wetype/config.toml`，重启输入法后生效：

```toml
[decoder]
scheme = "zrm"
max_candidates = 45       # 1–45
# bundle = "/path/to/BuildIn"

[interface]
page_size = 5             # 1–9
chinese_punctuation = true
shift_toggle = true
```

词库和模型默认保存在 `~/.local/share/ibus-wetype/BuildIn/`。

## 更新与卸载

在仓库目录中更新：

```sh
git pull
./install.sh --add-source
```

卸载前先切换到其他输入法：

```sh
./install.sh --uninstall
```

卸载会保留配置、词库和模型。若其他用户也在使用，请加 `--keep-component` 保留共享的 IBus 组件。
