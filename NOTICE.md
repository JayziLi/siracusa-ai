# NOTICE

本项目是玩家自制的非官方同人作品，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可。《明日方舟》及「卫戍协议」相关的名称、角色、文本与数据，版权归原权利人所有。

## 各部分的许可

| 内容 | 许可 |
|---|---|
| `engine/`、`training/`、`live/`（下面单列的除外）、`play.py`、`setup.py` | GPL-3.0-or-later，见 [LICENSE](LICENSE) |
| `engine/vendor/serde_json/` | MIT 或 Apache-2.0，见该目录的 `LICENSE-MIT`、`LICENSE-APACHE` |
| `model/`、`evidence/` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `data/`、`live/config/`，以及两个准备脚本下载的游戏数据、数值表、图标和干员头像 | 由游戏数据生成或取自游戏，不适用以上任何许可，版权归原权利人 |
| `live/` 里的 `ui_marks.json`、`squad_zero.png`、`submitting.png`、`digit_templates.npz` | 认界面用的小块模板，取自游戏画面，版权归原权利人 |
| `docs/images/demo.gif`、`docs/images/console.png` | 游戏画面录像和带干员头像的控制台截图，仅作说明用，画面和头像版权归原权利人 |

## 来源和改动

- **AlphaArk**（https://github.com/Archettto/alpha-ark，作者 Archettto）
  - `engine/` 改自它的 `engine/`，提交 `393a6ca`，GPL-3.0-or-later。主要改动：加入铃兰开局和她的主动技能，规则对齐复刻版 v0.4.2，加入铃兰身前站位和不带自选的开关，新增常驻服务 `ops15_env` 和显卡推理，并做了提速；加入变形者集群开局、指定自选干员的开关和复刻版 v0.4.2 的莫菲丝。
  - `model/siracusa-v23.*` 由它的 econ-v0.3.0 微调而来，加入了铃兰技能的选择网络，CC BY-NC 4.0。
  - `model/victoria-v1.*` 同样由它的 econ-v0.3.0 微调而来，CC BY-NC 4.0。
  - `model/placement/` 里的四份摆位权重由它的 placement-v0.1.0 微调而来，CC BY-NC 4.0。`.pt` 和 `.genrs` 是同一份权重的两种格式。
  - `live/` 运行时直接调用它的代码和 placement-scorer-v0.1.0，由 `live/setup_live.py` 下载，没有改动。
- **Stronghold-Protocol**（https://github.com/sganggs/Stronghold-Protocol，GPL-3.0-or-later）：规则、数据格式和战斗模拟的来源，版本 v0.4.2，提交 `41776f6`。`live/v042.patch` 是我们对它的改动，同为 GPL-3.0-or-later。
- **serde_json** 1.0.154：只把 `preserve_order` 用的哈希换成了 `src/keyhash.rs`，测试和开发依赖没有带上。

## 使用限制

仅供学习交流与个人非商业使用，禁止任何形式的盈利，包括售卖、付费分发、收费服务和广告变现。本项目按现状提供，不提供任何担保，使用风险自负。

`live/` 会自动操作游戏，并以只读方式读取模拟器进程的内存，不修改游戏数据和文件，也不注入代码。这类做法可能违反游戏的用户协议，账号可能因此受到处罚，后果由使用者承担。

权利人如认为本项目侵犯其权益，请提交 Issue，我们会立即删除相关内容。
