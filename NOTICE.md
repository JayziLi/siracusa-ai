# NOTICE

本项目是玩家自制的非官方同人作品，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可。《明日方舟》及「卫戍协议」相关的名称、角色、文本与数据，版权归原权利人所有。

## 各部分的许可

| 内容 | 许可 |
|---|---|
| `engine/`、`training/`、`play.py`、`setup.py` | GPL-3.0-or-later，见 [LICENSE](LICENSE) |
| `engine/vendor/serde_json/` | MIT 或 Apache-2.0，见该目录的 `LICENSE-MIT`、`LICENSE-APACHE` |
| `model/`、`evidence/` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `data/`，以及 `setup.py` 下载的游戏数据和数值表 | 由游戏数据生成，不适用以上任何许可，版权归原权利人 |

## 来源和改动

- **AlphaArk**（https://github.com/Archettto/alpha-ark，作者 Archettto）
  - `engine/` 改自它的 `engine/`，提交 `393a6ca`，GPL-3.0-or-later。主要改动：加入铃兰开局和她的主动技能，规则对齐复刻版 v0.4.2，加入铃兰身前站位和不带自选的开关，新增常驻服务 `ops15_env` 和显卡推理，并做了提速。
  - `model/` 的权重由它的 econ-v0.3.0 微调而来，CC BY-NC 4.0。权重已经改动，并加入了铃兰技能的选择网络。
  - 站位模型 placement-v0.1.0 没有改动，由 `setup.py` 从它的 Release 下载，CC BY-NC 4.0。
- **Stronghold-Protocol**（https://github.com/sganggs/Stronghold-Protocol，GPL-3.0-or-later）：规则、数据格式和战斗模拟的来源，版本 v0.4.2，提交 `41776f6`。
- **serde_json** 1.0.154：只把 `preserve_order` 用的哈希换成了 `src/keyhash.rs`，测试和开发依赖没有带上。

## 使用限制

仅供学习交流与个人非商业使用，禁止任何形式的盈利，包括售卖、付费分发、收费服务和广告变现。本项目按现状提供，不提供任何担保，使用风险自负。

权利人如认为本项目侵犯其权益，请提交 Issue，我们会立即删除相关内容。
