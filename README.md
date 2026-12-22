# Siracusa AI｜让 AI 带铃兰打「卫戍协议：盟约」

一个会自己打《明日方舟》「卫戍协议：盟约」的 AI。单人规程等级 20，铃兰策略开局，走叙拉古，从选分队开始自己打一整局，目标是打满 15 回合，拿下隐秘核心。

在模拟引擎里它的胜率是 94.2%，搬到真实客户端还在打磨，[下面](#常见问题)有实话。

![AI 打最后一战](docs/images/demo.gif)

<sub>真实客户端里的一局通关录像，用的是早一版模型 X7，画面已加速。</sub>

## 它会做什么

- 自己逛商店，买牌、卖牌、刷新、冻结，决定什么时候花钱升级。
- 固定凑齐六名叙拉古，几乎每局都带迅捷。精准就看发牌了，三局里大约有两局会开。
- 给干员分装备，开铃兰的主动技能，摆好每个人的位置和朝向。
- 点完还会回头看一眼。漏了一次触控，或者拖了没生效，它会再试。

![控制台](docs/images/console.png)

打开控制台就能看着它打：场上站了谁，这一步想做什么、有几成把握，盟约叠到几层，哪一回合掉过血。

## 架构

![架构](docs/images/architecture.png)

**看局面**：只读模拟器进程的内存，拿到商店、棋盘和敌人信息。不用 OCR 认字，不注入，也不改游戏数据。

**想**：买卖模型 V23 是个小型注意力网络（三层 Transformer），给眼下能做的每个动作打分，挑分数最高的。用 CPU 就够了，一步只要几毫秒。摆位模型负责决定谁站哪格、朝哪边。

**动手**：和玩家一样，靠触控点击和拖动完成操作。

模型从 AlphaArk 的公开模型起步，在用 Rust 重写的模拟引擎里反复打，用强化学习（PPO）自己摸索。光最后一轮就打了 61 万局。

## 安装和使用

### 在真实客户端里跑

> **账号风险**
>
> 自动操作和读取模拟器内存可能违反游戏用户协议，账号可能被处罚。使用后果自负，建议别用大号。

需要 Windows、MuMu 模拟器（1920×1080）、Python 3.11 或更高版本、Node.js 和 Git。MuMu 装在非默认位置的话，把环境变量 `MUMU_ROOT` 指向安装目录。

1. 打开 PowerShell，下载仓库并进入 `live` 目录。

   ```powershell
   git clone https://github.com/JayziLi/siracusa-ai.git
   cd siracusa-ai\live
   ```

2. 安装依赖。第二条命令会自动下载上游项目、摆位打分模型、图标和干员头像。

   ```powershell
   pip install -r requirements.txt
   python setup_live.py
   ```

3. 跑一次离线自检。这一步不碰游戏，看到 `PASS` 就装好了。

   ```powershell
   .\OPS15_live.cmd check
   ```

4. 在 MuMu 里打开游戏，进入「卫戍协议」的个人独立模拟大厅。规程调到 20，清空自选编队。接下来选分组、选铃兰策略都交给 AI。

5. 运行下面的命令，在弹出的窗口里点「开始」。想停随时按 **F8**。

   ```powershell
   .\OPS15_live.cmd
   ```

### 只在模拟引擎里跑

不碰游戏，没有账号风险。需要 Windows、Python、Git 和 Rust。

1. 下载仓库（上面下过就不用再下，回到仓库根目录即可），安装 NumPy，运行准备脚本。

   ```powershell
   git clone https://github.com/JayziLi/siracusa-ai.git
   cd siracusa-ai
   pip install numpy
   python setup.py
   ```

2. 编译模拟引擎。

   ```powershell
   cd engine
   cargo build --release --bin ops15_env
   cd ..
   ```

3. 跑 64 局试试。

   ```powershell
   python play.py run --games 64
   ```

只想看现成战绩？不用装 Rust，装好 NumPy 后在仓库根目录运行 `python play.py check` 就行。

## 常见问题

**能打赢多少局？**

模拟引擎里打了 24,576 局它没见过的开局，胜率 **94.2%**，敌人强度按真实客户端里测到的数值设置。**这不是实机胜率。**

实机还在打磨。几版模型一共打完 15 局，过了 10 局。最新的 V23 打了 5 局，5 局都过了，剩下的生命是 20、6、13、1、7，有稳的，也有险的。最漂亮的一局没掉血，叙拉古叠到 707 层，大约 20 秒击破核心「胄」。局数还少，别当胜率看。

**跑的时候要看着吗？**

最好看着点。这 5 局里有 2 局中途断网，都是人工重连以后它才接着打完的。游戏要是退回了登录页，得自己点回对局里。窗口顶上出现黄条，就是它卡住了，去看一眼游戏画面。防卡死的几处新修复和这个黄条都只过了离线测试，实机里还没碰到过。

**最怕碰到哪个隐秘核心？**

「茧」和「鳍」。

**我的干员练度不一样，能用吗？**

可以试，但我们只在一个账号上跑过。模型是按那个账号的练度和技能训练的，配置写在 `live/config/` 里，差得越多，表现越没准。

## 致谢与许可

感谢 [AlphaArk](https://github.com/Archettto/alpha-ark) 和 [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 两个上游项目。

代码采用 GPL-3.0-or-later，模型权重和对局记录采用 CC BY-NC 4.0。游戏素材版权归原权利人，详见 [NOTICE.md](NOTICE.md)。

非官方同人作品，与鹰角网络、Yostar 无关，禁止盈利。
