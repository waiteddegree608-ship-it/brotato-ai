# Brotato AI

这是一个玩原版《土豆兄弟》的纯视觉脚本。它只看 1280 × 800 的游戏窗口。战斗时把画面缩到 640 × 400 认人、怪、弹道和地上的材料，在内部网格里算下一步往哪走，发按键。进了升级、开箱和商店界面就切 OCR 认简体中文，自己挑属性、合弹弓、锁卡、算存钱罐该留多少本金。

现在跑的是游侠配弹弓，噩梦难度，单命，不用重新挑战。最高打到第 16 波。打算先用游侠通关，再一个角色一个角色往下试。

![第 65 局第 16 波，视野缩小，右侧两枚弹丸逼近游侠](docs/frames/finale.jpg)

*第 65 局，离第 16 波结束还有 17 秒。三秒后就死了。*

盯着脚本打游戏挺折磨人的。有时候看它在弹幕里钻空子，觉得还像那么回事。过一会儿它又在第六波的一小块安全区里来回踱步，满地材料不去捡。

后来总算肯捡了。第 68 局打完第 10 波，揣着 899 块进商店，远程伤害才 6 点。它刷了两次，带着 528 块钱走了。

[翻了翻它的购物记录](docs/RESEARCH.md)，发现连我们写给它的两条省钱规则都在互相打架。

编号第 1 局就打到了第 16 波。往后再跑六十几局，才看清它平时到底能打到哪儿。

![逐局到达波次，金色为第 1、58、65 局，绿色为其余突破第 11 波的局](docs/waves.svg)

每根柱子是一局，柱高是战败波次。44 局进了第 11 波，只有 8 局活着出来。第 8 局超时留空，第 11 局续接算一次，第 73 局手动停掉了。早期试跑另存，没画进来。详见[逐局表](data/runs.csv)、[数据说明](data/README.md)和[第 11 波入场属性](docs/RESULTS.md)。

| 已实测组合 | 最远到达 | 编号局中有战败结算 | 进入第 11 波 | 进入第 12 波 | 进入第 15 波 | 打完第 20 波 |
|---|---:|---:|---:|---:|---:|---:|
| 游侠 × 弹弓 | **16** | 71 | 44 | 8 | 3 | 0 |

[算法说明](docs/ALGORITHMS.md)里有两段可以脱离游戏单独跑的例子，一段算合弹弓值不值，一段算商店还能不能刷。要换角色，可以从[协作指南](CONTRIBUTING.md)里的配置改起。

早期的[交接手册](history/HANDOFF_FOR_GPT.md)、[源码快照](history/README.md)和[逐局笔记](docs/NIGHTLY_20261221.md)也留着。第 [48](docs/REVIEW_48.md) 和 [51](docs/REVIEW_51.md) 局各写过一篇单独的复盘。

## 本地复算

在仓库根目录用 Python 3.13 运行。前两条只用标准库，不需要游戏或录像。

```sh
python research/report.py
python research/chart.py
```

## 运行一局

Windows、Steam 原版、简体中文界面、1280 × 800 客户区，另需 PATH 上能编码 libx264 的 FFmpeg。先看[窗口设置与停止方法](docs/BACKGROUND_RUN.md)。默认配置依赖已解锁的游侠、弹弓和噩梦入口。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe cv_bot/window_run.py --probe
```

确认抓图无误后，从游戏菜单运行下列命令。它会向游戏发送输入并录制这一局。

```powershell
.\.venv\Scripts\python.exe cv_bot/window_run.py --profile ranger --fresh
```

当前入口只读取窗口画面。历史目录保留了早期 Mod 探索，成绩统计排除了该路线。仓库不附游戏本体和整局视频。这里的截图来自实测，项目与游戏官方无隶属关系。
