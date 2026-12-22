# Brotato AI · 两次打到噩梦第 16 波

**一个从 Gemini 原型开始的《土豆兄弟》纯视觉实验。** 我们让程序看游戏窗口，自己走位、捡钱、选属性、合弹弓、逛商店。长期目标是让每个角色都能在噩梦难度单命打完 20 波，重新挑战次数为零。

![第 65 局第 16 波，视野缩小，右侧两枚弹丸逼近游侠](docs/frames/finale.jpg)

*第 65 局，倒计时 17 秒。三秒后，这场挑战结束了。*

| 已实测组合 | 最远到达 | 编号局中有战败结算 | 进入第 11 波 | 进入第 12 波 | 进入第 15 波 | 打完第 20 波 |
|---|---:|---:|---:|---:|---:|---:|
| 游侠 × 弹弓 | **16** | 71 | 44 | 8 | 3 | 0 |

第一局就打到第 16 波。随后我们折腾了几十局，直到第 65 局才追平它。把这段过程画出来，最显眼的是横在第 11 波的那条线。

![逐局到达波次，金色为第 1、58、65 局，绿色为其余突破第 11 波的局](docs/waves.svg)

横轴按实验编号排列，柱高为战败波次。第 8 局超时留空，第 11 局续接计一次，第 73 局人工停止。早期 Gemini 会话单列。图上每根柱子都能在[逐局表](data/runs.csv)找到。

### 两次战败，走了两条不同的路

| [第 1 局 · 事件记录](data/events/carbon_run_20261221_000008.jsonl) | [第 65 局 · 事件记录](data/events/carbon_run_20261221_205951.jsonl) |
|---|---|
| ![第 16 波剩 7 秒，头盔外星人，重新挑战 0](docs/frames/carbon_defeat_w16_20261221_000008.png) | ![第 16 波剩 14 秒，角盔壮怪，重新挑战 0](docs/frames/carbon_defeat_w16_20261221_205951.png) |
| 61 生命 · 8 甲 · 28 远伤 · 63% 攻速 · 5% 移速 | 47 生命 · 8 甲 · 21 远伤 · 50% 攻速 · 27% 移速 |

同一角色，移速差了 22 个百分点。高移速那局能更快穿过空隙，也更容易在转向失误后跑到墙边。我们回去逐帧看，才发现有时程序刚刚选出了出口，下一帧就亲手放弃了它。

**[阅读图文复盘 → 从第一局的意外高分，到第 72 局的 173 金](docs/RESEARCH.md)**

### 按兴趣往下读

| 想了解 | 从这里开始 |
|---|---|
| Gemini 交接时已经做到了什么 | [Carbon v17 交接手册](history/HANDOFF_FOR_GPT.md) · [原型、版本与候选代码](history/README.md) |
| 追猎怪、合成、锁卡和存钱罐怎么决策 | [算法拆解与可复用接口](docs/ALGORITHMS.md) |
| 攻速、护甲、幸运的实测表现 | [属性分组及 44 局底表](docs/RESULTS.md) · [数据口径](data/README.md) |
| 哪些修改被放弃了 | [逐局笔记](docs/NIGHTLY_20261221.md) · [第 48 局](docs/REVIEW_48.md) · [第 51 局](docs/REVIEW_51.md) |
| 接入另一个角色 | [协作指南与通关验收](CONTRIBUTING.md) |

### 先在本地看结果

在仓库根目录用 Python 3.13 运行。前两条只用标准库，不需要游戏或录像。

```sh
python research/report.py
python research/chart.py
```

### 运行一局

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
