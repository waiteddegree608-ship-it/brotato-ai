# 从一个柱子查回一局

例如在 [runs.csv](runs.csv) 找到 65，再用 [sessions.csv](sessions.csv) 的 night 列查到 [对应事件](events/carbon_run_20261221_205951.jsonl)。按 t 检索附近动作。不同版本事件字段不同，部分记录没有时间戳。要解释第 11 波，查 [builds.csv](builds.csv) 的 run=65、shop=10。

| 文件 | 内容与限制 |
|---|---|
| [sessions.csv](sessions.csv) · [events](events/) | 203 个会话的 42,008 条 JSONL 事件，包含早期调试、续接和中断。已去掉原始 OCR text，保留决策摘要。空编号不加入编号局统计。 |
| [runs.csv](runs.csv) | 73 个编号。#8 超时、#73 停止、#11 续接。71 个战败结算为固定分母。 |
| [builds.csv](builds.csv) | 666 条商店属性。OCR 可能误读，未知值与数值零需区分。 |
| [performance.csv](performance.csv) · [hits.csv](hits.csv) | 744 条性能记录与 631 条明显血量下降。控制循环帧率与游戏渲染帧率有区别。血条下降可能聚合多次伤害或漏掉致死一击。 |
| [first47_incidents.csv](first47_incidents.csv) · [first47_waves.csv](first47_waves.csv) | 前期事故和波次汇总。历史录像或复盘图片引用仅作定位。 |
| [hud.csv](hud.csv) | #58–72 的 36,517 条 HUD 读数，约每秒 12 次采样。gold 是当前金额，bag 是袋中读数。 |

仓库根目录运行 `python research/report.py` 和 `python research/chart.py` 生成[分组报告](../docs/RESULTS.md)和[波次图](../docs/waves.svg)。脚本从 CSV 复算。整局录像、原始控制台日志与本机环境未随仓库公开，无法从这里重做全部图像识别。不同版本没有使用相同种子做随机对照。
