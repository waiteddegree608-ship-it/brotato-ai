# 从一根柱子查回一整局

例如在 [runs.csv](runs.csv) 找到破纪录的第 `152` 局（噩梦第 18 波），再用 [sessions.csv](sessions.csv) 的 `night=152` 查到对应会话 [`carbon_run_20261226_162731.jsonl`](events/carbon_run_20261226_162731.jsonl)，即可按时间戳 `t` 检索全程每一次升级、商店买卡、追击横切与掉血前的轨迹快照。要核对第 11 波入场面板，查 [builds.csv](builds.csv) 的 `run=152, shop=10`。

| 文件 | 内容与口径说明 |
|---|---|
| [sessions.csv](sessions.csv) · [events/](events/) | **324** 个会话共 **302,059** 条脱敏 JSONL 事件，包含正式挑战、早期调试与中断局。所有事件均已剥离原始 OCR `text` 字段，仅保留结构化决策摘要。`night` 为空的会话不计入编号局统计。 |
| [runs.csv](runs.csv) | **191** 个编号实验局（其中 `#8` 超时、`#73` 与 `#74` 人工停止，其余 **188** 局均为完整战败结算局，组成实测统计分母）。 |
| [builds.csv](builds.csv) | **1,860** 条商店离店面板记录（生命、护甲、远伤、攻速、移速、吸血、幸运）。OCR 偶有单帧误读，缺失值留空不补零。 |
| [performance.csv](performance.csv) · [hits.csv](hits.csv) | **2,055** 条分波次控制帧率/P95 延迟记录，以及 **1,898** 条单次 `>=7%` 的显著掉血事件。控制循环 FPS 与游戏渲染帧率相互独立；连续接触伤害可能合并或漏记末次致死一击。 |
| [first47_incidents.csv](first47_incidents.csv) · [first47_waves.csv](first47_waves.csv) | 前 47 局事故分类与波次汇总，供早期问题溯源。 |
| [hud.csv](hud.csv) | `#58–72` 的 36,517 条高频 HUD 金币/袋中材料采样（约 12 Hz），用于校验材料折线收割效率。 |

在仓库根目录运行 `python research/report.py` 和 `python research/chart.py`，可直接从上述 CSV 重新生成[分组统计报告](../docs/RESULTS.md)和[逐局波次图](../docs/waves.svg)（由 `tests/test_data.py` 自动校验一致性）。整局 `.mp4` 录像体积较大未随仓库上传，不同局之间使用原版随机种子，未固定地图种子做对照。
