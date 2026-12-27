# 一起完成全角色噩梦挑战

当前默认配置为「游侠 × 弹弓」，纯视觉无重试实测最高抵达 **噩梦第 18 波**（倒计时 16 秒，累计 188 局有效结算）。欢迎提交视觉/避障改进、失败样本复盘或新角色策略配置，同时保留已有批次作为固定比较基线。

## 接入自己的策略

以下示例只组装策略配置，不启动游戏窗口。把预算或清路函数替换成自己的实现，即可复用其余视觉与控制模块：

```python
from dataclasses import replace
from functools import partial
from cv_bot.strategy import ranger
from cv_bot.carbon_planner import CarbonPlanner
from cv_bot.carbon_shop import CarbonShopBrain
from cv_bot.economy import ranger_budget
from cv_bot.weapons import slingshot_clear_time

def experiment():
    return replace(ranger(), name="游侠 · 离线对照",
                   planner=partial(CarbonPlanner, clear_time=slingshot_clear_time),
                   shop=partial(CarbonShopBrain, budget=ranger_budget))
```

1. 新角色单独建工厂函数。核对简体中文 `1280 × 800` 客户区下选角、起始武器与噩梦难度坐标，按真实点击顺序设置 `character`、`starting_weapons` 和 `difficulty`，验证菜单路径无误后再注册到 [`PROFILES`](cv_bot/strategy.py)。
2. 确认角色武器槽位数、武器池标签、伤害加成维度与特殊经济机制。非六槽角色（如独臂、多面手等）应提供独立的 `Shop` 实现；复用战斗视觉时，先确认角色外观或专属构筑物不会遮挡头顶血条定位。
3. 提交前运行 `python -m unittest discover -s tests`，为改动补充复现原问题的回归测试与反例检查，不要改写历史实验快照。
4. 记录结果时请一并说明角色、起始武器、代码提交号、难度、重试次数、各波到达情况及阵亡前数秒的关键动作，同时如实保留失败与中断样本，并剔除桌面通知与本机个人路径。

## 成绩认定标准

新接入配置先标为“已接入”，再登记实测最高到达波次。第 20 波结算页识别出胜利字样时仅记为 `victory_candidate`；只有在核验开局选角、噩梦难度（危险 5）、全程连续无接管实战且结算页 `使用重新挑战：0` 后，才正式登记为单命通关。

| 角色 | 起始武器 | 批次范围 | 完整局 / 中断或超时 | 过 11 / 到 15 / 到 18 | 完成 20 | 实测证据 |
|---|---|---|---|---|---|---|
| 游侠 | 弹弓 | `#1–72`（早期基线） | 71 / 2 | 8 / 3 / 0 | 0 | [阶段统计](docs/RESULTS.md) |
| 游侠 | 弹弓 | `#75–191`（道具百科 + `ml_evasion`） | 117 / 1 | 48 / 21 / 1 | 0 | [第 152 局 W18 证据](README.md) |

历史批次作为固定分母保留，新增实验按顺序追加新批次编号。仓库公开可读不等同于授权商业再分发，暂未指定开源许可证。
