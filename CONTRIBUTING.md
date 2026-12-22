# 一起完成全角色噩梦挑战

当前可运行的配置只有游侠 × 弹弓，纪录为抵达第 16 波。欢迎提交单一模块、失败样本和新角色。先保留旧角色作为比较基线。

## 接入自己的策略

以下示例只组装配置，不启动窗口。把预算和清路函数换成自己的实现，就能沿用其余模块。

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

1. 新角色单独建工厂。检查简中 1280 × 800 下选角、武器和难度坐标，按真实点击顺序设置 character、starting_weapons 和 difficulty。新增菜单路径验证后再注册到 [PROFILES](cv_bot/strategy.py)。
2. 确认角色槽位数、武器种类、伤害缩放和特殊经济。不同槽数应提供自己的 Shop 实现。沿用感知时先验证角色外观是否干扰定位。
3. 先跑 `python -m unittest discover -s tests`，为修改增加一个能复现原问题的用例和一个不应改变的反例。不要改写历史实验的原始快照。
4. 提交时注明角色、初始武器、游戏版本、策略提交号、难度、重试数、各波到达情况和失败前几秒的动作。请同时报告失败和中断，隐藏桌面通知和本机路径。

## 成绩怎么认定

先标为“已接入”，再记录最高到达波次。第 20 波出现胜利文字只能产生 victory_candidate。核对开局角色、噩梦选择、连续实战和结算重试数为零后，才把该角色登记为单命通关。可用下面这行作为新记录的起点。

| 角色 | 起始武器 | 版本 / 提交 | 完整局 / 中断 | 过 11 / 到 15 / 到 18 | 完成 20 | 结算证据 |
|---|---|---|---|---|---|---|
| 游侠 | 弹弓 | 历史多版本 | 71 / 2 | 8 / 3 / 0 | 0 | [历史证据](README.md) |

历史集是固定基线。后续实验另建批次，避免修改旧分母。公开可读不等同于已授权再分发，仓库暂未指定开源许可证。
