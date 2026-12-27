# 从像素到按键

[长文复盘](RESEARCH.md) · [策略接口](../cv_bot/strategy.py) · [道具百科](../cv_bot/item_db.py) · [神经避障](../ml_evasion/) · [离线单测](../tests/)

```mermaid
flowchart TD
  W["游戏窗口 1280 × 800 (WGC 零焦点采集)"] --> R{当前画面}
  R -->|战斗 640 × 400| V["视觉感知与光流跨帧追踪"]
  R -->|升级、宝箱、商店| O["RapidOCR 与卡面/锁图标定位"]
  O --> D["236 件全道具百科 + 非极端凸边际效用"]
  D --> M["六槽弹弓阶梯合成比较"]
  D --> B["存钱罐动态保留与刷新预算"]
  M --> C["购买、合成、拿取/回收/禁用或出发"]
  B --> C
  C -->|离店面板、击退与武器阶级| P["精确射程与清路时间(TTK)估算"]
  V -->|320 × 200 距离场 + 空间掉落/果子记忆| P
  P --> F["142 维时空特征 + 0.20..0.36s 硬安全掩码"]
  F --> E["C8 旋转等变神经/进化三模型集成 (ml_evasion)"]
  E -->|无焦点 PostMessage 发送第一步| W
  C -->|单次点击后重采样核验| W
```

## 战斗中的双层控制：硬安全掩码 + $C_8$ 旋转等变策略

[感知模块](../cv_bot/carbon_vision.py)以 45–52 FPS 接收 `640 × 400` 画面和上一条运动指令，实时输出玩家坐标、怪物距离变换场（`enemy_edt`）、弹道与激光场（`bullet_edt` / `slash_beam_grid`）、冲刺速度矢量（`chargers_g`）、精英/Boss 追踪（`elites_g`）、外星果子（`fruits`）、孵化蛋（`eggs_g`）、搜刮者（`looters_g`）以及经地面特征光流补偿的跨视野掉落记忆。

[规划器](../cv_bot/carbon_planner.py)与[神经避障模块](../ml_evasion/)在 `320 × 200` 网格上协同决策（注意网格坐标与 `1280 × 800` 商店点击坐标比例为 `1 : 4`）：

| 层级与模块 | 计算内容与时间尺度 | 解决的核心问题 |
|---|---|---|
| [时空特征与硬安全掩码](../ml_evasion/features.py) | 16 扇区多频段距离射线 + 8 方向 `0.20–0.36 s` 时空净空 + TTK 火力清路判定 | 硬屏蔽必撞弹丸、激光核、冲刺轨迹、追猎怪截击点与怪海肉球死路的方向 |
| [$C_8$ 旋转等变变换](../ml_evasion/equivariant_features.py) | `142` 维全局特征 $\rightarrow$ `(8, 48)` 动作局部坐标系张量 | 消除八个罗盘方向的样本偏置，让任一方向习得的避障几何自动泛化至全方向 |
| [纯 NumPy 三模型集成](../ml_evasion/neural_planner.py) | `eq_es`（LayerNorm-MLP）+ `eq_ppo`（掩码策略网络）+ `eq_neat`（拓扑进化 DAG），单帧 `< 0.15 ms` | 在所有未屏蔽安全方向中综合权衡远期开阔度、刷怪圈规避、吃果子与捡材料路线 |
| [角落突围与折线收集](../cv_bot/carbon_breakout.py) | `1.44 s` 双墙镜头补偿突围 + `0.36 s + 0.84 s` 折线进出收割（[`carbon_sweep.py`](../cv_bot/carbon_sweep.py)） | 避免在墙角每帧摇摆走不出死角，或为捡一颗材料冲进无出口包围圈 |

程序每帧重新计算并只发送当前第一步按键。清路模型结合当前精确武器阶梯（`_t1.._t4`）、远程伤害、百分比伤害、攻速、暴击率与净击退估算正面挡路怪物的击杀耗时，不读取游戏内部真实怪物血量。

## 从 236 件全道具百科到六个弹弓槽

[商店与宝箱大脑](../cv_bot/carbon_shop.py)将 OCR 文字按卡槽分列，配合 [`item_db.py`](../cv_bot/item_db.py) 录入的 236 件官方简中道具词条（含基础属性、独特被动估值与禁用标记）执行差异化决策：
- **宝箱（发现道具）**：正收益直接**拿取**；低收益或负向污染项**回收**换材料；纯工程学/近战等污染后续商店卡池的道具执行 `0.52 s` 长按**禁用并回收**。
- **商店与升级**：采用平滑凸边际效用曲线与动态欠债恢复加成，严格考核每金币性价比（`pts/gold`），在第 5–19 波保护深负幸运，在商店购买端限制净击退 `net_kb >= -5` 防止负击退吸怪，并对「鱼饵」「触手」等高条件道具实施战力准入门控。锁卡状态由锁按钮像素亮度与右侧锁头图标双重校验。

[合成函数](../cv_bot/weapons.py)专门处理六槽已满时的同阶阶梯升阶。令 $V(t)$ 表示一把 $t$ 阶弹弓的输出估值，$s$ 是商店在售阶级，$t$ 是库存里能凑成一对的阶级：

- 直接买同阶合成的净增量为 $V(s+1) - V(s)$。
- 先合库存一对再买新武器的净增量为 $V(t+1) + V(s) - 2V(t)$（须先确认价格已知、余额充足且该阶级未在当店合成失败）。
- 比较两种增量并保留平手防抖阈值，维持 `全白 → 全蓝 → 全紫 → 红武` 的平滑火力阶梯。

无需 Windows、OCR 或游戏，可在仓库根目录直接用 Python 复算合成、预算与旋转等变推理：

```python
import numpy as np
from cv_bot.weapons import choose_merge, slingshot_value
from cv_bot.economy import ranger_budget
from ml_evasion.neural_planner import NeuralEvasionBrain

def value(tier):
    return slingshot_value(tier, ranged=15)

print(choose_merge({2: 1, 3: 5}, 1, value, gold=173, price=60))
print(choose_merge({2: 6}, 3, value, gold=488, price=138))

stats = dict(最大生命值=32, 护甲=9, 远程伤害=15, 攻击速度=45, 速度=0, 生命窃取=4)
bank = {}
for gold in (499, 173):
    print(ranger_budget(bank, True, 10, stats, 6, gold))

brain = NeuralEvasionBrain(mode="champion")
print("Chosen compass action:", brain.act_from_obs(np.zeros(142, dtype=np.float32), np.ones(9, dtype=np.float32)))
```

## 为什么存钱罐需要记忆与紧急泄洪

[预算模块](../cv_bot/economy.py)把每店首次识别到的余额记为 `opening`，离店结余记为 `left`。常规保留本金取「上次结余 + 20% 预计利息」「本店初始余额的 55%」和「55 金」三者最大值，再受阶段上限约束；第 16 至 19 店的保留上限依次递减为 `420 → 275 → 140 → 0`，确保决战前把全部存款转化为面板战力。若第 10、11、14–18 店前检出生命、移速、护甲或回复硬缺口，自动压低保留额放行刷新搜卡。

## 模块边界与复用方式

| 模块边界 | 生命周期 | 替换与扩展方式 |
|---|---|---|
| [`Strategy`](../cv_bot/strategy.py) | 开局选择一个角色配置 | 角色坐标、起始武器点击序列、难度坐标与三个组件工厂 |
| `Vision` / `Planner` | 每波重建实例 | 实现同名协议，换波自动清空上一波轨迹与突围锚点 |
| `Shop` | 整局延续状态 | 替换整体或注入预算回调，新局开始时调用 `reset_run()` 清空锁位与存款 |
| [`runner`](../cv_bot/runner.py) | 单局闭环 | 接收窗口驱动和 `Strategy` 配置，驱动状态切换、防卡死看门狗与 JSONL 日志 |
| [`window_run`](../cv_bot/window_run.py) | 进程级采集与输入 | 负责 WGC 无焦点抓图、`PostMessage` 键鼠输入与 FFmpeg 录像，单测可注入 Mock 替身 |

当前商店的弹弓偏好和六槽假设针对游侠定制，接入其他角色请先阅读[协作与扩展指南](../CONTRIBUTING.md)。
