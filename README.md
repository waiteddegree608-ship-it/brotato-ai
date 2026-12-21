# Brotato AI · 土豆兄弟噩梦实测

Windows 上的纯视觉自动游玩实验。以游侠和弹弓为主，目标是单命通过噩梦第 20 波。**尚未通关**。本仓库保存最后一版控制器、分析工具和跨版本实测记录。

## 实测结果

[逐局结果](data/runs.csv) 中有 71 局正常结算，最高第 16 波，中位数第 11 波，3 局到达第 15 波。第 8 局超时，第 11 局续接后合并计数，第 73 局在第 2 波手动停止。最后一轮只完成了 7 局，波次为 9、11、11、12、11、11、11。各局使用的策略有变化，不能把这些数据当作最终版的独立评测。

- [构筑变化](data/builds.csv) 记录每次离店时识别到的属性，shop 为刚结束的波次。空值表示没有读数。
- [受击事件](data/hits.csv) 和 [控制循环性能](data/performance.csv) 来自自动日志。血量百分比和物体位置由画面估算，可能漏检或误识。早期版本缺少部分指标。
- [逐局复盘](docs/NIGHTLY_20261221.md) 记录策略变更、失败案例和未采用的方案。另见 [追猎与路线规划](docs/REVIEW_48.md) 和 [墙角突围](docs/REVIEW_51.md)。历史记录中的本地录像、临时脚本和备份未随仓库发布。

## 运行单局

实测环境为 Windows、Python 3.13、简体中文游戏界面。使用带 libx264 的 FFmpeg 并将其加入 PATH。自行启动原版游戏，窗口客户区设为 1280 × 800，停留在主菜单或战败结算页。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe cv_bot/window_run.py --probe
~~~

探测会保存窗口图像和两秒录像。确认画面正常后，以下命令会实际控制游戏并开始一局。

~~~powershell
.\.venv\Scripts\python.exe cv_bot/window_run.py --fresh
~~~

只运行一个实例。在启动它的终端按 Ctrl+C 停止。窗口可被遮挡，最小化会中断画面更新。后台入口使用 Windows Graphics Capture 和定向 PostMessage。请勿直接运行旧版 runner.py，它使用前台输入。没有自动续局或定时任务。

## 代码和复盘

- cv_bot/carbon_vision.py 识别角色、敌人、材料和弹道。carbon_planner.py 调用 carbon_routes.py、carbon_breakout.py 和 carbon_sweep.py 评估路线、突围和收集。
- cv_bot/carbon_shop.py 使用 OCR 处理升级、合成、锁定、刷新和存钱罐预算。
- 日志和录像分别写入 logs 和 recordings。trace51.py、hud58.py 和其他历史工具依赖原实验的编号日志及对应录像。若要分析自己的录像，请将单局终端输出保存为 UTF-8 的 logs/window_night01.txt，再运行 python trace51.py 1。保留输出末尾的日志和录像文件名。
- 已知问题包括追猎怪贴身时丢失跟踪、墙角重复改向、第 9 波材料积压和前期幸运不足。离线重放只能对比同一画面上的决策，无法推算改道后的真实战果。
