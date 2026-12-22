# 后台跑一局

先按[首页](../README.md)安装依赖。实测环境为 Windows、Brotato v1.2.0.7、简体中文、窗口客户区 1280 × 800。先手动启动游戏并检查按键设置。

1. 在仓库根目录用已装依赖的 Python 执行 `python cv_bot/window_run.py --probe`。它会保存 window_check.png 并测试两秒录像，不发操作。确认画面只包含游戏，人物、文字和边框完整。
2. 从菜单或战败结算页运行 `python cv_bot/window_run.py --profile ranger --fresh`。如果已经在战斗，去掉 --fresh，接管时可能缺少前面波次的面板状态。只开一个控制实例。
3. Windows Graphics Capture 抓取 Brotato 窗口，PostMessage 定向发送输入。可以遮挡窗口，保持游戏不最小化、不缩放、不切换全屏。不要同时手动控制。窗口模式仍共享 CPU、GPU 和音频。
4. 一局后退出。中途在运行终端按 Ctrl+C 停止，检查游戏是否已暂停。日志和录像在 logs 与 recordings 中，重新发布前先检查隐私。控制循环的计时原点与录像编码起点可能有偏差。

当前 runner.py 是供窗口驱动调用的模块。旧笔记中的独立运行器、前台输入、批量巡检及实验脚本不属于当前启动流程。
