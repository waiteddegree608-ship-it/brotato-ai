# 从原型到第 73 局

[NeCat 原型](necat/) 使用 Godot 桥接和 OBS 雷达，单独存档，未纳入纯视觉成绩。保留原设计说明，未附安装器、构建产物或游戏文件。[初期视觉模块](early-cv/) 展示了从颜色定位到 OCR 与移动控制的分工。接着是 [Gemini 的 Carbon v17 交接记录](HANDOFF_FOR_GPT.md) 和 [交接时留存的核心源码](snapshots/handoff/)。

## 如何阅读这段历史

下面是按备份目录整理的 **69 组、248 份 Python 文件**，按 SHA-256 去重后共 150 份。提交时间表示归档时间。项目原来没有 Git 历史，未补造原开发日期。v2 至 v4 是接手阶段的目录名，和交接文档中的 Carbon 版本号分开看。nightNN 通常是第 NN 局后修改前的备份及候选代码，具体实装情况看[逐局笔记](../docs/NIGHTLY_20261221.md)。没有独立源码的局只保留日志和笔记。相邻目录可能保存不同模块，不能当成可直接运行的完整发行版。

按模块追踪可查 [文件指纹索引](manifest.csv)。trial、candidate 等包含放弃的方案。[实验脚本](experiments/) 中有会写入代码或操作窗口的历史工具，请先阅读源码，不要批量执行。运行当前版请回到[项目首页](../README.md)。

| 档案 | 文件数 | 模块 | 归档提交 |
|---|---:|---|---|
| [handoff](snapshots/handoff/) | 7 | `bench_candidate`, `candidate_vision`, `carbon_planner`, `carbon_shop`, `carbon_vision`, `check_game`, `runner` | [66d4f1c](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/66d4f1ccfd79ae2a435a7e30d214c510785b268b) |
| [v2](snapshots/v2/) | 3 | `carbon_planner`, `carbon_shop`, `runner` | [e779c80](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/e779c80c1b6a140b77ce1efc5fffddb38546b8b1) |
| [v3](snapshots/v3/) | 4 | `carbon_planner`, `carbon_shop`, `carbon_vision`, `runner` | [0e03b38](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/0e03b3862424c702d884f427a331c4edbc53a4bd) |
| [v4](snapshots/v4/) | 2 | `carbon_planner`, `window_run` | [78e32ec](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/78e32ec221cc4e3e00453a870aef6dc799d854ff) |
| [review232010](snapshots/review232010/) | 1 | `carbon_shop` | [8ad79c7](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/8ad79c7563a748d0f5c188d2daa515d1c696ef2b) |
| [review233147](snapshots/review233147/) | 1 | `carbon_planner` | [b8110fa](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/b8110fa9bff0115ee7cfdb969050474808df0776) |
| [review234650](snapshots/review234650/) | 3 | `carbon_planner`, `carbon_shop`, `runner` | [e80d566](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/e80d566e79e45fcf6d57a6c1671806a24616a509) |
| [experiments8](snapshots/experiments8/) | 8 | `arrow`, `bank_patch`, `clickbg`, `debug8`, `debug_red`, `hover`, `patch8`, `tune8` | [f0ebba6](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f0ebba64f783b57e3ab95cc17d90d8429e4107e1) |
| [night01](snapshots/night01/) | 1 | `carbon_planner` | [21f61b9](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/21f61b964ac4583b4a92419d62199984c3b3a160) |
| [night03](snapshots/night03/) | 1 | `carbon_vision` | [40db29e](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/40db29eed625177558145533fb237b6dc3d42d7c) |
| [night04](snapshots/night04/) | 1 | `carbon_shop` | [4e50ded](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/4e50ded6984218804eab33cd094eb26f6b6106ae) |
| [night06](snapshots/night06/) | 1 | `carbon_shop` | [efa255d](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/efa255d04d7899a04e4273a98cbb1732b9624e42) |
| [night07](snapshots/night07/) | 2 | `carbon_planner`, `lag_trial` | [7f1fe7d](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/7f1fe7d243575dcfb0def18176772625901793e3) |
| [night08](snapshots/night08/) | 1 | `window_run` | [1a87ed0](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/1a87ed0c46871806a7e6a6272966a99d54c6dc4c) |
| [night09](snapshots/night09/) | 1 | `carbon_shop` | [306e373](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/306e373edbd6d2f8b7fd12de88fa3b7476fc999e) |
| [night10](snapshots/night10/) | 1 | `window_run` | [3b9894a](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/3b9894a08e03949d5b6353a2324cb41ebe546ae7) |
| [night11](snapshots/night11/) | 2 | `carbon_planner`, `exit_trial` | [cb38210](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/cb38210c9a9f2b7fdcde9d4f44e042c9f0225b22) |
| [night12](snapshots/night12/) | 2 | `carbon_vision`, `dash_trial` | [87bae54](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/87bae5461612ca390d2eb6d7039688ca156c16c0) |
| [night13](snapshots/night13/) | 1 | `carbon_planner` | [38bd414](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/38bd41417124e62b2d37ef7358255bad84b560b5) |
| [night14](snapshots/night14/) | 2 | `carbon_planner`, `projectile_trial` | [05e7a0d](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/05e7a0ddc77b24875bd1c0dd2e76e124b7541990) |
| [night15](snapshots/night15/) | 2 | `carbon_planner`, `side_trial` | [7f26fd0](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/7f26fd00a764f11db2b7cfa3a55a04c3334b9217) |
| [night16](snapshots/night16/) | 2 | `carbon_planner`, `cross_trial` | [0549588](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/054958887a43198deacddb2ff9f2dc9307445ae7) |
| [night17](snapshots/night17/) | 1 | `carbon_vision` | [451b1dd](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/451b1ddf84714d21050c7856490ae6b38d8d8ea6) |
| [night18](snapshots/night18/) | 1 | `carbon_shop` | [55c745e](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/55c745e88d7478304884e418c53c47e6692b085f) |
| [night19](snapshots/night19/) | 2 | `carbon_planner`, `space_trial` | [1ac2cbe](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/1ac2cbed6c10b27cfe39119bdfa59bb1161488b1) |
| [night20](snapshots/night20/) | 1 | `runner` | [3d93495](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/3d93495da32ce83396b3b931dc94ecf6dda00887) |
| [night21](snapshots/night21/) | 2 | `carbon_planner`, `trial` | [cb3da25](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/cb3da25ec25e823d90b0fb60171ad5d4bef958a6) |
| [night22](snapshots/night22/) | 3 | `carbon_vision`, `debug`, `trial` | [abf4d76](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/abf4d76ebd501deab12936ad90e5da8376549782) |
| [night23](snapshots/night23/) | 2 | `carbon_planner`, `trial` | [8191bfd](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/8191bfd6408ff1c3006ff6fae2de709ecb31974f) |
| [night24](snapshots/night24/) | 2 | `carbon_planner`, `trial` | [b58f608](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/b58f6084a94fafa169f55bef48b94f7067cd5c34) |
| [night25](snapshots/night25/) | 3 | `carbon_planner`, `safe`, `trial` | [f8434ee](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f8434eedfdef4791bc35971465f4495ead3c925c) |
| [night26](snapshots/night26/) | 4 | `carbon_planner`, `debug`, `hold`, `trial` | [f353b4c](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f353b4c11e1174450eab8a630807a8f2ad675498) |
| [night29](snapshots/night29/) | 2 | `carbon_shop`, `trial` | [a9c6b5f](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/a9c6b5fcecd03ed291c63956846372d2fd259688) |
| [night30](snapshots/night30/) | 2 | `carbon_planner`, `trial` | [9f5ca9f](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/9f5ca9fe39d57132fac365a8e2637f63cace73c3) |
| [night31](snapshots/night31/) | 2 | `carbon_shop`, `trial` | [5218353](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/5218353417220ed0b4470614908a0126fb2a64ad) |
| [night32](snapshots/night32/) | 2 | `carbon_shop`, `trial` | [9703fe1](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/9703fe1d422f7c614529905e3d2fb6b1ba0fbad0) |
| [night34](snapshots/night34/) | 7 | `candidate`, `carbon_planner`, `carbon_vision`, `new_runner`, `runner`, `v1`, `vision` | [e5219a3](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/e5219a36947762259db23c0bb05a8cf9c10aa97f) |
| [night37](snapshots/night37/) | 2 | `carbon_planner`, `trial` | [e7d238a](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/e7d238adc3c00b9ecfd441e60f0b19d8214b31d9) |
| [night38](snapshots/night38/) | 2 | `carbon_shop`, `trial` | [660d1e9](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/660d1e90d310e3d8f8d47a808d2a936c7a3afb39) |
| [night39](snapshots/night39/) | 2 | `carbon_planner`, `trial` | [a9c7e96](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/a9c7e96a0fc8983060e0a82891904bc1e307b22b) |
| [night40](snapshots/night40/) | 3 | `carbon_planner`, `carbon_vision`, `trial` | [16256e2](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/16256e2972f2f489f1dc07ed14bc2f6167099b77) |
| [night41](snapshots/night41/) | 2 | `carbon_planner`, `trial` | [cd7267a](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/cd7267aed2ed756a2a96c11c8e8ea184f983c3d6) |
| [night42](snapshots/night42/) | 4 | `carbon_planner`, `carbon_shop`, `runner`, `trial` | [f744d6b](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f744d6bc1e962332e5c37237b53fcb53f883a967) |
| [night43](snapshots/night43/) | 3 | `carbon_vision`, `planes`, `trial` | [763b164](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/763b1642d43715599cdf2c2167bc0234b9c52260) |
| [night44](snapshots/night44/) | 2 | `carbon_planner`, `trial` | [4a85d46](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/4a85d463d3879ea79f5d03a5eb5f3b79612bf380) |
| [night45](snapshots/night45/) | 2 | `carbon_vision`, `trial` | [0ec5153](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/0ec5153ee57193756a41931874669e20f47a8be5) |
| [night47](snapshots/night47/) | 11 | `carbon_planner`, `carbon_shop`, `carbon_vision`, `planner`, `routes`, `routes_v1`, `routes_v2`, `runner`, `runner_trial`, `shop`, `vision` | [0da3288](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/0da3288e7b0af5b36e9b9b66b5b2f19eb864b5b5) |
| [night48](snapshots/night48/) | 4 | `carbon_planner`, `carbon_routes`, `planner`, `trial` | [0e42bb0](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/0e42bb0d6b62730366de2231a75dbd5559583976) |
| [night50](snapshots/night50/) | 2 | `carbon_planner`, `trial` | [c9e4dec](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/c9e4dec6d3e67f9848a930d03e08e9fc5982d704) |
| [night51](snapshots/night51/) | 14 | `audit48`, `candidate`, `candidate_runner`, `carbon_breakout`, `carbon_collect`, `carbon_planner`, `carbon_routes`, `carbon_shop`, `combat`, `runner`, `trace51`, `trial`, `with_collection`, `with_stats` | [d3aef73](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/d3aef7333825136ad0b5f6da3cace717346a7924) |
| [night52](snapshots/night52/) | 8 | `carbon_breakout`, `carbon_collect`, `carbon_planner`, `carbon_routes`, `carbon_shop`, `carbon_vision`, `runner`, `testplanner` | [a661ac1](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/a661ac1e046e4e304848dad00d14b397a17099a3) |
| [night53](snapshots/night53/) | 10 | `candidate`, `candidate_runner`, `carbon_breakout`, `carbon_collect`, `carbon_planner`, `carbon_routes`, `carbon_shop`, `carbon_vision`, `runner`, `testplanner` | [536cb95](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/536cb9592546771457eeae719398c4174584248b) |
| [night54](snapshots/night54/) | 2 | `candidate`, `carbon_vision` | [f73e832](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f73e8321d736566aff36378a0ee9efc6e3c594cb) |
| [night56](snapshots/night56/) | 18 | `candidate`, `carbon_breakout`, `carbon_collect`, `carbon_heal`, `carbon_planner`, `carbon_power`, `carbon_routes`, `carbon_shop`, `carbon_vision`, `mix_collect`, `mix_planner`, `mix_runner`, `mix_shop`, `mixed`, `runner`, `trial`, `wall57`, `wallplanner` | [152f031](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/152f0310b5c1aae97c1cbb4f574bb50e372f1cce) |
| [night57](snapshots/night57/) | 10 | `candidate`, `carbon_breakout`, `carbon_collect`, `carbon_planner`, `carbon_routes`, `carbon_shop`, `carbon_sweep`, `carbon_vision`, `runner`, `trial` | [9da792d](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/9da792d540b53443470ef520958d068e2a341e26) |
| [night59](snapshots/night59/) | 7 | `carbon_planner`, `carbon_routes`, `carbon_shop`, `planner`, `routes`, `shop`, `trial` | [2e3ca89](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/2e3ca89183a69cfab32b74d2e4ff0062c7ec9a75) |
| [night60](snapshots/night60/) | 2 | `carbon_shop`, `trial` | [41b0a28](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/41b0a2858c187e8a470130a374d959ce5b851ec8) |
| [night61](snapshots/night61/) | 4 | `carbon_planner`, `carbon_sweep`, `edge`, `trial` | [0098709](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/00987098c81064f88790eadd5ac22ff86612e7ac) |
| [night62](snapshots/night62/) | 2 | `carbon_planner`, `trial` | [f7441f8](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f7441f8ffaddc2149797bda725f97c84cf499519) |
| [night63](snapshots/night63/) | 4 | `carbon_breakout`, `carbon_planner`, `corner`, `trial` | [56c9263](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/56c92637cb6773b16694b80cf62a8905b4476d36) |
| [night64](snapshots/night64/) | 6 | `carbon_breakout`, `carbon_planner`, `corner`, `new_runner`, `runner`, `trial` | [8ef9ad2](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/8ef9ad25dedd8ef8d2f0a115e15e88f4b160df5a) |
| [night65](snapshots/night65/) | 12 | `carbon_planner`, `carbon_routes`, `carbon_shop`, `installed_carbon_planner`, `installed_carbon_routes`, `installed_carbon_shop`, `installed_runner`, `room`, `runner`, `trial`, `trial_room`, `trial_shop` | [30bdfbf](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/30bdfbfe53808baa4176d1d5c255481eeec2cdee) |
| [night66](snapshots/night66/) | 4 | `carbon_planner`, `carbon_shop`, `trial`, `trial_shop` | [dff0f1d](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/dff0f1d9c228d3a223aaa98a53c2dc23e9301ad9) |
| [night67](snapshots/night67/) | 2 | `carbon_shop`, `trial_shop` | [4b9c7c0](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/4b9c7c06d92550b4d015ff13c8ee54f90b653cca) |
| [night68](snapshots/night68/) | 3 | `carbon_shop`, `final68`, `shop68` | [3e502c7](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/3e502c7f4a9c80a57dcf329fa41b5c55341fcf30) |
| [night69](snapshots/night69/) | 4 | `carbon_breakout`, `carbon_planner`, `corner`, `trial` | [313eb18](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/313eb18d9c71a3bf346fd15de76c8a68b44e55d0) |
| [night70](snapshots/night70/) | 2 | `carbon_shop`, `trial` | [93bf0b4](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/93bf0b4c992620ac18f583c3823454f93d62fce2) |
| [night71](snapshots/night71/) | 6 | `carbon_breakout`, `carbon_planner`, `carbon_shop`, `corner`, `trial`, `vest` | [099115b](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/099115b78f4304e9f843c2690d2ecf03291850e5) |
| [night72](snapshots/night72/) | 4 | `bank`, `carbon_breakout`, `carbon_planner`, `carbon_shop` | [f90ac41](https://github.com/waiteddegree608-ship-it/brotato-ai/commit/f90ac41b579085e8598576b7cb4efd682949547a) |
