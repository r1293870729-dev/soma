历史Ξ导数报警分析 · 2026-12-02

先打开 reports/index.html（无需Python、无需网络），查看60条单seed父轨迹的交互面板。
reports/analysis.html 是通俗结果解读，reports/figures/ 含四张PNG及对应SVG。
HTML、data和reports须保留相对路径。解压后只看本面板不需要原仓库；返回旧归档面板的链接需要旧工程仍在相邻目录。

本轮不是训练：只读取60条归档父轨迹及45条图像配对S1稳定流，计算后向差分和报警。
历史信号是Ξ=max(原始白化最大特征值−MP边缘,0)，真实stage-keyed EMA/收缩白化；不是手册新Ψ、固定MP质量适配或03 d256/W512。

主口径：第501–1000步拟合阈值，目标10次报警/1000训练步；第1001–3000步连续监测，冷却30步，2001不重置。
切换首批1001/2001，H30，窗口[tau,tau+30)，延迟=首报−tau，漏报计30步。预算5/20、H10/100、5/10步差分及绝对差分作计算前分列的开发敏感性分析。

主要发现：Ξ原值117/120命中，截断延迟5.65；Ξ上升D1 113/120、6.43。
Ξ D1相对自身原值4次更早/补获、94相同、22更慢/新增漏报。MSE D1命中97/120、7.775。
稳定报警仅45图像条件：Ξ D1 1781/90000=19.7889/千步；MSE D1 418/90000=4.6444/千步。
不能将相同名义校准预算当作相同实际误报。Ξ仅31/60校准达到目标附近，27/60的D1校准标准差为0。
113/120是事件召回，不是报警精确率。严格一对一切换匹配下Ξ D1共1299次报警，113次首匹配，精确率8.70%。

结论：没有证明历史Ξ普遍更好或导数让它整体更快。真实stage参考权限、未匹配覆盖误报、重复候选、已查看开发数据和依赖事件限制结论。
这项评价的是输入切换定位，不是未来固定旧任务探针退化的提前预警。controlled缺原配对稳定流，不构造替代。
同批未逐步记录MMD/C2ST，不能与其他父轨迹结果拼接排名。图像探针是更新前BA，controlled theta是更新后普通准确率。

代码：
  src/analyze.py      从原归档构建分析；--bundled可仅用本包raw/stable_raw重新拟合全部阈值、分数与报警。
  src/summarize.py    生成全条件和共同校准子集的汇总，范围包括4数据集/图像合并/全部。
  src/plot_results.py 生成四张静态图；需要NumPy和Matplotlib。
  src/write_report.py 生成解释报告。
  src/check_analysis.py 独立数值与原外部资产SHA-256复核（完整源审计需要原本地归档路径）。
  src/check_viewer.cjs 用真实JS/数据作DOM契约检查，需要Node，明确不等于浏览器视觉验收。

可在本包的副本中复算（会重写副本内派生结果，原历史训练文件不参与写入）：
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r requirements.txt
  python src/analyze.py --bundled
  python src/summarize.py
  python src/plot_results.py
  python src/write_report.py
  node src/check_viewer.cjs

本次执行环境：Python3.12.16，NumPy2.0.2，Matplotlib3.9.4，Node24。
已在隔离临时副本完整运行--bundled，60条bundle及事件/流/校准/斜率表等125文件与原输出SHA-256完全相同。
独立原资产检查166405断言、151输入哈希；交互180项断言。静态PNG已人工查看，真实浏览器视觉/导出验收未完成，结果中保留false。
所有输入pins、计算前计划、明细CSV、阈值模型、原始值/差分重建所需数据、稀疏报警步序列和验证收据均在包内。

2026-12-03 extension: latest45 single-stage Xi in the SAME derivative viewer.
Open reports/index.html. Top selector defaults to latest45; historical60 remains selectable.
Latest45 bundles are isolated in data/replay45/; old flat60 bundles and statistics unchanged.
Single-stage Xi (alwaysstage0), same-parent stage-key Xi, MSE and every-step scalar candidates.
D1/D5/D10 and absolute variants follow existing501..1000 changing-S1 prefix calibration,
strict score>threshold,1exceedance,30following-step cooldown; no reset at2001.
This is NEW direct switch-alarm analysis. It does not reuse or alter the20 supervised risk models.
All45 stable-alarm-coverage branches, including controlled, are evaluated1001..3000.
No cross-cohort ranking, no new training, no resampled/interpolated MMD/C2ST.
Recompute with the same pinned environment:
  python src/add_replay45.py
  python src/check_replay45.py
  python src/plot_replay45.py
  node src/check_viewer.cjs
Outputs: reports/replay45_{summary,event_results,flow_results,calibration,aggregate}.*
Evidence: provenance/replay45_{freeze,input_pins}.json and reports/replay45_numerical_check.json.
