from pathlib import Path
import json,html
R=Path(__file__).resolve().parents[1];S=json.loads((R/'reports/summary.json').read_text())
def get(m,t,scope='all'):return next(r for r in S['aggregate'] if (r['metric'],r['transform'],r['budget'],r['H'],r['scope'])==(m,t,10,30,scope))
methods=[('xi','level_upper','历史Ξ原值'),('xi','rise_d1','历史Ξ上升导数 D1'),('pixel_mse','rise_d1','MSE上升导数 D1'),('lambda_max','rise_d1','最大特征值上升导数 D1'),('xi','abs_d1','历史Ξ绝对导数 |D1|'),('pixel_mse','abs_d1','MSE绝对导数 |D1|')]
rows=''
for m,t,label in methods:
 r=get(m,t);rows+=f"<tr><td>{label}</td><td>{r['hits']}/{r['events']}</td><td>{r['capped_delay_mean']:.2f}</td><td>{r['stable_FAR']:.2f}</td><td>{r['calibration_target_parents']}/{r['parents']}</td><td>{r['hits']}/{r['all_monitoring_alarms']} = {100*r['one_to_one_precision']:.2f}%</td></tr>"
dataset_rows=''
for ds,dslabel in [('controlled','controlled'),('dsprites','dSprites'),('shapes3d','Shapes3D'),('cifar','CIFAR/CIFAR-C')]:
 for m,label in [('xi','历史Ξ D1'),('pixel_mse','MSE D1'),('lambda_max','λmax D1')]:
  r=get(m,'rise_d1',ds);far='NA：无原配对稳定流' if r['stable_FAR'] is None else f"{r['stable_FAR']:.2f}"
  dataset_rows+=f"<tr><td>{dslabel}</td><td>{label}</td><td>{r['hits']}/{r['events']}</td><td>{r['capped_delay_mean']:.2f}</td><td>{far}</td></tr>"
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>历史Ξ导数报警：结果解读</title><link rel="stylesheet" href="viewer.css"><body><header><h1>历史Ξ导数报警：结果解读</h1><p>2026-12-02 · 已查看归档的探索复算 · 无新训练</p></header><main>
<p><a href="index.html">打开可选择指标、预算和窗口的交互面板</a> · <a href="../../soma_archived_signal_viewer_20261202/reports/index.html">返回完整归档原值面板</a></p>
<h2>先回答你的想法</h2><p>导数可量化“这一刻变得多陡”，适合作为候选报警评分。但导数大不等于报警早：不同指标的单位不同，噪声、阈值和前一次报警造成的冷却也不同。必须同时检查检出率、漏报、实际稳定误报和真正报警延迟。</p>
<p class="note">本批结果不能证明历史Ξ普遍优于其他指标。一阶上升导数并没有整体加快Ξ报警：对照自身原值，4次更早或补获漏报、94次截断延迟相同、22次更慢或新增漏报。27/60个Ξ校准导数标准差为0，不能用任意epsilon制造巨大z-score。</p>
<h2>这次具体怎么算</h2>
<ol><li>沿用60条历史父轨迹和45条图像配对稳定流；每个数据集15个条件。两次切换共120事件。不同维数、种子和同父两次事件存在依赖，不算120个独立样本。</li>
<li>历史Ξ = max(λmax − MPedge, 0)，为真实stage-keyed EMA/收缩白化的绝对MP峰值。controlled读出64维，图像128维，W64。此处不是固定白化旧MP质量适配，也不是手册新Ψ或原始03 d256/W512。</li>
<li>D1(t)=s(t)−s(t−1)；D5/D10为向后5/10步端点差除以步数，同时分列绝对差分。仅用当前与过去真实数值，中间缺测不跨越、不插值。不作百分比增长，不在看结果后翻转候选方向。</li>
<li>每条父轨迹的501–1000步单独定阈。主预算10报警/千训练步，另列5和20。穷举校准实测分数形成的阈值，尽量接近预算且不超预算，同报警率取更高阈值。低于预算一半标under-target，不删掉、不视为误报匹配。</li>
<li>1001–3000连续监测：严格score&gt;threshold即报，冷却之后30个训练步，不在2001重置。若切换前发生报警，切换时仍在冷却则可能漏报，即使当时斜率很大。</li>
<li>主检出区间为1001≤t&lt;1031和2001≤t&lt;2031。首报延迟=首报t−切换首批t；同批检出延迟0，没有负延迟。另列H=10/100，不重选阈值。截断延迟把漏报计H，命中条件下的延迟也单列。</li>
<li>45条配对S1稳定流各2000步，共90000有效评分步，用同一阈值评估实际稳定报警。controlled缺原稳定分支，保留NA。稳定输入期间模型仍继续训练，“误报”仅针对输入切换目标，不能直接判为对探针风险无用。</li></ol>
<h2>主口径结果</h2><p>左边检出与延迟来自全部60条件/120事件；稳定报警来自其中45图像条件。表内“校准目标附近”为达到名义预算的50%–100%；这不等于覆盖期误报已经匹配。整行不是公平优越性排名。</p>
<div class="scroll"><table><thead><tr><th>评分</th><th>30步内检出</th><th>截断延迟/步↓</th><th>稳定报警/千步↓</th><th>校准目标附近</th><th>一对一匹配报警精确率</th></tr></thead><tbody>__ROWS__</tbody></table></div>
<p><strong>113/120是事件检出率94.2%，不是“报警正确率94.2%”。</strong>Ξ D1在整个变化监测流共报1299次，其中113次是每个命中事件的第一条匹配报警，精确率8.70%。其余包括切换窗口外的反复报警，按此严格切换定位口径没有匹配。变化后的适应期间并非静态正常分布，不能把这些全叫稳定误报；稳定误报另用配对S1流计算。</p>
<p>Ξ D1稳定流1781次报警/90000评分步=19.79/千步；MSE D1为418/90000=4.64/千步，约4.26倍差距。不同指标实际误报并不相同，所以“Ξ命中更多”不能单独证明“Ξ检测能力更好”。</p>
<img src="figures/primary_speed_and_false_alarms.png" alt="检出率、截断延迟和稳定报警的三面板比较" style="width:100%">
<h2>按数据集看，结论不同</h2><div class="scroll"><table><thead><tr><th>数据集</th><th>一阶上升评分</th><th>命中</th><th>截断延迟/步↓</th><th>稳定报警/千步↓</th></tr></thead><tbody>__DATASET_ROWS__</tbody></table></div>
<p>dSprites中，MSE D1命中更多、延迟更短且稳定报警更少。Shapes3D中，两者命中相同，MSE仍更早且稳定报警更少。CIFAR中，Ξ D1命中明显更多，但误报代价也更高。controlled中的Ξ虽然30/30同批检出，却有真实阶段参考权限，且没有配对稳定覆盖，不能据此宣称盲检测优势。</p>
<img src="figures/dataset_derivative_comparison.png" alt="四个数据集的检测延迟与命中误报注释" style="width:100%">
<h2>把Ξ改成导数到底有没有帮助？</h2><img src="figures/xi_derivative_vs_level.png" alt="Ξ各种导数相对原值的同事件延迟比较" style="width:100%">
<p>Ξ原值117/120、截断延迟5.65；Ξ D1为113/120、6.43，整体没有更快。绝对导数可处理下降变化，MSE |D1|在本批109/120、截断延迟4.39、稳定报警4.31/千步。上升与绝对导数是计算前分列的敏感性分析，不能事后为每个数据集挑最好的方向再称独立验证。</p>
<h2>实际案例怎么读</h2><p>下图沿用原面板默认dSprites z4 seed10，未按成功案例选择。第一排是Ξ原值，第二、三排是Ξ/MSE D1和冻结阈值，黑色三角是真正报警，不是所有超过阈值的点。第四排是原始BA探针。</p>
<img src="figures/case_dsprites_z4_seed10.png" alt="切换前后30步内的原值导数真实报警与真实探针" style="width:100%">
<p>右列MSE在2001步有大斜率，却没有在该点报出：此前一次报警的30步冷却尚未结束。这个例子直接说明“大斜率”与“报警快”是两回事。探针橙线是当前阶段任务池，蓝线是固定S1任务池；橙线切换时跌落也可能来自数据池变化，不直接证明旧任务遗忘。</p>
<h2>为什么还不能证明信号更好</h2><ul><li>历史Ξ使用真实stage路由。跨切换差分可能含白化参考变化；新增报警器不读stage，也不能消除原传感器已享有的信息。</li><li>Ξ是截断的λmax−MPedge；相邻点均超边缘时D1Ξ≈D1λmax，60条件均核对在float32容差内。两者曲线类似不是两份独立支持证据。</li><li>Ξ仅31/60条件校准目标附近，覆盖误报未匹配。仅取双方校准达标共同条件的表也保留了实际误报差距，不以稳定覆盖表现筛选“合格者”。</li><li>标量候选包含原值MSE、训练重构、KL、原总目标、λmax、尖峰数、白化迹和EMA迹，部分重复或共享参考；controlled原目标含Ξ。此历史60条件未逐步记录MMD/C2ST，不拼入另一批45条件数据。</li><li>这是已经看过的历史数据，没有独立最终检验或伪独立显著性。图展示下游探针，却没有定义未来退化事件、提前窗口和共同预警负担，因此不能推出探针退化预警更优。</li></ul>
<p>下一步若要检验优越性：冻结同一不读真实stage的传感坐标，在独立稳定校准流选阈值、独立覆盖流确认误报达标，再在未见流上比较命中率和延迟；若研究探针预警，则需另外冻结固定旧任务退化判据和时间窗。不要为得到胜出结果逐数据集改方向或阈值。快速检出与误报权衡的通用原则见<a href="https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/contchar.htm">NIST控制图说明</a>。</p>
<h2>交互面板怎么用</h2><ol><li>先看一阶上升D1、预算10、H30，汇总范围选“共同45图像条件”；散点横轴是实测稳定报警、纵轴是含漏报延迟，左下更理想。预算3档仅由校准选取。</li><li>选单个数据集/维数/seed，勾选Ξ、MSE或其他候选，各自纵轴展示原始单位，避免把导数数值大小当速度。</li><li>选1000或2000前后30步，每步一个真实点并可横向滚动；移动鼠标或用左右键逐点读数。底部绿/橙/红刻线分别表示首匹配报警/重复匹配窗口报警/窗口外报警。</li><li>切换“配对S1稳定流”检查没有输入切换时的报警。z-score仅在S1校准标准差为正时定义；百分位不是概率。归一化只改显示，所有报警仍用原评分和冻结阈值。</li><li>每张图可导出SVG/PNG/逐步CSV。评分CSV含原指标、原差分、显示差分、冻结阈值参数和实际报警标记。</li></ol>
<h2>来源与验证</h2><p>源自GitHub <a href="https://github.com/r1293870729-dev/soma/commit/6ce04caebdf2fffb70d231446004d386f9d2a2ff">main 6ce04ca</a>对应本地归档。输入151份文件SHA-256逐份复核未变；60条源曲线原值逐点一致，所有报警/校准/事件评价独立复算。60个父条件、9类可用字段、8个评分变换、3档预算、3个检出窗，共75600行事件记录。</p>
<p>静态PNG已人工查看；交互逻辑通过真实数据DOM适配器检查，不等同于真实浏览器视觉验收。报告保留明确的browser_visual_acceptance=false，不声称已通过浏览器导出验收。</p>
<p><a href="numerical_check.json">独立数值验证</a> · <a href="control_check.json">交互控件验证</a> · <a href="recompute_check.json">离线独立副本复算校验</a> · <a href="event_results.csv">事件明细</a> · <a href="flow_results.csv">变化流/稳定流报警明细</a> · <a href="calibration.csv">校准表</a> · <a href="slope_results.csv">1050条切换斜率描述</a> · <a href="../configs/plan.json">开发计划</a> · <a href="../../SOMA_historical_derivative_alarm_20261202.zip">离线包</a></p>
</main></body></html>'''
(R/'reports/analysis.html').write_text(page.replace('__ROWS__',rows).replace('__DATASET_ROWS__',dataset_rows))
print('Analysis report generated.')
