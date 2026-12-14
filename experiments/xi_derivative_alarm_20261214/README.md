# 历史Ξ变化率面板：完整数据与报警精确率核验

本次归档2026-12-03已完成的变化率分析，上传日期为2026-12-14；没有重新训练、重新选阈值或生成新的实验样本。

**单stage旧Ξ的一对一报警精确率为6.68%，MSE为5.08%。这是该工作点的单项优势；旧Ξ的切换召回较低、实际稳定报警较高，不能据此宣称普遍优越。**

## 面板与数据入口

- [完整交互面板](../../results/generated/soma_historical_derivative_alarm_20261202/reports/index.html)：默认最新45条，D1，预算10/千训练步，检出窗口30步。
- [最新45条主要结果图](../../results/generated/soma_historical_derivative_alarm_20261202/reports/figures/replay45_primary_derivative.png)
- [最新45条完整汇总](../../results/generated/soma_historical_derivative_alarm_20261202/reports/replay45_aggregate.csv)
- [最新45条事件明细](../../results/generated/soma_historical_derivative_alarm_20261202/reports/replay45_event_results.csv)
- [最新45条校准与不可达条件](../../results/generated/soma_historical_derivative_alarm_20261202/reports/replay45_calibration.csv)
- [原计算前方案](../../results/generated/soma_historical_derivative_alarm_20261202/configs/replay45_plan.json)
- [原独立数值核验：396252项检查](../../results/generated/soma_historical_derivative_alarm_20261202/reports/replay45_numerical_check.json)
- [原真实JS与数据交互核验](../../results/generated/soma_historical_derivative_alarm_20261202/reports/control_check.json)
- [逐文件字节、SHA256和Git blob清单](../../reports/local/xi_derivative_publication_20261214/source_manifest.json)
- [本次可携带数据的独立报警核验](../../reports/local/xi_derivative_publication_20261214/portable_validation.json)

GitHub文件页显示HTML源码。查看交互需下载仓库分支，保留本目录及 `results/generated/soma_historical_derivative_alarm_20261202` 的相对路径，使用浏览器打开上述 `reports/index.html`；不需要Python或网络即可操作面板。面板中通往相邻其他工程的旧链接、旧离线ZIP链接不属于本次归档范围；当前变化率面板自身所需脚本、逐步数据、统计表、图和导出功能均已包含。

## 主结果：只比较最新45条，不与历史60条混合

45个父条件、90次输入切换，均有配对S1稳定流。四个数据集：controlled（两种生成器）、dSprites、Shapes3D、CIFAR/CIFAR-C；z2/z4/z16、seed201/202/203。多维度、seed、窗口、同父分支和事件不自动增加独立生成器数量。

| 每步上升量D1 | 切换命中 | 稳定报警/千训练步 | 一对一报警精确率 | 全部变化流监测报警 |
|---|---:|---:|---:|---:|
| 单stage旧Ξ | 73/90（81.11%） | 942/90000×1000＝10.4667 | 73/1093＝6.6789% | 1093 |
| MSE | 78/90（86.67%） | 222/90000×1000＝2.4667 | 78/1536＝5.0781% | 1536 |
| 旧Ξ（真实stage辅助） | 71/90（78.89%） | 942/90000×1000＝10.4667 | 71/836＝8.4928% | 836 |

稳定报警统计来自**另一个配对的S1稳定输入分支**，与变化流监测报警的分母不同，所以MSE可同时具有较低稳定报警率和较多变化流报警。变化流中的重复报警和事件窗外报警不自动等价于稳定流误报。

这里的精确率是“每次切换最多匹配一条报警 / 全部变化流监测报警”。两次切换各有自己的30步窗；同一事件内重复报警不重复获得命中。它不是AUROC，不是任务预警命中率，也不是按标准二分类TP/(TP+FP)解释的逐窗口精确率。

## 冻结的报警规则

- D1(t)＝s(t)−s(t−1)，仅使用真实当前与过去数值；缺测不跨缺口计算。
- 各父条件、各指标只用变化流S1第501—1000步校准自己的阈值。
- 名义目标10次报警/1000个有效训练步，敏感性预算5/20；保留未达标条件。
- 第1001—3000步连续监测；一次严格超阈即报警，之后30个训练步抑制重复报警；第2001步不重置。
- 切换时刻1001/2001。主命中窗为 `[tau,tau+30)`；H10/H100另列。漏报在截断延迟中计30步。
- 校准、报警和命中使用原始评分，不使用全测试区间min-max、插值或结果导向的方向翻转。

## 信号版本与权限

单stage旧Ξ与stage-keyed对照都采用此前归档的Scheme B协议重建：绝对MP峰值正部、每batch EMA、W64、gamma0.005、预热20批；controlled残差64维，图像像素残差固定随机投影128维。单stage始终使用stage0；stage-keyed实际读取真实当前stage并路由参考，属于具有额外阶段信息的历史参考。

它不是新手册固定white/经验edge的Ψ，不是固定参考MP质量适配，也不是原始03的d256/W512统一Xi-B。7月原始源码未找回，不声称严格恢复原件。其他标量候选来自同一父模型轨迹；没有拼接另一批MMD/C2ST，也没有改变原探针。

面板保留历史60条/120事件作为独立可切换队列；该队列与最新45条各自有manifest、原值、阈值、报警、结果表和限制，不混合统计或排名。

## 本结果支持和不支持什么

支持：在本开发队列和主工作点，单stage旧Ξ具有较高的一对一报警精确率；信号与参考更新会影响报警分布。

未证明：旧Ξ在相同**实际**稳定误报下优于MSE，导数整体更快，或能更好提前预警固定旧任务退化。真实stage参考有权限差异；同一名义校准预算不是matched-FAR认证。所有数据已查看，属于开发重分析，没有独立最终测试、没有显著性或独立任务验收结论。

## 可携带复核

仅使用Python标准库即可从本次上传的原值重新计算主D1、阈值选择、完整报警、稳定报警、90次事件匹配及上述主表：

```sh
python3 scripts/verify_derivative_bundle.py
```

加 `--full` 核对最新45条全部指标、8种评分、3档预算和3个检出期限的已保存报警规则（完整阈值穷举只对主设置执行）：

```sh
python3 scripts/verify_derivative_bundle.py --full
```

原历史60条可以在归档目录的副本运行 `python src/analyze.py --bundled` 复算，需NumPy。原 `src/add_replay45.py`、`src/check_replay45.py`还保留对完整原生重放工程的父资产引用；这些用于源头重建的外部模型/日志不在此次面板归档范围。可携带核验不冒充重新验证那些未上传的原模型。

原浏览器整页视觉验收仍未完成；真实数据/JS的DOM契约核验与独立数值核验已完成。新归档不会把该标志改成true。
