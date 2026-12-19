# SOMA · 残差谱凝聚与双门控结构适应

## EMA-R 触发时机、P3 验收与任务恢复

**[打开在线交互面板](https://r1293870729-dev.github.io/soma/ema-r/)**　·　[实验源码、全部对照与重建方法](experiments/ema_r_panel_20261219/README.md)　·　[离线 HTML](docs/ema-r/index.html)

切换两种扩维协议，核对四个数据集的末步探针、切换覆盖率与恢复情况。面板按观察结果精选优势项目，开发种子参与选参。归档保留未领先结果与复核边界。

**当前状态：已有探索性实验与部分工程验证，尚无按当前手册完整验收的 Q1–Q3 正式证据。**

## 2026-11-21：60条件完整结果与新可视化

[四数据集、多维数、2/4维补充与逐步切换图入口](experiments/dense_switch_20261121/README.md)：包含新增18个训练条件、全部60条件的切换前后逐步指标、全部代码和快照、分析报告，以及32张清晰PNG/SVG图。每个数据集五种潜维数、各三seed；变化流仍为3000步。原42条件归档保持不变，大文件使用Git LFS。

直接查看：[controlled](experiments/dense_switch_20261121/figures/controlled_all_dimensions.png) · [dSprites](experiments/dense_switch_20261121/figures/dsprites_all_dimensions.png) · [Shapes3D](experiments/dense_switch_20261121/figures/shapes3d_all_dimensions.png) · [CIFAR](experiments/dense_switch_20261121/figures/cifar_all_dimensions.png)。

[新增：仅旧信号Ξ的四数据集图册](experiments/dense_switch_20261121/legacy_signal_only/README.md)，包含完整3000步、两次切换前后各30步、全部维数和三个seed，以及原始数值和绘图源码。

本次历史盘点包含30次被动检测运行（2026-09-29审计账本）、12个父训练组合的I1–I4结果、9次主动SOMA pilot。注意：2026-08-26 Xi-B汇总报告按表格配置和每组3 seeds推算为39个配置-seed组合，与30-run审计账本不一致，需逐run对账；不得混用两个计数。

## 最新核对（2026-11-08）

- [实验手册逐项核对与通俗待办清单](docs/review_20261108/SOMA_实验手册逐项核对与通俗待办清单.md)：逐项对照A01–E06共38项，解释Q1/Q2/Q3、历史结果和协议缺口。
- [本轮上传清单](docs/review_20261108/UPLOAD_MANIFEST.md)：区分已写入GitHub的文本与尚未上传的原始PDF/ZIP/DOCX。
- [核对目录README](docs/review_20261108/README.md)。

## 原有项目导航

- [实验审计](docs/EXPERIMENT_AUDIT.md)：历史结果、数字复核、协议问题与结论边界。
- [待做实验计划](docs/EXPERIMENT_PLAN.md)：P0整改、Q1→Gate A→Q2→Gate B→Q3→统计归档。
- [38项状态表](docs/TASK_STATUS.md)：已有证据、缺口与下一步。
- [协议冲突](docs/PROTOCOL_CONFLICTS.md)：旧Ξ、历史MP/EMA-Ψ、手册固定white/经验edge-Ψ不可混用。
- [本地agent提示词](prompts/00_local_agent_master.md) 与 [AGENTS.md](AGENTS.md)。
- [原件SHA256清单](registries/uploads.json)：pending表示尚未由本次连接完成大文件传输。

## 研究边界

Q1固定拓扑研究诊断增量；Q2只更换第二结构门研究恢复负担；Q3在CLEAR/CLOC独立主动流审计长期表现、保留与资源。未经作者冻结的AUTHOR INPUT、最高单位数量、终点、阈值、基线和停止规则不得自动补值。工程测试通过不等于论文任务accepted。

历史原始资料迁移范围见[交付状态](docs/DELIVERY_STATUS.md)；2026-11-17及本轮实验资产见各自实验入口。实验结果上传不代表全部历史原始PDF、DOCX和源码包都已迁移。


## Final B code (2026-10-24)

The browsable final-B reference implementation is under `src/soma_b/`:
- `src/soma_b/signal.py`
- `src/soma_b/replay.py`
- `scripts/run_b_development.py`
- `scripts/check_b_contract.py`
- `tests/test_final_b.py`
- `configs/signal_b_final.json`
- `configs/dev_b_cpu.json`

See [B-final code notes](docs/B_FINAL_CODE_README.md) and [code upload status](docs/CODE_UPLOAD_STATUS_20261108.md). Historical A/B/C, I1-I4 and active SOMA source snapshots are catalogued in the code upload status; they have not yet been migrated as browsable source files into this repository.


## 多损失函数自动权重优化实验（计划阶段）

- [多损失自动权重实验任务书](docs/multi_loss/experiment_protocol.md)：定义 E0–E4 对照、旧版 B 监测约束、日志、统计和停止规则。
- [本地 Agent 执行提示词](prompts/multi_loss_agent.md)：当前只允许执行 Phase 0 只读资产盘点；未完成损失与旧版 B 审计前不得启动正式训练。

本实验为独立扩展方向，尚无实验结果，不得将计划或 smoke test 描述为正式结论。


## 2026-11-17：四数据集3000步多维度实验

[实验代码、全部42条父轨迹、模型快照、信号/MSE/全部探针合图](experiments/multidim_3000_20261117/README.md)。二进制结果使用Git LFS，需完整拉取LFS对象。
