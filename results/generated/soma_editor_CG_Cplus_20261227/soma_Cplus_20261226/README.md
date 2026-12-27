# SOMA · C 与 C+ 的配对实验

打开 [交互面板](index.html) 查看进度、逐任务曲线和每次申请的计算明细。[结果摘要](reports/findings.md) 和 [进度文件](reports/status.json) 保存本轮最终状态。只有配齐的种子计入胜负。

## 先看两个问题

1. 保持 EMA-R 触发规则，修改编辑验收能否提高切换后的任务分数？看 [逐种子结果](reports/seeds.csv) 的 `delta`、`delta_mse` 和两组接受次数。主分数是两次切换后各 500 步的任务平均平衡准确率。末步另列。
2. 新验收是否特别有利于 EMA-R？在每个种子内，先用 EMA-R 减去定期和随机中较高的分数，再比较两版的差，见 `margin_gain`。三组都能从编辑中受益。只看 EMA-R 自己涨了多少，无法确定选时优势。

各数据集分开计票。controlled 的一票包括两个生成器各自的突变和渐变。其他数据集的一票包括一次突变和一次渐变。每个数据集有三个新训练种子，仍使用原开发数据划分。

## 怎样核对验收过程

- [冻结方案](protocol.md) 记录假设与边界。[验收函数](acceptance.py) 保留原 C 的提名和 P3。只有两批表征改善均为正才可能新增通过，额外额度受不编辑分支的损失标准误约束。
- [逐次申请](reports/decisions.csv) 的 `margin_C` 已扣过 P3，`budget` 为额外容差，`mse_cost` 是以高斯损失单位计量的重构代价。`reason=bounded` 表示该快照下由新规则额外通过。不同路径各自继续训练。
- [策略与开销](reports/policies.csv) 中 `schedule` 是实际申请时刻，`accepted` 是接受次数，`extra_updates` 是分别执行各策略需要的追加更新数。相同路径只计算一次，`actual_path` 标注了复用关系。
- [分项结果](reports/per_task.csv) 和 [探针记录](reports/samples.csv) 展示不同任务和时刻。[历史首次申请](reports/historical_first.csv) 与 [P3 敏感性](reports/cost_summary.csv) 仅解释旧快照上的决定，不计为完整重训。

## 归档版说明

两个队列均已结束。建议先看[两批对照结果](../soma_Cplus_20261226/reports/paired_review_20261227.md)。下载本目录的 `index.html` 可直接查看面板。若要使用面板中的明细链接，请一并保留同级的报告和源码。

[归档根目录](../README.md)中的 `python3 verify.py` 可从已保存的任务分数复算，无需安装训练依赖。训练脚本、配置和冻结文件按原样附上。模型快照、本机路径配置和数据集留在运行环境，原训练和模型级审计需要这些文件。
