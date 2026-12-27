# SOMA　C 与 G 的配对复核

打开 [index.html](index.html) 查看四个数据集各自的票数、成绩、两次切换曲线和候选诊断。本页保存本轮完成后的全部分数和曲线。

## 记录和判断

- 冻结方案见 [protocol.md](protocol.md)、[plan.json](plan.json)、[training_lock.json](training_lock.json) 和 [policy_lock.json](policy_lock.json)。original 目录保存实验前的提案。训练中不依据探针改动决策。
- [动态结论](reports/findings.md) 和 [进度](reports/status.json) 由监督进程写入。每数据集 12 个新种子，controlled 每票要有四个完整条件，其余数据集每票要有两个。相同物理轨迹只算一次训练，仍保留相应的策略分数。
- [种子票](reports/seed_votes.csv) 包含每票 BA、差值及独得第一的方式。[逐条件表](reports/conditions.csv)、[策略表](reports/policies.csv)、[探针表](reports/probes.csv) 分别提供分项、申请时刻与开销、各时点的已到达任务。百分制 BA，差值单位为百分点。配对检验已在全部 48 票完成后计算。
- [提名](reports/nomination.csv)、[分支](reports/forks.csv)、[首选变化](reports/first_choice.csv) 和 [筛选分解](reports/screen_audit.csv) 用于定位漏选与误选。筛选分解只使用第一次 EMA-R 的同一快照。确认门先看表征，再看扣罚前的自身损失，最后看 P3 是否改变结论。诊断分数来自五个目标时点，不能将其当作在线选优准则。
- 每个条件的原始结果在 runs/来源_种子/attention/变化/ 下。locked_paths.json 和 locked_forks.json 封存编辑决策和分支记录。result.json 存全部分数，audited.json 记录核验摘要。候选模型仅供本地复查，公开清单保留文件名和校验值。未完整评分的条件不入表。

## 归档版说明

两个队列均已结束。建议先看[两批对照结果](../soma_Cplus_20261226/reports/paired_review_20261227.md)。下载本目录的 `index.html` 可直接查看面板。若要使用面板中的明细链接，请一并保留同级的报告和源码。

[归档根目录](../README.md)中的 `python3 verify.py` 可从已保存的任务分数复算，无需安装训练依赖。训练脚本、配置和冻结文件按原样附上。模型快照、本机路径配置和数据集留在运行环境，原训练和模型级审计需要这些文件。
