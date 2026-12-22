# SOMA V5-C · EMA-R、定期与随机触发的配对复核

[阅读实验报告](workspace/reports/RESULTS.md) · [查看逐种子数据](workspace/reports/v5c_paired.csv) · [浏览完整归档](workspace/) · [查看复算说明](workspace/README.md)

这次比较关注切换后的表征能力。固定 V5-C 编辑规则后，三种方法各自选择何时申请检查。定期与随机按每条 EMA-R 轨迹的实际申请次数匹配。拒绝和未申请的窗口都计入统计。对照需要在该条轨迹结束后才能知道总申请次数，因此结果适用于事后配对的时机比较。

## 主要结果

每个种子在两次切换后各测 11 个时点，对已出现任务的探针平衡准确率（BA）取平均。先将 controlled 的两个生成器等权汇总，再对 controlled、CIFAR / CIFAR-C、dSprites、Shapes3D 等权汇总。BA 越高越好。

| 样本 | EMA-R | 定期 | 随机 | 不编辑 |
| --- | ---: | ---: | ---: | ---: |
| 新增 12 个种子 · 独立复核 | 53.4343% | 53.4257% | 53.3818% | 53.3770% |
| 原 12 个种子 · 描述 | 53.0882% | 53.1328% | 53.0541% | 53.0297% |
| 合并 24 个种子 · 描述 | 53.2613% | 53.2793% | 53.2179% | 53.2034% |

新增 12 个种子上，EMA-R 相对随机高 0.0525 个百分点（Holm 校正后 p = 0.01172），相对定期高 0.0086 个百分点（校正后 p = 0.82031）。本次复核支持相对随机的小幅改善，尚不足以认定 EMA-R 同时优于两个对照。每次检查从未编辑的父模型独立分支，结果不涵盖多次累积编辑的系统表现。

## 归档索引

| 内容 | 文件 |
| --- | --- |
| 新增 12 个种子（122411–122422）及原 12 个种子（122311–122322）的设置 | [固定计划](workspace/plans/timing_replication.json) · [代码指纹](workspace/plans/frozen.json) · [前批汇总](workspace/previous/) |
| 各数据集和各种子的 BA、胜平负与不确定性 | [分组结果](workspace/reports/v5c_groups.csv) · [逐种子配对](workspace/reports/v5c_paired.csv) · [统计检验](workspace/reports/v5c_tests.csv) |
| 申请、接受、资源与探针记录 | [开销](workspace/reports/v5c_costs.csv) · [候选](workspace/reports/candidates.csv) · [任务分数](workspace/reports/tasks.csv) · [原始运行记录](workspace/runs/) |
| 复核记录 | [核对结果](workspace/reports/validation.json) · [父模型指纹](workspace/reports/parent_hashes.csv) · [文件校验清单](workspace/SHA256SUMS.txt) |
| 分析与复算 | [配对分析](workspace/timing_comparison.py) · [独立核对](workspace/verify_timing.py) · [编辑验收附录](workspace/reports/APPENDIX.md) |

新增批次完成 60 条父轨迹、120 个切换窗口。包括稳定覆盖在内共 186,500 次基础更新，336 个去重检查时点、1,344 个候选。五个来源与同种子的多个读数按配对方案汇总。

## 下载与离线查看

[workspace](workspace/) 收录了原复算包的 1,372 个文件和 [SHA-256 清单](workspace/SHA256SUMS.txt)。仓库的 Git LFS 额度已用尽，本次直接保存解压后的文件。三个小于 1 MB 的角色索引只记录数据划分，随本目录存储。整个实验目录可以独立获取，已有的其他归档无需下载。

在装有 Git 的终端运行以下命令，将本次结果保存到新文件夹。若该分支已合并并删除，将命令中的分支名改为 `main`。

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --depth=1 --sparse \
  --branch codex/v5c-timing-20261222 https://github.com/r1293870729-dev/soma.git soma-v5c
cd soma-v5c
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set --no-cone '/results/generated/soma_v5c_timing_20261222/'
cd results/generated/soma_v5c_timing_20261222/workspace
```

打开 `reports/index.html` 即可离线查看交互面板。附录为 `reports/details.html`。GitHub 文件页只展示 HTML 源码。

如需核对内容并重新打包，在上一步的 `workspace` 目录运行以下命令。校验以清单中的各文件内容为准，重新压缩后的时间戳和压缩包哈希可能与原包不同。

```sh
shasum -a 256 -c SHA256SUMS.txt
git -C "$(git rev-parse --show-toplevel)" archive --format=zip \
  --prefix=SOMA_v5c_timing_20261222/ HEAD:results/generated/soma_v5c_timing_20261222/workspace \
  > ../SOMA_v5c_timing_20261222.zip
```

[复算说明](workspace/README.md) 提供从已记录探针分数和检查日志复算报告的方法。原始图像、模型快照和本机私有路径未包含在归档中。从头训练需要自行准备原始数据和相应训练环境。
