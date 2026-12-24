# SOMA · EMA-R 报警后等 50 步还是 100 步？

[复核报告](workspace/reports/STATUS.md) · [四数据集及总表](workspace/reports/scope_summary.csv) · [逐种子数据](workspace/reports/primary_by_seed.csv) · [冻结的实验方案](workspace/plan.json) · [代码与复算说明](workspace/README.md)

本轮用 12 个新训练种子比较两种报警等待时间。每个种子配一个独立抽取的切换日程，四个数据集分别经历突变和 200 步渐变。模型只尝试 Grow，每次增加一维共享潜变量。**等待 50 步的平均探针平衡准确率为 53.113%，比 100 步高 0.137 个百分点**。按完整种子配对为 9 胜、0 平、3 负。整种子重抽样 95% 区间为 [+0.046, +0.243] 个百分点，双侧配对符号翻转检验 p = 0.0161。

## 等待时间和触发方式

下表先在每个训练种子内等权平均两种变化，controlled 的两个生成器先合并。定期和随机按 50 步方案的实际申请数匹配。末列只比较两档 EMA-R，以百分点计，计算使用未舍入值。

| 数据集 | EMA-R 等 50 步 | EMA-R 等 100 步 | 定期 | 随机 | 50 步减 100 步 |
|---|---:|---:|---:|---:|---:|
| controlled | 79.067% | 78.718% | 78.364% | 78.306% | +0.349 |
| CIFAR / CIFAR-C | 25.292% | 25.316% | 25.229% | 25.237% | −0.024 |
| dSprites | 43.045% | 42.926% | 42.556% | 42.553% | +0.119 |
| Shapes3D | 65.048% | 64.944% | 64.728% | 64.636% | +0.104 |
| **等权平均** | **53.113%** | **52.976%** | **52.719%** | **52.683%** | **+0.137** |

- **触发时机**　每个种子合并全部 8 个条件后，50 步 EMA-R 在 12 个种子上均超过对应定期和随机对照。单独看各数据集，分别有 12、8、9、9 个种子同时胜过两种对照。[逐个种子查看](workspace/reports/scope_by_seed.csv)
- **差异来源**　50 步和 100 步各申请 199 和 193 次，获批 123 和 117 次，切换后 500 步内生效 120 和 116 次。每个等待版本各有自己的匹配对照。申请需通过梯度检查，之后再观察 100 步才验收。改变等待时间也可能改变申请次数和验收结果。[时机与计算](workspace/reports/clock_totals.csv) · [差值分解](workspace/reports/timing_breakdown.csv)
- **适用范围**　只看三个图像集，50 步平均高 0.066 个百分点，6 胜 6 负。CIFAR 渐变 24 个窗口均未报警。按申请次数匹配使用整条轨迹结束后的总数，提前排定的在线日历对照另列。这里只验证开发数据上单次编辑的时机，尚未验证连续编辑或解锁最终测试。[突变与渐变](workspace/reports/paired_cells.csv) · [所有对照](workspace/reports/performance.csv)

## 复核依据

[完整工作目录](workspace/) 包含 60 组父模型训练、120 条轨迹、240 个切换窗口。基础训练实际更新 299,520 次，1,056 个去重快照的重放更新 674,120 次。全部完成，无失败组。99,264 条任务观测和 125 个锁定文件通过程序检查。矩阵运算产生过数值警告，2,112 次独立 QR 核验的最大差约为 3.83 × 10⁻¹⁵。复算检查不代表独立同行验收。

[逐步观测和分支记录](workspace/runs/) · [各窗口](workspace/reports/events.csv) · [逐任务评分](workspace/reports/per_task.csv) · [申请与验收](workspace/reports/assignments.csv) · [核验记录](workspace/reports/audit.txt) · [SHA-256 清单](workspace/SHA256SUMS)

## 离线打开面板

GitHub 文件页显示 [HTML 源码](workspace/reports/index.html)。可在安装了 Git 的电脑上仅取本轮目录。若归档分支合并后已删除，将下方分支名改为 `main`。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse --depth=1 \
  --branch codex/ema-r-wait50-20261223 https://github.com/r1293870729-dev/soma.git soma-wait50
cd soma-wait50
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set --no-cone '/results/generated/soma_wait50_confirm_20261223/'
cd results/generated/soma_wait50_confirm_20261223/workspace
```

在浏览器打开 `reports/index.html`。可用以下命令先校验归档，再用 Python 3.12 标准库复算已有记录。复算会在本地刷新报告时间。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify_analysis.py --final
python3 -B report.py --rebuild
```

[运行说明](workspace/START_HERE.md) 列出从头训练所需的图像缓存和设备条件。归档保留了实验代码、角色索引和测量结果，不含原始图像、模型权重或本机配置。
