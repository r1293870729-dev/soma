# 运行和复算

本目录与 soma_ema_p3_20261218 和 soma_ema_common_20261216 同级。保留整个本地目录可直接核对。轻量压缩包只包含本次代码、方案、结果表和核对摘要。原研究工程、原始权重和新轨迹文件留在本机。运行命令前请保持子目录名称不变。

## 只读核查

下列命令从本机已保存的实验记录复核统计和逐步启用区间，使用 Python 3.9 或更高版本，无需 GPU。

```bash
cd soma_ema_capacity_side_20261218
python3 -B validate.py
```

已验证的 PyTorch 环境使用 Python 3.12、PyTorch 2.6.0 和 NumPy 2.0.2。原代码会固定 CPU 线程数。下列命令复查 24 条轨迹、两种延迟、两种代表性时长下的 96 个完整启用序列，并检查输出维度和主干参数不变。

```bash
PY="python3"
"$PY" -B online_readout.py
```

## 原始研究与本轮实验

以下程序会在本目录写入本轮结果。已完成且校验匹配的训练和探针结果将复用。复算过程无需下载数据。若希望完全从头开始，在新的独立输出树中使用同名的本目录和原工程副本，保留代码、方案及锁文件，不拷贝旧的 streams、estimated、runtime、native 子目录。模型训练和探针计算可能耗时。

```bash
set -e
PY="python3"
"$PY" -B audit.py
"$PY" -B parents.py
"$PY" -B trial.py
"$PY" -B refresh.py
"$PY" -B equal_width.py
"$PY" -B native_edit.py
"$PY" -B summary.py
"$PY" -B effect.py
"$PY" -B temporary.py
"$PY" -B coverage.py
"$PY" -B validate.py
"$PY" -B online_readout.py
```

## 接口

- online_readout.TemporaryReadout(source, seed, duration=200, delay=0) 每条 controlled 轨迹初始化一次。每一步在完成训练更新后调用 update(ema_R)，传入无标签 EMA-R 标量或预热期的 None。read(model, x) 输出 8 或 16 维特征，不改变解码器。下游分类头须匹配输入维度，本实验在评测时独立拟合探针。
- native_edit.edit(d, tr, t, slot) 是另一条原生扩维检查路径。要求原始 controlled 数据流、原生 CPU 训练器、申请步和从 1 开始的申请序号。返回选出的训练器、所有备选分支及审计字段。原生快照试验在每次申请从未编辑轨迹出发，独立比较候选。此接口未接管正在运行的主项目。
- capacity.py 和 trial.py 用于同轨迹确定性潜变量读出实验。refresh.py 对检查点重估解码系数。equal_width.py 固定使用 8 个附加特征。temporary.py 使用各方法共享的正交投影，只改变启用时刻，记录全部 40 种延迟与时长组合。

## 结果文件

- audit.json 包含原有方法选择与哈希检查摘要。results.json 保存本轮主比较，means.csv 汇总均值，by_stream.csv 与 by_seed.csv 分列生成器与种子。
- temporary_summary.csv 中的 coverage 是 96 个离散探针时点中启用了附加读出的次数。coverage.csv 同名列若在明细出现，表示切换后某个窗口内实际覆盖的步数百分比。两种分母不同。
- native_effects.csv 中的 gain 是同维继续训练 MSE 减去某候选 MSE，正值为改善。native_summary.csv 保存全部候选和实际选择。估计对象限于申请点之后的下一次独立测量。
- 新训练轨迹存放于 streams，已选读出与探针成绩存放于 estimated，原生快照试验位于 native。原始完整结果和额外记录均可在本机核对。
