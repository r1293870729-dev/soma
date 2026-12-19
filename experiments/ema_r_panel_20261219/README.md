# SOMA · EMA-R 结构验收与任务恢复

**[打开交互面板 ↗](https://r1293870729-dev.github.io/soma/ema-r/)**　·　[单文件离线版](../../docs/ema-r/index.html)　·　[实验源码与结果](../../results/generated/soma_ema_r_panel_20261219/workspace)　·　[核验记录](../../reports/local/ema_r_panel_20261219/README.md)

在线版与归档的本机面板使用相同的 HTML。离线查看时，在 GitHub 的单文件页点击 **Download raw file**，在浏览器打开下载的 `index.html`。页面不需要网络、Python、GPU 或登录。顶部可导出精选 CSV，核对版本处可导出参数 CSV。

## 面板读法

选择非零 P3 或固定两次扩维。两组都用单节点、无边、共享和私有各 4 维的 SOMA，只对共享潜变量执行 Grow。固定组每个窗口增加一维，允许到期兜底。P3 组确认上升 100 步后申请，无兜底，按本条 EMA-R 的实际申请次数对齐定时和随机，拒绝不补。次数依赖完整轨迹，属于事后时机对照。面板中的临时读出和覆盖率另用立即启用的规则。

P3 的验收收益为 `G = min(J_pre, J_null) − J_grow`。仅当 `G > C` 才扩维，其中 `C = (0.00016 / 2048) × [ln((d + 2)/(d + 1)) + (3h + 2) × ln(2048)/2]`。d 表示当前共享宽度，h 由骨干网络决定。这个工程系数参与过开发筛选。两支各预热 20 步，拒绝时采用预热后的原结构。可切换 15 个来源和种子组合，逐次查看三项验收损失。

本页精选了 EMA-R 在同一指标上同时领先两个对照的项目。9001–9003 用于规则筛选，四数据集开发均值均领先的结论没有在后续复核中重现。26301–26312 是已查看的旧种子。48101–48112 仅按预定顺序完成 controlled 后停止。67101–67112 的临时读出也只测了 controlled。恢复率只使用非零 P3 的旧种子回放，持续下降和恢复各要求连续两个 50 步测点，主容差为 2 个百分点，观察至 500 步。该分数衡量条件恢复比例。多个测点、任务和嵌套种子不能直接当成独立数据来源。

## 从验证记录重建页面

在仓库根目录使用 Python 3.9 或以上版本。复算脚本只使用标准库和临时目录。请保留默认的 Python 断言检查。`--out` 指定一个尚不存在的文件。只核验时可省略该参数。

```bash
python3 -B experiments/ema_r_panel_20261219/verify_and_build.py --out ./ema-r-local.html
```

无需拉取历史大文件即可单独取出本次提交。下面的命令使用该次任务分支。

```bash
git clone --filter=blob:none --sparse --single-branch --branch codex/ema-r-panel-20261219 https://github.com/r1293870729-dev/soma.git soma-ema
cd soma-ema
git sparse-checkout set docs/ema-r experiments/ema_r_panel_20261219 reports/local/ema_r_panel_20261219 results/generated/soma_ema_r_panel_20261219
python3 -B experiments/ema_r_panel_20261219/verify_and_build.py
```

## 代码与数据

|模块|入口和核对范围|
|---|---|
|[统一训练程序](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_common_20261216)|`streams.py`、`policies.py`、`run9.py`、`unified.py`、`natural/paired.py` 和 `assess.py`。包括模型、受控生成器、图像读取、编辑、种子、训练及探针设置。|
|[非零 P3 实验](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_p3_20261218)|`engine.py`、`screen.py`、`confirm.py`、`check_results.py`。[24 项筛选记录](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_p3_20261218/reports/screen.csv) 与 [552 笔申请](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_p3_20261218/reports/decisions.csv)。|
|[多任务评分](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_p3_probe_audit_20261218)|逐类命中数、支持数和 1692 项末步探针评分。|
|[恢复实验](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_recovery_20261218)|重放、评分、120 次切换的任务测量、未下降与截尾状态、各检查点的分类统计及[四数据集汇总](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_recovery_20261218/reports/by_dataset.csv)。|
|[时机与额外读出](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_capacity_side_20261218)|覆盖率、同轨迹临时读出、容量检查及面板模板。保留[完整末步对照](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_capacity_side_20261218/panel/terminal_comparison.csv)、[各容差的恢复记录](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_capacity_side_20261218/panel/task_recovery_rates.csv)和[完整审阅页](../../results/generated/soma_ema_r_panel_20261219/workspace/soma_ema_capacity_side_20261218/panel/full.html)。|

## 单独准备 controlled 实验

历史实验源文件与结果保持分开。下面的准备命令只在指定的新目录中复制固定输入并生成新的配置指纹。归档中的原始指纹保留用于追溯。它不会训练，也不会更改已有结果。

```bash
python3 -B experiments/ema_r_panel_20261219/prepare_controlled.py ../ema-controlled-run
```

如要另做训练，以下命令在新目录启动固定两次的 controlled 开发组。环境参考 Python 3.12、PyTorch 2.6.0、NumPy 2.0.2。使用 CPU，运行需要时间。

```bash
cd ../ema-controlled-run
python3 -m pip install -r requirements.txt
SOMA_DEVICE=cpu python3 -B unified.py dev b0 controlled up100
```

图像和原始训练资产需另外准备。图像入口 `core/vendor/image_assets.py` 读取 `DATA/image_project/data_cache` 下的标签、身份哈希、CIFAR 观察哈希及 `numeric_paths.json`，并使用 `DATA/old_data_project/data/cifar10` 和 `data/CIFAR-C/{motion_blur,frost}.npy`。只有可信的原始数据才能用于历史加载程序。图像训练原环境是 Apple MPS。历史脚本引用的原始缓存、权重和全步记录不在本次轻量归档内。部分脚本只能在具备完整资产的原始工作区中重放。请使用上述可移植核验入口检查已发布的面板。
