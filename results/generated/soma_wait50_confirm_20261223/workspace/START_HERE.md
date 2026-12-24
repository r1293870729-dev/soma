# EMA-R 等待时间独立复核

直接打开 reports/index.html 即可查看完整离线面板。reports/STATUS.md 汇总主要发现。每一行 BA 都用百分数表示，差值单位是百分点。图像子组属于事后分析。

解压后可在本目录执行下列命令复算所有主要结果。使用 Python 3.12 标准库，无需训练或联网。在重新生成报告前，可用 shasum -a 256 -c SHA256SUMS 核对归档文件。

```bash
python3 -B verify_analysis.py --final
python3 -B report.py --rebuild
```

包内含训练及分析代码、冻结方案、各来源已锁定的样本角色、全部 120 条父轨迹的逐步观测、时钟、分支验收、探针分数和图表。验收日志仅保留数值核验及告警行。未包含图像数据、模型文件、机器路径或上一轮试验记录。不要在结果包中启动新训练。

若要从头训练，另建新的工作目录，复制根目录代码、方案、锁文件、engine，创建空的 logs、runs 和 reports。需要原本的图像缓存、Apple MPS、PyTorch 2.6 和 NumPy 2.0。新建 engine/local.json，并将 image_project 与 old_data_project 分别指向四数据集缓存工程和历史数据工程。复现时保持源数据身份映射及软件配置一致。数据和本机配置均需另行提供。
