# SciFill-FluoDB

用异构图补齐 FluoDB-Lite 的光物理属性，并在独立的实测标签上检验填补的下游价值。数据口径和论文基准见 [数据审计](docs/fluodb-audit.md)，实测对照见 [实验结果](docs/experiment-results.md)。

初次阅读可以从 [实验入门详解](docs/experiment-walkthrough.md) 开始。

## 运行实验

使用 Python 3.12。将 Figshare 中的 `data.zip` 解压，取 `data/FluoDB-Lite.csv`。CPU 环境可以先从 PyTorch CPU 镜像安装 PyTorch，再安装其余依赖。

```sh
python -m venv .venv
.venv/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m scifill.experiment /path/to/FluoDB-Lite.csv --output results
```

默认运行官方行切分和独立的 Murcko 骨架切分，每种切分使用三个初始化种子。使用 `--help` 查看参数。

## 模型与对照

- 每个荧光团–溶剂对建立一个测量节点，连接到对应的荧光团节点和溶剂节点。两种实体分别编码 Morgan 指纹和描述符，测量编码器加入可见的属性值及掩码。模型按关系聚合测量消息，再把实体状态送回测量节点，由四维回归头输出属性。
- 图模型训练结合单元随机遮盖及两个块遮盖模式。验证和测试查询从训练图读取消息，查询行只在本地使用未遮盖属性。合成遮盖测试测的是部分测量已知时的恢复，包含原始实测 PLQY 零值和低于 100 的消光系数。
- 下游多任务 MLP 仅输入分子和溶剂结构。三组分别使用实测训练标签、实测加训练中位数、实测加图填补。实测权重为 1，填补权重默认 0.25。三组共享初始化种子、预算、验证规则和实测测试子集。下游训练保留 Lite 中的实测 PLQY 零值和低 ε 值。复用论文的下游测试口径，计分时排除 PLQY 零值和实测 ε < 100，ε 在 log10 尺度计分。
- `metrics.json` 包含逐种子填补分数、下游分数和配对 ΔMAE 区间。bootstrap 对官方切分按分子重采样，对骨架切分按骨架重采样，区间基于固定切分与三个种子的平均误差。
- `*-completed-train.csv` 是首个种子的训练折补齐表，保留实测值及逐列填补标记。ε 在此表中为原单位。`*-test-predictions.csv` 保留每个种子和方法的逐行预测及评估掩码，其中 ε 列为 log10 ε。
- `official-completed-full.csv` 用首个种子的官方训练图补齐 Lite 全表，推理时每行可读取自身已观测的辅助属性。该文件用于查看填补结果，实验训练只使用对应的训练折导出。
