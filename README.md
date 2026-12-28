# Virtual Embryo T1 · v1.1.0

从 E8.5 和 E9.5 两期非配对的单细胞转录组观测，预测 E10.5 的基因表达分布和细胞类型组成。加权 PCA 将细胞映射到共享的 30 维空间，带权随机微分方程描述位置和相对丰度的演化，两部分回归模型恢复基因表达。

本仓库提供统计学习课程报告使用的 **v1.1.0** 实现、拟合权重、样本划分行号及复现脚本。模型为 C0，外推时按 E9.5 实测起点类型选取漂移和增长率。第 4 节使用本地回顾性评价，无需向竞赛平台提交预测。

## 1. 安装与自检

在仓库根目录使用 Python 3.10。原实验使用 Python 3.10.14、CPU 和单线程。依赖以根目录的 `requirements.txt` 为准。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B -m virtual_embryo --version
python -B -m unittest discover -s tests/v110 -v
```

版本命令应输出 `1.1.0`。自检用合成数据，覆盖缓存缺失时的样本选择、文件校验、模型默认设置和图表导出。

## 2. 数据来源与预处理

访问 [Virtual Embryo Challenge 数据页](https://virtualembryo.ai/challenge/data)，按官方流程登录并获取有权使用的 Task 1 文件。下列命令假定文件位于仓库根目录的 `data/`。仓库不分发原始观测、细胞条码、逐细胞潜坐标或验证答案。

| 文件 | 用途 |
| --- | --- |
| `E8.5_RNA.h5ad` | 复现 SV-CM 的早期训练样本占比。单次预测不需要该文件。 |
| `E9.5_RNA.h5ad` | 提取协议指定的 1,706 个参考细胞，供预测和评价使用。 |
| `E10.5_RNA.h5ad` | 仅用于预测完成后的回顾性评价与绘图。需要官方验证数据访问权限。 |

原始文件按来源顺序读取，无需自行筛选、归一化或重排行列。程序核对文件 SHA-256，使用原始 `.X` 中经 CP10K 和 log1p 处理的表达，按基因名对齐列，用冻结编码器计算潜坐标。训练样本索引在 `splits/`，参考和评价行号在 `virtual_embryo/assets/validation/` 与 `virtual_embryo/assets/1.1.0/validation/`。所有行号均从 0 开始。

E10.5 验证数据有单独的访问条件。获取验证答案会影响 P2 提交资格，请先阅读[竞赛规则](https://virtualembryo.ai/challenge/rules)和[使用条款第 14 条](https://virtualembryo.ai/challenge/terms)。本仓库不执行登录、下载、授权选择或提交。

## 3. 运行一次预测

```bash
python -B -m virtual_embryo --reference-file data/E9.5_RNA.h5ad --output runs/forecast-53-17
```

默认训练种子为 53，输出种子为 17。预期输出为 `prediction.h5ad`、`endpoints.npz` 和 `run.json`。预测矩阵有 1,706 行和 32,285 列。终点按权重系统重采样，解码器先抽样检出与正表达，再逐行归一化到 CP10K。各次运行使用新的输出目录。

## 4. 复现课程报告中的实验结果

```bash
python -B reproduce.py --early data/E8.5_RNA.h5ad --reference data/E9.5_RNA.h5ad --target data/E10.5_RNA.h5ad --out runs/report-110
```

只需评分与分布图时可省略 `--early`。脚本先从同一批 E9.5 细胞生成两组预测，再读取 E10.5。原地组仅解码，动力学组先外推一天并按权重重采样，再使用同一解码器。直接复制 E9.5 的表达是校准分数的参照。训练种子为 31、53、79，输出种子为 17、29、43，评分种子为 0。原地组按输出种子复用，九份外推预测在五批评价中复用。因此 45 个配对共享样本和预测。

| 报告位置 | 程序输出 | 统计口径 |
| --- | --- | --- |
| 4.1 原地解码对照 | `paired.tsv`、`scores.json` | 每批先对九个配对取均值，再对五批等权平均。计分保留未舍入的原始指标。 |
| 4.2 潜空间分布 | `bins.csv`、`distribution-plot.tex` | 53/17 的带权终点与 E10.5 全量实测投影，共用 54 × 54 网格。每格为总质量的百分比，灰度用立方根映射。 |
| 4.3 细胞类型占比 | `composition.json`、`svcm-plot.tex` | 比较五批实测与九组预测。提供 E8.5 文件时额外输出 SV-CM 的历史曲线。 |

图是 TikZ 片段，可在载入 `tikz` 的中文 XeLaTeX 文档中直接插入。类型按编码器的 `coarse_label` 规则归并，对齐两期共有的 14 类，其余并入“其他”。模型占比为终点类型概率的加权均值。总变差距离为各类占比绝对误差之和的一半，每一批与每一组预测分别比较后等权平均。E9.5 训练样本的占比和外推起点占比分别计算。

## 5. 实现与复核

- [编码与解码](encoder_decoder_v1/encoder_decoder.py)及[参数拟合](encoder_decoder_v1/prepare_model.py)使用共享坐标，权重在 `encoder_decoder_v1/model/`。
- [动力学训练](virtual_embryo/dynamics.py)调用[运动预训练](embryo_dynamics/train.py)和[增长率联合微调](embryo_dynamics/stage3.py)。本次复现使用 `virtual_embryo/assets/1.1.0/{31,53,79}/prior.pt`，不重新拟合。
- [外推与重采样](virtual_embryo/pipeline.py)、[配对评价](reproduce.py)及[绘图](report_graphics.py)对应报告中的计算步骤。T1 指标依据 [veckit 的固定版本](https://github.com/aristoteleo/veckit/blob/cc3859ab2a2305efc4544815d3f44f660efa77d4/T1/metrics_v2.py)，保留[原许可](embryo_dynamics/metrics/LICENSE.veckit)。
- [版本与验证说明](REPRODUCIBILITY.md)记录公开版的数据读取方式、环境差异及测试范围。

## 数据致谢

感谢 Virtual Embryo Challenge 和加州大学圣迭戈分校（UC San Diego）Neil Chi 教授团队提供数据，特别致谢 Qingquan Zhang 博士与 Neil Chi 教授。数据使用与公开展示须遵守[官方条款](https://virtualembryo.ai/challenge/terms)。

