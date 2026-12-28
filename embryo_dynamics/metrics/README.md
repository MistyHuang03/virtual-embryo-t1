# Virtual Embryo T1 评价

真实数据 t=2 对应 E10.5。三份输入均为细胞 × 基因的非负有限 log-normalized 表达，列顺序与官方验证面板一致。预测由 t=1 实测 E9.5 的潜坐标推进后解码，真值为实测 E10.5 表达，reference 为实测 E9.5 表达。评分只读取表达矩阵。

## 实现依据

实现以竞赛评分页和面板配置为准，固定 `veckit` 的 `cc3859ab2a2305efc4544815d3f44f660efa77d4`。公开函数定义原始指标，T1 封装定义其报告小数位。每项用该 board 发布的 floor 和 ceiling 算 skill 后加权。缺失或未定义的正式指标计零 skill。代码按基因分块求 MWU 和 CSS，保留全面板的 BH 校正和同一组随机样本。MMD 对样本少于 30 的小输入按样本数再限 PCA 维数，真值无非零距离时返回缺失。 [评分页](https://virtualembryo.ai/challenge/evaluation?section=scoring&task=1) · [面板](https://virtualembryo.ai/challenge/panels/index.json) · [core_metrics.py](https://github.com/aristoteleo/veckit/blob/cc3859ab2a2305efc4544815d3f44f660efa77d4/common/core_metrics.py) · [T1 公共封装](https://github.com/aristoteleo/veckit/blob/cc3859ab2a2305efc4544815d3f44f660efa77d4/T1/metrics_v2.py)

| 指标与输出键 | 权重 | 计算 |
| --- | ---: | --- |
| DES · `de_score` ↑ | 25% | 真值对 reference 逐基因双侧 Mann–Whitney U 检验，BH 0.05，均值差绝对值至少 0.25。按真值上下调数量选预测变化的两端，同方向重合率扣除 reference 均值正反向排名中较高的背景重合率。 |
| DCS · `de_direction` ↑ | 25% | 预测与真值对 reference 的均值差之间的 Spearman 偏相关，控制 reference 基因均值的秩。退化端点按公共实现处理。 |
| MMD · `mmd_u` ↓ | 30% | 真值拟合最多 30 维 PCA，每侧最多 2,000 行，以真值非零平方距离中位数定 RBF 带宽。平均五个带宽的无偏 MMD²，保留有限样本下的负值。 |
| CSS · `variogram` ↓ | 20% | 每侧最多 1,500 行。随机抽 20,000 对基因后丢弃自配对，对每对比较两侧的平均 `abs(x_i - x_j) ** 0.5`，再取平方差的均值。 |

若 `d = m - ceiling`（越小越好）或 `d = ceiling - m`（越大越好），skill 为 `gap / (gap + max(d, 0))`，其中 `gap = abs(floor - ceiling)`。floor 为 50 分，ceiling 为 100 分。JSON `raw` 保存全精度四项，`metrics` 保存公开封装的报告精度，`score` 按后者和公布锚点计算。

## 真实 t=2

从项目根目录运行。需要 [官方基因文件](https://virtualembryo.ai/challenge/panels/T1__val.genes.txt) 和 E10.5、E9.5 的评分工作集。已切好的文件可直接传入。全量文件应传入有序的零基工作集行号 `.npy`。官方工作集取原始阶段的约 10%，随后将目标拆半。验证使用 1,249 行真值和 1,706 行 reference，预测为 1,000–5,118 行。基因、行数和表达范围可本地核对，工作集行身份须从数据来源确认。 [官方数据规范](https://virtualembryo.ai/challenge/data)

```sh
export PYTHONPATH="$PWD/code:$PWD"
python3.10 -m pip install -r code/embryo_dynamics/metrics/requirements.txt
python3.10 -m embryo_dynamics.metrics \
  --prediction predicted_E10.5.h5ad --target E10.5_RNA.h5ad \
  --reference E9.5_RNA.h5ad --genes T1__val.genes.txt \
  --target-rows E10.5_board_rows.npy --reference-rows E9.5_board_rows.npy \
  --output code/runs/t1-val-example/t2_t1_val.json
```

生成预测时，将 `predict(..., (2,), seed=...)[2]` 用 `sample_prediction(..., n_samples=2000, seed=...)` 转成等权样本。确认粒子的 `representation_id` 与解码器 `model_id` 一致，再将其潜坐标传入 `EncoderDecoder.decode`。用解码器 `output_genes` 映射至验证面板顺序，将结果写入预测 `.h5ad` 的 `.X`。任意同列顺序的实测子集可用 `T1Scorer(target, reference).raw(prediction)` 计算原始四项。

## 二维 toy

二维坐标直接作为两个特征。DCS 去除 reference 秩后没有可用的自由度，返回 0。DES 的显著集合可能为空，或 reference 正反排序已覆盖全部真值差异，结果为缺失。仍记录两项，选型用 MMD² 与 CSS，并将两项权重归一化为 60% 和 40%。二维 CSS 只有一对特征，使用原 variogram 的绝对差定义。

每组种子的真值按种子 0 划分为不重叠两半，前半用于评分，后半用于 ceiling，实测 t=1 直接复制用于 floor。若某项 floor 优于或等于 ceiling，该项记录原始误差，校准权重由其余可用项重新归一化。预测粒子为非均匀质量时按质量用固定种子有放回抽样，等权粒子保留原样。验证两条路径均以实测 t=1 为 reference。选型最小化平均 `100 - toy 分`。预测阶段从留出 t=1 连续外推，以同次留出起点作 reference。t=4 的独立真值只在选型封存后读取。

```sh
export PYTHONPATH="$PWD/code:$PWD"
run=code/runs/t1-toy-example
python3.10 -m benchmarks.workflow select \
  --source code/runs/v0.4.3-drift-ansatz-final --output "$run/selection" --toy-t1
python3.10 -m benchmarks.workflow predict --selection "$run/selection" --output "$run/prediction"
```

预测自动沿用选型记录中的协议。查看 `prediction/metrics.json` 内的逐种子四项、锚点和校准分，以及 `prediction/summary.md` 内的 t=2、4 原始误差。两个时点或不同算例的锚点来自各自的目标，比较误差时优先看同一算例同一时点的原始值。
