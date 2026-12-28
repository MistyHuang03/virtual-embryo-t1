"""Full-precision paired Route6 selection and reproduction of the four archived controls."""
import numpy as np

from .stage4 import read
from .stage5 import BATCHES
from .stage5_ebc_protocol import ARMS
from .stage5_v087_protocol import HISTORICAL_SEAL, HISTORY, require
from .stage5_v087_selection import B0, CP, FIELDS, selection as historical_selection, split
from .stage5_v087_selection import summarize as historical_summary


def select(groups, gates):
    benchmark = historical_selection(groups, gates)['benchmark']
    base = groups[benchmark]
    differences = {}
    finalists = [benchmark]
    for arm in ARMS.values():
        group = groups[arm]
        differences[arm] = {
            b: group['batches'][b]['mean']['score'] - base['batches'][b]['mean']['score'] for b in BATCHES
        }
        differences[arm]['eval23'] = group['eval23']['score'] - base['eval23']['score']
        if gates[arm]['main'] and group['eval23']['score'] > base['eval23']['score']:
            finalists.append(arm)
    def rank(arm):
        return -groups[arm]['overall']['score'], groups[arm]['overall']['mmd_u'], arm
    return dict(benchmark=benchmark, candidates=list(ARMS.values()), differences_vs_benchmark=differences,
                finalists=finalists, selected=min(finalists, key=rank))


def summarize(rows, jobs):
    result = historical_summary(rows, jobs)
    result['selection'] = select(result['groups'], result['gates'])
    return result


def reproduce(result, rows, entries, f):
    prior = {}
    for j in f['jobs']:
        if not j['archived']:
            continue
        for b in BATCHES:
            path = HISTORY / b / (j['id'] + '.json')
            old = read(path)
            require(old['seal'] == HISTORICAL_SEAL and old['batch'] == b and
                    all(old[k] == j[k] for k in ('id', 'arm', 'train_seed', 'seed')),
                    'Historical score belongs to a different prediction')
            prior[b, j['id']] = old
    for r in rows:
        old = prior.get((r['batch'], r['id']))
        if old is not None:
            np.testing.assert_allclose([r[k] for k in FIELDS], [old[k] for k in FIELDS],
                                       rtol=1e-6, atol=1e-7, err_msg=r['id']+' '+r['batch'])
    comparison = {}
    for arm in dict.fromkeys(r['arm'] for r in prior.values()):
        historical = split([r for r in prior.values() if r['arm'] == arm])
        actual = result['groups'][arm]
        parts = {}
        for label in (*BATCHES, 'eval23', 'overall'):
            old, new = (v['batches'][label]['mean'] if label in BATCHES else v[label]
                        for v in (historical, actual))
            parts[label] = dict(historical=old, reproduced=new, difference={k: new[k]-old[k] for k in FIELDS})
        comparison[arm] = parts
    result.update(historical_reproduction=comparison, qualification=f['qualification'],
                  prediction_diagnostics={name: {k: v for k, v in entry.items() if k != 'job'}
                                          for name, entry in entries.items()})


def markdown(result):
    pick = result['selection']
    lines = ['# v0.8.7 · Route6 配对复评', '',
             '本轮沿用历史 E10.5 的三批本地切片。此前已审阅历史结果。本次预测在开闸前封存。',
             '原 v0.8.7 的 3B 正式早检已停止。Route6 沿用 v0.8.6 权重，以本族六份独立 EB 校准的早检记录取得参评资格。',
             f"锁定 γ = {result['qualification']['gamma']}。评分后确定 B* 为 **{pick['benchmark']}**。",
             f"决赛入围：{', '.join(pick['finalists'])}。最终胜者为 **{pick['selected']}**。",
             '每份预测先按当批锚点计算 t1.aggregate，再对当批种子取均值，最后三批等权。所有判定使用全精度。',
             'CP10K 通过主门槛、eval2/3 严格胜过 B0，且三批总分更高（同分取较低 MMD²）时升为 B*。'
             '两个 EBC 候选分别过主门槛且 eval2/3 严格超过 B* 才能入围。决赛依次按三批总分降序、MMD² 升序和方法名称升序选择。',
             '主口径按全精度配对基线和已发表界值比较，保留 DCS、MMD²、CSS 的绝对门槛。'
             '旧口径包含 DES 绝对门槛。严格口径逐批检验四项原始指标均不劣于当批较优基线。',
             '', '| 方法 | eval1 | eval2 | eval3 | eval2/3 | 三批 | DES | DCS | MMD² | CSS | 主口径 | 旧口径 | 严格口径 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    def format_values(values):
        return ' | '.join(f'{v:.9g}' for v in values)
    for arm, group in result['groups'].items():
        flags = result['gates'].get(arm)
        status = ' | '.join(('通过' if flags[k] else '未通过') if flags else '基线'
                            for k in ('main', 'historical', 'strict'))
        scores = [group['batches'][b]['mean']['score'] for b in BATCHES]
        scores.extend([group['eval23']['score'], group['overall']['score']])
        lines.append(f"| {arm} | {format_values(scores)} | {format_values(group['overall'][k] for k in FIELDS[:-1])} | {status} |")
    lines += ['', '## 训练种子分拆', '', '| 方法 | 训练种子 | eval1 | eval2 | eval3 | eval2/3 | 三批 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm, group in result['groups'].items():
        for seed, item in group['by_training_seed'].items():
            values = [item['batches'][b]['mean']['score'] for b in BATCHES]
            values.extend([item['eval23']['score'], item['overall']['score']])
            lines.append(f"| {arm} | {seed} | {format_values(values)} |")
    lines += ['', '## 新候选相对 B* 的总分差', '', '| 方法 | eval1 | eval2 | eval3 | eval2/3 |',
              '|---|---:|---:|---:|---:|']
    for arm, gains in pick['differences_vs_benchmark'].items():
        lines.append(f"| {arm} | {format_values(gains[b] for b in (*BATCHES, 'eval23'))} |")
    lines += ['', f'## {CP} 相对 {B0} 的配对净效应', '',
              '| 范围 | ΔDES | ΔDCS | ΔMMD² | ΔCSS | Δ总分 |', '|---|---:|---:|---:|---:|---:|']
    delta = result['cp10k_mean_difference']
    for label in (*BATCHES, 'eval23', 'overall'):
        values = delta['batches'][label]['mean'] if label in BATCHES else delta[label]
        lines.append(f"| {label} | {format_values(values[k] for k in FIELDS)} |")
    lines += ['', '## 潜空间与表达诊断', '',
              '潜方差取重采样前原始 30 维坐标的逐维总体方差之和。表达列为各预测 expm1 行和中位数的均值。',
              '', '| 方法 | 潜方差 | 表达行和 |', '|---|---:|---:|']
    for arm, item in result['diagnostics'].items():
        v = item['latent_variance']
        value = f'{v:.9g}' if v is not None else '无动力学输出'
        lines.append(f"| {arm} | {value} | {item['median_expm1_sum']:.9g} |")
    lines.extend(f'| {b} 实测编码 | {v:.9g} | — |' for b, v in result['truth_latent_variance'].items())
    lines += ['', '## 历史对照复现', '',
              '| 方法 | 历史三批总分 | 复算三批总分 | 差值 |', '|---|---:|---:|---:|']
    for arm, values in result['historical_reproduction'].items():
        item = values['overall']
        lines.append(f"| {arm} | {format_values(item[k]['score'] for k in ('historical','reproduced','difference'))} |")
    lines += ['', '逐批逐训练及输出种子的原始四项与总分见 paired-scores.tsv。批次锚点、逐份校准技能和原始值见 eval1 至 eval3。',
              'results.json 含全部训练种子分拆、逐份诊断、历史对照均分和判定明细。本轮停在 E10.5。']
    return '\n'.join(lines)+'\n'
