"""Score the fixed T1 pairs and render the second-round, seed and ablation breakdowns."""
import csv
from io import StringIO
from pathlib import Path
from statistics import mean
import tempfile
import os

import numpy as np

from encoder_decoder_v1 import EncoderDecoder
from .metrics.__main__ import read_expression
from .metrics.t1 import T1Scorer, aggregate
from .real_t1 import checksum
from .stage4 import read, verify
from .stage5 import BATCHES, EVIDENCE, PANEL, now, publish
from .stage5_score import TARGET
from .stage5_v087_predictions import forecast_path, latent_variance, ready
from .stage5_v087_protocol import fingerprint, locked, require
from .stage5_v087_selection import B0, CP, FIELDS, METRICS, summarize
from .t1_baselines import _panel


def consistent(path, record):
    if path.exists():
        require(read(path) == record, f'Conflicting sealed record: {path}')
    else:
        publish(path, record)


def opening(root, seal, predictions, *, create=False, count=59):
    path = root / 'target-access.json'
    fixed = dict(seal=seal, predictions_sha256=predictions, predictions_complete=count, path=str(TARGET))
    if create and not path.exists():
        publish(path, dict(**fixed, opened_utc=now()))
    record = read(path)
    require(all(record[k] == v for k, v in fixed.items()), 'Target access belongs to another prediction manifest')


def anchor_pairs(a):
    return {k: (a['floor'][k], a['ceiling'][k]) for k in METRICS}


def check_row(row, job, batch, seal, prediction, anchor, pairs):
    require(all(row[k] == v for k, v in job.items()) and
            (row['batch'], row['seal'], row['prediction_sha256'], row['anchors_sha256'])
            == (batch, seal, prediction, anchor), 'Score receipt does not match forecast or anchors')
    require(np.isfinite([row[k] for k in FIELDS]).all(), 'Nonfinite paired score')
    evaluated = aggregate(row, pairs)
    require(all(row[k] == v for k, v in evaluated.items()), 'Score differs from per-forecast t1.aggregate')
    require(row['receipt_sha256'] == fingerprint({k: v for k, v in row.items() if k != 'receipt_sha256'}),
            'Score receipt checksum mismatch')


def score_files(root, f):
    return [root / b / (name + '.json') for b in BATCHES for name in ['anchors', *(j['id'] for j in f['jobs'])]]


def score_manifest(root, f, seal, predictions):
    return dict(seal=seal, predictions_sha256=predictions,
                files={str(p.relative_to(root)): checksum(p) for p in score_files(root, f)})


def score(root, early_root=None):
    f, seal = locked(root, early_root)
    entries, predictions = ready(root, f, seal)
    score_predictions(root, f, seal, entries, predictions)


def score_predictions(root, f, seal, entries, predictions):
    done = root / 'scores-complete.json'
    if done.exists():
        opening(root, seal, predictions, count=len(f['jobs']))
        consistent(done, score_manifest(root, f, seal, predictions))
        return
    panel = _panel(PANEL)
    decoder = EncoderDecoder.load()
    opening(root, seal, predictions, create=True, count=len(f['jobs']))
    verify(TARGET, f['target_sha256'])
    jobs = f['jobs']
    reference = read_expression(forecast_path(root, next(j for j in jobs if j['arm'] == 'copy_last')),
                                panel, submitted=True)
    for b in BATCHES:
        folder = root / b
        folder.mkdir(exist_ok=True)
        truth, ceiling = (read_expression(TARGET, panel, EVIDENCE / b / (side + '_rows.npy'),
                                          expected_rows=f['target_per_half']) for side in ('truth', 'ceiling'))
        scorer = T1Scorer(truth, reference, seed=f['scorer_seed'])
        floor, top = scorer.raw(reference), scorer.raw(ceiling)
        historical = read(EVIDENCE / b / 'metrics.json')['raw']
        for values, name in [(floor, 'copy_last'), (top, 'ceiling')]:
            np.testing.assert_allclose([values[k] for k in METRICS], [historical[name][k] for k in METRICS],
                                       rtol=1e-6, atol=1e-7)
        anchors = dict(seal=seal, batch=b, floor=floor, ceiling=top,
                       truth_latent_variance=latent_variance(decoder.encode(truth, panel)))
        pairs = anchor_pairs(anchors)
        np.testing.assert_allclose([aggregate(v, pairs)['score'] for v in (floor, top)], [50., 100.])
        anchor_path = folder / 'anchors.json'
        consistent(anchor_path, anchors)
        anchor_digest = checksum(anchor_path)
        for j in jobs:
            out = folder / (j['id'] + '.json')
            prediction = entries[j['id']]['sha256']
            if out.exists():
                row = read(out)
            else:
                raw = floor if j['arm'] == 'copy_last' else scorer.raw(
                    read_expression(forecast_path(root, j), panel, submitted=True))
                row = dict(**j, batch=b, seal=seal, prediction_sha256=prediction, anchors_sha256=anchor_digest,
                           **raw, **aggregate(raw, pairs))
                row['receipt_sha256'] = fingerprint(row)
            check_row(row, j, b, seal, prediction, anchor_digest, pairs)
            if j['arm'] in historical:
                np.testing.assert_allclose([row[k] for k in METRICS], [historical[j['arm']][k] for k in METRICS],
                                           rtol=1e-6, atol=1e-7)
            if not out.exists():
                publish(out, row)
        print('Scored', b, len(jobs), 'forecasts', flush=True)
    consistent(done, score_manifest(root, f, seal, predictions))


def write_text(path, content):
    if path.exists():
        require(path.read_text() == content, f'Conflicting report: {path}')
        return
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.stage5-tmp-') as tmp:
        staged = Path(tmp) / 'text'
        staged.write_text(content, encoding='utf-8')
        os.link(staged, path)


def markdown(result):
    pick = result['selection']
    lines = ['# v0.8.7 阶段 5 配对复评', '',
             'v0.8.6 是事前封存、首次开闸的验证。本轮是审阅其归因结果并拆解 eval1 后的第二轮精修验证。'
             '模型训练与早检仅使用 E8.5 和 E9.5。封存时固定阻尼 1.0 和 0.75，'
             '用此前未拆解的 eval2/eval3 检验泛化。三批使用历史本地工作切片。',
             '', f'封存标杆为 {B0}。本轮 B* 为 **{pick["benchmark"]}**，推荐 **{pick["selected"]}**。',
             '以下总分先逐份按 t1.aggregate 换算，再批内平均种子，最后等权平均批次。显示值经舍入，判定使用原精度。',
             '', '主门槛要求三批总分超过双基线，四项均优于 pseudobulk_shift，DCS、MMD²、CSS 均优于 copy_last，'
             '且 DCS ≥ 0.11、MMD² ≤ 0.080、CSS ≤ 0.0065。旧口径沿用四项绝对下限（含 DES ≥ −0.05）'
             '和旧版相对基线条件。严格口径要求每一批的四项指标均不劣于该批较优基线。',
             'CP10K 对照通过主门槛、eval2/eval3 严格超过 B0，且三批总分胜出（同分取较低 MMD²）时升为 B*。',
             '新候选进入决赛还须在 eval2/eval3 严格超过 B*。桶内按三批总分、再按较低 MMD² 排序。'
             '路线二 A/B 差距小于 0.5 分时取 B，路线二与路线三差距小于 1.0 分时取路线二。',
             '', '| 方法 | eval1 | eval2/eval3 | 三批 | DES | DCS | MMD² | CSS | 主门槛 | 旧口径 | 严格口径 | 决赛 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|']
    def scores(g):
        return ' | '.join(f"{g[k]['score']:.5f}" for k in ('eval1', 'eval23', 'overall'))
    for a, g in result['groups'].items():
        values = ' | '.join(f"{g['overall'][k]:.7g}" for k in METRICS)
        flags = result['gates'].get(a)
        gates = ' | '.join(('通过' if flags[k] else '未通过') if flags else '基线'
                           for k in ('main', 'historical', 'strict'))
        finalist = '是' if a in pick['finalists'] else '否'
        lines.append(f'| {a} | {scores(g)} | {values} | {gates} | {finalist} |')
    lines.extend(['', '## 训练种子分拆', '', '| 方法 | 训练种子 | eval1 | eval2/eval3 | 三批 |',
                  '|---|---:|---:|---:|---:|'])
    for a, g in result['groups'].items():
        for seed, item in g['by_training_seed'].items():
            lines.append(f'| {a} | {seed} | {scores(item)} |')
    lines.extend(['', '## 配对归因与潜空间诊断', '',
                  f'{CP} 减去 {B0}，逐批、逐训练种子、逐输出种子配对，再平均差值。',
                  '', '| 分拆 | Δ总分 | ΔDES | ΔDCS | ΔMMD² | ΔCSS |', '|---|---:|---:|---:|---:|---:|'])
    delta = result['cp10k_mean_difference']
    for label, item in [(b, delta['batches'][b]['mean']) for b in BATCHES] + [
            ('eval2/eval3', delta['eval23']), ('三批', delta['overall'])]:
        values = ' | '.join(f'{item[k]:+.7g}' for k in ('score', *METRICS))
        lines.append(f'| {label} | {values} |')
    lines.extend(['', '预测方差取重采样前动力学直接输出的 30 维原始坐标，逐维计算总体方差后求和。'
                  '表达列为每份预测的细胞 expm1 行和中位数，再对种子取均值。', '',
                  '| 方法 | 潜空间总方差 | median_expm1_sum | CP10K 相对 B0 三批配对 Δ总分 |', '|---|---:|---:|---:|'])
    for a, d in result['diagnostics'].items():
        var = d['latent_variance']
        value = f'{var:.5f}' if var is not None else '无动力学输出'
        paired = f"{delta['overall']['score']:+.7g}" if a == CP else '—'
        lines.append(f"| {a} | {value} | {d['median_expm1_sum']:.5f} | {paired} |")
    for b, value in result['truth_latent_variance'].items():
        lines.append(f'| {b} 实测编码 | {value:.5f} | — | — |')
    lines.extend(['', '本轮到 E10.5 为止。E12.5 的胜出模型及适用训练种子待书面确认。'])
    return '\n'.join(lines) + '\n'


def report(root, early_root=None):
    f, seal = locked(root, early_root)
    entries, predictions = ready(root, f, seal)
    report_predictions(root, f, seal, entries, predictions, summarize, markdown)


def report_predictions(root, f, seal, entries, predictions, summarize, markdown, supplement=None):
    opening(root, seal, predictions, count=len(f['jobs']))
    require(read(root / 'scores-complete.json') == score_manifest(root, f, seal, predictions),
            'Incomplete or modified paired evaluation')
    rows, truth = [], {}
    for b in BATCHES:
        anchor_path = root / b / 'anchors.json'
        a = read(anchor_path)
        require((a['seal'], a['batch']) == (seal, b), 'Wrong batch anchors')
        truth[b] = a['truth_latent_variance']
        digest = checksum(anchor_path)
        for j in f['jobs']:
            row = read(root / b / (j['id'] + '.json'))
            check_row(row, j, b, seal, entries[j['id']]['sha256'], digest, anchor_pairs(a))
            rows.append(row)
    result = summarize(rows, f['jobs'])
    diag = {}
    for arm in result['groups']:
        subset = [entries[j['id']] for j in f['jobs'] if j['arm'] == arm]
        latent = [d['latent_variance'] for d in subset if d['latent_variance'] is not None]
        diag[arm] = dict(latent_variance=mean(latent) if latent else None,
                         median_expm1_sum=mean(d['median_expm1_sum'] for d in subset))
    result.update(seal=seal, paired_scores=len(rows), diagnostics=diag, truth_latent_variance=truth,
                  official_working_rows_confirmed=False)
    if supplement:
        supplement(result, rows, entries, f)
    consistent(root / 'results.json', result)
    buf = StringIO()
    table = csv.DictWriter(buf, fieldnames=('batch', 'arm', 'id', 'train_seed', 'seed', *FIELDS),
                           extrasaction='ignore', delimiter='\t', lineterminator='\n')
    table.writeheader()
    table.writerows(rows)
    write_text(root / 'paired-scores.tsv', buf.getvalue())
    write_text(root / 'summary.md', markdown(result))
    print('Selection', result['selection'], flush=True)
    return result
