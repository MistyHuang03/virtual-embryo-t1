"""Audit proliferation and prototype transport using only the two measured early stages."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import json

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from .diagnostics_early import NAMES, load_early
from .drift.unbalanced_ot import prototypes, product_sinkhorn
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0
from .train import _training_data

S = 'Mcm5 Pcna Tyms Fen1 Mcm7 Mcm4 Rrm1 Ung Gins2 Mcm6 Cdca7 Dtl Prim1 Uhrf1 Cenpu Hells Rfc2 Polr1b Nasp Rad51ap1 Gmnn Wdr76 Slbp Ccne2 Ubr7 Pold3 Msh2 Atad2 Rad51 Rrm2 Cdc45 Cdc6 Exo1 Tipin Dscc1 Blm Casp8ap2 Usp1 Clspn Pola1 Chaf1b Mrpl36 E2f8'.split()
G2M = 'Hmgb2 Cdk1 Nusap1 Ube2c Birc5 Tpx2 Top2a Ndc80 Cks2 Nuf2 Cks1b Mki67 Tmpo Cenpf Tacc3 Pimreg Smc4 Ccnb2 Ckap2l Ckap2 Aurkb Bub1 Kif11 Anp32e Tubb4b Gtse1 Kif20b Hjurp Cdca3 Jpt1 Cdc20 Ttk Cdc25c Kif2c Rangap1 Ncapd2 Dlgap5 Cdca2 Cdca8 Ect2 Kif23 Hmmr Aurka Psrc1 Anln Lbr Ckap5 Cenpe Ctcf Nek2 G2e3 Gas2l3 Cbx5 Cenpa'.split()
SPLITS = ('train', 'holdout')


def corr(x, y, rank=True):
    return float((spearmanr if rank else pearsonr)(x, y)[0])


def fit_predict(x, y, test):
    scale = StandardScaler().fit(x)
    fit = Ridge(alpha=1.).fit(scale.transform(x), y)
    return fit.predict(scale.transform(test))


def leave_one_out(x, y):
    out = np.empty(len(y))
    for train, test in LeaveOneOut().split(x):
        out[test] = fit_predict(x[train], y[train], x[test])
    return dict(rho=corr(out, y), r2=float(r2_score(y, out)), prediction=out.tolist())


def cell_scores(observed, stages, genes):
    masks = [s.split == 'train' for s in stages]
    depth = [np.zeros(len(s.z), dtype=int) for s in stages]
    sums = np.zeros(len(genes))
    for j, (obs, mask) in enumerate(zip(observed, masks)):
        for start in range(0, len(genes), 256):
            cols = slice(start, start + 256)
            block = obs.X[:, cols].tocsc()
            block.eliminate_zeros()
            depth[j] += np.bincount(block.indices, minlength=obs.n_obs)
            sums[cols] += np.asarray(block[mask].sum(axis=0, dtype=np.float64)).ravel()
    bins = np.empty(len(genes), dtype=int)
    for i, rows in enumerate(np.array_split(np.argsort(sums, kind='stable'), 25)):
        bins[rows] = i
    gene_id = {name: i for i, name in enumerate(genes)}
    targets = [[gene_id[g] for g in phase] for phase in (S, G2M)]
    assert len(set(targets[0] + targets[1])) == 97
    not_cc = ~np.isin(np.arange(len(genes)), targets[0] + targets[1])
    rng = np.random.default_rng(17)
    controls = {g: rng.choice(np.flatnonzero(not_cc & (bins == bins[gene_id[g]])), 50,
                              replace=False).tolist() for g in S + G2M}
    # As in AddModuleScore, take the union of per-gene controls within each phase.
    scores = []
    for obs, d in zip(observed, depth):
        record = dict(depth=d)
        for label, phase, target in zip(('S', 'G2M'), (S, G2M), targets):
            control = np.unique([i for g in phase for i in controls[g]])
            for key, ids in [('raw', np.sort(target)), ('control_mean', control)]:
                # Read full consecutive columns efficiently from the backed CSC store.
                weights = np.zeros(obs.n_vars)
                weights[ids] = 1. / len(ids)
                score = np.zeros(obs.n_obs)
                for start in range(0, obs.n_vars, 256):
                    w = weights[start:start+256]
                    if np.any(w):
                        score += obs.X[:, start:start+256] @ w
                record[f'{label}_{key}'] = score
            record[f'{label}_ctrl'] = record[f'{label}_raw'] - record.pop(f'{label}_control_mean')
        scores.append(record)
    coeffs = {}
    for phase in ('S', 'G2M'):
        d = np.concatenate([r['depth'][m] for r, m in zip(scores, masks)])
        y = np.concatenate([r[phase+'_ctrl'][m] for r, m in zip(scores, masks)])
        b, a = np.polyfit(d, y, 1)
        coeffs[phase] = dict(intercept=a, slope=b)
        for r in scores:
            r[phase+'_resid'] = r[phase+'_ctrl'] - (a + b*r['depth'])
    for r in scores:
        for key in ('raw', 'ctrl', 'resid'):
            a, b = r['S_'+key], r['G2M_'+key]
            r['cc_'+key] = (a+b)/2
            r['max_'+key] = np.maximum(a, b)
    return scores, controls, coeffs


def transport(stages, scores, vocab):
    snaps = [s.snapshot(s.split == 'train', vocab) for s in stages]
    x, y, wx, wy, *_ = _training_data(snaps, 'isotropic')
    c0, a, l0, assignment = prototypes(x, wx, snaps[0].cell_type, 512, 17, return_assignment=True)
    c1, b, l1 = prototypes(y, wy, snaps[1].cell_type, 512, 17)
    cost = torch.cdist(c0.double(), c1.double()).square().numpy()
    a, b, l0, l1 = [v.numpy() for v in (a, b, l0, l1)]
    f, g, p, q, iters = product_sinkhorn(cost, a, b, 4., 2.)
    joint = a[:, None]*b*np.exp((f[:, None]+g-cost)/4.)
    np.testing.assert_allclose(joint / joint.sum(1, keepdims=True), p, atol=1e-12)
    np.testing.assert_allclose(joint / joint.sum(0), q, atol=1e-12)
    mass = np.zeros((len(vocab), len(vocab)))
    np.add.at(mass, (l0[:, None], l1), joint)
    # Row/column sums are transported masses, not prescribed marginals.
    dst = snaps[1].cell_type.numpy()
    neighbors = NearestNeighbors(n_neighbors=15).fit(y.numpy()).kneighbors(return_distance=False)
    flow = {}
    for k, label in enumerate(vocab):
        incoming, outgoing = mass[:, k].sum(), mass[k].sum()
        share_in = float(1 - mass[k,k]/incoming) if incoming else 0.
        share_out = float(1 - mass[k,k]/outgoing) if outgoing else 0.
        row = dict(inflow=share_in if incoming else None, outflow=share_out if outgoing else None,
                   net=share_in-share_out)
        if incoming:
            weights = mass[:, k]/incoming
            parents = [i for i in np.argsort(-weights) if weights[i] > 0 and i != k][:2]
            row['top_sources'] = {vocab[i]:float(weights[i]) for i in np.argsort(-weights)[:2]}
            row['heterotypic_parents'] = {vocab[i]:float(weights[i]) for i in parents}
            row['parent_E95_mass'] = {vocab[i]:float(np.mean(dst == i)) for i in parents}
            knn = dst[neighbors[dst == k]]
            row['neighbor_other'] = float(np.mean(knn != k))
            row['neighbor_parents'] = {vocab[i]:float(np.mean(knn == i)) for i in parents}
        flow[label] = row
    raw_cc = scores[0]['cc_ctrl'][stages[0].split == 'train']
    cc = np.bincount(assignment, weights=raw_cc) / np.bincount(assignment)
    rate = np.log(joint.sum(axis=1)/a)
    within = {}
    for k in np.intersect1d(l0, l1):
        mask = l0 == k
        u, yk = c0.numpy()[mask], rate[mask]
        # Fit intercept and centering inside each left-out-prototype fold.
        one = leave_one_out(u, yk)
        within[vocab[k]] = dict(n_prototypes=int(mask.sum()), cc_rho=corr(cc[mask], yk),
                                 latent_loo_rho=one['rho'], latent_loo_r2=one['r2'])
    check = {}
    for key in ('cc_rho', 'latent_loo_rho'):
        v = np.array([r[key] for r in within.values()])
        check[key] = dict(positive=int(sum(v>0)), median=float(np.median(v)),
                          passed=bool(sum(v>0)>=6 and np.median(v)>=.15))
    return dict(iterations=iters, types=flow, type_order=vocab, coupling=mass.tolist(),
                absent_marginal_convention='missing inflow/outflow contributes zero to net'), dict(types=within, signals=check)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    data = CODE / 'data'
    release = json.loads((data/'latents/manifest.json').read_text())
    encoder = SimpleNamespace(model_id=release['model_id'],
                              output_genes=(CODE/'encoder_decoder_v1/model/output_genes.txt').read_text().splitlines())
    with ExitStack() as stack:
        observed, stages, inputs = zip(*(load_early(data, n, j, encoder, release, stack) for j,n in enumerate(NAMES)))
        for j,s in enumerate(stages):
            np.testing.assert_array_equal(np.flatnonzero(s.split!='train'), np.load(STAGE0/f'{NAMES[j]}_holdout_rows.npy'))
        scores, controls, residual = cell_scores(observed, stages, list(encoder.output_genes))
    vocab = tuple(sorted(set(stages[0].types) | set(stages[1].types)))
    shared = sorted(set(stages[0].types) & set(stages[1].types))
    assert len(shared)==12
    flow, within = transport(stages, scores, vocab)
    write_json(out/'uot_flow.json', flow)
    write_json(out/'within_type.json', within)
    masses, means, depth, rates, regressions = {}, {}, {}, {}, {}
    net = np.array([flow['types'][t]['net'] for t in shared])
    for split in SPLITS:
        masses[split], means[split], depth[split] = {}, {}, {}
        for n,s,r in zip(NAMES, stages, scores):
            mask = (s.split=='train') if split=='train' else (s.split!='train')
            types = np.unique(s.types[mask])
            masses[split][n] = {t:float(np.mean(s.types[mask]==t)) for t in types}
            mt = means[split][n] = {t:{key:float(v[mask & (s.types==t)].mean()) for key,v in r.items()} for t in types}
            depth[split][n] = {}
            for key in ('cc_raw','cc_ctrl','cc_resid'):
                cells = [r[key][mask], r['depth'][mask]]
                classes = [[mt[t][name] for t in types] for name in (key,'depth')]
                depth[split][n][key] = {level:dict(pearson=corr(*xy, False), spearman=corr(*xy))
                                         for level,xy in [('cells',cells),('types',classes)]}
        a,b = [masses[split][n] for n in NAMES]
        y = np.array([np.log(b[t]/a[t]) for t in shared])
        y -= y.mean()
        rates[split] = y.tolist()
        regressions[split] = {}
        for key in ('cc_raw','cc_ctrl','cc_resid'):
            x = np.array([means[split][NAMES[0]][t][key] for t in shared])
            reg = dict(spearman=corr(x,y),pearson=corr(x,y,False),slope=float(np.polyfit(x,y,1)[0]),
                       single_loo=leave_one_out(x[:,None],y),two_loo=leave_one_out(np.c_[x,net],y))
            regressions[split][key] = reg
    stages_train = means['train']
    cc_key = 'cc_ctrl'
    x = np.array([[stages_train[NAMES[0]][t][cc_key],flow['types'][t]['net']] for t in shared])
    present = list(stages_train[NAMES[1]])
    x1 = np.array([[stages_train[NAMES[1]][t][cc_key],flow['types'][t]['net']] for t in present])
    flow['E95_two_factor_estimate_before_clipping'] = dict(zip(present, fit_predict(x, rates['train'], x1)))
    write_json(out/'uot_flow.json',flow)
    split_rho = corr(*rates.values())
    residual_issue = any(abs(depth[split][n][cc_key][level]['pearson'])>.50
                         for split in SPLITS for n in NAMES for level in ('cells','types'))
    train = regressions['train'][cc_key]
    single = train['spearman']>=.35 and min(regressions[s][cc_key]['slope'] for s in SPLITS)>0
    two = train['two_loo']['rho']>=.5 and train['two_loo']['rho']>=train['single_loo']['rho']
    gates = dict(A=split_rho>=.90, B=not residual_issue, C=bool(single), D_statistical=bool(two),
                 E=any(v['passed'] for v in within['signals'].values()))
    for n,r in zip(NAMES,scores):
        np.savez_compressed(out/f'{n}-cell-scores.npz', **r)
    write_json(out/'proliferation.json',dict(inputs=inputs, matched=97, shared=shared, stage_counts=masses,
              control_ids_by_gene=controls, control_aggregation='union per phase', depth_residual_fit=residual,
              type_means=means, depth_correlations=depth, observed_log_growth=rates, split_rho=split_rho,
              fits=regressions, feature=cc_key, gates=gates))
    status = '可进入生物先验复核' if gates['A'] and gates['B'] and (single or two) else '暂停生物先验，回问 Neon'
    lines = ['# E8.5 与 E9.5 生物先验预检','',status,'',
             f'97/97 个固定基因均匹配。12 个共享类型的训练与留出扩增率 Spearman ρ = {split_rho:.4f}。',
             f'训练集细胞周期分对扩增率 ρ = {train["spearman"]:.4f}，单因子留一 ρ = {train["single_loo"]["rho"]:.4f}，两因子留一 ρ = {train["two_loo"]["rho"]:.4f}、R² = {train["two_loo"]["r2"]:.4f}。','',
             '| 检验 | 结果 |','| --- | --- |',*[f'| 0-{k} | {"通过" if v else "未通过"} |' for k,v in gates.items()], '',
             '基因分箱、对照基因、深度残差回归、UOT、近邻与先验映射均仅用早期训练行拟合。细胞得分按原始行排序。各类型的明细及输入指纹见同目录 JSON。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print(status, gates, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(args.output)
