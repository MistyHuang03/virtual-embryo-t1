"""Internal gene selection, extracted from the existing implementation.

The numerical ranking, quota, calibration and factor routines are unchanged.
Only the data adapter and single-selection preparation entry point are new.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
try:
    from .encoder_decoder import _write_json as json_write
except ImportError:
    from encoder_decoder import _write_json as json_write

PROJECT = Path(__file__).resolve().parent
COARSE_MAP = {label: "Ventricular_CM" for label in ("LV-CM", "RV-CM", "V-CM")}

def coarse_label(label):
    return COARSE_MAP.get(str(label), str(label))

@dataclass
class PanelConfig:
    panel_size: int = 3000
    cell_type_importance: float = .3
    hvg_importance: float = .4
    min_support: int = 10
    n_bins: int = 20
    min_bin_size: int = 5
    variance_score: str = "var"
    variance_epsilon: float = 1e-12
    score_sd_min: float = 1e-12
    detection_weight: float = .5
    positive_weight: float = .5
    factor_dim: int = 10
    factor_ridge: float = 0.
    factor_rank_policy: str = "reduce"
    panel_seed: int = 0
    batch_size: int = 512
    threads: int = 4

    def validate(self):
        for key in ("cell_type_importance", "hvg_importance", "variance_epsilon", "score_sd_min",
                    "detection_weight", "positive_weight", "factor_ridge"):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite")
        for key in ("panel_size", "min_support", "n_bins", "min_bin_size", "factor_dim", "batch_size", "threads"):
            value = getattr(self, key)
            if not math.isfinite(value) or int(value) != value or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if (self.panel_size < 1 or self.min_support < 1 or self.n_bins < 1 or self.min_bin_size < 1
                or self.factor_dim < 1 or self.batch_size < 1):
            raise ValueError("Counts must be positive")
        if min(self.cell_type_importance, self.hvg_importance) < 0 or self.cell_type_importance + self.hvg_importance > 1:
            raise ValueError("Panel proportions must be nonnegative and sum to at most one")
        if self.variance_score not in ("var", "logvar") or self.factor_ridge < 0:
            raise ValueError("Invalid variance mode or factor Ridge penalty")
        if self.factor_rank_policy not in ("reduce", "error"):
            raise ValueError("Unknown factor rank policy")
        if min(self.detection_weight, self.positive_weight) < 0 or self.detection_weight + self.positive_weight <= 0:
            raise ValueError("Invalid contrast weights")
        if self.variance_epsilon <= 0 or self.score_sd_min <= 0:
            raise ValueError("Numerical tolerances must be positive")
        return self

    @property
    def budgets(self):
        n1 = round(self.panel_size * self.cell_type_importance)
        n2 = round(self.panel_size * self.hvg_importance)
        return n1, n2, self.panel_size - n1 - n2

def allocate(total, weights, counts, labels):
    """Largest remainder with declared training-count/label tie breakers."""
    weights = np.asarray(weights, dtype=np.float64)
    if total < 0 or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid allocation")
    exact = total * weights / weights.sum()
    result = np.floor(exact).astype(int)
    order = sorted(range(len(result)), key=lambda i: (-round(exact[i] - result[i], 12), -counts[i], labels[i]))
    result[order[:total - result.sum()]] += 1
    return result

def summarize(n, count, total, square):
    mean = total / n
    variance = square / n - mean**2
    tolerance = 1e-10 * np.maximum(1, square / n)
    if np.any(variance < -tolerance):
        raise FloatingPointError("Materially negative population variance")
    return dict(n=int(n), count=count, total=total, square=square, mean=mean,
                variance=np.maximum(variance, 0), fraction=count/n,
                positive_mean=np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0))

def sparse_stats(data, rows, batch_size=512):
    p = data.n_genes
    count, total, square = np.zeros(p, np.int64), np.zeros(p), np.zeros(p)
    for start in range(0, len(rows), batch_size):
        x = data.sparse_rows(rows[start:start+batch_size]).astype(np.float64).tocsr()
        x.sum_duplicates()
        keep = x.data > 0
        j, v = x.indices[keep], x.data[keep]
        count += np.bincount(j, minlength=p)
        total += np.bincount(j, weights=v, minlength=p)
        square += np.bincount(j, weights=v*v, minlength=p)
    return summarize(len(rows), count, total, square)

def merge_stats(parts):
    return summarize(sum(p["n"] for p in parts), *[sum(p[k] for p in parts) for k in ("count", "total", "square")])

def percentile(values, valid):
    result = np.full(len(values), np.nan)
    if valid.any():
        result[valid] = (rankdata(values[valid], method="average") - .5) / valid.sum()
    return result

def contrast_score(target, other, eligible, cfg):
    det = np.abs(target["fraction"] - other["fraction"])
    pos = np.abs(target["positive_mean"] - other["positive_mean"])
    det_ok = eligible & (np.maximum(target["count"], other["count"]) >= cfg.min_support)
    pos_ok = eligible & (np.minimum(target["count"], other["count"]) >= cfg.min_support)
    pd_, pp = percentile(det, det_ok), percentile(pos, pos_ok)
    score = np.full(len(det), -np.inf)
    score[det_ok] = pd_[det_ok]
    w = cfg.detection_weight / (cfg.detection_weight + cfg.positive_weight)
    score[pos_ok] = w * pd_[pos_ok] + (1-w) * pp[pos_ok]
    return dict(detection_difference=det, positive_mean_difference=pos, detection_support=det_ok,
                positive_support=pos_ok, detection_percentile=pd_, positive_percentile=pp, score=score)

def variance_calibration(mean, variance, eligible, cfg):
    cols = np.flatnonzero(eligible)
    cols = cols[np.lexsort((cols, mean[cols]))]
    n_bins = min(cfg.n_bins, max(1, len(cols) // cfg.min_bin_size))
    bins = np.full(len(mean), -1, int)
    centers, scales, degenerate, members = [], [], [], []
    for b, group in enumerate(np.array_split(cols, n_bins)):
        if not len(group):
            continue
        y = variance[group] if cfg.variance_score == "var" else np.log(variance[group] + cfg.variance_epsilon)
        bins[group] = b
        centers.append(float(y.mean())); scales.append(float(y.std(ddof=0)))
        degenerate.append(scales[-1] <= cfg.score_sd_min); members.append(group.tolist())
    calibration = dict(bins=bins, center=np.asarray(centers), scale=np.asarray(scales),
                       degenerate=np.asarray(degenerate), members=members,
                       requested_bins=cfg.n_bins, actual_bins=len(centers), mode=cfg.variance_score)
    return apply_calibration(variance, calibration, cfg), calibration

def apply_calibration(variance, calibration, cfg):
    score = np.full(len(variance), np.nan)
    ok = calibration["bins"] >= 0
    b = calibration["bins"][ok]
    y = variance[ok] if cfg.variance_score == "var" else np.log(variance[ok] + cfg.variance_epsilon)
    score[ok] = np.where(calibration["degenerate"][b], 0,
                         (y - calibration["center"][b]) / np.maximum(calibration["scale"][b], cfg.score_sd_min))
    return score

def ranked(score, valid, secondary=None, support=None):
    cols = np.flatnonzero(valid)
    secondary = score if secondary is None else secondary
    support = np.zeros(len(score)) if support is None else support
    return cols[np.lexsort((cols, -support[cols], -secondary[cols], -score[cols]))].tolist()

def select_quota(rankings, quotas, weights, counts, labels, excluded=()):
    """Round-robin unique selection; exhausted capacity is recycled in this part."""
    used = set(excluded)
    chosen, owners, events = [], [], []
    cursors, actual = np.zeros(len(labels), int), np.zeros(len(labels), int)
    goals = np.asarray(quotas).copy()
    target = int(goals.sum())

    def available(g):
        while cursors[g] < len(rankings[g]) and rankings[g][cursors[g]] in used:
            cursors[g] += 1
        return cursors[g] < len(rankings[g])

    while len(chosen) < target:
        progressed = False
        for g in range(len(labels)):
            if actual[g] < goals[g] and available(g):
                j = rankings[g][cursors[g]]
                used.add(j); chosen.append(j); owners.append(g); actual[g] += 1
                progressed = True
        if progressed:
            continue
        deficit = target - len(chosen)
        candidates = [g for g in range(len(labels)) if available(g)]
        events.append(dict(target=goals.tolist(), actual=actual.tolist(), deficit=deficit,
                           remaining_groups=[labels[g] for g in candidates]))
        if not candidates:
            return chosen, owners, dict(complete=False, target=target, actual=actual.tolist(), events=events)
        goals = actual.copy()
        recycled = allocate(deficit, np.asarray(weights)[candidates], np.asarray(counts)[candidates],
                             [labels[g] for g in candidates])
        goals[candidates] += recycled
    return chosen, owners, dict(complete=True, target=target, ideal=np.asarray(quotas).tolist(),
                               actual=actual.tolist(), events=events)

def literature(data, train, eligible, cfg, shared, quotas, names, output):
    candidates = json.loads((PROJECT / "resources/marker_candidates.json").read_text(encoding="utf-8"))
    lookup = {g: j for j, g in enumerate(data.genes)}
    contexts, records, offers = {}, [], {}
    for item in candidates:
        record = dict(item, source_scope=item.get("source_scope", item.get("scope", "unspecified")))
        j = lookup.get(item["gene_id"])
        key = (item["stage"], tuple(item["target_types"]))
        if key not in contexts:
            sub = train[train.stage == item["stage"]]
            mask = sub.celltype_raw.isin(item["target_types"])
            if mask.any() and (~mask).any():
                contexts[key] = (sparse_stats(data, sub.loc[mask, "global_row"].to_numpy(), cfg.batch_size),
                                 sparse_stats(data, sub.loc[~mask, "global_row"].to_numpy(), cfg.batch_size))
            else:
                contexts[key] = None
        record.update(column=j, accepted=False)
        if j is None or not eligible[j] or contexts[key] is None:
            record["reason"] = "absent_probe_low_support_or_missing_target"
        elif item.get("expected_direction") != "higher_than_other_cells":
            record["reason"] = "no_frozen_validation_rule_for_direction"
        else:
            a, b = contexts[key]
            delta = a["fraction"][j] - b["fraction"][j]
            positive_delta = a["positive_mean"][j] - b["positive_mean"][j]
            both = min(a["count"][j], b["count"][j]) >= cfg.min_support
            accepted = a["count"][j] >= cfg.min_support and (delta >= .1 or (both and positive_delta >= .3 and delta > 0))
            direct = item.get("source_type") == "literature_candidate"
            record.update(accepted=bool(accepted), direct_gene_evidence=direct, target_n=a["n"], other_n=b["n"],
                          target_positive=int(a["count"][j]), other_positive=int(b["count"][j]),
                          detection_difference=delta, positive_mean_difference=positive_delta,
                          positive_mean_supported=bool(both), already_in_core=j in shared,
                          reason="training_support" if accepted else "insufficient_training_support",
                          transfer_assumption="Frozen literature stage/annotation transferred to the specified local stage and raw labels")
            # Context-only proposals are data evidence and do not consume literature slots.
            if accepted and direct:
                possible = []
                primary = item.get("primary_target")
                for raw in ([primary] if primary else item["target_types"]):
                    g = coarse_label(raw)
                    sub = train[(train.stage == item["stage"]) & (train.celltype_coarse == g)]
                    if not len(sub):
                        continue
                    # Ownership compares each coarse target to the rest at this stage.
                    own = sparse_stats(data, sub.global_row.to_numpy(), cfg.batch_size)
                    stage_rows = train[(train.stage == item["stage"]) & (train.celltype_coarse != g)].global_row.to_numpy()
                    rest = sparse_stats(data, stage_rows, cfg.batch_size)
                    possible.append((-(own["fraction"][j]-rest["fraction"][j]), -own["count"][j], g))
                if possible:
                    owner = sorted(possible)[0][2]
                    record["owner"] = owner
                    offers.setdefault(j, []).append(((-int(bool(primary)), -delta, -int(a["count"][j]), owner), owner))
        records.append(record)
    selected, owners = [], []
    by_group = [[] for _ in names]
    for j, evidence in offers.items():
        priority, owner = sorted(evidence)[0]
        if j not in shared:
            by_group[names.index(owner)].append((priority, j))
    for g, proposals in enumerate(by_group):
        for position, (_, j) in enumerate(sorted(proposals, key=lambda pair: (pair[0], pair[1]))):
            accepted = position < quotas[g]
            if accepted:
                selected.append(j); owners.append(g)
            for rec in records:
                if rec.get("column") == j:
                    rec["quota_status"] = "selected" if accepted else "excess_literature_quota"
    json_write(output / "literature_evidence.json", records)
    pd.DataFrame(records).to_csv(output / "literature_evidence.csv", index=False)
    return selected, owners, records

def factor_residuals(data, train, names, stats, anchor, cfg, output):
    rows = train.global_row.to_numpy()
    labels = train.celltype_coarse.to_numpy()
    n, p = len(rows), data.n_genes
    means = np.vstack([s["mean"] for s in stats])
    counts = np.asarray([s["n"] for s in stats])
    q = counts / n
    codes = np.asarray([names.index(g) for g in labels])
    gram = np.zeros((len(anchor), len(anchor)))
    for start in range(0, n, cfg.batch_size):
        x = data.sparse_rows(rows[start:start+cfg.batch_size], anchor).astype(np.float64)
        gram += (x.T @ x).toarray()
    gram /= n
    gram -= (means[:, anchor].T * q) @ means[:, anchor]
    values, vectors = eigh(gram, subset_by_index=(max(0, len(anchor)-cfg.factor_dim), len(anchor)-1), driver="evr")
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    good = values > max(cfg.variance_epsilon, values[0] * 1e-12)
    if good.sum() < cfg.factor_dim and cfg.factor_rank_policy == "error":
        raise ValueError("Factor anchor rank is insufficient")
    values, vectors = values[good], vectors[:, good]
    if not len(values):
        raise ValueError("No nonzero factor direction")
    vectors *= np.where(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(len(values))] < 0, -1, 1)
    projection = vectors / np.sqrt(values)
    factors = np.empty((n, len(values)))
    for start in range(0, n, cfg.batch_size):
        sl = slice(start, start+cfg.batch_size)
        factors[sl] = data.sparse_rows(rows[sl], anchor).astype(np.float64) @ projection - means[codes[sl]][:, anchor] @ projection
    covariance = factors.T @ factors / n
    cross = np.zeros((len(values), p))
    for start in range(0, n, cfg.batch_size):
        sl = slice(start, start+cfg.batch_size)
        x = data.sparse_rows(rows[sl]).astype(np.float64)
        cross += np.asarray(x.T @ factors[sl]).T
        cross -= factors[sl].T @ means[codes[sl]]
    cross /= n
    coefficients = np.linalg.solve(covariance + cfg.factor_ridge*np.eye(len(values)), cross)
    residual = np.empty((len(names), p))
    factor_covariances = []
    direct_errors = []
    check_cols = np.unique(np.r_[np.linspace(0, p-1, 13, dtype=int), anchor[:7]])
    for g, label in enumerate(names):
        mask = codes == g
        fg, rg = factors[mask], rows[mask]
        fm = fg.mean(0)
        fcov = fg.T @ fg / len(fg) - np.outer(fm, fm)
        xcross = np.zeros((len(values), p))
        for start in range(0, len(rg), cfg.batch_size):
            xcross += np.asarray(data.sparse_rows(rg[start:start+cfg.batch_size]).astype(np.float64).T @ fg[start:start+cfg.batch_size]).T
        xcross = xcross / len(rg) - fm[:, None] * means[g]
        ve = stats[g]["variance"] + np.sum(coefficients*(fcov @ coefficients), axis=0) - 2*np.sum(coefficients*xcross, axis=0)
        if np.any(ve < -1e-9*np.maximum(1, stats[g]["variance"])):
            raise FloatingPointError("Material negative residual variance")
        residual[g] = np.maximum(ve, 0)
        factor_covariances.append(fcov)
        direct = data.dense_rows(rg, check_cols).astype(np.float64) - means[g, check_cols] - fg @ coefficients[:, check_cols]
        direct_errors.append(float(np.max(np.abs(direct.var(0)-residual[g, check_cols]))))
    fvar = np.diagonal(np.asarray(factor_covariances), axis1=1, axis2=2)
    participation = q[:, None]*fvar / np.sum(q[:, None]*fvar, axis=0)
    stage = (train.stage.to_numpy() == "E9.5").astype(float)
    stage_cor = [float(np.corrcoef(factors[:, k], stage)[0, 1]) for k in range(len(values))]
    model_dir = output / "factor_model"
    model_dir.mkdir()
    np.savez_compressed(model_dir / "arrays.npz", anchor_columns=anchor, components=vectors, eigenvalues=values,
                        whitening_projection=projection, coefficients=coefficients, factor_covariance=covariance,
                        group_factor_covariances=factor_covariances, participation=participation,
                        group_means=means[:, anchor])
    checks = dict(requested_rank=cfg.factor_dim, effective_rank=len(values), rank_policy=cfg.factor_rank_policy,
                  whitening_max_error=float(np.max(np.abs(covariance-np.eye(len(values))))),
                  ridge_normal_equation_max_error=float(np.max(np.abs((covariance+cfg.factor_ridge*np.eye(len(values))) @ coefficients-cross))),
                  residual_direct_max_error=max(direct_errors), check_columns=check_cols.tolist(),
                  participation=participation.tolist(), group_names=names, stage_correlations=stage_cor,
                  maximum_group_share=participation.max(0).tolist(),
                  variance_before=[float(s["variance"].sum()) for s in stats], variance_after=residual.sum(1).tolist(),
                  variance_increased_genes=(residual > np.vstack([s["variance"] for s in stats])+1e-10).sum(1).tolist(),
                  panel_seed=cfg.panel_seed, eigensolver="deterministic symmetric eigh (no random initialization)")
    json_write(model_dir / "diagnostics.json", checks)
    return residual, checks

class MatrixData:
    """Small adapter for the original sparse numerical selection routines."""

    def __init__(self, matrix, genes):
        self.matrix = sparse.csr_matrix(matrix, dtype=np.float32, copy=True)
        self.matrix.sum_duplicates()
        self.matrix.eliminate_zeros()
        self.matrix.sort_indices()
        self.genes = [str(g) for g in genes]
        self.n_genes = len(self.genes)
        if (self.matrix.ndim != 2 or self.matrix.shape[1] != self.n_genes
                or len(set(self.genes)) != self.n_genes or any(not g for g in self.genes)):
            raise ValueError("Expression columns must match unique, nonempty gene IDs")
        if not np.isfinite(self.matrix.data).all() or np.any(self.matrix.data < 0):
            raise ValueError("Expression must be finite and nonnegative")

    def sparse_rows(self, rows, columns=None):
        part = self.matrix[np.asarray(rows, dtype=int)]
        return part if columns is None else part[:, columns]

    def dense_rows(self, rows, columns=None):
        return self.sparse_rows(rows, columns).toarray()


def select_genes(data, cells, output, cfg, excluded_genes=("Tfap2a",)):
    """Prepare one residual-variance selection using fitted rows only.

    cells has one row per expression row and columns celltype_raw, stage;
    optional split selects only rows marked 'train'. Output is preparation
    evidence, not an additional runtime API. Model input values remain X.
    """
    cfg.validate()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh preparation directory: {output}")
    if len(cells) != data.matrix.shape[0]:
        raise ValueError("Cell annotations must have one row per expression row")
    if not {"celltype_raw", "stage"} <= set(cells):
        raise ValueError("cells.csv requires celltype_raw and stage")
    cells = cells.copy().reset_index(drop=True)
    for column in ("celltype_raw", "stage"):
        if cells[column].isna().any() or cells[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing cell annotation: {column}")
        cells[column] = cells[column].astype(str)
    cells["global_row"] = np.arange(len(cells))
    cells["celltype_coarse"] = cells.celltype_raw.map(coarse_label)
    if "split" in cells and not cells.split.isin(["train", "validation", "test"]).all():
        raise ValueError("split must contain train, validation, or test")
    train = cells[cells.split == "train"].copy() if "split" in cells else cells.copy()
    names = sorted(train.celltype_coarse.unique())
    stages = sorted(train.stage.unique())
    if len(names) < 2 or any(train[train.stage == t].celltype_coarse.nunique() < 2 for t in stages):
        raise ValueError("Gene contrasts require at least two coarse cell types in every fitting stage")
    output.mkdir(parents=True)
    training_rows = train.global_row.to_numpy()
    stage_stats, stats = {}, []
    for name in names:
        for stage in stages:
            rows = train[(train.celltype_coarse == name) & (train.stage == stage)].global_row.to_numpy()
            if len(rows):
                stage_stats[name, stage] = sparse_stats(data, rows, cfg.batch_size)
        stats.append(merge_stats([stage_stats[name, t] for t in stages if (name, t) in stage_stats]))
    pooled = merge_stats(stats)
    log_total, log_square = np.zeros(data.n_genes), np.zeros(data.n_genes)
    for start in range(0, len(train), cfg.batch_size):
        x = data.sparse_rows(training_rows[start:start + cfg.batch_size]).astype(np.float64)
        logs = np.log(x.data)
        log_total += np.bincount(x.indices, weights=logs, minlength=data.n_genes)
        log_square += np.bincount(x.indices, weights=logs * logs, minlength=data.n_genes)
    denom = np.maximum(pooled["count"], 1)
    log_mean = log_total / denom
    moments = dict(n=len(train), count=pooled["count"], fraction=pooled["fraction"],
                   mean=pooled["mean"], square_mean=pooled["square"] / len(train),
                   positive_mean=np.nan_to_num(pooled["positive_mean"]), log_mean=log_mean,
                   log_sd=np.sqrt(np.maximum(log_square / denom - log_mean**2, 0)))
    np.savez_compressed(output / "training_moments.npz", **moments)
    counts = np.asarray([s["n"] for s in stats])
    q = counts / counts.sum()
    eligible = (pooled["count"] >= cfg.min_support) & ~np.isin(data.genes, excluded_genes)
    if eligible.sum() < cfg.panel_size:
        raise ValueError("Fewer supported, nonexcluded genes than the requested selection size")
    contrasts = {}
    for key, a in stage_stats.items():
        others = [v for (g, t), v in stage_stats.items() if t == key[1] and g != key[0]]
        contrasts[key] = contrast_score(a, merge_stats(others), eligible, cfg)
    n1, n2, n3 = cfg.budgets
    quotas1 = allocate(n1, np.ones(len(names)), counts, names)
    slots, slot_quotas, ranking1, weights1 = [], [], [], []
    for g, name in enumerate(names):
        phases = [t for t in stages if (name, t) in contrasts]
        phase_q = allocate(quotas1[g], np.ones(len(phases)), np.ones(len(phases)), phases)
        for t, quota in zip(phases, phase_q):
            own = ranked(contrasts[name, t]["score"], np.isfinite(contrasts[name, t]["score"]))
            fallback = [j for tt in phases if tt != t for j in ranked(
                contrasts[name, tt]["score"], np.isfinite(contrasts[name, tt]["score"]))]
            slots.append((name, t))
            slot_quotas.append(quota)
            ranking1.append(list(dict.fromkeys(own + fallback)))
            weights1.append(1 / len(names) / len(phases))
    c1, owner1, audit1 = select_quota(ranking1, slot_quotas, weights1,
                                     [counts[names.index(g)] for g, t in slots],
                                     [g + "/" + t for g, t in slots])
    within = q @ np.vstack([s["variance"] for s in stats])
    s2, _ = variance_calibration(pooled["mean"], within, eligible & (within > cfg.variance_epsilon), cfg)
    c2 = [j for j in ranked(s2, np.isfinite(s2)) if j not in set(c1)][:n2]
    quotas3 = allocate(n3, q, counts, names)
    lit, litowners, litrecords = literature(data, train, eligible, cfg, set(c1 + c2), quotas3, names, output)
    litcounts = np.bincount(litowners, minlength=len(names))
    remaining = quotas3 - litcounts
    anchor = sorted(c1 + c2 + lit)
    json_write(output / "shared_core.json", dict(part1=c1, part2=c2, literature=lit, anchor=anchor))
    zscores, calibrations, masks = [], [], []
    for stat in stats:
        mask = eligible & (stat["count"] >= cfg.min_support) & (stat["variance"] > cfg.variance_epsilon)
        z, calibration = variance_calibration(stat["mean"], stat["variance"], mask, cfg)
        zscores.append(z)
        calibrations.append(calibration)
        masks.append(mask)
    with threadpool_limits(limits=cfg.threads):
        residual, factor_checks = factor_residuals(data, train, names, stats, anchor, cfg, output)
    residual_scores = np.vstack([apply_calibration(v, c, cfg) for v, c in zip(residual, calibrations)])
    rankings = [ranked(residual_scores[g], masks[g], zscores[g], stats[g]["count"]) for g in range(len(names))]
    extra, owners, audit3 = select_quota(rankings, remaining, q, counts, names, excluded=anchor)
    columns = sorted(anchor + extra)
    if not audit1["complete"] or len(c2) != n2 or not audit3["complete"] or len(set(columns)) != cfg.panel_size:
        raise ValueError("The requested unique-gene quotas cannot be filled by these fitting cells")
    entries = ([(j, "type_difference", slots[o][0], slots[o][1]) for j, o in zip(c1, owner1)]
               + [(j, "within_variance", None, None) for j in c2]
               + [(j, "literature", names[o], None) for j, o in zip(lit, litowners)]
               + [(j, "local_residual", names[o], None) for j, o in zip(extra, owners)])
    provenance = pd.DataFrame([dict(gene_id=data.genes[j], column=j, section=section,
                                    owner=owner, allocation_stage=stage, selection_order=order)
                               for order, (j, section, owner, stage) in enumerate(entries)])
    provenance.to_csv(output / "selected_gene_details.csv", index=False)
    labels = train.celltype_coarse.to_numpy()
    np.savez_compressed(output / "selection.npz", columns=columns, training_rows=training_rows,
                        labels=labels, genes=np.asarray(data.genes)[columns])
    json_write(output / "selection_config.json", dict(**asdict(cfg), excluded_genes=list(excluded_genes),
                 marker_candidates="resources/marker_candidates.json", stages=stages,
                 input_expression="unchanged normalized log1p expression"))
    audit = dict(groups=names, counts=counts, q=q, budgets=cfg.budgets, part1=audit1, part3=audit3,
                 literature_count=len(lit), factor=factor_checks, training_cells=len(train),
                 selected_genes=len(columns))
    json_write(output / "selection_audit.json", audit)
    return np.asarray(columns), training_rows, labels, moments, audit
