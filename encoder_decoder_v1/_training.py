"""Internal one-time fitting: existing selection, weighted PCA, two-part loss."""

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

try:
    from .encoder_decoder import _default_metadata, _write_bundle, _write_json
    from ._selection import PanelConfig, select_genes
    from ._projection import fit_type_projection
except ImportError:
    from encoder_decoder import _default_metadata, _write_bundle, _write_json
    from _selection import PanelConfig, select_genes
    from _projection import fit_type_projection


@dataclass
class TrainingConfig:
    latent_dim: int = 30
    gamma: float = 2.0
    rho: float = 0.5
    seed: int = 0
    learning_rate: float = 0.003
    batch_size: int = 128
    max_epochs: int = 15
    min_positive_cells: int = 10
    min_positive_sd: float = 0.1
    max_positive_sd: float = 2.0
    detection_l2: float = 1e-4
    positive_l2: float = 1e-4
    gradient_clip_norm: float = 10.0
    threads: int = 4

    def validate(self):
        for key in ("latent_dim", "batch_size", "max_epochs", "min_positive_cells", "threads"):
            value = getattr(self, key)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("gamma", "rho", "learning_rate", "min_positive_sd", "max_positive_sd",
                    "detection_l2", "positive_l2", "gradient_clip_norm"):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite")
        if not 0 <= self.rho <= 1 or self.gamma < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid weighting or learning rate")
        if not 0 < self.min_positive_sd <= self.max_positive_sd or min(self.detection_l2, self.positive_l2) < 0:
            raise ValueError("Invalid positive-expression scale or regularization")
        if self.gradient_clip_norm <= 0 or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Invalid gradient norm or seed")
        return self


class TwoPartNetwork(nn.Module):
    """The PCA branch of the existing HurdleNetwork, with identical operations."""

    def __init__(self, cfg, moments):
        super().__init__()
        self.cfg = cfg
        g = len(moments["count"])
        self.detection = nn.Linear(cfg.latent_dim, g)
        self.positive = nn.Linear(cfg.latent_dim, g)
        nn.init.normal_(self.detection.weight, std=0.005)
        nn.init.zeros_(self.detection.bias)
        nn.init.zeros_(self.positive.weight)
        nn.init.zeros_(self.positive.bias)
        p = np.clip(moments["fraction"], 1e-6, 1 - 1e-6)
        self.register_buffer("base_logits", torch.tensor(np.log(p / (1 - p)), dtype=torch.float32))
        self.register_buffer("base_positive", torch.tensor(moments["log_mean"], dtype=torch.float32))
        self.register_buffer("base_log_sd", torch.tensor(np.log(np.clip(
            moments["log_sd"], cfg.min_positive_sd, cfg.max_positive_sd)), dtype=torch.float32))
        self.register_buffer("active", torch.tensor(moments["count"] > 0, dtype=torch.float32))
        self.register_buffer("positive_support", torch.tensor(moments["count"] >= cfg.min_positive_cells, dtype=torch.float32))
        support = ((moments["count"] >= cfg.min_positive_cells)
                   & (moments["n"] - moments["count"] >= cfg.min_positive_cells))
        self.register_buffer("detection_support", torch.tensor(support, dtype=torch.float32))
        self.sd_adjustment = nn.Parameter(torch.zeros(g))

    def distribution(self, z):
        cfg = self.cfg
        logits = self.base_logits + self.detection(z) * self.detection_support
        mean = (self.base_positive + self.positive(z) * self.positive_support).clamp(-12, 3)
        log_sd = (self.base_log_sd + self.sd_adjustment * self.positive_support).clamp(
            np.log(cfg.min_positive_sd), np.log(cfg.max_positive_sd))
        return logits, mean, log_sd

    def loss(self, x, z):
        logits, mean, log_sd = self.distribution(z)
        detected = (x > 0).to(x.dtype)
        detection = F.binary_cross_entropy_with_logits(logits, detected, reduction="none").sum(1)
        log_x = torch.log(x.clamp_min(1e-7))
        nll = log_x + log_sd + 0.5 * ((log_x - mean) * torch.exp(-log_sd))**2 + 0.5 * np.log(2 * np.pi)
        positive = (nll * detected).sum(1)
        penalty = (self.cfg.detection_l2 * self.detection.weight.square().mean()
                   + self.cfg.positive_l2 * self.positive.weight.square().mean())
        return ((detection + positive) / x.shape[1]).mean() + penalty


def parameter_arrays(state):
    mapping = {"detection_weight": "detection.weight", "detection_bias": "detection.bias",
               "positive_weight": "positive.weight", "positive_bias": "positive.bias"}
    names = ("base_logits", "base_positive", "base_log_sd", "sd_adjustment",
             "active", "positive_support", "detection_support")
    mapping.update({name: name for name in names})
    return {key: state[source].detach().cpu().numpy().copy() for key, source in mapping.items()}


def fit_model(data, cells, output, *, selection=None, training=None, excluded_genes=("Tfap2a",)):
    """One-time preparation; default is a fixed epoch budget, without tuning."""
    cfg = (training or TrainingConfig()).validate()
    selection = (selection or PanelConfig()).validate()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new model directory: {output}")
    output.mkdir(parents=True)
    columns, rows, labels, moments, selection_audit = select_genes(
        data, cells, output / "preparation", selection, excluded_genes)
    if not 0 < cfg.latent_dim < min(len(rows), len(columns)):
        raise ValueError("latent_dim must be smaller than fitting cells and selected genes")
    with threadpool_limits(limits=cfg.threads):
        matrix = data.sparse_rows(rows, columns)
        mean, components, values, info = fit_type_projection(
            matrix, labels, cfg.latent_dim, gamma=cfg.gamma, rho=cfg.rho, seed=cfg.seed)
        mean, components = mean.astype(np.float32), components.astype(np.float32)
        z = np.asarray(matrix @ components.T - mean @ components.T, dtype=np.float32)
    center, scale = z.mean(0), np.maximum(z.std(0), 1e-6)
    u = (z - center) / scale
    upper = np.zeros(data.n_genes, dtype=np.float32)
    for start in range(0, len(rows), 512):
        x = data.sparse_rows(rows[start:start + 512])
        np.maximum.at(upper, x.indices, x.data)
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    net = TwoPartNetwork(cfg, moments)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        started = time.perf_counter()
        order = np.random.default_rng(cfg.seed * 100000 + epoch).permutation(len(rows))
        total = 0.0
        net.train()
        for start in range(0, len(order), cfg.batch_size):
            pos = order[start:start + cfg.batch_size]
            x = torch.from_numpy(data.dense_rows(rows[pos]))
            coords = torch.from_numpy(u[pos])
            optimizer.zero_grad(set_to_none=True)
            loss = net.loss(x, coords)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite two-part fitting loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            total += float(loss.item()) * len(pos)
        record = dict(epoch=epoch, loss_per_gene=total / len(rows), seconds=time.perf_counter() - started)
        history.append(record)
        print(f"epoch={epoch}/{cfg.max_epochs} loss={record['loss_per_gene']:.6f}", flush=True)
    arrays = parameter_arrays(net.state_dict())
    arrays.update(pca_mean=mean, pca_components=components, projection_eigenvalues=values,
                  z_center=center, z_scale=scale, positive_max=upper)
    meta = _default_metadata(min_positive_sd=cfg.min_positive_sd, max_positive_sd=cfg.max_positive_sd)
    meta.update(projection=info, training=asdict(cfg),
                preparation=dict(fitting_cells=len(rows), selected_epoch=cfg.max_epochs,
                                 checkpoint_rule="last epoch of the explicit fixed budget",
                                 inactive_genes=int((moments["count"] == 0).sum())),
                source=dict(kind="fresh_fit", gene_selection="residual variance with shared factors"))
    _write_json(output / "training_history.json", history)
    _write_json(output / "fit_config.json", dict(selection=asdict(selection), training=asdict(cfg),
                                                excluded_genes=list(excluded_genes)))
    return _write_bundle(output, arrays, [data.genes[j] for j in columns], data.genes, meta)
