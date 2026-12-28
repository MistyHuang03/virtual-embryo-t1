"""Optional differentiable projection of early training mean changes through the frozen decoder."""

import numpy as np
import torch


class FrozenMeanChange:
    def __init__(self, encoder, observed_difference, genes_per_step=128):
        arrays = encoder._arrays
        self.genes = np.flatnonzero((arrays['active'] > 0) & (arrays['positive_max'] > 0))
        if (
            len(self.genes) == 0
            or genes_per_step < 1
            or np.shape(observed_difference) != (len(encoder.output_genes),)
            or not np.isfinite(observed_difference).all()
        ):
            raise ValueError('Expected finite train-only mean differences in decoder gene order')
        self.genes_per_step = genes_per_step
        self.config = encoder.metadata['decoder']
        self.a = {
            k: torch.tensor(arrays[k])
            for k in (
                'z_center',
                'z_scale',
                'base_logits',
                'detection_weight',
                'detection_bias',
                'detection_support',
                'base_positive',
                'positive_weight',
                'positive_bias',
                'positive_support',
                'base_log_sd',
                'sd_adjustment',
                'positive_max',
            )
        }
        self.target = torch.tensor(observed_difference)

    def decode(self, z, genes):
        a = self.a

        def at(name):
            return a[name][genes].to(z)

        u = (z - a['z_center'].to(z)) / a['z_scale'].to(z)
        p = torch.sigmoid(
            at('base_logits')
            + (u @ at('detection_weight').T + at('detection_bias')) * at('detection_support')
        )
        mu = (
            at('base_positive') + (u @ at('positive_weight').T + at('positive_bias')) * at('positive_support')
        ).clamp(*self.config['positive_log_mean_range'])
        sd = (
            (at('base_log_sd') + at('sd_adjustment') * at('positive_support'))
            .exp()
            .clamp(self.config['min_positive_sd'], self.config['max_positive_sd'])
        )
        cap = at('positive_max')
        v = (cap.log() - mu) / sd
        m = torch.exp(mu + 0.5 * sd.square()) * torch.special.ndtr(v - sd) + cap * torch.special.ndtr(-v)
        return p * torch.minimum(cap, m)

    def __call__(self, z0, z1, w0, w1, step):
        rows = (np.arange(min(self.genes_per_step, len(self.genes))) + step * self.genes_per_step) % len(
            self.genes
        )
        genes = self.genes[rows]
        delta = w1 @ self.decode(z1, genes) - w0 @ self.decode(z0, genes)
        return (delta - self.target[genes].to(delta)).square().mean()
