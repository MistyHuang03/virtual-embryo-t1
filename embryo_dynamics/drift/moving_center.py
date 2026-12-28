"""Time-dependent class centers for the optional moving-anchor SDE."""

import torch
from .type_dissipative import TypeDissipative


class MovingTypeDissipative(TypeDissipative):
    def source_centers(self, u, weight, labels, *, training=False):
        """Fix class anchors from the full source cohort in working coordinates."""
        mass = torch.bincount(labels, weights=weight, minlength=len(self.centers))
        sums = torch.zeros_like(self.centers).index_add_(0, labels, weight[:, None] * u)
        means = sums / mass[:, None].clamp_min(torch.finfo(u.dtype).tiny)
        fallback = self.centers
        if training:
            # centers=m1 and proxy=v_init for types absent on the first day.
            fallback = torch.where(self.new_type[:, None], self.centers - self.proxy, self.centers)
        return torch.where(mass[:, None] > 0, means, fallback)

    def moving_field(self, origin, q=None, *, offset=0.):
        """The clock starts at the source time and follows effective solver time."""
        def field(u, elapsed):
            return self(u, q, centers=origin + (offset + elapsed) * self.velocity)
        return field

    def forward(self, u, q=None, *, centers=None):
        if centers is None:
            return super().forward(u, q)
        q = self.type_probs(u) if q is None else q
        value = q @ self.velocity + (u - q @ centers) @ self.matrix().T
        return value if self.residual is None else value + self.residual(u)
