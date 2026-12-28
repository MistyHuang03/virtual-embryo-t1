"""Module 3. Estimate early empirical Bayes corrections and apply them to raw endpoints."""
from dataclasses import replace
from typing import Literal

import numpy as np

from embryo_dynamics.contracts import Snapshot, Prediction
from embryo_dynamics.route6_model import Calibration, corrected, statistics

CalibrationMode = Literal["none", "shift", "scale", "full"]


def _check_pair(source, endpoint):
    if (source.representation_id != endpoint.representation_id or source.type_vocab != endpoint.type_vocab
            or source.z.shape != endpoint.z.shape or endpoint.time != source.time + 1):
        raise ValueError("Endpoint must be a one-day prediction of the same ordered cohort")


def fit_calibration(source: Snapshot, predicted: Prediction, observed: Snapshot) -> Calibration:
    """Estimate unweighted class residuals using early training cells, before resampling."""
    _check_pair(source, predicted)
    if ((source.time, observed.time) != (0, 1) or observed.type_vocab != source.type_vocab
            or observed.representation_id != source.representation_id):
        raise ValueError("Use matching E8.5/E9.5 training snapshots for calibration")
    labels = np.asarray(source.type_vocab)
    stats = statistics(predicted.z.numpy(), labels[source.cell_type.numpy()],
                       observed.z.numpy(), labels[observed.cell_type.numpy()])
    return Calibration.from_stats(stats)


def calibrate(source: Snapshot, prior: Prediction, fit: Calibration, *,
              mode: CalibrationMode = "full", gamma: float = .5) -> Prediction:
    """Correct class centers and/or shared within-class scale. Preserve mass, row order and type readout."""
    _check_pair(source, prior)
    if mode == "none":
        return prior
    if mode == "scale":
        fit = replace(fit, delta=np.zeros_like(fit.delta), r0=np.zeros_like(fit.r0))
    elif mode == "shift":
        fit = replace(fit, alpha=1.)
    elif mode != "full":
        raise ValueError(f"Unknown calibration mode: {mode}")
    return corrected(prior, source, fit, gamma)
