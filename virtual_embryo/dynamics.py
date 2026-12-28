"""Module 2. Fit and propagate the type-dependent dissipative SDE and relative mass."""
from dataclasses import replace

from embryo_dynamics.contracts import Snapshot, Prediction
from embryo_dynamics.stage3 import fit_growth_branch
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, FittedDynamics, fit


def fit_dynamics(early: Snapshot, last: Snapshot, config: FitConfig, *, growth=True) -> FittedDynamics:
    """Fit the released zero-growth architecture, optionally fine-tune motion and growth together."""
    if (early.time, last.time) != (0, 1) or config.drift != "type_dissipative":
        raise ValueError("Expected E8.5 and E9.5 training snapshots and type_dissipative drift")
    zero = fit((early, last), replace(config, growth_rate_bound=0., source_type_first_day=True))
    if not growth:
        return zero
    # The moving-center registration fine-tunes motion at one quarter of the warmup rate.
    rate = .25 * config.learning_rate if config.dissipative_center_mode == "moving" else config.learning_rate
    fitted, _ = fit_growth_branch(zero, (early, last), config.seed, min(.0003, rate))
    return fitted


def advance_one_day(model: FittedDynamics, source: Snapshot, inference_seed: int) -> Prediction:
    """Start from measured source types and return unstandardized endpoint Z and normalized weights."""
    if source.time not in (0, 1):
        raise ValueError("One-day forecasting requires E8.5 or E9.5 source cells")
    target = source.time + 1
    return predict(model, source, (target,), seed=inference_seed, source_type_first_day=True)[target]
