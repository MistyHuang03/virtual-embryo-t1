"""Compose the four scientific modules; keep E10.5 truth outside prediction."""
from dataclasses import dataclass, replace
import numpy as np
import torch

from embryo_dynamics.contracts import Prediction
from embryo_dynamics.expression_transport import ExpressionTransfer
from .calibration import CalibrationMode, calibrate
from .dynamics import advance_one_day
from .expression import DecoderMode, recover_expression
from .release import ForecastModel
from .representation import Cohort


@dataclass(frozen=True)
class Forecast:
    prior: Prediction
    endpoint: Prediction
    output: ExpressionTransfer


def forecast(model: ForecastModel, cohort: Cohort, *, seed=17, calibration: CalibrationMode="full",
             equal_weights=False, decoder: DecoderMode="sampled", cp10k=None) -> Forecast:
    if cohort.snapshot.time != 1:
        raise ValueError("The released E10.5 pipeline starts at measured E9.5 (time=1)")
    motion_seed, resample_seed, transfer_seed = np.random.SeedSequence(seed).spawn(3)
    inference_seed = int(motion_seed.generate_state(1, dtype="uint64")[0])
    prior = advance_one_day(model.dynamics, cohort.snapshot, inference_seed)
    if model.profile == "1.0.0":
        endpoint = calibrate(cohort.snapshot, prior, model.calibration, mode=calibration, gamma=model.gamma)
    else:
        if calibration not in ("full", "none"):
            raise ValueError("Moving-center models support full or none. Use profile 1.0.0 for the archived scale and shift controls.")
        if cp10k is None:
            cp10k = True
        endpoint = prior
        if calibration == "full" and model.terminal_delta is not None:
            displacement = prior.type_probs.numpy() @ model.terminal_delta
            z = prior.z + torch.from_numpy(displacement)
            if not torch.equal(z, prior.z):
                with torch.no_grad():
                    probabilities = model.dynamics.motion.type_probs(model.dynamics.to_work(z))
                endpoint = replace(prior, z=z, type_probs=probabilities)
    # The published reconstruction program starts the expression RNG directly at the output seed.
    expression_rng = np.random.default_rng(seed if decoder == "sampled" else transfer_seed)
    output = recover_expression(model.encoder, cohort, endpoint, np.random.default_rng(resample_seed),
                                expression_rng, equal_weights=equal_weights, decoder=decoder, cp10k=cp10k)
    return Forecast(prior, endpoint, output)
