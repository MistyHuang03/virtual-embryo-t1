"""One-day cell-distribution forecasting for the Virtual Embryo T1 task."""

__version__ = "1.1.0"


def load_model(train_seed=53, branch="growth", *, profile=None):
    """Load the selected release by default, or its archived 1.0.0 profile."""
    from .release import load_forecast_model

    return load_forecast_model(train_seed, branch, profile=profile)
