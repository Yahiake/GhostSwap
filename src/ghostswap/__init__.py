"""GhostSwap core package."""

from .cascades import (
    DEFAULT_POLES,
    DEFAULT_REPLACEMENT_POLE,
    simulate_linear_cascade,
    simulate_nonlinear_cascade,
    replace_stage_and_simulate,
)
from .sysid import (
    fit_output_error_linear,
    infer_linear_replacement_posterior,
    infer_nonlinear_posterior,
)
from .baselines import (
    build_lag_features,
    fit_arx_point,
    rollout_arx_point,
    train_mlp_ensemble,
    rollout_mlp_ensemble,
)
from .metrics import (
    rmse,
    nrmse,
    crps_from_samples,
    interval_coverage,
    union_interval_coverage,
    union_interval_coverage_radii,
    union_interval_score,
    min_mode_distance,
    mode_recall_and_precision,
    posterior_entropy_bits,
)

__all__ = [
    "DEFAULT_POLES",
    "DEFAULT_REPLACEMENT_POLE",
    "simulate_linear_cascade",
    "simulate_nonlinear_cascade",
    "replace_stage_and_simulate",
    "fit_output_error_linear",
    "infer_linear_replacement_posterior",
    "infer_nonlinear_posterior",
    "build_lag_features",
    "fit_arx_point",
    "rollout_arx_point",
    "train_mlp_ensemble",
    "rollout_mlp_ensemble",
    "rmse",
    "nrmse",
    "crps_from_samples",
    "interval_coverage",
    "union_interval_coverage",
    "union_interval_coverage_radii",
    "union_interval_score",
    "min_mode_distance",
    "mode_recall_and_precision",
    "posterior_entropy_bits",
]
