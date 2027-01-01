"""Proper scoring rules, calibration metrics, and physical-validity diagnostics."""
from __future__ import annotations

import numpy as np


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Root mean squared error (same units as target)."""
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(diff ** 2)))


def nrmse(pred: np.ndarray, target: np.ndarray) -> float:
    """RMSE normalized by target standard deviation (1.0 ~= constant-mean baseline)."""
    target = np.asarray(target, dtype=np.float64)
    sd = float(np.std(target))
    if sd < 1e-12:
        return rmse(pred, target)
    return rmse(pred, target) / sd


def crps_from_samples(samples: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Time-averaged Continuous Ranked Probability Score (CRPS) from predictive samples.

    samples: shape (n_samples, T)
    target: shape (T,)
    Lower is better; same units as target; strictly proper scoring rule that rewards
    calibrated multimodal distributions and penalizes overconfident point forecasts.
    """
    samples = np.asarray(samples, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m, t_len = samples.shape
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)

    # Exact O(M log M) computation per time step via sorted samples and empirical CDF.
    crps_steps = np.empty(t_len, dtype=np.float64)
    for t in range(t_len):
        xs = samples[:, t]
        order = np.argsort(xs)
        xs_s = xs[order]
        ws_s = w[order]
        cdf = np.cumsum(ws_s)
        cdf_mid = cdf - 0.5 * ws_s
        term1 = float(np.sum(ws_s * np.abs(xs_s - target[t])))
        # E[|X - X'|] = 2 * sum_i w_i * x_i * (2 * F_mid(x_i) - 1)
        term2 = float(np.sum(ws_s * xs_s * (2.0 * cdf_mid - 1.0)))
        crps_steps[t] = term1 - term2
    return float(np.mean(crps_steps))


def interval_coverage(
    samples: np.ndarray,
    target: np.ndarray,
    level: float = 0.90,
) -> tuple[float, float]:
    """Empirical marginal coverage and mean interval width of the central predictive interval."""
    alpha = 0.5 * (1.0 - level)
    lo = np.quantile(samples, alpha, axis=0)
    hi = np.quantile(samples, 1.0 - alpha, axis=0)
    target = np.asarray(target, dtype=np.float64)
    coverage = float(np.mean((target >= lo) & (target <= hi)))
    width = float(np.mean(hi - lo))
    return coverage, width


def union_interval_coverage(
    mode_means: np.ndarray,
    noise_sd: float,
    target: np.ndarray,
    level: float = 0.90,
) -> tuple[float, float]:
    """Coverage and EXACT total Lebesgue length of a union of per-mode Gaussian intervals.

    Unlike a single [q_lo, q_hi] interval (which wastes width covering empty space between
    distinct modes), the union U_k [mu_k - z*sd, mu_k + z*sd] measures whether the model
    captures multimodal support sharply without inflating dead space.
    mode_means: (K, T), target: (T,)
    """
    from statistics import NormalDist
    z = NormalDist().inv_cdf(0.5 + 0.5 * level)
    half = z * float(noise_sd)
    means = np.asarray(mode_means, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    covered_steps = np.any(np.abs(means - tgt[None, :]) <= half, axis=0)
    coverage = float(np.mean(covered_steps))

    # Exact merged interval length per time step (handles overlapping modes accurately).
    widths = np.empty(means.shape[1], dtype=np.float64)
    for t in range(means.shape[1]):
        intervals = sorted((float(m - half), float(m + half)) for m in means[:, t])
        cur_lo, cur_hi = intervals[0]
        total = 0.0
        for lo, hi in intervals[1:]:
            if lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                total += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        total += cur_hi - cur_lo
        widths[t] = total
    return coverage, float(np.mean(widths))


def union_interval_coverage_radii(
    mode_means: np.ndarray,
    radii: np.ndarray | float,
    target: np.ndarray,
) -> tuple[float, float]:
    """Conformalized union interval U_k [mu_k - r_k, mu_k + r_k] using per-mode pre-swap radii.

    Unlike fixed sensor-noise half-width z*noise_sd (which ignores model approximation error
    on nonlinear systems), passing each mode's held-out pre-swap split-conformal radius r_k
    accounts for epistemic residual error honestly without peeking at post-swap data.
    Radii may be scalar, shape (K,), or time-varying shape (K, T).
    """
    means = np.asarray(mode_means, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    k, t_len = means.shape
    r_arr = np.asarray(radii, dtype=np.float64)
    if r_arr.ndim == 0:
        r = np.full((k, t_len), float(r_arr), dtype=np.float64)
    elif r_arr.ndim == 1:
        r = np.repeat(r_arr[:, None], t_len, axis=1)
    else:
        r = r_arr

    covered_steps = np.any(np.abs(means - tgt[None, :]) <= r, axis=0)
    coverage = float(np.mean(covered_steps))
    widths = np.empty(t_len, dtype=np.float64)
    for t in range(t_len):
        intervals = sorted((float(means[j, t] - r[j, t]), float(means[j, t] + r[j, t])) for j in range(k))
        cur_lo, cur_hi = intervals[0]
        total = 0.0
        for lo, hi in intervals[1:]:
            if lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                total += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        total += cur_hi - cur_lo
        widths[t] = total
    return coverage, float(np.mean(widths))


def union_interval_score(
    mode_means: np.ndarray,
    radii: np.ndarray | float,
    target: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Extension of the Winkler / interval score for union sets (lower is better).

    Score_t = width_t + (2/alpha) * dist(target_t, U_t), where dist is 0 when covered.
    Penalizes both under-coverage and unnecessary interval width bloat.
    """
    means = np.asarray(mode_means, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    k, t_len = means.shape
    r_arr = np.asarray(radii, dtype=np.float64)
    if r_arr.ndim == 0:
        r = np.full((k, t_len), float(r_arr), dtype=np.float64)
    elif r_arr.ndim == 1:
        r = np.repeat(r_arr[:, None], t_len, axis=1)
    else:
        r = r_arr

    dists = np.maximum(0.0, np.abs(means - tgt[None, :]) - r)
    min_dist = np.min(dists, axis=0)
    _, mean_w = union_interval_coverage_radii(means, r, tgt)
    return float(mean_w + (2.0 / alpha) * np.mean(min_dist))


def min_mode_distance(
    pred_trajectory: np.ndarray,
    valid_candidates: np.ndarray,
) -> float:
    """RMSE from a predicted trajectory to the NEAREST physically valid candidate mode.

    Exposes 'impossible averages': an equal-weight mean of distinct modes can win on MSE
    yet lie far from every physically realizable trajectory.
    """
    pred = np.asarray(pred_trajectory, dtype=np.float64)
    cands = np.asarray(valid_candidates, dtype=np.float64)
    dists = np.sqrt(np.mean((cands - pred[None, :]) ** 2, axis=1))
    return float(np.min(dists))


def posterior_entropy_bits(probs: np.ndarray) -> float:
    """Shannon entropy of a discrete distribution in bits."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-15, 1.0)
    p = p / np.sum(p)
    return float(-np.sum(p * np.log2(p)))


def mode_recall_and_precision(
    predicted_trajectories: np.ndarray,
    true_modes: np.ndarray,
    tol_rmse: float,
) -> dict[str, float]:
    """Check whether a set of learned hypotheses actually spans the true equivalence class.

    - recall: fraction of true valid modes that have at least one hypothesis within `tol_rmse`.
    - precision: fraction of hypotheses that lie within `tol_rmse` of SOME true valid mode
      (catches hallucinated fake modes that don't correspond to any real mechanism).
    - nearest_dist_per_true_mode: RMSE from each true mode to its closest learned hypothesis.
    """
    preds = np.asarray(predicted_trajectories, dtype=np.float64)
    trues = np.asarray(true_modes, dtype=np.float64)
    # Pairwise RMSE matrix: (n_pred, n_true)
    diffs = preds[:, None, :] - trues[None, :, :]
    dist = np.sqrt(np.mean(diffs ** 2, axis=2))
    min_per_true = dist.min(axis=0)
    min_per_pred = dist.min(axis=1)
    return {
        "recall": float(np.mean(min_per_true <= tol_rmse)),
        "precision": float(np.mean(min_per_pred <= tol_rmse)),
        "max_true_mode_gap": float(np.max(min_per_true)),
        "mean_true_mode_gap": float(np.mean(min_per_true)),
        "mean_pred_to_valid_dist": float(np.mean(min_per_pred)),
    }

