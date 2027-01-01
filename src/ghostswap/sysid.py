"""Non-oracle finite-data Bayesian / likelihood-based system identification."""
from __future__ import annotations

from itertools import permutations
import numpy as np
from scipy.optimize import least_squares

from .cascades import simulate_linear_cascade, simulate_cascade_batch


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit_output_error_linear(
    u: np.ndarray,
    y_obs: np.ndarray,
    order: int = 4,
    n_restarts: int = 4,
    seed: int = 0,
    estimate_gain: bool = True,
) -> dict:
    """Fit a stable real-pole linear cascade via Output-Error (OE) nonlinear least squares.

    Does NOT know the true poles or hardcode the input gain (when estimate_gain=True).
    Returns sorted pole estimates, estimated gain, noise SD, and parameter covariance.
    """
    u = np.asarray(u, dtype=np.float64)
    y_obs = np.asarray(y_obs, dtype=np.float64)
    rng = np.random.default_rng(seed)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, float]:
        # Sorted parameterization via cumulative positive gaps in logit space.
        z = theta[:order]
        poles = np.sort(_sigmoid(z))
        gain = float(np.exp(theta[order])) if estimate_gain else float(np.prod(1.0 - poles))
        return poles, gain

    def residual(theta: np.ndarray) -> np.ndarray:
        poles, gain = unpack(theta)
        y_hat, _ = simulate_linear_cascade(poles, u, input_gain=gain)
        return y_hat - y_obs

    best = None
    inits = [np.linspace(0.15, 0.85, order)]
    for _ in range(max(0, n_restarts - 1)):
        inits.append(np.sort(rng.uniform(0.08, 0.90, size=order)))

    for p0 in inits:
        if estimate_gain:
            g0 = float(np.prod(1.0 - p0))
            theta0 = np.r_[_logit(p0), np.log(max(g0, 1e-4))]
        else:
            theta0 = _logit(p0)
        res = least_squares(residual, theta0, method="lm", max_nfev=800)
        if best is None or res.cost < best.cost:
            best = res

    poles, gain = unpack(best.x)
    n_params = len(best.x)
    dof = max(1, len(y_obs) - n_params)
    rss = float(np.sum(best.fun ** 2))
    sigma2 = rss / dof

    # Gauss-Newton / Laplace covariance in unconstrained theta space.
    jtj = best.jac.T @ best.jac + 1e-9 * np.eye(n_params)
    cov_theta = sigma2 * np.linalg.inv(jtj)

    return {
        "poles": np.sort(poles),
        "gain": gain,
        "noise_sd_est": float(np.sqrt(sigma2)),
        "theta": best.x,
        "cov_theta": cov_theta,
        "order": order,
        "estimate_gain": estimate_gain,
    }


def infer_linear_replacement_posterior(
    fit: dict,
    stage_index: int,
    new_pole: float,
    u_pre: np.ndarray,
    u_post: np.ndarray,
    n_param_samples: int = 80,
    carry_state: bool = True,
    seed: int = 0,
) -> dict:
    """Propagate inferred parameter uncertainty AND exact assignment ambiguity through a swap.

    For each posterior sample of the unordered pole set, there are `order` equally likely
    choices of which pole originally occupied `stage_index` (because linear I/O data gives
    zero likelihood difference across permutations).
    Returns a predictive mixture of shape (n_param_samples * order, len(u_post) + 1).
    """
    rng = np.random.default_rng(seed)
    order = fit["order"]
    estimate_gain = fit["estimate_gain"]

    # Symmetrize covariance and draw parameter samples in unconstrained theta space.
    cov = 0.5 * (fit["cov_theta"] + fit["cov_theta"].T)
    theta_samples = rng.multivariate_normal(fit["theta"], cov, size=n_param_samples)

    pre_pole_batch = []
    post_pole_batch = []
    mode_labels = []
    for s_idx, th in enumerate(theta_samples):
        poles = np.sort(_sigmoid(th[:order]))
        for k in range(order):
            # Put candidate pole `k` at the named stage_index; rest keep a canonical order.
            remaining = [float(poles[j]) for j in range(order) if j != k]
            pre_perm = list(remaining)
            pre_perm.insert(stage_index, float(poles[k]))
            post_perm = list(pre_perm)
            post_perm[stage_index] = float(new_pole)
            pre_pole_batch.append(pre_perm)
            post_pole_batch.append(post_perm)
            mode_labels.append((s_idx, k))

    pre_pole_batch = np.asarray(pre_pole_batch, dtype=np.float64)
    post_pole_batch = np.asarray(post_pole_batch, dtype=np.float64)

    # Simulate unit-DC-gain cascades across all (param_sample, stage_assignment) pairs.
    _, pre_states = simulate_cascade_batch(pre_pole_batch, u_pre, nonlinear=False)
    init = pre_states[:, :, -1] if carry_state else None
    post_y, _ = simulate_cascade_batch(post_pole_batch, u_post, initial_states=init, nonlinear=False)

    # Equal weights over the `order` assignments -> uniform posterior over modes.
    weights = np.full(post_y.shape[0], 1.0 / post_y.shape[0], dtype=np.float64)
    # Also compute noise-inclusive predictive draws by adding estimated sensor noise.
    noise_draws = rng.normal(scale=fit["noise_sd_est"], size=post_y.shape)
    return {
        "mean_free_samples": post_y,
        "predictive_samples": post_y + noise_draws,
        "weights": weights,
        "post_pole_batch": post_pole_batch,
        "assignment_probs": np.full(order, 1.0 / order, dtype=np.float64),
        "noise_sd_est": fit["noise_sd_est"],
        "estimated_poles": fit["poles"],
    }


def infer_nonlinear_posterior(
    u: np.ndarray,
    y_obs: np.ndarray,
    n_stages: int = 4,
    known_noise_sd: float | None = None,
    seed: int = 0,
    max_nfev: int = 250,
) -> dict:
    """Non-oracle profile-likelihood / Bayesian inference over nonlinear cascade orderings.

    Unlike v0.4's oracle classifier, this function is NEVER given the true pole values.
    It initializes a generic sorted template [0.2, 0.4, 0.6, 0.8] (for n=4) in every possible
    ordering, refines the continuous pole vector by nonlinear least squares on `y_obs`, and
    computes normalized posterior weights across all n! orderings.
    """
    u = np.asarray(u, dtype=np.float64)
    y_obs = np.asarray(y_obs, dtype=np.float64)
    base_template = np.linspace(0.20, 0.80, n_stages)
    # Ensure deterministic starting orderings covering all stage permutations.
    all_perms = list(permutations(range(n_stages)))

    fitted_poles = []
    rss_list = []
    for perm in all_perms:
        p0 = np.array([base_template[i] for i in perm], dtype=np.float64)
        z0 = _logit(p0)

        def residual(z: np.ndarray) -> np.ndarray:
            p = _sigmoid(z)[None, :]
            y_hat, _ = simulate_cascade_batch(p, u, nonlinear=True)
            return y_hat[0] - y_obs

        res = least_squares(residual, z0, method="lm", max_nfev=max_nfev)
        p_hat = _sigmoid(res.x)
        fitted_poles.append(p_hat)
        rss_list.append(float(np.sum(res.fun ** 2)))

    rss_arr = np.asarray(rss_list, dtype=np.float64)
    dof = max(1, len(y_obs) - n_stages)
    sigma2 = (known_noise_sd ** 2) if known_noise_sd is not None else float(np.min(rss_arr) / dof)
    sigma2 = max(sigma2, 1e-12)

    log_lik = -0.5 * rss_arr / sigma2
    log_lik -= np.max(log_lik)
    probs = np.exp(log_lik)
    probs /= np.sum(probs)

    best_idx = int(np.argmax(probs))
    return {
        "fitted_poles": np.asarray(fitted_poles, dtype=np.float64),
        "rss": rss_arr,
        "posterior_probs": probs,
        "map_index": best_idx,
        "map_poles": fitted_poles[best_idx],
        "noise_sd_used": float(np.sqrt(sigma2)),
    }
