"""Unit tests for GhostSwap classical sys-ID and proper scoring metrics."""
import itertools
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as ml


class SysIdAndMetricsTests(unittest.TestCase):
    def test_normalized_linear_cascade_equivalence(self):
        u = np.random.default_rng(1).normal(size=800)
        outs = [ml.simulate_linear_cascade(p, u)[0] for p in itertools.permutations(ml.DEFAULT_POLES)]
        max_diff = max(np.max(np.abs(outs[0] - y)) for y in outs[1:])
        self.assertLess(max_diff, 1e-12)

    def test_post_swap_remaining_permutations_stay_equivalent_with_carry_state(self):
        rng = np.random.default_rng(2)
        u_pre = rng.normal(size=600)
        u_post = rng.normal(size=300)
        first = ml.DEFAULT_POLES[2]
        rest = [p for p in ml.DEFAULT_POLES if p != first]
        outs = []
        for rest_perm in itertools.permutations(rest):
            pre_poles = (first,) + rest_perm
            post_y, _, _ = ml.replace_stage_and_simulate(
                pre_poles, 0, ml.DEFAULT_REPLACEMENT_POLE, u_pre, u_post, carry_state=True
            )
            outs.append(post_y)
        max_diff = max(np.max(np.abs(outs[0] - y)) for y in outs[1:])
        self.assertLess(max_diff, 1e-12)

    def test_crps_matches_bruteforce_definition(self):
        rng = np.random.default_rng(3)
        samples = rng.normal(size=(25, 10))
        target = rng.normal(size=10)
        fast = ml.crps_from_samples(samples, target)
        # Brute-force E|X-y| - 0.5 E|X-X'|
        brute_steps = []
        for t in range(10):
            xs = samples[:, t]
            term1 = np.mean(np.abs(xs - target[t]))
            term2 = 0.5 * np.mean(np.abs(xs[:, None] - xs[None, :]))
            brute_steps.append(term1 - term2)
        self.assertAlmostEqual(fast, float(np.mean(brute_steps)), places=12)

    def test_min_mode_distance_flags_impossible_average(self):
        modes = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
        avg = modes.mean(axis=0)
        self.assertAlmostEqual(ml.min_mode_distance(modes[0], modes), 0.0, places=12)
        self.assertAlmostEqual(ml.min_mode_distance(avg, modes), 1.0, places=12)

    def test_nonoracle_linear_oe_recovers_poles_and_gain_under_noise(self):
        rng = np.random.default_rng(4)
        u = rng.normal(size=1200)
        y_true, _ = ml.simulate_linear_cascade(ml.DEFAULT_POLES, u)
        y_obs = y_true + rng.normal(scale=0.005, size=y_true.shape)
        fit = ml.fit_output_error_linear(u, y_obs, order=4, n_restarts=3, seed=4, estimate_gain=True)
        pole_mae = float(np.mean(np.abs(fit["poles"] - np.sort(ml.DEFAULT_POLES))))
        true_gain = float(np.prod(1.0 - np.asarray(ml.DEFAULT_POLES)))
        self.assertLess(pole_mae, 0.03)
        self.assertAlmostEqual(fit["gain"], true_gain, delta=0.01)

    def test_nonoracle_posterior_covers_actual_post_swap_trajectory(self):
        rng = np.random.default_rng(5)
        u_train = rng.normal(size=1200)
        u_post = rng.normal(size=250)
        actual_pre = (0.58, 0.12, 0.81, 0.33)
        y_pre_true, _ = ml.simulate_linear_cascade(actual_pre, u_train)
        noise = 0.005
        y_pre_obs = y_pre_true + rng.normal(scale=noise, size=y_pre_true.shape)
        y_actual, _, _ = ml.replace_stage_and_simulate(
            actual_pre, 0, ml.DEFAULT_REPLACEMENT_POLE, u_train, u_post, carry_state=True
        )
        fit = ml.fit_output_error_linear(u_train, y_pre_obs, order=4, n_restarts=3, seed=5, estimate_gain=True)
        post = ml.infer_linear_replacement_posterior(
            fit, 0, ml.DEFAULT_REPLACEMENT_POLE, u_train, u_post, n_param_samples=60, carry_state=True, seed=5
        )
        cov, _ = ml.interval_coverage(post["predictive_samples"], y_actual, level=0.90)
        self.assertGreater(cov, 0.75)

    def test_nonoracle_nonlinear_posterior_sharpens_with_excitation(self):
        rng = np.random.default_rng(6)
        true_order = (0.58, 0.12, 0.81, 0.33)
        u_low = rng.normal(scale=0.05, size=250)
        y_low, _ = ml.simulate_nonlinear_cascade(true_order, u_low)
        y_low_obs = y_low + rng.normal(scale=0.002, size=y_low.shape)

        u_high = rng.normal(scale=2.0, size=250)
        y_high, _ = ml.simulate_nonlinear_cascade(true_order, u_high)
        y_high_obs = y_high + rng.normal(scale=0.002, size=y_high.shape)

        post_low = ml.infer_nonlinear_posterior(u_low, y_low_obs, n_stages=4, max_nfev=200)
        post_high = ml.infer_nonlinear_posterior(u_high, y_high_obs, n_stages=4, max_nfev=200)

        ent_low = ml.posterior_entropy_bits(post_low["posterior_probs"])
        ent_high = ml.posterior_entropy_bits(post_high["posterior_probs"])
        self.assertGreater(ent_low, ent_high + 1.0)


if __name__ == "__main__":
    unittest.main()
