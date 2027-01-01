"""Numerical verification tests for GhostSwap theoretical propositions."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs


class TheoryBoundsTests(unittest.TestCase):
    def test_proposition1_single_mode_coverage_bound(self):
        # K equally likely separated modes with Gaussian noise: any single-mode
        # predictor with radius r < Delta/2 - 4*sigma cannot beat ~1/K coverage.
        rng = np.random.default_rng(42)
        K = 3
        sep = 4.0
        sigma = 0.05
        r = 0.10
        centers = np.array([-sep, 0.0, sep])
        n = 6000
        ks = rng.integers(0, K, size=n)
        y = centers[ks] + rng.normal(scale=sigma, size=n)
        for y_hat in [-sep, 0.0, sep, 0.5 * sep]:
            cov = float(np.mean(np.abs(y - y_hat) <= r))
            # Theoretical upper bound (ignoring tail event P(|eta| > sep/2 - r) ~ 0)
            self.assertLessEqual(cov, 1.0 / K + 0.02)
        # Union of all K modes with z=1.645*sigma maintains ~90% at sharp width!
        z_rad = 1.6448536 * sigma
        cov_u, wid_u = gs.union_interval_coverage(centers[:, None], sigma, np.array([y[0]]), level=0.90)
        self.assertLess(wid_u, K * 2.0 * z_rad + 1e-6)
        cov_all = float(np.mean(np.any(np.abs(centers[None, :] - y[:, None]) <= z_rad, axis=1)))
        self.assertGreaterEqual(cov_all, 0.88)

    def test_proposition2_central_vs_union_reward_hacking(self):
        # Bimodal target at +/- Delta/2: two invalid predictions placed outside +/- (Delta/2 + r)
        # can achieve 100% central [5%, 95%] coverage while scoring 0% union coverage & 0 R/P.
        Delta = 2.0
        true_modes = np.array([[-Delta / 2.0], [Delta / 2.0]])
        bad_preds = np.array([[-Delta / 2.0 - 0.5], [Delta / 2.0 + 0.5]])
        rng = np.random.default_rng(7)
        samples = np.repeat(bad_preds, 200, axis=0) + rng.normal(scale=0.01, size=(400, 1))
        c_a, _ = gs.interval_coverage(samples, true_modes[0], level=0.90)
        c_b, _ = gs.interval_coverage(samples, true_modes[1], level=0.90)
        u_a, _ = gs.union_interval_coverage(bad_preds, 0.01, true_modes[0], level=0.90)
        u_b, _ = gs.union_interval_coverage(bad_preds, 0.01, true_modes[1], level=0.90)
        mr = gs.mode_recall_and_precision(bad_preds, true_modes, tol_rmse=0.10)
        self.assertEqual(0.5 * (c_a + c_b), 1.0)
        self.assertEqual(0.5 * (u_a + u_b), 0.0)
        self.assertEqual(mr["recall"], 0.0)
        self.assertEqual(mr["precision"], 0.0)

    def test_corollary4_dpi_sensor_depth_monotonicity(self):
        # In an n-stage cascade (0.12, 0.33, 0.58, 0.81), swapping stage 0 vs stage 3
        # separates internal state traces strictly less as tap depth j increases (j=0 < 1 < 2 < 3).
        rng = np.random.default_rng(99)
        u = rng.normal(size=600)
        poles_a = [0.12, 0.33, 0.58, 0.81]
        poles_b = [0.81, 0.33, 0.58, 0.12]
        _, states_a = gs.simulate_linear_cascade(poles_a, u)
        _, states_b = gs.simulate_linear_cascade(poles_b, u)
        # states has shape (n_stages, T+1)
        dists = [float(np.sqrt(np.mean((states_a[j] - states_b[j]) ** 2))) for j in range(4)]
        # Stage 0 sees maximum signal separation; final output (stage 3) is identical (~0).
        self.assertGreater(dists[0], dists[1])
        self.assertGreater(dists[1], dists[2])
        self.assertGreater(dists[2], dists[3])
        self.assertLess(dists[3], 1e-12)


if __name__ == "__main__":
    unittest.main()
