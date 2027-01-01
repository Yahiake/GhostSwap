"""Unit tests for v0.6 controlled modular world model & pre-swap consistency gate."""
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as ml
from ghostswap import modular_wm as mw


class ConformalAndFilterTests(unittest.TestCase):
    def test_actuator_plant_pole_swap_exact_equivalence(self):
        rng = np.random.default_rng(10)
        u = rng.normal(size=1000)
        x_a, q_a = mw.simulate_actuator_plant_np(0.20, 0.88, u, nonlinear=False)
        x_b, q_b = mw.simulate_actuator_plant_np(0.88, 0.20, u, nonlinear=False)
        self.assertLess(np.max(np.abs(x_a - x_b)), 1e-12)
        self.assertGreater(np.sqrt(np.mean((q_a - q_b) ** 2)), 0.3)

    def test_post_swap_modes_are_genuinely_well_separated(self):
        rng = np.random.default_rng(11)
        u_pre = rng.normal(size=400)
        u_post = rng.normal(size=120)
        xa, _ = mw.simulate_actuator_plant_np(0.20, 0.88, u_pre)
        xb, _ = mw.simulate_actuator_plant_np(0.88, 0.20, u_pre)
        ya, _ = mw.simulate_actuator_plant_np(0.05, 0.88, u_post, x0=xa[-1])
        yb, _ = mw.simulate_actuator_plant_np(0.05, 0.20, u_post, x0=xb[-1])
        modes = np.stack([ya, yb])
        avg = modes.mean(axis=0)
        self.assertGreater(ml.min_mode_distance(avg, modes), 0.20)

    def test_mode_recall_and_precision_logic(self):
        true_modes = np.array([[0.0, 0.0], [1.0, 1.0]])
        good = np.array([[0.01, 0.0], [0.99, 1.0]])
        bad = np.array([[0.0, 0.0], [0.5, 0.5]])
        rg = ml.mode_recall_and_precision(good, true_modes, tol_rmse=0.1)
        rb = ml.mode_recall_and_precision(bad, true_modes, tol_rmse=0.1)
        self.assertEqual(rg["recall"], 1.0)
        self.assertEqual(rg["precision"], 1.0)
        self.assertEqual(rb["recall"], 0.5)
        self.assertEqual(rb["precision"], 0.5)

    def test_union_interval_coverage_and_merged_width(self):
        # Two far-apart modes: union width should be ~2 * 3.29 * sd, NOT full gap!
        modes = np.array([[0.0, 0.0], [10.0, 10.0]])
        cov_in, width_sep = ml.union_interval_coverage(modes, noise_sd=0.1, target=np.array([0.05, 9.95]), level=0.90)
        _, width_same = ml.union_interval_coverage(np.array([[0.0, 0.0], [0.0, 0.0]]), noise_sd=0.1, target=np.array([0.0, 0.0]), level=0.90)
        self.assertEqual(cov_in, 1.0)
        self.assertAlmostEqual(width_sep, 2.0 * width_same, places=5)
        # Empty gap point must NOT be covered!
        cov_gap, _ = ml.union_interval_coverage(modes, noise_sd=0.1, target=np.array([5.0, 5.0]), level=0.90)
        self.assertEqual(cov_gap, 0.0)

    def test_consistency_filter_drops_bad_hypothesis(self):
        rng = np.random.default_rng(13)
        u_tr = rng.normal(size=(8, 60))
        x_tr = np.stack([mw.simulate_actuator_plant_np(0.20, 0.88, u)[0] for u in u_tr])
        good_hyps, _ = mw.train_modular_ensemble(
            u_tr, x_tr, alpha_new=0.05, n_hypotheses=1, init_mode="tight",
            lambda_dis=0.0, epochs_warmup=40, epochs_main=40, lr=1e-2, seed=0,
        )
        # Untrained random hypothesis should have much worse pre-swap RMSE.
        bad = mw.ModularHypothesis(hidden=16, init_a_bias=-4.0, init_p_bias=-4.0)
        kept, rmses, mask = mw.filter_consistent_hypotheses(
            good_hyps + [bad], u_tr, x_tr, abs_rmse_cap=0.05, rel_factor=1.5
        )
        self.assertEqual(mask, [True, False])
        self.assertEqual(len(kept), 1)
        self.assertLess(rmses[0], rmses[1])

    def test_time_varying_union_radii_and_interval_score(self):
        modes = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])
        radii = np.array([[0.1, 0.5, 0.2], [0.1, 0.2, 0.2]])
        target = np.array([0.05, 0.40, 5.30])
        cov, wid = ml.union_interval_coverage_radii(modes, radii, target)
        self.assertAlmostEqual(cov, 2.0 / 3.0, places=6)
        # Step widths: 0.4, 1.4, 0.8 -> mean = 2.6 / 3
        self.assertAlmostEqual(wid, 2.6 / 3.0, places=6)
        score = ml.union_interval_score(modes, radii, target, alpha=0.10)
        # Miss at t=2 by 0.10 -> (2/0.10)*0.10/3 = 2/3 added to mean width
        self.assertAlmostEqual(score, (2.6 + 2.0) / 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
