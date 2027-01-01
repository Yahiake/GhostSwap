"""Unit tests for monotonic-parsimonious stages and Swap-and-Polish discovery."""
import copy
import sys
from pathlib import Path
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs
from ghostswap import parsimonious as pm


class ParsimoniousAndSwapPolishTests(unittest.TestCase):
    def test_monotonic1d_is_strictly_increasing_and_zero_centered(self):
        m = pm.Monotonic1D(width=10)
        v = torch.linspace(-3.0, 3.0, 100)
        y = m(v).detach().numpy()
        self.assertAlmostEqual(float(m(torch.tensor(0.0)).detach()), 0.0, places=5)
        self.assertTrue(np.all(np.diff(y) > 0.0))

    def test_swap_and_polish_crosses_barrier_and_recovers_both_linear_modes(self):
        # Load the function cleanly from experiments/05_swap_and_polish.py without duplicating code.
        import importlib.util
        spec = importlib.util.spec_from_file_location("swap_pol", ROOT / "experiments" / "05_swap_and_polish.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        rng = np.random.default_rng(1)
        u_tr = rng.normal(size=(24, 70))
        x_tr = np.stack([pm.simulate_general_actuator_plant_np(0.20, 0.88, u, phi_name="linear")[0] for u in u_tr]) + rng.normal(scale=0.01, size=(24, 71))
        u_val = rng.normal(size=(12, 70))
        x_val = np.stack([pm.simulate_general_actuator_plant_np(0.20, 0.88, u, phi_name="linear")[0] for u in u_val]) + rng.normal(scale=0.01, size=(12, 71))
        u_pre = rng.normal(size=200)
        u_post = rng.normal(size=60)
        xa, _ = pm.simulate_general_actuator_plant_np(0.20, 0.88, u_pre, phi_name="linear")
        xb, _ = pm.simulate_general_actuator_plant_np(0.88, 0.20, u_pre, phi_name="linear")
        ya, _ = pm.simulate_general_actuator_plant_np(0.05, 0.88, u_post, phi_name="linear", x0=xa[-1])
        yb, _ = pm.simulate_general_actuator_plant_np(0.05, 0.20, u_post, phi_name="linear", x0=xb[-1])
        true_modes = np.stack([ya, yb])

        kept, info = mod.swap_and_polish_discover(u_tr, x_tr, u_val, x_val, seed=1)
        preds = pm.predict_parsimonious_post_swap(kept, 0.05, u_pre, u_post, new_actuator_phi="linear")
        mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=0.08)
        self.assertEqual(info["n_kept"], 2)
        self.assertEqual(mr["recall"], 1.0)
        self.assertEqual(mr["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
