"""Unit tests for GhostSwap v0.7 augmented-Lagrangian solver."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ghostswap import modular_wm as mw
from ghostswap.lagrangian import train_lagrangian_modular


class GhostSwapV07Tests(unittest.TestCase):
    def test_stage1_reaches_near_noise_floor(self):
        rng = np.random.default_rng(7)
        u_tr = rng.normal(size=(20, 70))
        x_tr = np.stack([mw.simulate_actuator_plant_np(0.20, 0.88, u)[0] for u in u_tr])
        x_tr_obs = x_tr + rng.normal(scale=0.01, size=x_tr.shape)
        u_val = rng.normal(size=(10, 70))
        x_val = np.stack([mw.simulate_actuator_plant_np(0.20, 0.88, u)[0] for u in u_val])
        x_val_obs = x_val + rng.normal(scale=0.01, size=x_val.shape)

        hyps, _ = train_lagrangian_modular(
            u_tr, x_tr_obs, alpha_new=0.05, n_hypotheses=2,
            init_mode="tight", use_lagrangian_dis=False,
            epochs_stage1=350, epochs_stage2=0, seed=0,
        )
        u_vt = torch.tensor(u_val.astype(np.float32))
        val_rmses = [
            float(np.sqrt(np.mean((h.rollout_full(u_vt)[0].detach().numpy() - x_val_obs) ** 2)))
            for h in hyps
        ]
        self.assertLess(max(val_rmses), 0.020)

    def test_lagrangian_respects_eps_constraint(self):
        rng = np.random.default_rng(8)
        u_tr = rng.normal(size=(16, 60))
        x_tr = np.stack([mw.simulate_actuator_plant_np(0.20, 0.88, u)[0] for u in u_tr])
        x_tr_obs = x_tr + rng.normal(scale=0.01, size=x_tr.shape)

        _, info = train_lagrangian_modular(
            u_tr, x_tr_obs, alpha_new=0.05, n_hypotheses=2,
            init_mode="tight", use_lagrangian_dis=True,
            slack_factor=1.40, dis_beta=0.002,
            epochs_stage1=250, epochs_stage2=150, seed=1,
        )
        # Dual constraint must prevent huge blowup beyond eps_rmse_target!
        self.assertLess(max(info["stage2_train_rmses"]), info["eps_rmse_target"] * 1.35)


if __name__ == "__main__":
    unittest.main()
