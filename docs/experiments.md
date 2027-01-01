# Experiment Log

All reported results are reproducible from `experiments/` and saved as JSON in `results/`. Earlier pre-rename prototypes (`pilot`, `four_component`, `v04`) were removed from `HEAD` after being superseded by `01`–`08`.

## 01 — Classical non-oracle sys-ID and replacement sufficiency (`experiments/01_classical_sysid.py`)

**Output:** `results/01_classical_sysid.json`  
**Figures:** `results/figures/01_linear_cascade_futures.svg`, `results/figures/02_nonlinear_entropy_collapse.svg`

- **Linear 4-stage cascade** (DC-normalized poles `0.12, 0.33, 0.58, 0.81`, replace stage 0 with `0.05`, `noise = 0.01`, `carry_state = True`, averaged over all 4 true worlds):
  - Output-Error (OE) sys-ID (no true poles, estimated input gain): recovered poles `[0.1474, 0.2875, 0.5997, 0.8063]` (MAE `0.0233`), noise SD `0.01001`.
  - Pre-swap val RMSE: ARX `0.0216`, MLP `0.0852`, OE `0.0101`.
  - Post-swap: ARX `RMSE = 0.1980` (`NRMSE = 0.70`); MLP ensemble `RMSE = 0.2028`, member SD `0.0293`, `CRPS = 0.1483`, 90% coverage `12.9%`.
  - Non-oracle OE mixture: `CRPS = 0.0490`, 90% coverage `85.1%` (width `0.246`).
  - Oracle 4-mode mixture: `CRPS = 0.0487`, 90% coverage `90.2%` (width `0.252`).
- **Nonlinear `tanh` 4-stage cascade** (no true poles provided, 6 trials/amplitude, `noise = 0.002`):
  - `amp = 0.05`: entropy `4.58 +/- 0.01` bits (max `4.585`), stage-0 pole error `0.254`.
  - `amp = 0.60`: entropy `2.29 +/- 0.34` bits, stage-0 pole error `0.018`.
  - `amp = 2.00`: entropy `1.36 +/- 0.48` bits, stage-0 pole error `0.003`.
- **Finding:** When the parametric family is known, classical Bayesian sys-ID nearly matches the oracle. In nonlinear cascades, stage-0 error drops 85x while `1.36` bits of global ordering ambiguity remain (replacement-specific sufficiency).

## 02 — Leak-free 4-way split, conformal collapse, and metric trap (`experiments/02_conformal_and_cfdis.py`)

**Output:** `results/02_conformal_and_cfdis.json`  
**Figures:** `results/figures/03_conformal_collapse.svg`, `results/figures/04_metric_trap_cfdis.svg`

- **Setup:** 2-stage DC-normalized actuator-plant swap, World A `(0.20, 0.88)` vs World B `(0.88, 0.20)`, replace actuator with `0.05`, `noise = 0.01`, `carry_state = True`, 5 seeds. Disjoint splits: train `16x60`, cal/val `8x60`, test-pre `8x60`, test-post `200 pre + 60 post`.
- True mode RMS separation: `0.655`; equal-weight mean `min_mode_distance = 0.328`.
- **Baselines:** split conformal 1-step `91.1% -> 42.4%` (`q = 0.0420`), rollout `87.2% -> 47.4%` (`q = 0.1231`); black-box MLP ensemble `CRPS = 0.2993`, central coverage `6.6%`.

| Model (pre-swap filtered) | Kept | Pre RMSE | CRPS | Central Cov90 (w) | Union Cov90 (w) | Recall | Prec | Max Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `std_tight` (lam=0) | 1.6 | 0.0417 | 0.2657 | 9.7% (0.05) | 10.5% (0.05) | 0.50 | 1.00 | 0.604 |
| `std_wide` (lam=0, U(-1.5,1.5)) | 1.6 | 0.0312 | 0.2245 | 29.5% (0.17) | 24.8% (0.05) | 0.50 | 0.70 | 0.471 |
| `cfdis_tight` (lam=0.002) | 2.0 | 0.0433 | 0.2368 | 49.0% (0.32) | 9.8% (0.07) | 0.30 | 0.30 | 0.575 |
| `cfdis_tight` (lam=0.01) | 2.0 | 0.0444 | 0.2458 | 59.5% (0.51) | 6.6% (0.07) | 0.00 | 0.00 | 0.606 |
| `cfdis_tight` (lam=0.05) | 1.8 | 0.0464 | 0.2568 | 47.5% (0.44) | 5.6% (0.06) | 0.00 | 0.00 | 0.595 |
| Oracle (2-mode) | 2.0 | 0.0100 | 0.1304 | 87.5% (0.53) | 90.3% (0.06) | 1.00 | 1.00 | 0.000 |

- **Negative result:** Naive hinge disagreement (`CF-Dis`) appears to improve central coverage (`9.7% -> 59.5%`) and CRPS (`0.2657 -> 0.2458`), yet scores `6.6%` union coverage and `0.00 / 0.00` recall/precision by pushing both underfitted hypotheses off the true equivalence class.

## 03 — Noise-floor Stage 1 and augmented-Lagrangian CF-Dis (`experiments/03_lagrangian_ablation.py`)

**Output:** `results/03_lagrangian_ablation.json`  
**Figure:** `results/figures/05_lagrangian_trajectories.svg`

- Cosine-annealed Stage 1 lowered pre-swap validation RMSE to `0.0113-0.0142` (noise floor `0.0100`). Stage 2 enforced `L_fit_k <= 1.40 * min(stage1_mse)` via per-hypothesis dual multipliers.
- **Ambiguous linear (3 seeds):** `std_tight` (`pre = 0.0130`, `CRPS = 0.2259`, `U = 11.2%`, `R = 0.33`, `P = 0.50`, `Gap = 0.382`); `std_wide` (`pre = 0.0113`, `CRPS = 0.1898`, `U = 28.4%`, `R = 0.50`, `P = 0.50`, `Gap = 0.315`); `lag_cfdis_tight` (`pre = 0.0142`, `CRPS = 0.2186`, `U = 14.8%`, `R = 0.17`, `P = 0.17`, `Gap = 0.375`); oracle (`CRPS = 0.1235`, `U = 91.5%`, width `0.06`).
- **Identifiable nonlinear `tanh` (amp `2.0`, 2 seeds):** even `std_tight` (no disagreement loss) scored `pre = 0.0249`, `U = 3.3%`, `R = 0.00`, `P = 0.00`, `Gap = 0.294`.
- **Finding:** Unconstrained modular neural networks suffer epsilon-optimal set bloat (infinite fake internal cancellations that match pre-swap data yet break post-swap).

## 04 — Monotonic-parsimonious stages and local CF-Dis (`experiments/04_parsimonious_cfdis.py`)

**Output:** `results/04_parsimonious_cfdis.json`

- Replaced unconstrained 2D MLPs with `ParsimoniousStage` (scalar pole plus strictly increasing `Monotonic1D` map with `phi(0) = 0`, `phi'(0) = 1`, and identity-deviation penalty).
- **Ambiguous linear (5 seeds):** `mono_lag_cfdis` reduced CRPS (`0.2047 -> 0.1710`) and max gap (`0.340 -> 0.218`), lifting union coverage to `30.5%` and recall to `0.50` (`P = 0.60`).
- **Identifiable `tanh` (amp `2.0`, 3 seeds):** CRPS `0.1541 -> 0.0498`, gap `0.161 -> 0.032`, recall `0.33 -> 1.00` (`P = 0.50`).
- **Unseen algebraic saturation `v / sqrt(1 + v^2)` (amp `2.0`, 3 seeds):** CRPS `0.1076 -> 0.0396`, gap `0.108 -> 0.033`, recall `0.33 -> 1.00` (`P = 0.50`).
- **Finding:** Physical parsimony shrinks fake cancellations, but equivalent factorizations lie in disconnected loss valleys that trap local gradient repulsion.

## 05 — Symmetric Swap-and-Polish and conformalized union bands (`experiments/05_swap_and_polish.py`)

**Output:** `results/05_swap_and_polish.json`  
**Figures:** `results/figures/06_swap_polish_trajectories.svg`, `results/figures/07_union_coverage_progression.svg`

- Directly permutes learned modules `(M0, M1) -> (M1, M0)`, polishes both base and swapped models symmetrically on pre-swap data, filters by held-out pre-swap RMSE (`<= 1.35 * best`), and assigns each kept mode a pre-swap split-conformal residual radius.
- **Ambiguous linear (5 seeds, `tol = 0.06`):** `kept = 2.00` (5/5), `CRPS = 0.1234` (oracle `0.1233`), `unionCov = 90.7%` (width `0.06`), `confUnionCov = 90.8%` (width `0.07`), `R = 1.00`, `P = 1.00`, `Gap = 0.0030`.
- **Identifiable `tanh` (amp `2.0`, 3 seeds):** `kept = 1.33`, `CRPS = 0.0556` (oracle `0.0056`), `confUnionCov = 70.5%` (width `0.10`), `R = 1.00`, `P = 0.83`, `Gap = 0.0332`.
- **Unseen algebraic saturation (amp `2.0`, 3 seeds):** `kept = 1.33`, `CRPS = 0.0600` (oracle `0.0057`), `confUnionCov = 71.6%` (width `0.10`), `R = 1.00`, `P = 0.83`, `Gap = 0.0349`.
- **Single noisy sensor `q(t)` (`SD = 0.20`, 5 seeds avg):** selects the true hypothesis with post-swap RMSE `0.0009`.
- **Saturation-scale identifiability diagnostic (added post-run):** replacing stage 0 with `0.05` shifts internal signal amplitude entering stage 1 (`std(q)`: `0.632 -> 0.757` for `tanh`, `0.609 -> 0.700` for algebraic saturation). Noiseless nonlinear least-squares fits show that rescaling saturation sharpness `phi(s*v)/s` lets the wrong pole order `(0.88, 0.17)` reach bias RMSE `0.0060` (`tanh`, `s=[1.24, 0.85]`) and `0.0056` (`alg`, `s=[1.32, 0.73]`) even with exact `phi'(0) = 1` (and `0.0049` with free gain/slope), strictly below the `0.010` noise floor — versus `0.0188` for fixed-shape unit-gain `tanh`. Thus `amp = 2.0, noise = 0.01` remains practically near two-mode inside a flexible Hammerstein class.

## 06 — Four-stage `O(n)` Swap-and-Polish and active 1-sensor placement (`experiments/06_multistage_and_active_sensor.py`)

**Output:** `results/06_multistage_and_active_sensor.json`  
**Figure:** `results/figures/08_active_sensor_voi.svg`

- 4-stage cascade `(0.12, 0.33, 0.58, 0.81)` (24 total permutations), replace stage 0 with `0.05`, `noise = 0.005`.
- Proposed `4` swaps (each learned module placed in slot 0) instead of `24`: learned base poles `[0.817, 0.529, 0.185, 0.349]` (val RMSE `0.0052`), swapped val RMSEs `[0.0050, 0.0051, 0.0051, 0.0051]`, `kept = 4/4`.
- Post-swap (`tol = 0.06`): `R = 1.00`, `P = 1.00`, `Gap = 0.0117`, `CRPS = 0.0366` (oracle `0.0360`), `confUnionCov = 76.6%` (width `0.052`).
- Active 1-sensor placement (`SD = 0.30`, 200 trials):

| Placement | Entropy (bits) | Stage-0 accuracy | Post-swap MAP RMSE |
|---|---:|---:|---:|
| None | 2.000 | 25.0% | 0.0996 |
| Wire `q2` (downstream) | 1.769 | 34.5% | 0.1165 |
| Wire `q1` (middle) | 1.171 | 46.5% | 0.0813 |
| Wire `q0` (replaced stage output) | 0.000 | 100.0% | 0.0000 |

## 07 — Continuous-time RK4 motor and damped load ODE (`experiments/07_two_inertia_physics.py`)

**Output:** `results/07_two_inertia_physics.json`  
**Figure:** `results/figures/09_motor_load_physics.svg`

- Continuous-time motor + damped load ODE integrated with RK4 (`dt = 0.05 s`), `(0.08, 0.55)` vs `(0.55, 0.08)` (`max diff = 1.110e-16`, hidden motor RMSE `0.4356`). Replace motor with `tau_m = 0.02 s`, 3 seeds.
- Initial discrete 1-step-delayed draft failed (`Gap = 0.57`) due to relative-degree mismatch against continuous-time RK4 coupling; switching to continuous-time RK4 `NeuralODEStage` modules resolved it.
- True time constants `(0.08, 0.55)` and `(0.55, 0.08)` recovered on 3/3 seeds.
- Baselines: split conformal `84.8% -> 50.4%`; MLP ensemble `CRPS = 0.2759`; single-module `CRPS = 0.1976` (`U = 41.4%`, `R = 0.50`).
- GhostSwap: `CRPS = 0.1032` (oracle `0.1023`), `confUnionCov = 81.3%` (width `0.06`), `R = 1.00`, `P = 1.00`, `Gap = 0.0122`.

## 08 — Heterogeneous 3-state nonlinear servo-pendulum (`experiments/08_robot_pendulum_swap.py`)

**Output:** `results/08_robot_pendulum_swap.json`  
**Figure:** `results/figures/10_robot_pendulum_swap.svg`

- 1st-order actuator + 2nd-order rigid-body pendulum integrated with RK4 (`dt = 0.05 s`), OU torque inputs, 10 seeds per regime, deduplicated post-swap trajectories (`tol = 0.015 rad`), evaluation tolerance `0.04 rad`.
- Small-angle characteristic roots `(0.5, 2.0, 6.0)` define three robots: `A: (1/6, 2.5, 1.0)`, `B: (1/2, 6.5, 3.0)`, `C: (2.0, 8.0, 12.0)`. Gentle swings (~10 deg) alias within `0.00019 rad` (below sensor noise `0.005 rad`); vigorous swings (~93 deg) diverge by `0.039 rad` (`A-B`) and `4.305 rad` (`A-C`).
- Compared against a brute-force 9-start random multi-start baseline (`ms9`, ~3x more fits, no root-exchange jump), split conformal, black-box MLP ensemble, and oracle (mean +/- 95% CI):

| Regime (10 seeds) | Unique kept | Conformal Pre -> Post | `ms9` CRPS / R | MLP CRPS | GhostSwap CRPS (oracle) | `confU` (width) | R / P | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gentle (~10 deg, 3 worlds) | 3.00 +/- 0.00 | 84.2% -> 30.7% | 0.1125 / 0.73 | 0.3918 | 0.0986 +/- 0.0127 (0.0981) | 77.9% +/- 5.5% (0.05) | 1.00 / 1.00 | 0.0096 |
| Vigorous (~93 deg, 1 world) | 1.00 +/- 0.00 | 86.0% -> 79.1% | 0.0284 / 0.80 | 0.9128 | 0.0029 +/- 0.0001 (0.0029) | 91.1% +/- 1.3% (0.02) | 1.00 / 1.00 | 0.0004 |

- Deduplication note: on vigorous swings, raw proposal counts averaged `2.60` because nonlinear polishing moved wrong root reassignments into World A's basin; deduplicating collapsed all 10/10 seeds to exactly `1.00` unique mode.

## 09 — Bidirectional 4-state flexible-joint robot manipulator (`experiments/09_flexible_joint_robot.py`)

**Output:** `results/09_flexible_joint_robot.json`  
**Figure:** `results/figures/11_flexible_joint_robot.svg`

- Continuous-time 4-state flexible-joint arm (motor + arm link with bidirectional spring-damper torque `tau_c = k_s*(theta_m - theta_L) + d_s*(omega_m - omega_L)`, RK4, `dt = 0.02 s`, `noise = 0.008 rad`, OU torque `rho = 0.92`, only load angle `theta_L` observed). Upgrade motor to `(J_m, b_m) = (0.03, 0.08)`.
- **6-parameter continuous gauge finding:** when `(k_s, d_s)` are unknown at `mgl = 0`, `Theta_L(s)/T(s)` has only 5 independent coefficients for 6 unknowns (1D continuous manifold beyond the 2-way swap). A 6-param fit achieves `train RMSE = 0.00815` (noise `0.00800`) at `[0.192, 0.315, 0.709, 0.435, 10.313, 0.694]` vs true `(0.10, 0.15, 0.80, 0.60, 6.00, 0.40)`.
- **4-unknown benchmark (datasheet coupling `k_s = 6.0, d_s = 0.40`, 10 seeds/regime, `tol = 0.15 rad`, dedupe `0.05 rad`):**
  - Horizontal (`mgl = 0.0`): exact alias max diff `1.22e-15 rad`, hidden motor RMSE `0.1705 rad`.
  - Vertical (`mgl = 0.5`): nonlinear gravity breaks symmetry (`pre-swap A-B RMSE = 0.0420 rad`).

| Regime (10 seeds) | Unique kept | Conformal Pre -> Post | `ms9` CRPS / R | MLP CRPS | GhostSwap CRPS (oracle) | `confU` (width) | R / P | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Horizontal (`mgl=0`, 2 worlds) | 2.00 +/- 0.00 | 88.0% -> 58.6% | 0.6857 / 0.90 | 2.2080 | 0.6858 +/- 0.2426 (0.6680) | 59.9% +/- 10.8% (0.052) | 0.90 / 0.90 | 0.0929 |
| Vertical (`mgl=0.5`, 1 world) | 1.00 +/- 0.00 | 85.3% -> 72.2% | 0.0065 / 1.00 | 1.6157 | 0.0065 +/- 0.0015 (0.0047) | 77.3% +/- 8.4% (0.027) | 1.00 / 1.00 | 0.0065 |

- **Active motor-side encoder (`SD = 0.05 rad`, horizontal arm):** collapses post-swap RMSE to `0.0044 rad`.
- **Sensitivity note:** upgrading to a lighter motor (`J_m = 0.03`) amplifies small pre-swap estimation errors over 220 steps, causing `confU = 59.9%` and 2/10 seeds exceeding `0.15 rad` on the horizontal arm.

## 10 — Post-swap sensitivity-scaled conformal union bands (`experiments/10_sensitivity_conformal.py`)

**Output:** `results/10_sensitivity_conformal.json`  
**Figure:** `results/figures/12_sensitivity_conformal.svg`

- Uses **pre-swap data only** to compute the Gauss-Newton parameter covariance `Sigma_k = sigma_hat_k^2 * (J_tr^T J_tr + lam*I)^{-1}` in log-parameter space and propagates it through the swapped input Jacobian `J_post(t)` (zero post-swap target leakage!).
- Compares plain split conformal (`plain_confU`), parametric delta-Gaussian (`gauss`), and normalized sensitivity-scaled split conformal (`sens_confU`) across 40 seed runs using coverage, exact merged union width, and union Winkler interval score (lower is better):

| Regime (10 seeds) | Plain `confU` cov (w, Score) | Delta-Gaussian cov (w, Score) | `sens_confU` cov +/- 95% CI (w, Score) |
|---|---:|---:|---:|
| `08` Gentle (3 modes) | 77.9% (0.048, 0.074) | 85.4% (0.059, 0.072) | 85.6% +/- 4.2% (0.060, 0.072) |
| `08` Vigorous (1 mode) | 91.1% (0.017, 0.021) | 91.3% (0.017, 0.021) | 91.2% +/- 1.3% (0.017, 0.021) |
| `09` Flex Horiz (2 modes) | 59.9% (0.052, 0.735) | 83.6% (0.263, 0.401) | 83.9% +/- 12.1% (0.264, 0.397) |
| `09` Flex Vert (1 mode) | 77.3% (0.027, 0.055) | 87.4% (0.034, 0.045) | 87.8% +/- 4.6% (0.034, 0.045) |

- Note: `sens_confU` adds zero width bloat on `08` vigorous (`0.017 -> 0.017`), cuts union interval score by 46% on `09` horizontal, and only narrowly edges delta-Gaussian (`+0.2` to `+0.4` pts). On `09` horizontal it sits ~6 pts below nominal 90% due to linear Jacobian approximation under a 3.3x lighter motor.

## 11 — `O(n)` Swap-and-Polish vs. random multi-start scaling (`experiments/11_scaling_swap_vs_multistart.py`)

**Output:** `results/11_scaling_swap_vs_multistart.json`  
**Figure:** `results/figures/13_scaling_swap_vs_multistart.svg`

- Distinct real-pole LTI cascades for `n = 2, 3, 4, 5` (`n! = 2, 6, 24, 120` permutations, `n` distinct post-swap outputs), `noise = 0.005`, 5 seeds per level, `tol = 0.06`.
- Compares deterministic `O(n)` Swap-and-Polish (`n` proposals) against equal-budget (`n` starts) and `5x`-budget (`5n` starts) random multi-start:

| `n` (`n!`) | Oracle CRPS | GhostSwap `O(n)` R / CRPS | Multi-start `(n)` R / CRPS | Multi-start `(5n)` R / CRPS |
|---|---:|---:|---:|---:|
| 2 (2) | 0.1252 | 1.00 / 0.1252 | 0.70 / 0.1952 | 1.00 / 0.1253 |
| 3 (6) | 0.0708 | 1.00 / 0.0709 | 0.80 / 0.0814 | 1.00 / 0.0709 |
| 4 (24) | 0.0472 | 1.00 / 0.0481 | 0.90 / 0.0543 | 1.00 / 0.0481 |
| 5 (120) | 0.0327 | 1.00 / 0.0339 | 0.88 / 0.0375 | 0.96 / 0.0346 |

## 12 — MuJoCo 4.2 contact-rich flexible-joint arm (`experiments/12_mujoco_contact_arm.py`)

**Output:** `results/12_mujoco_contact_arm.json`  
**Figure:** `results/figures/14_mujoco_contact_arm.svg`

- Real MuJoCo 4.2 rigid-body 2-body flexible-joint arm (`RK4`, substep `0.005 s`, 4 substeps -> `0.02 s`, tendon coupling `k_s = 6.0, d_s = 0.40`, compliant box bumpers at `+/- ~0.58 rad`, `noise = 0.008 rad`). Optional dependency: `pip install mujoco`.
- Physics verification: free-space (`0` contacts) matches to `1.27e-8 rad` (hidden motor RMSE `0.0395 rad`, post-swap separation `0.3728 rad`). Contact-rich (`250-272` collisions) breaks symmetry by `0.1072 rad` (`~13x` above noise).
- Compares a 5-member PyTorch GRU residual world-model ensemble (+ split conformal rollout band), 9-start random multi-start (`ms9`), and GhostSwap (`plainU` and `sensU`) across 10 seeds/regime:

| Regime (10 seeds, avg contacts) | Uniq. kept | GRU CP Pre -> Post | GRU / `ms9` CRPS | GhostSwap CRPS (oracle) | `plainU` / `sensU` (w) | R / P |
|---|---:|---:|---:|---:|---:|---:|
| Free-space (12) | 2.00 +/- 0.00 | 87.4% -> 25.8% | 0.485 / 0.0824 | 0.0784 +/- 0.0197 (0.0751) | 72.7% / 93.9% (0.957) | 1.00 / 1.00 |
| With contact (320) | 1.10 +/- 0.20 | 88.6% -> 66.6% | 0.233 / 0.0776 | 0.0891 +/- 0.0373 (0.0045) | 76.4% / 81.7% (0.562) | 0.60 / 0.60 |

- **Motor-side encoder (`SD = 0.05 rad`, free-space):** drops post-swap RMSE to `0.0098 rad`.
- **Two honest contact-physics failure modes:**
  1. Finite-difference `sensU` raises free-space coverage (`72.7% -> 93.9%`) but inflates width to `0.957 rad` (Winkler score worsens `0.155 -> 0.971`) at discontinuous post-swap contact-timing derivatives.
  2. With bumper collisions during training, deduplication collapses 9/10 seeds to 1 unique mode (`1.10 +/- 0.20`), but both GhostSwap and `ms9` drop to `R = 0.60` (`Gap = 0.1325 rad`) because `least_squares` stalls in nonsmooth contact-timing local minima.

## 13 — MuJoCo contact-aware MC conformal & coarse-to-fine polish (`experiments/13_mujoco_mc_conformal_and_global.py`)

**Output:** `results/13_mujoco_mc_conformal_and_global.json`  
**Figure:** `results/figures/15_mujoco_mc_conformal.svg`

- Controlled ablation on the exact same 10 seeds/regime and real MuJoCo 4.2 bumper arm as `12`:
  1. **`mc_confU` (24-particle Monte Carlo propagation from pre-swap Gauss-Newton covariance):** rolls particles through MuJoCo (where bumpers physically clamp motion) instead of linearly extrapolating finite-difference tangents.
  2. **`coarse_polish` (LHS-32 derivative-free coarse screen on 2 trajectories + top-2 `least_squares` polish + `O(1)` swap):** targets nonsmooth contact-timing local minima.

| Regime (10 seeds) | Kept | R / P | Gap | CRPS (oracle) | `plainU` (w, S) | `linU` (w, S) | `mc_confU` +/- 95% CI (w, S) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free-space (2 modes) | 2.00 | 1.00 / 1.00 | 0.0228 | 0.0780 (0.0751) | 74.4% (0.049, 0.143) | 94.3% (0.955, 0.969) | **87.9%** +/- 5.6% (**0.082**, **0.111**) |
| With contact (1 mode) | 1.30 | **0.80 / 0.75** | **0.1040** | **0.0632** (0.0045) | 83.5% (0.330, 0.668) | 85.5% (0.326, 0.625) | 83.5% +/- 8.8% (0.328, 0.664) |

- **Takeaways:** On free-space runs whose post-swap rollout hits a bumper, `mc_confU` cuts width `11.6x` vs linear FD (`0.955 -> 0.082 rad`) and wins Winkler score over both `plainU` (`-22%`) and `linU` (`-89%`). On contact-rich training, `coarse_polish` raises recall `0.60 -> 0.80` (`P: 0.60 -> 0.75`, `CRPS: 0.0891 -> 0.0632`, `Gap: 0.1325 -> 0.1040 rad`).

## 14 — Articulated 2-DOF MuJoCo manipulator: elbow-branch ambiguity (`experiments/14_weak_prior_2dof_mujoco.py`)

**Output:** `results/14_weak_prior_2dof_mujoco.json`  
**Figure:** `results/figures/16_2dof_mujoco_elbow.svg`

- Real 2-link planar MuJoCo 4.2 arm (`l1 = l2 = 0.5 m`, `m1 = 0.8 kg`, `m2 = 0.6 kg`, full Coriolis/centrifugal coupling, hidden joint encoders, noisy end-effector `(x_ee, y_ee)` only, `noise = 0.015 m`, 10 seeds).
- Physics check: under closed-loop task-space PD (`kp = 120, kd = 14`), `elbow-down` and `elbow-up` agree to **`0.00078 m` RMSE** (~19x below noise, `3.06 rad` hidden elbow difference), yet diverge by **`0.647 m` RMSE (max `1.316 m`, 827x jump)** after an open-loop joint torque step (`[0.5, -0.6] N*m`).

| Method (10 seeds) | Kept | GRU CP Pre -> Post | CRPS (oracle) | R / P | Gap / Enc RMSE |
|---|---:|---:|---:|---:|---:|
| Black-box 5-member GRU (0 physics prior) | — | 81.2% -> **24.4%** | 0.252 (0.0961) | — | — |
| GhostSwap `fitD` (unknown damping, closed-loop masked) | 2.00 | — | 0.1581 +/- 0.0291 (0.0961) | 0.30 / 0.30 | 0.2123 m / 0.1820 m |
| GhostSwap `specD` (known damping, IK elbow-flip) | 2.00 | — | **0.0962** (0.0961) | **1.00 / 1.00** | **0.0000 m / 0.0000 m** |

- **Honest control finding:** high-gain closed-loop PD masks unknown joint damping (`d_2` rails to `0.03`), explaining why `fitD` drops to `R = 0.30` (`confU = 38.9% +/- 8.7%`) while `specD` hits `1.00/1.00` on 10/10 seeds.

## 15 — Pixel-only MuJoCo visual world model (`experiments/15_mujoco_pixel_swap.py`)

**Output:** `results/15_mujoco_pixel_swap.json`  
**Figure:** `results/figures/17_mujoco_pixel_swap.png` (PDF: `paper/figures/fig_pixel_swap.pdf`)

- Real `64x64x3` RGB top-down frames rendered by MuJoCo 4.2 on RTX 4070 CUDA. An opaque dark cylinder physically hides the motor rotor (`j_m`); a coral tip marker tracks the visible arm (`j_L`). Zero ground-truth state labels, true inertias, or post-swap frames are supplied.
- Pre-swap rendered RGB frames match identically (`max |RGB_A - RGB_B| = 0.000000`); unsupervised coral-centroid perception achieves `0.0007 rad` angle MAE.
- **3-seed foreground-weighted CNN-GRU visual world model (bounded `tanh` step, 20x non-white weighting):**
  - Pre-swap pixel RMSE `0.0268` -> post-swap `0.0672` (`2.5x` jump; moving-arm foreground RMSE `0.3569`, single predicted arm).
  - Sparse-foreground metric trap: pixel-wise split conformal stays artificially high (`90.1% -> 92.6%`) over static white floor, while moving-arm coverage sits at `14.1% -> 16.7%`.
- **GhostSwap from pixels (centroid -> `O(1)` inertia swap -> MuJoCo RGB renderer):**
  - `angle_recall = 1.00`, `angle_precision = 1.00`, `angle_max_gap = 0.0566 rad`.
  - Nearest-mode whole-frame RGB RMSE `0.0301` (`2.2x` better than CNN-GRU `0.0672`) and moving-arm foreground RMSE `0.1684` (`2.1x` sharper than CNN-GRU `0.3569`).
