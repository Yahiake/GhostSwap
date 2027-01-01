# GhostSwap

Multimodal uncertainty over observationally equivalent hidden mechanisms when a named component is replaced.

![Observational equivalence under hidden component replacement](results/figures/00_problem_diagram.svg)

## Problem

Two internal systems can produce identical input-output traces during training yet diverge after replacing a single named component. In that setting, the pre-swap covariate distribution does not shift (`w(X) = 1`), while the conditional transition mechanism does:

$$
P(Y \mid X) \neq Q(Y \mid X)
$$

Point predictors, standard deep ensembles, and fixed-mechanism conformal prediction fail after the swap.

GhostSwap studies how to recover the set of physically consistent post-swap futures without being told the true parameters or equations, how to score multimodal uncertainty without rewarding empty dead space, and which single internal sensor best resolves the remaining ambiguity.

## Method

For homogeneous cascades (`05`–`07`), each component is a parsimonious monotonic stage — a scalar time constant plus a strictly increasing 1D input map with unit small-signal gain and an identity-deviation penalty:

$$
s_{t+1} = \alpha s_t + (1 - \alpha) \phi(v_t), \qquad \phi(0) = 0, \qquad \phi'(0) = 1
$$

Local gradient repulsion either expands into fake internal cancellations on unconstrained networks (`02`–`03`) or gets trapped by disconnected valleys (`04`). `Swap-and-Polish` avoids both:

1. Fit a base modular model to noisy pre-swap data.
2. Jump across the loss barrier with `O(n)` structural proposals: permute learned modules for homogeneous stages (`05`–`07`), or reassign linearized characteristic roots for heterogeneous stages (`08`).
3. Polish every candidate symmetrically on pre-swap data only.
4. Keep distinct candidates within a held-out pre-swap error threshold (deduplicating basins that merge) and wrap each kept mode in its own split-conformal residual band (**union interval**).

No true parameters or post-swap observations are provided to the learner.

## Results

All benchmarks use disjoint train / validation-calibration / test splits and report CRPS, per-mode union coverage (90% target), and mode recall/precision.

| Experiment | Regime | GhostSwap CRPS *(oracle)* | Union Cov90 *(width)* | Recall / Prec | Max Gap |
|---|---|---:|---:|---:|---:|
| `01_classical_sysid.py` | 4-stage linear, known family (OE sys-ID) | 0.0490 *(0.0487)* | 85.1% *(0.246)* | — | — |
| `05_swap_and_polish.py` | 2-stage linear (5 seeds) | 0.1234 *(0.1233)* | 90.8% *(0.07)* | 1.00 / 1.00 | 0.0030 |
| `05_swap_and_polish.py` | 2-stage `tanh`, amp 2.0 (3 seeds) | 0.0556 *(0.0056)* | 70.5% *(0.10)* | 1.00 / 0.83 | 0.0332 |
| `05_swap_and_polish.py` | 2-stage algebraic sat., amp 2.0 (3 seeds) | 0.0600 *(0.0057)* | 71.6% *(0.10)* | 1.00 / 0.83 | 0.0349 |
| `06_multistage_and_active_sensor.py` | 4-stage linear, 4 swaps of 24 | 0.0366 *(0.0360)* | 76.6% *(0.052)* | 1.00 / 1.00 | 0.0117 |
| `07_two_inertia_physics.py` | RK4 motor + load ODE (3 seeds) | 0.1032 *(0.1023)* | 81.3% *(0.06)* | 1.00 / 1.00 | 0.0122 |
| `08_robot_pendulum_swap.py` | Servo-pendulum, gentle ~10 deg (10 seeds) | 0.0986 *(0.0981)* | 77.9% *(0.05)* | 1.00 / 1.00 | 0.0096 |
| `08_robot_pendulum_swap.py` | Servo-pendulum, vigorous ~93 deg (10 seeds) | 0.0029 *(0.0029)* | 91.1% *(0.02)* | 1.00 / 1.00 | 0.0004 |
| `09_flexible_joint_robot.py` | Flex-joint arm, horiz. `mgl=0` (10 seeds) | 0.6858 *(0.6680)* | 59.9% *(0.05)* | 0.90 / 0.90 | 0.0929 |
| `09_flexible_joint_robot.py` | Flex-joint arm, vert. `mgl=0.5` (10 seeds) | 0.0065 *(0.0047)* | 77.3% *(0.03)* | 1.00 / 1.00 | 0.0065 |
| `12_mujoco_contact_arm.py` | MuJoCo 4.2 free-space (10 seeds) | 0.0784 *(0.0751)* | 72.7% *(plain)* / 93.9% *(sens)* | 1.00 / 1.00 | 0.0240 |
| `12_mujoco_contact_arm.py` | MuJoCo 4.2 bumper contact (10 seeds) | 0.0891 *(0.0045)* | 76.4% *(plain)* / 81.7% *(sens)* | 0.60 / 0.60 | 0.1325 |
| `13_mujoco_mc_conformal_and_global.py` | MuJoCo 4.2 free-space + `mc_confU` | 0.0780 *(0.0751)* | **87.9%** *(w=0.082, S=0.111)* | 1.00 / 1.00 | 0.0228 |
| `13_mujoco_mc_conformal_and_global.py` | MuJoCo 4.2 contact + LHS-32 polish | **0.0632** *(0.0045)* | 83.5% *(w=0.328, S=0.664)* | **0.80 / 0.75** | **0.1040** |
| `14_weak_prior_2dof_mujoco.py` | 2-DOF MuJoCo `specD` elbow-flip (10 seeds) | **0.0962** *(0.0961)* | — | **1.00 / 1.00** | **0.0000** |
| `15_mujoco_pixel_swap.py` | MuJoCo `64x64` RGB pixels (opaque motor) | RGB RMSE **0.0301** *(CNN-GRU 0.0672)* | fg RMSE **0.168** *(0.357)* | **1.00 / 1.00** | 0.0566 |

Key baselines and negative results on the same splits:

- **Conformal collapse (`02`, `07`, `08`):** Split conformal drops from 91.1% to 42.4% (1-step) and from 87.2% to 47.4% (rollout) on the 2-stage linear swap, from 84.8% to 50.4% on the RK4 motor-load drive, and from 84.2% to 30.7% on the gentle servo-pendulum (10 seeds).
- **Metric trap (`02`, `03`):** Naive counterfactual disagreement (`CF-Dis`) appears to raise central 90% coverage from 9.7% to 59.5%, yet scores 6.6% union coverage and 0.00 / 0.00 recall/precision. Adding noise-floor training and an augmented-Lagrangian constraint (`03`) prevents fit collapse but still trails wide random initialization due to epsilon-set bloat.
- **Root-exchange vs. random multi-start (`08`, 10 seeds):** On the gentle servo-pendulum, GhostSwap (`O(n) = 3` proposals) recovers `3.00 +/- 0.00` unique modes on every seed (`R = 1.00`, `CRPS = 0.0986 +/- 0.0127`), whereas 9-start brute-force random multi-start drops to `R = 0.73` (`CRPS = 0.1125`). On vigorous swings, GhostSwap recovers `1.00 +/- 0.00` unique mode (`R = 1.00`, `CRPS = 0.0029 +/- 0.0001`), vs. `R = 0.80` (`CRPS = 0.0284`) for 9-start multi-start and `0.9128` for the MLP ensemble.
- **Bidirectional flexible-joint arm (`09`, 10 seeds):** Under horizontal free-space operation (`mgl = 0`), swapping motor and link inertia/damping leaves `theta_L(t)` identical to `1.22e-15 rad` (hidden motor RMSE `0.171 rad`). With datasheet coupling `(k_s, d_s)`, GhostSwap recovers `2.00 +/- 0.00` modes (`CRPS = 0.6858 +/- 0.2426` vs. oracle `0.6680`, MLP `2.2080`; split conformal drops `88.0% -> 58.6%`). Adding one noisy motor-side encoder (`SD = 0.05 rad`) drops post-swap RMSE to `0.0044 rad`. Vertical gravity (`mgl = 0.5`) breaks symmetry, collapsing 10/10 seeds to `1.00 +/- 0.00` mode (`CRPS = 0.0065` vs. oracle `0.0047`).
- **Sensitivity-scaled conformal union bands (`10`, 40 runs, zero post-swap leakage):** Propagating pre-swap Gauss-Newton covariance through the swapped trajectory Jacobian raises post-swap 90% union coverage on `09` horizontal from `59.9%` to `83.9%` (Winkler score `0.735 -> 0.397`, `-46%`), on `09` vertical from `77.3%` to `87.8%` (`0.055 -> 0.045`), and on `08` gentle from `77.9%` to `85.6%` (`0.074 -> 0.072`), while leaving already-calibrated `08` vigorous unchanged (`91.1% -> 91.2%`, width `0.017`).
- **`O(n)` vs. random multi-start scaling (`11`, `n = 2..5`, 5 seeds each):** GhostSwap achieves `R = P = 1.00` at every `n` (`n! = 2..120` permutations), beating equal-budget random multi-start (`R = 0.70-0.90`) at every `n` and beating `5x`-budget `ms(25)` at `n = 5` (`R = 0.96`, CRPS `0.0346` vs. `0.0339`).
- **MuJoCo 4.2 contact-rich arm (`12`, 10 seeds/regime):** Free-space operation keeps both inertia assignments aliased (`1.27e-8 rad`); a 5-member GRU world-model ensemble drops from `87.4%` to `25.8%` split conformal coverage (`CRPS = 0.485`), while GhostSwap hits `R = P = 1.00` (`CRPS = 0.0784` vs. oracle `0.0751`) and a noisy motor-side encoder yields `0.0098 rad` RMSE. Rigid-body bumper collisions break symmetry (`0.107 rad`), collapsing 9/10 seeds to 1 unique mode, while exposing two real contact limits: finite-difference sensitivity-band inflation (`0.957 rad`) and nonsmooth contact-timing minima (`R = 0.60` for both GhostSwap and `ms9`).
- **MuJoCo 4.2 MC conformal & coarse-to-fine fix (`13`, same 10 seeds/regime):** Rolling 24 pre-swap Gauss-Newton particles through MuJoCo (`mc_confU`) eliminates linear FD spikes at bumper contact — cutting free-space width `11.6x` (`0.955 -> 0.082 rad`) while hitting `87.9%` coverage and beating both `plainU` (`S = 0.143 -> 0.111`) and `linU` (`0.969 -> 0.111`). Derivative-free LHS-32 screening + polish raises contact-rich recall `0.60 -> 0.80` (`CRPS = 0.0891 -> 0.0632`, `Gap = 0.1325 -> 0.1040 rad`).
- **2-DOF articulated MuJoCo manipulator (`14`, 10 seeds):** Under closed-loop task-space PD (hidden encoders, EE only), `elbow-down` and `elbow-up` agree to `0.00078 m` (`3.06 rad` hidden elbow diff) yet diverge by `0.647 m` (max `1.316 m`) after a joint torque step. GRU split conformal drops `81.2% -> 24.4%` (`CRPS = 0.252`); estimating unknown damping under high-gain PD (`fitD`) exposes closed-loop masking (`R = 0.30`); with known damping spec (`specD`), IK elbow-flip hits `R = P = 1.00` (`CRPS = 0.0962` vs. oracle `0.0961`, 1 elbow encoder RMSE `0.0000 m`).
- **Pixel-only MuJoCo visual world model (`15`, `64x64x3` RGB, CUDA):** Opaque motor housing hides the motor rotor (`pre-swap max RGB diff = 0.000000`); unsupervised coral-centroid perception hits `0.0007 rad` MAE. A 3-seed foreground-weighted CNN-GRU predicts a single arm (`fg RMSE = 0.357`), while all-pixel split conformal stays diluted over static white floor (`90.1% -> 92.6%` vs `14.1% -> 16.7%` moving-arm). Pixel-only GhostSwap recovers both visual futures (`R = P = 1.00`, whole-frame RMSE `0.0301`, `fg RMSE = 0.168`).
- **Active single-sensor placement (`06`):** One noisy sensor (`SD = 0.30`, 200 trials) placed on the output of the replaced stage (`q0`) reduces post-swap MAP RMSE to `0.0000` (100% accuracy), compared to `0.0813` (`q1`), `0.1165` (`q2`), and `0.0996` (no sensor).

![Swap-and-Polish post-swap trajectories](results/figures/06_swap_polish_trajectories.svg)

![Nonlinear servo-pendulum gentle vs vigorous regimes](results/figures/10_robot_pendulum_swap.svg)

![Bidirectional 4-state flexible-joint robot arm](results/figures/11_flexible_joint_robot.svg)

![Sensitivity-scaled post-swap conformal union coverage](results/figures/12_sensitivity_conformal.svg)

![O(n) Swap-and-Polish vs random multi-start scaling](results/figures/13_scaling_swap_vs_multistart.svg)

![MuJoCo 4.2 contact-rich flexible-joint arm](results/figures/14_mujoco_contact_arm.svg)

![MuJoCo 4.2 contact-aware MC conformal vs linear FD](results/figures/15_mujoco_mc_conformal.svg)

![2-DOF MuJoCo arm elbow-down vs elbow-up ambiguity](results/figures/16_2dof_mujoco_elbow.svg)

![Pixel-only MuJoCo 64x64 RGB visual world model swap](results/figures/17_mujoco_pixel_swap.png)

![Active single-sensor placement on a 4-stage cascade](results/figures/08_active_sensor_voi.svg)

Additional figures (`01` through `09`) live in `results/figures/`, with full logs and negative results in [`docs/experiments.md`](docs/experiments.md).

## Quick start

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v

python experiments/05_swap_and_polish.py
python experiments/06_multistage_and_active_sensor.py
python experiments/07_two_inertia_physics.py
python experiments/08_robot_pendulum_swap.py
```

Scripts write JSON outputs to `results/` and dependency-free SVG charts to `results/figures/`. For live plotting in `notebooks/walkthrough.ipynb` on NumPy 2.x, install `matplotlib>=3.9`, `scipy>=1.14`, `jupyter`, and `ipykernel`.

## Repository layout

- `src/ghostswap/` — cascades, sys-ID, baselines, Lagrangian solver, parsimonious stages, metrics.
- `experiments/` — numbered scripts `01` through `15` from classical sys-ID to MuJoCo contact, 2-DOF articulated, and `64x64` RGB pixel swaps (`12`–`15` require optional `pip install mujoco`).
- `tests/` — 20 unit tests covering equivalence checks, metrics, filters, Lagrangian bounds, time-varying union bands, `Swap-and-Polish`, and Propositions 1–2 / Corollary 4.
- `results/` — JSON logs and SVG figures.
- `notebooks/walkthrough.ipynb` — interactive walkthrough.
- `paper/` — compiled manuscript ([`main.pdf`](paper/main.pdf)), LaTeX source (`main.tex`), BibTeX (`refs.bib`), and vector PDF figures (`figures/`).
- `docs/` — [`charter.md`](docs/charter.md), [`status.md`](docs/status.md), [`experiments.md`](docs/experiments.md), [`literature.md`](docs/literature.md), [`decisions.md`](docs/decisions.md).

## Prior work

All thirteen closest AI/ML papers (`2605.30542`, `2609.33030`, `2610.35877`, `2610.40637`, `2606.16489`, `2610.01842`, `2607.12474`, `2202.03418`, `2202.04414`, `1908.01755`, `1904.06019`, `2202.13415`, `2202.00817`) were read in full PDF, alongside six classical control-theory and identifiability lineages (profile likelihood, SIAN, unfalsified control, active fault diagnosis, MMAE/IMM, and set-membership identification). See [`docs/literature.md`](docs/literature.md) for the full matrix and exact boundaries of what is and is not novel.

## Limitations

- `05`–`07` use a Hammerstein-like monotonic-parsimonious stage prior; `08` assumes the coupled actuator-pendulum ODE family; `09` assumes the flexible-joint structure with datasheet `(k_s, d_s)`; `12`–`13` use the MuJoCo MJCF arm structure with bumper geometry.
- On `05` nonlinear cascades (`amp = 2.0, noise = 0.01`), saturation-scale rescaling creates a practical alias below noise (`0.0056-0.0060` exact unit-slope bias), leaving 1/3 seeds with a second mode (`P = 0.83`).
- On `09` horizontal, linear Gauss-Newton sensitivity conformal stays ~6 pts below nominal 90% (`83.9%`); on `12`–`13` contact-rich MuJoCo training, 2/10 seeds remain sensitive to local minima even after LHS-32 coarse screening (`R = 0.80`).
- Higher-DOF manipulators, closed-loop feedback policies, and visual observations remain open.
- No novelty claim is made for LTI commutativity, Rashomon sets, split conformal intervals, profile likelihood, unfalsified control, or active fault diagnosis.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
