# GhostSwap

Multimodal uncertainty over observationally equivalent hidden mechanisms when a named component is replaced.

![Observational equivalence under hidden component replacement](results/figures/00_problem_diagram.svg)

## Problem

Two internal systems can produce identical input-output traces during training yet diverge after replacing a single named component. In that setting, the pre-swap covariate distribution does not shift (`w(X) = 1`), while the conditional transition mechanism does:

$$
P(Y \mid X) \neq Q(Y \mid X)
$$

Point predictors, standard deep ensembles, and fixed-mechanism conformal prediction fail after the swap.

GhostSwap studies how to recover the set of physically consistent post-swap futures without being told the underlying equations or parameters, how to score multimodal uncertainty without rewarding empty dead space, and which single internal sensor best resolves the remaining ambiguity.

## Method

For homogeneous cascades (`05`–`07`), each component is a parsimonious monotonic stage — a scalar time constant plus a strictly increasing 1D input map with unit small-signal gain and an identity-deviation penalty:

$$
s_{t+1} = \alpha s_t + (1 - \alpha)\,\phi(v_t), \qquad \phi(0) = 0, \qquad \phi'(0) = 1
$$

Local gradient repulsion either expands into fake internal cancellations on unconstrained networks or gets trapped by disconnected valleys. `Swap-and-Polish` avoids both:

1. Fit a base modular model to noisy pre-swap data.
2. Jump across the loss barrier with `O(n)` structural proposals: permute learned modules for homogeneous stages (`05`–`07`), or reassign linearized characteristic roots for heterogeneous stages (`08`).
3. Polish every candidate symmetrically on pre-swap data only.
4. Keep candidates within a held-out pre-swap error threshold and wrap each kept mode in its own split-conformal residual band (**union interval**).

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
| `08_robot_pendulum_swap.py` | Servo-pendulum, gentle ~10 deg (3 worlds) | 0.0887 *(0.0885)* | 84.9% *(0.05)* | 1.00 / 1.00 | 0.0052 |
| `08_robot_pendulum_swap.py` | Servo-pendulum, vigorous ~93 deg (1 world) | 0.0029 *(0.0029)* | 91.5% *(0.02)* | 1.00 / 1.00 | 0.0004 |

Key baselines and negative results on the same splits:

- **Conformal collapse (`02`, `07`, `08`):** Split conformal drops from 91.1% to 42.4% (1-step) and from 87.2% to 47.4% (rollout) on the 2-stage linear swap, from 84.8% to 50.4% on the RK4 motor-load drive, and from 93.5% to 21.4% on the gentle servo-pendulum.
- **Metric trap (`02`, `03`):** Naive counterfactual disagreement (`CF-Dis`) appears to raise central 90% coverage from 9.7% to 59.5%, yet scores 6.6% union coverage and 0.00 / 0.00 recall/precision. Adding noise-floor training and an augmented-Lagrangian constraint (`03`) prevents fit collapse but still trails wide random initialization due to epsilon-set bloat.
- **Nonlinear pendulum (`08`):** Black-box MLP ensembles score `CRPS = 0.4552` (gentle) and `0.7111` (vigorous), vs. `0.0887` and `0.0029` for GhostSwap. On two of three vigorous seeds, all three root-reassignment proposals converged to the same true World A trajectory (duplicate copies, zero false modes).
- **Active single-sensor placement (`06`):** One noisy sensor (`SD = 0.30`, 200 trials) placed on the output of the replaced stage (`q0`) reduces post-swap MAP RMSE to `0.0000` (100% accuracy), compared to `0.0813` (`q1`), `0.1165` (`q2`), and `0.0996` (no sensor).

![Swap-and-Polish post-swap trajectories](results/figures/06_swap_polish_trajectories.svg)

![Nonlinear servo-pendulum gentle vs vigorous regimes](results/figures/10_robot_pendulum_swap.svg)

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
- `experiments/` — numbered scripts `01` through `08` from classical sys-ID to nonlinear servo-pendulum.
- `tests/` — 16 unit tests covering equivalence checks, metrics, filters, Lagrangian bounds, and `Swap-and-Polish`.
- `results/` — JSON logs and SVG figures.
- `notebooks/walkthrough.ipynb` — interactive walkthrough.
- `docs/` — [`charter.md`](docs/charter.md), [`status.md`](docs/status.md), [`experiments.md`](docs/experiments.md), [`literature.md`](docs/literature.md), [`decisions.md`](docs/decisions.md).

## Prior work

All ten closest papers in [`docs/literature.md`](docs/literature.md) were read in full PDF (`2605.30542`, `2609.33030`, `2610.35877`, `2610.40637`, `2606.16489`, `2610.01842`, `2607.12474`, `2202.03418`, `2202.04414`, and `1908.01755`). None addresses calibrated multimodal prediction under hidden component replacement where pre-swap covariate density is unchanged and conditional dynamics shift.

## Limitations

- `05`–`07` use a Hammerstein-like monotonic-parsimonious stage prior (handles linear, `tanh`, and unseen algebraic saturation without hand-coded formulas, but stronger than an unconstrained RNN/Transformer).
- `08` assumes the coupled 1st-order actuator + damped rigid-body pendulum family (unknown parameters and unknown world), and currently reports duplicate kept copies when multiple proposals collapse into the same basin.
- On identifiable nonlinear cascades (`05`), one of three seeds kept a suboptimal second mode (`P = 0.83`), and conformalized union coverage sits around 71% rather than 90% under model mismatch.
- All experiments are low-dimensional ODE or synthetic benchmarks; visual and multi-body robotics tasks remain future work.
- No novelty claim is made beyond the documented scope of these experiments and the literature audit.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
