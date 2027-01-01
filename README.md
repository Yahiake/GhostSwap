# GhostSwap

Multimodal uncertainty over observationally equivalent hidden mechanisms when a named component is replaced.

![Problem diagram](results/figures/00_problem_diagram.svg)

## Problem

Two internal systems can produce identical input-output traces during training yet diverge after replacing a single named component. In that setting, pre-swap covariate density does not shift ($w(X) = 1$), while the conditional transition mechanism does ($P(Y \mid X) \neq Q(Y \mid X)$). Point predictors, standard deep ensembles, and fixed-mechanism conformal prediction break after the swap.

GhostSwap studies how to discover the set of physically consistent post-swap futures without being told the underlying equations, how to evaluate that uncertainty without rewarding empty dead space, and which single internal measurement best resolves the remaining ambiguity.

## Method

Each component is modeled as a parsimonious monotonic stage (scalar time constant plus a strictly increasing 1D input map with unit small-signal gain $\phi'(0)=1$ and an identity-deviation penalty). Instead of relying on local gradient repulsion — which either explodes into fake internal cancellations on unconstrained networks or gets trapped by disconnected valleys — `Swap-and-Polish`:

1. Fits a base modular model to noisy pre-swap data.
2. Directly permutes the learned modules to jump across the loss barrier (only $O(n)$ proposals are needed when replacing one named stage in an $n$-stage cascade).
3. Polishes every candidate symmetrically on pre-swap data only.
4. Filters candidates with a held-out pre-swap error threshold and wraps each kept mode in its own split-conformal residual band (**union interval**).

No equations, true parameters, or post-swap samples are given to the learner.

## Results

All benchmarks use disjoint train / validation-calibration / test splits and report CRPS, per-mode union coverage (90% target), and mode recall/precision.

| Experiment | Regime | GhostSwap CRPS *(oracle)* | Union Cov90 *(width)* | Recall / Prec | Max Gap |
|---|---|---:|---:|---:|---:|
| `01_classical_sysid.py` | 4-stage linear, known family (OE sys-ID) | 0.0490 *(0.0487)* | 85.1% *(0.246)* | — | — |
| `05_swap_and_polish.py` | 2-stage linear (5 seeds) | 0.1234 *(0.1233)* | 90.8% *(0.07)* | 1.00 / 1.00 | 0.0030 |
| `05_swap_and_polish.py` | 2-stage `tanh`, amp 2.0 (3 seeds) | 0.0556 *(0.0056)* | 70.5% *(0.10)* | 1.00 / 0.83 | 0.0332 |
| `05_swap_and_polish.py` | 2-stage $v/\sqrt{1+v^2}$, amp 2.0 (3 seeds) | 0.0600 *(0.0057)* | 71.6% *(0.10)* | 1.00 / 0.83 | 0.0349 |
| `06_multistage_and_active_sensor.py` | 4-stage linear, 4 swaps of 24 | 0.0366 *(0.0360)* | 76.6% *(0.052)* | 1.00 / 1.00 | 0.0117 |
| `07_two_inertia_physics.py` | RK4 motor + load ODE (3 seeds) | 0.1032 *(0.1023)* | 81.3% *(0.06)* | 1.00 / 1.00 | 0.0122 |

Baselines on the same benchmarks:
- On `02_conformal_and_cfdis.py` (2-stage linear, 5 seeds), split conformal drops from 91.1% to 42.4% (1-step) and from 87.2% to 47.4% (rollout). A black-box MLP ensemble gets 6.6% coverage (`CRPS = 0.2993`).
- Naive counterfactual disagreement (`CF-Dis`, `02`) appears to improve central 90% coverage (9.7% to 59.5%) while scoring 6.6% union coverage and 0.00 / 0.00 recall/precision. Adding noise-floor training and an augmented-Lagrangian constraint (`03`) prevents fit collapse but still trails simple wide initialization due to $\varepsilon$-optimal set bloat.
- On `07_two_inertia_physics.py`, continuous-time time constants `(0.08, 0.55)` and `(0.55, 0.08)` are recovered accurately on all 3 seeds. Split conformal drops from 84.8% to 50.4%; a single-module baseline scores `CRPS = 0.1976` (41.4% union coverage, 0.50 recall); the MLP ensemble scores `CRPS = 0.2759`.
- On `06_multistage_and_active_sensor.py`, adding one noisy sensor (`SD = 0.30`, 200 trials) on the output of the replaced stage (`q0`) reduces post-swap MAP RMSE to `0.0000` (100% accuracy), compared to `0.0813` (`q1`), `0.1165` (`q2`), and `0.0996` (no sensor).

![Swap-and-Polish post-swap trajectories](results/figures/06_swap_polish_trajectories.svg)

![Active single-sensor placement on a 4-stage cascade](results/figures/08_active_sensor_voi.svg)

Additional figures (`01` through `09`) live in `results/figures/`, with detailed notes and negative results in [`docs/experiments.md`](docs/experiments.md).

## Quick start

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v

python experiments/05_swap_and_polish.py
python experiments/06_multistage_and_active_sensor.py
python experiments/07_two_inertia_physics.py
```

The scripts write JSON outputs to `results/` and dependency-free SVG charts to `results/figures/`. For interactive plots in `notebooks/walkthrough.ipynb` on NumPy 2.x, install `matplotlib>=3.9`, `scipy>=1.14`, `jupyter`, and `ipykernel`.

## Repository layout

- `src/ghostswap/` — cascades, sys-ID, modular baselines, Lagrangian solver, parsimonious stages, metrics.
- `experiments/` — numbered scripts `01` through `07` reproducing the full sequence from classical sys-ID to RK4 physics.
- `tests/` — 16 unit tests covering equivalence checks, metrics, filters, Lagrangian bounds, and `Swap-and-Polish`.
- `results/` — JSON logs and SVG figures.
- `notebooks/walkthrough.ipynb` — interactive walkthrough.
- `docs/` — [`charter.md`](docs/charter.md), [`status.md`](docs/status.md), [`experiments.md`](docs/experiments.md), [`literature.md`](docs/literature.md), [`decisions.md`](docs/decisions.md).

## Prior work

All ten closest papers in `docs/literature.md` were read directly in full PDF (including `2605.30542`, `2609.33030`, `2610.35877`, `2610.40637`, `2606.16489`, `2610.01842`, `2607.12474`, `2202.03418`, `2202.04414`, and `1908.01755`). None addresses calibrated multimodal prediction under hidden component replacement where pre-swap density ratio is unchanged and dynamics shift. See [`docs/literature.md`](docs/literature.md) for the full matrix and exact quotes.

## Limitations

- The monotonic-parsimonious stage prior is a Hammerstein-like inductive bias. It avoids hand-coded equations (linear, `tanh`, and unseen algebraic saturation all work), but it is stronger than an unconstrained monolithic RNN or Transformer.
- `Swap-and-Polish` assumes candidate modules share compatible interfaces so permutations are valid proposals. Extending it to heterogeneous modules or unknown graph topologies remains open.
- On identifiable nonlinear benchmarks (`tanh` and $v/\sqrt{1+v^2}$), one of three seeds kept a suboptimal second mode (`P = 0.83`), and conformalized union coverage sits around 71% rather than 90% under distribution shift.
- All systems tested so far are low-dimensional synthetic or ODE benchmarks; high-dimensional visual and multi-body robotics tasks have not been evaluated yet.
- No novelty claim is made beyond the documented scope of the current experiments and literature audit.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
