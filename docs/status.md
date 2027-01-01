# Status (2027-01-01)

GhostSwap is an active research prototype covering experiments `01` through `07` with 16 passing unit tests and a 10-paper full-text PDF literature audit.

## Completed milestones

- `01_classical_sysid.py` — non-oracle OE Bayesian sys-ID matches oracle (`CRPS 0.0490` vs `0.0487`); nonlinear `tanh` shows replacement sufficiency (`1.36` bits global ambiguity, 85x drop in stage-0 error).
- `02_conformal_and_cfdis.py` — leak-free 4-way split demonstrates conformal collapse (`91.1% -> 42.4%` 1-step, `87.2% -> 47.4%` rollout) and central-vs-union metric trap (naive `CF-Dis`: `59.5%` central vs `6.6%` union, `0.00/0.00` R/P).
- `03_lagrangian_ablation.py` — noise-floor training + augmented-Lagrangian constraint prevents fit blowup yet loses to wide init due to $\varepsilon$-optimal set bloat.
- `04_parsimonious_cfdis.py` — monotonic-parsimonious stages shrink fake cancellations, exposing disconnected-basin barriers under local gradient search.
- `05_swap_and_polish.py` — symmetric polish + conformalized union bands hit 5/5 perfection on 2-stage linear (`CRPS 0.1234` vs oracle `0.1233`, `confU = 90.8%`, `R = 1.00, P = 1.00, Gap = 0.0030`), and raise nonlinear `tanh` / unseen algebraic saturation `confU` to `70.5% / 71.6%` (`R = 1.00, P = 0.83`).
- `06_multistage_and_active_sensor.py` — scales to `n = 4` stages (24 permutations) with only `O(n) = 4` swap proposals (`R = 1.00, P = 1.00, Gap = 0.0117, CRPS = 0.0366` vs oracle `0.0360`). Active 1-sensor placement (`SD = 0.30`, 200 trials) gives `0.0000` post-swap RMSE on `q0` vs `0.0813` (`q1`), `0.1165` (`q2`), `0.0996` (no sensor).
- `07_two_inertia_physics.py` — continuous-time RK4 Neural ODE recovers true motor/load time constants `(0.08, 0.55)` and `(0.55, 0.08)` across all 3 seeds (`CRPS = 0.1032` vs oracle `0.1023`, `confU = 81.3%`, `R = 1.00, P = 1.00, Gap = 0.0122`).
- `08_robot_pendulum_swap.py` — heterogeneous 3-state RK4 servo-pendulum (`O(n) = 3` characteristic-root reassignments). Gentle ~10 deg (3 worlds A/B/C): conformal collapses `93.5% -> 21.4%`, MLP `CRPS = 0.4552`, GhostSwap `kept = 3.00`, `CRPS = 0.0887` (oracle `0.0885`), `confU = 84.9%`, `R = 1.00, P = 1.00, Gap = 0.0052`. Vigorous ~93 deg (1 world A): MLP `CRPS = 0.7111`, GhostSwap `CRPS = 0.0029` (oracle `0.0029`), `confU = 91.5%`, `R = 1.00, P = 1.00, Gap = 0.0004` (two seeds collapsed duplicate proposals into World A).

## Open directions

- Deduplicate converged proposals in `08` before reporting `n_kept`.
- Multi-body / visual robotics benchmark (e.g., MuJoCo joint or actuator swap).
- Tighter calibration for conformalized union coverage under nonlinear model mismatch.
