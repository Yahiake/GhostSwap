# Status (2027-01-01)

GhostSwap (`https://github.com/Yahiake/GhostSwap`) contains experiments `01` through `14`, `17/17` passing unit tests, a 13-paper full-text ML PDF audit, a 6-lineage control-theory/identifiability comparison, 17 validated SVG figures, and a compiled 5-page workshop body + references + appendix ([`paper/main.pdf`](../paper/main.pdf), 8 pages total).

## Completed milestones

- `01_classical_sysid.py` — non-oracle OE sys-ID matches oracle (`CRPS 0.0490` vs `0.0487`); nonlinear `tanh` shows replacement sufficiency (`1.36` bits global ambiguity, 85x drop in stage-0 error).
- `02_conformal_and_cfdis.py` — leak-free 4-way split demonstrates conformal collapse (`91.1% -> 42.4%` 1-step, `87.2% -> 47.4%` rollout) and central-vs-union metric trap (naive `CF-Dis`: `59.5%` central vs `6.6%` union, `0.00/0.00` R/P).
- `03_lagrangian_ablation.py` — noise-floor training + augmented-Lagrangian constraint prevents fit blowup yet loses to wide init due to epsilon-set bloat.
- `04_parsimonious_cfdis.py` — monotonic-parsimonious stages shrink fake cancellations, exposing disconnected-basin barriers under local gradient search.
- `05_swap_and_polish.py` — symmetric polish + conformalized union bands hit 5/5 on 2-stage linear (`CRPS 0.1234` vs oracle `0.1233`, `confU = 90.8%`, `R = P = 1.00, Gap = 0.0030`), and raise nonlinear `tanh` / algebraic saturation `confU` to `70.5% / 71.6%` (`R = 1.00, P = 0.83`). Follow-up diagnostics expose saturation-scale aliasing below the `0.010` noise floor (`0.0056-0.0060` exact unit-slope bias).
- `06_multistage_and_active_sensor.py` — scales to `n = 4` stages (24 permutations) with `O(n) = 4` swap proposals (`R = P = 1.00, Gap = 0.0117, CRPS = 0.0366` vs oracle `0.0360`). Active 1-sensor placement (`SD = 0.30`, 200 trials) gives `0.0000` post-swap RMSE on `q0` vs `0.0813` (`q1`), `0.1165` (`q2`), `0.0996` (no sensor).
- `07_two_inertia_physics.py` — continuous-time RK4 Neural ODE recovers true motor/load time constants across 3/3 seeds (`CRPS = 0.1032` vs oracle `0.1023`, `confU = 81.3%`, `R = P = 1.00, Gap = 0.0122`).
- `08_robot_pendulum_swap.py` — heterogeneous 3-state RK4 servo-pendulum (10 seeds, deduplicated, vs `ms9`). Gentle ~10 deg: `3.00 +/- 0.00` modes, `CRPS = 0.0986 +/- 0.0127` (oracle `0.0981`, `ms9` `0.1125`, MLP `0.3918`), `R = 1.00` (`ms9` `0.73`), CP `84.2% -> 30.7%`. Vigorous ~93 deg: `1.00 +/- 0.00` mode, `CRPS = 0.0029 +/- 0.0001` (oracle `0.0029`, `ms9` `0.0284`, MLP `0.9128`), `R = 1.00` (`ms9` `0.80`).
- `09_flexible_joint_robot.py` — bidirectional 4-state RK4 flexible-joint arm (10 seeds). Logs the 6-parameter continuous gauge manifold (`5` invariants for `6` unknowns). With datasheet `(k_s, d_s)`: horizontal `mgl = 0` (`1.22e-15 rad` alias, `2.00 +/- 0.00` modes, `CRPS = 0.6858`, motor encoder RMSE `0.0044 rad`); vertical `mgl = 0.5` (`1.00 +/- 0.00` mode, `CRPS = 0.0065`, `R = P = 1.00`).
- `10_sensitivity_conformal.py` — pre-swap Gauss-Newton sensitivity-scaled conformal union bands (40 runs, zero post-swap leakage). Closes most of the gap on smooth ODEs: `09` horiz `59.9% -> 83.9%` (Score `0.735 -> 0.397`), `09` vert `77.3% -> 87.8%`, `08` gentle `77.9% -> 85.6%`, `08` vig `91.1% -> 91.2%` (zero width bloat).
- `11_scaling_swap_vs_multistart.py` — `O(n)` Swap-and-Polish holds `R = P = 1.00` across `n = 2..5` (`n! = 2..120`), beating equal-budget multi-start (`R = 0.70-0.90`) at every `n` and `5x`-budget `ms(25)` at `n = 5` (`R = 0.96`).
- `12_mujoco_contact_arm.py` — real MuJoCo 4.2 flexible-joint arm with rigid-body bumper collisions (10 seeds/regime) vs 5-member GRU residual ensemble and `ms9`. Free-space: `1.27e-8 rad` alias, GRU CP `87.4% -> 25.8%`, `CRPS 0.485` vs GhostSwap `0.0784` (`R = P = 1.00`, motor encoder `0.0098 rad`). Exposes two contact limits: linear FD `sensU` width inflation (`0.957 rad`) and nonsmooth contact minima (`R = 0.60`).
- `13_mujoco_mc_conformal_and_global.py` — fixes both MuJoCo `12` limits on identical seeds: 24-particle Monte Carlo propagation (`mc_confU`) cuts free-space width `11.6x` (`0.955 -> 0.082 rad`, `87.9% +/- 5.6%` coverage, Score `0.969 -> 0.111` vs plain `0.143`); derivative-free LHS-32 coarse screen + polish boosts contact-rich recall `0.60 -> 0.80` (`P = 0.75`, CRPS `0.0891 -> 0.0632`, Gap `0.1325 -> 0.1040 rad`).
- `14_weak_prior_2dof_mujoco.py` — real 2-DOF articulated MuJoCo manipulator (`elbow-down` vs `elbow-up`, hidden encoders, EE only, 10 seeds). Pre-swap closed-loop PD agrees to `0.00078 m` (`3.06 rad` hidden elbow diff) and diverges `0.647 m` (max `1.316 m`) post-swap. GRU CP drops `81.2% -> 24.4%` (`CRPS 0.252`); `fitD` exposes closed-loop damping masking (`R = 0.30`); `specD` IK elbow-flip hits `R = P = 1.00`, `CRPS = 0.0962` (oracle `0.0961`), elbow encoder RMSE `0.0000 m`.

## Open directions

- Higher-DOF / pixel-based robotic manipulation benchmarks with real contacts.
- Adapting conformal calibration for unconstrained neural modules (`05`) under internal interface shift.
- Weakening structural priors in `05`–`09` and `12`–`13` without reintroducing epsilon-set bloat.
