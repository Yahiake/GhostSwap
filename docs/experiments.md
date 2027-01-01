# Experiment Log

All numerical results below are synthetic and specific to the included code/configurations.

## E001 — Two-component actuator/plant equivalence (`experiments/pilot/mech_eq_pilot.py`)

### Model

`q[t+1] = alpha*q[t] + 1.3*u[t]`  
`x[t+1] = a*x[t] + 0.6*q[t]`

Two hypotheses exchange `alpha=0.35` and `a=0.82` versus `alpha=0.82` and `a=0.35`.

Eliminating the hidden actuator state gives the same observable second-order relation in both cases:

`x[t+2] = (a + alpha)*x[t+1] - a*alpha*x[t] + 0.78*u[t]`.

### Verified output

- Maximum output difference for 5,000 commands: `1.776e-15`.
- Hidden actuator-state RMSE: `1.489381`.
- MLP ensemble held-out MSE on original system: `0.000427`.
- MLP ensemble MSE on replacement A: `0.038082`.
- MLP ensemble MSE on replacement B: `0.311693`.
- MLP member spread remained much smaller than the replacement prediction errors (`0.006043` and `0.005739` mean spread respectively).
- A linear ARX predictor also had low original error and failed after replacement.
- A two-hypothesis reference retained the two explanations; its equal predictive mean was not generally a physically valid system trajectory.
- Telemetry Bayesian discrimination improved with more measurements in this exact two-hypothesis setup.

### Interpretation

This illustrates that good prediction under one observable regime does not identify a hidden physical factorization. It does not establish a general failure of ensembles or of neural world models.

## E002 — Four-component scalar LTI cascade (`experiments/four_component/mech_eq_four_components.py`)

### Configuration

Poles `(0.20, 0.40, 0.65, 0.85)`, replacement pole `0.05`, 24 permutations.

### Verified output

- Maximum pre-replacement observation difference: `4.441e-16`.
- Hidden final-state spread across permutations: `0.174009`.
- Pre-replacement ARX training MSE: approximately zero.
- Pre-replacement MLP ensemble training MSE: `0.00000199`.
- Following replacement of the named first component, MLP one-step MSE across four candidate identities: `0.000044`, `0.000398`, `0.003326`, `0.028419`.
- MLP member disagreement remained low: `0.001137`, `0.001197`, `0.001629`, `0.005678`.
- Oracle candidate-set envelope coverage: `1.000` (by construction; not learned calibration).

### Interpretation

The model cannot know which post-replacement future is correct from pre-replacement I/O data alone. The four candidates become distinguishable after replacement. The exact LTI permutation equivalence is classical.

## E003 — Four-stage cascade plus nonlinear excitation (`experiments/v04/mechanismlab_v04.py`)

### Linear test

- Base poles `(0.12, 0.33, 0.58, 0.81)`.
- All 24 serial arrangements produce the same output to `8.882e-15` maximum difference.
- ARX recovers the unordered pole set in the noiseless setting.
- MLP held-out one-step MSE: `0.00150616`.
- MLP autoregressive rollout MSE after replacement: `11.571891`.
- Original ARX rollout MSE after replacement: `11.549360`.
- Four post-replacement candidates remain possible.
- The oracle candidate set contains the actual system; best candidate trajectory MSE is approximately `2.6556e-31`.
- Equal-weight candidate mean trajectory MSE: `0.592064`; this illustrates why a mean can blur physically distinct alternatives. *(Audit note: under MSE, `0.592` actually beats MLP `11.57` and ARX `11.55` because the mean minimizes expected MSE. Use CRPS and `min_mode_distance` instead of MSE to evaluate multimodal uncertainty and physical validity. Also note `v04` omits `(1-p)` DC-gain normalization, giving pre-swap DC gain `21.25` and post-swap DC gain `9.40`, `y_actual` var `8.72`; MLP rollout NRMSE = `1.15`.)*

### Telemetry and noise

- Local telemetry correctly estimates the named first-stage pole in the simulated tests.
- Unordered-pole recovery degrades with larger observation noise; results are in `experiments/v04/mechanismlab_v04_results.json`.

### Nonlinear excitation test

The stage update includes `tanh`, making the cascade order generally non-commutative. The classifier is given the true candidate pole values and chooses among 24 orders by output fit.

With sensor noise `0.003`, order classification accuracy rose from near chance at low input amplitude to `97.5%` at amplitude `2.0`. At amplitude `1.0`, increasing noise degraded accuracy from `100%` at noise `0.0005` to `14.2%` at noise `0.1`.

### Interpretation

This shows that the same hidden structure can be practically hard to identify under weak excitation yet become identifiable under sufficiently informative nonlinear excitation. It is an oracle model-comparison experiment, not a learned AI result.

## E004 — Unit tests

Four tests pass:

1. linear cascade permutations are observationally equivalent;
2. ARX recovers the unordered poles in the noiseless setting;
3. the replacement candidate set contains the actual system;
4. high nonlinear excitation is more identifying than low excitation under the specified test.

## E005 — Non-oracle finite-data inference (`experiments/01_classical_sysid.py`, `src/ghostswap/`)

### What changed from v0.4

- DC-gain normalized cascades (unit gain `1.0`) and consistent `carry_state=True` replacement semantics.
- Same noisy pre-swap dataset (`noise=0.01`, `len=2000`) shared across ARX, MLP ensemble, and Output-Error (OE) sys-ID.
- **No oracle parameters:** OE estimates unordered poles and input gain directly from noisy data; nonlinear profile-likelihood learner optimizes continuous poles from a generic template `[0.2, 0.4, 0.6, 0.8]` across all 24 orderings.
- Proper scoring rules (`CRPS`), `NRMSE`, matching units (`RMSE` vs `SD`), empirical 90% coverage, and `min_mode_distance`.
- 7/7 sys-ID & metric unit tests pass (`tests/test_sysid_and_metrics.py`).

### Verified results (2027-01-01, `results/v05_nonoracle_results.json`)

**Linear 4-stage swap (averaged over all 4 equally valid true worlds):**
- OE estimated poles: `[0.1474, 0.2875, 0.5997, 0.8063]` (MAE `0.0233`), estimated noise SD `0.01001` (true `0.01`).
- Pre-swap val RMSE: ARX `0.0216`, MLP `0.0852`, OE `0.0101`.
- Post-swap ARX point: RMSE `0.1980` (`NRMSE 0.70`).
- Post-swap MLP ensemble: RMSE `0.2028` (`NRMSE 0.71`), member SD `0.0293`, CRPS `0.1483`, 90% coverage **`12.9%`**.
- Post-swap Non-oracle OE mixture: Mean RMSE `0.0937` (`NRMSE 0.31`), CRPS **`0.0490`**, 90% coverage **`85.1%`** (width `0.246`).
- Post-swap Oracle 4-mode mixture: Mean RMSE `0.0952`, CRPS **`0.0487`**, 90% coverage **`90.2%`** (width `0.252`).
- `min_mode_distance`: ARX `0.1662`, MLP mean `0.1724`, OE mean `0.0102`, Oracle mean `0.0136` *(note: with these poles and `carry_state=True`, the mean happens to sit close to one middle mode; do not oversell `min_mode_distance` on this specific pole set)*.

**Nonlinear `tanh` cascade (no known poles, 6 trials/amp, `noise=0.002`):**
- `amp=0.05`: entropy `4.58 ± 0.01` bits (max `4.585`), `E[|p0_hat - p0|] = 0.254`, closest-mode prob `0.04`.
- `amp=0.25`: entropy `3.84 ± 0.27` bits, `E[|p0_hat - p0|] = 0.063`, closest-mode prob `0.08`.
- `amp=0.60`: entropy `2.29 ± 0.34` bits, `E[|p0_hat - p0|] = 0.018`, closest-mode prob `0.23`.
- `amp=1.00`: entropy `1.96 ± 0.42` bits, `E[|p0_hat - p0|] = 0.014`, closest-mode prob `0.26`.
- `amp=2.00`: entropy `1.36 ± 0.48` bits, `E[|p0_hat - p0|] = 0.003`, closest-mode prob `0.42`.

### Interpretation (important reality check)

1. When the parametric family is known, classical non-oracle Bayesian sys-ID nearly **matches the oracle** (`CRPS 0.0490` vs `0.0487`). The hard AI problem is doing this **without knowing the exact equations**.
2. In the nonlinear cascade, **stage-0 error collapses 85× even while 1.36 bits of global ordering ambiguity remain** — evidence for *replacement-specific sufficiency*: you don't need full global identifiability to safely predict a specific component replacement.

## E006 — Controlled, leak-free modular swap & negative result (`experiments/02_conformal_and_cfdis.py`, `src/ghostswap/modular_wm.py`)

### Setup & audit fixes

- 2-module DC-normalized Actuator–Plant swap: World A `(0.20, 0.88)` vs World B `(0.88, 0.20)`, replace Actuator with `0.05`, `noise=0.01`, `carry_state=True`.
- **Strict 4-way disjoint split** (no leakage): `train` 16×60, `cal/val` 8×60, `test_pre` 8×60, `test_post` 200 pre + 60 post (5 seeds).
- Explicit structural priors disclosed: 2-stage serial graph + static unit-DC-gain anchor (`f(c,c)≈c`), no linear/tanh equation given.
- Adds **union interval coverage** (catches empty dead-zone bloat) and **pre-swap $\varepsilon$-consistency filter** (`abs_rmse_cap=0.03`, `rel_factor=1.5`; note when even the best hypothesis exceeds `0.03`, the filter falls back to `1.5 * best`).
- Separates initialization (`tight` `N(0,0.1)` vs `wide` `U(-1.5,1.5)`) from disagreement loss (`λ_dis ∈ {0.0, 0.002, 0.01, 0.05}`).

### Verified results (2027-01-01, `results/v06_controlled_results.json`)

- True post-swap RMS separation: **`0.655`**; equal-mean `min_mode_dist`: **`0.328`** (genuinely invalid average!).
- **Split conformal (1-step, teacher-forced):** `91.1%` pre-swap → **`42.4%`** post-swap (`q = 0.0420`).
- **Split conformal (rollout):** `87.2%` pre-swap → **`47.4%`** post-swap (`q = 0.1231`).
- **Black-box MLP ensemble:** CRPS `0.2993`, central Cov90 **`6.6%`**.
- **Controlled modular ablations (pre-swap filtered):**
  - `std_tight` (`λ=0`): kept `1.6`, preRMSE `0.0417`, CRPS `0.2657`, central Cov90 `9.7%` (w `0.05`), union Cov90 `10.5%` (w `0.05`), Recall `0.50`, Prec `1.00`, Gap `0.604`.
  - `std_wide` (`λ=0`): kept `1.6`, preRMSE **`0.0312`**, CRPS **`0.2245`**, central Cov90 `29.5%` (w `0.17`), union Cov90 **`24.8%`** (w `0.05`), Recall `0.50`, Prec `0.70`, Gap **`0.471`**.
  - `cfdis_tight` (`λ=0.002`): kept `2.0`, preRMSE `0.0433`, CRPS `0.2368`, central Cov90 `49.0%` (w `0.32`), union Cov90 `9.8%` (w `0.07`), Recall `0.30`, Prec `0.30`, Gap `0.575`.
  - `cfdis_tight` (`λ=0.01`): kept `2.0`, preRMSE `0.0444`, CRPS `0.2458`, central Cov90 **`59.5%`** (w `0.51`), union Cov90 **`6.6%`** (w `0.07`), Recall **`0.00`**, Prec **`0.00`**, Gap `0.606`.
  - `cfdis_tight` (`λ=0.05`): kept `1.8`, preRMSE `0.0464`, CRPS `0.2568`, central Cov90 `47.5%` (w `0.44`), union Cov90 `5.6%` (w `0.06`), Recall **`0.00`**, Prec **`0.00`**, Gap `0.595`.
- **Oracle 2-mode ceiling:** CRPS **`0.1304`**, central Cov90 `87.5%` (w `0.53`), **union Cov90 `90.3%` (w `0.06`, 8.8× sharper!)**, Recall `1.00`, Prec `1.00`.

*(Earlier un-controlled first v0.6 run with `λ=0.5`, leaky `pre_cp_cov`, and wide-init baseline is superseded by E006 and preserved in git history only as an audit lesson.)*

### Interpretation

1. **Conformal collapse is real** on structural swaps (both 1-step and rollout), directly illustrating the limitation noted in `arXiv:2610.35877` Sec. 9.
2. **Naive `CF-Dis` hinge repulsion FAILED (negative result):** It *appeared* to improve central coverage (`9.7% → 59.5%`) and CRPS (`0.266 → 0.246`) while actually achieving **`0.00 / 0.00` recall/precision** and **worse union coverage (`6.6%`)** — classic counterfactual reward hacking on underfitted models (`preRMSE ≈ 0.044` vs noise `0.010`).
3. **Evaluation lesson:** Never score multimodal swap uncertainty using central intervals or CRPS alone — always report **union coverage + width + recall/precision** alongside **pre-swap validation RMSE**.

## E007 — GhostSwap v0.7: noise-floor Stage 1 + augmented-Lagrangian CF-Dis (`experiments/run_v07_lagrangian.py`, `src/ghostswap/lagrangian.py`)

### What changed from E006

- Fixed Stage 1 underfitting with cosine-annealed Adam (`350` steps, `lr=0.012 → 0.0005`), dropping pre-swap validation RMSE 3.5× down to `0.0113–0.0142` (true noise floor `0.0100`).
- Replaced fixed penalty `λ_dis` with per-hypothesis **augmented-Lagrangian constraint** `L_fit_k <= 1.40 * min(stage1_mse)` (dual multipliers `mu_k >= 0`).
- Added **identifiable nonlinear control** (`tanh`, `amp=2.0`, 2 seeds) to test whether the method hallucinates a fake second mode when the true system IS identifiable.

### Verified results (2027-01-01, `results/v07_lagrangian_results.json`)

**Ambiguous linear Actuator–Plant swap (3 seeds, strict 4-way split):**
- `std_tight` (`λ=0`): preRMSE `0.0130`, CRPS `0.2259`, central Cov90 `16.1%` (`0.14`), union Cov90 `11.2%` (`0.06`), Recall `0.33`, Prec `0.50`, Gap `0.382`.
- `std_wide` (`λ=0`, `U(-1.5,1.5)`): preRMSE **`0.0113`**, CRPS **`0.1898`**, central Cov90 `33.3%` (`0.24`), union Cov90 **`28.4%`** (`0.06`), Recall **`0.50`**, Prec **`0.50`**, Gap **`0.315`**.
- `lag_cfdis_tight`: preRMSE `0.0142`, CRPS `0.2186`, central Cov90 `27.9%` (`0.23`), union Cov90 `14.8%` (`0.06`), Recall **`0.17`**, Prec **`0.17`**, Gap `0.375` (dual `mu = 5–17`).
- `oracle (2-mode)`: preRMSE `0.0100`, CRPS **`0.1235`**, central Cov90 `90.2%` (`0.51`), **union Cov90 `91.5%` (`0.06`, 8.5× sharper!)**, Recall `1.00`, Prec `1.00`, Gap `0.000`.

**Identifiable nonlinear control (`tanh`, `amp=2.0`, 2 seeds):**
- `std_tight` (`λ=0`): preRMSE `0.0249`, union Cov90 `3.3%` (`0.05`), Recall `0.00`, Prec `0.00`, Gap `0.294`.
- `lag_cfdis_tight`: preRMSE `0.0272`, union Cov90 `7.4%` (`0.06`), Recall `0.00`, Prec `0.00`, Gap `0.266`.

### Interpretation (fundamental research insight)

1. Both fixes worked mechanically (`preRMSE` hit `0.011–0.014`; Lagrangian constraint kept `mu` bounded and prevented fit blowup).
2. **Yet `lag_cfdis_tight` still lost to simple `std_wide` random init**, and **even `std_tight` failed the identifiable nonlinear control (`Gap = 0.294`)**.
3. **Why:** Inside an overparameterized neural modular class `(A, P)`, the $\varepsilon$-optimal set $\mathcal{F}^\varepsilon$ contains an infinite manifold of *fake internal cancellations* that fit pre-swap noisy data perfectly yet fail under `do(A := A_new)`. Static unit-DC-gain anchoring alone does **not** shrink $\mathcal{F}^\varepsilon$ to the physical equivalence class.

## E008 — Monotonic-parsimonious stages + local Lagrangian CF-Dis (`experiments/04_parsimonious_cfdis.py`, `src/ghostswap/parsimonious.py`)

- Tested 3 minimal equation-free priors: strictly monotonic `Monotonic1D` (`phi(0)=0`), universal small-signal unit-gain anchor (`phi'(0)=1`), and Occam penalty toward identity.
- **Ambiguous linear (5 seeds):** `std_tight` `CRPS 0.2047, U=18.9%, R=0.30, P=0.30, Gap=0.340` → `mono_lag_cfdis` **`CRPS 0.1710, U=30.5%, R=0.50, P=0.60, Gap=0.218`**. Single noisy internal sensor (`SD=0.20`) yields post-swap RMSE `0.0186`.
- **Identifiable `tanh` (`amp=2.0`, 3 seeds):** `mono_lag_cfdis` drops CRPS `0.1541 → 0.0498`, Gap `0.161 → 0.032`, Recall `0.33 → 1.00` (yet `P=0.50`, `preRMSE=0.0837` because local 2nd hypothesis drifted).
- **Unseen `v/sqrt(1+v^2)` (`amp=2.0`, 3 seeds):** `mono_lag_cfdis` drops CRPS `0.1076 → 0.0396`, Gap `0.108 → 0.033`, Recall `0.33 → 1.00` (`P=0.50`).
- **Key diagnosis:** Equivalent decompositions `(0.20, 0.88)` and `(0.88, 0.20)` are *disconnected valleys* separated by a high-MSE barrier, so local gradient repulsion trapped inside $\Theta^\varepsilon$ cannot reliably tunnel between them.

## E009 — Module-Swap-and-Polish, symmetric polish + conformalized union bands (`experiments/05_swap_and_polish.py`)

- Symmetric polish applied equally to `base` and `swapped`; per-mode split-conformal radii computed strictly from held-out pre-swap validation residuals.
- **Ambiguous linear (5 seeds, `tol = 0.06`):** `kept = 2.00` on all 5/5 seeds, `CRPS = 0.1234` (oracle `0.1233`), `unionCov = 90.7%` (w `0.06`), `confUnionCov = 90.8%` (w `0.07`), `R = 1.00, P = 1.00, Gap = 0.0030`.
- **Identifiable `tanh` (`amp = 2.0`, 3 seeds):** `kept = 1.33`, `CRPS = 0.0556` (oracle `0.0056`), `unionCov = 43.2%`, `confUnionCov = 70.5%` (w `0.10`), `R = 1.00, P = 0.83, Gap = 0.0332`.
- **Unseen $v/\sqrt{1+v^2}$ (`amp = 2.0`, 3 seeds):** `kept = 1.33`, `CRPS = 0.0600` (oracle `0.0057`), `unionCov = 38.3%`, `confUnionCov = 71.6%` (w `0.10`), `R = 1.00, P = 0.83, Gap = 0.0349`.
- **Single noisy internal sensor `q(t)` (`SD = 0.20`, 5 seeds avg):** post-swap RMSE `0.0009`.

## E010 — Scaling to `n = 4` stages with `O(n)` swaps + Active 1-Sensor Placement (`experiments/06_multistage_and_active_sensor.py`)

- 4-stage cascade `(0.12, 0.33, 0.58, 0.81)` (24 total permutations), replace stage 0 with `0.05`, `noise = 0.005`.
- Only `4` swap proposals (moving each learned module into slot 0) instead of `24`: base learned poles `[0.817, 0.529, 0.185, 0.349]` (`val RMSE = 0.0052`), swapped val RMSEs `[0.0050, 0.0051, 0.0051, 0.0051]`, `kept = 4/4`.
- Post-swap (`tol = 0.06`): `R = 1.00, P = 1.00, MaxGap = 0.0117, CRPS = 0.0366` (oracle `0.0360`), `confUnionCov = 76.6%` (w `0.052`).
- Active 1-sensor placement (`SD = 0.30`, 200 trials): `no_sensor` (`2.000` bits, `25.0%` acc, `RMSE = 0.0996`), `wire_q2` (`1.769` bits, `34.5%`, `0.1165`), `wire_q1` (`1.171` bits, `46.5%`, `0.0813`), `wire_q0` (**`0.000` bits, `100.0%`, `0.0000`**).

## E011 — Continuous-time RK4 Motor + Load Physics (`experiments/07_two_inertia_physics.py`)

- Continuous-time motor + damped load ODE integrated with RK4 (`dt = 0.05 s`), `(0.08, 0.55)` vs `(0.55, 0.08)` (`max diff = 1.110e-16`, hidden motor RMSE `0.4356`). Replace motor with `tau_m = 0.02 s`.
- **Audit note:** First draft used a 1-step-delayed discrete module and failed (`Gap = 0.57`) due to relative-degree mismatch against continuous-time RK4 coupling. Replacing it with a continuous-time `NeuralODEStage` integrated with RK4 resolved the mismatch completely.
- **3-seed average:**
  - Recovered `taus`: `[(0.08, 0.55), (0.55, 0.08)]` accurately on all 3/3 seeds.
  - Split conformal: `84.8% -> 50.4%`.
  - Black-box MLP ensemble: `CRPS = 0.2759`.
  - Single-module baseline: `CRPS = 0.1976`, `confUnionCov = 41.4%`, `R = 0.50`.
  - GhostSwap: `CRPS = 0.1032` (oracle `0.1023`), `confUnionCov = 81.3%` (w `0.06`), `R = 1.00, P = 1.00, Gap = 0.0122`.

## E012 — Heterogeneous 3-state nonlinear servo-pendulum (`experiments/08_robot_pendulum_swap.py`)

- 1st-order actuator + 2nd-order rigid-body pendulum integrated with RK4 (`dt = 0.05 s`), OU torque inputs.
- Characteristic roots `(0.5, 2.0, 6.0)` define 3 distinct robots (`A: (1/6, 2.5, 1.0)`, `B: (1/2, 6.5, 3.0)`, `C: (2.0, 8.0, 12.0)`) with identical small-angle transfer functions.
- Under gentle swings (~10 deg, `amp = 0.3`), `A-B` and `A-C` differ by `0.00003-0.00019 rad` (26x-166x below sensor noise `0.005 rad`). Under vigorous swings (~93 deg, `amp = 2.0`), gravity `sin(theta)` diverges by `0.039 rad` (`A-B`) and `4.305 rad` (`A-C`).
- `O(n) = 3` characteristic-root reassignments + nonlinear RK4 polish + pre-swap epsilon-filter (`tol = 0.04 rad`, 3 seeds each):
  - **Gentle (3 worlds A/B/C):** `kept = 3.00`, conformal `93.5% -> 21.4%`, MLP `CRPS = 0.4552`, GhostSwap `CRPS = 0.0887` (oracle `0.0885`), `confUnionCov = 84.9%` (w `0.05`), `R = 1.00, P = 1.00, Gap = 0.0052`.
  - **Vigorous (1 world A):** `kept = 2.33` (note: on seeds 0 and 2 all 3 proposals slid into World A during nonlinear polish, producing duplicate copies of the same true mode; deduplicating fixes count to `1.00`), conformal `87.9% -> 70.7%`, MLP `CRPS = 0.7111`, GhostSwap `CRPS = 0.0029` (oracle `0.0029`), `confUnionCov = 91.5%` (w `0.02`), `R = 1.00, P = 1.00, Gap = 0.0004`.
