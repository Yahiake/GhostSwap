# Current Status (2027-01-01)

**GhostSwap** (`src/ghostswap/`) is a reproducible research study on **observational equivalence (aliasing), named component replacement, and multimodal uncertainty calibration**.

**Status:** Clean, organized, reproducible (`01` → `05`, **16/16 unit tests passing**). **No novelty claim established.**

## Summary of Verified Experiments

| # | Script | Key Verified Result | Takeaway |
|---|---|---|---|
| **01** | `01_classical_sysid.py` | OE Bayesian sys-ID gets `CRPS 0.0490` vs oracle `0.0487`. Nonlinear `tanh` `amp=2.0`: `1.36` bits global ambiguity remain, stage-0 error drops **85×** (`0.254 → 0.003`). | Classical math solves small known-equation toys. **Replacement sufficiency** is weaker than global identifiability. |
| **02** | `02_conformal_and_cfdis.py` | Strict 4-way split (5 seeds). Conformal 1-step `91.1% → 42.4%`, rollout `87.2% → 47.4%`. Naive `CF-Dis`: `59.5%` central cov vs **`6.6%` union cov, `0.00/0.00` R/P**. | Structural swaps break fixed-mechanism conformal (`2610.35877` Sec. 9). Central intervals hide fake-mode cheating. |
| **03** | `03_lagrangian_ablation.py` | Stage 1 hits noise floor (`preRMSE 0.0113–0.0142`). Lagrangian holds fit tight yet `lag_cfdis` (`R=0.17, U=14.8%`) loses to `std_wide` (`R=0.50, U=28.4%`). | Overparameterized neural modules suffer **$\varepsilon$-optimal set bloat** (infinite fake cancellations). |
| **04** | `04_parsimonious_cfdis.py` | Monotonic-parsimonious stages: linear CRPS `0.205 → 0.171`, Gap `0.340 → 0.218`; identifiable `tanh` & unseen `alg` Recall `0.33 → 1.00`, Gap `0.032–0.033`. | Physical parsimony shrinks $\mathcal{F}^\varepsilon$, **but** equivalent modes are *disconnected valleys* that trap local gradients. |
| **05** | `05_swap_and_polish.py` | **Module-Swap-and-Polish** (strict `tol=0.06`): linear **CRPS `0.1473` (ora `0.1233`), Union Cov `72.1%`, `R=0.90, P=1.00`** (4/5 seeds `1.00/1.00`!); `tanh` `R=1.00, P=0.83`; unseen `alg` **`R=1.00, P=1.00, kept=1.00`**. Single noisy sensor (`SD=0.20`): **`RMSE = 0.0008`**. | Barrier-jumping permutation proposals + pre-swap $\varepsilon$-filter recover real equivalence classes without equations. |

## Next Research Steps

1. Fix the single underfitted base seed in `05` (polish both `base` and `swapped` equally) and add epistemic residual calibration for nonlinear union coverage (`38%–43% → ~90%`).
2. Generalize `Swap-and-Polish` to **3–4 component cascades** and **coupled/bidirectional nonlinear dynamics** (e.g., pendulum/cartpole/robot actuator swap in a real physics sim).
3. Read `arXiv:2605.30542` (Thorpe et al., 2026) and Rashomon-set literature before making any novelty claim.
