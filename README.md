# GhostSwap

**When two completely different internal machines look identical from the outside, what happens when you replace one hidden part — and how do we discover all plausible futures without hand-coded equations?**

> **Honest status (2027-01-01):** Reproducible research study (**16/16 unit tests passing**, full PDF literature audit done). **No novelty claim is made.** We report **negative results**, **metric traps**, and **remaining gaps** right next to positive results.

---

## 1. The Idea in 30 Seconds (for everyone)

Imagine a car: you press the gas pedal ($u$), and the car speeds up ($y$). During training, you feel a slight delay, but you **cannot** open the hood. Two totally different setups produce the **exact same output**:

- **World A:** Fast engine (`0.20`) + slow drivetrain (`0.88`)
- **World B:** Slow engine (`0.88`) + fast drivetrain (`0.20`)

Now a mechanic **swaps the engine** for a brand-new fast one (`0.05`).

- In **World A**, the car is **still sluggish** (the slow drivetrain didn't change).
- In **World B**, the car is **suddenly snappy** (both parts are now fast).

A standard AI trained only on the old car **has zero evidence** telling World A from World B. Predicting one curve, averaging them into a fake middle curve, or trusting pre-swap confidence bands **all fail**.

![Why prediction accuracy does not identify hidden components](results/figures/00_problem_diagram.svg)

---

## 2. How GhostSwap Works (System Diagram)

```mermaid
flowchart LR
    D["Noisy pre-swap data<br/>(u, y_obs) — train / val"] --> F["1. Fit one parsimonious<br/>modular pair (M0, M1)"]
    F --> S["2. Swap-and-Polish<br/>Permute modules to (M1, M0)<br/>(jumps high-MSE barrier)"]
    F --> E["3. Pre-swap eps-filter<br/>Keep iff val_RMSE <= 1.35 * best<br/>(zero post-swap peeking)"]
    S --> P["Polish on pre-swap data"] --> E
    E -->|"Ambiguous (linear)"| M2["Keep BOTH worlds<br/>(A and B) — union 90% bands"]
    E -->|"Identifiable (tanh, alg)"| M1["Drop wrong ordering<br/>Keep 1 true world"]
    M2 --> V["Optional: 1 noisy sensor<br/>on q(t) picks true world<br/>(RMSE = 0.0008)"]
```

### Why Earlier Methods Failed (Research Progression)

```mermaid
flowchart TD
    A["01 Classical Sys-ID<br/>(knows equation shape)"] -->|"Matches oracle (CRPS 0.049)<br/>What without equations?"| B["02 Conformal + naive CF-Dis<br/>(unconstrained neural pairs)"]
    B -->|"Conformal drops 91% to 42%<br/>CF-Dis hacks central cov (6.6% union)"| C["03 Lagrangian CF-Dis<br/>(noise floor 0.011 + dual mu)"]
    C -->|"Still loses to wide init<br/>Cause: eps-set bloat"| D["04 Monotonic-Parsimonious<br/>(slope(0)=1 + Occam prior)"]
    D -->|"Shrinks fake cancellations<br/>New blocker: disconnected basins"| E["05 Swap-and-Polish<br/>(permute modules across barrier)"]
    E -->|"Linear: CRPS 0.147 (ora 0.123), P=1.00<br/>Unseen alg: 3/3 exact, R=1.00, P=1.00"| F["Next: multi-stage cascades,<br/>epistemic calibration & real sim"]
```

## 3. The Five-Step Story (ordered in `experiments/`)

| Step | Script | Question Tested | Honest Result |
|---:|---|---|---|
| **01** | [`01_classical_sysid.py`](experiments/01_classical_sysid.py) | If we *know* the equation shape (no true poles), does classical Bayesian sys-ID solve it? | **Yes** (`CRPS 0.0490` vs oracle `0.0487`). Also in nonlinear `tanh`, stage-0 error drops **85×** even while `1.36` bits of global ambiguity remain (**replacement sufficiency**). |
| **02** | [`02_conformal_and_cfdis.py`](experiments/02_conformal_and_cfdis.py) | Do split conformal & naive counterfactual disagreement (`CF-Dis`) work on a strict 4-way leak-free split? | **No.** Conformal drops **91.1% → 42.4%** (1-step) and **87.2% → 47.4%** (rollout). Naive `CF-Dis` looks good on central cov (`59.5%`) yet hits **`6.6%` union cov, `0.00/0.00` R/P** (reward hacking!). |
| **03** | [`03_lagrangian_ablation.py`](experiments/03_lagrangian_ablation.py) | If we fix underfitting (noise floor `0.011`) + enforce $\mathcal{L}_{\text{pre}} \le \varepsilon$ via dual multipliers, does `CF-Dis` work? | **No.** Fit stays tight (`0.0142`), yet `lag_cfdis` (`R=0.17, U=14.8%`) loses to wide random init (`R=0.50, U=28.4%`). Reason: overparameterized neural modules suffer **$\varepsilon$-optimal set bloat** (infinite fake cancellations). |
| **04** | [`04_parsimonious_cfdis.py`](experiments/04_parsimonious_cfdis.py) | Do minimal equation-free priors (monotonic input map, $\phi'(0)=1$ interface, Occam parsimony) fix $\varepsilon$-set bloat? | **Partially!** On linear, CRPS drops (`0.205 → 0.171`) and Gap shrinks (`0.340 → 0.218`). On identifiable `tanh` & unseen $v/\sqrt{1+v^2}$, Recall jumps `0.33 → 1.00`. **New blocker:** equivalent modes are *disconnected valleys*, so local gradient descent gets trapped (`R=0.50`). |
| **05** | [`05_swap_and_polish.py`](experiments/05_swap_and_polish.py) | Can **Module-Swap-and-Polish** (permute learned neural modules directly across the barrier + pre-swap $\varepsilon$-filter) solve it? | **Yes — major jump!** On ambiguous linear (5 seeds): **`CRPS 0.1473` (oracle `0.1233`), Union Cov `72.1%`, `R=0.90, P=1.00`** (4/5 seeds hit **`R=1.00, P=1.00`**!). On identifiable `tanh` & unseen $v/\sqrt{1+v^2}$: **`R=1.00, P=0.83–1.00`**, zero fake modes on all 3/3 unseen `alg` seeds! |

---

## 4. Key Results & Figures

### A. Classical Baseline & Replacement Sufficiency (`01_classical_sysid.py`)

![Post-swap linear 4-stage futures](results/figures/01_linear_cascade_futures.svg)
![Nonlinear ordering entropy vs excitation](results/figures/02_nonlinear_entropy_collapse.svg)

### B. Conformal Collapse & The Central-Interval Metric Trap (`02_conformal_and_cfdis.py`)

On a bimodal swap separated by **`0.655` RMS** (equal mean sits **`0.328` RMS** from every valid world), **central `[5%, 95%]` coverage** wastes width covering impossible dead space between modes. Our **union interval coverage** wraps a tight band around *each* proposed mode separately — exposing fake separation immediately (`oracle` union width `0.06` vs central `0.51`, **8.5× sharper!**).

![Leak-free 90% coverage collapse](results/figures/03_conformal_collapse.svg)
![Central vs union metric trap](results/figures/04_metric_trap_cfdis.svg)

### C. Why Local Gradients Fail — And How Swap-and-Polish Jumps the Barrier (`03` → `05`)

![Lagrangian CF-Dis trajectories](results/figures/05_lagrangian_trajectories.svg)
![GhostSwap Swap-and-Polish matching both true worlds](results/figures/06_swap_polish_trajectories.svg)
![Union 90% coverage progression from 10.5% to 72.1%](results/figures/07_union_coverage_progression.svg)

| Experiment `05_swap_and_polish.py` (strict `tol_rmse = 0.06`, zero equations) | Kept | CRPS *(oracle)* | Union Cov90 *(width)* | Recall | Prec | Max Gap (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **Ambiguous Linear** (5 seeds) | 1.80 | **0.1473** *(0.1233)* | **72.1%** *(0.06)* | **0.90** | **1.00** | 0.1247 |
| **Identifiable `tanh`** (`amp=2.0`, 3 seeds) | 1.33 | **0.0499** *(0.0057)* | 37.7% *(0.04)* | **1.00** | **0.83** | **0.0365** |
| **Unseen $v/\sqrt{1+v^2}$** (`amp=2.0`, 3 seeds) | **1.00** | **0.0213** *(0.0057)* | 43.2% *(0.03)* | **1.00** | **1.00** | **0.0292** |

*Plus single-sensor value of information:* on the linear swap, adding **one noisy sensor** on the internal state $q(t)$ (`SD = 0.20`, 20× noisier than the output!) picks the true discovered hypothesis with average **post-swap RMSE = `0.0008`** (vs. `0.655` mode separation!).

---

## 5. Prior Work (Full PDFs Read Directly, 2027-01-01)

Full matrix with exact quotes and section/page refs: [`docs/literature.md`](docs/literature.md).

| Paper | Overlap | Explicit gap |
|---|---|---|
| **Mittal & Gupta (2026)**, [`2610.35877`](https://arxiv.org/abs/2610.35877) | Weighted conformal uncertainty under policy intervention | Sec. 9 (p. 11): requires *shared conditional dynamics*; explicitly defers **mechanism shift** |
| **Wei et al. (2026)**, [`2609.33030`](https://arxiv.org/abs/2609.33030) | Sufficiency equivalence classes ($\Pi_M \preceq \Pi_R \preceq \Pi_D$) for planning | Point predictors; no component replacement or multimodal calibration |
| **Lee, Yao & Finn (ICLR 2023)**, [`DivDis, 2202.03418`](https://arxiv.org/abs/2202.03418) | Diversify hypotheses on $\mathcal{F}^\varepsilon$ via unlabeled target inputs | Needs unlabeled OOD inputs $D_T$ under a fixed map; local gradients miss disconnected basins |
| **Pagliardini et al. (ICLR 2023)**, [`D-BAT, 2202.04414`](https://arxiv.org/abs/2202.04414) | Diversity-by-disagreement on OOD data | Covariate shift / OOD inputs, not internal module swaps |
| **Zhang et al. (2026)**, [`BRICKS-WM, 2606.16489`](https://arxiv.org/abs/2606.16489) | Agent/Background reuse via interface protocol | Assumes single clean decomposition; no ambiguity set |
| **Zhang et al. (2026)**, [`Mechanism Consistency, 2610.01842`](https://arxiv.org/abs/2610.01842) | Accuracy vs. directional sign on *action* shifts | Declared signs; point forecasts; no part swaps |
| **Posner, Lei & Schölkopf (2026)**, [`2607.12474`](https://arxiv.org/abs/2607.12474) | Perspective on mechanistic world models | Conceptual manifesto; notes CRL struggles past synthetic tasks |

---

## 6. Honest Limitations (read before citing!)

1. **Structural prior disclosed:** `04` and `05` use a Hammerstein-like `ParsimoniousStage` (scalar memory pole $\alpha$ + flexible strictly monotonic 1D map $\phi(v)$ with $\phi(0)=0, \phi'(0)=1$ and Occam penalty). Much weaker than giving linear/`tanh` equations, *but stronger* than an unconstrained monolithic RNN/Transformer.
2. **Swap-and-Polish scope:** Permuting learned modules directly works cleanly when candidate modules share compatible interfaces (homogeneous 2-stage or $n$-stage cascades). Heterogeneous or unknown-graph systems need a broader proposal operator.
3. **One underfitted base seed in `05`:** On linear seed `0`, `base` stopped at `0.0165` while `swap` hit `0.0100`, dropping `base` (giving `R=0.90` average instead of `1.00` — the other 4/5 seeds hit **`R=1.00, P=1.00`**). Polishing `base` equally fixes this cleanly.
4. **Epistemic residual calibration on nonlinear regimes:** On `tanh` and `alg`, `Gap` is tiny (`0.029–0.037`) and `R=1.00`, yet `unionCov90` is `38%–43%` because the tight sensor-noise band (`±1.64 × 0.01`) doesn't yet include the tiny `~0.02` neural approximation error.
5. **Scale:** All experiments are synthetic 1D/2-stage/4-stage systems — no pixel or MuJoCo/robot validation yet.

---

## 7. Repo Layout & Quick Start

```text
GhostSwap/
├── LICENSE                    # Apache 2.0
├── README.md                  # Story, math, results, limitations (you are here)
├── requirements.txt
├── src/ghostswap/
│   ├── cascades.py            # Normalized linear & nonlinear cascades
│   ├── sysid.py               # Output-Error & nonlinear Bayesian sys-ID
│   ├── baselines.py           # ARX point & black-box MLP ensemble
│   ├── modular_wm.py          # Actuator–Plant benchmark, conformal, CF-Dis, ε-filter
│   ├── lagrangian.py          # Noise-floor Stage 1 + augmented-Lagrangian CF-Dis
│   ├── parsimonious.py        # Monotonic-parsimonious stages
│   └── metrics.py             # RMSE, NRMSE, CRPS, central & union coverage, R/P
├── experiments/
│   ├── 01_classical_sysid.py
│   ├── 02_conformal_and_cfdis.py
│   ├── 03_lagrangian_ablation.py
│   ├── 04_parsimonious_cfdis.py
│   └── 05_swap_and_polish.py
├── tests/                     # 16 unit tests named by component
├── notebooks/
│   └── walkthrough.ipynb      # Interactive visual lab book
├── results/                   # Matching 01..05 JSONs + 8 curated SVG figures
└── docs/
    ├── charter.md             # Philosophy & guardrails
    ├── status.md              # Executive snapshot
    ├── experiments.md         # Detailed experiment log (E001–E009)
    ├── literature.md          # Verified 2022–2026 PDF matrix
    └── decisions.md           # Assumptions, rules & open questions
```

```bash
python -m pip install -r requirements.txt

# Run all 16 unit tests
python -m unittest discover -s tests -p "test_*.py" -v

# Reproduce any experiment in order
python experiments/01_classical_sysid.py
python experiments/02_conformal_and_cfdis.py
python experiments/03_lagrangian_ablation.py
python experiments/04_parsimonious_cfdis.py
python experiments/05_swap_and_polish.py
```

*Note: On NumPy 2.x, all scripts generate dependency-free SVGs directly. For interactive plots inside `notebooks/walkthrough.ipynb`, run `python -m pip install --upgrade "matplotlib>=3.9" "scipy>=1.14" jupyter ipykernel`.*

## 8. License

Apache License 2.0 — see [`LICENSE`](LICENSE).
