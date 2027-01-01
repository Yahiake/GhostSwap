# Prior Work and Literature Matrix

```mermaid
flowchart LR
    subgraph FixedMech["Fixed mechanism P(Y|X) = Q(Y|X)"]
        CP["Mittal & Gupta 2026<br/>(2610.35877)<br/>Weighted Conformal"]
        DD["DivDis / D-BAT 2023<br/>(2202.03418 / 2202.04414)<br/>OOD Disagreement"]
    end
    subgraph ActionOrPlan["Action shift / planning query"]
        MC["Zhang et al. 2026<br/>(2610.01842)<br/>Directional Sign"]
        WM["Wei et al. 2026<br/>(2609.33030)<br/>Planning Sufficiency"]
    end
    subgraph ModularReuse["Modular reuse (single split)"]
        BR["BRICKS-WM 2026<br/>(2606.16489)<br/>Agent / Background"]
        VC["VCD / COMET 2022-24<br/>(2206.11131 / 2404.15109)<br/>Multi-env Modules"]
    end
    GS["GhostSwap<br/>Hidden-component swap<br/>P(Y|X) != Q(Y|X), w(X)=1<br/>Multimodal union sets"]
    FixedMech -.->|"breaks when part swaps"| GS
    ActionOrPlan -.->|"different intervention"| GS
    ModularReuse -.->|"assumes 1 decomposition"| GS
```

**Last updated:** 2027-01-01  
**Verification level:** **All 13 PDFs read directly** from `papers/`: `2605.30542v1`, `2609.33030v1`, `2610.35877v1`, `2610.40637v2` (`world2vec`), `2202.03418v3` (`DivDis`), `2202.04414v2` (`D-BAT`), `2606.16489v1` (`BRICKS-WM`), `2610.01842v1` (`Mechanism Consistency`), `2607.12474v2` (`Mechanistic World Models`), `1908.01755v4` (Rashomon Sets), `1904.06019v3` (Covariate-Shift Conformal), `2202.13415v5` (Conformal Beyond Exchangeability), and `2202.00817v2` (Differentiable Simulators vs. Zeroth-Order). Only `VCD` and `COMET` remain abstract/metadata-verified.

## Literature Matrix vs. GhostSwap Question

| Paper | Venue / ID | Core Problem & Assumptions | Obs / Interventions | Uncertainty Represented | Eval & Code | Closest Overlap & Gap vs. GhostSwap |
|---|---|---|---|---|---|---|
| **VCD** (Lei, Schölkopf, Posner) | 2022 / TMLR 2023, [arXiv:2206.11131](https://arxiv.org/abs/2206.11131) | Modular latent causal dynamics; sparse changes across envs | High-dim obs; adapts across env interventions | Variational posterior (single factorized model) | Fast env adaptation; no official public repo found | Modular reuse across envs; does **not** track observationally equivalent component assignments |
| **COMET** (Lei, Nolte, Schölkopf, Posner) | 2024, [arXiv:2404.15109](https://arxiv.org/abs/2404.15109) | Independent mechanism discovery via winner-takes-all | Multi-env trajectories; recomposes modules OOD | Learned routing (not equivalence-class posterior) | OOD transfer; no public repo indexed | Reusable mechanisms; relies on multi-env diversity to separate modules |
| **BRICKS-WM** (Zhang et al.) | 2026, [arXiv:2606.16489](https://arxiv.org/abs/2606.16489) | Separates actuated **Agent** from frozen **Background** via learned interface | Continuous-control MBRL; swaps agents | Standard latent WM (not set-valued swap uncertainty) | Control + reuse; no public repo indexed yet | Closest to **named component replacement**; does **not** handle pre-swap non-identifiability |
| **Mechanism Consistency** (Zhang et al.) | 2026, [arXiv:2610.01842](https://arxiv.org/abs/2610.01842) | Accuracy vs. directional sign consistency under changed *actions* | Time-series states, actions, exogenous inputs (8 datasets) | Point forecast + directional sign loss | MAE & consistency; [TSWM-Official-Repo](https://github.com/HaochenZhang717/TSWM-Official-Repo) | Proves low error ≠ right mechanism, but tests *action* shifts, not *hidden component replacement* |
| **world2vec** (Schmidt, González Laiz, Szuppinger, Schneider) | Dec 2026, [arXiv:2610.40637](https://arxiv.org/abs/2610.40637) | Action-conditioned Neural ODE latent dynamics from pixels, no rewards (DCL / SIGReg) | MuJoCo pixels + actions; 71 `dysts` attractors + SINDy | Identifies latents up to **affine coordinate transform** (fixed dynamics) | High LRC/EQA, `worldmodels.science` | Affine equivalence is sufficient for *fixed* dynamics and MPC, not for assigning physical roles across **named component replacement** or producing multimodal swap sets |
| **Rashomon Sets** (Semenova, Rudin, Parr) | May 2022, [arXiv:1908.01755](https://arxiv.org/abs/1908.01755) | Formal theory of $\varepsilon$-optimal model sets ($\hat R_{\text{set}}(\mathcal{F},\theta)$), Rashomon ratio, existence of simpler accurate models | Fixed supervised datasets | Volume/existence of multiple near-optimal models | Generalization bounds + tabular/synthetic | Explains our empirical findings directly: (1) Rashomon sets can be **disconnected** (p. 2, 4), trapping local gradients; (2) simpler model classes shrink Rashomon bloat (Thm. 5) |
| **Mechanistic World Models** (Posner, Lei, Schölkopf) | July 2026, [arXiv:2607.12474](https://arxiv.org/abs/2607.12474) | Perspective: shift AI4Science from prediction to explanatory mechanisms | Conceptual | Discusses explanatory vs. predictive models | Perspective; no code | Same high-level motivation; no replacement-ambiguity benchmark |
| **Physically Viable World Models** (Thorpe et al., UT Austin) | May 2026, [arXiv:2605.30542](https://arxiv.org/abs/2605.30542) | Position paper: query-conditioned modular physical abstractions (ramp/cup, jelly wall, pouring, flooded road) | Visual scenes with hidden material properties (density, restitution, viscosity) | Calls for conditional responses when unidentifiable | Sim suite (`pvwm/physically-viable-world-models`) | Sec. 4 (p. 9) explicitly notes such models *"do not overcome identifiability limits."* Does **not** study component-swap equivalence discovery (`Swap-and-Polish`) or union-interval calibration |
| **What Must a World Model Distinguish for Planning?** (Wei et al.) | Sept 2026, [arXiv:2609.33030](https://arxiv.org/abs/2609.33030) | Hierarchy of equivalence relations: **Mechanism (`~_M`), Response (`~_R`), Decision (`~_D`)** sufficiency | Theory + planning queries & action sets | Equivalence classes over physical worlds $\theta$ | Planning regret vs. query granularity; no repo indexed | **Strongest theoretical overlap.** Asks what distinctions matter for *actions/plans*, not calibrated multimodal sets after *component replacement* |
| **Calibrated for Which Policy?** (Mittal & Gupta) | 2026, [arXiv:2610.35877](https://arxiv.org/abs/2610.35877) | Weighted conformal prediction for fixed world models under *policy* shift | Franka robot / DINO features; policy shift | Valid marginal conformal prediction sets | Coverage (90% → 55% unweighted, restored weighted); Lean 4 proof | **Strongest uncertainty overlap.** Assumes $P(Y\mid X)=Q(Y\mid X)$ (fixed physics!). Under component replacement, **$P(Y\mid X)\neq Q(Y\mid X)$** even when pre-swap density ratio $w(X)=1$ |
| **Conformal Prediction Under Covariate Shift** (Tibshirani et al.) | 2019, [arXiv:1904.06019](https://arxiv.org/abs/1904.06019) | Weighted conformal prediction when $P_X \neq Q_X$ with known/estimated $dQ_X/dP_X$ | Unlabeled target covariates $X$ | Distribution-free marginal intervals | Synthetic + real regression | Foundational theory behind `2610.35877`; assumes fixed conditional law $P(Y\mid X)$ |
| **Conformal Prediction Beyond Exchangeability** (Barber et al.) | 2023, [arXiv:2202.13415](https://arxiv.org/abs/2202.13415) | Nonexchangeable conformal via weighted quantiles + nonsymmetric randomization | Drift / non-exchangeable streams | Coverage-gap bound under drift | Electricity & election data | Grounds why split conformal loses coverage when exchangeability fails post-swap |
| **Do Differentiable Simulators Give Better Policy Gradients?** (Suh et al.) | ICML 2022, [arXiv:2202.00817](https://arxiv.org/abs/2202.00817) | Bias-variance tradeoff of first-order vs. zeroth-order estimators under stiffness/contact | Rigid-body contact toy & control tasks | Estimator variance/bias analysis | PMLR 162 | Directly explains why `12` local FD/derivatives spike & stall at MuJoCo bumper contacts, motivating `13` (`mc_confU` + LHS-32 screening) |
| **Nonlinear cascaded block ID** (Shi & Sun) | *IEEE TBME* 1990, [PMID:2354839](https://pubmed.ncbi.nlm.nih.gov/2354839/) | Classical LNL (linear–nonlinear–linear) cascaded block identification | Multilevel I/O data | Point parameter recovery | Biomedical impedance | Grounds nonlinear cascade tests as classical sys-ID |
| **DivDis** (Lee, Yao, Finn) | ICLR 2023, [arXiv:2202.03418](https://arxiv.org/abs/2202.03418) | Diversify heads to agree on train data and disagree on *unlabeled OOD test inputs* | Unlabeled target inputs $X_{\text{test}}$; small target disambiguation set | Multi-head hypothesis bank | OOD robustness | Closest to **disagreement regularization**; requires *unlabeled OOD inputs* with fixed mechanism, whereas CF-Dis pushes apart *virtual internal module swaps* `do(A := A_new)` on the *same* input distribution |
| **D-BAT** (Pagliardini, Jaggi, Fleuret, Karimireddy) | ICLR 2023, [arXiv:2202.04414](https://arxiv.org/abs/2202.04414) | Diversity-by-disagreement training to overcome simplicity bias | Unlabeled OOD data | Diverse ensemble | Transfer benchmarks | Same key difference: covariate shift / OOD inputs vs. *internal component swap* |

## Control Theory, Identifiability & Fault Diagnosis Lineage (Verified via Search, 2027-01-01)

*These classical fields solve closely related problems when parametric equations or candidate model banks are known. Do NOT claim novelty for their ingredients.*

| Field / Paper | Core Idea | Overlap & Exact Difference vs. GhostSwap |
|---|---|---|
| **Profile Likelihood** — Raue et al. (2009), *Bioinformatics* 25(15):1923–1929 | Distinguishes structural vs. practical non-identifiability in partially observed ODEs via profile likelihoods | Grounds our gentle-vs-vigorous identifiability gap; focuses on parameter confidence intervals in known symbolic ODEs, not neural module swaps or union predictive sets |
| **Differential-Algebra Identifiability** — SIAN / `StructuralIdentifiability.jl` | Checks *a priori* global/local identifiability of symbolic ODEs | Requires exact known symbolic ODEs; does not learn candidate sets from noisy data or score post-swap predictive uncertainty |
| **Unfalsified Control** — Safonov & Tsao (1997), *IEEE TAC* | Maintains the set of candidate controllers/models not falsified by past I/O data | Direct ancestor of our pre-swap $\varepsilon$-filter; switches online to a stabilizing controller rather than propagating multimodal swap uncertainty |
| **Active Fault Diagnosis (AFD)** — Campbell & Nikoukhah (2004), *Auxiliary Signal Design* | Designs auxiliary test signals to discriminate among a predefined bank of nominal/faulty models | Direct ancestor of active model discrimination; assumes the candidate model bank is given up front, whereas GhostSwap discovers it from passive data |
| **Multiple-Model Adaptive Estimation (MMAE / IMM)** — Magill (1965); Blom & Bar-Shalom (1988) | Parallel bank of Kalman filters weighted by Bayesian likelihood | Classic Bayesian weighting over competing modes; assumes a predefined, distinguishable bank (non-identifiability stalls weight convergence) |
| **Set-Membership System ID** — Feasible Parameter Sets (FPS) | Bounded-error set of all models consistent with measurements | Bounded-error ancestor of $\Theta^\varepsilon$; does not diagnose neural $\varepsilon$-set bloat or central-vs-union coverage traps under component swaps |

## Exact Gap Hypothesis (Confirmed Against Full PDFs, 2027-01-01)

1. **`arXiv:2610.35877` (Mittal & Gupta, Sec. 9 Limitations, p. 11):** Explicitly states their guarantees *"require shared conditional dynamics ... **mechanism shift** ... require additional data or methods."* Replacing a hidden component breaks $P(Y \mid X) = Q(Y \mid X)$ even when pre-swap density ratio $w(X) = 1$.
2. **`arXiv:2609.33030` (Wei et al., Sec. 3.2, p. 3):** Defines equivalence relations $\Pi_M \preceq \Pi_R^{C,q} \preceq \Pi_D^{C,q}$ for *planning queries* $q$ and candidate actions $C$, using point predictors. Does **not** study component replacement, internal decomposition ambiguity, or multimodal predictive calibration.
3. **`arXiv:2610.01842` (Zhang et al., Sec. 3.1 & 5, pp. 4–9):** Checks directional sign consistency of *continuous action* shifts using human-declared signs (`L_dir`). Does **not** handle hidden component replacement, unknown ambiguity, or uncertainty sets.
4. **`arXiv:2606.16489` (BRICKS-WM, Prop. 4.6 & Sec. 6, pp. 6, 11):** Assumes clean two-slot Agent–Background separation with Unidirectional Latent Control and re-learns a new agent against a frozen background via an interface adapter. Highlights **interface protocol matching** as the key technical requirement for neural module reuse, but does **not** represent pre-swap non-identifiability or alternative decompositions.
5. **`arXiv:2202.03418` (DivDis, Sec. 2–3) & `arXiv:2202.04414` (D-BAT, Sec. 3):** Closest *method* ancestors! Both diversify hypotheses to agree on training data and disagree on **unlabeled OOD inputs $D_T / D_{\text{ood}}$** under a *fixed* labeling function. Our `CF-Dis` adapts the core idea to **virtual internal module swaps `do(A := A_new)`** on the *same* input distribution — no unlabeled target inputs needed. *(Must cite both directly and benchmark against them!)*
6. **Note on `arXiv:2607.12474` (Posner, Lei & Schölkopf):** Conceptual manifesto framing prediction vs. reusable mechanisms; cites `Vafa et al.` (planetary orbits failing Newtonian mechanics) and confirms CRL has not scaled past synthetic benchmarks.

## Related Leads Discovered Inside the PDFs (To Check Next)

- **Thorpe et al. (2026), `arXiv:2605.30542`** — *Physically viable world models: A case for query-conditioned embodied AI* (cited by `2609.33030`).
- **Semenova et al. (2019) / Fisher et al. (2019)** — Rashomon sets (cited by `2202.03418` DivDis!).
- **Vafa et al.** — planetary orbits world model failing Newtonian mechanics (cited by `2607.12474`).

## Classical Areas (Do Not Claim Novelty For)

- LTI scalar cascade commutativity / pole-swapping non-identifiability.
- Similarity transforms and non-unique state-space realizations.
- Bayesian system identification / Laplace / bootstrap posteriors over known parametric families.
- Active model discrimination / expected information gain (EIG).
- Set-valued prediction, partial identification, and CRPS / proper scoring rules.

## Date Caution

- **“Why World Models Need Causality”** (ICLR Blogposts 2027) carries a stated date of **April 30, 2027**, which is after 2027-01-01. Do not cite it as published evidence yet.
