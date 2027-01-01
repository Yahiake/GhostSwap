# Research Charter

## Purpose

GhostSwap investigates whether learned dynamical models can represent valid uncertainty over observationally equivalent internal decompositions when a named component is replaced.

## Guiding principles

1. **Problem before architecture.** Isolate a concrete failure mode before designing a method.
2. **Verify prior work before claiming novelty.** Check both modern ML literature and classical control, system identification, fault diagnosis, and structural identifiability.
3. **Falsification over confirmation.** Preserve negative results, failed ablations, and strong baselines alongside positive results.
4. **Reproducibility.** Every reported number maps to a runnable script, fixed seeds, saved JSON output, and unit tests where applicable.
5. **Fair comparisons.** Match data splits, information access, and evaluation metrics across methods. Mark oracle references explicitly.
6. **Conservative claims.** Low-dimensional benchmarks expose failure modes and test mechanisms; they do not prove universal failure of large world models or deep ensembles.
7. **Understand before scaling.** Verify identifiability, equivalence sets, and calibration on systems with known ground truth before moving to high-dimensional environments.

## Scope

- Central question: given finite noisy pre-swap input-output data, how can a model recover the set of physically consistent post-swap futures under a named component replacement, score that multimodal uncertainty honestly, and select minimal internal measurements to resolve it?
- Non-goals: claiming novelty for LTI cascade commutativity, Rashomon sets, split conformal prediction, profile likelihood, or active fault diagnosis.
