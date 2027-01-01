# Research Charter

## 1. Our philosophy

We want to make a genuine contribution to AI, preferably one that improves how learning systems represent, reason about, or adapt to the world. We are not interested in producing another wrapper, demo, or architecture with a revolutionary name but no evidence.

Our standards:

1. **Problem before architecture.** Identify a real limitation first. Do not invent a neural architecture and only afterwards search for papers that might have done it.
2. **Novelty must be earned.** Search prior work before making novelty claims. Similar combinations of known components are not automatically novel.
3. **Falsification over confirmation.** Design experiments that could show the idea is wrong. Keep strong baselines and negative results.
4. **Reproducibility.** Every result needs code, configuration, seeds, dependencies, metrics and an exact run command.
5. **Separate evidence levels.** Label each statement as established literature, mathematical derivation, reproduced result, our experiment, hypothesis, or speculation.
6. **Fair comparisons.** Match data, information access, compute, parameter budgets and training opportunities where appropriate. Never compare an oracle with a learned method without saying so.
7. **Don't overclaim.** A toy example can expose a failure mode; it does not establish that modern AI generally fails.
8. **Understand before scaling.** Prefer small systems whose hidden state and ground truth are known before moving to high-dimensional benchmarks.

## 2. How the research direction evolved

- Initial curiosity: can the conventional perceptron be a richer computational unit?
- We explored internal branches, dendritic-style computation and modular neural systems.
- Literature review showed that structured/dendritic neurons, higher-order interactions, modular networks, independent mechanisms and structural plasticity already have substantial prior work.
- We then shifted toward world models and causal/mechanistic understanding.
- A central concern emerged: a predictor may fit observed input-output behaviour without uniquely identifying the hidden physical decomposition that generated it.
- This led to synthetic experiments involving actuator/environment dynamics, observational equivalence, hidden component order, and component replacement.
- The current project is **GhostSwap** (originally prototyped as *MechanismLab / MECH-EQ*).

We are not permanently committed to the current direction. If the literature shows it is already solved, we should pivot again rather than defend it emotionally.

## 3. Current working research question

> How should a learned world model represent and communicate uncertainty over distinct hidden mechanism decompositions that are observationally indistinguishable under training conditions but imply different outcomes after a component-level intervention or replacement?

A possible extension is to investigate whether active measurements or interventions can resolve that ambiguity efficiently.

This is a **research question**, not a novelty claim. Bayesian system identification, active model discrimination, causal representation learning, modular world models, and mechanism-consistency evaluation are close areas that must be examined carefully.

## 4. Possible contribution types

We should not assume the contribution must be a new neural architecture. Valid outcomes could be:

- A carefully designed, useful benchmark exposing a failure not isolated by existing evaluations.
- A formal identifiability result or impossibility characterization.
- A method for representing sets/distributions of observationally equivalent mechanisms and propagating them through interventions.
- A better diagnostic or evaluation protocol.
- A negative result showing that a proposed capability is impossible without particular information or assumptions.

A benchmark alone is worthwhile only if it adds a meaningful, validated test beyond existing ones.

## 5. What “fundamentally better AI” means to us

We are interested in systems that do more than minimize training loss. We care about whether they:

- learn reusable structure rather than just shortcuts tied to one environment;
- distinguish predictive success from understanding the mechanism relevant to a query;
- know when the evidence does not identify a unique explanation;
- preserve uncertainty when multiple explanations remain possible;
- seek additional information when it is useful and feasible;
- transfer correctly when a component, interface, or environment changes.

These are aspirations and evaluation goals, not claims that our current code achieves them.

## 6. Working style

The researcher (Yahia) has a Master's background in Networks and Telecommunications, is comfortable with engineering and C++, and has some Python/PyTorch, calculus, optimization and linear algebra background but may be rusty. Explain ideas incrementally, in plain language, without giant lectures. Do not require him to run every test if internal execution is possible, but always provide runnable code and honest outputs. Be direct and skeptical, not motivational for its own sake.
