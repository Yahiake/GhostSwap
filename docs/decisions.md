# Research Rules, Decisions and Open Questions

## Decisions already made

- Do not continue the structured-neuron idea merely because it is interesting. Dendritic/artificial structured neurons and higher-order neuron models have substantial prior work.
- Do not claim novelty for active causal discovery, modular causal world models, structural plasticity, uncertainty over hypotheses, or mechanism-consistency evaluation in general.
- Use small synthetic systems first because ground truth is available.
- Keep the exact LTI cascade as a didactic control, not as the claimed research contribution.
- The nonlinear cascade is a useful next test, but the current oracle classifier is not a learned model.
- Distinguish an actual model's learned uncertainty from an oracle candidate set supplied by the simulator.

## Questions still open

1. Can a learner infer a set of observationally equivalent mechanism decompositions from finite noisy data, without being handed the candidate parameter set?
2. Which types of component replacement make the previously equivalent explanations diverge?
3. Can a learned predictive distribution represent a genuinely multimodal set of plausible futures, rather than averaging them into an impossible trajectory?
4. Can uncertainty coverage be calibrated under distribution shift and component replacement?
5. Can an agent choose a measurement/intervention that efficiently reduces decision-relevant ambiguity?
6. Under what assumptions is the internal decomposition identifiable? Can we characterize impossible cases formally?
7. Does any of this add value beyond Bayesian state-space model averaging, likelihood-based model selection, robust MPC, active model discrimination or conformal prediction?
8. What realistic application justifies the benchmark (robotics, industrial control, infrastructure, scientific discovery)?

## Required benchmark discipline

- Define the system's state, observations, control commands, executed actions, component identities and replacement semantics precisely.
- Specify the initial-state carryover/reset rule after replacement.
- Separate exact equivalence from approximate equivalence under noise and finite samples.
- Separate structural uncertainty (which model/graph/component assignment) from parameter uncertainty and observation noise.
- Score predictive distributions with proper scoring rules, coverage and calibration, not just MSE.
- Evaluate multi-step and counterfactual predictions separately from one-step forecasts.
- Use identical information access for fair baselines. If one method gets telemetry or known candidate parameters, mark it as an oracle or privileged-information baseline.
- Use multiple seeds and confidence intervals. Report all failed runs and hyperparameter budgets.
- Include simple classical system-identification baselines before deep learning.

## Possible next practical sequence

1. Reproduce E001–E003 from the handoff package on a clean environment.
2. Add a noisy finite-data estimator for the unordered pole set and its uncertainty.
3. Replace oracle candidate enumeration with a learned or likelihood-based candidate-set construction procedure.
4. Add a nonlinear system whose components interact (not only a scalar cascade of static nonlinearities).
5. Compare Bayesian model sets, likelihood/model selection, deep ensembles, conformal prediction and system-ID methods.
6. Search the literature again before naming a method or claiming a gap.
7. Only after a demonstrated failure, design a new learning method.
