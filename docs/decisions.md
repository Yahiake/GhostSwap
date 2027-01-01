# Design Decisions and Open Questions

## Recorded decisions

- **Keep classical system ID as a control (`01`).** Scalar LTI pole-swapping is textbook control theory; it is used to verify non-oracle baselines, not claimed as a novel discovery.
- **Disjoint 4-way splits (`02`–`08`).** Training, validation/conformal calibration, pre-swap test, and post-swap test sets are kept strictly separate.
- **Evaluate multimodal uncertainty with union intervals and recall/precision.** Central `[5%, 95%]` intervals reward empty dead space between separated modes and masked reward hacking in `02`.
- **Report negative results verbatim.** Both unconstrained `CF-Dis` (`02`) and augmented-Lagrangian `CF-Dis` (`03`) are kept as controlled findings explaining epsilon-set bloat and disconnected valleys.
- **Disclose structural priors explicitly.** `05`–`07` use a Hammerstein-like monotonic-parsimonious stage prior; `08` assumes the coupled actuator-pendulum ODE family. Neither is described as prior-free.
- **Deduplicate converged hypotheses (`08`).** When multiple proposals optimize into the same basin, unique mode counts are reported separately from raw proposal counts.
- **Maintain clean, timeless filenames.** Experiment scripts, results, figures, and tests are named by topic and reading order rather than draft version numbers.

## Open questions

1. Can the structural prior in `05`–`08` be weakened further without reintroducing epsilon-set bloat?
2. How does `Swap-and-Polish` behave on non-serial graphs, feedback loops, and heterogeneous multi-body robotics simulators (e.g., MuJoCo)?
3. How should per-mode conformal radii be adapted to maintain exact 90% union coverage under nonlinear model mismatch?
4. How does active single-sensor placement generalize when candidate sensors differ in cost or noise level?
5. What additional benchmarks from classical fault diagnosis or control theory provide direct quantitative comparisons?
