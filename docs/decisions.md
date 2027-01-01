# Design Decisions and Open Questions

## Recorded decisions

- **Keep classical system ID as a control (`01`).** Scalar LTI pole-swapping is textbook control theory; it is used to verify non-oracle baselines, not claimed as a novel discovery.
- **Disjoint 4-way splits (`02`–`13`).** Training, validation/conformal calibration, pre-swap test, and post-swap test sets are kept strictly separate.
- **Evaluate multimodal uncertainty with union intervals and recall/precision.** Central `[5%, 95%]` intervals reward empty dead space between separated modes and masked reward hacking in `02`.
- **Report negative results verbatim.** Both unconstrained `CF-Dis` (`02`) and augmented-Lagrangian `CF-Dis` (`03`) are kept as controlled findings explaining epsilon-set bloat and disconnected valleys.
- **Disclose structural priors explicitly.** `05`–`07` use a Hammerstein-like monotonic-parsimonious stage prior; `08` assumes the coupled actuator-pendulum ODE family; `09` assumes the flexible-joint ODE structure with datasheet coupling `(k_s, d_s)`; `12`–`13` use the MuJoCo MJCF structure with bumper geometry. None is described as prior-free.
- **Deduplicate converged hypotheses (`08`, `09`, `12`, `13`).** When multiple proposals optimize into the same basin, unique mode counts are reported separately from raw proposal counts.
- **Measure nonlinear and contact-physics limits verbatim (`05`, `09`, `12`, `13`).** Saturation-scale aliasing below noise (`05`), the 6-parameter continuous gauge manifold (`09`), finite-difference sensitivity spikes at discontinuous contact (`12`), and nonsmooth contact-timing local minima (`12`) are all preserved and analyzed openly.
- **Maintain clean, timeless filenames.** Experiment scripts, results, figures, and tests are named by topic and reading order rather than draft version numbers.

## Open questions

1. Can the structural prior in `05`–`09` and `12`–`13` be weakened further without reintroducing epsilon-set bloat?
2. How does `Swap-and-Polish` generalize to higher-DOF manipulators, closed-loop feedback policies, and pixel observations?
3. How should conformal union calibration handle unconstrained neural modules (`05`) and nonsmooth contact transitions (`12`–`13`) simultaneously?
4. How does active single-sensor placement generalize when candidate sensors differ in cost or noise level?
5. What additional benchmarks from classical fault diagnosis or control theory provide direct quantitative comparisons?
