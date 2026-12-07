# Corrected T2 strengthening evidence

- Audited complete runs: 24
- Corrected ablation pairs: 20
- Preserved error attempts: 0
- T1, T3, T4a and T4b were not rerun.

## Interpretation
- This report only includes complete reward/action/mechanism artifacts.
- Action effects are computed from paired trajectory traces, not zero-filled monitor counters.
- Negative candidate-minus-reference loss delta means default is better.
- No claim is made unless a mechanism fixture and rollout show activation.

## Tables
- [all_runs.csv](./tables/all_runs.csv)
- [ablation_pairs.csv](./tables/ablation_pairs.csv)
- [ablation_summary.csv](./tables/ablation_summary.csv)
- [runtime.csv](./tables/runtime.csv)

## Measured ablation effects
Candidate = default/on; reference = off. Negative favors keeping the mechanism.
- hourly_off: -0.060947% mean paired loss change over 4 scenarios.
- latch_off: -0.593632% mean paired loss change over 4 scenarios.
- adaptive_preheat_off: +0.061360% mean paired loss change over 4 scenarios.
- cooling_adaptation_off: -0.551186% mean paired loss change over 4 scenarios.
- heating_adaptation_off: -0.153808% mean paired loss change over 4 scenarios.

## Measurement scope
- Identical action duplicates are normalized into derived files; raw attempts are preserved.
- Historical changed-target counters are not treated as verified per-zone target effects.
- Legacy eligibility counts describe any heat/cool latch, not activation of each individual mechanism.
- No default behavior or submission policy was changed in this follow-up.
