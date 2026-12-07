# Report extension: evidence audit and fixed C1/C2 runs

## Scope and evidence status

- Historical suite: 44/44 compatible runs (51,840 steps).
- New extension: 24/24 complete runs (20,736 steps).
- C1: 20/20 runs; 17,280/17,280 steps.
- C2: 4/4 runs; 3,456/3,456 steps.
- Optional C3 was not run.
- These short local rollouts are not Kaggle scores or evidence for the full 30-day competition.
- Raw historical results remain separate from new extension attempts; incomplete/error attempts are excluded from means.

## Reference-controller comparison

- Strongest official C1 starter baseline by mean four-scenario loss rank: `fixed_setpoint`.
- Historical final method `joint_economizer` had lower loss than that reference in 4/4 matched Stage A scenarios.
- Mean per-scenario relative loss change: -82.985% across 4 matched scenarios (negative favors the final method).
- Worst matched scenario: `building_train_1/fairbanks_1` (relative change -70.2696436671481%).
- The comparison pairs historical Stage A runs with new C1 runs only after the recorded config, assets, seed, timestamps, policy, environment and evaluator-semantics audit.
- `all_off` is reported as a runnable reference, not as one of the four official starter baselines.

## Joint-economizer ablation

- `building_train_1/fairbanks_1`: joint_on loss 0.018524421; joint_off loss 0.018524421; off − on = 0 (0.0%).
- `building_train_1/phoenix_5`: joint_on loss 0.011489279; joint_off loss 0.011489279; off − on = 0 (0.0%).
- This paired toggle isolates only the `JointEconomizerPlant` mapper. The `FlowMixPlant` parent and other final-policy logic remain active.
- Activation/candidate/action-change counts are diagnostics of the two C2 scenarios only; zero activation does not prove general usefulness. Across the completed C2 cases, the joint mapper considered 1423 eligible AHU cases and 21345 candidate evaluations, selected 0 joint changes, and changed 0 encoded action dimensions; 1423 eligible cases fell back to the FlowMix plan.

## Reward components, actions, and interpretation

- Loss is `-mean(agent_reward)`; lower is better. Component loss is comfort + energy + carbon under the reward's actual weights.
- Historical transition results are post-hoc descriptions, not reconstructed research chronology or one-factor ablations.
- Temperatures are pre-action zone sensors compared with observed comfort-setpoint bands; they are not hidden true temperatures and do not infer occupancy-conditioned comfort.
- Stored HVAC commands are normalized controller actions, not measured pressure or airflow.
- AHU command transitions do not establish internal hysteresis/latch behavior.

## Runtime

- Descriptive four-scenario whole-run means: historical `joint_economizer` 253.81s vs `fixed_setpoint` C1 116.80s (difference +137.01s; 117.30%). This is not a statistical speed claim.
- C2 joint_on minus joint_off whole-run differences by scenario: +1.84s, +4.40s. The joint_on path includes measured counterfactual diagnostic overhead.
- Runtime values are measured per run and separated into environment creation, metadata, policy initialization/inference, `env.step`, diagnostics, and whole-run wall time.
- Joint-on timing includes passive instrumentation and parent-mapper counterfactual diagnostics; the separate columns identify this overhead.
- A fixed seed and one short rollout per cell do not support confidence intervals, significance claims, or a general speed claim.
- Secondary analysis uses steps 289-864 (576 steps) for every complete 864-step A/C1/C2 run; the primary comparison always retains the full 864 steps.

## Tables and figures
- [secondary_window_576.csv](./tables/secondary_window_576.csv)

- [all_runs.csv](./tables/all_runs.csv)
- [baseline_comparisons.csv](./tables/baseline_comparisons.csv)
- [baseline_ranking.csv](./tables/baseline_ranking.csv)
- [ablation_comparisons.csv](./tables/ablation_comparisons.csv)
- [runtime.csv](./tables/runtime.csv)
- [transition_evidence.csv](./transition_evidence.csv)
- [transition_comparisons.csv](./transition_comparisons.csv)
- [historical_diagnostics.csv](./historical_diagnostics.csv)
- [loss_by_scenario.png](./figures/loss_by_scenario.png)
- [loss_components.png](./figures/loss_components.png)
- [temperature_traces.png](./figures/temperature_traces.png)
- [action_traces.png](./figures/action_traces.png)
- [joint_mapper_diagnostics.png](./figures/joint_mapper_diagnostics.png)

Trace selection is fixed in code: the first two C1 scenarios, all requested historical methods, the paired final variants, and the strongest official baseline by mean rank across all four A scenarios. No trace is selected based on its visual appearance.


## Raw provenance

- [Historical raw attempts](../report_suite/runs/)
- [Extension raw attempts](./runs/)
- [Frozen extension plan](./plan_frozen.json)
- [Recorded extension environment](./environment.json)
- [Joint ablation no-step preflight](./joint_ablation_preflight_387af35e73ed.json)
