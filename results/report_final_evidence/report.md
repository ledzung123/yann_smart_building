# Final evidence report

- Complete runs summarized: 14
- Only complete attempts with the exact reward-row count are included.
- This report is limited to the tier/stages already run.
- No Kaggle score or 30-day extrapolation is claimed.

## Tier 1 result

- All 14 planned Tier 1 runs are complete: 28,224 steps.
- ML theta-frozen pairing: Fairbanks loss 0.039001736 -> 0.041056092 (+5.267344%; comfort +0.002181617, energy -0.000039325, carbon -0.000087937).
- ML theta-frozen pairing: Singapore loss 0.004316622 -> 0.004373862 (+1.326023%; comfort +0.000020212, energy +0.000030236, carbon +0.000006792).
- Thus online theta is associated with lower loss in both S2 cases; the paired effect is small in Singapore and is not a generalization claim.
- The paired results do not prove that a lower prediction error alone caused the control gain.

## Baseline seven-day comparison

- Fairbanks strongest starter reference: PID loss 0.229304495.
- Singapore strongest starter reference: fixed_setpoint loss 0.022785122.
- Joint economizer default loss 0.039001736 Fairbanks and 0.004316622 Singapore.
- `all_off` remains a runnable reference, not an official starter baseline.

## Prediction replay

- On the Fairbanks common trace, persistence MAE 0.042218, frozen-prior MAE 0.571227, online-RLS MAE 0.180549.
- On Singapore, persistence MAE 0.024038, frozen-prior MAE 0.129421, online-RLS MAE 0.038220.
- These are replay metrics on controller-conditioned traces, not independent holdout generalization.
- Learning curve denominators and all raw traces remain in the table and run directories.

## Scope

- Tier 2 and Tier 3 were not run.
- The eight EARLY cache jobs are complete and reusable only after the recorded cache audit.
- Joint economizer C2 remains unchanged: no rerun was performed.

## Raw provenance
- [All runs](./tables/all_runs.csv)
- [Paired effects](./tables/paired_effects.csv)
- [Baseline ranking](./tables/baseline_ranking.csv)
- [Prediction common trace](./tables/prediction_common_trace.csv)
- [Learning curve](./tables/learning_curve.csv)
- [Frozen plan](./plan_frozen.json)
