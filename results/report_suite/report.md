# Transfer policy report-suite results

- Planned workload: 44 runs / 51,840 steps.
- Complete valid runs: 44; missing, incomplete, failed, or invalid: 0.
- These are local simulator measurements, not Kaggle scores or evidence across the full competition.
- Stage A is a development-stage comparison, not a pure ablation. Stage B is an extended check with historical exposure, not a fully unseen validation set.
- Temperature traces are pre-action sensor readings and observed comfort setpoint sensors, not hidden true simulator temperatures.

## Method comparisons

Relative loss change is calculated within each scenario first, then averaged across paired completed scenarios. Negative is better.

| Stage | Method | Complete cases | Mean loss | Better / worse cases | Mean relative loss change | Mean rollout / inference / wall-time change | Worst paired case |
|---|---|---:|---:|---:|---:|---:|---|
| A | adaptive_mpc | 4/4 | 0.017627 | 0 / 4 | 78.109511% | -31.625967% / -8.422046% / -29.938814% | building_train_2/denver_8 (138.680067%) |
| A | dual_hysteresis | 4/4 | 0.010131 | 4 / 0 | -0.661191% | -33.072517% / -36.058229% / -33.999965% | building_train_1/fairbanks_1 (-0.362776%) |
| A | hourly_heatlearn | 4/4 | 0.010108 | 4 / 0 | -0.881654% | -32.890453% / -34.804654% / -33.272538% | building_train_1/fairbanks_1 (-0.625648%) |
| A | joint_economizer | 4/4 | 0.010031 | 4 / 0 | -1.417406% | -2.478823% / 81.437222% / 6.278102% | building_train_2/singapore_1 (-0.824852%) |
| A | pressure_v4 | 4/4 | 0.045197 | 0 / 4 | 400.404577% | -29.838165% / -88.924988% / -35.708607% | building_train_2/denver_8 (727.463768%) |
| A | rule_v2 | 4/4 | 0.067037 | 0 / 4 | 562.843374% | -32.590129% / -91.677830% / -38.383076% | building_train_2/denver_8 (975.490140%) |
| A | state_cooling | 4/4 | 0.010168 | 4 / 0 | -0.293017% | -33.641511% / -37.201120% / -34.406175% | building_train_1/fairbanks_1 (-0.003357%) |
| A | thermal_interval_tuned | 4/4 | 0.010192 | 0 / 0 | 0.000000% | 0.000000% / 0.000000% / 0.000000% | building_train_1/fairbanks_1 (0.000000%) |
| B | hourly_heatlearn | 4/4 | 0.003039 | 4 / 0 | -2.154804% | 9.051636% / 19.106316% / 11.569279% | building_train_7/fairbanks_7 (-1.288467%) |
| B | joint_economizer | 4/4 | 0.003011 | 4 / 0 | -3.920177% | 15.718868% / 142.432566% / 32.858450% | building_train_7/phoenix_3 (-1.542274%) |
| B | thermal_interval_tuned | 4/4 | 0.003092 | 0 / 0 | 0.000000% | 0.000000% / 0.000000% / 0.000000% | building_train_4/fairbanks_4 (0.000000%) |

## Loss components and runtime

- A: 32 completed runs; mean comfort_loss=0.005878; mean energy_loss=0.008294; mean carbon_loss=0.008389; mean policy inference=15.1s, rollout=129.1s, whole run=161.6s.
- B: 12 completed runs; mean comfort_loss=0.000149; mean energy_loss=0.001547; mean carbon_loss=0.001352; mean policy inference=95.6s, rollout=436.6s, whole run=559.8s.

Paired component deltas are candidate minus baseline per scenario, then averaged; negative means lower loss:

- A / adaptive_mpc: Δ comfort=+0.002070, Δ energy=+0.002865, Δ carbon=+0.002501.
- A / dual_hysteresis: Δ comfort=+0.000000, Δ energy=-0.000034, Δ carbon=-0.000026.
- A / hourly_heatlearn: Δ comfort=+0.000000, Δ energy=-0.000043, Δ carbon=-0.000040.
- A / joint_economizer: Δ comfort=+0.000027, Δ energy=-0.000079, Δ carbon=-0.000109.
- A / pressure_v4: Δ comfort=+0.020460, Δ energy=+0.008058, Δ carbon=+0.006488.
- A / rule_v2: Δ comfort=+0.022541, Δ energy=+0.017004, Δ carbon=+0.017301.
- A / state_cooling: Δ comfort=-0.000000, Δ energy=-0.000017, Δ carbon=-0.000006.
- B / hourly_heatlearn: Δ comfort=+0.000001, Δ energy=-0.000032, Δ carbon=-0.000021.
- B / joint_economizer: Δ comfort=+0.000002, Δ energy=-0.000051, Δ carbon=-0.000031.

## 576-step tail analysis (Stage A)

All Stage A methods are additionally summarized over the final 576 steps; the full 864-step result remains primary. Paired relative changes for this window are in `tables/stage_a_tail_576_comparisons.csv`.
- adaptive_mpc: mean relative change 70.851364% over 4 paired cases; improved 0, worse 4.
- dual_hysteresis: mean relative change -0.688140% over 4 paired cases; improved 4, worse 0.
- hourly_heatlearn: mean relative change -0.918622% over 4 paired cases; improved 4, worse 0.
- joint_economizer: mean relative change -1.410476% over 4 paired cases; improved 4, worse 0.
- pressure_v4: mean relative change 409.470711% over 4 paired cases; improved 0, worse 4.
- rule_v2: mean relative change 572.997443% over 4 paired cases; improved 0, worse 4.
- state_cooling: mean relative change -0.304804% over 4 paired cases; improved 4, worse 0.
- thermal_interval_tuned: mean relative change 0.000000% over 4 paired cases; improved 0, worse 0.

## Historical evidence

Only runs under this suite's frozen protocol and with complete, validated per-step reward and diagnostic rows are included. Historical results outside this suite are not merged.
