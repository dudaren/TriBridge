# Reference results

The CSVs summarize simulated outcomes. Each seed indexes an experiment.

| File | Contents |
| --- | --- |
| `main_long.csv` | Estimated effects, truth, errors and gate decisions by design, regime, seed, method and channel |
| `stress_long.csv` | The four synthetic stress tests in the same format |
| `sets_10.csv` | Lagged peer sensitivity intervals, widths and coverage at each radius |
| `joint_sets_10.csv` | Joint-PCI set widths and coverage by channel |
| `latent_corr.json` | Maximum absolute cross-block correlations and eligible sample sizes |

`TriBridge` denotes the score estimator and `TriBridge-PI` the plug-in estimator. The `err` field is the estimate minus the true effect. Empty fields mark quantities that do not apply to that method.

In the `mapping_weighted` stress test the analysis receives a wrong lagged-peer exposure, so only the direct and spillover rows are scored. The peer rows of that regime keep the truth of the original exposure, and their `err` is not an estimation error.

The Oracle-U rows in `stress_long.csv` use the same specification as the main comparison, without community dummies. They replace 120 rows from an earlier specification across 40 runs. Table 4 reports the seven other estimators. Its values are unchanged.

These files cover the main comparison, the stress tests, the gate decisions and the sensitivity sets. The ablation, buffer, ridge-grid, joint-coverage, timing and case-study numbers come from the full run described in the top-level README.
