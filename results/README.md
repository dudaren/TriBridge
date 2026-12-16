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
