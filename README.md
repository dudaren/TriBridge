# TriBridge

**Disentangling Direct Effects, Treatment Spillovers, and Lagged Behavioral Peer Effects under Latent Network Confounding**

Xiaojing Du, Wentao Gao, Chunlei Meng, Ke Sun, and Feiyu Yang · KDD 2027 · [Paper DOI](https://doi.org/10.1145/3862868.3871130)

TriBridge estimates three effects of an intervention on a network. Each channel has its own proxy strength check. When one channel has weak proxies, the estimator returns a sensitivity set for that channel and can still report point estimates for the others.

## Check the reported results

From the repository root, run the following with Python 3.10 or later. This check uses only the standard library and the included summary files.

```bash
python check_results.py
```

The script checks seed coverage and error arithmetic, reproduces the 360 gate decisions and compares all 35 direct-effect RMSE values with Table 4 at the precision printed in the paper. It also checks the four Oracle-U stress summaries separately. In the reference regime, the score and plug-in RMSEs round to 0.119 and 0.045.

## Run a synthetic experiment

Training uses Linux and an NVIDIA GPU. The paper used Python 3.10, PyTorch 2.5.1 with CUDA 12.1, and an RTX 6000 Ada. Use a fresh environment for the pinned dependencies.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python cr/run_cr.py --method tribridge --regime reference --seed 1000 \
    --gate-file cr/gate_thresholds.json --outdir outputs/demo --skip-sets --no-npz
```

The example writes one JSON file to `outputs/demo/`. This run uses the synthetic network and requires no downloads beyond the dependencies.

## Data access

The synthetic experiments generate all inputs locally. For the other experiments, download the relevant files from the providers below. Paths are relative to the repository root.

- **LastFM Asia.** Extract `lastfm_asia.zip` from [Stanford SNAP](https://snap.stanford.edu/data/feather-lastfm-social.html). Place `lastfm_asia_edges.csv` and `lastfm_asia_features.json` in `data/lasftm_asia/`. The loader expects the directory spelling `lasftm_asia`.
- **Twitch ENGB.** Extract `twitch.zip` from [Stanford SNAP](https://snap.stanford.edu/data/twitch-social-networks.html). Place `musae_ENGB_edges.csv` and `musae_ENGB_features.json` in `data/twitch/ENGB/`.
- **Insurance case study.** Open the [Cai, de Janvry and Sadoulet replication archive](https://doi.org/10.7910/DVN/CXDJM0) on Harvard Dataverse (version 2.1). Select `0422survey.tab` and `0422allinforawnet.tab` and choose **Original File Format** to download the Stata files. Place `0422survey.dta` and `0422allinforawnet.dta` in `data/cai2015/dataverse_files (1)/Social_Networks_Insurance_Replication/Data/`, including the space before `(1)`. Dataverse asks for a short guestbook form before the download starts.

The graph loader in `tribridge/semisynthetic.py` uses only edges and node features. It handles preprocessing automatically. The insurance loader in `cr/case_cr.py` reconstructs the directed contact network from the two Stata files.

## Reproduce the experiments

After placing the three datasets as described above, run the following from the repository root.

```bash
bash reproduce.sh --dry-run   # Print the commands without running them.
bash reproduce.sh             # Run sequentially on one GPU.
```

The script uses the fixed calibration thresholds in `cr/gate_thresholds*.json`. It runs the main comparisons, stress tests, ablations, buffer experiments, insurance analyses, and timing benchmarks. It computes all baseline cells from scratch, including cells reused from earlier runs in the paper. Wall-clock times depend on hardware.

- `tribridge/` contains graph generators, data loaders, neural models and shared estimation routines.
- `cr/` contains the final estimators, baselines, sensitivity analysis, case study and table generation code. Use these entry points for the paper. The root module `run_case_study.py` supplies regression helpers.
- `results/` contains per-seed estimates and sensitivity summaries for the simulations, plus latent correlations. The repository excludes raw third-party data and household-level outputs.
- A full run writes records under `outputs/` and generates tables and figures under `cr_artifacts/`. The sequential runner checks for missing or corrupt checkpoints in the simulation and case-study fits. It stops if the saved gate files differ from the supplied thresholds. The analysis reuses cached sensitivity summaries. Start with a fresh output directory after changing code, inputs or settings.

## Notes on the code

- A seed indexes the simulated data. Network initializations are fixed per fold and are the same for every seed. gDIS is the exception and initializes from the seed.
- The sensitivity sets in the paper come from `cr/sets_cr.py`, which `cr/make_cr_artifacts.py` applies to the stored `.npz` files. For a weak channel, a run without `--skip-sets` also writes a `sensitivity_set` field into its JSON. That field follows an earlier tolerance rule, and no reported number uses it.
- The thresholds in `cr/gate_thresholds*.json` were calibrated once on development seeds 1 and 2 by the rule in Appendix B of the paper. The calibration script is not included.
- Section 8 uses the proxy definitions in `cr/case_cr.py` and the stricter specification in `cr/run_case_strict.py`. The case-study runner supports the paper's own-household encoders only.
- The [original release](https://github.com/dudaren/TriBridge/tree/3737cbb87664bd5c3b08f3dc4df34c1f2a95a708) preserves the source hashes for the original runners. This revision simplifies the case-study entry points, corrects comments about ridge regularization and Oracle-U, and adds checkpoint checks. The numerical estimator and baseline calculations are unchanged.

Use the original providers' terms for the datasets. The source code carries the [MIT license](LICENSE).
