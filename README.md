# TriBridge

**Disentangling Direct Effects, Treatment Spillovers, and Lagged Behavioral Peer Effects under Latent Network Confounding**

Xiaojing Du, Wentao Gao, Chunlei Meng, Ke Sun, and Feiyu Yang · KDD 2027 · [Paper DOI](https://doi.org/10.1145/3862868.3871130)

[`estimate`](tribridge.py) fits a separate bridge for each effect using graph cross-fitting. It returns a point estimate for channels that pass the proxy strength checks and a sensitivity interval for each weak channel. Choose the gate thresholds for your setting before fitting.

## Quick start

In a fresh Python 3.10–3.12 environment, run

```bash
python -m pip install -r requirements.txt
python smoke_cpu.py
```

The [CPU example](smoke_cpu.py) uses a small synthetic graph and prints `PASS` when all three channels return finite outputs. Its short training schedule and illustrative thresholds are for testing only.

[MIT License](LICENSE)
