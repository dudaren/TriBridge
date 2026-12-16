"""Collect every run the camera-ready uses into one long table.

TriBridge             outputs/cr_main (score and plug-in, ridge grid, covariances)
Naive-GNN, GITE-3E    outputs/cr_main (one-unit contrasts)
gDIS                  outputs/cr_main (direct channel only)
Joint-PCI             outputs/cr_main, and outputs/runs for the medium regime of
                      seeds that the frozen grid already holds
Separate-PCI          outputs/runs for frozen seeds, outputs/cr_main otherwise
Oracle-U              outputs/cr_oracle (no community dummies)
"""
import json, pathlib
import numpy as np
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
CH = ("direct", "spillover", "peer")
GRID = ("reference", "peer_medium", "peer_weak", "peer_missing")
DESIGNS = ("synthetic", "lastfm", "twitch")
import os
SEEDS = tuple(range(1000, 1000 + int(os.environ.get("CR_NSEEDS", "10"))))
KEY = {"tribridge": "TriBridge", "joint_pci": "Joint-PCI", "separate_pci": "Separate-PCI",
       "naive_gnn": "Naive-GNN", "attn_gnn": "GITE-3E", "gdis": "gDIS", "oracle": "Oracle-U"}
RIDGE = "0.01"


def path(ds, r, m, s, root="outputs/cr_main", tag=""):
    pre = "" if ds == "synthetic" else f"{ds}_"
    t = f"_{tag}" if tag else ""
    return ROOT / root / f"{pre}{r}_{m}{t}_seed{s}.json"


def tb_rows(d, label=("TriBridge", "TriBridge-PI"), ridge=RIDGE):
    cr = d["cr"][ridge]; out = []
    for i, k in enumerate(CH):
        t = d["truth"][k]; base = dict(dataset=d["dataset"], regime=d["regime"], seed=d["seed"], channel=k, truth=t,
                                       status=d["channels"][k]["status"])
        se = {n: float(np.sqrt(max(c[i][i], 0.0))) for n, c in cr["cov"].items()}
        G = d["cr"]["n_communities"]
        se["cluster"] *= float(np.sqrt(G / (G - 1)))          # few-cluster correction
        extra = {f"se_{n}": v for n, v in se.items()}
        extra["G"] = G
        extra.update(strength=d["channels"][k]["gate"]["local_strength"], moment=d["channels"][k]["gate"]["moment"],
                     strength_partial=d["channels"][k]["gate_extra"]["local_strength_partial"],
                     delta=d["channels"][k]["gate"]["delta"], dual=d["channels"][k]["gate"]["lam"],
                     train_frac=d["channels"][k]["train_frac"])
        out.append(dict(base, method=label[0], estimate=cr["score"][k], **extra))
        out.append(dict(base, method=label[1], estimate=cr["plugin"][k], **extra))
    return out


def load_cell(ds, r, m, s, root="outputs/cr_main"):
    if m == "oracle":
        root = "outputs/cr_oracle"          # Oracle-U without community dummies
    p = path(ds, r, m, s, root)
    if not p.exists() and m in ("separate_pci", "joint_pci"):
        p = path(ds, r, m, s, "outputs/runs")
    if not p.exists():
        return None
    return json.loads(p.read_text())


def collect(strict=True):
    rows, missing = [], []
    for ds in DESIGNS:
        for r in GRID:
            for s in SEEDS:
                for m in KEY:
                    d = load_cell(ds, r, m, s)
                    if d is None:
                        missing.append((ds, r, m, s)); continue
                    if m == "tribridge":
                        rows += tb_rows(d)
                    else:
                        for k, c in d["channels"].items():
                            rows.append(dict(dataset=ds, regime=r, seed=s, channel=k, truth=d["truth"][k], status=c["status"],
                                             method=KEY[m], estimate=c["estimate"]))
    df = pd.DataFrame(rows); df["err"] = df.estimate - df.truth
    if missing and strict:
        raise SystemExit(f"{len(missing)} cells missing, first: {missing[:5]}")
    return df, missing


if __name__ == "__main__":
    df, missing = collect(strict=False)
    print(len(df), "rows;", len(missing), "cells missing")
    out = ROOT / "outputs" / "cr_aggregate"; out.mkdir(exist_ok=True)
    df.to_csv(out / "main_long.csv", index=False)
