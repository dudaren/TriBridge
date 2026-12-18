"""Run one camera-ready cell and write one JSON (and one NPZ with node-level
arrays). Seeds, hyperparameters, code hashes, device, load and runtime are
recorded. Completed cells are skipped. Interrupted cells are rerun.
"""
import argparse, hashlib, json, os, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "cr"))
os.chdir(ROOT)
import numpy as np
import torch
from tribridge.seed_utils import set_seed, get_device
import run_io
from data_cr import make, ALL_REGIMES, SCORED

SRC = ["tribridge/dgp.py", "tribridge/models.py", "tribridge/estimator.py", "tribridge/baselines.py",
       "tribridge/semisynthetic.py", "cr/estimator_cr.py", "cr/baselines_cr.py", "cr/data_cr.py", "cr/run_io.py", "cr/run_cr.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["tribridge", "joint_pci", "separate_pci", "naive_gnn", "attn_gnn", "oracle", "gdis"])
    ap.add_argument("--regime", required=True, choices=ALL_REGIMES)
    ap.add_argument("--dataset", default="synthetic", choices=["synthetic", "lastfm", "twitch"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--num-comm", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--buffer-radius", type=int, default=1)
    ap.add_argument("--ablate", default="none", choices=["none", "no_baseline", "no_buffer"])
    ap.add_argument("--skip-sets", action="store_true")
    ap.add_argument("--gate-file", default=None)
    ap.add_argument("--joint-eps", default="1.5")
    ap.add_argument("--joint-set-channels", default="direct,spillover,peer")
    ap.add_argument("--no-npz", action="store_true")
    a = ap.parse_args()
    outdir = ROOT / a.outdir; outdir.mkdir(parents=True, exist_ok=True)
    prefix = "" if a.dataset == "synthetic" else f"{a.dataset}_"
    tag = f"_{a.tag}" if a.tag else ""
    stem = f"{prefix}{a.regime}_{a.method}{tag}_seed{a.seed}"
    out = outdir / f"{stem}.json"
    # Separate-PCI provides point estimates only.
    need_npz = not a.no_npz and a.method != "separate_pci"
    if run_io.complete(out, need_npz=need_npz, args=vars(a)):
        print("[skip]", out); return
    device = get_device()
    load0 = os.getloadavg()
    set_seed(a.seed)
    data = make(a.seed, a.regime, n=a.n, dataset=a.dataset, num_comm=a.num_comm)
    arrays = {}
    torch.cuda.synchronize(); t0 = time.time()
    if a.method == "tribridge":
        import estimator_cr as E
        E.CONFIG.update({"num_folds": a.folds, "buffer_radius": a.buffer_radius, "ablate": a.ablate,
                         "skip_sets": a.skip_sets, "init_offset": 0})
        gf = pathlib.Path(a.gate_file) if a.gate_file else ROOT / "outputs" / (
            "gate_thresholds.json" if a.dataset == "synthetic" else f"gate_thresholds_{a.dataset}.json")
        gate = json.loads(gf.read_text())
        runner = E.TriBridgeRunner(data, device, gate_thresholds=gate)
        res = runner.run(); arrays = runner.arrays
    else:
        import baselines_cr as BL
        kw = {}
        if a.method == "joint_pci":
            kw = {"eps_list": tuple(float(x) for x in a.joint_eps.split(",")) if a.joint_eps else (),
                  "set_channels": tuple(x for x in a.joint_set_channels.split(",") if x)}
        res = BL.run(a.method, data, device, arrays, **kw)
    torch.cuda.synchronize(); wall = time.time() - t0
    scored = SCORED.get(a.regime)
    res.update({"regime": a.regime, "dataset": a.dataset, "seed": a.seed, "n": int(data.outcome.shape[0]),
                "truth": data.truth, "scored_channels": list(scored) if scored else ["direct", "spillover", "peer"],
                "shift_info": data.shift_info, "graph_stats": data.graph_stats,
                "args": vars(a), "wall_s": wall, "load_at_start": load0,
                "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "numpy": np.__version__,
                "source_sha256": {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in SRC},
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    run_io.save(out, res, arrays if need_npz else None)
    print("[done]", out, f"{wall:.1f}s")
    for k, ch in res["channels"].items():
        print(f"  {k:10s} est={ch['estimate']:+.4f} truth={data.truth[k]:+.4f} {ch.get('status')}")


if __name__ == "__main__":
    main()
