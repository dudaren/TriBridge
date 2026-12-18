"""Camera-ready insurance case study. One initialization per call.
  python cr/run_case_cr.py --proxies pre --init 0
"""
import argparse, hashlib, json, os, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "cr")); os.chdir(ROOT)
import torch
from tribridge.seed_utils import set_seed, get_device
import run_io
import estimator_cr as E
from case_cr import load_case_pre

ap = argparse.ArgumentParser()
ap.add_argument("--proxies", choices=["pre"], default="pre")
ap.add_argument("--init", type=int, required=True)
ap.add_argument("--messages", choices=["none"], default="none")
a = ap.parse_args()
outdir = ROOT / "outputs/cr_case_own"
outdir.mkdir(parents=True, exist_ok=True)
out = outdir / f"case_{a.proxies}_init{a.init}.json"
if run_io.complete(out):
    print("[skip]", out); raise SystemExit
device = get_device(); load0 = os.getloadavg(); set_seed(2027)
data, fr = load_case_pre()
gate = json.loads((ROOT / "outputs/gate_thresholds_twitch.json").read_text())
E.CONFIG.update({"init_offset": 100 * a.init, "skip_sets": True})
import own_only
E.MeanSage = own_only.OwnOnly
t0 = time.time()
runner = E.TriBridgeRunner(data, device, gate_thresholds=gate); res = runner.run()
res.update({"proxies": a.proxies, "messages": a.messages, "init": a.init, "gate": {k: gate[k] for k in ("local_strength", "moment", "set_eps_mult")},
            "graph_stats": data.graph_stats, "wall_s": time.time() - t0, "load_at_start": load0,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "source_sha256": {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in
                              ("tribridge/models.py", "tribridge/casestudy.py", "cr/estimator_cr.py", "cr/case_cr.py", "cr/own_only.py", "cr/run_io.py", "cr/run_case_cr.py")},
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
run_io.save(out, res, runner.arrays)
for k, ch in res["channels"].items():
    print(k, ch["status"], round(ch["gate"]["local_strength"], 3), round(ch["gate"]["moment"], 3), ch["estimate"])
