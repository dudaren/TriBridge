"""Archive robustness: the same pipeline as run_case_cr.py with the proxy battery
limited to items that refer to earlier years (disaster occurrence, yield loss,
payouts received before) and without the rice income share in the context. The
rice area (2010) and the rice income share were elicited after the purchase
decision and differ across the randomized default arms, so they are left out here.

  python cr/run_case_strict.py --init 0
"""
import argparse, hashlib, json, os, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "cr")); os.chdir(ROOT)
import numpy as np
import torch
from tribridge.seed_utils import set_seed, get_device
import estimator_cr as E
import own_only
from case_cr import load_case_pre
ap = argparse.ArgumentParser(); ap.add_argument("--init", type=int, required=True); a = ap.parse_args()
outdir = ROOT / "outputs/cr_case_strict"; outdir.mkdir(parents=True, exist_ok=True)
out = outdir / f"case_strict_init{a.init}.json"
if out.exists(): print("[skip]", out); raise SystemExit
device = get_device(); load0 = os.getloadavg(); set_seed(2027)
data, fr = load_case_pre()
# Columns are zeroed, not dropped, because the encoders expect the same width for
# every block. Column 3 of the battery is log_area, column 2 of the context is rice_inc.
def zero(t, j): t = t.clone(); t[:, j] = 0.0; return t
data.W = {k: (v if k == "shared" else zero(v, 3)) for k, v in data.W.items()}
data.Z = {k: zero(v, 3) for k, v in data.Z.items()}
data.context = zero(data.context, 2)
gate = json.loads((ROOT / "outputs/gate_thresholds_twitch.json").read_text())
E.CONFIG.update({"init_offset": 100 * a.init, "skip_sets": True}); E.MeanSage = own_only.OwnOnly
t0 = time.time(); runner = E.TriBridgeRunner(data, device, gate_thresholds=gate); res = runner.run()
res.update({"init": a.init, "seed": 2027, "init_offset": 100 * a.init, "gate": {k: gate[k] for k in ("local_strength", "moment", "set_eps_mult")}, "proxy_shapes": {"W": {k: list(v.shape) for k, v in data.W.items()}, "Z": {k: list(v.shape) for k, v in data.Z.items()}, "context": list(data.context.shape)},
            "graph_stats": data.graph_stats, "wall_s": time.time() - t0, "load_at_start": load0, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "device": str(device),
            "source_sha256": {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in ("tribridge/models.py", "cr/estimator_cr.py", "cr/case_cr.py", "cr/own_only.py", "cr/run_case_strict.py")}, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
out.write_text(json.dumps(res, indent=1)); np.savez_compressed(out.with_suffix(".npz"), **runner.arrays)
for k, ch in res["channels"].items(): print(k, ch["status"], round(ch["gate"]["local_strength"], 3), round(ch["gate"]["moment"], 3), ch["estimate"], flush=True)
