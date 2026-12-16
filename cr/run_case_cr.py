"""Camera-ready insurance case study. One initialization per call.
  python cr/run_case_cr.py --proxies pre --init 0 [--observable]
"""
import argparse, hashlib, inspect, json, os, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "cr")); os.chdir(ROOT)
import numpy as np
import torch
from tribridge.seed_utils import set_seed, get_device
import estimator_cr as E
import observable as O
from case_cr import load_case_pre
from tribridge.casestudy import load_case_study

ap = argparse.ArgumentParser()
ap.add_argument("--proxies", choices=["pre", "orig"], required=True)
ap.add_argument("--init", type=int, required=True)
ap.add_argument("--observable", action="store_true")
ap.add_argument("--messages", choices=["none", "contacts"], default="none",
                help="none: proxy encoders see a household's own W and Z rows only, so that the own items (W) and the contact items (Z) never mix")
a = ap.parse_args()
outdir = ROOT / "outputs" / {"none": "cr_case_own", "contacts": "cr_case_contacts"}[a.messages]; outdir.mkdir(parents=True, exist_ok=True)
out = outdir / f"case_{a.proxies}_init{a.init}.json"
if out.exists():
    print("[skip]", out); raise SystemExit
device = get_device(); load0 = os.getloadavg(); set_seed(2027)
data, fr = load_case_pre() if a.proxies == "pre" else load_case_study()
gate = json.loads((ROOT / "outputs/gate_thresholds_twitch.json").read_text())
E.CONFIG.update({"init_offset": 100 * a.init, "skip_sets": True})
if a.messages == "none":
    import own_only
    E.MeanSage = own_only.OwnOnly
extra = {}
if a.observable:
    base = E.sensitivity_set
    def wrapped(Phi_W, y_res, a_vec, T_hat, Phi_Zw, eps_mult=1.5, B_cap=25.0, return_diagnostics=False):
        L = inspect.currentframe().f_back.f_locals
        piece, self, k = L["fold_piece"], L["self"], L["k"]
        d = self.data; eligible = d.eligible.numpy(); folds = E.community_folds(d.community.numpy(), num_folds=5)
        ev = (folds == piece["fold"]) & eligible
        buf = E.buffer_mask(d.edge_index.numpy(), ev, len(eligible), radius=1)
        comm = d.community.numpy()[~buf & eligible]
        b = O.block_bound(Phi_W, y_res, Phi_Zw, comm)
        lo, hi = O.sensitivity_set_eps(Phi_W, y_res, a_vec, T_hat, Phi_Zw, eps_mult=b["epsilon"], B_cap=B_cap)
        extra.setdefault(k, []).append({"weight": piece["weight"], "lower": lo, "upper": hi, **b})
        return base(Phi_W, y_res, a_vec, T_hat, Phi_Zw, eps_mult=eps_mult, B_cap=B_cap, return_diagnostics=return_diagnostics)
    E.sensitivity_set = wrapped
t0 = time.time()
runner = E.TriBridgeRunner(data, device, gate_thresholds=gate); res = runner.run()
for k, pieces in extra.items():
    res["channels"][k]["observable_set"] = [float(sum(p["weight"] * p["lower"] for p in pieces)), float(sum(p["weight"] * p["upper"] for p in pieces))]
    res["channels"][k]["observable_folds"] = pieces
res.update({"proxies": a.proxies, "messages": a.messages, "init": a.init, "gate": {k: gate[k] for k in ("local_strength", "moment", "set_eps_mult")},
            "graph_stats": data.graph_stats, "wall_s": time.time() - t0, "load_at_start": load0,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "source_sha256": {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in
                              ("tribridge/models.py", "tribridge/casestudy.py", "cr/estimator_cr.py", "cr/case_cr.py", "cr/observable.py", "cr/own_only.py", "cr/run_case_cr.py")},
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
out.write_text(json.dumps(res, indent=1))
np.savez_compressed(out.with_suffix(".npz"), **runner.arrays)
for k, ch in res["channels"].items():
    print(k, ch["status"], round(ch["gate"]["local_strength"], 3), round(ch["gate"]["moment"], 3), ch["estimate"], ch.get("sensitivity_set"), ch.get("observable_set"))
