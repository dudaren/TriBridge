"""Point estimates of the baselines on the insurance archive (pre-exposure
proxies), five initializations each. The archive has no effect truth."""
import json, os, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "cr")); os.chdir(ROOT)
import numpy as np, torch
from tribridge.seed_utils import set_seed, get_device
from case_cr import load_case_pre
import baselines_cr as BL
dev = get_device(); data, fr = load_case_pre()
orig_seed = torch.manual_seed
out = ROOT / "outputs/cr_case_own/case_baselines.json"
import own_only, tribridge.baselines as TB
sage = BL.MeanSage
res = {}
for m in ("joint_pci", "separate_pci", "naive_gnn", "attn_gnn", "gdis"):
    # the proximal baselines use the same proxy views as TriBridge on the archive,
    # the graph baselines pass messages from named contacts to the household
    BL.MeanSage = TB.MeanSage = own_only.OwnOnly if m in ("joint_pci", "separate_pci") else sage
    for i in range(5):
        set_seed(2027 + i)
        torch.manual_seed = lambda s, o=100 * i: orig_seed(s + o)
        kw = {"eps_list": (), "set_channels": ()} if m == "joint_pci" else {}
        arrays = {}
        r = BL.run(m, data, dev, arrays, **kw)
        torch.manual_seed = orig_seed
        res.setdefault(m, []).append({k: c["estimate"] for k, c in r["channels"].items()})
        print(m, i, {k: round(100 * c["estimate"], 2) for k, c in r["channels"].items()}, flush=True)
out.write_text(json.dumps({"estimates": res, "timestamp": time.strftime("%F %T")}, indent=1))
