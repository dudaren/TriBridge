"""Design-based benchmarks of the insurance archive. Own session and first-round
contacts' sessions are randomized, so the benchmark for the direct effect and
for the spillover regresses take-up on these two assignments only, within
administrative village, with village-clustered errors. The regression that also
conditions on the contacts' purchases, which follow their sessions, and the
instrumented and disclosure regressions are kept for the peer channel.

A linear coefficient is put on the scale of the estimators by the mean clipped
shift of the focal households, the same shifts (dgp.shifted_exposures) that the
baselines and the sensitivity sets use. The unclipped products stay in the file.
Writes case_benchmarks_v2.json and leaves case_benchmarks.json as it was."""
import hashlib, json, os, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "cr")); os.chdir(ROOT)
import numpy as np
import pandas as pd
from case_cr import load_case_pre
from run_case_study import cluster_ols, cluster_2sls, demean_by
from tribridge.casestudy import DATA
from tribridge.dgp import DELTA_S, DELTA_P_SD, shifted_exposures
data, fr = load_case_pre(); f = fr["focal"]
vill = fr["village"][f]; y = fr["takeup"][f]; a = fr["intensive"][f]; s = fr["S"][f]; p = fr["P"][f]; z = fr["Zdefault"][f]
demo = fr["demo"][f]; d = lambda v: demean_by(v, vill)
dd = np.column_stack([d(demo[:, j]) for j in range(demo.shape[1])]); dP = DELTA_P_SD * p.std()
Ss, Ps = (t.numpy()[f].astype(float) for t in shifted_exposures(data))
cS = float(np.mean(Ss - s)); cP = float(np.mean(Ps - p))
pair = lambda scale, b, se: [float(scale * b), float(scale * se)]
out = {"n_focal": int(f.sum()), "focal_villages": int(len(np.unique(vill))), "focal_natural_villages": int(len(np.unique(fr["natural"][f]))),
       "graph_stats": data.graph_stats, "sd_P": float(p.std()), "shift_P": float(dP), "shift_S": DELTA_S,
       "mean_clipped_shift_S": cS, "mean_clipped_shift_P": cP,
       "share_S_at_max": float(np.mean(s >= 1.0)), "share_P_at_max": float(np.mean(p >= p.max())),
       "mean_contacts": float(fr["n_first"][f].mean())}
b, se = cluster_ols(d(y), np.column_stack([d(a), d(s)]), vill)
out["randomized"] = {"direct": pair(1, b[1], se[1]), "spillover_shift": pair(DELTA_S, b[2], se[2]), "spillover_clipped": pair(cS, b[2], se[2])}
b, se = cluster_ols(d(y), np.column_stack([d(a), d(s), d(p)]), vill)
out["with_purchases"] = {"direct": pair(1, b[1], se[1]), "spillover_shift": pair(DELTA_S, b[2], se[2]), "spillover_clipped": pair(cS, b[2], se[2]),
                         "peer_ols_shift": pair(dP, b[3], se[3]), "peer_ols_clipped": pair(cP, b[3], se[3])}
iv, ivse, F, g = cluster_2sls(d(y), d(p), d(z), np.column_stack([d(a), d(s), dd]), vill)
out["peer_iv_shift"] = pair(dP, iv, ivse); out["peer_iv_clipped"] = pair(cP, iv, ivse); out["first_stage_F"] = float(F)
info = 1.0 - fr["info_none"][f]
b, se = cluster_ols(d(y), np.column_stack([d(info), d(a), d(s), dd]), vill)
out["disclosure"] = pair(1, b[1], se[1])
sv = pd.read_stata(DATA / "0422survey.dta", convert_categoricals=False).dropna(subset=["id"]).drop_duplicates("id").reset_index(drop=True)
assert len(sv) == data.graph_stats["n"] and np.array_equal(sv["info_none"].to_numpy(float), fr["info_none"], equal_nan=True)
rate = sv["info_takeup_rate"].to_numpy(float)[f]; lst = sv["info_takeup_list"].to_numpy(float)[f]
assert np.array_equal(rate + lst, info)
b, se = cluster_ols(d(y), np.column_stack([d(rate), d(lst), d(a), d(s), dd]), vill)
out["disclosure_rate"] = pair(1, b[1], se[1]); out["disclosure_list"] = pair(1, b[2], se[2])
out["disclosure_counts"] = {"rate": int(rate.sum()), "list": int(lst.sum()), "none": int((1 - info).sum())}
b, se = cluster_ols(d(p), np.column_stack([d(s)]), vill); out["purchases_on_sessions"] = pair(1, b[1], se[1])
out["provenance"] = {"seed": None, "deterministic": True, "timestamp": time.strftime("%F %T"), "numpy": np.__version__, "pandas": pd.__version__,
                     "source_sha256": {q: hashlib.sha256((ROOT / q).read_bytes()).hexdigest() for q in ("cr/case_benchmarks.py", "cr/case_cr.py", "run_case_study.py", "tribridge/dgp.py")},
                     "data_sha256": hashlib.sha256((DATA / "0422survey.dta").read_bytes()).hexdigest()}
(ROOT / "outputs/cr_case_own/case_benchmarks_v2.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
