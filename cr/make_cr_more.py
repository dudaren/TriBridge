"""Sets, inference, buffer, ablation, stress, sensitivity, case study, timing."""
import json, pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2, f as fdist, t as tdist
import collect_cr as C
import sets_cr as S
ROOT = C.ROOT
from make_cr_artifacts import (LAB, METHODS, NONORACLE, DL, MP, RL, CK, COL, MK, rmse, f3, sg, t3, sgt, mn, cell)
Z = 1.959963984540054
NAN = float("nan")


def pct(x): return f"{int(np.floor(100 * x + 0.5 + 1e-9))}"          # half up


# ---------------------------------------------------------------- sets
def sets_frame():
    cache = ROOT / f"outputs/cr_aggregate/sets_{len(C.SEEDS)}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for ds in C.DESIGNS:
        for r in ("peer_weak", "peer_missing"):
            for s in C.SEEDS:
                for m, joint in (("tribridge", False), ("joint_pci", True)):
                    d = json.loads(C.path(ds, r, m, s).read_text()); z = np.load(C.path(ds, r, m, s).with_suffix(".npz"))
                    t = d["truth"]["peer"]
                    for B in (5.0, 10.0, 25.0):
                        lo, hi, f = S.run_set(z, "peer", B=B, joint=joint)
                        gap = max(max(abs(x["gap_lo"]), abs(x["gap_hi"])) for x in f)
                        rows.append(dict(dataset=ds, regime=r, seed=s, method=C.KEY[m], B=B, lo=lo, hi=hi, width=hi - lo,
                                         covers=lo <= t <= hi, gap=gap, truth=t,
                                         zero_res=sum(x["rmin"] < 1e-7 for x in f)))
    df = pd.DataFrame(rows); df.to_csv(cache, index=False); return df


def tab_gate(df, MAC, OUT):
    sf = sets_frame(); s25 = sf[sf.B == 25.0]
    tb = df[df.method == "TriBridge"]
    lines = []
    for ds in C.DESIGNS:
        for j, (rs, lab) in enumerate(((("reference", "peer_medium"), "strong, medium"), (("peer_weak",), "weak"), (("peer_missing",), "missing"))):
            row = [DL[ds].split()[0] if j == 0 else "", lab]
            for k in C.CH:
                st = tb[(tb.dataset == ds) & tb.regime.isin(rs) & (tb.channel == k)].status
                row.append(f"{int((st == 'STRONG_POINT').sum())}/{len(st)}")
            if j:
                for m in ("TriBridge", "Joint-PCI"):
                    g = s25[(s25.dataset == ds) & (s25.regime == rs[0]) & (s25.method == m)]
                    row += [f"{int(g.covers.sum())}/{len(g)}", f"{g.width.mean():.2f}"]
            else:
                row += ["--"] * 4
            lines.append(" & ".join(row) + r" \\")
        if ds != C.DESIGNS[-1]: lines.append(r"\midrule")
    head = r"""\begin{tabular}{@{}llccccccc@{}}
\toprule
 & Peer & \multicolumn{3}{c}{Gated strong} & \multicolumn{2}{c}{TriBridge set} & \multicolumn{2}{c}{Joint set} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Design & proxies & Direct & Spill. & Peer & cover & width & cover & width \\
\midrule
"""
    (OUT / "tables/tab_gate.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    for m, n in (("TriBridge", "TB"), ("Joint-PCI", "JP")):
        for B, bn in ((5.0, "Five"), (10.0, "Ten"), (25.0, "TwentyFive")):
            g = sf[(sf.method == m) & (sf.B == B)]
            MAC[f"Set{n}Cov{bn}"] = pct(g.covers.mean()); MAC[f"Set{n}Width{bn}"] = f"{g.width.mean():.2f}"
    cache = ROOT / f"outputs/cr_aggregate/joint_sets_{len(C.SEEDS)}.csv"
    if not cache.exists():
        jr = []
        for ds in C.DESIGNS:
            for r in ("peer_weak", "peer_missing"):
                for s in C.SEEDS:
                    d = json.loads(C.path(ds, r, "joint_pci", s).read_text()); z = np.load(C.path(ds, r, "joint_pci", s).with_suffix(".npz"))
                    for k in C.CH:
                        lo, hi, _ = S.run_set(z, k, B=25.0, joint=True)
                        jr.append(dict(dataset=ds, regime=r, seed=s, channel=k, width=hi - lo, covers=lo <= d["truth"][k] <= hi))
        pd.DataFrame(jr).to_csv(cache, index=False)
    js = pd.read_csv(cache)
    for k in C.CH:
        MAC[f"JointSet{CK[k]}Width"] = f"{js[js.channel == k].width.mean():.2f}"; MAC[f"JointSet{CK[k]}Cov"] = pct(js[js.channel == k].covers.mean())
    MAC["SetGapMax"] = f"{sf.gap.max():.0e}"
    MAC["PeeTruthMean"] = f"{s25.truth.mean():.2f}"; MAC["SetHasZero"] = pct(((sf.lo <= 0) & (sf.hi >= 0)).mean())
    t = s25[s25.method == "TriBridge"]
    MAC["SetZeroResShare"] = pct(t.zero_res.sum() / (5 * len(t)))
    for ds in C.DESIGNS:
        g = t[t.dataset == ds]; MAC[f"{MP[ds]}SetWidth"] = f"{g.width.mean():.2f}"; MAC[f"{MP[ds]}SetCov"] = pct(g.covers.mean())


# ---------------------------------------------------------------- inference
def inference(df, MAC, OUT):
    rows = []; cov_rows = []
    for ds in C.DESIGNS:
        for r in C.GRID:
            for s in C.SEEDS:
                d = json.loads(C.path(ds, r, "tribridge", s).read_text()); cr = d["cr"][C.RIDGE]; cr_top = d["cr"]
                idx = [i for i, k in enumerate(C.CH) if d["channels"][k]["status"] == "STRONG_POINT"]
                es = np.array([cr["score"][k] - d["truth"][k] for k in C.CH]); ep = np.array([cr["plugin"][k] - d["truth"][k] for k in C.CH])
                for nm, V in (("hac", "hac2"), ("cl", "cluster")):
                    v = np.array(cr["cov"][V])[np.ix_(idx, idx)]
                    if nm == "cl": v = v * cr_top["n_communities"] / (cr_top["n_communities"] - 1)
                    w = np.linalg.eigvalsh(v)
                    for en, e in (("score", es[idx]), ("pi", ep[idx])):
                        q = float(e @ np.linalg.pinv(v) @ e); k_ = len(idx); G = cr_top["n_communities"]
                        crit = chi2.ppf(0.95, k_) if nm == "hac" else k_ * fdist.ppf(0.95, k_, G - 1)
                        rows.append(dict(dataset=ds, regime=r, seed=s, est=en, cov=nm, q=q, cover=q <= crit, dim=k_, psd=w.min() > 0))
    wald = pd.DataFrame(rows)
    tb = df[(df.method == "TriBridge") & (df.status == "STRONG_POINT")].copy()
    pi = df[(df.method == "TriBridge-PI") & (df.status == "STRONG_POINT")].copy()
    lines = []
    for ds in C.DESIGNS:
        for j, k in enumerate(C.CH):
            t, p = tb[(tb.dataset == ds) & (tb.channel == k)], pi[(pi.dataset == ds) & (pi.channel == k)]
            # pooled within-regime standard deviation of the errors
            def psd(x):
                ss = sum(float(((g - g.mean()) ** 2).sum()) for _, g in x.groupby("regime").err); dof = sum(len(g) - 1 for _, g in x.groupby("regime").err)
                return np.sqrt(ss / dof)
            sd, sdp = psd(t), psd(p)
            row = [DL[ds].split()[0] if j == 0 else "", {"direct": "direct", "spillover": "spillover", "peer": "peer"}[k],
                   *(f"{x:.2f}".removeprefix("0") for x in (t.se_hac2.mean() / sd, t.se_cluster.mean() / sd, t.se_cluster.mean() / sdp)),
                   pct((t.err.abs() <= Z * t.se_hac2).mean()), pct((t.err.abs() <= tdist.ppf(0.975, t.G - 1) * t.se_cluster).mean()), pct((p.err.abs() <= tdist.ppf(0.975, p.G - 1) * p.se_cluster).mean())]
            cov_rows.append([float((t.err.abs() <= Z * t.se_hac2).mean()), float((t.err.abs() <= tdist.ppf(0.975, t.G - 1) * t.se_cluster).mean()),
                             float((p.err.abs() <= tdist.ppf(0.975, p.G - 1) * p.se_cluster).mean())])
            lines.append(" & ".join(row) + r" \\")
            MAC[f"{MP[ds]}Cov{CK[k]}Hac"] = row[5]; MAC[f"{MP[ds]}Cov{CK[k]}Cl"] = row[6]; MAC[f"{MP[ds]}Cov{CK[k]}Pi"] = row[7]
            MAC[f"{MP[ds]}Ratio{CK[k]}Hac"] = row[2]; MAC[f"{MP[ds]}Ratio{CK[k]}Cl"] = row[3]
            MAC[f"{MP[ds]}Bias{CK[k]}Score"] = sgt(t.err.mean()); MAC[f"{MP[ds]}Bias{CK[k]}Pi"] = sgt(p.err.mean())
        g = wald[wald.dataset == ds]
        row = ["", "joint", "--", "--", "--"] + [pct(g[(g.est == e) & (g["cov"] == c)].cover.mean()) for e, c in (("score", "hac"), ("score", "cl"), ("pi", "cl"))]
        lines.append(" & ".join(row) + r" \\")
        MAC[f"{MP[ds]}WaldHac"], MAC[f"{MP[ds]}WaldCl"], MAC[f"{MP[ds]}WaldPi"] = row[5:]
        if ds != C.DESIGNS[-1]: lines.append(r"\midrule")
    head = r"""\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{3}{c}{SE / SD} & \multicolumn{3}{c}{Coverage (\%)} \\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
Design & Channel & score & score & plug-in & score & score & plug-in \\
 & & HAC & cluster & cluster & HAC & cluster & cluster \\
\midrule
"""
    (OUT / "tables/tab_inference.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    cl = [float("0" + MAC[f"{MP[ds]}Ratio{CK[k]}Cl"] if MAC[f"{MP[ds]}Ratio{CK[k]}Cl"].startswith(".") else MAC[f"{MP[ds]}Ratio{CK[k]}Cl"])
          for ds in C.DESIGNS for k in C.CH if (ds, k) != ("lastfm", "direct")]
    MAC["ClRatioMin"], MAC["ClRatioMax"] = f"{min(cl):.2f}", f"{max(cl):.2f}"
    assert len(cov_rows) == 9
    for j, n in enumerate(("Hac", "Cl", "Pi")):
        MAC[f"AvgCov{n}"] = pct(np.mean([c[j] for c in cov_rows]))
    MAC["WaldPsdAll"] = "yes" if wald.psd.all() else f"no{int((~wald.psd).sum())}"
    # cross-channel correlation ranges over runs
    mx = {"hac2": [], "cluster": []}
    for ds in C.DESIGNS:
        for r in C.GRID:
            for s in C.SEEDS:
                d = json.loads(C.path(ds, r, "tribridge", s).read_text()); idx = [i for i, k in enumerate(C.CH) if d["channels"][k]["status"] == "STRONG_POINT"]
                for V in mx:
                    v = np.array(d["cr"][C.RIDGE]["cov"][V])[np.ix_(idx, idx)]; c = v / np.sqrt(np.outer(np.diag(v), np.diag(v)))
                    mx[V].append(np.abs(c[np.triu_indices(len(idx), 1)]).max())
    for V, n in (("hac2", "Hac"), ("cluster", "Cl")):
        MAC[f"CorrMed{n}"] = f"{np.median(mx[V]):.2f}"; MAC[f"CorrMax{n}"] = f"{np.max(mx[V]):.2f}"
    def psd_of(x):
        return np.sqrt(sum(float(((g - g.mean()) ** 2).sum()) for _, g in x.groupby("regime").err) / sum(len(g) - 1 for _, g in x.groupby("regime").err))
    for bw, n in ((2, "Two"), (4, "Four"), (6, "Six")):
        MAC[f"RatioBw{n}"] = f"{np.mean([x[f'se_hac{bw}'].mean() / psd_of(x) for ds in C.DESIGNS for k in ('direct', 'spillover') for x in [tb[(tb.dataset == ds) & (tb.channel == k)]]]):.2f}"
    # in-sample counterpart of the score: contrast of the twice-iterated ridge bridge
    for ds in C.DESIGNS:
        by_r = []
        for r in C.GRID:
            e = []
            for s_ in C.SEEDS:
                p = C.path(ds, r, "tribridge", s_); d = json.loads(p.read_text()); z = np.load(p.with_suffix(".npz")); v = 0.0
                for f in range(5):
                    T, g_, a_ = z[f"sys_direct_{f}_T"], z[f"sys_direct_{f}_r"], z[f"sys_direct_{f}_a_ev"]
                    lam = float(C.RIDGE) * np.linalg.svd(T, compute_uv=False)[0] ** 2; M = T.T @ T + lam * np.eye(T.shape[1])
                    b1 = np.linalg.solve(M, T.T @ g_); v += z[f"sys_direct_{f}_meta"][3] * a_ @ np.linalg.solve(M, T.T @ g_ + lam * b1)
                e.append(v - d["truth"]["direct"])
            by_r.append(np.mean(e))
        MAC[f"{MP[ds]}IterBiasDir"] = sgt(float(np.mean(by_r)))


# ---------------------------------------------------------------- averages quoted in the text
def averages(df, MAC):
    for ds in C.DESIGNS:
        for k in ("direct", "spillover"):
            val = {m: float(np.mean([rmse(df[(df.dataset == ds) & (df.channel == k) & (df.method == m) & (df.regime == r)].err) for r in C.GRID]))
                   for m in METHODS if len(df[(df.dataset == ds) & (df.channel == k) & (df.method == m)])}
            for m, n in (("TriBridge", "TB"), ("TriBridge-PI", "PI"), ("Joint-PCI", "JP"), ("Separate-PCI", "SP"), ("Naive-GNN", "NV"), ("GITE-3E", "GT"), ("gDIS", "GD"), ("Oracle-U", "OR")):
                if m in val: MAC[f"{MP[ds]}Avg{CK[k]}{n}"] = f"{val[m]:.3f}"
            base = {m: v for m, v in val.items() if m in NONORACLE and not m.startswith("TriBridge")}
            b = min(base, key=base.get); MAC[f"{MP[ds]}Avg{CK[k]}Best"] = f"{base[b]:.3f}"; MAC[f"{MP[ds]}Avg{CK[k]}BestName"] = b
        for r, rn in (("reference", "Ref"), ("peer_weak", "Weak"), ("peer_missing", "Miss")):
            for m, n in (("TriBridge", "TB"), ("TriBridge-PI", "PI"), ("Joint-PCI", "JP"), ("Separate-PCI", "SP"), ("gDIS", "GD"), ("Naive-GNN", "NV"), ("GITE-3E", "GT")):
                e = df[(df.dataset == ds) & (df.channel == "direct") & (df.method == m) & (df.regime == r)].err
                if len(e): MAC[f"{MP[ds]}Dir{n}{rn}"] = f"{rmse(e):.3f}"; MAC[f"{MP[ds]}DirBias{n}{rn}"] = sgt(e.mean())
        for m, n in (("TriBridge", "TB"), ("TriBridge-PI", "PI"), ("Joint-PCI", "JP"), ("Separate-PCI", "SP"), ("Naive-GNN", "NV"), ("GITE-3E", "GT")):
            e = pd.concat([df[(df.dataset == ds) & (df.channel == "peer") & (df.method == m) & (df.regime == r)] for r in ("reference", "peer_medium")])
            MAC[f"{MP[ds]}Peer{n}"] = f"{np.mean([rmse(g.err) for _, g in e.groupby('regime')]):.3f}"
    # worst broken-to-strong RMSE ratio of both estimates on the two treatment channels
    ratios = []
    for ds in C.DESIGNS:
        for k in ("direct", "spillover"):
            for m in ("TriBridge", "TriBridge-PI"):
                v = {r: rmse(df[(df.dataset == ds) & (df.channel == k) & (df.method == m) & (df.regime == r)].err) for r in ("reference", "peer_weak", "peer_missing")}
                ratios += [v[r] / v["reference"] for r in ("peer_weak", "peer_missing")]
    MAC["FailRatioMax"] = f"{max(ratios):.1f}"


# ---------------------------------------------------------------- stress and ablation
def stress(MAC, OUT):
    rows = []
    for r in ("spillover_peer_missing", "uncovered_shared", "invalid_peer_proxy", "mapping_weighted"):
        for s in C.SEEDS:
            for m in C.KEY:
                p = ROOT / f"outputs/cr_stress/{r}_{m}_seed{s}.json"
                if not p.exists(): p = ROOT / f"outputs/rebuttal_C/{r}_{m}_seed{s}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing stress run for {r}, {m}, seed {s}")
                d = json.loads(p.read_text())
                if m == "tribridge": rows += C.tb_rows(d)
                else: rows += [dict(dataset="synthetic", regime=r, seed=s, channel=k, truth=d["truth"][k], status=c["status"], method=C.KEY[m], estimate=c["estimate"]) for k, c in d["channels"].items()]
    st = pd.DataFrame(rows); st["err"] = st.estimate - st.truth
    return st


def tab_stress(df, MAC, OUT):
    st = stress(MAC, OUT); st.to_csv(ROOT / "outputs/cr_aggregate/stress_long.csv", index=False)
    ref = df[(df.dataset == "synthetic") & (df.regime == "reference")]
    allf = pd.concat([ref, st])
    ms = NONORACLE
    names = {"reference": "strong regime", "spillover_peer_missing": "two blocks broken", "invalid_peer_proxy": r"$Z^P$ affects $Y$",
             "mapping_weighted": "wrong peer mapping", "uncovered_shared": "uncovered confounder"}
    sh = {"TriBridge": "score", "TriBridge-PI": "plug-in", "Joint-PCI": "Joint", "Separate-PCI": "Sep.", "Naive-GNN": "Naive", "GITE-3E": "GITE", "gDIS": "gDIS"}
    lines = []
    for k in ("direct",):
        for r, nm in names.items():
            val = {}
            for m in ms:
                if r == "spillover_peer_missing" and k == "spillover" and m.startswith("TriBridge"): continue
                e = allf[(allf.regime == r) & (allf.channel == k) & (allf.method == m)].err
                if len(e):
                    assert len(e) == len(C.SEEDS), (r, k, m, len(e)); val[m] = rmse(e)
            o = sorted(val, key=val.get); row = [nm]
            for m in ms:
                if m not in val: row.append("set" if m.startswith("TriBridge") else "--"); continue
                t = f3(val[m])
                row.append(rf"\textbf{{{t}}}" if m == o[0] else rf"\underline{{{t}}}" if m == o[1] else t)
            lines.append(" & ".join(row) + r" \\")
    head = (rf"\begin{{tabular}}{{@{{}}l{'c' * len(ms)}@{{}}}}" + "\n\\toprule\n & \\multicolumn{2}{c}{TriBridge} & & & & & \\\\\n\\cmidrule(lr){2-3}\nRegime & "
            + " & ".join(sh[m] for m in ms) + " \\\\\n\\midrule\n")
    (OUT / "tables/tab_stress.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    nm = {"spillover_peer_missing": "Two", "uncovered_shared": "Unc", "invalid_peer_proxy": "Inv", "mapping_weighted": "Map", "reference": "Ref"}
    for r, n in nm.items():
        t = allf[(allf.regime == r) & (allf.method == "TriBridge")]
        for k in C.CH:
            MAC[f"St{n}Strong{CK[k]}"] = f"{int((t[t.channel == k].status == 'STRONG_POINT').sum())}/{len(C.SEEDS)}"
        for m, mn in (("TriBridge", "TB"), ("TriBridge-PI", "PI"), ("Joint-PCI", "JP"), ("Separate-PCI", "SP")):
            for k in ("direct", "spillover"):
                e = allf[(allf.regime == r) & (allf.method == m) & (allf.channel == k)].err
                if len(e): MAC[f"St{n}{mn}{CK[k]}Bias"] = sgt(e.mean()); MAC[f"St{n}{mn}{CK[k]}Rmse"] = t3(rmse(e))
    sp = [rmse(allf[(allf.regime == r) & (allf.channel == "spillover") & (allf.method == "TriBridge-PI")].err) for r in names if r != "spillover_peer_missing"]
    MAC["StSpiPIMin"], MAC["StSpiPIMax"] = f"{min(sp):.3f}", f"{max(sp):.3f}"
    # sets of the two broken channels
    for k in ("spillover", "peer"):
        cov, wid = [], []
        for s in C.SEEDS:
            p = ROOT / f"outputs/cr_stress/spillover_peer_missing_tribridge_seed{s}.json"
            d = json.loads(p.read_text()); z = np.load(p.with_suffix(".npz")); lo, hi, _ = S.run_set(z, k)
            cov.append(lo <= d["truth"][k] <= hi); wid.append(hi - lo)
        MAC[f"StTwoSet{CK[k]}Cov"] = f"{int(sum(cov))}/{len(cov)}"; MAC[f"StTwoSet{CK[k]}Width"] = f"{np.mean(wid):.2f}"


def tab_ablation(df, MAC, OUT):
    rows = []
    root = ROOT / "outputs/cr_ablation"
    have = (root / "reference_tribridge_no_baseline_seed1000.json").exists()
    for s in C.SEEDS:
        for r in C.GRID:
            for tag, nm in (("no_baseline", "NoBase"), ("no_buffer", "NoBuf")):
                p = root / f"{r}_tribridge_{tag}_seed{s}.json"
                d = json.loads(p.read_text())
                for x in C.tb_rows(d): rows.append(dict(x, variant=nm))
    ab = pd.DataFrame(rows); ab["err"] = ab.estimate - ab.truth
    full = df[(df.dataset == "synthetic") & df.method.isin(["TriBridge", "TriBridge-PI"])].assign(variant="Full")
    ab = pd.concat([full, ab]); lines = []
    for v, nm in (("Full", "TriBridge"), ("NoBase", "without residualization"), ("NoBuf", "without buffer")):
        row = [nm]
        for k in ("direct", "spillover"):
            for m in ("TriBridge", "TriBridge-PI"):
                g = ab[(ab.variant == v) & (ab.channel == k) & (ab.method == m)]
                rb = np.mean([abs(x.err.mean()) for _, x in g.groupby("regime")]); rr = np.mean([rmse(x.err) for _, x in g.groupby("regime")])
                row += [f3(rb), f3(rr)]
                MAC[f"Abl{v}{CK[k]}{'TB' if m == 'TriBridge' else 'PI'}Bias"] = t3(rb); MAC[f"Abl{v}{CK[k]}{'TB' if m == 'TriBridge' else 'PI'}Rmse"] = t3(rr)
        lines.append(" & ".join(row) + r" \\")
    head = r"""\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Direct effect} & \multicolumn{4}{c}{Treatment spillover} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
 & \multicolumn{2}{c}{score} & \multicolumn{2}{c}{plug-in} & \multicolumn{2}{c}{score} & \multicolumn{2}{c}{plug-in} \\
Variant & bias & RMSE & bias & RMSE & bias & RMSE & bias & RMSE \\
\midrule
"""
    (OUT / "tables/tab_ablation.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    MAC["AblTrainFull"] = pct(ab[ab.variant == "Full"].train_frac.mean()); MAC["AblTrainNoBuf"] = pct(ab[ab.variant == "NoBuf"].train_frac.mean())


# ---------------------------------------------------------------- buffer pairs
def buffer(MAC):
    rows = []
    for p in sorted((ROOT / "outputs/cr_buffer").glob("*.json")):
        d = json.loads(p.read_text())
        for x in C.tb_rows(d): rows.append(dict(x, radius=d["args"]["buffer_radius"]))
    if not rows: return
    b = pd.DataFrame(rows); b["err"] = b.estimate - b.truth
    for rad, n in ((1, "One"), (2, "Two")):
        g = b[b.radius == rad]; MAC[f"BufTrain{n}"] = pct(g.train_frac.mean())
        for k in ("direct", "spillover"):
            for m, mn in (("TriBridge", "TB"), ("TriBridge-PI", "PI")):
                t = g[(g.channel == k) & (g.method == m)]
                MAC[f"Buf{n}{CK[k]}{mn}Bias"] = sgt(t.err.mean()); MAC[f"Buf{n}{CK[k]}{mn}Rmse"] = t3(rmse(t.err))
                MAC[f"Buf{n}{CK[k]}{mn}Cov"] = pct((t.err.abs() <= tdist.ppf(0.975, t.G - 1) * t.se_cluster).mean())
    MAC["BufPairs"] = str(len(b[(b.radius == 1) & (b.channel == "direct") & (b.method == "TriBridge")]))


# ---------------------------------------------------------------- sensitivity
def sensitivity(df, MAC, OUT):
    rid = ["0.001", "0.003", "0.01", "0.03", "0.1"]; rows = []
    for ds in C.DESIGNS:
        for r in C.GRID:
            for s in C.SEEDS:
                d = json.loads(C.path(ds, r, "tribridge", s).read_text())
                for c in rid:
                    for k in C.CH:
                        if d["channels"][k]["status"] != "STRONG_POINT": continue
                        for en in ("score", "plugin"):
                            rows.append(dict(dataset=ds, regime=r, seed=s, ridge=float(c), channel=k, est=en, err=d["cr"][c][en][k] - d["truth"][k]))
    q = pd.DataFrame(rows); sf = sets_frame()
    from matplotlib.lines import Line2D
    import matplotlib.ticker as mt
    fig, ax = plt.subplots(1, 2, figsize=(3.33, 1.42), gridspec_kw=dict(width_ratios=[1.0, 1.16]))
    # left: local-block strength of every run, pooled over the designs
    a = ax[0]; rng = np.random.default_rng(0); tbs = df[df.method == "TriBridge"]
    for k, c, m, dx in (("direct", "#0072B2", "o", -0.24), ("spillover", "#D55E00", "^", 0.0), ("peer", "#009E73", "s", 0.24)):
        for i, r in enumerate(C.GRID):
            y = tbs[(tbs.regime == r) & (tbs.channel == k)].strength.to_numpy()
            a.plot(i + dx + rng.uniform(-0.07, 0.07, len(y)), y, m, color=c, ms=1.7, mec="none", alpha=0.7)
    thr = [json.loads((ROOT / "outputs" / ("gate_thresholds.json" if ds == "synthetic" else f"gate_thresholds_{ds}.json")).read_text())["local_strength"] for ds in C.DESIGNS]
    a.axhspan(min(thr), max(thr), color="0.25", lw=0, alpha=0.9)
    a.set_yscale("log"); a.set_xticks(range(4)); a.set_xticklabels(["str.", "med.", "weak", "miss."], fontsize=6.5); a.set_xlim(-0.5, 3.5)
    a.yaxis.set_major_locator(mt.FixedLocator([0.1, 0.3, 1, 3])); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}".lstrip("0"))); a.yaxis.set_minor_formatter(mt.NullFormatter())
    a.set_ylabel(r"strength $\widehat{s}_k$", labelpad=1); a.tick_params(length=2, pad=1.5); a.set_xlabel("peer proxy block", labelpad=1)
    fig.legend([Line2D([], [], color=c, marker=m, ms=2.6, ls="none") for c, m in (("#0072B2", "o"), ("#D55E00", "^"), ("#009E73", "s"))], ["direct", "spillover", "lagged peer"], ncol=2, loc="upper left",
               frameon=False, fontsize=6.6, handlelength=0.8, columnspacing=0.6, handletextpad=0.2, labelspacing=0.25, borderpad=0.1, bbox_to_anchor=(0.095, 1.02))
    # right: direct RMSE along the ridge grid
    xs = sorted(q.ridge.unique()); a = ax[1]
    cols = {"synthetic": "#0072B2", "lastfm": "#D55E00", "twitch": "#7B5EA7"}
    for ds, c in cols.items():
        for en, ls, mk in (("score", "-", "o"), ("plugin", (0, (3, 1.5)), "D")):
            y = [np.mean([rmse(h.err) for _, h in q[(q.dataset == ds) & (q.channel == "direct") & (q.est == en) & (q.ridge == x)].groupby("regime")]) for x in xs]
            a.plot(xs, y, ls=ls, marker=mk, ms=2.2, color=c, lw=1.0)
            a.plot([0.01], [y[xs.index(0.01)]], marker="*", ms=5.5, color=c, mec="k", mew=0.4, ls="none", zorder=5)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.030, 0.55); a.set_xlabel("ridge multiplier $c$", labelpad=1); a.set_ylabel("direct RMSE", labelpad=1)
    a.yaxis.set_minor_locator(mt.NullLocator()); a.yaxis.set_major_locator(mt.FixedLocator([0.05, 0.1, 0.2, 0.5]))
    a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}".lstrip("0")))
    a.xaxis.set_minor_locator(mt.NullLocator()); a.xaxis.set_major_locator(mt.FixedLocator(xs)); a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}".lstrip("0")))
    a.tick_params(length=2, pad=1.5); a.tick_params(axis="x", labelsize=6.5)
    h = [Line2D([], [], color=c, lw=1.4) for c in cols.values()] + [Line2D([], [], color="0.3", lw=1.0, marker="o", ms=2.4), Line2D([], [], color="0.3", lw=1.0, ls=(0, (3, 1.5)), marker="D", ms=2.4)]
    fig.legend(h, ["Synthetic", "LastFM", "Twitch", "score", "plug-in"], ncol=3, loc="upper right", frameon=False, fontsize=6.6,
               handlelength=1.5, columnspacing=0.6, handletextpad=0.3, labelspacing=0.25, borderpad=0.1, bbox_to_anchor=(1.0, 1.02))
    fig.subplots_adjust(left=0.105, right=0.992, bottom=0.225, top=0.810, wspace=0.34)
    fig.savefig(OUT / "figures/fig_gate_ridge.pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None}); plt.close(fig)
    for k in C.CH:
        for en, n in (("score", "Score"), ("plugin", "Pi")):
            v = [np.mean([rmse(h.err) for _, h in q[(q.channel == k) & (q.est == en) & (q.ridge == x)].groupby(["dataset", "regime"])]) for x in xs]
            MAC[f"Rid{n}{CK[k]}Min"], MAC[f"Rid{n}{CK[k]}Max"] = f"{min(v):.3f}", f"{max(v):.3f}"
            MAC[f"Rid{n}{CK[k]}Best"] = f"{xs[int(np.argmin(v))]:g}"
    # signed direct bias along the ridge grid, A to E = 0.001 to 0.1
    for en, n in (("score", "Score"), ("plugin", "Pi")):
        for x, xn in zip(xs, "ABCDE"):
            g = q[(q.channel == "direct") & (q.est == en) & (q.ridge == x)]
            MAC[f"Rid{n}DirBias{xn}"] = sgt(g.groupby(["dataset", "regime"]).err.mean().mean())
            for ds in C.DESIGNS:
                MAC[f"{MP[ds]}Rid{n}DirBias{xn}"] = sgt(g[g.dataset == ds].groupby("regime").err.mean().mean())
    # which multiplier minimizes the plug-in's direct RMSE on each design
    for ds in C.DESIGNS:
        v = [np.mean([rmse(h.err) for _, h in q[(q.dataset == ds) & (q.channel == "direct") & (q.est == "plugin") & (q.ridge == x)].groupby("regime")]) for x in xs]
        MAC[f"{MP[ds]}RidPiDirBest"] = f"{xs[int(np.argmin(v))]:g}"
    for k in C.CH:
        for en, n in (("score", "Score"), ("plugin", "Pi")):
            for x, xn in ((0.003, "Low"), (0.01, "Def"), (0.03, "High")):
                g = q[(q.channel == k) & (q.est == en) & (q.ridge == x)]
                MAC[f"Rid{n}{CK[k]}{xn}"] = f"{np.mean([rmse(h.err) for _, h in g.groupby(['dataset', 'regime'])]):.3f}"


def matplotlib_null():
    import matplotlib.ticker as t
    return t.NullFormatter()


# ---------------------------------------------------------------- case study
def case(MAC, OUT):
    # regressions on the clipped scale of the estimators, see case_benchmarks.py
    b = json.loads((ROOT / "outputs/cr_case_own/case_benchmarks_v2.json").read_text())
    pp = lambda x, nd: mn(f"{100 * x:.{nd}f}")
    g = b["graph_stats"]
    MAC.update({"CsHH": f"{g['n']:,}", "CsFocal": f"{b['n_focal']:,}", "CsNat": str(g["natural_villages"]), "CsVill": str(g["villages"]), "CsFocalVill": str(b["focal_villages"]),
                "CsTies": f"{g['m_directed']:,}", "CsTakeup": pp(g["takeup_rate_focal"], 1),
                "CsDir": pp(b["randomized"]["direct"][0], 1), "CsDirSe": pp(b["randomized"]["direct"][1], 1),
                "CsSpi": pp(b["randomized"]["spillover_clipped"][0], 2), "CsSpiSe": pp(b["randomized"]["spillover_clipped"][1], 2),
                "CsSpiNom": pp(b["randomized"]["spillover_shift"][0], 1), "CsSpiNomSe": pp(b["randomized"]["spillover_shift"][1], 1),
                "CsMaxS": pp(b["share_S_at_max"], 0), "CsMaxP": pp(b["share_P_at_max"], 0),
                "CsDirCond": pp(b["with_purchases"]["direct"][0], 1), "CsDirCondSe": pp(b["with_purchases"]["direct"][1], 1),
                "CsSpiCond": pp(b["with_purchases"]["spillover_clipped"][0], 2), "CsSpiCondSe": pp(b["with_purchases"]["spillover_clipped"][1], 2),
                "CsOls": pp(b["with_purchases"]["peer_ols_clipped"][0], 2), "CsOlsSe": pp(b["with_purchases"]["peer_ols_clipped"][1], 2),
                "CsIv": pp(b["peer_iv_clipped"][0], 1), "CsIvSe": pp(b["peer_iv_clipped"][1], 1), "CsF": f"{b['first_stage_F']:.1f}",
                "CsInfo": pp(b["disclosure"][0], 1), "CsInfoSe": pp(b["disclosure"][1], 1),
                "CsInfoRate": pp(b["disclosure_rate"][0], 1), "CsInfoRateSe": pp(b["disclosure_rate"][1], 1),
                "CsInfoList": pp(b["disclosure_list"][0], 1), "CsInfoListSe": pp(b["disclosure_list"][1], 1)})
    st, rows = [], {k: [] for k in C.CH}
    for B in (5.0, 10.0, 25.0):
        for i in range(5):
            z = np.load(ROOT / f"outputs/cr_case_own/case_pre_init{i}.npz")
            for k in C.CH:
                lo, hi, _ = S.run_set(z, k, B=B); rows[k].append(dict(B=B, i=i, lo=lo, hi=hi))
    est = {k: [] for k in C.CH}; plug = {k: [] for k in C.CH}; partial = []
    for i in range(5):
        d = json.loads((ROOT / f"outputs/cr_case_own/case_pre_init{i}.json").read_text())
        for k in C.CH:
            st.append(d["channels"][k]["gate"]["local_strength"]); partial.append(d["channels"][k]["gate_extra"]["local_strength_partial"])
            assert d["channels"][k]["status"] == "WEAK_SET"
            est[k].append(d["cr"][C.RIDGE]["score"][k]); plug[k].append(d["cr"][C.RIDGE]["plugin"][k])
    MAC["CsStrMin"], MAC["CsStrMax"] = f"{min(st):.2f}", f"{max(st):.2f}"
    MAC["CsPartMax"] = f"{max(partial):.2f}"
    bench = {"direct": b["randomized"]["direct"][0], "spillover": b["randomized"]["spillover_clipped"][0]}
    for k_, v_ in (("direct", b["with_purchases"]["direct"][0]), ("spillover", b["with_purchases"]["spillover_clipped"][0]), ("peer", b["with_purchases"]["peer_ols_clipped"][0]), ("peer", b["peer_iv_clipped"][0])):
        f_ = pd.DataFrame(rows[k_]); cont_ = bool(((f_.lo <= v_) & (v_ <= f_.hi)).all()) and MAC.get(f"CsContainCond{CK[k_]}", "yes") == "yes"; MAC[f"CsContainCond{CK[k_]}"] = "yes" if cont_ else "no"
    lines, cont = [], []
    bl = json.loads((ROOT / "outputs/cr_case_own/case_baselines.json").read_text())["estimates"]
    nd = {"direct": 1, "spillover": 1, "peer": 1}
    for k in C.CH:
        f = pd.DataFrame(rows[k]); g25 = f[f.B == 25.0]
        MAC[f"CsSet{CK[k]}Lo"], MAC[f"CsSet{CK[k]}Hi"] = pp(g25.lo.mean(), nd[k]), pp(g25.hi.mean(), nd[k])
        MAC[f"CsSet{CK[k]}LoSd"], MAC[f"CsSet{CK[k]}HiSd"] = pp(g25.lo.std(), nd[k]), pp(g25.hi.std(), nd[k])
        g5 = f[f.B == 5.0]; MAC[f"CsSetFive{CK[k]}Lo"], MAC[f"CsSetFive{CK[k]}Hi"] = pp(g5.lo.mean(), nd[k]), pp(g5.hi.mean(), nd[k])
        if k in bench: cont.append(bool(((f.lo <= bench[k]) & (bench[k] <= f.hi)).all()))
        MAC[f"CsHeld{CK[k]}"] = f"{100 * np.mean(est[k]):.1f}"
    MAC["CsContainAll"] = "yes" if all(cont) else "no"
    MAC["CsContainZero"] = "yes" if all(((pd.DataFrame(rows[k]).lo <= 0) & (pd.DataFrame(rows[k]).hi >= 0)).all() for k in C.CH) else "no"
    pee = [np.mean([x["peer"] for x in v]) for v in bl.values() if "peer" in v[0]]
    MAC["CsPeeBlMin"], MAC["CsPeeBlMax"] = pp(min(pee), 2), pp(max(pee), 2)
    ref = {"direct": [b["randomized"]["direct"], b["with_purchases"]["direct"]], "spillover": [b["randomized"]["spillover_clipped"], b["with_purchases"]["spillover_clipped"]]}
    MAC["CsBlWithinOneSe"] = "yes" if max(abs(np.mean([x[k] for x in v]) - r[0]) / r[1] for v in bl.values() for k in ref if k in v[0] for r in ref[k]) < 1 else "no"
    # the same pipeline without the rice area and the rice income share
    sst, srows = [], {k: [] for k in C.CH}
    for i in range(5):
        q = ROOT / f"outputs/cr_case_strict/case_strict_init{i}"
        d = json.loads(q.with_suffix(".json").read_text()); z = np.load(q.with_suffix(".npz"))
        for k in C.CH:
            assert d["channels"][k]["status"] == "WEAK_SET"
            sst.append(d["channels"][k]["gate"]["local_strength"])
            for B in (5.0, 10.0, 25.0):
                lo, hi, _ = S.run_set(z, k, B=B); srows[k].append((B, i, lo, hi))
    MAC["CsStrictStrMin"], MAC["CsStrictStrMax"] = f"{min(sst):.2f}", f"{max(sst):.2f}"
    tgt = {"direct": [b["randomized"]["direct"][0], b["with_purchases"]["direct"][0], 0.0],
           "spillover": [b["randomized"]["spillover_clipped"][0], b["with_purchases"]["spillover_clipped"][0], 0.0],
           "peer": [b["with_purchases"]["peer_ols_clipped"][0], b["peer_iv_clipped"][0], 0.0]}
    MAC["CsStrictContain"] = "yes" if all(lo <= x <= hi for k in C.CH for _, _, lo, hi in srows[k] for x in tgt[k]) else "no"
    g = {k: [(lo, hi) for B, _, lo, hi in srows[k] if B == 25.0] for k in C.CH}
    for k in C.CH:
        MAC[f"CsStrict{CK[k]}Lo"], MAC[f"CsStrict{CK[k]}Hi"] = pp(np.mean([x[0] for x in g[k]]), 1), pp(np.mean([x[1] for x in g[k]]), 1)
    (ROOT / "outputs/cr_case_strict/summary.json").write_text(json.dumps({"strength_min": min(sst), "strength_max": max(sst), "sets": {k: srows[k] for k in C.CH}}, indent=1))
    def ms(v, nd): return f"{100 * np.mean(v):.{nd}f}$\\pm${100 * np.std(v, ddof=1):.{nd}f}"
    nm = {"joint_pci": "Joint-PCI", "separate_pci": "Separate-PCI", "naive_gnn": "Naive-GNN", "attn_gnn": "GITE-3E", "gdis": "gDIS"}
    lines.append("Sessions only & " + f"{MAC['CsDir']} ({MAC['CsDirSe']}) & {MAC['CsSpi']} ({MAC['CsSpiSe']}) & --" + r" \\")
    lines.append("Sessions and purchases & " + f"{MAC['CsDirCond']} ({MAC['CsDirCondSe']}) & {MAC['CsSpiCond']} ({MAC['CsSpiCondSe']}) & {MAC['CsOls']} ({MAC['CsOlsSe']})" + r" \\")
    lines.append(r"\midrule")
    for m in ("joint_pci", "separate_pci", "naive_gnn", "attn_gnn", "gdis"):
        row = [nm[m]] + [ms([x[k] for x in bl[m]], 1 if k == "direct" else 2) if k in bl[m][0] else "--" for k in C.CH]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    lines.append("TriBridge set & " + " & ".join(f"[{MAC[f'CsSet{CK[k]}Lo']}, {MAC[f'CsSet{CK[k]}Hi']}]" for k in C.CH) + r" \\")
    head = r"""\begin{tabular}{@{}lccc@{}}
\toprule
 & Direct & Spillover & Lagged peer \\
 & ($0\to1$) & ($+0.10$, clipped) & ($+0.25$ sd, clipped) \\
\midrule
"""
    (OUT / "tables/tab_case.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def timing(MAC):
    t = {}
    for p in sorted((ROOT / "outputs/cr_timing").glob("*.json")):
        d = json.loads(p.read_text()); t.setdefault(d["args"]["method"], []).append(d["wall_s"])
    for m, n in (("tribridge", "TB"), ("joint_pci", "JP"), ("separate_pci", "SP"), ("naive_gnn", "NV"), ("attn_gnn", "GT"), ("gdis", "GD"), ("oracle", "OR")):
        assert len(t[m]) == 5; MAC[f"Time{n}"] = f"{np.mean(t[m]):.0f}"; MAC[f"TimeSd{n}"] = f"{np.std(t[m], ddof=1):.1f}"


def joint_diag(MAC):
    """Row-space residual and minimum dual norm of the joint operator's peer
    contrast, and the same two quantities of TriBridge's peer operator."""
    dl = []; nm = {"reference": [], "peer_missing": []}; tb = {"reference": [], "peer_missing": []}
    for ds in C.DESIGNS:
        for s in C.SEEDS:
            for r in nm:
                d = json.loads(C.path(ds, r, "joint_pci", s).read_text())["joint_contrast_diagnostics"]
                dl += [x for k in C.CH for x in d[k]["delta"]]
                nm[r].append(float(np.median(d["peer"]["dual_norm"])))
                tb[r].append(json.loads(C.path(ds, r, "tribridge", s).read_text())["channels"]["peer"]["gate"]["lam"])
    MAC["JointDeltaMax"] = f"{max(dl):.0e}"
    for r, n in (("reference", "Ref"), ("peer_missing", "Miss")):
        MAC[f"JointDual{n}"] = f"{np.median(nm[r]):.1f}"; MAC[f"TbDual{n}"] = f"{np.median(tb[r]):.1f}"
    MAC["JointDualOverlap"] = "yes" if max(min(v) for v in nm.values()) < min(max(v) for v in nm.values()) else "no"
    MAC["TbDualOverlap"] = "yes" if max(min(v) for v in tb.values()) < min(max(v) for v in tb.values()) else "no"


def latent(MAC):
    """Largest cross-block latent correlation of the semi-synthetic designs (cr/latent_corr.py)."""
    c = json.loads((ROOT / "outputs/cr_aggregate/latent_corr.json").read_text())
    MAC["SemiCorrLfm"] = f"{c['lastfm']['max_abs_corr_between_blocks']:.2f}"
    MAC["SemiCorrTwi"] = f"{c['twitch']['max_abs_corr_between_blocks']:.2f}"
    MAC["SemiCorrSyn"] = f"{c['synthetic']['max_abs_corr_between_blocks']:.2f}"


def run(df, MAC, OUT):
    import os, traceback
    for f, a in ((latent, (MAC,)), (joint_diag, (MAC,)), (timing, (MAC,)), (averages, (df, MAC)), (tab_gate, (df, MAC, OUT)), (inference, (df, MAC, OUT)),
                 (sensitivity, (df, MAC, OUT)), (tab_stress, (df, MAC, OUT)), (tab_ablation, (df, MAC, OUT)), (buffer, (MAC,)), (case, (MAC, OUT))):
        try:
            f(*a)
        except Exception:
            if os.environ.get("CR_DRY"):
                print("DRY skip", f.__name__); traceback.print_exc(limit=1)
            else:
                raise
