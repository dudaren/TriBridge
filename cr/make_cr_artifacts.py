"""Tables, figures and macros of the camera-ready, generated from the run files
through collect_cr.py. Nothing in the manuscript is typed by hand.

Writes cr_artifacts/{tables,figures}/ and copies them next to the LaTeX source
when --dest is given.
"""
import argparse, json, pathlib, shutil, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import collect_cr as C
import sets_cr as S
ROOT = C.ROOT
OUT = ROOT / "cr_artifacts"; (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
AGG = ROOT / "outputs" / "cr_aggregate"; AGG.mkdir(exist_ok=True)
METHODS = ["TriBridge", "TriBridge-PI", "Joint-PCI", "Separate-PCI", "Naive-GNN", "GITE-3E", "gDIS", "Oracle-U"]
NONORACLE = METHODS[:-1]
LAB = {"TriBridge": "TriBridge score", "TriBridge-PI": "TriBridge plug-in"}
DL = {"synthetic": "Synthetic", "lastfm": "LastFM Asia", "twitch": "Twitch ENGB"}
MP = {"synthetic": "Syn", "lastfm": "Lfm", "twitch": "Twi"}
RL = {"reference": "strong", "peer_medium": "medium", "peer_weak": "weak", "peer_missing": "missing"}
CK = {"direct": "Dir", "spillover": "Spi", "peer": "Pee"}
COL = {"TriBridge": "#0072B2", "TriBridge-PI": "#56B4E9", "Joint-PCI": "#D55E00", "Separate-PCI": "#009E73",
       "Naive-GNN": "#B8A014", "GITE-3E": "#CC79A7", "gDIS": "#7B5EA7", "Oracle-U": "#777777"}
MK = {"TriBridge": "o", "TriBridge-PI": "D", "Joint-PCI": "s", "Separate-PCI": "^", "Naive-GNN": "v", "GITE-3E": "P", "gDIS": "X", "Oracle-U": "."}
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "stixsans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "axes.linewidth": 0.6, "lines.linewidth": 1.2})
MAC = {}


def rmse(e): return float(np.sqrt(np.mean(np.square(e))))
def mn(s): return "$-$" + s[1:] if s.startswith("-") else s          # a real minus sign in text and tables
def f3(x):
    s = f"{x:.3f}"
    if float(s) == 0: s = "0.000"                                     # no negative zero
    return mn(s.replace("0.", ".", 1) if abs(float(s)) < 1 else s)
def sg(x): return ("$+$" if float(f"{x:.3f}") >= 0 else "$-$") + f3(abs(x))
def t3(x): return mn(f"{0.0 if float(f'{x:.3f}') == 0 else x:.3f}")                # text: leading zero
def sgt(x): return ("$+$" if float(f"{x:.3f}") >= 0 else "$-$") + f"{abs(x):.3f}"     # text: signed, leading zero
def cell(e): return f"{f3(np.mean(e))}$\\pm${f3(np.std(e, ddof=1))}"


def tab_main(df):
    lines = []
    for r, lab in (("reference", "Strong regime: all proxy blocks informative"), ("peer_missing", "Missing regime: the peer proxy block is noise")):
        lines.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        d = df[df.regime == r]
        best = {}
        for ds in C.DESIGNS:
            for k in C.CH:
                val = {}
                for m in NONORACLE:
                    if r == "peer_missing" and k == "peer" and m.startswith("TriBridge"):
                        continue
                    e = d[(d.dataset == ds) & (d.channel == k) & (d.method == m)].err.to_numpy()
                    if len(e): val[m] = rmse(e)
                order = sorted(val, key=val.get)
                best[(ds, k)] = (order[0], order[1])
        for m in METHODS:
            row = [LAB.get(m, m)]
            for ds in C.DESIGNS:
                for k in C.CH:
                    e = d[(d.dataset == ds) & (d.channel == k) & (d.method == m)].err.to_numpy()
                    if r == "peer_missing" and k == "peer" and m.startswith("TriBridge"):
                        row.append("set"); continue
                    if not len(e): row.append("--"); continue
                    assert len(e) == len(C.SEEDS), (ds, r, k, m, len(e))
                    t = cell(e)
                    if m == best[(ds, k)][0]: t = rf"\textbf{{{t}}}"
                    elif m == best[(ds, k)][1]: t = rf"\underline{{{t}}}"
                    row.append(t)
            lines.append(" & ".join(row) + r" \\")
        if r == "reference": lines.append(r"\midrule")
    head = r"""\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Synthetic} & \multicolumn{3}{c}{LastFM Asia} & \multicolumn{3}{c}{Twitch ENGB} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Method & Direct & Spillover & Peer & Direct & Spillover & Peer & Direct & Spillover & Peer \\
\midrule
"""
    (OUT / "tables/tab_main.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def fig_rmse(df):
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(7.0, 1.54))
    gs = GridSpec(1, 7, width_ratios=[1, 1, 1, 0.30, 1, 1, 1], left=0.050, right=0.986, bottom=0.122, top=0.750, wspace=0.10)
    groups = {"direct": (0, (0.012, 0.65), [0.02, 0.05, 0.1, 0.2, 0.5]), "spillover": (4, (0.004, 0.12), [0.005, 0.01, 0.02, 0.05, 0.1])}
    handles = None
    for k, (off, lim, ticks) in groups.items():
        first = None
        for j, ds in enumerate(C.DESIGNS):
            a = fig.add_subplot(gs[0, off + j], sharey=first); first = first or a
            for m in METHODS:
                y = []
                for r in C.GRID:
                    e = df[(df.dataset == ds) & (df.regime == r) & (df.channel == k) & (df.method == m)].err
                    y.append(rmse(e) if len(e) else np.nan)
                if np.all(np.isnan(y)): continue
                a.plot(range(4), y, color=COL[m], marker=MK[m], ms=3.4 if m.startswith("TriBridge") else 2.8, mec="none",
                       lw=1.6 if m.startswith("TriBridge") else 0.9, ls=":" if m == "Oracle-U" else "-", label=LAB.get(m, m),
                       zorder=3 if m.startswith("TriBridge") else 2)
            a.set_yscale("log"); a.set_ylim(*lim)
            a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".lstrip("0")))
            a.set_xlim(-0.25, 3.25); a.set_xticks(range(4)); a.set_xticklabels(["str.", "med.", "weak", "miss."], fontsize=6.5)
            a.set_title(f"{DL[ds].split()[0]}, {k}", pad=2.5); a.tick_params(length=2, pad=1.5)
            if j: a.tick_params(labelleft=False)
            else: a.set_ylabel("RMSE", labelpad=1)
            if handles is None: handles = a.get_legend_handles_labels()
    fig.legend(*handles, ncol=8, loc="upper center", frameon=False, handlelength=1.5, columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.5, 1.035))
    fig.savefig(OUT / "figures/fig_rmse.pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None}); plt.close(fig)


def fig_gate(df):
    tb = df[df.method == "TriBridge"]
    fig, ax = plt.subplots(1, 3, figsize=(3.33, 1.18), sharey=True)
    rng = np.random.default_rng(0)
    thr = {}
    for a, ds in zip(ax, C.DESIGNS):
        g = json.loads((ROOT / "outputs" / ("gate_thresholds.json" if ds == "synthetic" else f"gate_thresholds_{ds}.json")).read_text())
        thr[ds] = g["local_strength"]
        for k, c, m, dx in (("direct", "#0072B2", "o", -0.2), ("spillover", "#D55E00", "^", 0.0), ("peer", "#009E73", "s", 0.2)):
            for i, r in enumerate(C.GRID):
                y = tb[(tb.dataset == ds) & (tb.regime == r) & (tb.channel == k)].strength.to_numpy()
                a.plot(i + dx + rng.uniform(-0.05, 0.05, len(y)), y, m, color=c, ms=2.0, mec="none", alpha=0.75, label=k if i == 0 else None)
        a.axhline(thr[ds], color="k", lw=0.8, ls="--")
        a.set_yscale("log"); a.set_xticks(range(4)); a.set_xticklabels(["str.", "med.", "weak", "mis."], fontsize=6)
        a.set_title(DL[ds].split()[0], pad=2); a.tick_params(length=2, pad=1)
        a.set_yticks([0.1, 0.3, 1, 3]); a.set_yticklabels(["0.1", "0.3", "1", "3"]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_ylabel(r"strength $\widehat{s}_k$")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, ["direct", "spillover", "lagged peer"], ncol=3, loc="upper center", frameon=False, handletextpad=0.1, columnspacing=1.0, bbox_to_anchor=(0.53, 1.05))
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.125, top=0.755, wspace=0.10)
    fig.savefig(OUT / "figures/fig_gate.pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None}); plt.close(fig)
    for ds in C.DESIGNS:
        MAC[f"{MP[ds]}GateThr"] = f"{thr[ds]:.2f}"
    ok = tb.assign(broken=(tb.channel == "peer") & tb.regime.isin(["peer_weak", "peer_missing"]))
    dec = (ok.status == "WEAK_SET") == ok.broken
    MAC["GateDecisions"] = str(len(ok)); MAC["GateCorrect"] = str(int(dec.sum())); MAC["GateAllCorrect"] = "yes" if dec.all() else "no"
    MAC["StrongStrMin"] = f"{ok[~ok.broken].strength.min():.2f}"; MAC["StrongStrMax"] = f"{ok[~ok.broken].strength.max():.2f}"
    MAC["BrokenStrMin"] = f"{ok[ok.broken].strength.min():.2f}"; MAC["BrokenStrMax"] = f"{ok[ok.broken].strength.max():.2f}"
    pa = ok.assign(thrv=ok.dataset.map(thr)); same = ((pa.strength_partial >= pa.thrv) == (pa.strength >= pa.thrv))
    MAC["PartialSame"] = "yes" if same.all() else "no"; MAC["PartialChanged"] = str(int((~same).sum()))
    swap = all(((ok.strength >= t) == (~ok.broken)).all() for t in thr.values()); MAC["ThrSwapSame"] = "yes" if swap else "no"
    MAC["DeltaMax"] = f"{ok.delta.max():.0e}"
    MAC["DualStrongMed"] = f"{ok[~ok.broken].dual.median():.1f}"; MAC["DualBrokenMed"] = f"{ok[ok.broken].dual.median():.1f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dest", default=None); ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    df, missing = C.collect(strict=not a.partial)
    df.to_csv(AGG / "main_long.csv", index=False)
    tab_main(df); fig_rmse(df); fig_gate(df)
    import make_cr_more as X
    X.run(df, MAC, OUT)
    text = "".join(rf"\newcommand{{\cr{k}}}{{{v}}}" + "\n" for k, v in MAC.items())
    (OUT / "tables/cr_macros.tex").write_text(text)
    if a.dest:
        d = pathlib.Path(a.dest)
        for sub in ("tables", "figures"):
            (d / sub).mkdir(parents=True, exist_ok=True)
            for f in (OUT / sub).glob("*"): shutil.copy(f, d / sub / f.name)
    print(len(MAC), "macros")


if __name__ == "__main__":
    main()
