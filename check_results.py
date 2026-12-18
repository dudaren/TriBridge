"""Verify released simulation summaries against the paper using Python's standard library."""
import csv
import json
import math
import statistics
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE_FILES = {"synthetic": "gate_thresholds.json", "lastfm": "gate_thresholds_lastfm.json",
              "twitch": "gate_thresholds_twitch.json"}
MAIN = ("reference", "peer_medium", "peer_weak", "peer_missing")
SEEDS = range(1000, 1010)
CHANNELS = ("direct", "spillover", "peer")
METHODS = ("TriBridge", "TriBridge-PI", "Joint-PCI", "Separate-PCI",
           "Naive-GNN", "GITE-3E", "gDIS")

# Direct-effect RMSE as printed in Table 4, in METHODS order.
TABLE_4 = {
    "reference":              (.119, .045, .249, .120, .354, .348, .282),
    "spillover_peer_missing": (.153, .052, .180, .069, .395, .396, .321),
    "invalid_peer_proxy":     (.144, .057, .253, .119, .369, .354, .294),
    "mapping_weighted":       (.103, .054, .246, .115, .348, .346, .282),
    "uncovered_shared":       (.358, .287, .110, .215, .584, .583, .115),
}
# Independent of Table 4. Reference values from the 40 corrected Oracle-U runs.
ORACLE = {"spillover_peer_missing": .039, "invalid_peer_proxy": .058,
          "mapping_weighted": .060, "uncovered_shared": .267}


def read_rows(filename, designs, regimes):
    pending = {(d, r, s, m, c) for d, r, s, m, c in
               product(designs, regimes, SEEDS, METHODS + ("Oracle-U",), CHANNELS)
               if m != "gDIS" or c == "direct"}
    records = {}
    with (ROOT / "results" / filename).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["regime"], int(row["seed"]), row["method"], row["channel"])
            if key not in pending:
                raise ValueError(f"{filename} has a duplicate or unexpected row {key}")
            pending.remove(key)
            # The wrong-mapping peer rows retain the original contrast for diagnostics.
            # Check subtraction only. They never enter a performance metric.
            diff = float(row["estimate"]) - float(row["truth"])
            if not math.isfinite(diff) or not math.isclose(diff, float(row["err"]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Inconsistent difference for {key}")
            records[key] = row
    if pending:
        raise ValueError(f"{filename} is missing {len(pending)} rows, including {min(pending)}")
    return records


def main():
    data = read_rows("main_long.csv", GATE_FILES, MAIN)
    data.update(read_rows("stress_long.csv", ["synthetic"], ORACLE))
    gates = {d: json.loads((ROOT / "cr" / f).read_text(encoding="utf-8"))
             for d, f in GATE_FILES.items()}
    checked = 0
    for d, r, s, c in product(GATE_FILES, MAIN, SEEDS, CHANNELS):
        row = data[d, r, s, "TriBridge", c]
        t = gates[d].get(c, gates[d])
        strength, moment, dual = (float(row[k]) for k in ("strength", "moment", "dual"))
        if not all(map(math.isfinite, (strength, moment, dual))):
            raise ValueError(f"Nonfinite gate diagnostic for {d}, {r}, seed {s}, {c}")
        strong = (strength >= t["local_strength"] and moment <= t["moment"]
                  and dual <= t.get("lam", 1e9))
        broken = c == "peer" and r in ("peer_weak", "peer_missing")
        if strong == broken or row["status"] != ("STRONG_POINT" if strong else "WEAK_SET"):
            raise ValueError(f"Gate discrepancy for {d}, {r}, seed {s}, {c}")
        checked += 1
    print(f"Correct gate decisions: {checked}/360")

    def check_rmse(regime, method, expected):
        errors = [float(data["synthetic", regime, s, method, "direct"]["err"]) for s in SEEDS]
        value = math.sqrt(statistics.mean(e * e for e in errors))
        if round(value, 3) != expected:
            raise ValueError(f"Unexpected RMSE for {regime}, {method}: {value:.3f} vs {expected:.3f}")
        return value

    print("Table 4. Direct-effect RMSE, synthetic design, ten seeds per regime")
    print(f"{'regime':25}", *(f"{m:>12}" for m in METHODS))
    for regime, expected in TABLE_4.items():
        scores = [check_rmse(regime, m, expected[i]) for i, m in enumerate(METHODS)]
        print(f"{regime:25}", *(f"{v:12.3f}" for v in scores))
    for regime, expected in ORACLE.items():
        check_rmse(regime, "Oracle-U", expected)
    print("Verified 35 Table 4 values and 4 additional Oracle-U stress RMSEs.")


if __name__ == "__main__":
    main()
