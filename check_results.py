"""Recompute gate decisions and direct-effect RMSE from the released summaries."""
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_rows(filename, size):
    with (ROOT / "results" / filename).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != size:
        raise ValueError(f"{filename}: expected {size} rows, found {len(rows)}")
    for r in rows:
        error = float(r["estimate"]) - float(r["truth"])
        if not math.isclose(error, float(r["err"]), abs_tol=1e-12):
            raise ValueError(f"Inconsistent error for {r['method']}, seed {r['seed']}")
    return rows


def main():
    data = read_rows("main_long.csv", 2640)
    stress = read_rows("stress_long.csv", 880)
    gate = [r for r in data if r["method"] == "TriBridge"]
    correct = 0
    for r in gate:
        broken = r["channel"] == "peer" and r["regime"] in ("peer_weak", "peer_missing")
        expected = "WEAK_SET" if broken else "STRONG_POINT"
        correct += r["status"] == expected
    print(f"Correct gate decisions: {correct}/{len(gate)}")
    if correct != 360 or len(gate) != 360:
        raise ValueError("Unexpected number of correct gate decisions")

    methods = ["TriBridge", "TriBridge-PI", "Joint-PCI", "Separate-PCI",
               "Naive-GNN", "GITE-3E", "gDIS"]
    print("Direct-effect RMSE, synthetic design, ten seeds per regime")
    print(f"{'regime':25}", *(f"{m:>12}" for m in methods))
    for regime in ("reference", "spillover_peer_missing", "invalid_peer_proxy",
                   "mapping_weighted", "uncovered_shared"):
        scores = []
        for method in methods:
            rows = [r for r in data + stress if r["method"] == method
                    and r["dataset"] == "synthetic" and r["regime"] == regime
                    and r["channel"] == "direct"]
            if sorted(int(r["seed"]) for r in rows) != list(range(1000, 1010)):
                raise ValueError(f"Unexpected seeds for {method}, {regime}")
            scores.append(math.sqrt(statistics.mean(float(r["err"])**2 for r in rows)))
        print(f"{regime:25}", *(f"{v:12.3f}" for v in scores))


if __name__ == "__main__":
    main()
