"""Quick CPU check on a synthetic ring with no external data."""

import math

import torch

from tribridge import NetworkCausalData, estimate


def main():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7)
    nodes = torch.arange(32)
    edges = torch.stack([nodes, nodes.roll(1)])
    context = torch.randn(32, 2, generator=rng)
    treatment = torch.randint(2, (32,), generator=rng).float()

    def neighbors(x):
        return (x.roll(1) + x.roll(-1)) / 2

    def proxies():
        return {k: torch.randn(32, 4, generator=rng) for k in ("shared", "D", "S", "P")}

    data = NetworkCausalData(
        edge_index=torch.cat([edges, edges.flip(0)], dim=1),
        community=nodes // 8,
        eligible=torch.ones(32, dtype=torch.bool),
        context=context,
        encoder_context=(0,),
        W=proxies(),
        Z=proxies(),
        treatment=treatment,
        S=neighbors(treatment),
        P=neighbors(context[:, 1]),
        outcome=context[:, 0] + treatment + neighbors(treatment),
    )
    thresholds = {"local_strength": 0.5, "moment": 0.3}
    result = estimate(data, gate_thresholds=thresholds, num_folds=2, steps=2)
    for channel in ("direct", "spillover", "peer"):
        entry = result[channel]
        if entry["status"] == "STRONG_POINT":
            assert math.isfinite(entry["estimate"])
        else:
            low, high = entry["sensitivity_set"]
            assert math.isfinite(low) and math.isfinite(high) and low <= high
    print("PASS")


if __name__ == "__main__":
    main()
