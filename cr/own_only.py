"""Encoder with the parameters and initialization of MeanSage and no messages:
the neighbor part receives zeros. Used for the proxy views of the insurance
archive, where W^k holds a household's own items and Z^k already averages the
items of its contacts, so passing messages would move Z items into the W view."""
import torch
from tribridge.models import MeanSage


class OwnOnly(MeanSage):
    def forward(self, x, edge_index, n):
        return torch.nn.functional.gelu(self.norm(self.lin_self(x) + self.lin_nbr(torch.zeros_like(x))))
