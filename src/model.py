import math
import torch
import torch.nn as nn


def hadamard(n: int) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix (Sylvester construction), n a power of two."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


class WHTLayer(nn.Module):
    """y = D_k H ... H D_1 pad(x) + b with fixed orthonormal WHT H and learnable diagonals D.

    n_h = 1: D2 H D1 (2n parameters); n_h = 2: D3 H D2 H D1 (3n parameters, ACDC-style).
    The transform is a fixed matmul on GPU; its analytic cost is n*log2(n) adds (fast WHT).
    """

    def __init__(self, d_in, d_out, n_h=1, init_mult=1.0):
        super().__init__()
        assert d_in <= d_out and d_out & (d_out - 1) == 0
        self.d_in, self.n = d_in, d_out
        self.register_buffer("H", hadamard(d_out))
        self.diags = nn.ParameterList(nn.Parameter(torch.randn(d_out) * init_mult) for _ in range(n_h + 1))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        x = torch.nn.functional.pad(x, (0, self.n - self.d_in))
        x = x * self.diags[0]
        for d in list(self.diags)[1:]:
            x = (x @ self.H.to(x.dtype)) * d
        return x + self.bias


class DenseLinear(nn.Linear):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__(d_in, d_out)
        nn.init.normal_(self.weight, std=init_mult / math.sqrt(d_in))
        nn.init.zeros_(self.bias)


class LowRank(nn.Module):
    """Linear(d_in, r) -> Linear(r, d_out); rank 2 matches the parameter count of the ACDC-style WHT layer."""

    def __init__(self, d_in, d_out, rank=2, init_mult=1.0):
        super().__init__()
        self.a = nn.Linear(d_in, rank, bias=False)
        self.b = nn.Linear(rank, d_out)
        nn.init.normal_(self.a.weight, std=init_mult / math.sqrt(d_in))
        nn.init.normal_(self.b.weight, std=1 / math.sqrt(rank))
        nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return self.b(self.a(x))


def head_layer(kind, d_in, d_out, init_mult):
    lin = {"dense": lambda: DenseLinear(d_in, d_out, init_mult),
           "wht": lambda: WHTLayer(d_in, d_out, 1, init_mult),
           "wht2": lambda: WHTLayer(d_in, d_out, 2, init_mult),
           "lowrank": lambda: LowRank(d_in, d_out, 2, init_mult)}[kind]()
    return nn.Sequential(lin, nn.BatchNorm1d(d_out), nn.ReLU(inplace=True))


ARMS = {"dense": "dense", "wht": "wht", "wht2": "wht2", "lowrank": "lowrank"}


def conv_block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    """Shared conv trunk (identical across arms) + swappable 2-layer head + linear classifier."""

    def __init__(self, arm, init_mult=1.0, width=256):
        super().__init__()
        self.trunk = nn.Sequential(
            *conv_block(3, 64, False), *conv_block(64, 64, True),
            *conv_block(64, 128, True), *conv_block(128, 128, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(head_layer(arm, 128, width, init_mult), head_layer(arm, width, width, init_mult))
        self.classifier = nn.Linear(width, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))
