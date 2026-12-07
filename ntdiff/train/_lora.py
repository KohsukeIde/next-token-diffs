"""Small fp32 LoRA adapters over a frozen base; no dependency on PEFT."""
from __future__ import annotations
from contextlib import contextmanager
import fnmatch
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank <= 0 or not math.isfinite(alpha):
            raise ValueError("LoRA requires positive rank and finite alpha")
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        self.enabled = True
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        # Keep adapter arithmetic fp32 even inside the consumer's bf16 autocast.
        # B=0 gives an exact zero residual without skipping its gradient.
        with torch.autocast(x.device.type, enabled=False):
            delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return y + delta.to(y.dtype)

    @torch.no_grad()
    def merge(self):
        # Bound the temporary fp32 matrix to a slice, rather than a whole model.
        with torch.autocast(self.A.device.type, enabled=False):
            for lo in range(0, self.B.shape[0], 256):
                sl = slice(lo, lo + 256)
                w = self.base.weight[sl]
                w.copy_((w.float() + self.scale * (self.B[sl] @ self.A)).to(w.dtype))
        return self.base


def install(model, rank, alpha, targets="all"):
    """Select Linear descendants of decoder `layers` only.

    targets: `all`, or comma-separated leaf names / full-name glob patterns.
    Explicit selectors cannot opt embeddings or the output head into training.
    """
    patterns = targets.split(",")
    selected = {}
    matched = set()
    for name, module in list(model.named_modules()):
        bits = name.split(".")
        if not isinstance(module, nn.Linear) or "layers" not in bits or "lm_head" in bits:
            continue
        hits = {p for p in patterns if p == "all" or p == bits[-1] or fnmatch.fnmatchcase(name, p)}
        if hits:
            selected[name] = module
            matched.update(hits)
    if not selected or matched != set(patterns):
        raise ValueError(f"LoRA targets must match decoder Linears; unmatched: {set(patterns) - matched}")
    model.requires_grad_(False)
    adapters = {}
    for name, module in selected.items():
        parent_name, leaf = name.rsplit(".", 1)
        adapter = LoRALinear(module, rank, alpha)
        setattr(model.get_submodule(parent_name), leaf, adapter)
        adapters[name] = adapter
    return adapters


@contextmanager
def adapters_off(adapters):
    previous = [m.enabled for m in adapters.values()]
    try:
        for m in adapters.values():
            m.enabled = False
        yield
    finally:
        for m, enabled in zip(adapters.values(), previous):
            m.enabled = enabled


def adapter_state(adapters):
    return {f"{name}.{key}": getattr(m, key).detach() for name, m in adapters.items() for key in ("A", "B")}


@torch.no_grad()
def load_adapters(adapters, state):
    expected = adapter_state(adapters)
    if expected.keys() != state.keys():
        raise ValueError("Resume adapter targets differ")
    for key, value in expected.items():
        if value.shape != state[key].shape or value.dtype != state[key].dtype:
            raise ValueError(f"Resume adapter shape/dtype differs: {key}")
        value.copy_(state[key])


def merge_adapters(model, adapters):
    for name, module in adapters.items():
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, module.merge())
