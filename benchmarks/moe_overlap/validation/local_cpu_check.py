"""Check both layer schedules against autograd with single-process CPU routing."""

from dataclasses import replace

import torch

from ..adapters import Context
from ..layer import Layer
from ..scenarios import LAYER_MODES
from .moe_layer_autograd import compute_moe_layer_autograd_reference


class LocalRoutingSimulator:
    """Simulate dispatch and combine with local tensor operations in one CPU process."""

    def __init__(self, experts):
        self.experts = experts

    def dispatch(self, x, routes, gates):
        rows, slots = torch.nonzero(routes >= 0, as_tuple=True)
        ids = routes[rows, slots]
        order = torch.argsort(ids, stable=True)
        rows, slots, ids = rows[order], slots[order], ids[order]
        ctx = Context(None, torch.bincount(ids, minlength=self.experts), rows, slots, gates[rows, slots], x.shape[0])
        return x[rows], ctx, None

    def wait(self, event):
        pass

    def unpack(self, rx, ctx):
        return rx, ctx.expert_gates, ctx.expert_counts

    def cached(self, dy, ctx):
        return dy[ctx.token_rows], None

    def pack_gradient(self, dy, ctx):
        return dy

    def prepare_combine(self, x, ctx):
        return x

    def combine(self, x, ctx):
        out = torch.zeros((ctx.received_rows, x.shape[-1]), device=x.device, dtype=x.dtype)
        out.index_add_(0, ctx.token_rows, x)
        return out, None

    def destroy(self):
        pass


def run_local_cpu_check(c):
    # Small, independent float64 mathematical check, explicitly not an NPU result.
    small = replace(
        c,
        tokens=min(c.tokens, 5),
        hidden=min(c.hidden, 8),
        experts=4,
        ep=4,
        topk=min(c.topk, 2),
        width=min(c.width, 4),
        shared_width=min(c.shared_width, 4),
        wgrad_backend="gmm_add",
    )
    layer = Layer(small, LocalRoutingSimulator(small.experts))
    reference = compute_moe_layer_autograd_reference(layer.data, small.clamp)
    checked = []
    with torch.no_grad():
        for name, parallel in LAYER_MODES.items():
            layer.reset()
            actual, _ = layer.step(parallel=parallel)
            for key in reference:
                torch.testing.assert_close(actual[key], reference[key], rtol=1e-10, atol=1e-12)
            checked.append(name)
    return dict(
        scope="CPU_float64_local_routing_math_check_not_EP4_hardware",
        passed=True,
        shape=small.dictionary(),
        checked_modes=checked,
        checked_outputs=list(reference),
        performance_available=False,
    )
