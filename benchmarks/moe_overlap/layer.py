"""Full-layer scheduling and isolated recompute dispatch diagnostic."""

import torch
from .model import (
    Math,
    initialize,
    expert_forward,
    weight_expert_rows,
    expert_dgrad,
    expert_wgrad,
    shared_forward,
    shared_backward,
    attention_replay,
)
from .scenarios import DIAGNOSTICS, CONTROLS


class Clock:
    def __init__(self):
        self.events = {}

    def mark(self, name):
        event = torch.npu.Event(enable_timing=True)
        event.record()
        self.events[name] = event

    def results(self, pairs):
        self.events["end"].synchronize()
        return {key: self.events[start].elapsed_time(self.events[end]) * 1000 for key, start, end in pairs}


class Layer:
    def __init__(self, c, adapter, rank=0, *, ops=None, pointer=None):
        npu = ops is not None
        self.c, self.adapter = c, adapter
        self.math = Math(ops, pointer)
        self.data = initialize(
            c, rank, "npu" if npu else "cpu", torch.bfloat16 if npu else torch.float64, all_experts=not npu
        )
        dtype = torch.float32 if npu else torch.float64
        self.g1 = torch.zeros_like(self.data["w1"], dtype=dtype)
        self.g2 = torch.zeros_like(self.data["w2"], dtype=dtype)
        self.attention_fixture = None

    def reset(self):
        self.g1.zero_()
        self.g2.zero_()

    def step(self, *, parallel=False, timed=False, check_wgrad=None):
        p = self.data
        c = self.c
        adapter = self.adapter
        clock = Clock() if timed else None

        def mark(name):
            if clock:
                clock.mark(name)

        mark("start")
        mark("forward_dispatch_start")
        with torch.profiler.record_function("moe/forward_dispatch/shared_expert_forward"):
            rx, ctx, done = adapter.dispatch(p["x"], p["routes"], p["gates"])
            if not parallel:
                adapter.wait(done)
            ys, sctx = shared_forward(p["x"], p["sw1"], p["sw2"], c.clamp)
            if parallel:
                adapter.wait(done)
        mark("forward_dispatch_end")
        x, gates, counts = adapter.unpack(rx, ctx)
        with torch.profiler.record_function("moe/experts_forward"):
            z, ectx = expert_forward(self.math, x, p["w1"], p["w2"], counts, c.clamp)
            weighted = weight_expert_rows(z, gates)
            payload = adapter.prepare_combine(weighted, ctx)
        routed, done = adapter.combine(payload, ctx)
        adapter.wait(done)
        y = routed + ys
        mark("backward_cached_dispatch_start")
        with torch.profiler.record_function("moe/backward_cached_dispatch/shared_backward_optional_expert_recompute"):
            dy, done = adapter.cached(p["dy"], ctx)
            if not parallel:
                adapter.wait(done)
            dxshared, sg1, sg2 = shared_backward(p["dy"], p["sw1"], p["sw2"], sctx)
            if c.recompute_experts:
                _, ectx = expert_forward(self.math, x, p["w1"], p["w2"], counts, c.clamp)
            if parallel:
                adapter.wait(done)
        mark("backward_cached_dispatch_end")
        with torch.profiler.record_function("moe/pack_cached_gradient"):
            dy = adapter.pack_gradient(dy, ctx)
        with torch.profiler.record_function("moe/experts_dgrad"):
            dxpacked, wctx = expert_dgrad(self.math, dy, gates, p["w1t"], p["w2t"], counts, ectx)
            payload = adapter.prepare_combine(dxpacked, ctx)
        # Capture only after aggregate/casts have produced the final communication input.
        mark("backward_combine_start")
        with torch.profiler.record_function("moe/backward_combine/expert_wgrad"):
            dx, done = adapter.combine(payload, ctx)
            if not parallel:
                adapter.wait(done)
            expert_wgrad(self.math, wctx, counts, self.g1, self.g2)
            if parallel:
                adapter.wait(done)
        mark("backward_combine_end")
        dx = dx + dxshared
        mark("end")
        if check_wgrad is not None:
            check_wgrad(wctx, counts)
        outputs = dict(Y=y, dX=dx, expert_dW1=self.g1, expert_dW2=self.g2, shared_dW1=sg1, shared_dW2=sg2)
        times = (
            clock.results(
                [
                    ("total_us", "start", "end"),
                    ("forward_dispatch_window_us", "forward_dispatch_start", "forward_dispatch_end"),
                    (
                        "backward_cached_dispatch_window_us",
                        "backward_cached_dispatch_start",
                        "backward_cached_dispatch_end",
                    ),
                    ("backward_combine_window_us", "backward_combine_start", "backward_combine_end"),
                ]
            )
            if clock
            else {}
        )
        return outputs, times

    def prepare_windows(self, cases):
        """Allocate attention proxy weights outside timed windows, only when needed."""
        if "recompute_dispatch" not in cases or self.attention_fixture is not None:
            return
        c = self.c
        x = self.data["x"][: min(c.tokens, c.attention_tokens)]
        generator = torch.Generator().manual_seed(c.seed + 50000)
        width = c.attention_heads * c.attention_head_dim

        def rand(shape):
            return (torch.randn(shape, generator=generator) * 0.1).to(device=x.device, dtype=x.dtype)

        self.attention_fixture = (x, rand((c.hidden, 3 * width)), rand((width, c.hidden)), c.attention_heads)

    def window(self, case, control, *, timed=True):
        """Measure recompute dispatch and the isolated attention proxy."""
        if case not in DIAGNOSTICS or control not in CONTROLS:
            raise ValueError("Unknown window/control")
        if self.attention_fixture is None:
            raise RuntimeError("Prepare recompute dispatch attention fixture before timing")
        p = self.data
        adapter = self.adapter
        clock = Clock() if timed else None
        if clock:
            clock.mark("start")
        comm = control != "compute_only"
        compute = control != "comm_only"
        done = None
        communication_output = compute_output = None
        if comm:
            communication_output, context, done = adapter.dispatch(p["x"], p["routes"], p["gates"])
        if control == "serial":
            adapter.wait(done)
        if compute:
            compute_output = attention_replay(*self.attention_fixture)
        if done is not None and control != "serial":
            adapter.wait(done)
        if clock:
            clock.mark("end")
            return clock.results([("window_us", "start", "end")])["window_us"]
        if comm:
            # Fresh receive order is not a stable oracle. Validate an identity
            # roundtrip outside timing instead of comparing transport row order.
            packed, gates, _ = adapter.unpack(communication_output, context)
            weighted = weight_expert_rows(packed, gates)
            communication_output, event = adapter.combine(adapter.prepare_combine(weighted, context), context)
            adapter.wait(event)
        return dict(communication_output=communication_output, compute_output=compute_output)
