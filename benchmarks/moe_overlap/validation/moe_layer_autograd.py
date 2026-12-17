"""Full MoE layer outputs and gradients from PyTorch autograd."""

import torch


def compute_moe_layer_autograd_reference(data, limit=0):
    """Independent route-by-expert graph: no adapter, no manual dgrad/wgrad code."""
    x, w1, w2, sw1, sw2 = [data[k].detach().clone().requires_grad_() for k in ("x", "w1", "w2", "sw1", "sw2")]
    routes, gates = data["routes"], data["gates"]
    y = torch.zeros_like(x)
    for e in range(w1.shape[0]):
        rows, slots = torch.nonzero(routes == e, as_tuple=True)
        pre = x[rows] @ w1[e]
        left, right = pre.chunk(2, dim=-1)
        if limit:
            left, right = left.clamp(-limit, limit), right.clamp(-limit, limit)
        z = (torch.nn.functional.silu(left) * right) @ w2[e]
        y = y.index_add(0, rows, z * gates[rows, slots, None])
    left, right = (x @ sw1).chunk(2, dim=-1)
    if limit:
        left, right = left.clamp(-limit, limit), right.clamp(-limit, limit)
    y = y + (torch.nn.functional.silu(left) * right) @ sw2
    dx, g1, g2, sg1, sg2 = torch.autograd.grad((y * data["dy"]).sum(), (x, w1, w2, sw1, sw2))
    return dict(Y=y, dX=dx, expert_dW1=g1, expert_dW2=g2, shared_dW1=sg1, shared_dW2=sg2)
