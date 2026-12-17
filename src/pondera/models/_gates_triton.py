"""Ascend training gates.

Keep native nonlinearities and RMS reductions in forward. Small differences
there can change BF16 rounding throughout the repeated passes.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _round(x, ptr):
    # Match eager rounding between BF16 operations.
    return x.to(ptr.dtype.element_ty).to(tl.float32)


@triton.jit
def _situ(
    gate, up, sigmoid, out, dy, dg, du, n, BACKWARD: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    a = tl.load(gate + i, mask, 0).to(tl.float32)
    b = tl.load(sigmoid + i, mask, 0).to(tl.float32)
    c = tl.load(up + i, mask, 0).to(tl.float32)
    left = _round(4.0 * a * b, gate)
    right = _round(25.0 * c, up)
    if BACKWARD:
        grad = tl.load(dy + i, mask, 0).to(tl.float32)
        dl = _round(grad * right, gate)
        dr = _round(grad * left, up)
        db = _round(dl * (4.0 * a), gate)
        d1 = _round(db * b * (1.0 - b), gate)
        d2 = _round(_round(dl * b, gate) * (1.0 - a * a), gate)
        tl.store(dg + i, d1 + d2, mask)
        tl.store(du + i, _round(_round(dr * 25.0, up) * (1.0 - c * c), up) / 25.0, mask)
    else:
        tl.store(out + i, left * right, mask)


class SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        sigmoid = gate.sigmoid()
        gate = torch.tanh(gate / 4.0)
        up = torch.tanh(up / 25.0)
        out = torch.empty_like(gate)
        n = gate.numel()
        _situ[(triton.cdiv(n, 4096),)](
            gate, up, sigmoid, out, None, None, None, n, False, 4096
        )
        ctx.save_for_backward(gate, up, sigmoid)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up, sigmoid = ctx.saved_tensors
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        n = gate.numel()
        _situ[(triton.cdiv(n, 4096),)](
            gate, up, sigmoid, None, grad.contiguous(), dg, du, n, True, 4096
        )
        return dg, du


@triton.jit
def _merge(
    x,
    message,
    projection,
    y,
    dy,
    dx,
    dm,
    dp,
    db,
    n,
    W: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * R + tl.arange(0, R)
    col = tl.arange(0, B)
    i = row[:, None] * W + col[None, :]
    j = row[:, None] * (2 * W) + col[None, :]
    mask = (row[:, None] < n) & (col[None, :] < W)
    forget = tl.load(projection + j, mask, 0)
    gain = tl.load(projection + j + W, mask, 0)
    current = tl.load(x + i, mask, 0)
    m = tl.load(message + i, mask, 0)
    if BACKWARD:
        d = tl.load(dy + i, mask, 0)
        df = -d * current * (1.0 - forget * forget)
        dg = d * m * (1.0 - gain * gain)
        tl.store(dx + i, d * (1.0 - forget), mask)
        tl.store(dm + i, d * gain, mask)
        tl.store(dp + j, df, mask)
        tl.store(dp + j + W, dg, mask)
        tl.store(db + pid * 2 * W + col, tl.sum(df, 0), col < W)
        tl.store(db + pid * 2 * W + W + col, tl.sum(dg, 0), col < W)
    else:
        tl.store(y + i, (1.0 - forget) * current + gain * m, mask)


class _Merge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, message, projection, bias):
        n, w = x.shape
        y = torch.empty_like(x)
        ctx.dtype = projection.dtype
        projection = (projection.float() + bias).tanh()
        ctx.save_for_backward(x, message, projection)
        _merge[(triton.cdiv(n, 4),)](
            x,
            message,
            projection,
            y,
            None,
            None,
            None,
            None,
            None,
            n,
            w,
            triton.next_power_of_2(w),
            4,
            False,
        )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, m, p = ctx.saved_tensors
        n, w = x.shape
        dx, dm = torch.empty_like(x), torch.empty_like(m)
        dp = torch.empty_like(p, dtype=ctx.dtype)
        blocks = triton.cdiv(n, 4)
        db = x.new_empty(blocks, 2 * w)
        _merge[(blocks,)](
            x,
            m,
            p,
            None,
            grad.contiguous(),
            dx,
            dm,
            dp,
            db,
            n,
            w,
            triton.next_power_of_2(w),
            4,
            True,
        )
        return dx, dm, dp, db.sum(0)


@triton.jit
def _norm_grad(x, inv, grad, W: tl.constexpr):
    correction = tl.sum(x * grad, 1) * inv * inv / W
    return (grad - x * correction[:, None]) * inv[:, None]


@triton.jit
def _mix_backward(
    x,
    v0,
    r0,
    v1,
    r1,
    q,
    probs,
    inv_x,
    inv_m,
    dm,
    dp,
    dx,
    dv0,
    dr0,
    dv1,
    dr1,
    dq,
    n,
    W: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * R + tl.arange(0, R)
    col = tl.arange(0, B)
    i = row[:, None] * W + col[None, :]
    j = row[:, None] * (2 * W) + col[None, :]
    mask = (row[:, None] < n) & (col[None, :] < W)
    a = tl.load(v0 + i, mask, 0)
    b = tl.load(v1 + i, mask, 0)
    ra = tl.load(r0 + row, row < n, 0)
    rb = tl.load(r1 + row, row < n, 0)
    u = a * ra[:, None]
    v = b * rb[:, None]
    query = tl.load(q + col, col < W, 0)
    p = tl.load(probs + row * 2, row < n, 0)
    z = tl.load(probs + row * 2 + 1, row < n, 0)
    rx = tl.load(inv_x + row, row < n, 0)
    rm = tl.load(inv_m + row, row < n, 0)
    current = tl.load(x + i, mask, 0)
    m = p[:, None] * u + z[:, None] * v
    d0 = tl.load(dp + j, mask, 0).to(tl.float32)
    d1 = tl.load(dp + j + W, mask, 0).to(tl.float32)
    tl.store(dx + i, _norm_grad(current, rx, d0, W), mask)
    d = tl.load(dm + i, mask, 0) + _norm_grad(m, rm, d1, W)
    # For two logits the score gradients have opposite signs.
    ds = tl.sum(d * (u - v), 1) * p * z * (W**-0.5)
    du = d * p[:, None] + ds[:, None] * query[None, :]
    dv = d * z[:, None] - ds[:, None] * query[None, :]
    tl.store(dv0 + i, du * ra[:, None], mask)
    tl.store(dv1 + i, dv * rb[:, None], mask)
    tl.store(dr0 + row, tl.sum(du * a, 1), row < n)
    tl.store(dr1 + row, tl.sum(dv * b, 1), row < n)
    tl.store(dq + pid * W + col, tl.sum(ds[:, None] * (u - v), 0), col < W)


@triton.jit
def _mix_forward(
    a,
    ra,
    b,
    rb,
    q,
    m,
    probs,
    n,
    W: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, B)
    i = row[:, None] * W + col[None, :]
    mask = (row[:, None] < n) & (col[None, :] < W)
    u = tl.load(a + i, mask, 0) * tl.load(ra + row, row < n, 0)[:, None]
    v = tl.load(b + i, mask, 0) * tl.load(rb + row, row < n, 0)[:, None]
    query = tl.load(q + col, col < W, 0)
    s0 = tl.sum(u * query[None, :], 1) * (W**-0.5)
    s1 = tl.sum(v * query[None, :], 1) * (W**-0.5)
    top = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - top)
    e1 = tl.exp(s1 - top)
    p = e0 / (e0 + e1)
    z = e1 / (e0 + e1)
    message = u * p[:, None] + v * z[:, None]
    tl.store(probs + row * 2, p, row < n)
    tl.store(probs + row * 2 + 1, z, row < n)
    tl.store(m + i, message, mask)


@triton.jit
def _pack_norms(
    x, m, rx, rm, out, n, W: tl.constexpr, B: tl.constexpr, R: tl.constexpr
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, B)
    i = row[:, None] * W + col[None, :]
    j = row[:, None] * (2 * W) + col[None, :]
    mask = (row[:, None] < n) & (col[None, :] < W)
    current = tl.load(x + i, mask, 0)
    message = tl.load(m + i, mask, 0)
    sx = tl.load(rx + row, row < n, 0)
    sm = tl.load(rm + row, row < n, 0)
    tl.store(out + j, current * sx[:, None], mask)
    tl.store(out + j + W, message * sm[:, None], mask)


class _Mix(torch.autograd.Function):
    """Two exported groups. Retain only row statistics beyond the inputs."""

    @staticmethod
    def forward(ctx, x, a, ra, b, rb, q, dtype):
        n, w = x.shape
        m = torch.empty_like(x)
        p = x.new_empty(n, 2)
        packed = x.new_empty((n, 2 * w), dtype=dtype)
        _mix_forward[(triton.cdiv(n, 4),)](
            a,
            ra,
            b,
            rb,
            q,
            m,
            p,
            n,
            w,
            w if w == 768 and x.device.type == "npu" else triton.next_power_of_2(w),
            4,
            enable_fp_fusion=False,
        )
        inv_x, inv_m = (
            torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-6) for t in (x, m)
        )
        ctx.save_for_backward(x, a, ra, b, rb, q, p, inv_x, inv_m)
        _pack_norms[(triton.cdiv(n, 4),)](
            x, m, inv_x, inv_m, packed, n, w, triton.next_power_of_2(w), 4
        )
        return m, packed

    @staticmethod
    @once_differentiable
    def backward(ctx, dm, dp):
        x, a, ra, b, rb, q, *stats = ctx.saved_tensors
        n, w = x.shape
        blocks = triton.cdiv(n, 2)
        grads = tuple(map(torch.empty_like, (x, a, ra, b, rb)))
        dq = x.new_empty(blocks, w)
        _mix_backward[(blocks,)](
            x,
            a,
            ra,
            b,
            rb,
            q,
            *stats,
            dm.contiguous(),
            dp.contiguous(),
            *grads,
            dq,
            n,
            w,
            triton.next_power_of_2(w),
            2,
        )
        return *grads, dq.sum(0), None


def loop_message(module, current, previous):
    device = current.device.type
    dtype = (
        torch.get_autocast_dtype(device)
        if torch.is_autocast_enabled(device)
        else module.down.weight.dtype
    )
    message, packed = _Mix.apply(
        current, *previous[0], *previous[1], module.query, dtype
    )
    projection = module.up(module.down(packed))
    return _Merge.apply(current, message, projection, module.gate_bias)


@triton.jit
def _gated_norm(
    x,
    gate,
    weight,
    inv,
    y,
    dy,
    dx,
    dg,
    dw,
    n,
    W: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * R + tl.arange(0, R)
    col = tl.arange(0, B)
    i = row[:, None] * W + col[None, :]
    mask = (row[:, None] < n) & (col[None, :] < W)
    value = tl.load(x + i, mask, 0).to(tl.float32)
    r = tl.load(inv + row, row < n, 0)
    w = tl.load(weight + col, col < W, 0)
    g = tl.load(gate + i, mask, 0).to(tl.float32)
    normalized = _round(value * r[:, None], x)
    scaled = normalized * w[None, :]
    if BACKWARD:
        d = tl.load(dy + i, mask, 0).to(tl.float32)
        dgate = _round(d * scaled, gate)
        tl.store(dg + i, dgate * g * (1.0 - g), mask)
        ds = d * g
        tl.store(dw + pid * W + col, tl.sum(ds * normalized, 0), col < W)
        dn = _round(ds * w[None, :], x)
        # The direct and variance branches both reach BF16 memory.
        direct = _round(dn * r[:, None], x)
        correction = -tl.sum(value * dn, 1) * r * r * r / W
        tl.store(dx + i, direct + _round(value * correction[:, None], x), mask)
    else:
        tl.store(y + i, scaled * g, mask)


class GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        w = x.shape[-1]
        n = x.numel() // w
        inv = torch.rsqrt(x.float().square().mean(-1) + eps)
        gate = gate.sigmoid()
        y = torch.empty_like(x)
        ctx.save_for_backward(x, gate, weight, inv)
        # Bound the backward tile to 4096 elements on Ascend.
        ctx.rows = 16 if w > 128 else 32
        _gated_norm[(triton.cdiv(n, ctx.rows),)](
            x,
            gate,
            weight,
            inv,
            y,
            None,
            None,
            None,
            None,
            n,
            w,
            triton.next_power_of_2(w),
            ctx.rows,
            False,
        )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, gate, weight, inv = ctx.saved_tensors
        w = x.shape[-1]
        n = inv.numel()
        blocks = triton.cdiv(n, ctx.rows)
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        dw = weight.new_empty(blocks, w)
        _gated_norm[(blocks,)](
            x,
            gate,
            weight,
            inv,
            None,
            grad.contiguous(),
            dx,
            dg,
            dw,
            n,
            w,
            triton.next_power_of_2(w),
            ctx.rows,
            True,
        )
        return dx, dg, dw.sum(0), None
