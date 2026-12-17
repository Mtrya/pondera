"""Indexed KDA on a forest of active paths, with FP32 state and adjoints."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _update(
    K,
    V,
    G,
    Beta,
    t,
    h,
    state,
    i,
    j,
    D: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SG: tl.constexpr,
    SB: tl.constexpr,
    REPLAY: tl.constexpr,
):
    k = tl.load(K + t * SK + h * D + i, i < D, 0.0).to(tl.float32)
    v = tl.load(V + t * SV + h * D + j, j < D, 0.0).to(tl.float32)
    decay = tl.load(G + t * SG + h * D + i, i < D, 0.0).to(tl.float32)
    beta = tl.load(Beta + t * SB + h).to(tl.float32)
    decayed = state * decay[:, None]
    residual = v if REPLAY else v - tl.sum(k[:, None] * decayed, 0)
    updated = decayed + (beta * k)[:, None] * residual[None, :]
    return updated, decayed, residual, k, beta, decay


@triton.jit
def _stack(
    Q,
    K,
    V,
    G,
    Beta,
    Out,
    Residual,
    Bank,
    Segments,
    Tokens,
    Order,
    Ranges,
    Offsets,
    Children,
    Grad,
    GradBank,
    Edges,
    DQ,
    DK,
    DV,
    DG,
    DB,
    N,
    M,
    H: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SG: tl.constexpr,
    SB: tl.constexpr,
    GROUPED: tl.constexpr,
    BACKWARD: tl.constexpr,
    HAS_DBANK: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % tl.cdiv(D, BV)
    head_program = pid // tl.cdiv(D, BV)
    h = head_program % H
    group = head_program // H
    i = tl.arange(0, BK)
    j = tile * BV + tl.arange(0, BV)
    offset = h * D * D + i[:, None] * D + j[None, :]
    valid = (i[:, None] < D) & (j[None, :] < D)
    scale: tl.constexpr = D**-0.5
    begin = tl.load(Ranges + group)
    end = tl.load(Ranges + group + 1)
    initial = tl.full((BK, BV), 0.0, tl.float32)
    total = tl.full((BK, BV), 0.0, tl.float32)
    if GROUPED:
        parent = tl.load(Segments + 3 * begin)
        initial = tl.load(
            Bank + tl.maximum(parent, 0).to(tl.int64) * H * D * D + offset,
            valid & (parent >= 0),
            0.0,
        )
    step = 0
    while step < end - begin:
        if GROUPED:
            slot = begin + step
        else:
            # Tail programs own whole subtrees. Reverse their topological
            # order when consuming child adjoints.
            pos = end - 1 - step if BACKWARD else begin + step
            slot = tl.load(Order + pos)
            parent = tl.load(Segments + 3 * slot)
            initial = tl.load(
                Bank + tl.maximum(parent, 0).to(tl.int64) * H * D * D + offset,
                valid & (parent >= 0),
                0.0,
            )
        step += 1
        start = tl.load(Segments + 3 * slot + 1)
        stop = tl.load(Segments + 3 * slot + 2)
        if BACKWARD:
            ds = tl.full((BK, BV), 0.0, tl.float32)
            if not GROUPED:
                if HAS_DBANK:
                    ds = tl.load(
                        GradBank + slot.to(tl.int64) * H * D * D + offset, valid, 0.0
                    )
                first = tl.load(Offsets + slot)
                last = tl.load(Offsets + slot + 1)
                edge = first
                while edge < last:
                    child = tl.load(Children + edge)
                    edge += 1
                    ds += tl.load(
                        Edges + child.to(tl.int64) * H * D * D + offset, valid, 0.0
                    )
        state = initial
        # Reads only emit a query. Writes emit one query per update.
        n = 0
        while n < tl.maximum(stop - start, 1):
            p = stop - 1 - n if BACKWARD else start + n
            n += 1
            t = tl.load(Tokens + tl.maximum(start, p))
            q = tl.load(Q + t * SQ + h * D + i, i < D, 0.0).to(tl.float32)
            row = t * H + h
            if BACKWARD:
                # Replay from the segment checkpoint, never divide by decay.
                state = initial
                r = start
                while r < p:
                    prev = tl.load(Tokens + r)
                    r += 1
                    state, _, _, _, _, _ = _update(
                        K, V, G, Beta, prev, h, state, i, j, D, SK, SV, SG, SB, BACKWARD
                    )
                do = tl.load(Grad + row * D + j, j < D, 0.0).to(tl.float32)
                ds += (q * scale)[:, None] * do[None, :]
                dk = tl.full((BK,), 0.0, tl.float32)
                dg = tl.full((BK,), 0.0, tl.float32)
                dv = tl.full((BV,), 0.0, tl.float32)
                db = tl.full((), 0.0, tl.float32)
                if start < stop:
                    _, decayed, residual, k, beta, decay = _update(
                        K, V, G, Beta, t, h, state, i, j, D, SK, SV, SG, SB, BACKWARD
                    )
                    # Contract the rank-one write separately so a second
                    # full state tile need not stay live alongside decayed.
                    dq = (
                        tl.sum(decayed * do[None, :], 1)
                        + (beta * k) * tl.sum(residual * do, 0)
                    ) * scale
                    dv = tl.sum((beta * k)[:, None] * ds, 0)
                    # dv already includes beta through the residual write.
                    d_write = tl.sum(ds * residual[None, :], 1)
                    db = tl.sum(k * d_write, 0)
                    dk = beta * d_write - tl.sum(decayed * dv[None, :], 1)
                    ddec = ds - k[:, None] * dv[None, :]
                    dg = tl.sum(decayed * ddec, 1)
                    ds = decay[:, None] * ddec
                else:
                    dq = tl.sum(state * do[None, :], 1) * scale
                part = tile * N * H + row
                tl.store(DQ + part * D + i, dq, i < D)
                tl.store(DK + part * D + i, dk, i < D)
                tl.store(DG + part * D + i, dg, i < D)
                tl.store(DB + part, db)
                tl.store(DV + row * D + j, dv, j < D)
            else:
                if start < stop:
                    state, _, residual, _, _, _ = _update(
                        K, V, G, Beta, t, h, state, i, j, D, SK, SV, SG, SB, BACKWARD
                    )
                    tl.store(Residual + row * D + j, residual, j < D)
                tl.store(
                    Out + row * D + j, tl.sum(q[:, None] * state, 0) * scale, j < D
                )
        if GROUPED:
            if BACKWARD:
                total += ds
        else:
            if BACKWARD:
                tl.store(Edges + slot.to(tl.int64) * H * D * D + offset, ds, valid)
            else:
                tl.store(Bank + slot.to(tl.int64) * H * D * D + offset, state, valid)
            tl.debug_barrier()
    if GROUPED and BACKWARD:
        tl.store(Edges + (M + group).to(tl.int64) * H * D * D + offset, total, valid)


def _launch(inputs, plan, out, bank, residual=None, grad_bank=None):
    n, h, d = out.shape
    backward = residual is None
    bv = min(32, triton.next_power_of_2(d))
    bk = triton.next_power_of_2(d)
    if out.device.type == "npu" and d == 64:
        bk, bv = 64, 64
    elif out.device.type == "npu" and d == 88:
        # Ascend supports non-power-of-two tiles. Keep the padded key
        # reduction in forward to preserve its FP32 summation order.
        bk, bv = (88 if backward else 128), 48
    elif out.device.type == "npu" and d == 128:
        # The backward state and adjoint need smaller tiles to fit in UB.
        bk, bv = 128, 32 if backward else 64
    tiles = triton.cdiv(d, bv)
    groups = len(plan.groups) - 1
    extra = [bank] * 8
    if backward:
        edges = bank.new_empty((plan.slots + groups, h, d, d))
        dq, dk, dg = (bank.new_empty((tiles, n, h, d)) for _ in range(3))
        db = bank.new_empty((tiles, n, h))
        dv = out.new_empty(out.shape)
        extra = [
            out.contiguous(),
            grad_bank.contiguous() if grad_bank is not None else bank,
            edges,
            dq,
            dk,
            dv,
            dg,
            db,
        ]
    launches = [(wave, False) for wave in plan.waves]
    if groups:
        launches.append((plan.groups, True))
    for ranges, grouped in reversed(launches) if backward else launches:
        _stack[((len(ranges) - 1) * h * tiles,)](
            *inputs,
            out,
            residual if residual is not None else bank,
            bank,
            plan.segments,
            plan.token_indices,
            plan.order,
            ranges,
            plan.child_offsets,
            plan.children,
            *extra,
            n,
            plan.slots,
            h,
            d,
            bk,
            bv,
            *(x.stride(0) for x in inputs),
            grouped,
            backward,
            grad_bank is not None,
        )
    if backward:
        return tuple(
            (x[0] if tiles == 1 else x.sum(0)).to(y.dtype) if x is not dv else dv
            for x, y in zip((dq, dk, dv, dg, db), inputs, strict=True)
        )


class _StackKda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, plan):
        inputs = q, k, v, g.float().exp(), beta
        out = v.new_empty(v.shape)
        bank = v.new_empty((plan.slots, *v.shape[1:], v.shape[-1]), dtype=torch.float32)
        # Replaying an update with its FP32 residual needs no key reduction.
        # Save this vector in place of V, and exponentiate each decay only once.
        residual = bank.new_empty(v.shape)
        _launch(inputs, plan, out, bank, residual)
        ctx.save_for_backward(q, k, residual, inputs[3], beta, bank)
        ctx.dtype = v.dtype
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        return out, bank

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, grad_bank):
        *inputs, bank = ctx.saved_tensors
        if grad is None:
            grad = torch.zeros_like(inputs[2], dtype=ctx.dtype)
        return (*_launch(inputs, ctx.plan, grad, bank, grad_bank=grad_bank), None)


def stack_kda(inputs, plan):
    return _StackKda.apply(*inputs, plan)


@triton.jit
def _taps(
    X,
    Weight,
    Ancestors,
    Y,
    Pre,
    DPre,
    Partials,
    N,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // tl.cdiv(C, BLOCK)
    row = batch * ROWS + tl.arange(0, ROWS)
    col = pid % tl.cdiv(C, BLOCK) * BLOCK + tl.arange(0, BLOCK)
    valid = (row[:, None] < N) & (col[None, :] < C)
    offset = row[:, None] * C + col[None, :]
    if BACKWARD:
        z = tl.load(Pre + offset, valid, 0.0)
        sigma = tl.sigmoid(z)
        dy = tl.load(Y + offset, valid, 0.0).to(tl.float32)
        dy *= sigma * (1.0 + z * (1.0 - sigma))
        tl.store(DPre + offset, dy, valid)
    else:
        acc = tl.full((ROWS, BLOCK), 0.0, tl.float32)
    for tap in tl.static_range(4):
        src = tl.load(Ancestors + row * 4 + tap, row < N, 0)
        x = tl.load(
            X + (src[:, None] - 1) * C + col[None, :], valid & (src[:, None] > 0), 0.0
        ).to(tl.float32)
        if BACKWARD:
            tl.store(Partials + (batch * 4 + tap) * C + col, tl.sum(x * dy, 0), col < C)
        else:
            w = tl.load(Weight + tap * C + col, col < C, 0.0).to(tl.float32)
            acc += x * w[None, :]
    if not BACKWARD:
        tl.store(Pre + offset, acc, valid)
        tl.store(Y + offset, acc * tl.sigmoid(acc), valid)


@triton.jit
def _input_grad(DPre, Weight, Offsets, Uses, DX, C: tl.constexpr, BLOCK: tl.constexpr):
    # One owner per input accumulates all branch contributions without atomics.
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    pos = tl.load(Offsets + row)
    end = tl.load(Offsets + row + 1)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    while pos < end:
        use = tl.load(Uses + pos)
        dy = tl.load(DPre + (use // 4) * C + col, col < C, 0.0)
        w = tl.load(Weight + (use % 4) * C + col, col < C, 0.0)
        acc += dy * w
        pos += 1
    tl.store(DX + row * C + col, acc, col < C)


class _StackConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, weight, plan):
        n, c = raw.shape
        out = torch.empty_like(raw)
        pre = raw.new_empty(raw.shape, dtype=torch.float32)
        ctx.block = c if raw.device.type == "npu" and c <= 576 and c % 16 == 0 else 256
        ctx.grid = (triton.cdiv(n, 8) * triton.cdiv(c, ctx.block),)
        weight = weight.T.contiguous()
        _taps[ctx.grid](
            raw,
            weight,
            plan.conv_ancestors,
            out,
            pre,
            pre,
            pre,
            n,
            c,
            8,
            ctx.block,
            False,
        )
        ctx.save_for_backward(raw, weight, pre)
        ctx.plan = plan
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        raw, weight, pre = ctx.saved_tensors
        n, c = grad.shape
        parts = pre.new_empty((triton.cdiv(n, 8), 4, c))
        dpre = torch.empty_like(pre)
        _taps[ctx.grid](
            raw,
            weight,
            ctx.plan.conv_ancestors,
            grad.contiguous(),
            pre,
            dpre,
            parts,
            n,
            c,
            8,
            ctx.block,
            True,
        )
        dx = torch.empty_like(raw)
        _input_grad[(n,)](
            dpre,
            weight,
            ctx.plan.conv_offsets,
            ctx.plan.conv_uses,
            dx,
            c,
            triton.next_power_of_2(c),
        )
        return dx, parts.sum(0).T, None


def stack_convolution(raw, weight, plan):
    return _StackConvolution.apply(raw, weight, plan)
