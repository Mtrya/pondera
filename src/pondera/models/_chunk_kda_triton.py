"""Packed 64-channel KDA. Each chunk maps incoming state S to residuals
R = P diag(beta) (V - K_start S), where P = (I + diag(beta) L)^-1,
L is the strictly causal decayed key Gram matrix. The reverse state scan
uses the transpose of this same map, avoiding differentiation of the solve.

The diagonal reductions, 32-row inverses and BF16 rounding points follow
the Ascend FLA forward order. Combining them into a single dot changes
gradients appreciably after repeated model passes. A and P are padded
[chunk, head, 64, 64] matrices. Token vectors remain unpadded [T, H, 64].
C is a base-two log prefix. Differentiating exp2(C) with respect to the
original natural log decay cancels the log-base conversion.
"""

import os

import torch
import triton
import triton.language as tl

_INTERPRET = tl.constexpr(os.getenv("TRITON_INTERPRET") == "1")


@triton.jit
def _bf16(x):
    # The interpreter truncates BF16 stores and treats BF16 dot operands
    # as uint16. Round ties to even before narrowing.
    if _INTERPRET:
        bits = x.to(tl.uint32, bitcast=True)
        x = ((bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000).to(
            tl.float32, bitcast=True
        )
    return x.to(tl.bfloat16)


@triton.jit
def _dot(a, b, acc=None):
    if _INTERPRET:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc)
    return tl.dot(a, b, acc)


@triton.jit
def _layout(Chunks, H: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    start = tl.load(Chunks + 2 * c)
    n = tl.load(Chunks + 2 * c + 1)
    return start * H + h, n, (c * H + h) * 4096


@triton.jit
def _load(X, base, n, H: tl.constexpr):
    i = tl.arange(0, 64)
    return tl.load(
        X + (base + i[:, None] * H) * 64 + i[None, :], i[:, None] < n, 0.0
    ).to(tl.float32)


@triton.jit
def _store(X, base, n, x, H: tl.constexpr):
    i = tl.arange(0, 64)
    if X.dtype.element_ty == tl.bfloat16:
        x = _bf16(x)
    tl.store(X + (base + i[:, None] * H) * 64 + i[None, :], x, i[:, None] < n)


@triton.jit
def _norm(X, Y, base, n, H: tl.constexpr):
    x = _load(X, base, n, H)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) + 1.0e-6)
    _store(Y, base, n, x * inv[:, None], H)


@triton.jit
def _normalize(Q, K, QN, KN, N):
    base = tl.program_id(0) * 64
    _norm(Q, QN, base, N - base, 1)
    _norm(K, KN, base, N - base, 1)


@triton.jit
def _prefix(G, C, Chunks, H: tl.constexpr, BACK: tl.constexpr):
    base, n, _ = _layout(Chunks, H)
    values = tl.cumsum(_load(G, base, n, H), 0, reverse=BACK)
    if not BACK:
        values *= 1.4426950408889634
    _store(C, base, n, values, H)


@triton.jit
def _diagonal(Q, K, C, B, A, L, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    d = tl.arange(0, 64)
    block = tl.program_id(2) * 32
    for a in range(4):
        x = block + a * 8 + tl.arange(0, 8)
        xp = (base + x[:, None] * H) * 64 + d[None, :]
        gx = tl.load(C + xp, x[:, None] < n, 0.0)
        qx = tl.load(Q + xp, x[:, None] < n, 0.0).to(tl.float32)
        kx = tl.load(K + xp, x[:, None] < n, 0.0).to(tl.float32)
        bx = tl.load(B + base + x * H, x < n, 0.0)
        for j in range(a // 2 + 1):
            y = block + j * 16 + tl.arange(0, 16)
            yp = (base + y[:, None] * H) * 64 + d[None, :]
            gy = tl.load(C + yp, y[:, None] < n, 0.0)
            ky = tl.load(K + yp, y[:, None] < n, 0.0).to(tl.float32)
            right = ky[None, :, :] * tl.exp2(
                tl.minimum(gx[:, None, :] - gy[None, :, :], 0.0)
            )
            aq = tl.sum(qx[:, None, :] * right, 2)
            ak = tl.sum((kx * bx[:, None])[:, None, :] * right, 2)
            tile = m + x[:, None] * 64 + y[None, :]
            tl.store(
                A + tile, _bf16(tl.where(x[:, None] >= y[None, :], aq * 0.125, 0.0))
            )
            tl.store(L + tile, tl.where(x[:, None] > y[None, :], ak, 0.0))


@triton.jit
def _solve(L, Chunks, H: tl.constexpr):
    _, _, m = _layout(Chunks, H)
    i = tl.arange(0, 32)
    m += tl.program_id(2) * 32 * 65
    pos = m + i[:, None] * 64 + i[None, :]
    inv = -tl.load(L + pos)
    for j in range(2, 32):
        row = -tl.load(L + m + j * 64 + i)
        row += tl.sum(row[:, None] * inv, 0)
        inv = tl.where(i[:, None] == j, row[None, :], inv)
    tl.store(L + pos, inv + (i[:, None] == i[None, :]).to(tl.float32))


@triton.jit
def _cross(Q, K, C, B, A, L, P, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 32)
    d = tl.arange(0, 64)
    off = (base + i[:, None] * H) * 64 + d[None, :]
    off1 = off + 32 * H * 64
    g0 = tl.load(C + off, i[:, None] < n, 0.0)
    g1 = tl.load(C + off1, i[:, None] + 32 < n, 0.0)
    # The first row of the second half lies between every cross-block pair.
    anchor = tl.load(C + (base + tl.minimum(n - 1, 32) * H) * 64 + d)
    left = tl.exp2(tl.minimum(g1 - anchor[None, :], 0.0))
    right = tl.trans(
        tl.load(K + off, i[:, None] < n, 0.0).to(tl.float32)
        * tl.exp2(anchor[None, :] - g0)
    )
    q = tl.load(Q + off1, i[:, None] + 32 < n, 0.0).to(tl.float32)
    k = tl.load(K + off1, i[:, None] + 32 < n, 0.0).to(tl.float32)
    b = tl.load(B + base + (i + 32) * H, i + 32 < n, 0.0)
    pos = m + i[:, None] * 64 + i[None, :]
    tl.store(A + pos + 2048, _bf16(tl.dot(q * left, right) * 0.125))
    tl.store(A + pos + 32, _bf16(tl.full((32, 32), 0.0, tl.float32)))
    lower = tl.dot(k * left, right) * b[:, None]
    p0 = tl.load(L + pos)
    p1 = tl.load(L + pos + 2080)
    tl.store(P + pos, _bf16(p0))
    tl.store(P + pos + 32, _bf16(tl.full((32, 32), 0.0, tl.float32)))
    tl.store(P + pos + 2080, _bf16(p1))
    tl.store(P + pos + 2048, _bf16(-tl.dot(tl.dot(p1, lower), p0)))


@triton.jit
def _wy(K, C, V, B, P, W, U, E, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 64)
    p = tl.load(P + m + i[:, None] * 64 + i[None, :])
    b = tl.load(B + base + i * H, i < n, 0.0)
    k = _load(K, base, n, H)
    g = _load(C, base, n, H)
    last = tl.load(C + (base + (n - 1) * H) * 64 + i)
    _store(U, base, n, _dot(p, _bf16(_load(V, base, n, H) * b[:, None])), H)
    _store(W, base, n, _dot(p, _bf16(k * b[:, None] * tl.exp2(g))), H)
    _store(E, base, n, k * tl.exp2(last[None, :] - g), H)


@triton.jit
def _scan(
    K, C, V, P, S, R, Q, DO, B, Chunks, Offsets, H: tl.constexpr, BACK: tl.constexpr
):
    doc = tl.program_id(0)
    h = tl.program_id(1)
    lo = tl.load(Offsets + doc)
    hi = tl.load(Offsets + doc + 1)
    i = tl.arange(0, 64)
    state = tl.full((64, 64), 0.0, tl.float32)
    t = 0
    while t < hi - lo:
        c = hi - 1 - t if BACK else lo + t
        t += 1
        base = tl.load(Chunks + c * 2) * H + h
        n = tl.load(Chunks + c * 2 + 1)
        pos = (c * H + h) * 4096 + i[:, None] * 64 + i[None, :]
        tl.store(S + pos, _bf16(state))
        last = tl.load(C + (base + (n - 1) * H) * 64 + i)
        v = _load(V, base, n, H)
        if BACK:
            g = _load(C, base, n, H)
            k = _load(K, base, n, H)
            start = k * tl.exp2(g)
            end = k * tl.exp2(last[None, :] - g)
            p = tl.load(P + pos)
            beta = tl.load(B + base + i * H, i < n, 0.0)
            dr = v + _dot(_bf16(end), _bf16(state))
            dv = _dot(tl.trans(p), _bf16(dr)) * beta[:, None]
            _store(R, base, n, dv, H)
            q = _load(Q, base, n, H) * tl.exp2(g)
            delta = _dot(
                tl.trans(_bf16(q * 0.125)), _load(DO, base, n, H).to(tl.bfloat16)
            )
            delta = _dot(tl.trans(_bf16(-start)), _bf16(dv), delta)
            state = state * tl.exp2(last)[:, None] + delta
        else:
            end = _load(K, base, n, H)
            residual = v - tl.dot(_load(P, base, n, H), state)
            _store(R, base, n, residual, H)
            state = tl.dot(tl.trans(end), residual, state * tl.exp2(last)[:, None])


@triton.jit
def _output(Q, C, A, S, R, Out, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 64)
    pos = m + i[:, None] * 64 + i[None, :]
    q = _load(Q, base, n, H) * tl.exp2(_load(C, base, n, H))
    a = tl.load(A + pos)
    out = _dot(
        a,
        _load(R, base, n, H).to(tl.bfloat16),
        _dot(_bf16(q * 0.125), tl.load(S + pos)),
    )
    _store(Out, base, n, out, H)


@triton.jit
def _dr(A, DO, DR, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 64)
    a = tl.load(A + m + i[:, None] * 64 + i[None, :])
    _store(DR, base, n, _dot(tl.trans(a), _load(DO, base, n, H).to(tl.bfloat16)), H)


@triton.jit
def _matrix_grad(B, R, DO, DV, DB, DA, DL, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 64)
    pos = m + i[:, None] * 64 + i[None, :]
    r = _load(R, base, n, H)
    do = _load(DO, base, n, H)
    dv = _load(DV, base, n, H)
    b = tl.load(B + base + i * H, i < n, 1.0)
    # Both R and dV contain one beta factor.
    tl.store(DB + base + i * H, tl.sum(r * dv, 1) / tl.maximum(b * b, 1.0e-30), i < n)
    tl.store(
        DA + pos,
        tl.where(
            i[:, None] >= i[None, :],
            _dot(do.to(tl.bfloat16), tl.trans(r).to(tl.bfloat16)) * 0.125,
            0.0,
        ),
    )
    tl.store(
        DL + pos,
        tl.where(
            i[:, None] > i[None, :],
            -_dot(dv.to(tl.bfloat16), tl.trans(r).to(tl.bfloat16)),
            0.0,
        ),
    )


@triton.jit
def _state_grad(Q, K, C, S, DS, R, DO, DV, DQ, DK, DG, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 64)
    col = tl.program_id(2) * 32 + tl.arange(0, 32)
    off = (base + i[:, None] * H) * 64 + col[None, :]
    pos = m + col[:, None] * 64 + i[None, :]
    s = tl.load(S + pos)
    ds = tl.load(DS + pos)
    r = _load(R, base, n, H)
    do = _load(DO, base, n, H)
    dv = _load(DV, base, n, H)
    g = tl.load(C + off, i[:, None] < n, 0.0).to(tl.float32)
    last = tl.load(C + (base + (n - 1) * H) * 64 + col)
    dq = _dot(do.to(tl.bfloat16), tl.trans(s)) * tl.exp2(g) * 0.125
    dk0 = -_dot(dv.to(tl.bfloat16), tl.trans(s)) * tl.exp2(g)
    dk1 = _dot(r.to(tl.bfloat16), tl.trans(ds)) * tl.exp2(last[None, :] - g)
    q = tl.load(Q + off, i[:, None] < n, 0.0).to(tl.float32)
    k = tl.load(K + off, i[:, None] < n, 0.0).to(tl.float32)
    boundary = tl.sum(s.to(tl.float32) * ds.to(tl.float32), 1) * tl.exp2(last) + tl.sum(
        k * dk1, 0
    )
    dg = (
        dq * q + (dk0 - dk1) * k + tl.where(i[:, None] == n - 1, boundary[None, :], 0.0)
    )
    tl.store(DQ + off, dq, i[:, None] < n)
    tl.store(DK + off, dk0 + dk1, i[:, None] < n)
    tl.store(DG + off, dg, i[:, None] < n)


@triton.jit
def _wide_grad(Q, K, C, DA, DL, DQ, DK, DG, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 16)
    for block in range(4):
        r = block * 16 + i
        for part in range(4):
            d = part * 16 + i
            off = (base + r[:, None] * H) * 64 + d[None, :]
            q = tl.load(Q + off, r[:, None] < n, 0.0).to(tl.float32)
            k = tl.load(K + off, r[:, None] < n, 0.0).to(tl.float32)
            g = tl.load(C + off, r[:, None] < n, 0.0)
            dq = tl.full((16, 16), 0.0, tl.float32)
            dk0 = tl.full((16, 16), 0.0, tl.float32)
            dk1 = tl.full((16, 16), 0.0, tl.float32)
            for j in range(4):
                col = j * 16 + i
                pp = (base + col[:, None] * H) * 64 + d[None, :]
                kj = tl.load(K + pp, col[:, None] < n, 0.0).to(tl.float32)
                qj = tl.load(Q + pp, col[:, None] < n, 0.0).to(tl.float32)
                gj = tl.load(C + pp, col[:, None] < n, 0.0)
                delta = g[:, None, :] - gj[None, :, :]
                pos = m + r[:, None] * 64 + col[None, :]
                rev = m + col[None, :] * 64 + r[:, None]
                right = kj[None, :, :] * tl.exp2(tl.minimum(delta, 0.0))
                dq += tl.sum(tl.load(DA + pos)[:, :, None] * right, 1)
                dk0 += tl.sum(tl.load(DL + pos)[:, :, None] * right, 1)
                left = (
                    tl.load(DA + rev)[:, :, None] * qj[None, :, :]
                    + tl.load(DL + rev)[:, :, None] * kj[None, :, :]
                )
                dk1 += tl.sum(left * tl.exp2(tl.minimum(-delta, 0.0)), 1)
            tl.store(
                DQ + off, tl.load(DQ + off, r[:, None] < n, 0.0) + dq, r[:, None] < n
            )
            tl.store(
                DK + off,
                tl.load(DK + off, r[:, None] < n, 0.0) + dk0 + dk1,
                r[:, None] < n,
            )
            tl.store(
                DG + off,
                tl.load(DG + off, r[:, None] < n, 0.0) + q * dq + k * (dk0 - dk1),
                r[:, None] < n,
            )


@triton.jit
def _intra_grad(Q, K, C, DA, DL, DQ, DK, DG, Chunks, H: tl.constexpr):
    base, n, m = _layout(Chunks, H)
    i = tl.arange(0, 64)
    col = tl.arange(0, 64)
    off = (base + i[:, None] * H) * 64 + col[None, :]
    last = tl.load(C + (base + (n - 1) * H) * 64 + col)
    # DA and DL are already triangular. For a span of at most 180 bits
    # the midpoint bounds each factor by 2^90, and every nonzero pair
    # has product <= 1. Larger spans use direct causal differences.
    if tl.min(last, 0) < -180.0:
        _wide_grad(Q, K, C, DA, DL, DQ, DK, DG, Chunks, H)
    else:
        pos = m + i[:, None] * 64 + i[None, :]
        da = tl.load(DA + pos).to(tl.float32)
        dl = tl.load(DL + pos).to(tl.float32)
        q = tl.load(Q + off, i[:, None] < n, 0.0).to(tl.float32)
        k = tl.load(K + off, i[:, None] < n, 0.0).to(tl.float32)
        diff = (
            tl.load(C + off, i[:, None] < n, 0.0).to(tl.float32) - last[None, :] * 0.5
        )
        left = tl.exp2(diff)
        right = tl.exp2(-diff)
        right_k = _bf16(k * right)
        dq = _dot(da.to(tl.bfloat16), right_k) * left
        dk0 = _dot(dl.to(tl.bfloat16), right_k) * left
        dk1 = _dot(tl.trans(da).to(tl.bfloat16), _bf16(q * left))
        dk1 = _dot(tl.trans(dl).to(tl.bfloat16), _bf16(k * left), dk1) * right
        tl.store(
            DQ + off,
            tl.load(DQ + off, i[:, None] < n, 0.0).to(tl.float32) + dq,
            i[:, None] < n,
        )
        tl.store(
            DK + off,
            tl.load(DK + off, i[:, None] < n, 0.0).to(tl.float32) + dk0 + dk1,
            i[:, None] < n,
        )
        tl.store(
            DG + off,
            tl.load(DG + off, i[:, None] < n, 0.0).to(tl.float32)
            + dq * q
            + (dk0 - dk1) * k,
            i[:, None] < n,
        )


@triton.jit
def _norm_grad(X, DX, OUT, base, n, H: tl.constexpr):
    x = _load(X, base, n, H)
    dx = _load(DX, base, n, H)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) + 1.0e-6)
    y = x * inv[:, None]
    _store(OUT, base, n, (dx - y * tl.sum(y * dx, 1)[:, None]) * inv[:, None], H)


@triton.jit
def _finish(Q, K, DQ, DK, OQ, OK, N):
    base = tl.program_id(0) * 64
    _norm_grad(Q, DQ, OQ, base, N - base, 1)
    _norm_grad(K, DK, OK, base, N - base, 1)


def _forward_state(k, c, v, b, p, s, r, chunks, offsets, h):
    w, u, e = [torch.empty_like(v) for _ in range(3)]
    _wy[(len(chunks), h)](k, c, v, b, p, w, u, e, chunks, h)
    _scan[(len(offsets) - 1, h)](
        e, c, u, w, s, r, None, None, None, chunks, offsets, h, False
    )


class _ChunkKDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, b, chunks, offsets, keep):
        h = q.shape[1]
        grid = (len(chunks), h)
        qn, kn = torch.empty_like(q), torch.empty_like(k)
        c = torch.empty_like(g)
        a, p, s = [q.new_empty(*grid, 64, 64) for _ in range(3)]
        a.zero_()
        lower = torch.zeros_like(p, dtype=torch.float32)
        r, out = torch.empty_like(v), torch.empty_like(v)
        rows = len(q) * h
        _normalize[(triton.cdiv(rows, 64),)](q, k, qn, kn, rows)
        _prefix[grid](g, c, chunks, h, False)
        _diagonal[(*grid, 2)](qn, kn, c, b, a, lower, chunks, h)
        _solve[(*grid, 2)](lower, chunks, h)
        _cross[grid](qn, kn, c, b, a, lower, p, chunks, h)
        _forward_state(kn, c, v, b, p, s, r, chunks, offsets, h)
        _output[grid](qn, c, a, s, r, out, chunks, h)
        ctx.save_for_backward(
            q,
            k,
            b,
            qn,
            kn,
            c,
            a,
            p,
            chunks,
            offsets,
            None if keep else v,
            s if keep else None,
            r if keep else None,
        )
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, b, qn, kn, c, a, p, chunks, offsets, v, s, r = ctx.saved_tensors
        h = q.shape[1]
        grid = (len(chunks), h)
        docs = (len(offsets) - 1, h)
        do = do.contiguous()
        if s is None:
            s = torch.empty_like(p)
            r = torch.empty_like(v)
            _forward_state(kn, c, v, b, p, s, r, chunks, offsets, h)
        ds, da, dl = [torch.empty_like(p) for _ in range(3)]
        dq, dk, dg = [torch.empty_like(c) for _ in range(3)]
        dr, dv = torch.empty_like(r), torch.empty_like(r)
        db = torch.empty_like(b)
        oq, ok = torch.empty_like(q), torch.empty_like(k)
        _dr[grid](a, do, dr, chunks, h)
        _scan[docs](kn, c, dr, p, ds, dv, qn, do, b, chunks, offsets, h, True)
        _matrix_grad[grid](b, r, do, dv, db, da, dl, chunks, h)
        _state_grad[(*grid, 2)](qn, kn, c, s, ds, r, do, dv, dq, dk, dg, chunks, h)
        _intra_grad[grid](qn, kn, c, da, dl, dq, dk, dg, chunks, h)
        rows = len(q) * h
        _finish[(triton.cdiv(rows, 64),)](q, k, dq, dk, oq, ok, rows)
        _prefix[grid](dg, dg, chunks, h, True)
        return oq, ok, dv.to(do.dtype), dg, db, None, None, None


def chunk_kda(q, k, v, g, beta, metadata, disable_recompute):
    """Normalize Q and K and apply packed KDA with sigmoid write rates.

    Decay is nonpositive. Cached prefill and decode use the stateful path.
    """
    return _ChunkKDA.apply(q, k, v, g, beta, *metadata, disable_recompute)
