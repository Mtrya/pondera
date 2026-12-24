"""Fused single-token Triton decode kernels for StaticDecoder on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_approx_exact(x):
    # Exact algebraic tanh(x) = 2 * sigmoid(2x) - 1, overflow-free for all fp32 x.
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _conv4_step_kernel(
    qkv_raw_ptr,  # [3, W] compute_dtype
    chron_conv_ptr,  # [3, 3, chron_dim] compute_dtype (or dummy)
    stack_convs_ptr,  # [S, 3, 3, stack_dim] compute_dtype (or dummy)
    conv_w_ptr,  # [4, 3, W] fp32
    out_ptr,  # [3, W] compute_dtype
    read_slot_ptr,  # [1] int64
    write_slot_ptr,  # [1] int64
    W: tl.constexpr,
    CHRON_DIM: tl.constexpr,
    STACK_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    qkv_idx = tl.program_id(0)  # 0, 1, 2
    col_start = tl.program_id(1) * BLOCK
    cols = col_start + tl.arange(0, BLOCK)
    mask = cols < W

    x = tl.load(qkv_raw_ptr + qkv_idx * W + cols, mask=mask, other=0.0)
    xf = x.to(tl.float32)

    w_base = qkv_idx * W + cols
    w0 = tl.load(conv_w_ptr + 0 * (3 * W) + w_base, mask=mask, other=0.0)
    w1 = tl.load(conv_w_ptr + 1 * (3 * W) + w_base, mask=mask, other=0.0)
    w2 = tl.load(conv_w_ptr + 2 * (3 * W) + w_base, mask=mask, other=0.0)
    w3 = tl.load(conv_w_ptr + 3 * (3 * W) + w_base, mask=mask, other=0.0)

    is_chron = mask & (cols < CHRON_DIM)
    is_stack = mask & (cols >= CHRON_DIM)

    h0 = tl.zeros([BLOCK], dtype=tl.float32)
    h1 = tl.zeros([BLOCK], dtype=tl.float32)
    h2 = tl.zeros([BLOCK], dtype=tl.float32)

    if CHRON_DIM > 0:
        c_stride_t = 3 * CHRON_DIM
        c_base = qkv_idx * CHRON_DIM + cols
        ch0 = tl.load(
            chron_conv_ptr + 0 * c_stride_t + c_base, mask=is_chron, other=0.0
        )
        ch1 = tl.load(
            chron_conv_ptr + 1 * c_stride_t + c_base, mask=is_chron, other=0.0
        )
        ch2 = tl.load(
            chron_conv_ptr + 2 * c_stride_t + c_base, mask=is_chron, other=0.0
        )
        h0 = tl.where(is_chron, ch0.to(tl.float32), h0)
        h1 = tl.where(is_chron, ch1.to(tl.float32), h1)
        h2 = tl.where(is_chron, ch2.to(tl.float32), h2)
        tl.store(chron_conv_ptr + 0 * c_stride_t + c_base, ch1, mask=is_chron)
        tl.store(chron_conv_ptr + 1 * c_stride_t + c_base, ch2, mask=is_chron)
        tl.store(chron_conv_ptr + 2 * c_stride_t + c_base, x, mask=is_chron)

    if STACK_DIM > 0:
        r_slot = tl.load(read_slot_ptr)
        w_slot = tl.load(write_slot_ptr)
        s_stride_t = 3 * STACK_DIM
        s_stride_slot = 3 * s_stride_t
        s_cols = cols - CHRON_DIM
        r_base = r_slot * s_stride_slot + qkv_idx * STACK_DIM + s_cols
        w_base_s = w_slot * s_stride_slot + qkv_idx * STACK_DIM + s_cols
        sh0 = tl.load(
            stack_convs_ptr + r_base + 0 * s_stride_t, mask=is_stack, other=0.0
        )
        sh1 = tl.load(
            stack_convs_ptr + r_base + 1 * s_stride_t, mask=is_stack, other=0.0
        )
        sh2 = tl.load(
            stack_convs_ptr + r_base + 2 * s_stride_t, mask=is_stack, other=0.0
        )
        h0 = tl.where(is_stack, sh0.to(tl.float32), h0)
        h1 = tl.where(is_stack, sh1.to(tl.float32), h1)
        h2 = tl.where(is_stack, sh2.to(tl.float32), h2)
        tl.store(stack_convs_ptr + w_base_s + 0 * s_stride_t, sh1, mask=is_stack)
        tl.store(stack_convs_ptr + w_base_s + 1 * s_stride_t, sh2, mask=is_stack)
        tl.store(stack_convs_ptr + w_base_s + 2 * s_stride_t, x, mask=is_stack)

    acc = h0 * w0 + h1 * w1 + h2 * w2 + xf * w3
    silu = acc * tl.sigmoid(acc)
    tl.store(out_ptr + qkv_idx * W + cols, silu.to(out_ptr.dtype.element_ty), mask=mask)


def kda_conv4_step(
    qkv_raw: torch.Tensor,
    chron_conv: torch.Tensor | None,
    stack_convs: torch.Tensor | None,
    conv_w: torch.Tensor,
    read_slot: torch.Tensor,
    write_slot: torch.Tensor,
    chron_dim: int,
) -> torch.Tensor:
    W = qkv_raw.shape[-1] // 3
    qkv_3w = qkv_raw.reshape(3, W)
    out = torch.empty_like(qkv_3w)
    stack_dim = W - chron_dim
    dummy = out
    grid = (3, triton.cdiv(W, 128))
    _conv4_step_kernel[grid](
        qkv_3w,
        chron_conv if chron_conv is not None else dummy,
        stack_convs if stack_convs is not None else dummy,
        conv_w,
        out,
        read_slot,
        write_slot,
        W=W,
        CHRON_DIM=chron_dim,
        STACK_DIM=stack_dim,
        BLOCK=128,
        num_warps=4,
    )
    return out


@triton.jit
def _kda_recurrence_readout_kernel(
    qkv_ptr,  # [3, H, D] compute_dtype
    beta_raw_ptr,  # [H] compute_dtype
    decay_raw_ptr,  # [H, D] compute_dtype
    gate_raw_ptr,  # [H, D] compute_dtype
    dt_bias_ptr,  # [H, D] fp32
    A_exp_ptr,  # [H] fp32
    norm_w_ptr,  # [D] fp32
    chron_state_ptr,  # [chron_heads, D, D] fp32 (or dummy)
    stack_states_ptr,  # [S, stack_heads, D, D] fp32 (or dummy)
    read_slot_ptr,  # [1] int64
    write_slot_ptr,  # [1] int64
    write_flag_ptr,  # [1] int64
    out_ptr,  # [H, D] compute_dtype
    H: tl.constexpr,
    D: tl.constexpr,
    CHRON_HEADS: tl.constexpr,
    STACK_HEADS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    SCALE: tl.constexpr,
    INV_D: tl.constexpr,
):
    h = tl.program_id(0)
    d = tl.arange(0, D)
    W = H * D
    h_off = h * D + d

    q = tl.load(qkv_ptr + 0 * W + h_off).to(tl.float32)
    k = tl.load(qkv_ptr + 1 * W + h_off).to(tl.float32)
    v = tl.load(qkv_ptr + 2 * W + h_off).to(tl.float32)

    out_ty = out_ptr.dtype.element_ty
    q_n = (q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)).to(out_ty).to(tl.float32)
    k_n = (k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)).to(out_ty).to(tl.float32)

    d_raw = tl.load(decay_raw_ptr + h_off).to(tl.float32)
    dt_b = tl.load(dt_bias_ptr + h_off)
    d_in = d_raw + dt_b
    softplus = tl.where(d_in > 20.0, d_in, tl.log(1.0 + tl.exp(d_in)))
    a_exp = tl.load(A_exp_ptr + h)
    g = -a_exp * softplus
    b = tl.sigmoid(tl.load(beta_raw_ptr + h).to(tl.float32))

    is_stack = h >= CHRON_HEADS
    if STACK_HEADS > 0:
        wflag = tl.load(write_flag_ptr).to(tl.float32)
        active = tl.where(is_stack, wflag, 1.0)
    else:
        active = 1.0

    decay = tl.exp(g * active)
    b_eff = b * active

    rows = d[:, None]
    cols = d[None, :]
    mat_off = rows * D + cols

    if STACK_HEADS > 0 and CHRON_HEADS > 0:
        if h < CHRON_HEADS:
            s_ptr = chron_state_ptr + h * (D * D)
            S = tl.load(s_ptr + mat_off)
            S = S * decay[:, None]
            kv = tl.sum(k_n[:, None] * S, axis=0)
            res = v - kv
            S = S + (b_eff * k_n)[:, None] * res[None, :]
            mem = tl.sum(q_n[:, None] * S, axis=0) * SCALE
            tl.store(s_ptr + mat_off, S)
        else:
            r_slot = tl.load(read_slot_ptr)
            w_slot = tl.load(write_slot_ptr)
            sh = h - CHRON_HEADS
            stride_slot = STACK_HEADS * D * D
            r_ptr = stack_states_ptr + r_slot * stride_slot + sh * (D * D)
            w_ptr = stack_states_ptr + w_slot * stride_slot + sh * (D * D)
            S = tl.load(r_ptr + mat_off)
            S = S * decay[:, None]
            kv = tl.sum(k_n[:, None] * S, axis=0)
            res = v - kv
            S = S + (b_eff * k_n)[:, None] * res[None, :]
            mem = tl.sum(q_n[:, None] * S, axis=0) * SCALE
            tl.store(w_ptr + mat_off, S)
    elif CHRON_HEADS > 0:
        s_ptr = chron_state_ptr + h * (D * D)
        S = tl.load(s_ptr + mat_off)
        S = S * decay[:, None]
        kv = tl.sum(k_n[:, None] * S, axis=0)
        res = v - kv
        S = S + (b_eff * k_n)[:, None] * res[None, :]
        mem = tl.sum(q_n[:, None] * S, axis=0) * SCALE
        tl.store(s_ptr + mat_off, S)
    else:
        r_slot = tl.load(read_slot_ptr)
        w_slot = tl.load(write_slot_ptr)
        stride_slot = STACK_HEADS * D * D
        r_ptr = stack_states_ptr + r_slot * stride_slot + h * (D * D)
        w_ptr = stack_states_ptr + w_slot * stride_slot + h * (D * D)
        S = tl.load(r_ptr + mat_off)
        S = S * decay[:, None]
        kv = tl.sum(k_n[:, None] * S, axis=0)
        res = v - kv
        S = S + (b_eff * k_n)[:, None] * res[None, :]
        mem = tl.sum(q_n[:, None] * S, axis=0) * SCALE
        tl.store(w_ptr + mat_off, S)

    # Fused readout: RMSNorm(mem.to(out_ty)) * sigmoid(gate)
    mem_r = mem.to(out_ty).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mem_r * mem_r, axis=0) * INV_D + NORM_EPS)
    norm_w = tl.load(norm_w_ptr + d)
    normed = (mem_r * inv_rms).to(out_ty).to(tl.float32) * norm_w
    gate = tl.sigmoid(tl.load(gate_raw_ptr + h_off).to(tl.float32))
    tl.store(out_ptr + h_off, (normed * gate).to(out_ty))


def kda_recurrence_readout_step(
    qkv: torch.Tensor,
    beta_raw: torch.Tensor,
    decay_raw: torch.Tensor,
    gate_raw: torch.Tensor,
    dt_bias: torch.Tensor,
    A_exp: torch.Tensor,
    norm_out_w: torch.Tensor,
    norm_out_eps: float,
    chron_state: torch.Tensor | None,
    stack_states: torch.Tensor | None,
    read_slot: torch.Tensor,
    write_slot: torch.Tensor,
    write_flag: torch.Tensor,
    num_heads: int,
    head_dim: int,
    chron_heads: int,
    stack_heads: int,
) -> torch.Tensor:
    out = torch.empty((1, num_heads * head_dim), dtype=qkv.dtype, device=qkv.device)
    dummy = dt_bias
    _kda_recurrence_readout_kernel[(num_heads,)](
        qkv,
        beta_raw,
        decay_raw,
        gate_raw,
        dt_bias,
        A_exp,
        norm_out_w,
        chron_state if chron_state is not None else dummy,
        stack_states if stack_states is not None else dummy,
        read_slot,
        write_slot,
        write_flag,
        out,
        H=num_heads,
        D=head_dim,
        CHRON_HEADS=chron_heads,
        STACK_HEADS=stack_heads,
        NORM_EPS=norm_out_eps,
        SCALE=head_dim**-0.5,
        INV_D=1.0 / head_dim,
        num_warps=4,
    )
    return out


@triton.jit
def _situ_glu_kernel(
    gate_up_ptr,  # [2 * INTERMEDIATE] compute_dtype
    out_ptr,  # [INTERMEDIATE] compute_dtype
    INTERMEDIATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < INTERMEDIATE
    g = tl.load(gate_up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gate_up_ptr + INTERMEDIATE + offs, mask=mask, other=0.0).to(tl.float32)
    res = (4.0 * _tanh_approx_exact(g * 0.25) * tl.sigmoid(g)) * (
        25.0 * _tanh_approx_exact(u * 0.04)
    )
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


def situ_glu_fused(gate_up: torch.Tensor, intermediate: int) -> torch.Tensor:
    out = torch.empty((1, intermediate), dtype=gate_up.dtype, device=gate_up.device)
    grid = (triton.cdiv(intermediate, 256),)
    _situ_glu_kernel[grid](
        gate_up, out, INTERMEDIATE=intermediate, BLOCK=256, num_warps=4
    )
    return out


@triton.jit
def _write_summary_kernel(
    a_ptr,  # [W] (residual)
    b_ptr,  # [W] (group_start, or dummy when HAS_SUB=False)
    dst_v_ptr,  # [MAX_G, W] fp32
    dst_inv_ptr,  # [MAX_G] fp32
    ROW: tl.constexpr,
    HAS_SUB: tl.constexpr,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    INV_W: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SUB:
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = a - b
    else:
        v = a
    tl.store(dst_v_ptr + ROW * W + offs, v, mask=mask)
    inv_rms = tl.rsqrt(tl.sum(v * v, axis=0) * INV_W + 1e-6)
    tl.store(dst_inv_ptr + ROW, inv_rms)


def write_summary(
    a: torch.Tensor,
    b: torch.Tensor | None,
    dst_v: torch.Tensor,
    dst_inv: torch.Tensor,
    row: int,
):
    W = dst_v.shape[1]
    BLOCK_W = triton.next_power_of_2(W)
    _write_summary_kernel[(1,)](
        a,
        b if b is not None else a,
        dst_v,
        dst_inv,
        ROW=row,
        HAS_SUB=(b is not None),
        W=W,
        BLOCK_W=BLOCK_W,
        INV_W=1.0 / W,
        num_warps=8,
    )


@triton.jit
def _depth_read_kernel(
    res_ptr,  # [W] fp32 or bf16
    gs_ptr,  # [W] (group_start, or dummy)
    src_v_ptr,  # [MAX_G, W] fp32
    src_inv_ptr,  # [MAX_G] fp32
    query_ptr,  # [W] fp32
    norm_w_ptr,  # [W] fp32 (or dummy)
    out_ptr,  # [W] (fp32 if not DO_NORM else compute_dtype)
    G: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    DO_NORM: tl.constexpr,
    NORM_EPS: tl.constexpr,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    INV_W: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    res = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(query_ptr + offs, mask=mask, other=0.0)

    # First pass: compute max score across all G (+ optional partial) sources
    max_s = -1e30
    for i in tl.static_range(G):
        v = tl.load(src_v_ptr + i * W + offs, mask=mask, other=0.0)
        inv = tl.load(src_inv_ptr + i)
        s = tl.sum(v * q, axis=0) * inv
        max_s = tl.maximum(max_s, s)

    p_v = tl.zeros([BLOCK_W], dtype=tl.float32)
    p_s = -1e30
    if HAS_PARTIAL:
        gs = tl.load(gs_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        p_v = res - gs
        p_inv = tl.rsqrt(tl.sum(p_v * p_v, axis=0) * INV_W + 1e-6)
        p_s = tl.sum(p_v * q, axis=0) * p_inv
        max_s = tl.maximum(max_s, p_s)

    # Second pass: softmax denominator
    denom = 0.0
    for i in tl.static_range(G):
        v = tl.load(src_v_ptr + i * W + offs, mask=mask, other=0.0)
        inv = tl.load(src_inv_ptr + i)
        s = tl.sum(v * q, axis=0) * inv
        denom += tl.exp(s - max_s)
    if HAS_PARTIAL:
        denom += tl.exp(p_s - max_s)

    # Third pass: accumulate residual + sum((G_total * prob - 1) * v)
    g_total = float(G + (1 if HAS_PARTIAL else 0))
    inv_denom = 1.0 / denom
    acc = res
    for i in tl.static_range(G):
        v = tl.load(src_v_ptr + i * W + offs, mask=mask, other=0.0)
        inv = tl.load(src_inv_ptr + i)
        s = tl.sum(v * q, axis=0) * inv
        w = g_total * tl.exp(s - max_s) * inv_denom - 1.0
        acc = acc + w * v
    if HAS_PARTIAL:
        w = g_total * tl.exp(p_s - max_s) * inv_denom - 1.0
        acc = acc + w * p_v

    if DO_NORM:
        inv_rms = tl.rsqrt(tl.sum(acc * acc, axis=0) * INV_W + NORM_EPS)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0)
        acc = acc * inv_rms * nw

    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def depth_read_fused(
    residual: torch.Tensor,
    group_start: torch.Tensor | None,
    src_v: torch.Tensor,
    src_inv: torch.Tensor,
    g_count: int,
    query: torch.Tensor,
    *,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    W = src_v.shape[1]
    BLOCK_W = triton.next_power_of_2(W)
    out = torch.empty((1, W), dtype=out_dtype, device=residual.device)
    _depth_read_kernel[(1,)](
        residual,
        group_start if group_start is not None else residual,
        src_v,
        src_inv,
        query,
        norm_w if norm_w is not None else query,
        out,
        G=g_count,
        HAS_PARTIAL=(group_start is not None),
        DO_NORM=(norm_w is not None),
        NORM_EPS=norm_eps,
        W=W,
        BLOCK_W=BLOCK_W,
        INV_W=1.0 / W,
        num_warps=8,
    )
    return out


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    NORM_EPS: tl.constexpr,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    INV_W: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * INV_W + NORM_EPS)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    out = x * inv_rms * w
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def rms_norm_fused(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    W = weight.shape[0]
    BLOCK_W = triton.next_power_of_2(W)
    out = torch.empty((1, W), dtype=out_dtype, device=x.device)
    _rms_norm_kernel[(1,)](
        x,
        weight,
        out,
        NORM_EPS=eps,
        W=W,
        BLOCK_W=BLOCK_W,
        INV_W=1.0 / W,
        num_warps=8,
    )
    return out


@triton.jit
def _loop_msg_pre_kernel(
    cur_ptr,  # [W] fp32
    prev_ptr,  # [M, W] fp32
    query_ptr,  # [W] fp32
    cat_out_ptr,  # [2 * W] compute_dtype
    msg_out_ptr,  # [W] fp32
    SCALE: tl.constexpr,
    M: tl.constexpr,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    INV_W: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    cur = tl.load(cur_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(query_ptr + offs, mask=mask, other=0.0)

    max_s = -1e30
    for i in tl.static_range(M):
        pv = tl.load(prev_ptr + i * W + offs, mask=mask, other=0.0)
        s = tl.sum(pv * q, axis=0) * SCALE
        max_s = tl.maximum(max_s, s)

    denom = 0.0
    for i in tl.static_range(M):
        pv = tl.load(prev_ptr + i * W + offs, mask=mask, other=0.0)
        s = tl.sum(pv * q, axis=0) * SCALE
        denom += tl.exp(s - max_s)

    inv_denom = 1.0 / denom
    msg = tl.zeros([BLOCK_W], dtype=tl.float32)
    for i in tl.static_range(M):
        pv = tl.load(prev_ptr + i * W + offs, mask=mask, other=0.0)
        s = tl.sum(pv * q, axis=0) * SCALE
        msg = msg + (tl.exp(s - max_s) * inv_denom) * pv

    cur_norm = cur * tl.rsqrt(tl.sum(cur * cur, axis=0) * INV_W + 1e-6)
    msg_norm = msg * tl.rsqrt(tl.sum(msg * msg, axis=0) * INV_W + 1e-6)

    out_ty = cat_out_ptr.dtype.element_ty
    tl.store(cat_out_ptr + offs, cur_norm.to(out_ty), mask=mask)
    tl.store(cat_out_ptr + W + offs, msg_norm.to(out_ty), mask=mask)
    tl.store(msg_out_ptr + offs, msg, mask=mask)


@triton.jit
def _loop_msg_post_kernel(
    up_ptr,  # [2 * W] compute_dtype
    bias_ptr,  # [2 * W] fp32
    cur_ptr,  # [W] fp32
    msg_ptr,  # [W] fp32
    norm_w_ptr,  # [W] fp32 (or dummy)
    out_ptr,  # [W] (fp32 or compute_dtype)
    DO_NORM: tl.constexpr,
    NORM_EPS: tl.constexpr,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    INV_W: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    f_in = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
        bias_ptr + offs, mask=mask, other=0.0
    )
    g_in = tl.load(up_ptr + W + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
        bias_ptr + W + offs, mask=mask, other=0.0
    )
    forget = _tanh_approx_exact(f_in)
    gain = _tanh_approx_exact(g_in)
    cur = tl.load(cur_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0)
    merged = (1.0 - forget) * cur + gain * msg
    if DO_NORM:
        inv_rms = tl.rsqrt(tl.sum(merged * merged, axis=0) * INV_W + NORM_EPS)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0)
        merged = merged * inv_rms * nw
    tl.store(out_ptr + offs, merged.to(out_ptr.dtype.element_ty), mask=mask)


def loop_message_fused(
    current: torch.Tensor,
    prev_norm: torch.Tensor,
    query: torch.Tensor,
    scale: float,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    gate_bias: torch.Tensor,
    compute_dtype: torch.dtype,
    *,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    M, W = prev_norm.shape
    BLOCK_W = triton.next_power_of_2(W)
    cat_buf = torch.empty((1, 2 * W), dtype=compute_dtype, device=current.device)
    msg_buf = torch.empty((1, W), dtype=torch.float32, device=current.device)
    _loop_msg_pre_kernel[(1,)](
        current,
        prev_norm,
        query,
        cat_buf,
        msg_buf,
        SCALE=scale,
        M=M,
        W=W,
        BLOCK_W=BLOCK_W,
        INV_W=1.0 / W,
        num_warps=8,
    )
    hidden = torch.nn.functional.linear(cat_buf, down_w)
    up_out = torch.nn.functional.linear(hidden, up_w)
    out_dtype = compute_dtype if norm_w is not None else torch.float32
    out = torch.empty((1, W), dtype=out_dtype, device=current.device)
    _loop_msg_post_kernel[(1,)](
        up_out,
        gate_bias,
        current,
        msg_buf,
        norm_w if norm_w is not None else gate_bias,
        out,
        DO_NORM=(norm_w is not None),
        NORM_EPS=norm_eps,
        W=W,
        BLOCK_W=BLOCK_W,
        INV_W=1.0 / W,
        num_warps=8,
    )
    return out
