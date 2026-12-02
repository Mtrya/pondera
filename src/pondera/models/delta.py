"""Kimi Delta Attention with a packed kernel and an FP32 recurrence."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from pondera.models.memory import RecurrentAttention, convolution_step
from pondera.models.softmax import RMSNorm
from pondera.models.stack_topology import StackCursor, prepare_stack_kda_prefill


def delta_recurrent(q, k, v, g, beta, initial_state=None):
    """One document, [T,H,D] vectors and fp32 [H,D,D] memory."""
    q, k, v, g, beta = (tensor.float() for tensor in (q, k, v, g, beta))
    state = (
        q.new_zeros(q.shape[1], q.shape[2], v.shape[2])
        if initial_state is None
        else initial_state.float()
    )
    outputs = []
    scale = q.shape[-1] ** -0.5
    for index in range(q.shape[0]):
        state = state * g[index].exp().unsqueeze(-1)
        residual = v[index] - (k[index].unsqueeze(-1) * state).sum(-2)
        state = state + (beta[index, :, None] * k[index]).unsqueeze(
            -1
        ) * residual.unsqueeze(-2)
        outputs.append((q[index].unsqueeze(-1) * state).sum(-2) * scale)
    return torch.stack(outputs), state


def _l2_normalize_fp32(tensor):
    return tensor.float() * torch.rsqrt(
        tensor.float().square().sum(-1, keepdim=True) + 1e-6
    )


def delta_attention(
    q,
    k,
    v,
    g,
    beta,
    prepared,
    cache=None,
    output_final_state=False,
    normalize_qk=True,
    incremental=None,
):
    """Run KDA over packed documents or a cached token."""
    cu_cpu, cu_device = prepared
    if q.device.type in ("cuda", "npu"):
        from fla.ops.kda import chunk_kda, fused_recurrent_kda

        if incremental is None:
            incremental = not torch.is_grad_enabled() and (
                cache is not None or q.dtype == torch.float32
            )
        options = {} if incremental else {"cu_seqlens_cpu": cu_cpu}
        output, state = (fused_recurrent_kda if incremental else chunk_kda)(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=cache,
            output_final_state=output_final_state,
            cu_seqlens=cu_device,
            use_qk_l2norm_in_kernel=normalize_qk,
            **options,
        )
        return output.squeeze(0), state
    if normalize_qk:
        q, k = (_l2_normalize_fp32(tensor).to(tensor.dtype) for tensor in (q, k))
    outputs, states = [], []
    for index, (start, stop) in enumerate(
        zip(cu_cpu[:-1].tolist(), cu_cpu[1:].tolist())
    ):
        output, state = delta_recurrent(
            q[start:stop],
            k[start:stop],
            v[start:stop],
            g[start:stop],
            beta[start:stop],
            None if cache is None else cache[index],
        )
        outputs.append(output)
        states.append(state)
    return torch.cat(outputs).to(v.dtype), torch.stack(
        states
    ) if output_final_state else None


class _StackStateRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_reads, bank, groups, scale):
        ctx.save_for_backward(q_reads, bank)
        ctx.groups, ctx.scale = groups, scale
        out = torch.empty_like(q_reads)
        offset = 0
        with torch.autocast(device_type=q_reads.device.type, enabled=False):
            for tokens, segment in groups:
                rows = slice(offset, offset + len(tokens))
                q = q_reads[rows]
                if isinstance(segment, int):
                    read = torch.einsum("nhd,hdv->nhv", q, bank[segment])
                else:
                    read = torch.einsum(
                        "nhd,nhdv->nhv", q, bank.index_select(0, segment)
                    )
                out[rows] = read.mul_(scale)
                offset = rows.stop
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q_reads, bank = ctx.saved_tensors
        dq = torch.empty_like(q_reads)
        d_bank = torch.zeros_like(bank)
        offset = 0
        with torch.autocast(device_type=q_reads.device.type, enabled=False):
            for tokens, segment in ctx.groups:
                rows = slice(offset, offset + len(tokens))
                q, grad = q_reads[rows], dout[rows]
                if isinstance(segment, int):
                    dq[rows] = torch.einsum("nhv,hdv->nhd", grad, bank[segment]).mul_(
                        ctx.scale
                    )
                    d_bank[segment].add_(
                        torch.einsum("nhd,nhv->hdv", q, grad), alpha=ctx.scale
                    )
                else:
                    state = bank.index_select(0, segment)
                    dq[rows] = torch.einsum("nhv,nhdv->nhd", grad, state).mul_(
                        ctx.scale
                    )
                    del state
                    d_bank.index_add_(
                        0,
                        segment,
                        torch.einsum("nhd,nhv->nhdv", q, grad).mul_(ctx.scale),
                    )
                offset = rows.stop
        return dq, d_bank, None, None


@dataclass(frozen=True)
class StackKdaCache:
    position: int
    cursor: StackCursor
    root_frame: tuple
    frame_states: dict[int, tuple]
    final_frame: tuple | None

    def active_states(self):
        states = {self.cursor.root: self.root_frame, **self.frame_states}
        if self.final_frame is not None:
            states[self.cursor.final_tip] = self.final_frame
        return states


class KimiDeltaAttention(RecurrentAttention):
    def __init__(
        self,
        hidden_size,
        num_heads,
        num_kv_heads,
        *,
        readout_gate=False,
        signed_beta=False,
        stack_heads=0,
    ):
        super().__init__(hidden_size, num_heads)
        self.stack_heads = stack_heads
        self.chron_heads = num_heads - stack_heads
        self.signed_beta = signed_beta
        self.beta = nn.Linear(hidden_size, num_heads, bias=False)
        self.decay = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, hidden_size, bias=False),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, hidden_size, bias=True),
        )
        if readout_gate:
            self.readout_static = nn.Parameter(torch.ones(hidden_size))
            self.readout_gate = nn.Sequential(
                nn.Linear(hidden_size, self.head_dim, bias=False),
                nn.Linear(self.head_dim, hidden_size, bias=True),
            )
            nn.init.zeros_(self.readout_gate[1].bias)
        else:
            self.readout_static = None
            self.readout_gate = None
        self.A_log = nn.Parameter(torch.empty(num_heads).uniform_(1.0, 16).log())
        dt = torch.exp(
            torch.empty(hidden_size).uniform_(math.log(0.001), math.log(0.1))
        )
        self.dt_bias = nn.Parameter(dt + (-torch.expm1(-dt)).log())
        self.norm_output = RMSNorm(self.head_dim, eps=1e-5)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)
        self.internals = None
        self.internals_name = "lay?"

    def _memory_inputs(self, vectors, x):
        q, k, v = (tensor.view(-1, self.num_heads, self.head_dim) for tensor in vectors)
        decay = F.softplus(self.decay(x).float() + self.dt_bias).view_as(q)
        decay = -self.A_log.exp()[None, :, None] * decay
        beta = self.beta(x).float()
        if self.signed_beta:
            beta = 2.0 * (beta * (2.0 / 3.0) - math.log(3.0)).sigmoid()
        else:
            beta = beta.sigmoid()
        readout_gain = None
        if self.readout_gate is not None:
            q_norm = _l2_normalize_fp32(q)
            k = _l2_normalize_fp32(k).to(k.dtype)
            readout_gain = self.readout_static.float().view(
                1, self.num_heads, self.head_dim
            ) * (2.0 * self.readout_gate(x).float().sigmoid().view_as(q))
            q = (q_norm * readout_gain).to(q.dtype)
        if self.internals is not None:
            name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
            retention = decay.exp()
            self.internals.mean(f"{name}/beta", beta)
            self.internals.mean(f"{name}/retention", retention)
            if self.stack_heads:
                self.internals.mean(f"{name}/stack_beta", beta[:, self.chron_heads :])
                self.internals.mean(
                    f"{name}/stack_retention", retention[:, self.chron_heads :]
                )
                if self.chron_heads:
                    self.internals.mean(
                        f"{name}/chron_beta", beta[:, : self.chron_heads]
                    )
                    self.internals.mean(
                        f"{name}/chron_retention", retention[:, : self.chron_heads]
                    )
            if self.signed_beta:
                self.internals.mean(f"{name}/beta_gt_1", (beta > 1.0).float())
            if readout_gain is not None:
                self.internals.mean(f"{name}/readout_gain", readout_gain)
        return q, k, v, decay, beta

    def _memory(self, vectors, x, prepared, cache=None, output_final_state=False):
        return delta_attention(
            *self._memory_inputs(vectors, x),
            prepared,
            cache,
            output_final_state,
            normalize_qk=self.readout_gate is None,
        )

    def _chron_memory(self, inputs, prepared, state=None, save=False):
        if not self.chron_heads:
            return inputs[2][:, :0], None
        return delta_attention(
            *(tensor[:, : self.chron_heads].contiguous() for tensor in inputs),
            prepared,
            state,
            save,
            normalize_qk=self.readout_gate is None,
        )

    def _stack_read_query(self, q):
        if self.readout_gate is None:
            q = _l2_normalize_fp32(q).to(q.dtype)
        return q.float()

    def _stack_read(self, q, state):
        q = self._stack_read_query(q)
        return (q.unsqueeze(-1) * state.float()).sum(-2) * self.head_dim**-0.5

    def _stack_memory(self, inputs, plan, *, save=False):
        q, _, v, _, _ = inputs
        states, indices, pieces = [], [], []
        for wave in plan.waves:
            initial = (
                states[-1].index_select(0, wave.parent_local_ids) if states else None
            )
            output, state = delta_attention(
                *(tensor.index_select(0, wave.token_indices) for tensor in inputs),
                (wave.cu_cpu, wave.cu_device),
                initial,
                output_final_state=True,
                normalize_qk=self.readout_gate is None,
                incremental=not torch.is_grad_enabled() and q.dtype == torch.float32,
            )
            indices.append(wave.token_indices)
            pieces.append(output)
            states.append(state)

        reads = plan.read_token_indices
        all_states = torch.cat(states) if states and (save or reads.numel()) else None
        if reads.numel():
            q_reads = self._stack_read_query(q.index_select(0, reads))
            output = _StackStateRead.apply(
                q_reads,
                all_states.float(),
                plan.hot_reads + plan.cold_reads,
                self.head_dim**-0.5,
            ).to(v.dtype)
            if self.internals is not None:
                name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
                self.internals.rms(f"{name}/stack_read_rms", output)
            indices.append(reads)
            pieces.append(output)
        zero_reads = plan.zero_read_token_indices
        if zero_reads.numel():
            indices.append(zero_reads)
            pieces.append(v.new_zeros((len(zero_reads), *v.shape[1:])))
        output = v.new_empty(v.shape)
        if indices:
            output = output.index_copy(0, torch.cat(indices), torch.cat(pieces))
        return output, all_states

    def _project_stack(self, x, prepared, plan, *, save=False):
        chron_dim = self.chron_heads * self.head_dim
        vectors, histories, raw_stack = [], [], []
        for projection, conv in (
            (self.q, self.q_conv),
            (self.k, self.k_conv),
            (self.v, self.v_conv),
        ):
            raw = projection(x)
            if self.chron_heads:
                weight = conv.weight[:chron_dim]
                if save:
                    chron, history = conv.forward_cached(
                        raw[:, :chron_dim], prepared, weight=weight
                    )
                    histories.append(history)
                else:
                    chron = conv(raw[:, :chron_dim], prepared, weight=weight)
            raw = F.pad(raw[:, chron_dim:], (0, 0, 1, 0))
            taps = raw[plan.conv_ancestors]
            weight = conv.weight[chron_dim:, 0].T
            stack = F.silu((taps * weight).sum(dim=1)).to(raw.dtype)
            vectors.append(
                torch.cat((chron, stack), dim=-1) if self.chron_heads else stack
            )
            if save:
                raw_stack.append(raw)
        return vectors, tuple(histories), raw_stack

    def forward(self, x, prepared, *, stack_plan=None):
        if not self.stack_heads:
            return super().forward(x, prepared)
        if not len(x):
            return self._output(x, x.reshape(0, self.num_heads, self.head_dim))
        vectors, _, _ = self._project_stack(x, prepared, stack_plan)
        inputs = self._memory_inputs(vectors, x)
        chron, _ = self._chron_memory(inputs, prepared)
        stack, _ = self._stack_memory(
            tuple(tensor[:, self.chron_heads :] for tensor in inputs), stack_plan
        )
        if self.internals is not None:
            name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
            self.internals.rms(f"{name}/stack_rms", stack)
            if self.chron_heads:
                self.internals.rms(f"{name}/chron_rms", chron)
        return self._output(x, torch.cat((chron, stack), dim=1))

    def _stack_prefill(self, x, prepared, tokens, table):
        plan, cursor, retained = prepare_stack_kda_prefill(tokens, table, x.device)
        vectors, histories, raw_stack = self._project_stack(
            x, prepared, plan, save=True
        )
        inputs = self._memory_inputs(vectors, x)
        chron, chron_state = self._chron_memory(inputs, prepared, save=True)
        stack, states = self._stack_memory(
            tuple(tensor[:, self.chron_heads :] for tensor in inputs), plan, save=True
        )
        frames = {}
        for tip, segment in retained:
            taps = plan.conv_ancestors[tip, 1:]
            frames[tip] = (
                states[segment : segment + 1].clone(),
                tuple(raw.index_select(0, taps) for raw in raw_stack),
            )
        chron_cache = (chron_state, histories) if self.chron_heads else None
        return torch.cat((chron, stack), dim=1), (
            chron_cache,
            self._stack_cache(cursor, len(tokens), frames),
        )

    @staticmethod
    def _stack_cache(cursor, position, frames):
        return StackKdaCache(
            position,
            cursor,
            frames[cursor.root],
            {frame[-1]: frames[frame[-1]] for frame in cursor.frames if frame},
            frames[cursor.final_tip] if cursor.final else None,
        )

    def _stack_step(self, x, prepared, cache, token, table):
        chron_cache, stack_cache = cache
        cursor = stack_cache.cursor.copy()
        position = stack_cache.position
        parent, write = cursor.consume(position, table[int(token)])
        frames = stack_cache.active_states()
        stack_state, stack_histories = frames.get(parent, (None, (None, None, None)))
        chron_state, chron_histories = chron_cache or (None, (None, None, None))
        chron_dim = self.chron_heads * self.head_dim
        vectors, chron_tails, stack_tails = [], [], []
        for projection, conv, chron_history, stack_history in zip(
            (self.q, self.k, self.v),
            (self.q_conv, self.k_conv, self.v_conv),
            chron_histories,
            stack_histories,
            strict=True,
        ):
            raw = projection(x)
            if self.chron_heads:
                chron, tail = convolution_step(
                    raw[:, :chron_dim], conv.weight[:chron_dim], chron_history
                )
                chron_tails.append(tail)
            if stack_history is None:
                stack_history = raw.new_zeros(3, self.stack_heads * self.head_dim)
            stack, tail = convolution_step(
                raw[:, chron_dim:], conv.weight[chron_dim:], stack_history
            )
            stack_tails.append(tail)
            vectors.append(
                (torch.cat((chron, stack), dim=-1) if self.chron_heads else stack).to(
                    raw.dtype
                )
            )
        inputs = self._memory_inputs(vectors, x)
        chron, chron_state = self._chron_memory(
            inputs, prepared, chron_state, save=True
        )
        stack_inputs = tuple(
            tensor[:, self.chron_heads :].contiguous() for tensor in inputs
        )
        if write:
            stack, state = delta_attention(
                *stack_inputs,
                prepared,
                stack_state,
                output_final_state=True,
                normalize_qk=self.readout_gate is None,
            )
            frames[position] = state, tuple(stack_tails)
        elif stack_state is None:
            stack = torch.zeros_like(stack_inputs[2])
        else:
            stack = self._stack_read(stack_inputs[0], stack_state).to(
                stack_inputs[2].dtype
            )
        chron_cache = (chron_state, tuple(chron_tails)) if self.chron_heads else None
        return torch.cat((chron, stack), dim=1), (
            chron_cache,
            self._stack_cache(cursor, position + 1, frames),
        )

    def forward_cached(
        self, x, cu_seqlens, cache=None, *, host_tokens=None, table=None
    ):
        if not self.stack_heads:
            return super().forward_cached(x, cu_seqlens, cache)
        if len(cu_seqlens) != 2 or not len(x):
            raise ValueError("Cached decoding requires one nonempty document")
        if host_tokens is None or len(x) != len(host_tokens):
            raise ValueError("Expected one host token per input token")
        if cache is not None and len(x) != 1:
            raise ValueError("Cached memory decoding consumes one new token")
        prepared = self._prepare_cached(x, cache)
        if cache is None:
            memory, cache = self._stack_prefill(x, prepared, host_tokens, table)
        else:
            memory, cache = self._stack_step(x, prepared, cache, host_tokens[0], table)
        return self._output(x, memory), cache

    def _output(self, x, memory):
        gate = self.gate(x).view_as(memory).sigmoid()
        if self.internals is not None:
            name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
            self.internals.mean(f"{name}/gate", gate)
            if self.stack_heads:
                self.internals.mean(f"{name}/stack_gate", gate[:, self.chron_heads :])
                if self.chron_heads:
                    self.internals.mean(
                        f"{name}/chron_gate", gate[:, : self.chron_heads]
                    )
        return self.o((self.norm_output(memory) * gate).reshape_as(x))

    def _project_cached(self, x, prepared, histories):
        if (
            x.device.type != "npu"
            or torch.is_grad_enabled()
            or any(history is None for history in histories)
        ):
            return super()._project_cached(x, prepared, histories)

        from pondera.models.short_conv_npu import short_convolution_step

        projections = self.q(x), self.k(x), self.v(x)
        weights = self.q_conv.weight, self.k_conv.weight, self.v_conv.weight
        fused = short_convolution_step(projections, weights, histories)
        if fused is not None:
            return fused
        return self._convolve_cached(projections, prepared, histories)

    def _prepare_cached(self, x, cache):
        if cache is not None and x.device.type == "npu" and not torch.is_grad_enabled():
            # One sequence of one token uses the batched recurrent kernel.
            return None, None
        return super()._prepare_cached(x, cache)
