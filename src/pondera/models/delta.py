"""Kimi Delta Attention with a packed kernel and an FP32 recurrence."""

import importlib.util
import math
import os
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from pondera.models.memory import HAS_FLA, RecurrentAttention
from pondera.models.softmax import RMSNorm
from pondera.models.stack_topology import StackCursor, prepare_stack_kda_prefill

HAS_TRITON = importlib.util.find_spec("triton") is not None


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
    *,
    stack_step=False,
    disable_recompute=False,
):
    """Run KDA over packed documents or a cached token."""
    cu_cpu, cu_device, chunks = prepared
    if (
        chunks is not None
        and torch.is_grad_enabled()
        and not stack_step
        and cache is None
        and not output_final_state
        and q.shape[-1] == 64
        and all(x.is_contiguous() for x in (q, k, v, g, beta))
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and g.dtype == beta.dtype == torch.float32
        and 0 < 2 * len(chunks[0]) * q.shape[1] <= 65535
    ):
        from pondera.models._chunk_kda_triton import chunk_kda

        return chunk_kda(q, k, v, g, beta, chunks, disable_recompute), None
    # FLA recurrent decode is inference-only. Keep differentiable single-step
    # stack writes on the FP32 recurrence, even on accelerators.
    if (
        HAS_FLA
        and q.device.type in ("cuda", "npu")
        and not (stack_step and torch.is_grad_enabled())
    ):
        from fla.ops.kda import chunk_kda, fused_recurrent_kda

        # Explicit stack steps use the same rounded normalized vectors as prefill.
        if stack_step:
            q, k = (_l2_normalize_fp32(x).to(x.dtype) for x in (q, k))
        incremental = stack_step or (
            not torch.is_grad_enabled()
            and (cache is not None or q.dtype == torch.float32)
        )
        options = (
            {}
            if incremental
            else {"cu_seqlens_cpu": cu_cpu, "disable_recompute": disable_recompute}
        )
        output, state = (fused_recurrent_kda if incremental else chunk_kda)(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=cache,
            output_final_state=output_final_state,
            cu_seqlens=cu_device,
            use_qk_l2norm_in_kernel=not stack_step,
            **options,
        )
        return output.squeeze(0), state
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


def _use_triton(x):
    if os.getenv("TRITON_INTERPRET") == "1":
        return HAS_TRITON
    if not HAS_TRITON or x.device.type not in ("cuda", "npu"):
        return False
    # Inference without the CUDA kernel extra stays on pure PyTorch to avoid
    # runtime Triton compilation on minimal GPU hosts.
    if x.device.type == "cuda" and not torch.is_grad_enabled() and not HAS_FLA:
        return False
    return True


def _stack_reference(inputs, plan):
    q, k, v, g, beta = inputs
    bank = [None] * plan.slots
    outputs = [None] * len(v)
    rows = plan.segments.tolist()
    tokens = plan.token_indices.tolist()
    for slot, (parent, start, stop) in enumerate(rows):
        state = bank[parent] if parent >= 0 else None
        if start == stop:
            t = tokens[start]
            outputs[t] = (
                torch.zeros_like(v[t])
                if state is None
                else (q[t].float().unsqueeze(-1) * state).sum(-2) * q.shape[-1] ** -0.5
            )
            continue
        indices = tokens[start:stop]
        result, state = delta_recurrent(*(x[indices] for x in inputs), state)
        for t, value in zip(indices, result, strict=True):
            outputs[t] = value
        if slot < plan.slots:
            bank[slot] = state
    return torch.stack(outputs).to(v.dtype), torch.stack(bank) if bank else None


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
    def __init__(self, hidden_size, num_heads, num_kv_heads, *, stack_heads=0):
        super().__init__(hidden_size, num_heads)
        self.stack_heads = stack_heads
        self.chron_heads = num_heads - stack_heads
        self.beta = nn.Linear(hidden_size, num_heads, bias=False)
        self.decay = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, hidden_size, bias=False),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, hidden_size, bias=True),
        )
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
        beta = self.beta(x).float().sigmoid()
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
        return q, k, v, decay, beta

    def _memory(self, vectors, x, prepared, cache=None, output_final_state=False):
        return delta_attention(
            *self._memory_inputs(vectors, x),
            prepared,
            cache,
            output_final_state,
        )

    def _split_memory_inputs(self, vectors, x):
        return zip(
            *(
                t.split((self.chron_heads, self.stack_heads), dim=1)
                for t in self._memory_inputs(vectors, x)
            ),
            strict=True,
        )

    def _chron_memory(
        self, inputs, prepared, state=None, save=False, *, disable_recompute=False
    ):
        if not self.chron_heads:
            return inputs[2][:, :0], None
        return delta_attention(
            *(tensor.contiguous() for tensor in inputs),
            prepared,
            state,
            save,
            disable_recompute=disable_recompute,
        )

    def _stack_read(self, q, state):
        q = _l2_normalize_fp32(q).to(q.dtype).float()
        return (q.unsqueeze(-1) * state.float()).sum(-2) * self.head_dim**-0.5

    def _stack_memory(self, inputs, plan, *, save=False):
        q, k, v, g, beta = inputs
        q, k = (_l2_normalize_fp32(x).to(x.dtype) for x in (q, k))
        run = _stack_reference
        if _use_triton(q):
            from pondera.models._stack_kda_triton import stack_kda

            run = stack_kda
        output, bank = run((q, k, v, g, beta), plan)
        if self.internals is not None and plan.read_token_indices.numel():
            name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
            self.internals.rms(
                f"{name}/stack_read_rms", output[plan.read_token_indices]
            )
        return output, bank if save else None

    def _project_stack(self, x, prepared, plan, *, save=False):
        chron_dim = self.chron_heads * self.head_dim
        chron_vectors, histories, raw_stack, weights = [], [], [], []
        for projection, conv in (
            (self.q, self.q_conv),
            (self.k, self.k_conv),
            (self.v, self.v_conv),
        ):
            chron_raw, stack_raw = projection(x).split(
                (chron_dim, self.stack_heads * self.head_dim), dim=1
            )
            if self.chron_heads:
                weight = conv.weight[:chron_dim]
                if save:
                    chron, history = conv.forward_cached(
                        chron_raw, prepared, weight=weight
                    )
                    histories.append(history)
                else:
                    chron = conv(chron_raw, prepared, weight=weight)
                chron_vectors.append(chron)
            raw_stack.append(stack_raw)
            weights.append(conv.weight[chron_dim:, 0])

        if _use_triton(x):
            from pondera.models._stack_kda_triton import stack_convolution

            stack = stack_convolution(torch.cat(raw_stack, 1), torch.cat(weights), plan)
            stacks = stack.chunk(3, dim=1)
        else:
            stacks = [
                F.silu(
                    (
                        F.pad(t.float(), (0, 0, 1, 0))[plan.conv_ancestors]
                        * w.T.float()
                    ).sum(1)
                ).to(t.dtype)
                for t, w in zip(raw_stack, weights, strict=True)
            ]
        vectors = list(stacks)
        if self.chron_heads:
            vectors = [
                torch.cat((chron, stack), dim=1)
                for chron, stack in zip(chron_vectors, stacks, strict=True)
            ]
        if save:
            raw_stack = [F.pad(t, (0, 0, 1, 0)) for t in raw_stack]
        return vectors, tuple(histories), raw_stack if save else []

    def forward(self, x, prepared, *, stack_plan=None):
        if not self.stack_heads:
            return super().forward(x, prepared)
        if not len(x):
            return self._output(x, x.reshape(0, self.num_heads, self.head_dim))
        chron_inputs, stack_inputs = self.project_memory(x, prepared, stack_plan)
        chron, _ = self._chron_memory(chron_inputs, prepared)
        stack, _ = self._stack_memory(stack_inputs, stack_plan)
        if self.internals is not None:
            name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
            self.internals.rms(f"{name}/stack_rms", stack)
            if self.chron_heads:
                self.internals.rms(f"{name}/chron_rms", chron)
        return self._output(x, torch.cat((chron, stack), dim=1))

    def project_memory(self, x, prepared, stack_plan):
        vectors, _, _ = self._project_stack(x, prepared, stack_plan)
        return tuple(self._split_memory_inputs(vectors, x))

    def checkpointed_memory(
        self,
        attention_input,
        residual,
        prepared,
        stack_plan,
        *,
        keep_stack,
        disable_recompute,
    ):
        from torch.utils.checkpoint import checkpoint

        def project(residual):
            x = attention_input(residual)
            chron, stack = self.project_memory(x, prepared, stack_plan)
            # A slice would keep the full chronological projection alive.
            if keep_stack:
                stack = tuple(t.contiguous() for t in stack)
            else:
                stack, _ = self._stack_memory(stack, stack_plan)
            return self.gate[0](x), chron, stack

        gate, inputs, stack = checkpoint(project, residual, use_reentrant=False)
        chron, _ = self._chron_memory(
            inputs, prepared, disable_recompute=disable_recompute
        )
        if keep_stack:
            stack, _ = self._stack_memory(stack, stack_plan)
        return gate, torch.cat((chron, stack), dim=1)

    def _stack_prefill(self, x, prepared, tokens, table):
        plan, cursor, retained = prepare_stack_kda_prefill(tokens, table, x.device)
        vectors, histories, raw_stack = self._project_stack(
            x, prepared, plan, save=True
        )
        chron_inputs, stack_inputs = self._split_memory_inputs(vectors, x)
        chron, chron_state = self._chron_memory(chron_inputs, prepared, save=True)
        stack, states = self._stack_memory(stack_inputs, plan, save=True)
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
            {tip: frames[tip] for tip in cursor.frames},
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
        # Each path supplies its own history. Once selected, the depthwise
        # convolution is independent across channels, including at the split.
        if stack_state is None:
            stack_histories = (x.new_zeros(3, self.stack_heads * self.head_dim),) * 3
        histories = stack_histories
        if self.chron_heads:
            histories = tuple(
                torch.cat((chron, stack.to(chron.dtype)), dim=1)
                for chron, stack in zip(chron_histories, stack_histories, strict=True)
            )
        vectors, tails = self._project_cached(x, prepared, histories)
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        vectors = tuple(v.to(dtype) for v in vectors)
        chron_tails = tuple(t[:, :chron_dim] for t in tails)
        stack_tails = tuple(t[:, chron_dim:] for t in tails)
        chron_inputs, stack_inputs = self._split_memory_inputs(vectors, x)
        chron, chron_state = self._chron_memory(
            chron_inputs, prepared, chron_state, save=True
        )
        stack_inputs = tuple(t.contiguous() for t in stack_inputs)
        if write:
            stack, state = delta_attention(
                *stack_inputs,
                prepared,
                stack_state,
                output_final_state=True,
                stack_step=True,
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
        return self.readout(self.gate[0](x), memory)

    def readout(self, gate, memory):
        gate = self.gate[1](gate).view_as(memory)
        if (
            memory.device.type == "npu"
            and self.internals is None
            and self.head_dim <= 256
            and memory.dtype == gate.dtype == torch.bfloat16
            and self.norm_output.weight.dtype == torch.float32
            and torch.is_autocast_enabled("npu")
            and torch.get_autocast_dtype("npu") == torch.bfloat16
            and memory.is_contiguous()
            and gate.is_contiguous()
            and memory.numel()
        ):
            from pondera.models._gates_triton import GatedNorm

            return self.o(
                GatedNorm.apply(
                    memory, gate, self.norm_output.weight, self.norm_output.eps
                ).flatten(1)
            )
        gate = gate.sigmoid()
        if self.internals is not None:
            name = f"kda/{self.internals_name}/pass{self.internals.pass_index}"
            self.internals.mean(f"{name}/gate", gate)
            if self.stack_heads:
                self.internals.mean(f"{name}/stack_gate", gate[:, self.chron_heads :])
                if self.chron_heads:
                    self.internals.mean(
                        f"{name}/chron_gate", gate[:, : self.chron_heads]
                    )
        return self.o((self.norm_output(memory) * gate).flatten(1))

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
            return None, None, None
        return super()._prepare_cached(x, cache)
