"""Static-cache, fixed-shape single-token decoder for PonderaModel inference."""

import importlib.util
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from pondera.models.block_attn_res import summarize
from pondera.models.delta import KimiDeltaAttention, _l2_normalize_fp32
from pondera.models.move_head import FactorizedMoveHead
from pondera.models.navigation import BranchEntries
from pondera.models.softmax import situ_glu
from pondera.models.stack_topology import StackCursor

_HAS_TRITON = importlib.util.find_spec("triton") is not None

# Reserved slot indices in static stack / navigation banks:
# slot 0 is permanently zeroed (empty state / inactive read);
# slot 1 is a discard sink written on read-only / non-retained steps.
_ZERO_SLOT = 0
_SINK_SLOT = 1
_FIRST_LIVE_SLOT = 2


class _SlotPool:
    """Fixed-capacity slot allocator mapping live token positions to bank rows."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.token_to_slot: dict[int, int] = {}
        self.free_slots: list[int] = list(range(capacity - 1, _FIRST_LIVE_SLOT - 1, -1))

    def reset(self, capacity: int | None = None):
        if capacity is not None:
            self.capacity = capacity
        self.token_to_slot.clear()
        self.free_slots = list(range(self.capacity - 1, _FIRST_LIVE_SLOT - 1, -1))

    def grow(self, new_capacity: int):
        if new_capacity <= self.capacity:
            return
        self.free_slots.extend(range(new_capacity - 1, self.capacity - 1, -1))
        self.capacity = new_capacity

    def alloc(self, token_pos: int) -> int:
        slot = self.free_slots.pop()
        self.token_to_slot[token_pos] = slot
        return slot

    def recycle(self, live_tokens: set[int]):
        for tok in list(self.token_to_slot):
            if tok not in live_tokens:
                self.free_slots.append(self.token_to_slot.pop(tok))

    def needs_growth(self) -> bool:
        return not self.free_slots


class _StackTracker:
    """Tracks shared KDA stack-head cursor and slot assignments across all KDA layers."""

    def __init__(self, table, capacity: int):
        self.table = table
        self.cursor = StackCursor()
        self.position = 0
        self.pool = _SlotPool(capacity)

    def _live_tokens(self) -> set[int]:
        live = set(self.cursor.frames)
        if self.cursor.root >= 0:
            live.add(self.cursor.root)
        if self.cursor.final and self.cursor.final_tip >= 0:
            live.add(self.cursor.final_tip)
        return live

    def step(self, token_id: int) -> tuple[int, int, int]:
        pos = self.position
        self.position += 1
        parent, write = self.cursor.consume(pos, self.table[int(token_id)])
        read_slot = self.pool.token_to_slot[parent] if parent >= 0 else _ZERO_SLOT
        if write:
            write_slot = self.pool.alloc(pos)
        else:
            write_slot = _SINK_SLOT
        self.pool.recycle(self._live_tokens())
        return read_slot, write_slot, 1 if write else 0


class _NavTracker:
    """Tracks shared NavigationRead cursor and slot assignments across all nav layers."""

    def __init__(self, table, capacity: int):
        self.table = table
        self.cursor = BranchEntries()
        self.position = 0
        self.pool = _SlotPool(capacity)

    def _live_tokens(self) -> set[int]:
        if self.cursor.final:
            return set()
        return {
            self.cursor.root,
            self.cursor.latest_move,
            *self.cursor.path,
        } - {-1}

    def step(self, token_id: int) -> tuple[int, int, int, int]:
        pos = self.position
        self.position += 1
        src0, src1 = self.cursor.consume(pos, self.table[int(token_id)])
        if src0 >= 0:
            active = 1
            r0 = self.pool.token_to_slot[src0]
            r1 = self.pool.token_to_slot[src1]
        else:
            active = 0
            r0 = _ZERO_SLOT
            r1 = _ZERO_SLOT
        live = self._live_tokens()
        write_slot = self.pool.alloc(pos) if pos in live else _SINK_SLOT
        self.pool.recycle(live)
        return active, r0, r1, write_slot


@dataclass(frozen=True)
class _PackedKda:
    in_proj: torch.Tensor  # [3*W + H + 2*D, W] compute_dtype
    conv_w: torch.Tensor  # [4, 3, W] float32
    decay_w1: torch.Tensor  # [W, D] compute_dtype
    gate_w1: torch.Tensor  # [W, D] compute_dtype
    gate_b1: torch.Tensor  # [W] compute_dtype
    o_w: torch.Tensor  # [W, W] compute_dtype
    A_exp: torch.Tensor  # [H, 1] float32
    dt_bias: torch.Tensor  # [W] float32
    norm_out_w: torch.Tensor  # [D] float32
    norm_out_eps: float
    num_heads: int
    head_dim: int
    chron_heads: int
    stack_heads: int


@dataclass(frozen=True)
class _PackedSoftmax:
    qkv_w: torch.Tensor  # [W + 2*kv_dim, W] compute_dtype
    o_w: torch.Tensor  # [W, W] compute_dtype
    num_heads: int
    num_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class _PackedBlock:
    norm_attn_w: torch.Tensor  # [W] float32
    norm_attn_eps: float
    norm_ffn_w: torch.Tensor  # [W] float32
    norm_ffn_eps: float
    gate_up_w: torch.Tensor  # [2*I, W] compute_dtype
    down_w: torch.Tensor  # [W, I] compute_dtype
    intermediate: int
    kda: _PackedKda | None
    softmax: _PackedSoftmax | None


@dataclass(frozen=True)
class _PackedLoopMsg:
    query: torch.Tensor  # [W] float32
    scale: float
    down_w: torch.Tensor  # [R, 2*W] compute_dtype
    up_w: torch.Tensor  # [2*W, R] compute_dtype
    gate_bias: torch.Tensor  # [2*W] float32


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(
        x.dtype
    ) * weight


def _depth_read(
    residual: torch.Tensor,
    sources: list[tuple[torch.Tensor, torch.Tensor]],
    query: torch.Tensor,
) -> torch.Tensor:
    values = torch.cat([v for v, _ in sources], dim=0)  # [G, W] fp32
    inv_rms = torch.cat([r for _, r in sources], dim=0)  # [G] fp32
    scores = torch.mv(values, query) * inv_rms  # [G]
    probs = scores.softmax(dim=0)
    weights = len(sources) * probs - 1.0
    return residual + torch.mv(values.t(), weights).unsqueeze(0)


def _loop_message(
    current: torch.Tensor,
    prev_norm: torch.Tensor,
    msg: _PackedLoopMsg,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    scores = torch.mv(prev_norm, msg.query) * msg.scale
    probs = scores.softmax(dim=0)
    message = torch.mv(prev_norm.t(), probs).unsqueeze(0)
    cur_f = current.float()
    cur_norm = cur_f * torch.rsqrt(cur_f.square().mean(dim=-1, keepdim=True) + 1e-6)
    msg_norm = message * torch.rsqrt(message.square().mean(dim=-1, keepdim=True) + 1e-6)
    hidden = F.linear(
        torch.cat((cur_norm, msg_norm), dim=-1).to(compute_dtype), msg.down_w
    )
    forget, gain = (
        (F.linear(hidden, msg.up_w).float() + msg.gate_bias).tanh().chunk(2, dim=-1)
    )
    return ((1.0 - forget) * cur_f + gain * message).to(current.dtype)


class StaticDecoder:
    """Fixed-shape, static-buffer single-token decoder for an eval PonderaModel."""

    def __init__(
        self,
        model: nn.Module,
        *,
        dtype: torch.dtype | None = None,
        max_seq_len: int = 2048,
        max_slots: int = 128,
    ):
        self.model = model
        param = next(model.parameters())
        self.device = param.device
        self.param_dtype = param.dtype
        if dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else param.dtype
        self.dtype = dtype
        self.width = model.token_embedding.embedding_dim
        self.vocab_size = model.vocab_size
        self.max_seq_len = max_seq_len
        self.max_slots = max_slots
        self.kda_stack_heads = model.kda_stack_heads
        self.has_depth_reads = bool(model.depth_reads)
        self.has_nav = bool(model.navigation)

        with torch.inference_mode():
            self._pack_weights(model)
            self._build_layout(model)
            self._allocate_state(max_seq_len, max_slots)

        self._stack_tracker = (
            _StackTracker(model._navigation_table, max_slots)
            if self.kda_stack_heads and self.n_kda
            else None
        )
        self._nav_tracker = (
            _NavTracker(model._navigation_table, max_slots)
            if self.has_nav and self.n_nav
            else None
        )
        self._kv_pos = 0
        self._compiled_step = None
        self._graph = None
        self._compile_mode: str | None = None
        self._use_cudagraph = False
        self._use_triton = (
            _HAS_TRITON
            and self.device.type == "cuda"
            and (
                self._kda_meta is None
                or (
                    self._kda_meta.head_dim > 0
                    and (self._kda_meta.head_dim & (self._kda_meta.head_dim - 1)) == 0
                    and self._kda_meta.head_dim <= 128
                )
            )
            and self.width <= 4096
        )

    def _pack_weights(self, model):
        dt = self.dtype
        self.embed_w = model.token_embedding.weight.detach().to(dt).contiguous()
        self.final_norm_w = model.norm.weight.detach().float().contiguous()
        self.final_norm_eps = model.norm.eps
        if isinstance(model.head, FactorizedMoveHead):
            self.head_w = model.head.effective_weight().detach().to(dt).contiguous()
        else:
            self.head_w = model.head.weight.detach().to(dt).contiguous()

        self.depth_queries = [
            (read.query.detach() * read.key_gain.detach()).float().contiguous()
            for read in model.depth_reads
        ]
        self.nav_queries = {
            int(k): nav.query.detach().float().contiguous()
            for k, nav in model.navigation.items()
        }
        self.nav_scale = self.width**-0.5

        self.loop_messages: dict[str, list[_PackedLoopMsg]] = {}
        self.loop_exit_messages: dict[str, _PackedLoopMsg] = {}
        if model.loop_messages is not None:
            for key, msgs in model.loop_messages.items():
                self.loop_messages[key] = [self._pack_loop_msg(m, dt) for m in msgs]
            for key, m in model.loop_exit_messages.items():
                self.loop_exit_messages[key] = self._pack_loop_msg(m, dt)

        self.blocks: list[_PackedBlock] = []
        for block in model.blocks:
            attn = block.attention
            if isinstance(attn, KimiDeltaAttention):
                in_proj = (
                    torch.cat(
                        (
                            attn.q.weight.detach(),
                            attn.k.weight.detach(),
                            attn.v.weight.detach(),
                            attn.beta.weight.detach(),
                            attn.decay[0].weight.detach(),
                            attn.gate[0].weight.detach(),
                        ),
                        dim=0,
                    )
                    .to(dt)
                    .contiguous()
                )
                conv_w = (
                    torch.stack(
                        (
                            attn.q_conv.weight.detach().squeeze(1),
                            attn.k_conv.weight.detach().squeeze(1),
                            attn.v_conv.weight.detach().squeeze(1),
                        ),
                        dim=0,
                    )
                    .permute(2, 0, 1)
                    .float()
                    .contiguous()
                )  # [4, 3, W]
                packed_kda = _PackedKda(
                    in_proj=in_proj,
                    conv_w=conv_w,
                    decay_w1=attn.decay[1].weight.detach().to(dt).contiguous(),
                    gate_w1=attn.gate[1].weight.detach().to(dt).contiguous(),
                    gate_b1=attn.gate[1].bias.detach().to(dt).contiguous(),
                    o_w=attn.o.weight.detach().to(dt).contiguous(),
                    A_exp=attn.A_log.detach().float().exp().unsqueeze(-1).contiguous(),
                    dt_bias=attn.dt_bias.detach().float().contiguous(),
                    norm_out_w=attn.norm_output.weight.detach().float().contiguous(),
                    norm_out_eps=attn.norm_output.eps,
                    num_heads=attn.num_heads,
                    head_dim=attn.head_dim,
                    chron_heads=attn.chron_heads,
                    stack_heads=attn.stack_heads,
                )
                packed_sm = None
            else:
                qkv_w = (
                    torch.cat(
                        (
                            attn.q.weight.detach(),
                            attn.k.weight.detach(),
                            attn.v.weight.detach(),
                        ),
                        dim=0,
                    )
                    .to(dt)
                    .contiguous()
                )
                packed_sm = _PackedSoftmax(
                    qkv_w=qkv_w,
                    o_w=attn.o.weight.detach().to(dt).contiguous(),
                    num_heads=attn.num_heads,
                    num_kv_heads=attn.num_kv_heads,
                    head_dim=attn.head_dim,
                )
                packed_kda = None
            self.blocks.append(
                _PackedBlock(
                    norm_attn_w=block.norm_attention.weight.detach()
                    .float()
                    .contiguous(),
                    norm_attn_eps=block.norm_attention.eps,
                    norm_ffn_w=block.norm_ffn.weight.detach().float().contiguous(),
                    norm_ffn_eps=block.norm_ffn.eps,
                    gate_up_w=torch.cat(
                        (block.gate.weight.detach(), block.up.weight.detach()), dim=0
                    )
                    .to(dt)
                    .contiguous(),
                    down_w=block.down.weight.detach().to(dt).contiguous(),
                    intermediate=block.gate.out_features,
                    kda=packed_kda,
                    softmax=packed_sm,
                )
            )

    @staticmethod
    def _pack_loop_msg(msg, dt: torch.dtype) -> _PackedLoopMsg:
        return _PackedLoopMsg(
            query=msg.query.detach().float().contiguous(),
            scale=msg.scale,
            down_w=msg.down.weight.detach().to(dt).contiguous(),
            up_w=msg.up.weight.detach().to(dt).contiguous(),
            gate_bias=msg.gate_bias.detach().float().contiguous(),
        )

    def _build_layout(self, model):
        """Record flat execution slot indices matching PonderaModel._execute cache order."""
        self.segment_sizes = model.segment_sizes
        self.repetitions = model.repetitions
        self.block_configs = model.block_configs

        kda_idx = 0
        sm_idx = 0
        nav_idx = 0
        self._exec_slots: list[tuple[int, int, int]] = []
        self._kda_meta: _PackedKda | None = None
        self._sm_meta: _PackedSoftmax | None = None

        offset = 0
        for size, count in zip(self.segment_sizes, self.repetitions, strict=True):
            for _ in range(count):
                for local in range(size):
                    index = offset + local
                    spec = self.block_configs[index]
                    if spec.attention == "kda":
                        k_slot = kda_idx
                        s_slot = -1
                        kda_idx += 1
                        if self._kda_meta is None:
                            self._kda_meta = self.blocks[index].kda
                    else:
                        k_slot = -1
                        s_slot = sm_idx
                        sm_idx += 1
                        if self._sm_meta is None:
                            self._sm_meta = self.blocks[index].softmax
                    if spec.navigation:
                        n_slot = nav_idx
                        nav_idx += 1
                    else:
                        n_slot = -1
                    self._exec_slots.append((k_slot, s_slot, n_slot))
            offset += size

        self.n_kda = kda_idx
        self.n_softmax = sm_idx
        self.n_nav = nav_idx

    def _allocate_state(self, max_seq_len: int, max_slots: int):
        dev = self.device
        dt = self.dtype
        self.max_seq_len = max_seq_len
        self.max_slots = max_slots

        if self.n_softmax and self._sm_meta is not None:
            sm = self._sm_meta
            self.kv_k = torch.zeros(
                self.n_softmax,
                1,
                sm.num_kv_heads,
                max_seq_len,
                sm.head_dim,
                dtype=dt,
                device=dev,
            )
            self.kv_v = torch.zeros_like(self.kv_k)
            self._kv_arange = torch.arange(max_seq_len, dtype=torch.int64, device=dev)
        else:
            self.kv_k = None
            self.kv_v = None
            self._kv_arange = None

        if self.n_kda and self._kda_meta is not None:
            km = self._kda_meta
            if km.chron_heads:
                self.chron_state = torch.zeros(
                    self.n_kda,
                    km.chron_heads,
                    km.head_dim,
                    km.head_dim,
                    dtype=torch.float32,
                    device=dev,
                )
                self.chron_conv = torch.zeros(
                    self.n_kda,
                    3,
                    3,
                    km.chron_heads * km.head_dim,
                    dtype=dt,
                    device=dev,
                )
            else:
                self.chron_state = None
                self.chron_conv = None
            if km.stack_heads:
                self.stack_states = torch.zeros(
                    self.n_kda,
                    max_slots,
                    km.stack_heads,
                    km.head_dim,
                    km.head_dim,
                    dtype=torch.float32,
                    device=dev,
                )
                self.stack_convs = torch.zeros(
                    self.n_kda,
                    max_slots,
                    3,
                    3,
                    km.stack_heads * km.head_dim,
                    dtype=dt,
                    device=dev,
                )
            else:
                self.stack_states = None
                self.stack_convs = None
            self._chron_ones = torch.ones(
                km.chron_heads, dtype=torch.float32, device=dev
            )
        else:
            self.chron_state = None
            self.chron_conv = None
            self.stack_states = None
            self.stack_convs = None
            self._chron_ones = None

        if self.n_nav:
            self.nav_bank = torch.zeros(
                self.n_nav, max_slots, self.width, dtype=torch.float32, device=dev
            )
        else:
            self.nav_bank = None

        # [token_id, kv_pos, kda_read, kda_write, kda_wflag, nav_active, nav_r0, nav_r1, nav_write]
        self._meta_cpu = torch.zeros(9, dtype=torch.int64)
        self._meta_gpu = torch.zeros(9, dtype=torch.int64, device=dev)
        self._out_logits = torch.zeros(self.vocab_size, dtype=torch.float32, device=dev)
        max_groups = len(self.blocks) + len(self.segment_sizes) + 4
        self._src_v = torch.empty(
            (max_groups, self.width), dtype=torch.float32, device=dev
        )
        self._src_inv = torch.empty((max_groups,), dtype=torch.float32, device=dev)

    def _grow_kv(self, needed: int):
        new_len = self.max_seq_len
        while new_len < needed:
            new_len *= 2
        if self.kv_k is not None:
            sm = self._sm_meta
            new_k = torch.zeros(
                self.n_softmax,
                1,
                sm.num_kv_heads,
                new_len,
                sm.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            new_v = torch.zeros_like(new_k)
            if self._kv_pos > 0:
                new_k[:, :, :, : self._kv_pos] = self.kv_k[:, :, :, : self._kv_pos]
                new_v[:, :, :, : self._kv_pos] = self.kv_v[:, :, :, : self._kv_pos]
            self.kv_k = new_k
            self.kv_v = new_v
            self._kv_arange = torch.arange(
                new_len, dtype=torch.int64, device=self.device
            )
        self.max_seq_len = new_len
        self._invalidate_graph()

    def _grow_slots(self, needed: int):
        new_slots = self.max_slots
        while new_slots < needed:
            new_slots *= 2
        if self.stack_states is not None:
            km = self._kda_meta
            new_s = torch.zeros(
                self.n_kda,
                new_slots,
                km.stack_heads,
                km.head_dim,
                km.head_dim,
                dtype=torch.float32,
                device=self.device,
            )
            new_s[:, : self.max_slots] = self.stack_states
            self.stack_states = new_s
            new_c = torch.zeros(
                self.n_kda,
                new_slots,
                3,
                3,
                km.stack_heads * km.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            new_c[:, : self.max_slots] = self.stack_convs
            self.stack_convs = new_c
        if self.nav_bank is not None:
            new_n = torch.zeros(
                self.n_nav,
                new_slots,
                self.width,
                dtype=torch.float32,
                device=self.device,
            )
            new_n[:, : self.max_slots] = self.nav_bank
            self.nav_bank = new_n
        if self._stack_tracker is not None:
            self._stack_tracker.pool.grow(new_slots)
        if self._nav_tracker is not None:
            self._nav_tracker.pool.grow(new_slots)
        self.max_slots = new_slots
        self._invalidate_graph()

    def _invalidate_graph(self):
        self._graph = None

    def compile(self, *, mode: str | None = "default", cudagraph: bool = True):
        """Compile the fixed-shape decode kernel and optionally capture a CUDA Graph."""
        self._compile_mode = mode
        self._use_cudagraph = cudagraph and self.device.type == "cuda"
        self._compiled_step = (
            torch.compile(self._step_raw, mode=mode, fullgraph=True)
            if mode is not None
            else None
        )
        self._graph = None
        if self.device.type == "cuda" and (mode is not None or self._use_cudagraph):
            self._warmup_and_capture()
        return self

    def reset(self):
        """Clear all dynamic decode state to start a fresh sequence."""
        self._kv_pos = 0
        if self.kv_k is not None:
            self.kv_k.zero_()
            self.kv_v.zero_()
        if self.chron_state is not None:
            self.chron_state.zero_()
            self.chron_conv.zero_()
        if self.stack_states is not None:
            self.stack_states.zero_()
            self.stack_convs.zero_()
        if self.nav_bank is not None:
            self.nav_bank.zero_()
        if self._stack_tracker is not None:
            self._stack_tracker.cursor = StackCursor()
            self._stack_tracker.position = 0
            self._stack_tracker.pool.reset()
        if self._nav_tracker is not None:
            self._nav_tracker.cursor = BranchEntries()
            self._nav_tracker.position = 0
            self._nav_tracker.pool.reset()

    @torch.inference_mode()
    def _warmup_and_capture(self):
        # Use harmless dummy indices (read slot 0, write to sink slot 1, kv_pos 0)
        # so warmup does not depend on any live game state; prefill always resets state.
        self._meta_cpu.zero_()
        self._meta_cpu[3] = _SINK_SLOT
        self._meta_cpu[8] = _SINK_SLOT
        self._meta_gpu.copy_(self._meta_cpu)
        fn = self._compiled_step or self._step_raw
        try:
            for _ in range(3):
                out = fn(self._meta_gpu)
                self._out_logits.copy_(out)
        except Exception:
            if not self._use_triton:
                raise
            # Gracefully fall back to pure-PyTorch StaticDecoder when Triton JIT
            # is unavailable (e.g., host missing C headers or compiler).
            self._use_triton = False
            self._compiled_step = (
                torch.compile(self._step_raw, mode=self._compile_mode, fullgraph=True)
                if self._compile_mode is not None
                else None
            )
            fn = self._compiled_step or self._step_raw
            for _ in range(3):
                out = fn(self._meta_gpu)
                self._out_logits.copy_(out)
        torch.cuda.synchronize(self.device)

        if self._use_cudagraph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn(self._meta_gpu)
                self._out_logits.copy_(out)
            torch.cuda.synchronize(self.device)
            self._graph = graph

    def _kda_step_triton(
        self,
        k_slot: int,
        kda: _PackedKda,
        x_dt: torch.Tensor,
        read_slot: torch.Tensor,
        write_slot: torch.Tensor,
        write_flag_i64: torch.Tensor,
    ) -> torch.Tensor:
        from pondera.models._decode_triton import (
            kda_conv4_step,
            kda_recurrence_readout_step,
        )

        W = self.width
        H = kda.num_heads
        D = kda.head_dim
        proj = F.linear(x_dt, kda.in_proj)
        qkv_raw, beta_raw, decay_mid, gate_mid = proj.split((3 * W, H, D, D), dim=-1)

        qkv = kda_conv4_step(
            qkv_raw,
            self.chron_conv[k_slot] if kda.chron_heads else None,
            self.stack_convs[k_slot] if kda.stack_heads else None,
            kda.conv_w,
            read_slot,
            write_slot,
            kda.chron_heads * D,
        )
        decay_raw = F.linear(decay_mid, kda.decay_w1)
        gate_raw = F.linear(gate_mid, kda.gate_w1, kda.gate_b1)
        out = kda_recurrence_readout_step(
            qkv,
            beta_raw,
            decay_raw,
            gate_raw,
            kda.dt_bias,
            kda.A_exp,
            kda.norm_out_w,
            kda.norm_out_eps,
            self.chron_state[k_slot] if kda.chron_heads else None,
            self.stack_states[k_slot] if kda.stack_heads else None,
            read_slot,
            write_slot,
            write_flag_i64,
            H,
            D,
            kda.chron_heads,
            kda.stack_heads,
        )
        return F.linear(out, kda.o_w)

    def _kda_step(
        self,
        k_slot: int,
        kda: _PackedKda,
        x: torch.Tensor,
        read_slot: torch.Tensor,
        write_slot: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> torch.Tensor:
        W = self.width
        H = kda.num_heads
        D = kda.head_dim
        x_dt = x.to(self.dtype)
        proj = F.linear(x_dt, kda.in_proj)  # [1, 3*W + H + 2*D]
        qkv_raw, beta_raw, decay_mid, gate_mid = proj.split((3 * W, H, D, D), dim=-1)

        raw_3w = qkv_raw.view(1, 3, W)
        chron_dim = kda.chron_heads * D

        if kda.stack_heads and kda.chron_heads:
            c_hist = self.chron_conv[k_slot]  # [3, 3, chron_dim]
            s_hist = self.stack_convs[k_slot].index_select(0, read_slot).squeeze(0)
            hist = torch.cat((c_hist, s_hist), dim=-1)  # [3, 3, W]
        elif kda.stack_heads:
            hist = self.stack_convs[k_slot].index_select(0, read_slot).squeeze(0)
        else:
            hist = self.chron_conv[k_slot]

        window = torch.cat((hist, raw_3w), dim=0)  # [4, 3, W]
        qkv = F.silu((window.float() * kda.conv_w).sum(dim=0)).to(self.dtype)  # [3, W]
        new_hist = window[1:]  # [3, 3, W]

        if kda.chron_heads:
            self.chron_conv[k_slot].copy_(new_hist[:, :, :chron_dim])
        if kda.stack_heads:
            self.stack_convs[k_slot].index_copy_(
                0, write_slot, new_hist[:, :, chron_dim:].unsqueeze(0)
            )

        q = _l2_normalize_fp32(qkv[0].view(H, D)).to(self.dtype).float()
        k = _l2_normalize_fp32(qkv[1].view(H, D)).to(self.dtype).float()
        v = qkv[2].view(H, D).float()

        decay = F.softplus(
            F.linear(decay_mid, kda.decay_w1).float() + kda.dt_bias
        ).view(H, D)
        decay = -kda.A_exp * decay
        beta = beta_raw.squeeze(0).float().sigmoid()  # [H]

        if kda.stack_heads:
            s_flag = write_flag.expand(kda.stack_heads)
            if kda.chron_heads:
                mask = torch.cat((self._chron_ones, s_flag), dim=0)
            else:
                mask = s_flag
            decay = decay * mask.unsqueeze(-1)
            beta = beta * mask

        if kda.stack_heads and kda.chron_heads:
            s_state = self.stack_states[k_slot].index_select(0, read_slot).squeeze(0)
            state = torch.cat((self.chron_state[k_slot], s_state), dim=0)
        elif kda.stack_heads:
            state = self.stack_states[k_slot].index_select(0, read_slot).squeeze(0)
        else:
            state = self.chron_state[k_slot]

        state = state * decay.exp().unsqueeze(-1)
        residual_v = v - torch.bmm(k.unsqueeze(1), state).squeeze(1)
        state = torch.baddbmm(
            state, (beta.unsqueeze(-1) * k).unsqueeze(-1), residual_v.unsqueeze(1)
        )
        memory = torch.bmm(q.unsqueeze(1), state).squeeze(1) * (D**-0.5)

        if kda.chron_heads:
            self.chron_state[k_slot].copy_(state[: kda.chron_heads])
        if kda.stack_heads:
            self.stack_states[k_slot].index_copy_(
                0, write_slot, state[kda.chron_heads :].unsqueeze(0)
            )

        mem_dt = memory.to(self.dtype)
        gate = F.linear(gate_mid, kda.gate_w1, kda.gate_b1).view(H, D).sigmoid()
        normed = _rms_norm(mem_dt, kda.norm_out_w, kda.norm_out_eps)
        out = (normed * gate).reshape(1, W).to(self.dtype)
        return F.linear(out, kda.o_w)

    def _softmax_step(
        self,
        s_slot: int,
        sm: _PackedSoftmax,
        x: torch.Tensor,
        kv_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        kv_dim = sm.num_kv_heads * sm.head_dim
        qkv = F.linear(x.to(self.dtype), sm.qkv_w)
        q, k, v = qkv.split((self.width, kv_dim, kv_dim), dim=-1)
        q = q.view(1, sm.num_heads, 1, sm.head_dim)
        k = k.view(1, sm.num_kv_heads, 1, sm.head_dim)
        v = v.view(1, sm.num_kv_heads, 1, sm.head_dim)
        self.kv_k[s_slot].index_copy_(2, kv_pos, k)
        self.kv_v[s_slot].index_copy_(2, kv_pos, v)
        out = F.scaled_dot_product_attention(
            q,
            self.kv_k[s_slot],
            self.kv_v[s_slot],
            attn_mask=attn_mask,
            enable_gqa=True,
        )
        return F.linear(out.reshape(1, self.width), sm.o_w)

    def _nav_step(
        self,
        n_slot: int,
        block_index: int,
        residual: torch.Tensor,
        nav_active: torch.Tensor,
        nav_reads: torch.Tensor,
        nav_write: torch.Tensor,
    ) -> torch.Tensor:
        earlier = self.nav_bank[n_slot].index_select(0, nav_reads).unsqueeze(0)
        states = torch.cat((residual.unsqueeze(1), earlier), dim=1).float()
        keys = states * torch.rsqrt(states.square().mean(dim=-1, keepdim=True) + 1e-6)
        query = keys[:, :1] * self.nav_queries[block_index] * self.nav_scale
        scores = (keys * query).sum(dim=-1)
        weights = (3.0 * scores.softmax(dim=-1)[:, 1:] - 1.0).unsqueeze(-1)
        delta = (
            ((states[:, 1:] - states[:, :1]) * weights).sum(dim=1).to(residual.dtype)
        )
        residual = residual + nav_active * delta
        self.nav_bank[n_slot].index_copy_(0, nav_write, residual.float())
        return residual

    def _step_triton(self, meta: torch.Tensor) -> torch.Tensor:
        from pondera.models._decode_triton import (
            depth_read_fused,
            loop_message_fused,
            rms_norm_fused,
            situ_glu_fused,
            write_summary,
        )

        token_id = meta[0:1]
        kv_pos = meta[1:2]
        kda_read = meta[2:3]
        kda_write = meta[3:4]
        kda_wflag_i64 = meta[4:5]
        nav_active = meta[5:6].to(torch.float32)
        nav_reads = meta[6:8]
        nav_write = meta[8:9]

        attn_mask = (
            (self._kv_arange <= kv_pos).view(1, 1, 1, self.max_seq_len)
            if self.n_softmax
            else None
        )

        embedding = F.embedding(token_id, self.embed_w)
        residual = embedding.float()
        group_start = residual
        g_count = 0
        if self.has_depth_reads:
            write_summary(residual, None, self._src_v, self._src_inv, 0)
            g_count = 1

        exec_i = 0
        offset = 0
        for segment, (size, count) in enumerate(
            zip(self.segment_sizes, self.repetitions, strict=True)
        ):
            seg_key = str(segment)
            gated = seg_key in self.loop_messages
            close_partial = count > 1 and gated
            entry_res, entry_gs, entry_g = residual, group_start, g_count
            prev_norm: torch.Tensor | None = None

            for pass_index in range(count):
                residual, group_start, g_count = entry_res, entry_gs, entry_g
                has_next_pass = pass_index + 1 < count
                export = gated and has_next_pass
                pass_group_start = residual
                exported_contiguous = True
                deltas_extra: list[tuple[torch.Tensor, torch.Tensor]] = []

                for local in range(size):
                    index = offset + local
                    block = self.blocks[index]
                    spec = self.block_configs[index]
                    k_slot, s_slot, n_slot = self._exec_slots[exec_i]
                    exec_i += 1
                    depth_pos = 2 * index
                    sublayer = 2 * local
                    has_msg = gated and prev_norm is not None

                    if self.has_depth_reads and depth_pos > 0:
                        x_attn = depth_read_fused(
                            residual,
                            group_start if group_start is not residual else None,
                            self._src_v,
                            self._src_inv,
                            g_count,
                            self.depth_queries[depth_pos - 1],
                            norm_w=None if has_msg else block.norm_attn_w,
                            norm_eps=block.norm_attn_eps,
                            out_dtype=torch.float32 if has_msg else self.dtype,
                        )
                    elif has_msg:
                        x_attn = residual
                    else:
                        x_attn = rms_norm_fused(
                            residual, block.norm_attn_w, block.norm_attn_eps, self.dtype
                        )

                    if has_msg:
                        msg = self.loop_messages[seg_key][sublayer]
                        x_attn = loop_message_fused(
                            x_attn,
                            prev_norm,
                            msg.query,
                            msg.scale,
                            msg.down_w,
                            msg.up_w,
                            msg.gate_bias,
                            self.dtype,
                            norm_w=block.norm_attn_w,
                            norm_eps=block.norm_attn_eps,
                        )

                    if block.kda is not None:
                        attended = self._kda_step_triton(
                            k_slot,
                            block.kda,
                            x_attn,
                            kda_read,
                            kda_write,
                            kda_wflag_i64,
                        )
                    else:
                        attended = self._softmax_step(
                            s_slot, block.softmax, x_attn, kv_pos, attn_mask
                        )

                    residual = residual + attended

                    if self.has_depth_reads:
                        x_ffn = depth_read_fused(
                            residual,
                            group_start,
                            self._src_v,
                            self._src_inv,
                            g_count,
                            self.depth_queries[depth_pos],
                            norm_w=None if has_msg else block.norm_ffn_w,
                            norm_eps=block.norm_ffn_eps,
                            out_dtype=torch.float32 if has_msg else self.dtype,
                        )
                    elif has_msg:
                        x_ffn = residual
                    else:
                        x_ffn = rms_norm_fused(
                            residual, block.norm_ffn_w, block.norm_ffn_eps, self.dtype
                        )

                    if has_msg:
                        msg = self.loop_messages[seg_key][sublayer + 1]
                        x_ffn = loop_message_fused(
                            x_ffn,
                            prev_norm,
                            msg.query,
                            msg.scale,
                            msg.down_w,
                            msg.up_w,
                            msg.gate_bias,
                            self.dtype,
                            norm_w=block.norm_ffn_w,
                            norm_eps=block.norm_ffn_eps,
                        )

                    gu = F.linear(x_ffn, block.gate_up_w)
                    ffn_out = F.linear(
                        situ_glu_fused(gu, block.intermediate), block.down_w
                    )
                    residual = residual + ffn_out

                    if n_slot >= 0:
                        residual = self._nav_step(
                            n_slot, index, residual, nav_active, nav_reads, nav_write
                        )

                    if spec.group_end or (close_partial and local == size - 1):
                        if self.has_depth_reads:
                            write_summary(
                                residual,
                                group_start,
                                self._src_v,
                                self._src_inv,
                                g_count,
                            )
                            if export and pass_group_start is not group_start:
                                exported_contiguous = False
                                deltas_extra.append(
                                    summarize(residual - pass_group_start)
                                )
                            g_count += 1
                            group_start = residual
                            if export:
                                pass_group_start = residual
                        elif export:
                            exported_contiguous = False
                            deltas_extra.append(summarize(residual - pass_group_start))
                            pass_group_start = residual

                if has_next_pass and export:
                    if (
                        exported_contiguous
                        and self.has_depth_reads
                        and g_count > entry_g
                    ):
                        prev_norm = (
                            self._src_v[entry_g:g_count]
                            * self._src_inv[entry_g:g_count].unsqueeze(-1)
                        ).contiguous()
                    elif deltas_extra:
                        prev_norm = torch.cat(
                            [v * inv.unsqueeze(-1) for v, inv in deltas_extra], dim=0
                        ).contiguous()

            if gated and prev_norm is not None:
                exit_msg = self.loop_exit_messages[seg_key]
                merged = loop_message_fused(
                    residual,
                    prev_norm,
                    exit_msg.query,
                    exit_msg.scale,
                    exit_msg.down_w,
                    exit_msg.up_w,
                    exit_msg.gate_bias,
                    self.dtype,
                )
                if self.has_depth_reads:
                    write_summary(merged, residual, self._src_v, self._src_inv, g_count)
                    g_count += 1
                residual = group_start = merged

            offset += size

        if self.has_depth_reads:
            hidden = depth_read_fused(
                residual,
                group_start if group_start is not residual else None,
                self._src_v,
                self._src_inv,
                g_count,
                self.depth_queries[-1],
                norm_w=self.final_norm_w,
                norm_eps=self.final_norm_eps,
                out_dtype=self.dtype,
            )
        else:
            hidden = rms_norm_fused(
                residual, self.final_norm_w, self.final_norm_eps, self.dtype
            )
        return F.linear(hidden, self.head_w).squeeze(0).float()

    def _step_raw(self, meta: torch.Tensor) -> torch.Tensor:
        if self._use_triton:
            return self._step_triton(meta)
        token_id = meta[0:1]
        kv_pos = meta[1:2]
        kda_read = meta[2:3]
        kda_write = meta[3:4]
        kda_wflag = meta[4:5].to(torch.float32)
        nav_active = meta[5:6].to(torch.float32)
        nav_reads = meta[6:8]
        nav_write = meta[8:9]

        attn_mask = (
            (self._kv_arange <= kv_pos).view(1, 1, 1, self.max_seq_len)
            if self.n_softmax
            else None
        )

        embedding = F.embedding(token_id, self.embed_w)  # [1, W] compute_dtype
        residual = embedding
        group_start = embedding
        sources: list[tuple[torch.Tensor, torch.Tensor]] = (
            [summarize(embedding)] if self.has_depth_reads else []
        )

        exec_i = 0
        offset = 0
        for segment, (size, count) in enumerate(
            zip(self.segment_sizes, self.repetitions, strict=True)
        ):
            seg_key = str(segment)
            gated = seg_key in self.loop_messages
            close_partial = count > 1 and gated
            entry_res, entry_gs, entry_src = residual, group_start, list(sources)
            prev_norm: torch.Tensor | None = None

            for pass_index in range(count):
                residual, group_start, sources = (
                    entry_res,
                    entry_gs,
                    list(entry_src),
                )
                has_next_pass = pass_index + 1 < count
                export = gated and has_next_pass
                pass_group_start = residual
                deltas: list[tuple[torch.Tensor, torch.Tensor]] = []

                for local in range(size):
                    index = offset + local
                    block = self.blocks[index]
                    spec = self.block_configs[index]
                    k_slot, s_slot, n_slot = self._exec_slots[exec_i]
                    exec_i += 1
                    depth_pos = 2 * index
                    sublayer = 2 * local

                    # Attention input
                    x = residual
                    if self.has_depth_reads and depth_pos > 0:
                        read_sources = (
                            [*sources, summarize(residual - group_start)]
                            if group_start is not residual
                            else sources
                        )
                        x = _depth_read(
                            x, read_sources, self.depth_queries[depth_pos - 1]
                        )
                    if gated and prev_norm is not None:
                        x = _loop_message(
                            x,
                            prev_norm,
                            self.loop_messages[seg_key][sublayer],
                            self.dtype,
                        )
                    x = _rms_norm(x, block.norm_attn_w, block.norm_attn_eps)

                    if block.kda is not None:
                        attended = self._kda_step(
                            k_slot, block.kda, x, kda_read, kda_write, kda_wflag
                        )
                    else:
                        attended = self._softmax_step(
                            s_slot, block.softmax, x, kv_pos, attn_mask
                        )

                    # FFN
                    residual = residual + attended
                    x = residual
                    if self.has_depth_reads:
                        read_sources = [*sources, summarize(residual - group_start)]
                        x = _depth_read(x, read_sources, self.depth_queries[depth_pos])
                    if gated and prev_norm is not None:
                        x = _loop_message(
                            x,
                            prev_norm,
                            self.loop_messages[seg_key][sublayer + 1],
                            self.dtype,
                        )
                    x = _rms_norm(x, block.norm_ffn_w, block.norm_ffn_eps)
                    gu = F.linear(x.to(self.dtype), block.gate_up_w)
                    g, u = gu.split(block.intermediate, dim=-1)
                    ffn_out = F.linear(situ_glu(g, u), block.down_w)
                    residual = residual + ffn_out

                    if n_slot >= 0:
                        residual = self._nav_step(
                            n_slot, index, residual, nav_active, nav_reads, nav_write
                        )

                    if spec.group_end or (close_partial and local == size - 1):
                        group = None
                        if self.has_depth_reads:
                            group = summarize(residual - group_start)
                            sources.append(group)
                        if export:
                            deltas.append(
                                group
                                if group is not None and pass_group_start is group_start
                                else summarize(residual - pass_group_start)
                            )
                            pass_group_start = residual
                        if group is not None:
                            group_start = residual

                if has_next_pass and deltas:
                    prev_norm = torch.cat(
                        [v * inv.unsqueeze(-1) for v, inv in deltas], dim=0
                    )

            if gated and prev_norm is not None:
                merged = _loop_message(
                    residual,
                    prev_norm,
                    self.loop_exit_messages[seg_key],
                    self.dtype,
                )
                if self.has_depth_reads:
                    sources.append(summarize(merged - residual))
                residual = group_start = merged

            offset += size

        x = residual
        if self.has_depth_reads:
            read_sources = (
                [*sources, summarize(residual - group_start)]
                if group_start is not residual
                else sources
            )
            x = _depth_read(x, read_sources, self.depth_queries[-1])
        hidden = _rms_norm(x, self.final_norm_w, self.final_norm_eps)
        return F.linear(hidden.to(self.dtype), self.head_w).squeeze(0).float()

    @torch.inference_mode()
    def prefill(
        self, tokens: list[int], *, max_total_tokens: int | None = None
    ) -> torch.Tensor:
        """Reset static caches and prefill ``tokens`` via the fixed-shape decode path."""
        if not tokens:
            raise ValueError("Prefill requires at least one token")
        needed = max(len(tokens), max_total_tokens or 0)
        if needed > self.max_seq_len:
            self._grow_kv(needed)
        if self._use_cudagraph and self._graph is None and self.device.type == "cuda":
            self._warmup_and_capture()
        self.reset()
        logits = None
        for tok in tokens:
            logits = self.step(tok)
        return logits

    @torch.inference_mode()
    def step(self, token_id: int) -> torch.Tensor:
        """Advance one token and return next-token logits [vocab_size] in FP32."""
        if self._kv_pos >= self.max_seq_len:
            self._grow_kv(self._kv_pos + 1)
        if (
            self._stack_tracker is not None and self._stack_tracker.pool.needs_growth()
        ) or (self._nav_tracker is not None and self._nav_tracker.pool.needs_growth()):
            self._grow_slots(self.max_slots * 2)

        if self._stack_tracker is not None:
            kda_r, kda_w, kda_wf = self._stack_tracker.step(token_id)
        else:
            kda_r, kda_w, kda_wf = _ZERO_SLOT, _SINK_SLOT, 0

        if self._nav_tracker is not None:
            nav_act, nav_r0, nav_r1, nav_w = self._nav_tracker.step(token_id)
        else:
            nav_act, nav_r0, nav_r1, nav_w = 0, _ZERO_SLOT, _ZERO_SLOT, _SINK_SLOT

        m = self._meta_cpu
        m[0] = int(token_id)
        m[1] = self._kv_pos
        m[2] = kda_r
        m[3] = kda_w
        m[4] = kda_wf
        m[5] = nav_act
        m[6] = nav_r0
        m[7] = nav_r1
        m[8] = nav_w
        self._kv_pos += 1

        self._meta_gpu.copy_(m)

        if self._graph is not None:
            self._graph.replay()
            return self._out_logits

        fn = self._compiled_step or self._step_raw
        try:
            out = fn(self._meta_gpu)
        except Exception:
            if not self._use_triton:
                raise
            self._use_triton = False
            fn = self._compiled_step or self._step_raw
            out = fn(self._meta_gpu)
        self._out_logits.copy_(out)
        return self._out_logits
