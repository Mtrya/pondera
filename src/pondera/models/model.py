"""Pondera's causal transformer with shared execution of consecutive blocks."""

from itertools import repeat

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from pondera.models.block_attn_res import DepthRead, summarize
from pondera.models.config import validate_model_config
from pondera.models.delta import KimiDeltaAttention
from pondera.models.loop_modules import LoopMessage, LoopResStaticKeys
from pondera.models.move_head import FactorizedMoveHead
from pondera.models.navigation import navigation_sources, navigation_table
from pondera.models.softmax import CausalSelfAttention, RMSNorm, situ_glu
from pondera.models.temporal_navigation import NavigationRead

CARRY_FORWARD_MODES = ("carry_forward", "carry_forward_modulated")
LOGICAL_DEPTH_MODES = (*CARRY_FORWARD_MODES, "loopres")


class Block(nn.Module):
    def __init__(
        self, width, intermediate_size, num_heads, num_kv_heads, attention, passes=1
    ):
        super().__init__()
        self.passes = passes
        self.norm_attention = (
            RMSNorm(width)
            if passes == 1
            else nn.ModuleList(RMSNorm(width) for _ in range(passes))
        )
        self.attention = (
            CausalSelfAttention(width, num_heads, num_kv_heads)
            if attention == "softmax"
            else KimiDeltaAttention(width, num_heads, num_kv_heads, passes=passes)
        )
        self.norm_ffn = (
            RMSNorm(width)
            if passes == 1
            else nn.ModuleList(RMSNorm(width) for _ in range(passes))
        )
        self.gate = nn.Linear(width, intermediate_size, bias=False)
        self.up = nn.Linear(width, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, width, bias=False)
        if passes > 1:
            self.attn_scale = nn.ParameterList(
                nn.Parameter(torch.ones(width)) for _ in range(passes)
            )
            self.ffn_scale = nn.ParameterList(
                nn.Parameter(torch.ones(width)) for _ in range(passes)
            )

    def feed_forward(self, x, pass_index=0):
        norm = self.norm_ffn if self.passes == 1 else self.norm_ffn[pass_index]
        x = norm(x)
        update = self.down(situ_glu(self.gate(x), self.up(x)))
        return update if self.passes == 1 else update * self.ffn_scale[pass_index]


class PonderaModel(nn.Module):
    architecture = "pondera"

    def __init__(self, vocab_size, **settings):
        super().__init__()
        segments = validate_model_config(settings)
        self.vocab_size = vocab_size
        self.activation_checkpointing = False
        self.loop_mode = settings.get("loop_mode", "shared_depth_read")
        self.block_configs = tuple(
            block for segment in segments for block in segment.blocks
        )
        self.segment_sizes = tuple(len(segment.blocks) for segment in segments)
        self.trained_repetitions = self.repetitions = tuple(
            segment.repeat for segment in segments
        )
        self.loop_segments = tuple(
            index
            for index, segment in enumerate(settings["segments"])
            if "repeat" in segment
        )

        width = settings["hidden_size"]
        self.token_embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.internals = None
        self.blocks = nn.ModuleList(
            Block(
                width,
                settings["intermediate_size"],
                settings["num_heads"],
                settings["num_kv_heads"],
                spec.attention,
                passes=segment.repeat
                if self.loop_mode == "carry_forward_modulated"
                else 1,
            )
            for segment in segments
            for spec in segment.blocks
        )
        self.norm = RMSNorm(width)
        self.head = (
            FactorizedMoveHead(width, vocab_size)
            if settings.get("factorized_move_head", False)
            else nn.Linear(width, vocab_size, bias=False)
        )
        self.depth_reads = nn.ModuleList()
        if settings.get("block_attn_res", False):
            positions = []
            start = 0
            final_position = 2 * len(self.blocks)
            for size, count in zip(
                self.segment_sizes, self.trained_repetitions, strict=True
            ):
                end = start + 2 * size
                reads = count if self.loop_mode in LOGICAL_DEPTH_MODES else 1
                positions.extend(list(range(start, end)) * reads)
                start = end
            # Position zero has no initial read. On later passes it shares the
            # terminal position's label, which is otherwise only used in pass one.
            for position in (*positions[1:], final_position):
                read = DepthRead(width)
                read.internals_position = position or final_position
                self.depth_reads.append(read)
        self.navigation = nn.ModuleDict(
            {
                str(index): NavigationRead(width)
                for index, spec in enumerate(self.block_configs)
                if spec.navigation
            }
        )
        self._navigation_table = None
        if any(spec.value_source == "token_embedding" for spec in self.block_configs):
            self.register_buffer("value_rms_scale", torch.ones(width), persistent=False)
        else:
            self.value_rms_scale = None
        self._configure_loops(width, settings.get("loop_gate_rank", 16), segments)

    def _configure_loops(self, width, gate_rank, segments):
        repeated = any(count > 1 for count in self.trained_repetitions)
        self.loop_exit_reads = None
        self.loop_messages = None
        self.loop_exit_messages = None
        if repeated and self.loop_mode == "loopres":
            self.loop_struct_queries = nn.ModuleDict()
            self.loop_static_keys = nn.ModuleDict()
            self.loop_exit_reads = nn.ModuleDict()
            self.loop_exit_struct_queries = nn.ParameterDict()
        elif repeated and self.loop_mode == "gated_message":
            self.loop_messages = nn.ModuleDict()
            self.loop_exit_messages = nn.ModuleDict()
        else:
            return

        entry_sources = 1
        position = 0
        for index, segment in enumerate(segments):
            key = str(index)
            size = len(segment.blocks)
            count = segment.repeat
            group_ends = sum(block.group_end for block in segment.blocks)
            exit_position = f"{position + 2 * size}/exit"
            if count > 1 and self.loop_exit_reads is not None:
                loop_groups = group_ends + (not segment.blocks[-1].group_end)
                self.loop_struct_queries[key] = nn.ParameterList(
                    nn.Parameter(torch.zeros(width)) for _ in range(2 * size * count)
                )
                self.loop_static_keys[key] = LoopResStaticKeys(
                    width,
                    num_passes=count,
                    entry_sources=entry_sources,
                    loop_groups=loop_groups,
                )
                self.loop_exit_reads[key] = DepthRead(width)
                self.loop_exit_reads[key].internals_position = exit_position
                self.loop_exit_struct_queries[key] = nn.Parameter(torch.zeros(width))
                entry_sources += 1
            else:
                entry_sources += group_ends
            if count > 1 and self.loop_messages is not None:
                messages = nn.ModuleList(
                    LoopMessage(width, rank=gate_rank) for _ in range(2 * size)
                )
                for sublayer, message in enumerate(messages):
                    message.internals_position = position + sublayer
                self.loop_messages[key] = messages
                self.loop_exit_messages[key] = LoopMessage(width, rank=gate_rank)
                self.loop_exit_messages[key].internals_position = exit_position
            position += 2 * size

    def override_repetitions(self, repetitions):
        if (
            type(repetitions) is not int
            or repetitions < 1
            or len(self.loop_segments) != 1
        ):
            raise ValueError(
                "A positive repetition override requires exactly one segment with an explicit repeat"
            )
        if (
            repetitions > 1
            and not self.depth_reads
            and self.loop_mode in ("shared_depth_read", "loopres")
        ):
            raise ValueError("Repeated segments require Block AttnRes")
        index = self.loop_segments[0]
        if (
            self.loop_mode in LOGICAL_DEPTH_MODES
            and repetitions > self.trained_repetitions[index]
        ):
            raise ValueError("Repetition override exceeds the trained repeat")
        self.repetitions = (
            *self.repetitions[:index],
            repetitions,
            *self.repetitions[index + 1 :],
        )

    def bind_tokenizer(self, dictionary):
        if self.navigation:
            self._navigation_table = navigation_table(dictionary)
            if len(self._navigation_table) != self.vocab_size:
                raise ValueError(
                    "Navigation dictionary must match the model vocabulary"
                )

    def prepare_navigation(self, tokens, boundaries):
        if self._navigation_table is None:
            raise ValueError("Bind the model tokenizer before using navigation")
        sources = navigation_sources(tokens, boundaries, self._navigation_table)
        receivers = np.flatnonzero(sources[:, 0] >= 0)
        return receivers, sources[receivers]

    def _token_values(self, embedding):
        if self.value_rms_scale is None:
            return None
        if self.depth_reads:
            embedding = embedding.float()
        first_block = self.blocks[0]
        first_norm = first_block.norm_attention
        eps = (first_norm if first_block.passes == 1 else first_norm[0]).eps
        if (
            embedding.device.type == "npu"
            and embedding.dtype == self.value_rms_scale.dtype == torch.float32
        ):
            import torch_npu

            return torch_npu.npu_rms_norm(embedding, self.value_rms_scale, epsilon=eps)[
                0
            ]
        return (
            embedding
            * torch.rsqrt(embedding.float().square().mean(dim=-1, keepdim=True) + eps)
        ).to(embedding.dtype)

    def _read(self, position, residual, sources, partial_start, previous, loopres=None):
        if not self.depth_reads or (position == 0 and loopres is None):
            return residual
        if partial_start is not None:
            sources = (*sources, summarize(residual - partial_start))
        if loopres is not None:
            segment, query_index, pass_index, completed_in_pass = loopres
            bias = self.loop_static_keys[segment].bias_for_read(
                self.loop_struct_queries[segment][query_index],
                pass_index,
                completed_in_pass,
                partial_start is not None,
                has_previous=bool(previous),
            )
            if position == 0:
                # The initial attention has only the embedding as a source.
                return sources[0][0] * bias.softmax(dim=-1)[0]
            return self.depth_reads[position - 1](
                None, (*sources, *previous), bias=bias
            )
        read = self.depth_reads[position - 1]
        if not previous:
            return read(residual, sources)
        earlier = sum(value for value, _ in previous)
        # Center the prior pass's contributions so a uniform read gives the current residual.
        return read(residual + earlier, (*sources, *previous)) - earlier

    def _block(
        self,
        index,
        depth_position,
        pass_index,
        residual,
        sources,
        group_start,
        has_partial_group,
        previous,
        token_values,
        prepared,
        cu_seqlens,
        cache,
        navigation_reads,
        host_tokens,
        loopres,
        message,
    ):
        block = self.blocks[index]
        spec = self.block_configs[index]
        attention_cache, navigation_cache = (None, None) if cache is None else cache
        partial_start = group_start if has_partial_group else None
        if self.internals is not None:
            self.internals.pass_index = pass_index + 1
        read_previous = previous if message is None else ()
        x = self._read(
            depth_position, residual, sources, partial_start, read_previous, loopres
        )
        if message is not None:
            segment, sublayer = message
            x = self.loop_messages[segment][sublayer](x, previous)
        modulated = block.passes > 1
        norm_attention = (
            block.norm_attention[pass_index] if modulated else block.norm_attention
        )
        x = norm_attention(x)
        attention = block.attention
        attention_options = (
            {"pass_index": pass_index}
            if modulated and isinstance(attention, KimiDeltaAttention)
            else {}
        )
        if spec.value_source == "token_embedding":
            q, k, v = attention._project(x, value_input=token_values)
            if prepared is None:
                attended, attention_cache = attention.attend_projected_cached(
                    q, k, v, cu_seqlens, attention_cache
                )
            else:
                attended = attention.attend_projected(q, k, v, prepared)
        elif prepared is None:
            attended, attention_cache = attention.forward_cached(
                x, cu_seqlens, attention_cache, **attention_options
            )
        else:
            attended = attention(x, prepared, **attention_options)
        if modulated:
            attended = attended * block.attn_scale[pass_index]
        residual = residual + attended
        if loopres is not None:
            segment, query_index, _, completed_in_pass = loopres
            loopres = segment, query_index + 1, pass_index, completed_in_pass
        x = self._read(
            depth_position + 1, residual, sources, group_start, read_previous, loopres
        )
        if message is not None:
            x = self.loop_messages[segment][sublayer + 1](x, previous)
        residual = residual + block.feed_forward(x, pass_index)
        if spec.navigation:
            navigation = self.navigation[str(index)]
            if prepared is None:
                residual, navigation_cache = navigation.forward_cached(
                    residual, host_tokens, self._navigation_table, navigation_cache
                )
            else:
                residual = navigation(residual, navigation_reads)
        return residual, (attention_cache, navigation_cache)

    def _execute(
        self,
        input_ids,
        cu_seqlens,
        *,
        cached=False,
        caches=None,
        navigation_reads=None,
        host_tokens=None,
    ):
        prepared = None
        if not cached:
            prepared = {
                attention: attention.prepare(cu_seqlens, input_ids.device)
                for attention in {type(block.attention) for block in self.blocks}
            }
        if caches is not None and len(caches) != sum(
            size * count
            for size, count in zip(self.segment_sizes, self.repetitions, strict=True)
        ):
            raise ValueError("Changing the execution layout requires a fresh cache")
        incoming = repeat(None) if caches is None else iter(caches)
        outgoing = []
        recompute = not cached and self.training and self.activation_checkpointing
        embedding = self.token_embedding(input_ids)
        token_values = self._token_values(embedding)
        residual = group_start = embedding
        sources = (summarize(embedding),) if self.depth_reads else ()
        if self.internals is not None:
            self.internals.rms("residual/embedding", residual)
        offset = logical_offset = 0
        carry_forward = self.loop_mode in CARRY_FORWARD_MODES
        logical_depth = self.loop_mode in LOGICAL_DEPTH_MODES
        shared_depth = self.loop_mode == "shared_depth_read"

        for segment, (size, count) in enumerate(
            zip(self.segment_sizes, self.repetitions, strict=True)
        ):
            segment_key = str(segment)
            loopres = (
                self.loop_exit_reads is not None and segment_key in self.loop_exit_reads
            )
            gated = self.loop_messages is not None and segment_key in self.loop_messages
            close_partial = loopres or (count > 1 and (carry_forward or gated))
            observe = self.internals is not None and segment in self.loop_segments
            entry = residual, group_start, sources
            previous = ()
            if observe:
                self.internals.rms(f"residual/seg{segment}/entry", residual)
            for pass_index in range(count):
                if not carry_forward:
                    residual, group_start, sources = entry
                has_next_pass = pass_index + 1 < count
                export = loopres or ((gated or shared_depth) and has_next_pass)
                pass_group_start = residual
                deltas = []
                depth_start = (
                    logical_offset + pass_index * size if logical_depth else offset
                )
                for local in range(size):
                    index = offset + local
                    sublayer = 2 * local
                    read_structure = (
                        (
                            segment_key,
                            2 * pass_index * size + sublayer,
                            pass_index,
                            len(deltas),
                        )
                        if loopres
                        else None
                    )
                    message = (segment_key, sublayer) if gated and previous else None
                    args = (
                        index,
                        2 * depth_start + sublayer,
                        pass_index,
                        residual,
                        sources,
                        group_start,
                        group_start is not residual,
                        previous,
                        token_values,
                        None
                        if prepared is None
                        else prepared[type(self.blocks[index].attention)],
                        cu_seqlens,
                        next(incoming),
                        navigation_reads,
                        host_tokens,
                        read_structure,
                        message,
                    )
                    if recompute:
                        residual, cache = checkpoint(
                            self._block, *args, use_reentrant=False
                        )
                    else:
                        residual, cache = self._block(*args)
                    if self.internals is not None:
                        self.internals.rms(
                            f"residual/seg{segment}/pass{pass_index + 1}"
                            f"/lay{index + 1}",
                            residual,
                        )
                    if cached:
                        outgoing.append(cache)
                    if self.block_configs[index].group_end or (
                        close_partial and local == size - 1
                    ):
                        group = None
                        if self.depth_reads:
                            group = summarize(residual - group_start)
                            sources = (*sources, group)
                        if export:
                            deltas.append(
                                group
                                if group is not None and pass_group_start is group_start
                                else summarize(residual - pass_group_start)
                            )
                            pass_group_start = residual
                        if group is not None:
                            group_start = residual
                # Shared depth reads export a trailing delta without closing the outer group.
                if export and pass_group_start is not residual:
                    deltas.append(summarize(residual - pass_group_start))
                if observe:
                    self.internals.rms(
                        f"residual/seg{segment}/pass{pass_index + 1}/exit",
                        residual,
                        token_tail=True,
                    )
                    for group, (value, _) in enumerate(deltas, 1):
                        self.internals.rms(
                            f"delta/seg{segment}/pass{pass_index + 1}/grp{group}",
                            value,
                        )
                if has_next_pass:
                    previous = tuple(deltas)
            if loopres:
                entry_sources = entry[2]
                exit_bias = self.loop_static_keys[segment_key].bias_for_exit(
                    self.loop_exit_struct_queries[segment_key],
                    count - 1,
                    has_previous=bool(previous),
                )
                residual = self.loop_exit_reads[segment_key](
                    None, (*entry_sources, *deltas, *previous), bias=exit_bias
                )
                # Re-anchor on the exit read's value: the coda resumes
                # residual-preserving reads from this fresh base, outside the loop.
                group_start = residual
                sources = (summarize(residual),)
            elif gated and previous:
                merged = self.loop_exit_messages[segment_key](residual, previous)
                if self.depth_reads:
                    sources = (*sources, summarize(merged - residual))
                residual = group_start = merged
            offset += size
            logical_offset += size * self.trained_repetitions[segment]

        if self.internals is not None:
            self.internals.pass_index = 1
        partial_start = group_start if group_start is not residual else None
        x = self._read(len(self.depth_reads), residual, sources, partial_start, ())
        return self.head(self.norm(x)), tuple(outgoing)

    def forward(self, input_ids, cu_seqlens, *, navigation_reads=None):
        if self.navigation and navigation_reads is None:
            navigation_reads = self.prepare_navigation(
                input_ids.detach().cpu().numpy(), cu_seqlens
            )
        return self._execute(input_ids, cu_seqlens, navigation_reads=navigation_reads)[
            0
        ]

    def forward_cached(self, input_ids, cu_seqlens, caches=None, *, host_tokens=None):
        cu_seqlens = torch.as_tensor(cu_seqlens, dtype=torch.int32)
        if self.navigation:
            if self._navigation_table is None:
                raise ValueError("Bind the model tokenizer before using navigation")
            if host_tokens is None:
                host_tokens = input_ids.detach().cpu().tolist()
        return self._execute(
            input_ids, cu_seqlens, cached=True, caches=caches, host_tokens=host_tokens
        )
