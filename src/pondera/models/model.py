"""Pondera's causal transformer with gated cross-pass messages on repeated segments."""

from itertools import repeat

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from pondera.models.block_attn_res import DepthRead, summarize
from pondera.models.config import validate_model_config
from pondera.models.delta import KimiDeltaAttention
from pondera.models.loop_message import LoopMessage
from pondera.models.move_head import FactorizedMoveHead, linear_cross_entropy
from pondera.models.navigation import navigation_sources, navigation_table
from pondera.models.softmax import CausalSelfAttention, RMSNorm, situ_glu
from pondera.models.stack_topology import prepare_stack_kda
from pondera.models.temporal_navigation import NavigationRead


class Block(nn.Module):
    def __init__(
        self,
        width,
        intermediate_size,
        num_heads,
        num_kv_heads,
        attention,
        *,
        kda_stack_heads=0,
    ):
        super().__init__()
        self.norm_attention = RMSNorm(width)
        self.attention = (
            CausalSelfAttention(width, num_heads, num_kv_heads)
            if attention == "softmax"
            else KimiDeltaAttention(
                width,
                num_heads,
                num_kv_heads,
                stack_heads=kda_stack_heads,
            )
        )
        self.norm_ffn = RMSNorm(width)
        self.gate = nn.Linear(width, intermediate_size, bias=False)
        self.up = nn.Linear(width, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, width, bias=False)

    def feed_forward(self, x):
        x = self.norm_ffn(x)
        return self.down(situ_glu(self.gate(x), self.up(x)))


class PonderaModel(nn.Module):
    architecture = "pondera"

    def __init__(self, vocab_size, **settings):
        super().__init__()
        segments = validate_model_config(settings)
        self.vocab_size = vocab_size
        self.activation_checkpointing = False
        self.block_configs = tuple(
            block for segment in segments for block in segment.blocks
        )
        self.kda_stack_heads = settings.get("kda_stack_heads", 0)
        self.segment_sizes = tuple(len(segment.blocks) for segment in segments)
        self.repetitions = tuple(segment.repeat for segment in segments)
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
                kda_stack_heads=self.kda_stack_heads,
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
            for position in range(1, 2 * len(self.blocks) + 1):
                read = DepthRead(width)
                read.internals_position = position
                self.depth_reads.append(read)
        self.navigation = nn.ModuleDict(
            {
                str(index): NavigationRead(width)
                for index, spec in enumerate(self.block_configs)
                if spec.navigation
            }
        )
        self._navigation_table = None
        self._configure_loops(width, settings.get("loop_gate_rank", 16), segments)

    def _configure_loops(self, width, gate_rank, segments):
        self.loop_messages = None
        self.loop_exit_messages = None
        if not any(segment.repeat > 1 for segment in segments):
            return
        self.loop_messages = nn.ModuleDict()
        self.loop_exit_messages = nn.ModuleDict()
        position = 0
        for index, segment in enumerate(segments):
            size = len(segment.blocks)
            if segment.repeat > 1:
                key = str(index)
                messages = nn.ModuleList(
                    LoopMessage(width, rank=gate_rank) for _ in range(2 * size)
                )
                for sublayer, message in enumerate(messages):
                    message.internals_position = position + sublayer
                self.loop_messages[key] = messages
                exit_message = LoopMessage(width, rank=gate_rank)
                exit_message.internals_position = f"{position + 2 * size}/exit"
                self.loop_exit_messages[key] = exit_message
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
        index = self.loop_segments[0]
        if repetitions > 1 and (
            self.loop_messages is None or str(index) not in self.loop_messages
        ):
            raise ValueError(
                "Repeated execution requires a segment trained with repeat > 1"
            )
        self.repetitions = (
            *self.repetitions[:index],
            repetitions,
            *self.repetitions[index + 1 :],
        )

    @property
    def needs_tokenizer(self) -> bool:
        return bool(self.navigation or self.kda_stack_heads)

    def bind_tokenizer(self, dictionary):
        if self.needs_tokenizer:
            table = navigation_table(dictionary)
            if len(table) != self.vocab_size:
                raise ValueError("Tokenizer dictionary must match the model vocabulary")
            self._navigation_table = table

    def prepare_navigation(self, tokens, boundaries):
        if self._navigation_table is None:
            raise ValueError("Bind the model tokenizer before using navigation")
        sources = navigation_sources(tokens, boundaries, self._navigation_table)
        receivers = np.flatnonzero(sources[:, 0] >= 0)
        return receivers, sources[receivers]

    def _read(self, position, residual, sources, partial_start):
        if not self.depth_reads or position == 0:
            return residual
        if partial_start is not None:
            sources = (*sources, summarize(residual - partial_start))
        return self.depth_reads[position - 1](residual, sources)

    def _block(
        self,
        index,
        pass_index,
        residual,
        sources,
        group_start,
        has_partial_group,
        previous,
        prepared,
        cu_seqlens,
        cache,
        navigation_reads,
        host_tokens,
        stack_plan,
        message,
        keep_stack=None,
    ):
        block = self.blocks[index]
        spec = self.block_configs[index]
        depth_position = 2 * index
        attention_cache, navigation_cache = (None, None) if cache is None else cache
        partial_start = group_start if has_partial_group else None
        if self.internals is not None:
            self.internals.pass_index = pass_index + 1
        attention = block.attention

        def attention_input(residual):
            x = self._read(depth_position, residual, sources, partial_start)
            if message is not None:
                segment, sublayer = message
                x = self.loop_messages[segment][sublayer](x, previous)
            return block.norm_attention(x)

        def feed_forward(residual, attended):
            residual = residual + attended
            x = self._read(depth_position + 1, residual, sources, group_start)
            if message is not None:
                segment, sublayer = message
                x = self.loop_messages[segment][sublayer + 1](x, previous)
            return residual + block.feed_forward(x)

        if keep_stack is not None:
            gate, memory = attention.checkpointed_memory(
                attention_input,
                residual,
                prepared,
                stack_plan,
                keep_stack=keep_stack,
                disable_recompute=pass_index == 0 or attention.head_dim >= 64,
            )

            def finish(residual, gate, memory):
                return feed_forward(residual, attention.readout(gate, memory))

            residual = checkpoint(finish, residual, gate, memory, use_reentrant=False)
        else:
            x = attention_input(residual)
            options = {}
            if spec.attention == "kda" and self.kda_stack_heads:
                if prepared is None:
                    options = {
                        "host_tokens": host_tokens,
                        "table": self._navigation_table,
                    }
                else:
                    options = {"stack_plan": stack_plan}
            if prepared is None:
                attended, attention_cache = attention.forward_cached(
                    x, cu_seqlens, attention_cache, **options
                )
            else:
                attended = attention(x, prepared, **options)
            residual = feed_forward(residual, attended)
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
        labels=None,
        caches=None,
        navigation_reads=None,
        host_tokens=None,
        stack_plan=None,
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
        residual = group_start = embedding
        sources = (summarize(embedding),) if self.depth_reads else ()
        if self.internals is not None:
            self.internals.rms("residual/embedding", residual)
        offset = 0
        saved_stacks = 0

        for segment, (size, count) in enumerate(
            zip(self.segment_sizes, self.repetitions, strict=True)
        ):
            segment_key = str(segment)
            gated = self.loop_messages is not None and segment_key in self.loop_messages
            close_partial = count > 1 and gated
            observe = self.internals is not None and segment in self.loop_segments
            entry = residual, group_start, sources
            previous = ()
            if observe:
                self.internals.rms(f"residual/seg{segment}/entry", residual)
            for pass_index in range(count):
                residual, group_start, sources = entry
                has_next_pass = pass_index + 1 < count
                export = gated and has_next_pass
                pass_group_start = residual
                deltas = []
                for local in range(size):
                    index = offset + local
                    sublayer = 2 * local
                    message = (segment_key, sublayer) if gated and previous else None
                    args = (
                        index,
                        pass_index,
                        residual,
                        sources,
                        group_start,
                        group_start is not residual,
                        previous,
                        None
                        if prepared is None
                        else prepared[type(self.blocks[index].attention)],
                        cu_seqlens,
                        next(incoming),
                        navigation_reads,
                        host_tokens,
                        stack_plan,
                        message,
                    )
                    if (
                        recompute
                        and self.kda_stack_heads
                        and self.block_configs[index].attention == "kda"
                        and input_ids.device.type == "npu"
                        and self.internals is None
                        and input_ids.numel()
                    ):
                        # Bound saved stack activations on full 64K packs.
                        attention = self.blocks[index].attention
                        keep = pass_index == 0 and (
                            segment == 0
                            or (attention.head_dim == 64 and saved_stacks < 12)
                        )
                        saved_stacks += int(keep)
                        residual, cache = self._block(*args, keep_stack=keep)
                    elif recompute:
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
            if gated and previous:
                merged = self.loop_exit_messages[segment_key](residual, previous)
                if self.depth_reads:
                    sources = (*sources, summarize(merged - residual))
                residual = group_start = merged
            offset += size

        if self.internals is not None:
            self.internals.pass_index = 1
        partial_start = group_start if group_start is not residual else None
        x = self._read(len(self.depth_reads), residual, sources, partial_start)
        hidden = self.norm(x)
        result = (
            self.head(hidden)
            if labels is None
            else linear_cross_entropy(self.head, hidden, labels)
        )
        return result, tuple(outgoing)

    def forward(
        self,
        input_ids,
        cu_seqlens,
        *,
        navigation_reads=None,
        stack_plan=None,
        host_tokens=None,
        labels=None,
    ):
        if (self.kda_stack_heads and stack_plan is None) or (
            self.navigation and navigation_reads is None
        ):
            table = self._navigation_table
            if table is None:
                raise ValueError("Bind the model tokenizer before using trace topology")
            host_np = (
                input_ids.detach().cpu().numpy()
                if host_tokens is None
                else np.asarray(host_tokens)
            )
            if host_np.shape != input_ids.shape:
                raise ValueError("Expected one host token per input token")
            if self.navigation and navigation_reads is None:
                navigation_reads = self.prepare_navigation(host_np, cu_seqlens)
            if self.kda_stack_heads and stack_plan is None:
                stack_plan = prepare_stack_kda(
                    host_np, cu_seqlens, table, input_ids.device
                )
        return self._execute(
            input_ids,
            cu_seqlens,
            navigation_reads=navigation_reads,
            labels=labels,
            stack_plan=stack_plan,
        )[0]

    def forward_cached(self, input_ids, cu_seqlens, caches=None, *, host_tokens=None):
        cu_seqlens = torch.as_tensor(cu_seqlens, dtype=torch.int32)
        if self.needs_tokenizer:
            if self._navigation_table is None:
                raise ValueError("Bind the model tokenizer before using trace topology")
            if host_tokens is None:
                host_tokens = input_ids.detach().cpu().tolist()
        return self._execute(
            input_ids, cu_seqlens, cached=True, caches=caches, host_tokens=host_tokens
        )
