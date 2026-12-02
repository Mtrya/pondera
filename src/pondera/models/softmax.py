"""Packed causal grouped-query softmax attention and block operations."""

from dataclasses import dataclass
from functools import cache

import torch
from torch import nn

from pondera.models.stack_topology import (
    StackCursor,
    TreeAttentionPlan,
    prepare_tree_document,
)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        if x.device.type == "npu" and x.dtype == self.weight.dtype == torch.float32:
            import torch_npu

            return torch_npu.npu_rms_norm(x, self.weight, epsilon=self.eps)[0]
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight


def situ_glu(gate, up):
    """SiTU-GLU: (4·tanh(g/4) ⊙ σ(g)) ⊙ (25·tanh(u/25)), |output| ≤ 100."""
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
        25.0 * torch.tanh(up / 25.0)
    )


def eager_varlen_attention(q, k, v, cu_seqlens, is_causal=True):
    """Per-document causal SDPA; the exact reference for the fused path."""
    outputs = []
    group = q.shape[1] // k.shape[1]
    for start, stop in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        qs = q[start:stop].transpose(0, 1).unsqueeze(0)
        ks = k[start:stop].repeat_interleave(group, dim=1).transpose(0, 1).unsqueeze(0)
        vs = v[start:stop].repeat_interleave(group, dim=1).transpose(0, 1).unsqueeze(0)
        outputs.append(
            nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=is_causal)
            .squeeze(0)
            .transpose(0, 1)
        )
    return torch.cat(outputs) if outputs else q.new_empty(0, *q.shape[1:])


@cache
def _npu_causal_mask(device):
    # Reuse across layers, including when inference precedes training.
    with torch.inference_mode(False):
        return torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1)


def _npu_varlen_attention(q, k, v, ends):
    import torch_npu

    if not ends:
        return q.new_empty(0, *q.shape[1:])
    mask = _npu_causal_mask(q.device)
    outputs = []
    start = 0
    # Bound each operator call's document count without changing the batch.
    for offset in range(0, len(ends), 1024):
        group = ends[offset : offset + 1024]
        stop = group[-1]
        local_ends = [end - start for end in group] if start else group
        outputs.append(
            torch_npu.npu_fusion_attention(
                q[start:stop],
                k[start:stop],
                v[start:stop],
                head_num=q.shape[1],
                input_layout="TND",
                scale=q.shape[-1] ** -0.5,
                keep_prob=1.0,
                actual_seq_qlen=local_ends,
                actual_seq_kvlen=local_ends,
                atten_mask=mask,
                sparse_mode=2,
            )[0]
        )
        start = stop
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def varlen_attention(
    q, k, v, cu_seqlens, is_causal=True, max_seqlen=None, sequence_ends=None
):
    """Causal GQA over packed documents: [T, H, D] × [T, H_kv, D]² → [T, H, D].

    CUDA and NPU half-precision use fused varlen kernels; everything else
    falls back to the per-document eager path (also the fp32 reference).
    Incremental decode (one query against a longer history) is always eager:
    a single query already sees its whole past, so no causal mask applies.
    """
    if is_causal and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        if max_seqlen is None:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
        return torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 0.0, True, False
        )[0]
    if (
        is_causal
        and q.device.type == "npu"
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] <= 512
    ):
        if sequence_ends is None:
            sequence_ends = cu_seqlens[1:].tolist()
        return _npu_varlen_attention(q, k, v, sequence_ends)
    return eager_varlen_attention(q, k, v, cu_seqlens, is_causal)


def tree_varlen_attention(q, k, v, tree_plan, query_chunk=4096):
    """Causal attention over the root prefix and each query's active branch."""
    group = q.shape[1] // k.shape[1]
    scale = q.shape[-1] ** -0.5
    outputs = []
    for doc in tree_plan.documents:
        start, root_stop = doc.start, doc.root_end + 1
        root_len = root_stop - start
        outputs.append(
            eager_varlen_attention(
                q[start:root_stop],
                k[start:root_stop],
                v[start:root_stop],
                torch.tensor([0, root_len]),
            )
        )
        if root_stop == doc.stop:
            continue
        k_root = k[start:root_stop].repeat_interleave(group, dim=1).float()
        v_root = v[start:root_stop].repeat_interleave(group, dim=1).float()
        branch_width = doc.branch_indices.shape[1]
        with torch.autocast(device_type=q.device.type, enabled=False):
            for offset in range(0, doc.stop - root_stop, query_chunk):
                end = min(offset + query_chunk, doc.stop - root_stop)
                query = q[root_stop + offset : root_stop + end].float()
                scores_root = torch.einsum("qhd,rhd->qhr", query, k_root) * scale
                if branch_width:
                    indices = doc.branch_indices[offset:end]
                    mask = doc.branch_mask[offset:end, None, :]
                    k_branch = k[indices].repeat_interleave(group, dim=2).float()
                    v_branch = v[indices].repeat_interleave(group, dim=2).float()
                    scores_branch = (
                        torch.einsum("qhd,qbhd->qhb", query, k_branch) * scale
                    )
                    scores_branch = scores_branch.masked_fill(~mask, -torch.inf)
                    probs = torch.cat((scores_root, scores_branch), dim=-1).softmax(
                        dim=-1
                    )
                    p_root, p_branch = probs.split((root_len, branch_width), dim=-1)
                    out = torch.einsum("qhr,rhd->qhd", p_root, v_root)
                    out = out + torch.einsum("qhb,qbhd->qhd", p_branch, v_branch)
                else:
                    out = torch.einsum(
                        "qhr,rhd->qhd", scores_root.softmax(dim=-1), v_root
                    )
                outputs.append(out.to(v.dtype))
    return torch.cat(outputs) if outputs else q.new_empty(0, *q.shape[1:])


@dataclass(frozen=True)
class TreeAttentionCache:
    position: int
    cursor: StackCursor
    root_kv: tuple[torch.Tensor, torch.Tensor]
    frame_kvs: tuple[tuple[torch.Tensor, torch.Tensor] | None, ...]
    final_kv: tuple[torch.Tensor, torch.Tensor] | None


def _append_kv(prior, new):
    if prior is None:
        return new
    return tuple(
        torch.cat((old, current)) for old, current in zip(prior, new, strict=True)
    )


class CausalSelfAttention(nn.Module):
    @staticmethod
    def prepare(cu_seqlens, device):
        """Compute shared sequence metadata on the host once per forward."""
        cu = torch.as_tensor(cu_seqlens, dtype=torch.int32, device="cpu")
        lengths = cu[1:] - cu[:-1]
        maximum = int(lengths.max()) if lengths.numel() else 0
        device = torch.device(device)
        ends = cu[1:].tolist() if device.type == "npu" else None
        if device.type == "cuda":
            cu = cu.to(device, non_blocking=True)
        return cu, maximum, ends

    def __init__(self, hidden_size, num_heads, num_kv_heads, *, tree_attention=False):
        super().__init__()
        if hidden_size % num_heads or num_heads % num_kv_heads:
            raise ValueError("Head counts must divide each other and the width")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.tree_attention = tree_attention
        if tree_attention:
            self.tree_kv_heads = num_kv_heads // 2
            self.chron_kv_heads = num_kv_heads - self.tree_kv_heads
            group = num_heads // num_kv_heads
            self.chron_heads = self.chron_kv_heads * group
            self.tree_heads = self.tree_kv_heads * group
        self.q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def _project(self, x, *, value_input=None):
        shape = (x.shape[0], self.num_kv_heads, self.head_dim)
        return (
            self.q(x).view(x.shape[0], self.num_heads, self.head_dim),
            self.k(x).view(shape),
            self.v(x if value_input is None else value_input).view(shape),
        )

    def forward(self, x, prepared, *, tree_plan=None):
        q, k, v = self._project(x)
        return self.attend_projected(q, k, v, prepared, tree_plan=tree_plan)

    def attend_projected(self, q, k, v, prepared, *, tree_plan=None):
        cu_seqlens, maximum, ends = prepared
        if self.tree_attention:
            chron, tree = self._split(q, k, v)
            attended = varlen_attention(
                *chron, cu_seqlens, max_seqlen=maximum, sequence_ends=ends
            )
            branch = tree_varlen_attention(*tree, tree_plan)
            return self.o(torch.cat((attended, branch), dim=1).flatten(1))
        return self.o(
            varlen_attention(
                q, k, v, cu_seqlens, max_seqlen=maximum, sequence_ends=ends
            ).flatten(1)
        )

    def _split(self, q, k, v):
        return (
            (
                q[:, : self.chron_heads].contiguous(),
                k[:, : self.chron_kv_heads].contiguous(),
                v[:, : self.chron_kv_heads].contiguous(),
            ),
            (
                q[:, self.chron_heads :],
                k[:, self.chron_kv_heads :],
                v[:, self.chron_kv_heads :],
            ),
        )

    def _tree_prefill(self, q, k, v, tokens, table):
        cursor = StackCursor()
        doc = prepare_tree_document(tokens, 0, len(tokens), table, q.device, cursor)
        attended = tree_varlen_attention(q, k, v, TreeAttentionPlan((doc,)))

        def select(indices):
            if not indices:
                return None
            index = torch.tensor(indices, device=k.device)
            return k.index_select(0, index), v.index_select(0, index)

        return attended, TreeAttentionCache(
            len(tokens),
            cursor,
            (k[: doc.root_end + 1].clone(), v[: doc.root_end + 1].clone()),
            tuple(select(frame) for frame in cursor.frames),
            select(cursor.final_tokens),
        )

    def _tree_step(self, q, k, v, cu_seqlens, cache, token, table):
        cursor = cache.cursor.copy()
        position = cache.position
        _, write = cursor.consume(position, table[int(token)])
        root_kv, final_kv = cache.root_kv, cache.final_kv
        frame_kvs = list(cache.frame_kvs[: len(cursor.frames)])
        new = k.clone(), v.clone()
        if write:
            if position == cursor.root:
                root_kv = _append_kv(root_kv, new)
            elif cursor.final:
                prior = final_kv if len(cursor.final_tokens) > 1 else None
                final_kv = _append_kv(prior, new)
            elif len(cursor.frames) > len(frame_kvs):
                frame_kvs.append(new)
                frame_kvs.extend([None] * (len(cursor.frames) - len(frame_kvs)))
            else:
                frame_kvs[-1] = _append_kv(frame_kvs[-1], new)
        active = [root_kv, *(kv for kv in frame_kvs if kv is not None)]
        if final_kv is not None:
            active.append(final_kv)
        if not write:
            active.append(new)
        keys, values = (torch.cat(part) for part in zip(*active, strict=True))
        attended = varlen_attention(q, keys, values, cu_seqlens, is_causal=False)
        return attended, TreeAttentionCache(
            position + 1, cursor, root_kv, tuple(frame_kvs), final_kv
        )

    def forward_cached(
        self, x, cu_seqlens, cache=None, *, host_tokens=None, table=None
    ):
        """One document or an incremental step, with a separate cache per layer."""
        q, k, v = self._project(x)
        return self.attend_projected_cached(
            q, k, v, cu_seqlens, cache, host_tokens=host_tokens, table=table
        )

    def attend_projected_cached(
        self, q, k, v, cu_seqlens, cache, *, host_tokens=None, table=None
    ):
        if self.tree_attention:
            if len(cu_seqlens) != 2 or not len(q):
                raise ValueError("Cached decoding requires one nonempty document")
            if host_tokens is None or len(q) != len(host_tokens):
                raise ValueError("Expected one host token per input token")
            if cache is not None and len(q) != 1:
                raise ValueError("Cached softmax decoding consumes one new token")
            chron, tree = self._split(q, k, v)
            q_chron, k_chron, v_chron = chron
            if cache is None:
                cu, maximum, ends = self.prepare(cu_seqlens, q.device)
                attended = varlen_attention(
                    *chron, cu, max_seqlen=maximum, sequence_ends=ends
                )
                branch, tree_cache = self._tree_prefill(*tree, host_tokens, table)
                chron_cache = k_chron, v_chron
            else:
                chron_cache = _append_kv(cache[0], (k_chron, v_chron))
                attended = varlen_attention(
                    q_chron, *chron_cache, cu_seqlens, is_causal=False
                )
                branch, tree_cache = self._tree_step(
                    *tree, cu_seqlens, cache[1], host_tokens[0], table
                )
            out = self.o(torch.cat((attended, branch), dim=1).flatten(1))
            return out, (chron_cache, tree_cache)
        if cache is None:
            return self.attend_projected(q, k, v, self.prepare(cu_seqlens, q.device)), (
                k,
                v,
            )
        if q.shape[0] != 1:
            raise ValueError("Cached softmax decoding consumes one new token")
        k = torch.cat([cache[0], k], dim=0)
        v = torch.cat([cache[1], v], dim=0)
        out = self.o(varlen_attention(q, k, v, cu_seqlens, is_causal=False).flatten(1))
        return out, (k, v)
