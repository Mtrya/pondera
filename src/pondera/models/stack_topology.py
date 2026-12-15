"""Active chess paths and packed attention plans for the visible trace."""

from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

from pondera.models.navigation import BACK, BOARD, ENTER, FINAL, RESET, ROOT


def _moves(ops, in_board):
    moves = 0
    for op in ops:
        if op == ROOT:
            in_board = False
        elif in_board:
            continue
        elif op == BOARD:
            in_board = True
        elif op == ENTER:
            moves += 1
    return moves, in_board


@dataclass
class StackCursor:
    root_done: bool = False
    root: int = -1
    root_tokens: list[int] = field(default_factory=list)
    frames: list[list[int]] = field(default_factory=list)
    in_board: bool = True
    final: bool = False
    final_tip: int = -1
    final_tokens: list[int] = field(default_factory=list)

    def copy(self):
        cursor = copy(self)
        cursor.root_tokens = self.root_tokens.copy()
        cursor.frames = [frame.copy() for frame in self.frames]
        cursor.final_tokens = self.final_tokens.copy()
        return cursor

    def _top_token(self):
        return next((frame[-1] for frame in reversed(self.frames) if frame), self.root)

    def consume(self, index: int, ops: tuple[int, ...]) -> tuple[int, bool]:
        if not self.root_done:
            parent = self.root
            self.root = index
            self.root_tokens.append(index)
            if ROOT in ops:
                self.root_done = True
                self.in_board = False
            return parent, True

        if FINAL in ops:
            self.final = True
            self.frames.clear()
            self.in_board = False
            self.final_tip = index
            self.final_tokens = [index]
            return self.root, True
        if self.final:
            parent = self.final_tip
            self.final_tip = index
            self.final_tokens.append(index)
            return parent, True
        if BACK in ops:
            self.in_board = False
            if self.frames:
                self.frames.pop()
            return self._top_token(), False
        if RESET in ops:
            self.in_board = False
            self.frames.clear()
            return self.root, False

        moves, self.in_board = _moves(ops, self.in_board)
        if moves:
            parent = self._top_token()
            self.frames.append([index])
            self.frames.extend([] for _ in range(moves - 1))
            return parent, True

        if self.frames:
            parent = self._top_token()
            self.frames[-1].append(index)
            return parent, True
        return self.root, False


MAX_SEG_LEN = 16
_GROUP_SIZE = 32


@dataclass(frozen=True)
class StackKdaPlan:
    conv_ancestors: torch.Tensor
    conv_inverse: torch.Tensor
    conv_uses: tuple[torch.Tensor, ...]
    read_token_indices: torch.Tensor
    # Internal rows precede leaves and reads. Each row holds parent, start,
    # stop in token_indices. A read has start == stop.
    segments: torch.Tensor
    token_indices: torch.Tensor
    slots: int
    order: torch.Tensor
    waves: tuple[torch.Tensor, ...]
    groups: torch.Tensor
    child_offsets: torch.Tensor
    children: torch.Tensor


def _stack_links(tokens, start, stop, table, cursor):
    return (cursor.consume(t, table[int(tokens[t])]) for t in range(start, stop))


def _internal_schedule(parent):
    # Pointer jumping gives the depth of every slot, including long chains.
    depth = np.zeros(len(parent), dtype=np.int32)
    ancestor = parent
    while (active := ancestor >= 0).any():
        depth[active] += depth[ancestor[active]] + 1
        ancestor = np.where(active, ancestor[ancestor], -1)
    widths = np.bincount(depth)
    wide = np.flatnonzero(widths > 128)
    # Keep at least the first two levels parallel when present. A tail
    # program owns every descendant of one slot at the cut.
    cut = max(2, int(wide[-1]) + 1 if wide.size else 0)
    order = np.argsort(depth, kind="stable")
    waves = []
    start = 0
    for width in widths[:cut]:
        waves.append(np.arange(start, start + width + 1))
        start += width
    if start < len(parent):
        roots = np.arange(len(parent))
        for slot in order[start + widths[cut] :]:
            roots[slot] = roots[parent[slot]]
        tail = roots[order[start:]]
        sort = np.argsort(tail, kind="stable")
        order[start:] = order[start:][sort]
        waves.append(
            start + np.r_[0, np.flatnonzero(np.diff(tail[sort])) + 1, len(tail)]
        )
    return order, waves


def _convolution_uses(ancestors, indices):
    # Group sources by fan-out so each input gradient is a dense reduction
    # in stable token order. Power-of-two widths keep padding below 2x.
    taps = ancestors.ravel().astype(np.min_scalar_type(len(ancestors)))
    counts = np.bincount(taps, minlength=len(ancestors) + 1)
    starts = counts.cumsum() - counts
    counts[0] = 0  # Constant padding never receives gradients.
    uses = np.argsort(taps, kind="stable")
    widths = np.ceil(np.log2(np.maximum(counts, 1))).astype(int)
    rows = np.argsort(widths, kind="stable")
    buckets = []
    for group in np.split(rows, np.flatnonzero(np.diff(widths[rows])) + 1):
        columns = np.arange(1 << widths[group[0]])
        valid = columns < counts[group, None]
        bucket = np.full(valid.shape, len(taps), dtype=np.int32)
        bucket[valid] = uses[(starts[group, None] + columns)[valid]]
        buckets.append(indices(bucket))
    return indices(np.argsort(rows)), tuple(buckets)


def _stack_kda_plan(parent, write, device, retain=()):
    shifted = np.r_[0, parent + 1]
    a2 = shifted[1:]
    a1 = shifted[a2]
    ancestors = np.stack((shifted[a1], a1, a2, np.arange(1, len(shifted))), axis=1)

    # A write can continue a segment only through its sole consumer. Reads
    # and retained tips also consume their parent and force a boundary.
    uses = np.bincount(shifted, minlength=len(shifted))
    if retain:
        uses[np.asarray(retain) + 1] += 1
    tokens = np.flatnonzero(write)
    reads = np.flatnonzero(~write)
    prev = parent[tokens]
    starts = (prev != tokens - 1) | (prev < 0) | (uses[prev + 1] != 1)
    position = np.arange(len(tokens))
    distance = position - np.maximum.accumulate(np.where(starts, position, 0))
    start = np.flatnonzero(distance % MAX_SEG_LEN == 0)
    stop = np.r_[start[1:], len(tokens)][: len(start)]
    internal = uses[tokens[stop - 1] + 1] != 0
    slots = int(internal.sum())
    slot = np.full(len(shifted), -1, dtype=np.int32)
    slot[tokens[stop[internal] - 1] + 1] = np.arange(slots)
    parent_slots = slot[prev[start] + 1]
    order, waves = _internal_schedule(parent_slots[internal])

    # Group leaves and read-only queries together by initial state.
    leaf = ~internal
    read_pos = len(tokens) + np.arange(len(reads))
    work = np.stack(
        (
            np.r_[parent_slots[leaf], slot[parent[reads] + 1]],
            np.r_[start[leaf], read_pos],
            np.r_[stop[leaf], read_pos],
        ),
        axis=1,
    )
    work = work[np.argsort(work[:, 0], kind="stable")]
    pos = np.arange(len(work))
    boundary = np.diff(work[:, 0], prepend=-2) != 0
    group = np.flatnonzero(
        (pos - np.maximum.accumulate(np.where(boundary, pos, 0))) % _GROUP_SIZE == 0
    )
    groups = slots + np.r_[group, len(work)]
    segments = np.concatenate(
        (
            np.stack((parent_slots[internal], start[internal], stop[internal]), axis=1),
            work,
        )
    )
    # One outgoing gradient per internal slot or group. The incoming
    # gradients for a slot are reduced by its owner in stable CSR order.
    sources = np.r_[parent_slots[internal], work[group, 0]]
    children = np.argsort(sources, kind="stable")
    offsets = np.bincount(sources + 1, minlength=slots + 1).cumsum()

    def indices(values):
        return torch.from_numpy(values.astype(np.int32, copy=False)).to(
            device, non_blocking=True
        )

    inverse, buckets = _convolution_uses(ancestors, indices)
    # Transfer the launch ranges together, keeping host-side grid sizes.
    ranges = indices(np.concatenate(waves)) if waves else None
    plan = StackKdaPlan(
        torch.from_numpy(ancestors).to(device, non_blocking=True),
        inverse,
        buckets,
        indices(reads),
        indices(segments),
        indices(np.r_[tokens, reads]),
        slots,
        indices(order),
        ranges.split(list(map(len, waves))) if waves else (),
        indices(groups),
        indices(offsets),
        indices(children),
    )
    return plan, [int(slot[t + 1]) for t in retain]


@lru_cache(maxsize=2)
def _packed_ops(table):
    # Resolve composites for both possible board contexts once per vocabulary.
    def action(ops, board):
        if FINAL in ops:
            return -FINAL, False
        if BACK in ops:
            return -BACK, False
        if RESET in ops:
            return -RESET, False
        return _moves(ops, board)

    unique = set(table)
    contexts = []
    for board in (False, True):
        lookup = {ops: action(ops, board) for ops in unique}
        contexts.append(tuple(map(lookup.__getitem__, table)))
    return tuple(ROOT in ops for ops in table), contexts


def prepare_stack_kda(tokens, boundaries, table, device):
    # Packed execution only needs the tip to restore on each pop. Avoid
    # allocating a cursor frame and a link tuple per move.
    tokens = np.asarray(tokens).tolist()
    parent = list(range(-1, len(tokens) - 1))
    write = bytearray(b"\x01") * len(tokens)
    roots, actions = _packed_ops(table)
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        start, stop = int(start), int(stop)
        if start == stop:
            continue
        parent[start] = -1
        root = next((t for t in range(start, stop) if roots[tokens[t]]), stop)
        saved = []
        board = False
        tip = root
        for t in range(root + 1, stop):
            moves, board = actions[board][tokens[t]]
            if moves < 0:
                if moves == -FINAL:
                    parent[t] = root
                    for u in range(t + 1, stop):
                        if FINAL in table[tokens[u]]:
                            parent[u] = root
                    break
                if moves == -RESET:
                    saved.clear()
                    tip = root
                elif saved:
                    tip = saved.pop()
                parent[t] = tip
                write[t] = 0
            elif moves or saved:
                parent[t] = tip
                if moves:
                    saved.append(tip)
                    if moves > 1:
                        saved.extend([t] * (moves - 1))
                tip = t
            else:
                parent[t] = root
                write[t] = 0
    return _stack_kda_plan(
        np.asarray(parent, dtype=np.int64), np.frombuffer(write, dtype=bool), device
    )[0]


def prepare_stack_kda_prefill(tokens, table, device):
    cursor = StackCursor()
    parents, writes = zip(
        *_stack_links(tokens, 0, len(tokens), table, cursor), strict=True
    )
    # End a segment at any state that must remain available for a future pop.
    tips = [cursor.root, *(frame[-1] for frame in cursor.frames if frame)]
    if cursor.final:
        tips.append(cursor.final_tip)
    plan, segments = _stack_kda_plan(
        np.asarray(parents), np.asarray(writes), device, tips
    )
    return plan, cursor, zip(tips, segments, strict=True)


@dataclass(frozen=True)
class TreeAttentionDocument:
    start: int
    stop: int
    root_end: int
    branch_indices: torch.Tensor
    branch_mask: torch.Tensor
    branch_lengths: np.ndarray
    branch_indices_cpu: np.ndarray
    branch_mask_cpu: np.ndarray
    _chunk_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def branch_chunks(self, query_chunk):
        chunks = self._chunk_cache.get(query_chunk)
        if chunks is None:
            device = self.branch_indices.device
            built = []
            for offset in range(0, len(self.branch_lengths), query_chunk):
                rows = slice(offset, offset + query_chunk)
                width = int(self.branch_lengths[rows].max())
                flat = np.flatnonzero(self.branch_mask_cpu[rows, :width])
                targets = self.branch_indices_cpu[rows, :width].reshape(-1)[flat]
                built.append(
                    (
                        rows,
                        self.branch_indices[rows, :width],
                        self.branch_mask[rows, :width],
                        torch.from_numpy(flat).to(device, non_blocking=True),
                        torch.from_numpy(targets).to(device, non_blocking=True),
                    )
                )
            chunks = tuple(built)
            self._chunk_cache[query_chunk] = chunks
        return chunks


@dataclass(frozen=True)
class TreeAttentionPlan:
    documents: tuple[TreeAttentionDocument, ...]


def prepare_tree_document(tokens, start, stop, table, device, cursor):
    rows = []
    for index, (_, write) in enumerate(
        _stack_links(tokens, start, stop, table, cursor), start
    ):
        if index <= cursor.root:
            continue
        branch = (
            cursor.final_tokens.copy()
            if cursor.final
            else [t for frame in cursor.frames for t in frame]
        )
        if not write:
            branch.append(index)
        rows.append(branch)

    lengths = np.asarray([len(row) for row in rows], dtype=np.int64)
    width = int(lengths.max(initial=0))
    indices = np.zeros((len(rows), width), dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.bool_)
    for i, row in enumerate(rows):
        indices[i, : len(row)] = np.asarray(row, dtype=np.int64) - start
        mask[i, : len(row)] = True
    return TreeAttentionDocument(
        start,
        stop,
        cursor.root if cursor.root >= 0 else start - 1,
        torch.from_numpy(indices).to(device, non_blocking=True),
        torch.from_numpy(mask).to(device, non_blocking=True),
        lengths,
        indices,
        mask,
    )


def prepare_tree_attention(tokens, boundaries, table, device):
    return TreeAttentionPlan(
        tuple(
            prepare_tree_document(
                tokens, int(start), int(stop), table, device, StackCursor()
            )
            for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
            if start < stop
        )
    )
