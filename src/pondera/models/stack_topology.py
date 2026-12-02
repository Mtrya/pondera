"""Active chess paths and packed attention plans for the visible trace."""

from copy import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from pondera.models.navigation import BACK, BOARD, ENTER, FINAL, RESET, ROOT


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

        if self.in_board:
            if ROOT in ops:
                self.in_board = False
        elif BOARD in ops:
            self.in_board = True
        elif ENTER in ops:
            parent = self._top_token()
            self.frames.append([index])
            self.frames.extend([] for _ in range(ops.count(ENTER) - 1))
            return parent, True

        if self.frames:
            parent = self._top_token()
            self.frames[-1].append(index)
            return parent, True
        return self.root, False


@dataclass(frozen=True)
class StackKdaWave:
    token_indices: torch.Tensor
    cu_cpu: torch.Tensor
    cu_device: torch.Tensor
    parent_local_ids: torch.Tensor


@dataclass(frozen=True)
class StackKdaPlan:
    conv_ancestors: torch.Tensor
    waves: tuple[StackKdaWave, ...]
    read_token_indices: torch.Tensor
    read_seg_ids: torch.Tensor


def _stack_links(tokens, start, stop, table, cursor):
    return (cursor.consume(t, table[int(tokens[t])]) for t in range(start, stop))


def _stack_kda_plan(links, device, retain=()):
    parents = [parent for parent, _ in links]
    shifted = np.asarray([-1, *parents], dtype=np.int64) + 1
    a2 = shifted[1:]
    a1 = shifted[a2]
    ancestors = np.stack((shifted[a1], a1, a2, np.arange(1, len(shifted))), axis=1)

    child_counts = [0] * len(links)
    ends = set(retain)
    reads = []
    for index, (parent, write) in enumerate(links):
        if write:
            if parent >= 0:
                child_counts[parent] += 1
        else:
            reads.append(index)
            ends.add(parent)

    segments = [None] * len(links)
    waves = []
    for index, (parent, write) in enumerate(links):
        if not write:
            continue
        if parent >= 0 and child_counts[parent] == 1 and parent not in ends:
            wave, local = segments[parent]
            waves[wave][local][0].append(index)
        else:
            wave, parent_local = (0, -1) if parent < 0 else segments[parent]
            if parent >= 0:
                wave += 1
            if wave == len(waves):
                waves.append([])
            local = len(waves[wave])
            waves[wave].append(([index], parent_local))
        segments[index] = wave, local

    def indices(values):
        return torch.as_tensor(values, dtype=torch.long).to(device, non_blocking=True)

    wave_offsets = []
    prepared_waves = []
    offset = 0
    for wave in waves:
        wave_offsets.append(offset)
        offset += len(wave)
        tokens, parent_ids = [], []
        cu = [0]
        for segment, parent_local in wave:
            tokens.extend(segment)
            cu.append(len(tokens))
            parent_ids.append(parent_local)
        cu_cpu = torch.tensor(cu, dtype=torch.long)
        prepared_waves.append(
            StackKdaWave(
                indices(tokens),
                cu_cpu,
                cu_cpu.to(device, non_blocking=True),
                indices(parent_ids),
            )
        )

    def segment_id(index):
        if index < 0:
            return -1
        wave, local = segments[index]
        return wave_offsets[wave] + local

    plan = StackKdaPlan(
        indices(ancestors),
        tuple(prepared_waves),
        indices(reads),
        indices([segment_id(parents[t]) for t in reads]),
    )
    return plan, [segment_id(t) for t in retain]


def prepare_stack_kda(tokens, boundaries, table, device):
    links = [
        link
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
        for link in _stack_links(tokens, int(start), int(stop), table, StackCursor())
    ]
    return _stack_kda_plan(links, device)[0]


def prepare_stack_kda_prefill(tokens, table, device):
    cursor = StackCursor()
    links = list(_stack_links(tokens, 0, len(tokens), table, cursor))
    # End a segment at any state that must remain available for a future pop.
    tips = [cursor.root, *(frame[-1] for frame in cursor.frames if frame)]
    if cursor.final:
        tips.append(cursor.final_tip)
    plan, segments = _stack_kda_plan(links, device, tips)
    return plan, cursor, zip(tips, segments, strict=True)


@dataclass(frozen=True)
class TreeAttentionDocument:
    start: int
    stop: int
    root_end: int
    branch_indices: torch.Tensor
    branch_mask: torch.Tensor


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

    width = max(map(len, rows), default=0)
    indices = np.zeros((len(rows), width), dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.bool_)
    for i, row in enumerate(rows):
        indices[i, : len(row)] = row
        mask[i, : len(row)] = True
    return TreeAttentionDocument(
        start,
        stop,
        cursor.root if cursor.root >= 0 else start - 1,
        torch.from_numpy(indices).to(device, non_blocking=True),
        torch.from_numpy(mask).to(device, non_blocking=True),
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
