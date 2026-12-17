"""Memory-mapped documents, deterministic selection, and whole-document batches.

Encoding writes tokens.u16, offsets.i64, split.u8, and presentation.u8 directly.
The token stream contains each root board prefix followed by its encoded trace.
Selection filters stored lengths by the recipe's cap, then takes a seeded
permutation prefix. Sampling shuffles that fixed selection once per epoch.
Progress counts documents, so a new presentation target cannot skip documents.

Batches contain int32 input_ids, within-document shifted labels (last position
-100), and int32 cu_seqlens. Whole documents are packed greedily without padding;
a selected document exceeding the microbatch budget is an error.
"""

import random
from array import array
from itertools import chain
from pathlib import Path

import numpy as np

from pondera.data.dataset import load_manifest

PACKED_FORMAT_VERSION = 4
IGNORE_INDEX = -100
SPLIT_CODES = {"train": 0, "val": 1}
PRESENTATION_CODES = {"zero": 0, "full": 1, "random": 2}
_INDEX_CHUNK_SIZE = 1 << 16


def _shuffled_positions(count, seed):
    # Keep the existing Fisher–Yates order with a compact, indexable buffer.
    order = array("I" if count <= 1 << 32 else "Q", range(count))
    random.Random(seed).shuffle(order)
    return np.asarray(order)


def epoch_order(count, seed, epoch):
    """The document shuffle of one epoch of one selection."""
    return _shuffled_positions(count, f"{seed}:packing:epoch:{epoch}")


def pack_batches(lengths, documents_in_order, budget):
    """Greedily pack every document in order; never skip or truncate one."""
    return list(_iter_packs(lengths, documents_in_order, budget))


def _iter_packs(lengths, documents_in_order, budget):
    if budget < 1:
        raise ValueError("token budget must be positive")
    batch, fill = [], 0
    for document in documents_in_order:
        length = int(lengths[document])
        if length > budget:
            raise ValueError(
                f"Document {document} has {length} tokens, exceeding microbatch budget {budget}"
            )
        if fill and fill + length > budget:
            yield batch
            batch, fill = [], 0
        batch.append(document)
        fill += length
    if batch:
        yield batch


class PackedDocuments:
    """Memory-mapped view of an encoded directory, including ineligible rows."""

    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = load_manifest(directory / "packing.json")
        if self.manifest.get("format_version") != PACKED_FORMAT_VERSION:
            raise ValueError(f"Unsupported packed format in {directory}")
        self.directory = directory
        self.tokens = np.memmap(directory / "tokens.u16", np.uint16, mode="r")
        self.offsets = np.memmap(directory / "offsets.i64", np.int64, mode="r")
        self.split = np.memmap(directory / "split.u8", np.uint8, mode="r")
        self.presentation = np.memmap(directory / "presentation.u8", np.uint8, mode="r")
        self.lengths = np.diff(self.offsets)

    def __len__(self):
        return len(self.offsets) - 1

    def document(self, index):
        return np.asarray(
            self.tokens[self.offsets[index] : self.offsets[index + 1]],
            dtype=np.int32,
        )


def select_documents(
    documents, *, seed, count=None, max_document_tokens=None, split="train"
):
    """Select an eligible, nested permutation prefix from stored lengths."""
    cap = (
        documents.manifest["max_document_tokens"]
        if max_document_tokens is None
        else max_document_tokens
    )
    if cap < 1 or (count is not None and count < 1):
        raise ValueError("Document cap and selection count must be positive")
    indices = np.flatnonzero(
        (documents.split == SPLIT_CODES[split]) & (documents.lengths <= cap)
    )
    order = _shuffled_positions(len(indices), f"{seed}:packing:subsets")
    return indices[order[:count]]


def max_selected_length(lengths, indices):
    """Find the longest selected document with bounded indexing scratch space."""
    return max(
        (
            int(lengths[indices[start : start + _INDEX_CHUNK_SIZE]].max())
            for start in range(0, len(indices), _INDEX_CHUNK_SIZE)
        ),
        default=0,
    )


def assemble_batch(documents, batch, epoch=None):
    """One contract batch: packed tokens, shifted labels, boundaries."""
    pieces = [documents.document(document) for document in batch]
    input_ids = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32)
    cu_seqlens = np.zeros(len(batch) + 1, dtype=np.int32)
    np.cumsum([len(piece) for piece in pieces], out=cu_seqlens[1:])
    labels = np.empty(len(input_ids), dtype=np.int32)
    labels[:-1] = input_ids[1:]
    labels[cu_seqlens[1:] - 1] = IGNORE_INDEX
    result = {
        "input_ids": input_ids,
        "labels": labels,
        "cu_seqlens": cu_seqlens,
        "documents": len(batch),
        "tokens": len(input_ids),
    }
    if epoch is not None:
        result["epoch"] = epoch
    return result


def packed_batch_indices(
    documents,
    indices,
    seed,
    budget,
    start_document=0,
    presentations=None,
    max_documents=None,
):
    """Yield (indices, epoch) from consumed-document progress without token IO.

    A fractional presentation takes a prefix of the epoch's shuffled order,
    rounded down to a whole document. Extending that target resumes at the
    next document even when the old target ended with a partial batch.
    """
    if start_document < 0:
        raise ValueError("start_document must be nonnegative")
    if not len(indices):
        raise ValueError("No eligible documents selected")
    if presentations is not None and presentations <= 0:
        raise ValueError("presentations must be positive")
    maximum = max_selected_length(documents.lengths, indices)
    if maximum > budget:
        raise ValueError(
            f"Selected document length {maximum} exceeds microbatch budget {budget}"
        )
    target = None if presentations is None else int(len(indices) * presentations)
    if max_documents is not None:
        if max_documents < 0:
            raise ValueError("max_documents must be nonnegative")
        target = max_documents if target is None else min(target, max_documents)
    consumed = start_document
    while target is None or consumed < target:
        epoch, position = divmod(consumed, len(indices))
        end = (
            len(indices)
            if target is None
            else min(len(indices), position + target - consumed)
        )
        order = epoch_order(len(indices), seed, epoch)[position:end]
        ordered_documents = chain.from_iterable(
            indices[order[start : start + _INDEX_CHUNK_SIZE]]
            for start in range(0, len(order), _INDEX_CHUNK_SIZE)
        )
        for batch in _iter_packs(documents.lengths, ordered_documents, budget):
            consumed += len(batch)
            yield batch, epoch
        del order


def packed_batches(
    documents, indices, seed, budget, start_document=0, presentations=None
):
    """Materialize batches from the deterministic document sequence."""
    for batch, epoch in packed_batch_indices(
        documents, indices, seed, budget, start_document, presentations
    ):
        yield assemble_batch(documents, batch, epoch=epoch)


def balance_packs(lengths, packs, budget):
    """Reassign only the current update's documents, longest first.

    Leave room for the serial state scan of the longest document in each
    pack. If greedy placement gets stuck, the original grouping always fits.
    """
    if len(packs) < 2:
        return packs
    result = [[] for _ in packs]
    load = [0] * len(packs)
    tokens = [0] * len(packs)
    for index in sorted(
        chain.from_iterable(packs), key=lengths.__getitem__, reverse=True
    ):
        size = int(lengths[index])
        rank = min(range(len(packs)), key=load.__getitem__)
        if tokens[rank] + size > budget:
            rank = min(range(len(packs)), key=tokens.__getitem__)
            if tokens[rank] + size > budget:
                return packs
        if not result[rank]:
            load[rank] = size // 2
        result[rank].append(index)
        tokens[rank] += size
        load[rank] += size
    return result
