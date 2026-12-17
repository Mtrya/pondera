"""Shared source and destination factors for the atomic move logits."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from pondera.chess.domain import SQUARE_TO_IDX
from pondera.chess.vocabulary import IDX_TO_UCI_MOVE, MOVE, VALUE


class FactorizedMoveHead(nn.Linear):
    """Keep a distinct weight per token and share factors among board moves."""

    def __init__(self, hidden_size, vocab_size):
        if vocab_size < VALUE:
            raise ValueError(
                "A factorized move head requires the complete move vocabulary"
            )
        super().__init__(hidden_size, vocab_size, bias=False)
        self.source = nn.Parameter(torch.zeros(64, hidden_size))
        self.destination = nn.Parameter(torch.zeros(64, hidden_size))
        coordinates = [
            (MOVE + index, SQUARE_TO_IDX[move[:2]], SQUARE_TO_IDX[move[2:4]])
            for index, move in IDX_TO_UCI_MOVE.items()
            if move != "<claim_draw>"
        ]
        for name, indices in zip(
            ("move_ids", "sources", "destinations"), zip(*coordinates), strict=True
        ):
            self.register_buffer(name, torch.tensor(indices), persistent=False)

    def effective_weight(self):
        factors = self.source[self.sources] + self.destination[self.destinations]
        return torch.index_add(self.weight, 0, self.move_ids, factors)

    def forward(self, hidden):
        return F.linear(hidden, self.effective_weight())


def _chunk_loss(hidden, weight, labels):
    logits = F.linear(hidden, weight)
    return F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")


def linear_cross_entropy(head, hidden, labels):
    """Bound both logits and saved log probabilities to one token chunk."""
    weight = (
        head.effective_weight() if isinstance(head, FactorizedMoveHead) else head.weight
    )
    labels = labels.reshape(-1)
    chunks = zip(hidden.split(4096), labels.split(4096), strict=True)
    total = sum(
        checkpoint(
            _chunk_loss, x, weight, y, use_reentrant=False, preserve_rng_state=False
        )
        for x, y in chunks
    )
    return total / (labels != -100).sum().clamp_min(1)
