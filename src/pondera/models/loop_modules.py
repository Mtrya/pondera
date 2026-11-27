"""Modules for looped segment variants: cross-pass messages and LoopRes static keys."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoopMessage(nn.Module):
    """Inkling 2 Mini style message between loop passes.

    Retrieves one message from the previous pass's exported ``(value, inverse_rms)``
    groups -- a plain normalization for one group, a learned attention over the
    groups otherwise -- and merges it into the current state with a low-rank,
    state-dependent gated update ``(1 - forget) * current + gain * message``.

    Fixed for from-scratch training with Hyperball Muon: the gate projection keeps a
    small random init and the gain bias starts away from zero, so gradients reach the
    previous pass at step 0.
    """

    def __init__(self, width: int, rank: int = 16, gain_bias: float = 0.25):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))
        self.scale = width**-0.5
        self.down = nn.Linear(2 * width, rank, bias=False)
        self.up = nn.Linear(rank, 2 * width, bias=False)
        # A zero init would kill the pass-1/pass-2 gradients at step 0, and Hyperball
        # locks zero-radius matrices forever; start from a small random matrix.
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02 / math.sqrt(rank))
        # 1D parameter for AdamW: the forget half starts at 0, the gain half at
        # gain_bias so tanh(gain_bias) ~ 0.245 carries the message at step 0.
        self.gate_bias = nn.Parameter(
            torch.cat([torch.zeros(width), torch.full((width,), float(gain_bias))])
        )
        self.internals = None
        self.internals_position = 0

    def forward(
        self,
        current: torch.Tensor,
        previous: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    ) -> torch.Tensor:
        """Merge ``current`` with the previous pass's exported groups."""
        with torch.autocast(current.device.type, enabled=False):
            norm_vs = [
                value.float() * inverse_rms.float().unsqueeze(-1)
                for value, inverse_rms in previous
            ]
            scores = torch.stack(
                [
                    F.linear(norm_v, self.query.float().unsqueeze(0)).squeeze(-1)
                    * self.scale
                    for norm_v in norm_vs
                ],
                dim=-1,
            )
            probs = scores.softmax(dim=-1)
            message = sum(
                probs[..., index : index + 1] * norm_v
                for index, norm_v in enumerate(norm_vs)
            )
            current_norm = current.float() * torch.rsqrt(
                current.float().square().mean(dim=-1, keepdim=True) + 1e-6
            )
            message_norm = message * torch.rsqrt(
                message.square().mean(dim=-1, keepdim=True) + 1e-6
            )
        hidden = self.down(
            torch.cat((current_norm, message_norm), dim=-1).to(self.down.weight.dtype)
        )
        forget, gain = (
            (self.up(hidden).float() + self.gate_bias.float()).tanh().chunk(2, dim=-1)
        )
        if self.internals is not None:
            key = (
                f"loop_msg/pos{self.internals_position}/pass{self.internals.pass_index}"
            )
            self.internals.mean(f"{key}/forget", forget)
            self.internals.mean(f"{key}/gain", gain)
            if len(norm_vs) > 1:
                self.internals.mean(
                    f"{key}/effective", probs.square().sum(-1).reciprocal()
                )
        return ((1.0 - forget) * current.float() + gain * message).to(current.dtype)


class LoopResStaticKeys(nn.Module):
    """LoopRes factorized static source keys.

    Every readable source carries a fixed ``N(0, 1)`` key vector; a read's per-source
    logit bias is the key's dot product with that read's query. The keys are 1D
    parameters, so ``split_parameters`` routes them to AdamW instead of Hyperball.
    """

    def __init__(
        self, width: int, num_passes: int, entry_sources: int, loop_groups: int
    ):
        super().__init__()
        if min(num_passes, entry_sources, loop_groups) < 1:
            raise ValueError(
                "LoopRes needs at least one pass, entry source and loop group"
            )
        self.loop_groups = loop_groups
        self.entry_keys = nn.ParameterList(
            nn.Parameter(torch.randn(width)) for _ in range(entry_sources)
        )
        self.block_keys = nn.ModuleList(
            nn.ParameterList(
                nn.Parameter(torch.randn(width)) for _ in range(loop_groups)
            )
            for _ in range(num_passes)
        )
        self.update_keys = nn.ModuleList(
            nn.ParameterList(
                nn.Parameter(torch.randn(width)) for _ in range(loop_groups)
            )
            for _ in range(num_passes)
        )

    def bias_for_read(
        self,
        struct_query: torch.Tensor,
        pass_index: int,
        completed_in_pass: int,
        has_partial: bool,
        has_previous: bool,
    ) -> torch.Tensor:
        """Logit biases for a read over ``(*sources, *previous)`` in source order.

        The sources are the entry groups followed by this pass's completed groups;
        the partial group's key is the update key of the block it belongs to, clamped
        to the last block. ``has_previous`` appends the previous pass's groups.
        """
        keys = [*self.entry_keys, *self.block_keys[pass_index][:completed_in_pass]]
        if has_partial:
            keys.append(
                self.update_keys[pass_index][
                    min(completed_in_pass, self.loop_groups - 1)
                ]
            )
        if has_previous:
            keys.extend(self.block_keys[pass_index - 1])
        return torch.stack(keys, dim=0).float() @ struct_query.float()

    def bias_for_exit(
        self, struct_query: torch.Tensor, final_pass_index: int, has_previous: bool
    ) -> torch.Tensor:
        """Logit biases for the loop-exit readout over the entry groups, the final
        pass's groups and, when present, the previous pass's groups."""
        keys = [*self.entry_keys, *self.block_keys[final_pass_index]]
        if has_previous:
            keys.extend(self.block_keys[final_pass_index - 1])
        return torch.stack(keys, dim=0).float() @ struct_query.float()
