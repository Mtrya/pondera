"""Cross-pass gated message for repeated segments."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoopMessage(nn.Module):
    """Gated cross-pass message between repeated segment passes.

    Retrieves one message from the previous pass's exported ``(value, inverse_rms)``
    groups -- a plain normalization for one group, a learned attention over the
    groups otherwise -- and merges it into the current state with a low-rank,
    state-dependent gated update ``(1 - forget) * current + gain * message``.

    Initialized for from-scratch training with Hyperball Muon: the gate projection
    keeps a small random init and the gain bias starts away from zero, so gradients
    reach the previous pass at step 0.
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
        if (
            current.device.type == "npu"
            and self.internals is None
            and len(previous) == 2
            and current.ndim == 2
            and current.numel()
            and current.shape[1] == self.query.numel()
            and current.shape[1] <= 1024
            and all(
                value.shape == current.shape and inverse.shape == current.shape[:1]
                for value, inverse in previous
            )
            and all(
                t.dtype == torch.float32 and t.is_contiguous()
                for t in (
                    current,
                    self.query,
                    self.gate_bias,
                    *previous[0],
                    *previous[1],
                )
            )
        ):
            from pondera.models._gates_triton import loop_message

            return loop_message(self, current, previous)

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
