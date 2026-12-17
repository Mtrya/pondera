"""Muon (momentum orthogonalized by Newton–Schulz) plus the frozen split.

Muon owns 2D hidden matrices; AdamW owns embeddings, the output head,
norms, biases, and scalars. The split is identical for every architecture.
The update follows Keller Jordan's original Muon: the orthogonalized
update is scaled by sqrt(max(1, fan_out / fan_in)), and the Newton–Schulz
iteration uses the standard five steps.

Hyperball optionally fixes hidden-matrix and update Frobenius norms using
the initial matrix radius (https://arxiv.org/abs/2606.16899).
"""

import torch
import torch.distributed as dist
from torch import nn


def newton_schulz5(gradient):
    """Orthogonalize a matrix with the quintic Newton–Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = gradient.bfloat16()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if transposed else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, *, hyperball=False):
        super().__init__(params, dict(lr=lr, hyperball=hyperball))

    def shard(self):
        """Assign whole matrices to DDP ranks, balancing communication by size."""
        self.rank = dist.get_rank()
        world = dist.get_world_size()
        params = self.param_groups[0]["params"]
        self.shards = [[] for _ in range(world)]
        sizes = [0] * world
        for p in sorted(params, key=torch.Tensor.numel, reverse=True):
            owner = min(range(world), key=sizes.__getitem__)
            self.shards[owner].append(p)
            sizes[owner] += p.numel()
        self.capacity = max(sizes)
        local = set(self.shards[self.rank])
        for p in list(self.state):
            if p not in local:
                del self.state[p]

    def _gather(self, tensors, capacity):
        sample = self.param_groups[0]["params"][0]
        send = sample.new_zeros(capacity)
        if tensors:
            torch.cat(
                [t.reshape(-1) for t in tensors],
                out=send[: sum(t.numel() for t in tensors)],
            )
        recv = sample.new_empty(len(self.shards), capacity)
        dist.all_gather_into_tensor(recv.view(-1), send)
        return recv

    def checkpoint_state(self):
        """Collect portable optimizer state on save, including never-used parameters."""
        result = self.state_dict()
        if not hasattr(self, "shards"):
            return result
        group = self.param_groups[0]
        params = group["params"]
        indices = dict(zip(params, result["param_groups"][0]["params"], strict=True))
        keys = (
            ["momentum_buffer", "radius"] if group["hyperball"] else ["momentum_buffer"]
        )
        shard = self.shards[self.rank]
        flags = params[0].new_tensor([p in self.state for p in shard])
        values = [self.state[p][key] for p in shard if p in self.state for key in keys]
        data = self._gather(
            [flags, *values], self.capacity + 2 * max(map(len, self.shards))
        )
        if self.rank == 0:
            for row, shard in zip(data, self.shards, strict=True):
                offset = len(shard)
                for p, active in zip(shard, row[:offset].tolist(), strict=True):
                    if active:
                        state = {}
                        for key in keys:
                            size = p.numel() if key == "momentum_buffer" else 1
                            state[key] = row[offset : offset + size].view(
                                p.shape if key == "momentum_buffer" else ()
                            )
                            offset += size
                        result["state"][indices[p]] = state
        return result

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            for param in (
                self.shards[self.rank] if hasattr(self, "shards") else group["params"]
            ):
                if param.grad is None:
                    continue
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param.grad)
                buffer = state["momentum_buffer"]
                buffer.lerp_(param.grad, 1 - 0.95)
                update = newton_schulz5(param.grad.lerp(buffer, 0.95))
                if group["hyperball"]:
                    if "radius" not in state:
                        state["radius"] = param.norm().detach().clone()
                    radius = state["radius"]
                    update = update.to(param.dtype)
                    # Hyperball Eq. (1): normalize the update, then project the
                    # resulting weight back to its initial Frobenius radius.
                    update.mul_(radius / update.norm().clamp_min(1e-30))
                    if lr == 1:
                        # A unit step can cancel the matrix. Zero has no projection.
                        candidate = param - update
                        norm = candidate.norm()
                        projected = candidate * (radius / norm.clamp_min(1e-30))
                        param.copy_(torch.where(norm == 0, param, projected))
                    else:
                        param.add_(update, alpha=-lr)
                        param.mul_(radius / param.norm().clamp_min(1e-30))
                else:
                    scale = max(1, param.shape[-2] / param.shape[-1]) ** 0.5
                    param.add_(update.to(param.dtype), alpha=-lr * scale)
        if hasattr(self, "shards"):
            gathered = self._gather(self.shards[self.rank], self.capacity)
            params, updates = [], []
            for rank, shard in enumerate(self.shards):
                if rank != self.rank and shard:
                    sizes = [p.numel() for p in shard]
                    parts = gathered[rank, : sum(sizes)].split(sizes)
                    params.extend(shard)
                    updates.extend(
                        v.view_as(p) for v, p in zip(parts, shard, strict=True)
                    )
            if params:
                torch._foreach_copy_(params, updates)
        return loss


def split_parameters(model: nn.Module):
    """Separate trainable hidden matrices from embeddings, head and gains."""
    muon, adamw = [], []
    embeddings = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim == 2
            and id(param) not in embeddings
            and not name.startswith("head.")
        ):
            muon.append(param)
        else:
            adamw.append(param)
    return muon, adamw


def build_optimizers(model, *, optimizer, muon_lr, adamw_lr, adamw_weight_decay):
    muon_params, adamw_params = split_parameters(model)
    return [
        Muon(muon_params, lr=muon_lr, hyperball=optimizer == "hyperball"),
        torch.optim.AdamW(
            adamw_params,
            lr=adamw_lr,
            betas=(0.9, 0.95),
            eps=1e-10,
            weight_decay=adamw_weight_decay,
        ),
    ]
