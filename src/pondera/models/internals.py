"""Model-internal measurements from one validation batch."""

import math

import torch


class Internals:
    def __init__(self):
        self.pass_index = 1
        self._scalars = {}
        self._token_rms = {}

    def mean(self, key, value):
        self._scalars[key] = value.detach().float().mean()

    def rms(self, key, value, *, token_tail=False):
        square = value.detach().float().square()
        if token_tail:
            per_token = square.mean(dim=-1)
            self._token_rms[key] = per_token.sqrt()
            self._scalars[key] = per_token.mean().sqrt()
        else:
            self._scalars[key] = square.mean().sqrt()

    def report(self):
        if not self._scalars:
            return {}
        result = dict(
            zip(
                self._scalars,
                torch.stack(tuple(self._scalars.values())).tolist(),
                strict=True,
            )
        )
        for key, values in self._token_rms.items():
            result[f"{key}/token_rms_p99"] = float(torch.quantile(values.cpu(), 0.99))
        return result


def attach(model, internals):
    """Collect the next model forward, including depth reads and loop messages."""
    model.internals = internals
    for read in model.depth_reads:
        read.internals = internals
    if model.loop_messages is not None:
        for messages in model.loop_messages.values():
            for message in messages:
                message.internals = internals
        for message in model.loop_exit_messages.values():
            message.internals = internals
    for index, block in enumerate(model.blocks, 1):
        block.attention.internals = internals
        block.attention.internals_name = f"lay{index:02d}"


def detach(model):
    attach(model, None)


def dashboard(record):
    """Flat panel metrics for one validation record's internals."""
    values = {}
    exported = {}
    grouped = {}
    for key, value in record.get("metrics", {}).items():
        parts = key.split("/")
        if key.startswith("residual/") and parts[-1] == "entry":
            values["internal/cross_pass_group_rms/loop_entry"] = value
        elif key.startswith("residual/") and "exit" in parts:
            label = f"internal/loop_exit_rms/pass_{parts[2][4:]}"
            values[f"{label}_p99" if parts[-1] == "token_rms_p99" else label] = value
        elif key.startswith("delta/"):
            exported.setdefault(parts[2], []).append(value)
        elif key.startswith("kda/") and parts[-1] in (
            "stack_gate",
            "chron_gate",
            "stack_retention",
            "chron_retention",
            "stack_read_rms",
        ):
            grouped.setdefault(f"internal/stack_kda/{parts[-1]}", []).append(value)
        elif key.startswith("tree_attn/") and parts[-1] in (
            "root_mass",
            "effective_keys",
            "max_prob",
            "tree_rms",
            "chron_rms",
        ):
            grouped.setdefault(f"internal/tree_attn/{parts[-1]}", []).append(value)
    for pass_key, group in exported.items():
        values[f"internal/cross_pass_group_rms/pass_{pass_key[4:]}_exported_groups"] = (
            math.sqrt(sum(value**2 for value in group) / len(group))
        )
    for panel_key, items in grouped.items():
        values[panel_key] = sum(items) / len(items)
    return values
