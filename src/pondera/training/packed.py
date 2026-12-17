"""Minimal trainer for the frozen packed batch contract.

Muon owns hidden matrices, AdamW the rest (training/muon.py). Each optimizer
update has a global budget of whole-document packs. Each pack's next-token
CE is weighted by its share of the update's labeled tokens. Resume starts
at the saved number of consumed documents in a fixed selection and shuffled
epoch order. Data-parallel ranks consume interleaved packs, and the DDP
gradient average is rescaled to the global labeled-token count.
"""

import hashlib
import importlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from pondera.chess.merge import MergeDictionary
from pondera.chess.vocabulary import END, FINAL
from pondera.data.packing import (
    PackedDocuments,
    assemble_batch,
    balance_packs,
    max_selected_length,
    pack_batches,
    packed_batch_indices,
    select_documents,
)
from pondera.models import PonderaModel
from pondera.models.internals import Internals, attach, dashboard, detach
from pondera.models.stack_topology import prepare_stack_kda
from pondera.training.config import DEFAULT_CONFIG_PATH, TrainConfig, load_config
from pondera.training.muon import build_optimizers
from pondera.training.probe import PuzzleProbe

CHECKPOINT_FORMAT_VERSION = 4


def _module(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def _distributed(device):
    device = torch.device(device)
    if device.type == "npu":
        importlib.import_module("torch_npu")
    if dist.is_initialized():
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank = 0
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size > 1:
            backend = {"cuda": "nccl", "npu": "hccl"}.get(device.type, "gloo")
            dist.init_process_group(backend)
            rank = dist.get_rank()
    if world_size > 1 and device.type in {"cuda", "npu"}:
        local_rank = device.index
        if local_rank is None:
            local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        device = torch.device(device.type, local_rank)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        else:
            torch.npu.set_device(device)
    return device, rank, world_size


def _reduce(value, device, op=dist.ReduceOp.SUM):
    if not dist.is_initialized():
        return value
    tensor = torch.as_tensor(value, device=device)
    dist.all_reduce(tensor, op=op)
    return tensor.tolist()


def _lr_scale(progress, warmup_fraction, min_lr_ratio):
    if progress < warmup_fraction:
        return progress / warmup_fraction
    decay = (progress - warmup_fraction) / (1 - warmup_fraction)
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * decay)) / 2


def _prepare_update(stream, documents, config, model, rank, world_size):
    entries = list(islice(stream, config.packs_per_update))
    packs = balance_packs(
        documents.lengths, [ids for ids, _ in entries], config.max_pack_tokens
    )
    tokens = sum(int(documents.lengths[ids].sum()) for ids in packs)
    count = sum(map(len, packs))
    batches = []
    for start in range(0, len(packs), world_size):
        i = start + rank
        batch = assemble_batch(documents, packs[i] if i < len(packs) else [])
        if batch["tokens"] and model.needs_tokenizer:
            ids = batch["input_ids"]
            boundaries = batch["cu_seqlens"].tolist()
            if model.navigation:
                batch["navigation_reads"] = model.prepare_navigation(ids, boundaries)
            if model.kda_stack_heads:
                batch["stack_plan"] = prepare_stack_kda(
                    ids, boundaries, model._navigation_table, "cpu"
                )
        batches.append(batch)
    return batches, tokens, count, len(packs), entries[-1][1]


def _move(batch, device):
    return {
        "host_input_ids": batch["input_ids"],
        "navigation_reads": batch.get("navigation_reads"),
        "stack_plan": batch["stack_plan"].to(device) if "stack_plan" in batch else None,
        "input_ids": torch.as_tensor(
            batch["input_ids"], dtype=torch.long, device=device
        ),
        "labels": torch.as_tensor(batch["labels"], dtype=torch.long, device=device),
        "cu_seqlens": batch["cu_seqlens"].tolist(),
        "labeled_tokens": batch["tokens"] - batch["documents"],
    }


def _forward(model, batch, *, labels=None):
    raw_model = _module(model)
    device_type = raw_model.token_embedding.weight.device.type
    options = {}
    if raw_model.needs_tokenizer and "host_input_ids" in batch:
        options["host_tokens"] = batch["host_input_ids"]
        options["navigation_reads"] = batch.get("navigation_reads")
        options["stack_plan"] = batch.get("stack_plan")
    with torch.autocast(
        device_type=device_type,
        dtype=torch.bfloat16,
        enabled=device_type in {"cuda", "npu"},
    ):
        return model(batch["input_ids"], batch["cu_seqlens"], labels=labels, **options)


def _loss(model, batch):
    if not batch["input_ids"].numel():
        # An idle rank participates in DDP with zero gradient and no presented tokens.
        moved = {
            "input_ids": batch["input_ids"].new_zeros(1),
            "host_input_ids": [0],
            "cu_seqlens": [0, 1],
        }
        return _forward(model, moved).float().sum() * 0.0, 0
    return _forward(model, batch, labels=batch["labels"]), batch["labeled_tokens"]


def _final_positions(host_ids, boundaries):
    """Locate each document's FINAL decision position and post-decision suffix."""
    decision_positions = []
    suffix_positions = []
    for start, stop in zip(boundaries[:-1].tolist(), boundaries[1:].tolist()):
        document = host_ids[start:stop]
        finals = np.flatnonzero(document == FINAL)
        if not len(finals):
            continue
        final_index = int(finals[-1])
        if final_index + 1 < len(document):
            decision_positions.append(start + final_index)
        ends = np.flatnonzero(document[final_index + 1 :] == END)
        suffix_stop = (
            final_index + 1 + int(ends[0]) - 1 if len(ends) else len(document) - 1
        )
        if suffix_stop > final_index + 1:
            suffix_positions.extend(range(start + final_index + 1, start + suffix_stop))
    return decision_positions, suffix_positions


def _validation_token_losses(model, moved):
    logits = _forward(model, moved).float()
    return (
        F.cross_entropy(logits, moved["labels"], ignore_index=-100, reduction="none")
        .cpu()
        .numpy()
        .astype(np.float64)
    )


@torch.no_grad()
def validation_loss(
    model,
    documents,
    budget,
    device,
    indices,
    rank=0,
    world_size=1,
    *,
    collect_internals=False,
    document_losses=None,
    final_metrics=None,
):
    model = _module(model)
    batches = pack_batches(documents.lengths, indices, budget)
    internals = Internals() if collect_internals and rank == 0 and batches else None
    total_loss = 0.0
    total_labeled = 0
    decision_loss_sum = 0.0
    decision_count = 0
    suffix_loss_sum = 0.0
    suffix_count = 0
    report = {}
    if document_losses is not None:
        positions = {int(document): i for i, document in enumerate(indices)}
        sums = np.zeros(len(indices), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        for i, batch in enumerate(batches[rank::world_size]):
            probe = i == 0 and internals is not None
            packed = assemble_batch(documents, list(batch))
            moved = _move(packed, device)
            if probe:
                attach(model, internals)
            try:
                token_losses = _validation_token_losses(model, moved)
            finally:
                if probe:
                    detach(model)
            if document_losses is None:
                total_loss += float(token_losses.sum())
                total_labeled += moved["labeled_tokens"]
            else:
                losses = np.add.reduceat(token_losses, packed["cu_seqlens"][:-1])
                sums[[positions[int(index)] for index in batch]] = losses
            decision_positions, suffix_positions = _final_positions(
                packed["input_ids"], packed["cu_seqlens"]
            )
            if decision_positions:
                decision_loss_sum += float(token_losses[decision_positions].sum())
                decision_count += len(decision_positions)
            if suffix_positions:
                suffix_loss_sum += float(token_losses[suffix_positions].sum())
                suffix_count += len(suffix_positions)
            if probe:
                report = {
                    "documents": [int(index) for index in batch],
                    "tokens": packed["tokens"],
                    "metrics": internals.report(),
                }
        if document_losses is None:
            total_loss = _reduce(total_loss, device)
            total_labeled = _reduce(total_labeled, device)
        else:
            if world_size > 1:
                sums = _reduce(sums, device)
            total_loss = sum(float(value) for value in sums)
            total_labeled = int((documents.lengths[indices] - 1).sum())
            if rank == 0:
                document_losses.extend(
                    {
                        "document": int(index),
                        "tokens": int(documents.lengths[index] - 1),
                        "nll_sum": float(loss),
                    }
                    for index, loss in zip(indices, sums, strict=True)
                )
        if final_metrics is not None:
            final_totals = _reduce(
                [
                    float(decision_loss_sum),
                    float(decision_count),
                    float(suffix_loss_sum),
                    float(suffix_count),
                ],
                device,
            )
            if final_totals[1] > 0:
                final_metrics["val_final_decision_nll"] = (
                    final_totals[0] / final_totals[1]
                )
            if final_totals[3] > 0:
                final_metrics["val_final_suffix_nll"] = (
                    final_totals[2] / final_totals[3]
                )
    finally:
        model.train(was_training)
    if not total_labeled:
        raise ValueError("No next-token labels in validation documents")
    return total_loss / total_labeled, total_labeled, report


def _write_validation(output_dir, record, rows, dataset_id):
    destination = output_dir / f"validation-{record['update']:08d}"
    summary = {
        "update": record["update"],
        "presented_documents": record["presented_documents"],
        "documents": len(rows),
        "labeled_tokens": record["val_labeled_tokens"],
        "loss": record["val_loss"],
        "data_identity": dataset_id,
    }
    with TemporaryDirectory(dir=output_dir, prefix=".validation-") as staged:
        staged = Path(staged)
        (staged / "documents.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(destination)


def save_training_checkpoint(
    path,
    model,
    optimizers,
    run_config,
    micro_step,
    update,
    presented_documents,
    selection_digest,
    keep_last,
    swanlab_run_id=None,
):
    if keep_last < 1:
        raise ValueError("checkpoint_keep_last must be positive")
    matrix_state = optimizers[0].checkpoint_state()
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    model = _module(model)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        **run_config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dicts": [matrix_state, optimizers[1].state_dict()],
        "micro_step": micro_step,
        "update": update,
        "presented_documents": presented_documents,
        "swanlab_run_id": swanlab_run_id,
        "document_indices_sha256": selection_digest,
    }
    snapshot = path.with_name(f"checkpoint-{update:08d}.pth")
    temporary = snapshot.with_suffix(snapshot.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, snapshot)
    latest = path.with_suffix(path.suffix + ".link")
    latest.unlink(missing_ok=True)
    latest.symlink_to(snapshot.name)
    os.replace(latest, path)
    snapshots = sorted(
        (int(candidate.stem.removeprefix("checkpoint-")), candidate)
        for candidate in path.parent.glob("checkpoint-*.pth")
        if candidate.stem.removeprefix("checkpoint-").isdigit()
    )
    eligible = [candidate for step, candidate in snapshots if step <= update]
    retained = set(eligible[-keep_last:])
    for _, candidate in snapshots:
        if candidate not in retained:
            candidate.unlink()


def _prune_validation_reports(path, update):
    """Discard validation reports after the checkpoint."""
    for report in path.glob("validation-*"):
        step = report.name.removeprefix("validation-")
        if (
            step.isascii()
            and step.isdecimal()
            and int(step) > update
            and report.is_dir()
        ):
            shutil.rmtree(report)


def train(
    model,
    model_config,
    packed_dir,
    config: TrainConfig,
    output_dir,
    resume=None,
    device="cpu",
    track=True,
    *,
    track_project="pondera-model-arch",
    track_name=None,
    track_group=None,
    stop_after_update=None,
    validation_internals=False,
    validation_document_steps=(),
    probe_puzzles=None,
):
    config.validate()
    if stop_after_update is not None and (
        type(stop_after_update) is not int or stop_after_update < 1
    ):
        raise ValueError("stop_after_update must be a positive integer")
    device, rank, world_size = _distributed(device)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and resume is None:
        raise FileExistsError(f"Use a new run directory or resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    documents = PackedDocuments(packed_dir)
    dictionary = MergeDictionary(documents.manifest.get("merge_entries", ()))
    if model.needs_tokenizer:
        model.bind_tokenizer(dictionary)
    probe = PuzzleProbe.from_file(probe_puzzles) if probe_puzzles is not None else None
    cap = (
        documents.manifest["max_document_tokens"]
        if config.max_document_tokens is None
        else config.max_document_tokens
    )
    indices = select_documents(
        documents, seed=config.seed, count=config.documents, max_document_tokens=cap
    )
    validation_indices = np.flatnonzero(documents.split == 1)
    if validation_document_steps and not len(validation_indices):
        raise ValueError("Document loss reporting requires validation documents")
    validation_budget = max(
        config.max_pack_tokens,
        int(documents.lengths[validation_indices].max())
        if len(validation_indices)
        else 0,
    )
    if probe is not None:
        required_budget = max(len(turn.tokens) for turn in probe.turns)
        if required_budget > validation_budget:
            raise ValueError(
                f"Probe requires a validation pack budget of {required_budget} tokens, "
                f"got {validation_budget}"
            )
    if not len(indices):
        raise ValueError("No eligible training documents selected")
    if cap > config.max_pack_tokens:
        maximum = max_selected_length(documents.lengths, indices)
        if maximum > config.max_pack_tokens:
            raise ValueError(
                f"Selected document length {maximum} exceeds max_pack_tokens={config.max_pack_tokens}"
            )
    # Hash ordered, little-endian int64 IDs so the saved identity is portable.
    selection_digest = hashlib.sha256(
        np.ascontiguousarray(indices, dtype="<i8")
    ).hexdigest()
    run_config = {
        "arch": model.architecture,
        "model_config": model_config,
        "train_config": asdict(config),
        "selection": {
            "documents": len(indices),
            "max_document_tokens": cap,
            "validation_documents": len(validation_indices),
        },
        "data_identity": {
            key: documents.manifest[key]
            for key in ("source_dataset_id", "documents", "tokens")
        },
        "tokenizer_identity": {
            key: documents.manifest[key]
            for key in (
                "grammar_version",
                "tokenizer_version",
                "merge_boundaries",
                "merge_entries",
            )
        },
    }
    if probe is not None:
        run_config["probe_puzzles"] = {
            "path": str(Path(probe_puzzles).resolve()),
            "sha256": probe.sha256,
            "count": len(probe.puzzles),
        }
    if run_config["data_identity"]["source_dataset_id"] is None:
        raise ValueError("Packed training data needs a dataset_id from encoding")
    model.to(device)
    model.activation_checkpointing = config.activation_checkpointing
    optimizers = build_optimizers(
        model,
        muon_lr=config.muon_lr,
        adamw_lr=config.adamw_lr,
        adamw_weight_decay=config.adamw_weight_decay,
        optimizer=config.optimizer,
    )
    micro_step = update = presented_documents = 0
    swanlab_run_id = None
    if resume is not None:
        # Load on the host so a local momentum view cannot retain every rank's storage.
        state = torch.load(resume, map_location="cpu", weights_only=True)
        version = state["format_version"]
        if version not in (3, CHECKPOINT_FORMAT_VERSION):
            raise ValueError("Unsupported training checkpoint format")
        swanlab_run_id = state.get("swanlab_run_id")
        saved_probe = state.get("probe_puzzles")
        if (
            track
            and swanlab_run_id is not None
            and saved_probe is not None
            and saved_probe.get("sha256")
            != (run_config.get("probe_puzzles") or {}).get("sha256")
        ):
            raise ValueError("Resume probe puzzle digest differs from checkpoint")
        for key in ("arch", "model_config", "data_identity", "tokenizer_identity"):
            if state[key] != run_config[key]:
                raise ValueError(f"Resume {key} differs from checkpoint")
        if version == 3:
            saved_indices = state.pop("document_indices")
            selection_matches = len(saved_indices) == len(indices) and all(
                saved == current
                for saved, current in zip(saved_indices, indices, strict=True)
            )
            del saved_indices
        else:
            selection_matches = state["document_indices_sha256"] == selection_digest
        if not selection_matches:
            raise ValueError("Resume document selection differs from checkpoint")
        saved_config = state["train_config"]
        for key in ("seed", "max_pack_tokens", "packs_per_update"):
            if saved_config.get(key) != run_config["train_config"][key]:
                raise ValueError(f"Resume {key} differs from checkpoint")
        saved_init_seed = saved_config.get("init_seed")
        if saved_init_seed is None:
            saved_init_seed = saved_config["seed"]
        if saved_init_seed != config.initialization_seed:
            raise ValueError("Resume init_seed differs from checkpoint")
        if saved_config["optimizer"] != config.optimizer:
            raise ValueError("Resume optimizer differs from checkpoint")
        model.load_state_dict(state["model_state_dict"])
        for optimizer, saved in zip(
            optimizers, state["optimizer_state_dicts"], strict=True
        ):
            optimizer.load_state_dict(saved)
        for group in optimizers[1].param_groups:
            group["weight_decay"] = config.adamw_weight_decay
        micro_step, update = state["micro_step"], state["update"]
        presented_documents = state["presented_documents"]
        del state, saved
    if stop_after_update is not None and update >= stop_after_update:
        raise ValueError("Checkpoint already reached the requested optimizer step")
    update_limit = min(
        (limit for limit in (config.updates, stop_after_update) if limit is not None),
        default=None,
    )
    schedule_documents = (
        int(len(indices) * config.presentations) if config.updates is None else None
    )
    target_documents = schedule_documents
    if config.max_presented_documents is not None:
        target_documents = (
            config.max_presented_documents
            if target_documents is None
            else min(target_documents, config.max_presented_documents)
        )
        if presented_documents > config.max_presented_documents:
            raise ValueError("Checkpoint already exceeds the document presentation cap")
    if world_size > 1:
        optimizers[0].shard()
        distributed_args = (
            {} if device.type == "cpu" else {"device_ids": [device.index]}
        )
        model = DistributedDataParallel(model, **distributed_args)
    model.train()
    tracker = None
    if rank == 0 and track:
        import swanlab

        logdir = output_dir / "swanlog"
        logdir.mkdir(exist_ok=True)
        tracker = swanlab.init(
            project=track_project,
            name=output_dir.name if track_name is None else track_name,
            group=track_group,
            config=run_config,
            log_dir=str(logdir),
            id=swanlab_run_id,
            resume="allow",
        )
        swanlab_run_id = tracker.id
    if rank == 0:
        (output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    history = []
    if rank == 0:
        _prune_validation_reports(output_dir, update)
    batch_stream = packed_batch_indices(
        documents,
        indices,
        config.seed,
        config.max_pack_tokens,
        start_document=presented_documents,
        presentations=config.presentations if schedule_documents is not None else None,
        max_documents=target_documents,
    )
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1)

    def prefetch(next_update):
        if (update_limit is not None and next_update >= update_limit) or (
            target_documents is not None and presented_documents >= target_documents
        ):
            return None
        return pool.submit(
            _prepare_update,
            batch_stream,
            documents,
            config,
            _module(model),
            rank,
            world_size,
        )

    try:
        pending = prefetch(update)
        while pending is not None:
            update_started = time.monotonic()
            batches, total_tokens, count, packs, last_epoch = pending.result()
            presented_documents += count
            micro_step += packs
            total_labeled = total_tokens - count
            if rank == 0:
                progress_path = output_dir / "progress.json"
                temporary = progress_path.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps(
                        {
                            "presented_documents": presented_documents,
                            "update": update + 1,
                        }
                    )
                    + "\n"
                )
                os.replace(temporary, progress_path)
            if not total_labeled:
                raise ValueError("No next-token labels in the training update")
            for optimizer in optimizers:
                optimizer.zero_grad()
            update_loss = torch.zeros((), device=device)
            for index, batch in enumerate(batches):
                moved = _move(batch, device)
                weight = moved["labeled_tokens"]
                context = (
                    model.no_sync()
                    if world_size > 1 and index + 1 < len(batches)
                    else nullcontext()
                )
                with context:
                    loss, _ = _loss(model, moved)
                    if index == 0:
                        # Start host work after queuing forward so the Python
                        # topology walk does not delay this update's transfers.
                        pending = prefetch(update + 1)
                    (loss * (weight * world_size / total_labeled)).backward()
                update_loss += loss.detach() * weight
            grad_norm = torch.nn.utils.get_total_norm(
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            )
            # Use the budget fraction completed by this update, including a short final batch.
            progress = (
                (update + 1) / config.updates
                if config.updates is not None
                else presented_documents / schedule_documents
            )
            lr_scale = _lr_scale(progress, config.warmup_fraction, config.min_lr_ratio)
            for optimizer, peak_lr in zip(
                optimizers, (config.muon_lr, config.adamw_lr)
            ):
                for group in optimizer.param_groups:
                    group["lr"] = peak_lr * lr_scale
                optimizer.step()
            update_loss = float(_reduce(update_loss, device)) / total_labeled
            if device.type in {"cuda", "npu"}:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                else:
                    torch.npu.synchronize(device)
            update_seconds = time.monotonic() - update_started
            update += 1
            record = {
                "update": update,
                "micro_step": micro_step,
                "loss": update_loss,
                "grad_norm": float(grad_norm),
                "tokens": total_tokens,
                "labeled_tokens": total_labeled,
                "presentations": presented_documents / len(indices),
                "presented_documents": presented_documents,
                "epoch": last_epoch,
                "update_seconds": update_seconds,
                "elapsed_seconds": time.monotonic() - started,
                "tokens_per_second": total_tokens / update_seconds,
                "muon_lr": optimizers[0].param_groups[0]["lr"],
                "adamw_lr": optimizers[1].param_groups[0]["lr"],
            }
            at_boundary = (
                presented_documents == target_documents or update == update_limit
            )
            if update in validation_document_steps or (
                len(validation_indices)
                and config.val_every
                and (update % config.val_every == 0 or at_boundary)
            ):
                validation_started = time.monotonic()
                document_losses = [] if update in validation_document_steps else None
                final_metrics = {}
                (
                    record["val_loss"],
                    record["val_labeled_tokens"],
                    internals,
                ) = validation_loss(
                    model,
                    documents,
                    validation_budget,
                    device,
                    validation_indices,
                    rank,
                    world_size,
                    collect_internals=validation_internals,
                    document_losses=document_losses,
                    final_metrics=final_metrics,
                )
                record.update(final_metrics)
                if internals:
                    record["internals"] = internals
                if rank == 0 and document_losses is not None:
                    _write_validation(
                        output_dir,
                        record,
                        document_losses,
                        run_config["data_identity"]["source_dataset_id"],
                    )
                record["validation_seconds"] = time.monotonic() - validation_started
            if probe is not None:
                run_zero_probe = bool(config.val_every) and (
                    update % config.val_every == 0 or at_boundary
                )
                run_think_probe = bool(config.probe_think_every) and (
                    update % config.probe_think_every == 0 or at_boundary
                )
                if run_zero_probe or run_think_probe:
                    zero_metrics, subset_first, subset_whole = probe.evaluate_zero(
                        _module(model),
                        device,
                        validation_budget,
                        rank,
                        world_size,
                        dictionary=dictionary,
                        subset_size=config.probe_think_puzzles,
                    )
                    probe_record = dict(zero_metrics)
                    if run_think_probe:
                        probe_record.update(
                            probe.evaluate_thinking(
                                _module(model),
                                dictionary,
                                device,
                                rank,
                                world_size,
                                subset_size=config.probe_think_puzzles,
                                reasoning_tokens=config.probe_reasoning_tokens,
                                zero_subset_first_acc=subset_first,
                                zero_subset_whole_acc=subset_whole,
                            )
                        )
                    record["probe"] = probe_record
            history.append(record)
            if tracker is not None:
                values = {
                    "training/nll": record["loss"],
                    "training/grad_norm": record["grad_norm"],
                    "training/batch_tokens": record["tokens"],
                    "training/tokens_per_second": record["tokens_per_second"],
                    "training/muon_lr": record["muon_lr"],
                    "training/adamw_lr": record["adamw_lr"],
                }
                if "val_loss" in record:
                    values["development/full_document_nll"] = record["val_loss"]
                if "val_final_decision_nll" in record:
                    values["development/final_decision_nll"] = record[
                        "val_final_decision_nll"
                    ]
                if "val_final_suffix_nll" in record:
                    values["development/final_suffix_nll"] = record[
                        "val_final_suffix_nll"
                    ]
                if "probe" in record:
                    for key, value in record["probe"].items():
                        if (
                            key
                            not in {
                                "zero_puzzles",
                                "zero_turns",
                                "think_puzzles",
                                "think_turns",
                                "zero_seconds",
                                "think_seconds",
                            }
                            and value is not None
                        ):
                            values[f"probe/{key}"] = value
                if "internals" in record:
                    values.update(dashboard(record["internals"]))
                tracker.log(values, step=update)
            if rank == 0:
                print(json.dumps(record), flush=True)
            if config.checkpoint_every and update % config.checkpoint_every == 0:
                save_training_checkpoint(
                    output_dir / "checkpoint.pth",
                    model,
                    optimizers,
                    run_config,
                    micro_step,
                    update,
                    presented_documents,
                    selection_digest,
                    keep_last=config.checkpoint_keep_last,
                    swanlab_run_id=swanlab_run_id,
                )
        if (
            not config.checkpoint_every
            or update % config.checkpoint_every
            or not history
        ):
            save_training_checkpoint(
                output_dir / "checkpoint.pth",
                model,
                optimizers,
                run_config,
                micro_step,
                update,
                presented_documents,
                selection_digest,
                keep_last=config.checkpoint_keep_last,
                swanlab_run_id=swanlab_run_id,
            )
    finally:
        pool.shutdown()
        if tracker is not None:
            tracker.finish()
    if world_size > 1:
        dist.barrier()
    return {
        "updates": update,
        "micro_steps": micro_step,
        "presented_documents": presented_documents,
        "presentations": presented_documents / len(indices),
        "seconds": time.monotonic() - started,
        "history": history,
        "rank": rank,
        "world_size": world_size,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, type=Path)
    parser.add_argument("--packed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-presented-documents", type=int)
    parser.add_argument("--stop-after-update", type=int)
    parser.add_argument("--validation-internals", action="store_true")
    parser.add_argument("--validation-document-steps", nargs="+", type=int, default=())
    parser.add_argument("--probe-puzzles", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--track", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--track-project", default="pondera-model-arch")
    parser.add_argument("--track-name", default=None)
    parser.add_argument("--track-group", default=None)
    args = parser.parse_args()
    model_settings, config = load_config(args.config)
    if args.max_presented_documents is not None:
        config.max_presented_documents = args.max_presented_documents
    model_config = {
        **model_settings,
        "vocab_size": PackedDocuments(args.packed).manifest["vocabulary"],
    }
    torch.manual_seed(config.initialization_seed)
    model = PonderaModel(**model_config)
    result = train(
        model,
        model_config,
        args.packed,
        config,
        args.output,
        resume=args.resume,
        device=args.device,
        track=args.track,
        track_project=args.track_project,
        track_name=args.track_name,
        track_group=args.track_group,
        stop_after_update=args.stop_after_update,
        validation_internals=args.validation_internals,
        validation_document_steps=args.validation_document_steps,
        probe_puzzles=args.probe_puzzles,
    )
    if result["rank"] == 0:
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "history"},
                indent=2,
            )
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
