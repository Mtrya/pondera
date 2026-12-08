"""Read-only chess strength probes for the packed training loop.

Layer 2 evaluates a frozen held-out puzzle set in zero-thinking mode through
batched packed forward passes sharded across all ranks. Layer 3 evaluates a
stratified subset with greedy autoregressive thinking using the shared
inference Predictor.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F

from pondera.chess import _rules as rules
from pondera.chess.codec import encode_root_board
from pondera.chess.merge import decode
from pondera.chess.symmetry import reflect_uci
from pondera.chess.tracker import repetition_count
from pondera.chess.vocabulary import CHESS_VOCAB_SIZE, FINAL, MOVE, UCI_MOVE_TO_IDX
from pondera.data.roots.puzzles import PROBE_RATING_BUCKETS
from pondera.inference.trace import Predictor


@dataclass(frozen=True)
class SolverTurn:
    tokens: tuple[int, ...]
    target_move: str
    target_token: int
    legal_tokens: tuple[int, ...]
    legal_ucis: tuple[str, ...]
    legal_is_mate: tuple[bool, ...]
    legal_by_token: dict[int, tuple[str, bool]]


@dataclass(frozen=True)
class ProbePuzzle:
    puzzle_id: str
    fen: str
    moves: tuple[str, ...]
    rating: int
    turns: tuple[SolverTurn, ...]


def _reduce_sum(values, device):
    if not dist.is_initialized():
        return values
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().numpy()


def _move_token(uci, turn_white):
    key = uci if turn_white else reflect_uci(uci)
    return MOVE + UCI_MOVE_TO_IDX[key]


def _prepare_puzzle(row, ordinal):
    fen = row["FEN"]
    moves = tuple(row["Moves"].split())
    rating = int(row["Rating"])
    if len(moves) < 2:
        raise ValueError(f"Probe puzzle {ordinal} needs at least setup + solver move")
    board = rules.Board(fen)
    board.push_uci(moves[0])
    turns = []
    for index in range(1, len(moves), 2):
        turn_fen = board.fen()
        turn_white = bool(board.turn)
        target_move = moves[index]
        target_token = _move_token(target_move, turn_white)
        legal_tokens = []
        legal_ucis = []
        legal_is_mate = []
        legal_by_token = {}
        for candidate in board.legal_moves:
            uci = candidate.uci()
            key = uci if turn_white else reflect_uci(uci)
            if key not in UCI_MOVE_TO_IDX:
                continue
            probe_board = rules.Board(turn_fen)
            probe_board.push(candidate)
            token_id = MOVE + UCI_MOVE_TO_IDX[key]
            is_mate = bool(probe_board.is_checkmate())
            legal_tokens.append(token_id)
            legal_ucis.append(uci)
            legal_is_mate.append(is_mate)
            legal_by_token[token_id] = (uci, is_mate)
        if not legal_tokens:
            raise ValueError(
                f"Probe puzzle {ordinal} has no legal moves at ply {index}"
            )
        tokens = tuple(
            encode_root_board(turn_fen, repetition_count(board)).tolist()
        ) + (FINAL,)
        turns.append(
            SolverTurn(
                tokens=tokens,
                target_move=target_move,
                target_token=target_token,
                legal_tokens=tuple(legal_tokens),
                legal_ucis=tuple(legal_ucis),
                legal_is_mate=tuple(legal_is_mate),
                legal_by_token=legal_by_token,
            )
        )
        board.push_uci(target_move)
        if board.is_checkmate() or index + 1 >= len(moves):
            break
        board.push_uci(moves[index + 1])
    puzzle_id = str(row.get("PuzzleId", ordinal))
    return ProbePuzzle(
        puzzle_id=puzzle_id,
        fen=fen,
        moves=moves,
        rating=rating,
        turns=tuple(turns),
    )


def _expected_solved(ratings, elo):
    return sum(1.0 / (1.0 + 10.0 ** ((rating - elo) / 400.0)) for rating in ratings)


def estimate_elo(ratings, solved):
    """Exact 1-parameter Elo MLE: sum_i 1/(1 + 10^((R_i - E)/400)) = sum_i y_i."""
    if not ratings:
        return None
    low = float(min(ratings)) - 400.0
    high = float(max(ratings)) + 400.0
    target = float(sum(1 for flag in solved if flag))
    if target <= 0.0:
        return low
    if target >= len(ratings):
        return high
    lo, hi = low, high
    step = 400.0
    while _expected_solved(ratings, lo) > target:
        hi = lo
        lo -= step
        step *= 2.0
    step = 400.0
    while _expected_solved(ratings, hi) < target:
        lo = hi
        hi += step
        step *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _expected_solved(ratings, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _pack_turn_indices(turns, indices, budget):
    packs = []
    current = []
    fill = 0
    for index in indices:
        length = len(turns[index].tokens)
        if length > budget:
            raise ValueError(
                f"Probe turn length {length} exceeds max_pack_tokens {budget}"
            )
        if current and fill + length > budget:
            packs.append(current)
            current = []
            fill = 0
        current.append(index)
        fill += length
    if current:
        packs.append(current)
    return packs


def _aggregate_puzzles(turn_slices, results, correct_col, mate_col):
    first_flags = []
    whole_flags = []
    for start, stop in turn_slices:
        first_flags.append(bool(results[start, correct_col] >= 0.5))
        whole = True
        for turn_index in range(start, stop):
            if results[turn_index, correct_col] < 0.5:
                whole = False
                break
            if results[turn_index, mate_col] >= 0.5:
                break
        whole_flags.append(whole)
    return first_flags, whole_flags


class PuzzleProbe:
    """Frozen held-out puzzle probe supporting batched zero-thinking and thinking."""

    def __init__(self, puzzles, sha256: str | None = None):
        if not puzzles:
            raise ValueError("Probe puzzle set must be nonempty")
        self.puzzles = tuple(puzzles)
        self.sha256 = sha256
        turns = []
        slices = []
        for puzzle in self.puzzles:
            start = len(turns)
            turns.extend(puzzle.turns)
            slices.append((start, len(turns)))
        self.turns = tuple(turns)
        self.turn_slices = tuple(slices)

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        snapshot = path.read_bytes()
        if path.suffix == ".parquet":
            rows = pq.read_table(pa.BufferReader(snapshot)).to_pylist()
        else:
            rows = [
                json.loads(line)
                for line in snapshot.decode("utf-8").split("\n")
                if line.strip()
            ]
        return cls(
            [_prepare_puzzle(row, index) for index, row in enumerate(rows)],
            sha256=hashlib.sha256(snapshot).hexdigest(),
        )

    @torch.no_grad()
    def evaluate_zero(
        self,
        model,
        device,
        budget,
        rank=0,
        world_size=1,
        *,
        dictionary=None,
        subset_size=64,
        buckets=PROBE_RATING_BUCKETS,
    ):
        """Evaluate every puzzle turn in zero-thinking mode via sharded packed forwards."""
        started = time.monotonic()
        device = torch.device(device)
        # Shard turns across ranks before packing so small probe sets use all devices.
        local_turns = list(range(rank, len(self.turns), world_size))
        packs = _pack_turn_indices(self.turns, local_turns, budget)
        # Columns: [nll, unmasked_legal, masked_correct, masked_mate, unmasked_correct, unmasked_mate].
        results = np.zeros((len(self.turns), 6), dtype=np.float32)
        was_training = model.training
        model.eval()
        try:
            for pack in packs:
                flat = []
                boundaries = [0]
                for turn_index in pack:
                    flat.extend(self.turns[turn_index].tokens)
                    boundaries.append(len(flat))
                host_ids = np.asarray(flat, dtype=np.int64)
                input_ids = torch.as_tensor(host_ids, dtype=torch.long, device=device)
                options = {}
                if model.navigation:
                    options["navigation_reads"] = model.prepare_navigation(
                        host_ids, boundaries
                    )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type in {"cuda", "npu"},
                ):
                    logits = model(input_ids, boundaries, **options)
                final_positions = torch.tensor(
                    [stop - 1 for stop in boundaries[1:]],
                    dtype=torch.long,
                    device=device,
                )
                final_logits = logits.index_select(0, final_positions).float().cpu()
                for row_index, turn_index in enumerate(pack):
                    turn = self.turns[turn_index]
                    row = final_logits[row_index]
                    nll = float(
                        F.cross_entropy(
                            row.unsqueeze(0),
                            torch.tensor([turn.target_token], dtype=torch.long),
                        )
                    )
                    top1 = int(row.argmax())
                    first_atom = (
                        dictionary.expansion(top1)[0]
                        if dictionary is not None and top1 >= CHESS_VOCAB_SIZE
                        else top1
                    )
                    unmasked_entry = turn.legal_by_token.get(first_atom)
                    if unmasked_entry is not None:
                        unmasked_uci, unmasked_mate = unmasked_entry
                        unmasked_legal = 1.0
                        unmasked_correct = (
                            1.0
                            if (unmasked_uci == turn.target_move or unmasked_mate)
                            else 0.0
                        )
                        unmasked_mate_flag = 1.0 if unmasked_mate else 0.0
                    else:
                        unmasked_legal = 0.0
                        unmasked_correct = 0.0
                        unmasked_mate_flag = 0.0
                    legal_scores = row[list(turn.legal_tokens)]
                    best = int(legal_scores.argmax())
                    masked_mate = turn.legal_is_mate[best]
                    masked_correct = (
                        turn.legal_ucis[best] == turn.target_move or masked_mate
                    )
                    results[turn_index] = (
                        nll,
                        unmasked_legal,
                        1.0 if masked_correct else 0.0,
                        1.0 if masked_mate else 0.0,
                        unmasked_correct,
                        unmasked_mate_flag,
                    )
        finally:
            model.train(was_training)

        results = _reduce_sum(results, device)
        first_flags, whole_flags = _aggregate_puzzles(self.turn_slices, results, 2, 3)
        unmasked_first, unmasked_whole = _aggregate_puzzles(
            self.turn_slices, results, 4, 5
        )

        count = len(self.puzzles)
        ratings = [puzzle.rating for puzzle in self.puzzles]
        metrics = {
            "zero_puzzles": count,
            "zero_turns": len(self.turns),
            "zero_decision_nll": float(results[:, 0].mean()),
            "zero_legal_rate": float(results[:, 1].mean()),
            "zero_first_acc": sum(first_flags) / count,
            "zero_whole_acc": sum(whole_flags) / count,
            "zero_elo": estimate_elo(ratings, whole_flags),
            "zero_seconds": time.monotonic() - started,
        }
        for name, low, high in buckets:
            bucket_flags = [
                flag
                for puzzle, flag in zip(self.puzzles, whole_flags, strict=True)
                if low <= puzzle.rating < high
            ]
            if bucket_flags:
                metrics[f"zero_whole_{name}"] = sum(bucket_flags) / len(bucket_flags)

        # Return unconstrained zero-thinking baseline on the thinking subset so
        # think_gain_* compares identical move-selection policies.
        subset_count = min(subset_size, count)
        subset_unmasked_first = sum(unmasked_first[:subset_count]) / subset_count
        subset_unmasked_whole = sum(unmasked_whole[:subset_count]) / subset_count
        return metrics, subset_unmasked_first, subset_unmasked_whole

    @torch.no_grad()
    def evaluate_thinking(
        self,
        model,
        dictionary,
        device,
        rank=0,
        world_size=1,
        *,
        subset_size=64,
        reasoning_tokens=2048,
        answer_tokens=32,
        zero_subset_first_acc=None,
        zero_subset_whole_acc=None,
    ):
        """Evaluate a stratified prefix with DDP-sharded greedy autonomous thinking."""
        started = time.monotonic()
        device = torch.device(device)
        subset_count = min(subset_size, len(self.puzzles))
        subset = self.puzzles[:subset_count]
        # Round-robin after sorting by (plies, rating) balances generation load across ranks.
        ordered = sorted(
            range(subset_count),
            key=lambda index: (len(subset[index].turns), subset[index].rating, index),
        )
        predictor = Predictor(model, dictionary, {})
        counters = np.zeros(7, dtype=np.float32)
        was_training = model.training
        model.eval()
        try:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type in {"cuda", "npu"},
            ):
                for subset_index in ordered[rank::world_size]:
                    puzzle = subset[subset_index]
                    board = rules.Board(puzzle.fen)
                    board.push_uci(puzzle.moves[0])
                    first_correct = False
                    whole_correct = False
                    for index, turn in enumerate(puzzle.turns):
                        generation = predictor.generate(
                            board.fen(),
                            repetition_count(board),
                            reasoning_tokens=reasoning_tokens,
                            answer_tokens=answer_tokens,
                        )
                        counters[3] += 1.0
                        counters[4] += float(generation.reasoning_tokens)
                        if generation.forced_final:
                            counters[5] += 1.0
                        if generation.answer.valid:
                            counters[6] += 1.0
                        atoms = decode(generation.tokens, dictionary).tolist()
                        final = atoms.index(FINAL) if FINAL in atoms else len(atoms)
                        decision = None
                        if final + 1 < len(atoms):
                            decision = turn.legal_by_token.get(atoms[final + 1])
                        correct = decision is not None and (
                            decision[0] == turn.target_move or decision[1]
                        )
                        if index == 0:
                            first_correct = correct
                        if not correct:
                            break
                        uci, is_mate = decision
                        board.push_uci(uci)
                        if is_mate or index + 1 == len(puzzle.turns):
                            whole_correct = True
                            break
                        board.push_uci(puzzle.moves[2 * index + 2])
                    counters[0] += 1.0
                    if first_correct:
                        counters[1] += 1.0
                    if whole_correct:
                        counters[2] += 1.0
        finally:
            model.train(was_training)

        totals = _reduce_sum(counters, device)
        puzzles_done = max(1, int(round(float(totals[0]))))
        turns_done = max(1, int(round(float(totals[3]))))
        think_first = float(totals[1]) / puzzles_done
        think_whole = float(totals[2]) / puzzles_done
        metrics = {
            "think_puzzles": puzzles_done,
            "think_turns": turns_done,
            "think_first_acc": think_first,
            "think_whole_acc": think_whole,
            "think_valid_rate": float(totals[6]) / turns_done,
            "think_mean_tokens": float(totals[4]) / turns_done,
            "think_truncation_rate": float(totals[5]) / turns_done,
            "think_seconds": time.monotonic() - started,
        }
        if zero_subset_first_acc is not None:
            metrics["think_gain_first"] = think_first - zero_subset_first_acc
        if zero_subset_whole_acc is not None:
            metrics["think_gain_whole"] = think_whole - zero_subset_whole_acc
        return metrics
