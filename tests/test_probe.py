"""Tests for held-out puzzle probe export, FINAL validation splits, and training probes."""

import hashlib
import json
import math
import os
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import swanlab
import torch
import torch.distributed as dist
import torch.nn.functional as F
from swanlab import Callback
from swanlab.sdk.internal.context.components.callbacker import global_callbacker

from pondera.chess import _rules as rules
from pondera.chess.codec import decode_board, encode_board
from pondera.chess.merge import MergeDictionary
from pondera.chess.symmetry import reflect_uci
from pondera.chess.vocabulary import (
    CHESS_VOCAB_SIZE,
    END,
    FINAL,
    MOVE,
    UCI_MOVE_TO_IDX,
    VALUE,
)
from pondera.data.config import PuzzleSourceConfig
from pondera.data.dataset import write_manifest
from pondera.data.packing import PACKED_FORMAT_VERSION, PackedDocuments
from pondera.data.roots.pool import _position_key
from pondera.data.roots.puzzles import export_probe_puzzles
from pondera.evaluation.puzzles import solve_puzzle
from pondera.inference.trace import Predictor
from pondera.inference.vanilla_uci import choose_legal_move
from pondera.models import PonderaModel
from pondera.training.config import TrainConfig
from pondera.training.packed import train, validation_loss
from pondera.training.probe import PuzzleProbe, estimate_elo

FIXTURE_PUZZLES = Path(__file__).parent / "fixtures" / "lichess_puzzles" / "rows.jsonl"

TINY_MODEL = dict(
    segments=[
        {"blocks": [{"attention": "kda", "group_end": True}]},
        {"repeat": 2, "blocks": ["kda", {"attention": "softmax", "group_end": True}]},
        {"blocks": [{"attention": "softmax", "group_end": True}]},
    ],
    block_attn_res=True,
    hidden_size=32,
    intermediate_size=48,
    num_heads=4,
    num_kv_heads=2,
    vocab_size=CHESS_VOCAB_SIZE,
)


def _fixture_rows():
    return [
        json.loads(line)
        for line in FIXTURE_PUZZLES.read_text().splitlines()
        if line.strip()
    ]


def _independent_move_token(board, uci):
    key = uci if board.turn else reflect_uci(uci)
    return MOVE + UCI_MOVE_TO_IDX[key]


def _write_packed(directory, documents, splits):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokens = np.concatenate([np.asarray(doc, dtype=np.uint16) for doc in documents])
    offsets = np.zeros(len(documents) + 1, dtype=np.int64)
    np.cumsum([len(doc) for doc in documents], out=offsets[1:])
    split = np.asarray(splits, dtype=np.uint8)
    presentation = np.zeros(len(documents), dtype=np.uint8)
    tokens.tofile(directory / "tokens.u16")
    offsets.tofile(directory / "offsets.i64")
    split.tofile(directory / "split.u8")
    presentation.tofile(directory / "presentation.u8")
    write_manifest(
        directory / "packing.json",
        {
            "format_version": PACKED_FORMAT_VERSION,
            "source_dataset_id": "probe-test-dataset",
            "documents": len(documents),
            "tokens": int(len(tokens)),
            "vocabulary": CHESS_VOCAB_SIZE,
            "max_document_tokens": max(len(doc) for doc in documents),
            "grammar_version": 1,
            "tokenizer_version": 1,
            "merge_boundaries": {},
            "merge_entries": [],
        },
    )


def _observed_zero_probe(rank=0, world_size=1):
    torch.manual_seed(17)
    model = PonderaModel(**TINY_MODEL).eval()
    probe = PuzzleProbe.from_file(FIXTURE_PUZZLES)
    observed = []

    def record_turns(module, inputs):
        ids, boundaries = inputs
        observed.extend(
            ids[start:stop].tolist() for start, stop in zip(boundaries, boundaries[1:])
        )

    with model.register_forward_pre_hook(record_turns):
        metrics, first, whole = probe.evaluate_zero(
            model, "cpu", budget=65536, rank=rank, world_size=world_size, subset_size=4
        )
    del metrics["zero_seconds"]
    return observed, metrics, [first, whole]


def _zero_probe_worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory / 'gloo'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        result = _observed_zero_probe(rank, world_size=2)
        (directory / f"rank-{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


class ProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_export_probe_puzzles_excludes_prefix_and_pool_positions_and_stratifies(
        self,
    ):
        rows = _fixture_rows()
        # Inject a tail duplicate reaching the same setup position as prefix row 0
        # under a different PuzzleId, and exclude tail row 6 via an external pool.
        prefix_dup = {**rows[0], "PuzzleId": "dup_of_prefix_0"}
        augmented = rows[:6] + [prefix_dup] + rows[6:]
        source = PuzzleSourceConfig(
            name="puzzles",
            kind="lichess_puzzles",
            repo_id="Lichess/chess-puzzles",
            revision="test",
            prefix_fraction=6 / len(augmented),
            batch_size=4,
        )
        excluded_board = rules.Board(rows[6]["FEN"])
        excluded_board.push_uci(rows[6]["Moves"].split()[0])
        excluded_key = _position_key(excluded_board.fen())
        with TemporaryDirectory() as directory:
            parquet_path = Path(directory) / "puzzles.parquet"
            pq.write_table(pa.Table.from_pylist(augmented), parquet_path)
            pool_parquet = Path(directory) / "roots.parquet"
            pq.write_table(
                pa.table({"position_key": [excluded_key]}),
                pool_parquet,
            )
            first_out = Path(directory) / "probe-a.jsonl"
            second_out = Path(directory) / "probe-b.jsonl"
            summary = export_probe_puzzles(
                [parquet_path],
                source,
                first_out,
                count=4,
                seed=640,
                exclude_pool=pool_parquet,
                local=True,
            )
            export_probe_puzzles(
                [parquet_path],
                source,
                second_out,
                count=4,
                seed=640,
                exclude_pool=pool_parquet,
                local=True,
            )
            self.assertEqual(first_out.read_text(), second_out.read_text())
            exported = [json.loads(line) for line in first_out.read_text().splitlines()]
        self.assertEqual(summary["tail_start_row"], 6)
        self.assertEqual(len(exported), 4)
        exported_ids = {row["PuzzleId"] for row in exported}
        self.assertNotIn("dup_of_prefix_0", exported_ids)
        self.assertNotIn(rows[6]["PuzzleId"], exported_ids)
        self.assertTrue(exported_ids.issubset({row["PuzzleId"] for row in rows[7:]}))
        # Remaining tail rows span <1400 (1363), 1400-1800 (1412..1569), >=2200 (2873);
        # round-robin interleaving places all three present buckets in the first three rows.
        first_three_buckets = {
            0 if r["Rating"] < 1400 else (1 if r["Rating"] < 1800 else 3)
            for r in exported[:3]
        }
        self.assertEqual(first_three_buckets, {0, 1, 3})

    def test_estimate_elo_matches_analytical_fixed_points_and_expands_brackets(self):
        # 50% score at uniform rating R -> E = R.
        self.assertAlmostEqual(
            estimate_elo([1500, 1500], [True, False]), 1500.0, places=5
        )
        # 75% score at uniform rating 1500 -> E = 1500 + 400 * log10(3).
        self.assertAlmostEqual(
            estimate_elo([1500, 1500, 1500, 1500], [True, True, True, False]),
            1500.0 + 400.0 * math.log10(3.0),
            places=5,
        )
        # 1/20 at 1500 -> E = 1500 - 400 * log10(19) ≈ 988.4985 (below min(R) - 400).
        self.assertAlmostEqual(
            estimate_elo([1500] * 20, [True] + [False] * 19),
            1500.0 - 400.0 * math.log10(19.0),
            places=5,
        )
        # 19/20 at 1500 -> E = 1500 + 400 * log10(19) ≈ 2011.5015 (above max(R) + 400).
        self.assertAlmostEqual(
            estimate_elo([1500] * 20, [True] * 19 + [False]),
            1500.0 + 400.0 * math.log10(19.0),
            places=5,
        )
        self.assertAlmostEqual(
            estimate_elo([1200, 1800], [False, False]), 800.0, places=5
        )
        self.assertAlmostEqual(
            estimate_elo([1200, 1800], [True, True]), 2200.0, places=5
        )

    def test_zero_probe_matches_independent_solve_puzzle_and_nll(self):
        torch.manual_seed(17)
        model = PonderaModel(**TINY_MODEL).eval()
        probe = PuzzleProbe.from_file(FIXTURE_PUZZLES)
        # Use a tight budget that forces multiple packs to verify pack independence.
        metrics, subset_unmasked_first, subset_unmasked_whole = probe.evaluate_zero(
            model, "cpu", budget=128, subset_size=4
        )
        predictor = Predictor(model, MergeDictionary(), {})
        rows = _fixture_rows()
        expected_first = 0
        expected_whole = 0
        expected_nlls = []
        expected_legal = []
        subset_expected_first = 0
        subset_expected_whole = 0
        for row_index, row in enumerate(rows):
            first, whole = solve_puzzle(
                lambda fen: choose_legal_move(
                    predictor.decision_logits(fen, reasoning_tokens=0), fen
                ),
                row,
            )
            expected_first += int(first)
            expected_whole += int(whole)
            board = rules.Board(row["FEN"])
            moves = row["Moves"].split()
            board.push_uci(moves[0])
            unmasked_ok_all = True
            unmasked_ok_first = False
            for ply in range(1, len(moves), 2):
                logits = predictor.decision_logits(board.fen(), reasoning_tokens=0)
                target_token = _independent_move_token(board, moves[ply])
                legal_by_token = {
                    _independent_move_token(board, m.uci()): m.uci()
                    for m in board.legal_moves
                    if (m.uci() if board.turn else reflect_uci(m.uci()))
                    in UCI_MOVE_TO_IDX
                }
                nll = float(
                    F.cross_entropy(
                        logits.float().unsqueeze(0),
                        torch.tensor([target_token], dtype=torch.long),
                    )
                )
                expected_nlls.append(nll)
                top1 = int(logits.argmax())
                expected_legal.append(1.0 if top1 in legal_by_token else 0.0)
                top1_uci = legal_by_token.get(top1)
                turn_ok = False
                is_mate = False
                if top1_uci is not None:
                    check_board = rules.Board(board.fen())
                    check_board.push_uci(top1_uci)
                    is_mate = bool(check_board.is_checkmate())
                    turn_ok = top1_uci == moves[ply] or is_mate
                if ply == 1:
                    unmasked_ok_first = turn_ok
                if not turn_ok:
                    unmasked_ok_all = False
                board.push_uci(moves[ply])
                if board.is_checkmate() or ply + 1 >= len(moves):
                    break
                board.push_uci(moves[ply + 1])
            if row_index < 4:
                subset_expected_first += int(unmasked_ok_first)
                subset_expected_whole += int(unmasked_ok_all)

        self.assertEqual(metrics["zero_first_acc"], expected_first / len(rows))
        self.assertEqual(metrics["zero_whole_acc"], expected_whole / len(rows))
        self.assertEqual(subset_unmasked_first, subset_expected_first / 4)
        self.assertEqual(subset_unmasked_whole, subset_expected_whole / 4)
        self.assertAlmostEqual(
            metrics["zero_legal_rate"],
            sum(expected_legal) / len(expected_legal),
            places=6,
        )
        self.assertAlmostEqual(
            metrics["zero_decision_nll"],
            sum(expected_nlls) / len(expected_nlls),
            places=4,
        )

    @unittest.skipUnless(dist.is_gloo_available(), "Requires Gloo")
    def test_zero_probe_evaluates_each_turn_once_across_ranks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            torch.multiprocessing.spawn(_zero_probe_worker, args=(root,), nprocs=2)
            outputs = [
                json.loads((root / f"rank-{rank}.json").read_text())
                for rank in range(2)
            ]
        expected_turns, expected_metrics, expected_subset = _observed_zero_probe()
        expected_nll = expected_metrics.pop("zero_decision_nll")
        all_turns = []
        for turns, metrics, subset in outputs:
            self.assertTrue(turns)
            all_turns.extend(turns)
            self.assertAlmostEqual(
                metrics.pop("zero_decision_nll"), expected_nll, places=5
            )
            self.assertEqual(metrics, expected_metrics)
            self.assertEqual(subset, expected_subset)
        self.assertEqual(len(all_turns), expected_metrics["zero_turns"])
        self.assertEqual(sorted(all_turns), sorted(expected_turns))

    def test_zero_probe_encodes_repeated_positions(self):
        row = {
            "FEN": rules.STARTING_FEN,
            "Moves": "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6",
            "Rating": 1500,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "repetition.jsonl"
            path.write_text(json.dumps(row) + "\n")
            probe = PuzzleProbe.from_file(path)
        # White's second Ng1-f3 repeats the position at Black's first turn.
        self.assertEqual(
            [decode_board(turn.tokens[:-1])[1] for turn in probe.turns],
            [1, 1, 2],
        )

    def test_thinking_credits_the_first_decision_after_a_repeated_final(self):
        row = {"FEN": rules.STARTING_FEN, "Moves": "e2e4 e7e5", "Rating": 1500}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "one-turn.jsonl"
            path.write_text(json.dumps(row) + "\n")
            probe = PuzzleProbe.from_file(path)
        model = PonderaModel(
            **{
                **TINY_MODEL,
                "segments": [{"blocks": ["softmax"]}],
                "block_attn_res": False,
            }
        ).eval()
        move = MOVE + UCI_MOVE_TO_IDX["e2e4"]  # Black's ...e7-e5 in the root frame.
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim == 2:
                    parameter.zero_()
            model.token_embedding.weight[FINAL, 0] = 1
            model.token_embedding.weight[move, 1] = 1
            model.head.weight[move, 0] = 1
            model.head.weight[FINAL, 1] = 4
            # Uniform attention carries the move's signal to the second FINAL.
            attention = model.blocks[0].attention
            attention.v.weight[0, 1] = 16
            attention.o.weight[2, 0] = 1
            model.head.weight[END, 2] = 1
        dictionary = MergeDictionary()
        board = rules.Board(row["FEN"])
        board.push_uci("e2e4")
        generation = Predictor(model, dictionary, {}).generate(
            board.fen(), reasoning_tokens=0, answer_tokens=3
        )
        self.assertEqual(generation.tokens, [FINAL, move, FINAL, END])
        _, first, whole = probe.evaluate_zero(model, "cpu", 64, dictionary=dictionary)
        self.assertEqual((first, whole), (1.0, 1.0))
        thinking = probe.evaluate_thinking(
            model,
            dictionary,
            "cpu",
            reasoning_tokens=0,
            answer_tokens=3,
            zero_subset_first_acc=first,
            zero_subset_whole_acc=whole,
        )
        self.assertEqual(thinking["think_gain_first"], 0.0)
        self.assertEqual(thinking["think_gain_whole"], 0.0)
        self.assertEqual(thinking["think_valid_rate"], 0.0)

    def test_thinking_probe_uses_same_policy_for_gain_and_reports_tokens(self):
        torch.manual_seed(19)
        model = PonderaModel(**TINY_MODEL).eval()
        probe = PuzzleProbe.from_file(FIXTURE_PUZZLES)
        dictionary = MergeDictionary()
        _, subset_first, subset_whole = probe.evaluate_zero(
            model, "cpu", budget=512, dictionary=dictionary, subset_size=4
        )
        # With reasoning_tokens=0 and answer_tokens=1, unconstrained thinking
        # matches the unconstrained zero-thinking baseline identically -> gain == 0.
        zero_budget = probe.evaluate_thinking(
            model,
            dictionary,
            "cpu",
            subset_size=4,
            reasoning_tokens=0,
            answer_tokens=1,
            zero_subset_first_acc=subset_first,
            zero_subset_whole_acc=subset_whole,
        )
        self.assertEqual(zero_budget["think_puzzles"], 4)
        self.assertEqual(zero_budget["think_mean_tokens"], 0.0)
        self.assertEqual(zero_budget["think_truncation_rate"], 1.0)
        self.assertEqual(zero_budget["think_gain_first"], 0.0)
        self.assertEqual(zero_budget["think_gain_whole"], 0.0)
        # answer_tokens=1 cannot emit END, so Answer.valid is false on every turn.
        self.assertEqual(zero_budget["think_valid_rate"], 0.0)

        with_budget = probe.evaluate_thinking(
            model,
            dictionary,
            "cpu",
            subset_size=4,
            reasoning_tokens=4,
            answer_tokens=8,
            zero_subset_first_acc=subset_first,
            zero_subset_whole_acc=subset_whole,
        )
        self.assertEqual(with_budget["think_puzzles"], 4)
        self.assertGreaterEqual(with_budget["think_mean_tokens"], 1.0)
        self.assertLessEqual(with_budget["think_mean_tokens"], 4.0)
        self.assertTrue(0.0 <= with_budget["think_valid_rate"] <= 1.0)
        self.assertTrue(0.0 <= with_budget["think_truncation_rate"] <= 1.0)

    def test_probe_budget_is_checked_even_with_probes_disabled(self):
        row = {"FEN": rules.STARTING_FEN, "Moves": "e2e4 e7e5", "Rating": 1500}
        short_fen = "8/8/8/8/8/1k6/7P/K7 w - - 0 1"
        document = encode_board(short_fen).tolist() + [
            FINAL,
            MOVE + UCI_MOVE_TO_IDX["h2h3"],
            VALUE + 10,
            END,
        ]
        config = TrainConfig(
            max_pack_tokens=32,
            packs_per_update=1,
            updates=1,
            val_every=0,
            probe_think_every=0,
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "probe.jsonl"
            path.write_text(json.dumps(row) + "\n")
            _write_packed(root / "packed", [document], [0])
            output = root / "run"
            with self.assertRaises(ValueError) as failure:
                train(
                    PonderaModel(**TINY_MODEL),
                    TINY_MODEL,
                    root / "packed",
                    config,
                    output,
                    track=False,
                    probe_puzzles=path,
                )
            # The probe board has 32 pieces, eight metadata atoms, and FINAL.
            self.assertIn("41", str(failure.exception))
            self.assertFalse((output / "progress.json").exists())

    def test_tracked_resume_requires_the_checkpoint_probe_digest(self):
        config = TrainConfig(
            max_pack_tokens=64,
            packs_per_update=1,
            updates=2,
            val_every=0,
            probe_think_every=0,
        )
        row = {"FEN": rules.STARTING_FEN, "Moves": "e2e4 e7e5", "Rating": 1500}
        document = encode_board(row["FEN"]).tolist() + [
            FINAL,
            MOVE + UCI_MOVE_TO_IDX["e2e4"],
            VALUE + 10,
            END,
        ]
        previous_mode = os.environ.get("SWANLAB_MODE")
        os.environ["SWANLAB_MODE"] = "offline"
        try:
            with TemporaryDirectory() as directory:
                root = Path(directory)
                _write_packed(root / "packed", [document], [0])
                original = root / "probe.jsonl"
                original.write_text(json.dumps(row) + "\n")

                def run(name, probe, **kwargs):
                    return train(
                        PonderaModel(**TINY_MODEL),
                        TINY_MODEL,
                        root / "packed",
                        config,
                        root / name,
                        probe_puzzles=probe,
                        **kwargs,
                    )

                run("tracked", original, stop_after_update=1)
                checkpoint = root / "tracked" / "checkpoint.pth"
                relocated = original.rename(root / "relocated.jsonl")
                original.write_text(json.dumps({**row, "Rating": 1600}) + "\n")
                self.assertTrue(
                    torch.load(checkpoint, weights_only=True)["swanlab_run_id"]
                )
                for name, probe in (("changed", original), ("omitted", None)):
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        run(name, probe, resume=checkpoint)
                self.assertEqual(
                    run("relocated", relocated, resume=checkpoint)["updates"], 2
                )
                self.assertEqual(
                    run("untracked", original, resume=checkpoint, track=False)[
                        "updates"
                    ],
                    2,
                )
                run("unprobed", None, stop_after_update=1)
                unprobed = root / "unprobed" / "checkpoint.pth"
                self.assertEqual(
                    run("new-probe", original, resume=unprobed)["updates"], 2
                )
        finally:
            if previous_mode is None:
                os.environ.pop("SWANLAB_MODE", None)
            else:
                os.environ["SWANLAB_MODE"] = previous_mode

    def test_validation_final_metrics_and_read_only_training_probe(self):
        board_tokens = encode_board(rules.STARTING_FEN).tolist()
        val_docs = [
            board_tokens + [FINAL, MOVE + 5, VALUE + 3, MOVE + 7, END],
            board_tokens + [MOVE + 1, FINAL, MOVE + 9, VALUE + 2, END],
        ]
        train_docs = [
            board_tokens + [FINAL, MOVE + 5, VALUE + 3, END],
            board_tokens + [FINAL, MOVE + 8, VALUE + 4, MOVE + 2, END],
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            packed_dir = root / "packed"
            _write_packed(packed_dir, train_docs + val_docs, [0, 0, 1, 1])

            torch.manual_seed(23)
            model = PonderaModel(**TINY_MODEL).eval()
            documents = PackedDocuments(packed_dir)
            final_metrics = {}
            validation_loss(
                model,
                documents,
                budget=512,
                device=torch.device("cpu"),
                indices=torch.tensor([2, 3]).numpy(),
                final_metrics=final_metrics,
            )
            decision_losses = []
            suffix_losses = []
            with torch.no_grad():
                for doc in val_docs:
                    ids = torch.tensor(doc, dtype=torch.long)
                    logits = model(ids, [0, len(doc)]).float()
                    final_pos = doc.index(FINAL)
                    end_pos = doc.index(END)
                    decision_losses.append(
                        float(
                            F.cross_entropy(
                                logits[final_pos : final_pos + 1],
                                ids[final_pos + 1 : final_pos + 2],
                            )
                        )
                    )
                    for pos in range(final_pos + 1, end_pos - 1):
                        suffix_losses.append(
                            float(
                                F.cross_entropy(
                                    logits[pos : pos + 1], ids[pos + 1 : pos + 2]
                                )
                            )
                        )
            self.assertAlmostEqual(
                final_metrics["val_final_decision_nll"],
                sum(decision_losses) / len(decision_losses),
                places=5,
            )
            self.assertAlmostEqual(
                final_metrics["val_final_suffix_nll"],
                sum(suffix_losses) / len(suffix_losses),
                places=5,
            )

            probe_file = root / "probe.jsonl"
            probe_file.write_text(
                "".join(json.dumps(row) + "\n" for row in _fixture_rows()[:4])
            )
            expected_sha = hashlib.sha256(probe_file.read_bytes()).hexdigest()
            config = TrainConfig(
                max_pack_tokens=512,
                packs_per_update=1,
                updates=2,
                val_every=1,
                probe_think_every=2,
                probe_think_puzzles=2,
                probe_reasoning_tokens=3,
                checkpoint_every=2,
                seed=23,
            )
            torch.manual_seed(23)
            plain_model = PonderaModel(**TINY_MODEL)
            plain = train(
                plain_model,
                TINY_MODEL,
                packed_dir,
                config,
                root / "plain",
                track=False,
            )

            events = {}

            class Recorder(Callback):
                @property
                def name(self):
                    return "probe-event-recorder"

                def on_scalar_flush(self, scalar_records, *args, **kwargs):
                    for item in scalar_records:
                        events.setdefault(item.step, {})[item.key] = item.value.number

            previous_mode = os.environ.get("SWANLAB_MODE")
            os.environ["SWANLAB_MODE"] = "offline"
            recorder = Recorder()
            try:
                swanlab.merge_callbacks(recorder)
                torch.manual_seed(23)
                probed_model = PonderaModel(**TINY_MODEL)
                probed = train(
                    probed_model,
                    TINY_MODEL,
                    packed_dir,
                    config,
                    root / "probed",
                    track=True,
                    probe_puzzles=probe_file,
                )
            finally:
                global_callbacker.remove_callback(recorder.name)
                if previous_mode is None:
                    os.environ.pop("SWANLAB_MODE", None)
                else:
                    os.environ["SWANLAB_MODE"] = previous_mode

            for expected, observed in zip(
                plain_model.parameters(), probed_model.parameters(), strict=True
            ):
                torch.testing.assert_close(expected, observed, rtol=0, atol=0)
            self.assertEqual(
                [row["loss"] for row in plain["history"]],
                [row["loss"] for row in probed["history"]],
            )
            saved_run_config = json.loads((root / "probed" / "config.json").read_text())
            self.assertEqual(saved_run_config["probe_puzzles"]["sha256"], expected_sha)
            self.assertEqual(saved_run_config["probe_puzzles"]["count"], 4)

            step1, step2 = probed["history"]
            self.assertIn("val_final_decision_nll", step1)
            self.assertIn("val_final_suffix_nll", step1)
            self.assertIn("zero_elo", step1["probe"])
            self.assertNotIn("think_whole_acc", step1["probe"])
            self.assertIn("think_whole_acc", step2["probe"])
            self.assertIn("think_first_acc", step2["probe"])
            self.assertIn("think_gain_whole", step2["probe"])
            self.assertIn("development/final_decision_nll", events[1])
            self.assertIn("development/final_suffix_nll", events[1])
            self.assertIn("probe/zero_elo", events[1])
            self.assertNotIn("probe/think_whole_acc", events[1])
            self.assertIn("probe/think_whole_acc", events[2])
            self.assertIn("probe/think_mean_tokens", events[2])

            # Off-cadence updates=1 must still run both probes at the final update_limit.
            endpoint_config = TrainConfig(
                max_pack_tokens=512,
                packs_per_update=1,
                updates=1,
                val_every=10,
                probe_think_every=500,
                probe_think_puzzles=2,
                probe_reasoning_tokens=2,
                checkpoint_every=50,
                seed=23,
            )
            torch.manual_seed(23)
            endpoint = train(
                PonderaModel(**TINY_MODEL),
                TINY_MODEL,
                packed_dir,
                endpoint_config,
                root / "endpoint",
                track=False,
                probe_puzzles=probe_file,
            )
            final_row = endpoint["history"][-1]
            self.assertIn("val_loss", final_row)
            self.assertIn("zero_elo", final_row["probe"])
            self.assertIn("think_whole_acc", final_row["probe"])


if __name__ == "__main__":
    unittest.main()
