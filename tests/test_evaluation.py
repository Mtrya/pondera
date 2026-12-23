import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from pondera.chess import _rules as rules
from pondera.chess.vocabulary import CHESS_VOCAB_SIZE
from pondera.data.trace import TRACE_GRAMMAR_VERSION
from pondera.evaluation.match import parse_result, run_match
from pondera.models import PonderaModel

CONFIG = {
    "segments": [{"blocks": ["softmax"]}],
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_heads": 2,
    "num_kv_heads": 2,
}


def save_model(path):
    config = {**CONFIG, "vocab_size": CHESS_VOCAB_SIZE}
    torch.manual_seed(640)
    model = PonderaModel(**config)
    torch.save(
        {
            "format_version": 1,
            "arch": "pondera",
            "model_config": config,
            "model_state_dict": model.state_dict(),
            "tokenizer_identity": {
                "grammar_version": TRACE_GRAMMAR_VERSION,
                "merge_entries": [],
            },
        },
        path,
    )


class EvaluationTests(unittest.TestCase):
    def test_complete_and_incomplete_result(self):
        output = "Games: 2, Wins: 1, Losses: 0, Draws: 1\nElo: 190.85 +/- nan\n"
        result = parse_result(output, 2)
        self.assertEqual(result.score, 0.75)
        self.assertIsNone(result.elo_ci)
        with self.assertRaises(ValueError):
            parse_result(output, 4)

        all_loss = "Games: 2, Wins: 0, Losses: 2, Draws: 0\nElo: -inf +/- -nan\n"
        result = parse_result(all_loss, 2)
        self.assertEqual(
            (result.losses, result.elo_diff, result.elo_ci), (2, None, None)
        )

    def test_real_uci_process(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            save_model(checkpoint)
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pondera.inference.vanilla_uci",
                    "--checkpoint",
                    str(checkpoint),
                ],
                input=(
                    "uci\nisready\nposition startpos moves e2e4\ngo\n"
                    "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\ngo\nisready\n"
                    "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\ngo\nisready\nquit\n"
                ),
                text=True,
                capture_output=True,
                check=True,
                timeout=30,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            lines = process.stdout.splitlines()
            self.assertIn("uciok", lines)
            self.assertIn("readyok", lines)
            best = [line.split()[1] for line in lines if line.startswith("bestmove ")]
            board = rules.Board()
            board.push_uci("e2e4")
            self.assertIn(rules.Move.from_uci(best[0]), board.legal_moves)
            self.assertEqual(best[1:], ["0000", "0000"])
            self.assertEqual(lines.count("readyok"), 3)
            self.assertTrue(
                all(
                    line.startswith(("id ", "uciok", "readyok", "bestmove "))
                    for line in lines
                )
            )

    def test_uci_handshake_does_not_load_checkpoint(self):
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "pondera.inference.vanilla_uci",
                "--checkpoint",
                "/nonexistent/model.pth",
            ],
            input="uci\nisready\nquit\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        self.assertIn("readyok", process.stdout.splitlines())

    @unittest.skipUnless(
        shutil.which("fastchess") and shutil.which("stockfish"),
        "Requires fastchess and Stockfish on PATH",
    )
    def test_real_paired_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pth"
            save_model(checkpoint)
            openings = root / "openings.epd"
            openings.write_text("7k/5K2/6Q1/8/8/8/8/8 w - -\n")
            result = run_match(
                checkpoint, 1, root / "match", games=2, concurrency=1, openings=openings
            )
            self.assertEqual(result.games, 2)
            self.assertTrue((root / "match/result.json").is_file())
            self.assertTrue((root / "match/games.pgn").is_file())
            h2h = run_match(
                checkpoint,
                output_dir=root / "h2h",
                games=2,
                concurrency=1,
                openings=openings,
                reasoning_tokens=1,
                opponent_checkpoint=checkpoint,
                opponent_reasoning_tokens=0,
            )
            self.assertEqual(h2h.games, 2)
