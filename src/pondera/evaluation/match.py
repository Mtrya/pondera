"""Run paired fastchess matches and retain complete machine-readable results."""

import datetime
import json
import math
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class MatchResult:
    games: int
    wins: int
    draws: int
    losses: int
    score: float
    elo_diff: float | None
    elo_ci: float | None


def parse_result(output: str, expected_games: int) -> MatchResult:
    scores = re.findall(
        r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", output
    )
    elos = re.findall(
        r"\nElo: (-?(?:[\d.]+|inf|nan)) \+/- (-?(?:[\d.]+|inf|nan))", output
    )
    if not scores or not elos:
        raise ValueError("Missing fastchess result")
    games, wins, losses, draws = map(int, scores[-1])
    if games != expected_games or wins + losses + draws != games:
        raise ValueError(f"Incomplete match: {games}/{expected_games} games")
    elo, ci = (float(value) for value in elos[-1])
    return MatchResult(
        games,
        wins,
        draws,
        losses,
        (wins + 0.5 * draws) / games,
        elo if math.isfinite(elo) else None,
        ci if math.isfinite(ci) else None,
    )


def _pondera_engine_spec(
    *,
    checkpoint,
    device,
    name,
    engine_module,
    reasoning_tokens=0,
    temperature=0.0,
    top_p=1.0,
    seed=None,
):
    if Path(checkpoint).exists():
        checkpoint = str(Path(checkpoint).resolve())
    args = [
        "-m",
        engine_module,
        "--checkpoint",
        str(checkpoint),
        "--device",
        device,
    ]
    if reasoning_tokens:
        args += ["--reasoning-tokens", str(reasoning_tokens)]
    if temperature > 0.0:
        args += ["--temperature", str(temperature), "--top-p", str(top_p)]
        if seed is not None:
            args += ["--seed", str(seed)]
    return [
        "-engine",
        f"cmd={sys.executable}",
        "args=" + shlex.join(args),
        f"name={name}",
    ], str(checkpoint)


def run_match(
    checkpoint,
    sf_depth=None,
    output_dir=None,
    games=100,
    concurrency=4,
    fastchess="fastchess",
    stockfish="stockfish",
    openings=None,
    device="cpu",
    tablebase_path=None,
    tb_pieces=7,
    engine_module="pondera.inference.vanilla_uci",
    *,
    reasoning_tokens=0,
    temperature=0.0,
    top_p=1.0,
    seed=None,
    pondera_name="pondera",
    sf_elo=None,
    sf_movetime=None,
    opponent_checkpoint=None,
    opponent_reasoning_tokens=0,
    opponent_device=None,
    opponent_temperature=0.0,
    opponent_top_p=1.0,
    opponent_seed=None,
    opponent_name=None,
    tc="300+0",
):
    opponent_modes = sum(
        value is not None for value in (sf_depth, sf_elo, opponent_checkpoint)
    )
    if opponent_modes != 1:
        raise ValueError(
            "Specify exactly one of sf_depth, sf_elo, or opponent_checkpoint"
        )
    if output_dir is None:
        raise ValueError("output_dir is required")
    if games < 2 or games % 2 or concurrency < 1 or reasoning_tokens < 0:
        raise ValueError(
            "Use an even positive game count, positive concurrency, and nonnegative reasoning tokens"
        )
    if sf_depth is not None and sf_depth < 1:
        raise ValueError("sf_depth must be positive")
    if sf_elo is not None and sf_elo < 1:
        raise ValueError("sf_elo must be positive")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    openings = (
        Path(openings).resolve()
        if openings
        else Path(str(files("pondera.evaluation").joinpath("openings.epd")))
    )
    if Path(fastchess).exists():
        fastchess = str(Path(fastchess).resolve())
    if Path(stockfish).exists():
        stockfish = str(Path(stockfish).resolve())

    engine_a, resolved_checkpoint = _pondera_engine_spec(
        checkpoint=checkpoint,
        device=device,
        name=pondera_name,
        engine_module=engine_module,
        reasoning_tokens=reasoning_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    resolved_opponent = None
    if opponent_checkpoint is not None:
        engine_b, resolved_opponent = _pondera_engine_spec(
            checkpoint=opponent_checkpoint,
            device=opponent_device or device,
            name=opponent_name or f"pondera-r{opponent_reasoning_tokens}",
            engine_module=engine_module,
            reasoning_tokens=opponent_reasoning_tokens,
            temperature=opponent_temperature,
            top_p=opponent_top_p,
            seed=opponent_seed,
        )
    elif sf_elo is not None:
        engine_b = [
            "-engine",
            f"cmd={stockfish}",
            f"name={opponent_name or f'sf-elo{sf_elo}'}",
            "option.Threads=1",
            "option.Hash=16",
            "option.UCI_LimitStrength=true",
            f"option.UCI_Elo={sf_elo}",
        ]
        if sf_movetime is not None:
            engine_b.append(f"st={sf_movetime}")
    else:
        engine_b = [
            "-engine",
            f"cmd={stockfish}",
            f"name={opponent_name or f'sf-d{sf_depth}'}",
            f"plies={sf_depth}",
            "option.Threads=1",
            "option.Hash=16",
        ]

    if sf_movetime is not None and sf_elo is not None:
        engine_a.append(f"tc={tc}")
        each_tc = []
    else:
        each_tc = [f"tc={tc}"]

    command = [
        str(fastchess),
        *engine_a,
        *engine_b,
        "-each",
        *each_tc,
        "timemargin=1000",
        "-rounds",
        str(games // 2),
        "-games",
        "2",
        "-concurrency",
        str(concurrency),
        "-openings",
        f"file={openings}",
        "format=epd",
        "order=sequential",
        "-draw",
        "movenumber=80",
        "movecount=10",
        "score=8",
        "-maxmoves",
        "200",
        "-pgnout",
        f"file={output_dir / 'games.pgn'}",
        "notation=uci",
        "-srand",
        "42",
    ]
    if tablebase_path:
        command += ["-tb", str(tablebase_path), "-tbpieces", str(tb_pieces)]
    metadata = {
        "checkpoint": resolved_checkpoint,
        "reasoning_tokens": reasoning_tokens,
        "opponent_depth": sf_depth,
        "opponent_elo": sf_elo,
        "opponent_checkpoint": resolved_opponent,
        "opponent_reasoning_tokens": (
            opponent_reasoning_tokens if opponent_checkpoint is not None else None
        ),
        "games_requested": games,
        "device": device,
        "search": False,
        "pondering": False,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "tc": tc,
        "engine_module": engine_module,
        "tablebase_path": str(tablebase_path) if tablebase_path else None,
        "tb_pieces": tb_pieces if tablebase_path else None,
        "command": command,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    process = subprocess.run(command, capture_output=True, text=True, cwd=output_dir)
    output = process.stdout + process.stderr
    (output_dir / "fastchess.log").write_text(output)
    process.check_returncode()
    result = parse_result(output, games)
    (output_dir / "result.json").write_text(
        json.dumps(asdict(result), indent=2, allow_nan=False) + "\n"
    )
    return result
