"""Pondera interactive chess studio backed by Gradio Server + ZeroGPU."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import math
import shutil
import threading
import time
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import chess
import chess.engine
import spaces  # MUST precede torch / CUDA imports on ZeroGPU
import torch
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from gradio import Server
from live_tree import LiveTreeParser

from pondera.inference.trace import Predictor

MODEL_ID = os.environ.get("PONDERA_MODEL_ID", "kaupane/Pondera-Base")
STATIC_DIR = Path(__file__).parent / "static"
INDEX_FILE = Path(__file__).parent / "index.html"
STOCKFISH_PATH = (
    os.environ.get("STOCKFISH_PATH")
    or shutil.which("stockfish")
    or ("/usr/games/stockfish" if Path("/usr/games/stockfish").is_file() else None)
)

# Load eagerly at module scope onto "cuda" so ZeroGPU packs weights once.
predictor = Predictor.from_pretrained(MODEL_ID, device="cuda")

_SF_LOCK = threading.Lock()
_SF_ENGINE: chess.engine.SimpleEngine | None = None


def _get_stockfish() -> chess.engine.SimpleEngine | None:
    global _SF_ENGINE
    if not STOCKFISH_PATH:
        return None
    if _SF_ENGINE is None:
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        engine.configure({"Threads": 2, "Hash": 64})
        _SF_ENGINE = engine
    return _SF_ENGINE


def _reset_stockfish():
    global _SF_ENGINE
    if _SF_ENGINE is not None:
        try:
            _SF_ENGINE.quit()
        except Exception:
            pass
        _SF_ENGINE = None


def _cp_to_win_pct(cp: int) -> float:
    # Standard Lichess logistic mapping from White centipawns to [0, 100].
    x = max(-4000, min(4000, cp))
    return round(100.0 / (1.0 + math.exp(-0.00368208 * x)), 1)


def _format_sf_label(cp: int | None, mate: int | None, winner: str | None) -> str:
    if winner is not None:
        return "#"
    if mate is not None:
        return f"M{abs(mate)}"
    if cp is None:
        return "0.0"
    pawns = cp / 100.0
    if abs(cp) < 5:
        return "0.0"
    if abs(cp) >= 1000:
        return f"{pawns:+.0f}"
    return f"{pawns:+.1f}"


@lru_cache(maxsize=2048)
def _eval_fen_cached(normalized_fen: str) -> dict:
    board = chess.Board(normalized_fen)
    if board.is_game_over():
        outcome = board.outcome()
        if outcome and outcome.winner is not None:
            white_won = outcome.winner == chess.WHITE
            return {
                "available": True,
                "white_cp": None,
                "white_mate": 0,
                "winner": "w" if white_won else "b",
                "win_pct": 100.0 if white_won else 0.0,
                "label": "#",
                "depth": 0,
            }
        return {
            "available": True,
            "white_cp": 0,
            "white_mate": None,
            "winner": None,
            "win_pct": 50.0,
            "label": "0.0",
            "depth": 0,
        }

    with _SF_LOCK:
        for attempt in range(2):
            engine = _get_stockfish()
            if engine is None:
                return {"available": False}
            try:
                info = engine.analyse(board, chess.engine.Limit(time=0.12, depth=16))
                break
            except Exception:
                _reset_stockfish()
                if attempt == 1:
                    return {"available": False}

    score = info["score"].white()
    depth = int(info.get("depth", 0))
    if score.is_mate():
        mate = score.mate()
        win_pct = 100.0 if (mate is not None and mate > 0) else 0.0
        return {
            "available": True,
            "white_cp": None,
            "white_mate": mate,
            "winner": None,
            "win_pct": win_pct,
            "label": _format_sf_label(None, mate, None),
            "depth": depth,
        }
    cp = int(score.score(mate_score=10000) or 0)
    return {
        "available": True,
        "white_cp": cp,
        "white_mate": None,
        "winner": None,
        "win_pct": _cp_to_win_pct(cp),
        "label": _format_sf_label(cp, None, None),
        "depth": depth,
    }


def _estimate_duration(
    fen: str,
    repetition: int = 1,
    reasoning_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = -1,
    *args,
    **kwargs,
) -> int:
    budget = max(0, min(16384, int(reasoning_tokens)))
    if budget == 0:
        return 10
    # Sized for fused StaticDecoder + CUDAGraph with headroom for cold JIT warmup.
    return min(300, max(12, int(10 + (budget + 64) / 80.0)))


@spaces.GPU(duration=_estimate_duration)
def _think_gpu(
    fen: str,
    repetition: int = 1,
    reasoning_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = -1,
):
    board = chess.Board(fen)
    if board.is_game_over():
        raise ValueError("Position is already terminal")
    budget = max(0, min(16384, int(reasoning_tokens)))
    rep = max(1, min(5, int(repetition)))
    temp = max(0.0, min(2.0, float(temperature)))
    p = max(0.05, min(1.0, float(top_p)))
    actual_seed = None if int(seed) < 0 else int(seed)

    # Initialize fused BF16 static-buffer decoder inside the active GPU context.
    if predictor._decoder is None:
        t_init = time.monotonic()
        torch.set_float32_matmul_precision("high")
        predictor.enable_fast_decode(
            dtype=torch.bfloat16, max_seq_len=2048, cudagraph=True
        )
        print(
            f"[pondera] fast decode ready in {time.monotonic() - t_init:.2f}s "
            f"(triton={predictor._decoder._use_triton}, "
            f"cudagraph={predictor._decoder._graph is not None})",
            flush=True,
        )

    parser = LiveTreeParser(fen, rep)
    started = time.monotonic()
    last_emit = 0.0

    for step in predictor.stream(
        fen,
        rep,
        reasoning_tokens=budget,
        answer_tokens=64,
        temperature=temp,
        top_p=p,
        seed=actual_seed,
        legal_decision=True,
    ):
        milestone = parser.feed_atoms(step.atoms)
        now = time.monotonic()

        if step.done:
            gen = step.generation
            decision_uci = (
                gen.answer.decision if gen and gen.answer.move_legal else None
            )
            if decision_uci is None:
                logits = predictor.decision_logits(fen, rep, reasoning_tokens=0)
                from pondera.inference.vanilla_uci import choose_legal_move

                decision_uci = choose_legal_move(logits, fen)
            payload = parser.snapshot(
                reasoning_tokens=step.reasoning_tokens,
                answer_tokens=step.answer_tokens,
                budget=budget,
                elapsed_s=now - started,
                phase="done",
                forced_final=gen.forced_final if gen else False,
                done=True,
                legal_decision_uci=decision_uci,
            )
            yield json.dumps(payload, separators=(",", ":"))
            return

        # Keep SSE at ~16-30 FPS so JSON serialization never throttles fast GPU decode.
        elapsed_emit = now - last_emit
        if elapsed_emit >= 0.06 or (milestone and elapsed_emit >= 0.03):
            last_emit = now
            payload = parser.snapshot(
                reasoning_tokens=step.reasoning_tokens,
                answer_tokens=step.answer_tokens,
                budget=budget,
                elapsed_s=now - started,
                phase=step.phase,
                forced_final=step.forced,
                done=False,
            )
            yield json.dumps(payload, separators=(",", ":"))


app = Server(title="Pondera — Internalized Chess Tree Search")


@app.api(name="think", concurrency_limit=2, time_limit=360)
def think(
    fen: str,
    repetition: int = 1,
    reasoning_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = -1,
) -> Iterator[str]:
    """Stream Pondera's internalized tree search and legal chess move as JSON snapshots.

    Args:
        fen: Standard FEN string of a non-terminal chess position.
        repetition: Position occurrence count (1..5).
        reasoning_tokens: Maximum thought tokens before FINAL (0..16384).
        temperature: Sampling temperature (0.0 for greedy decoding).
        top_p: Nucleus sampling threshold in (0, 1].
        seed: Random seed (-1 for non-deterministic sampling).
    """
    yield from _think_gpu(fen, repetition, reasoning_tokens, temperature, top_p, seed)


@app.get("/api/eval")
def eval_position(fen: str):
    """Evaluate a position on CPU with Stockfish (uses zero ZeroGPU quota)."""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return JSONResponse({"available": False, "error": str(exc)}, status_code=400)
    # Normalize counters so identical positions hit the LRU cache.
    normalized = " ".join(board.fen().split(" ")[:4]) + " 0 1"
    return JSONResponse(_eval_fen_cached(normalized))


@app.get("/", response_class=HTMLResponse)
async def homepage():
    return INDEX_FILE.read_text(encoding="utf-8")


@app.get("/static/{filename:path}")
async def static_file(filename: str):
    target = (STATIC_DIR / filename).resolve()
    if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
        return HTMLResponse("Not found", status_code=404)
    media = "application/javascript" if target.suffix in (".js", ".mjs") else None
    return FileResponse(target, media_type=media)


demo = app

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
