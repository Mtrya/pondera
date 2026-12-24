# Pondera

**Can a neural model internalize tree search and planning?**

Pondera investigates whether a single autoregressive neural model can learn to execute tree-structured chess search inside its own token stream and hidden state — proposing candidate variations, pruning refuted lines, tracking board state across branches, and revising its move — with no external search engine at inference time.

**[Try the Live Interactive Demo (HF Space)](https://huggingface.co/spaces/kaupane/Pondera)** · **[Pondera-Base Weights (100M)](https://huggingface.co/kaupane/Pondera-Base)** · **[Chess-Reasoning Dataset (24.6M / 48.2B tok)](https://huggingface.co/datasets/kaupane/chess-reasoning)** · **[Full Evaluation Report](results/pondera_base.md)**

![Pondera-Base test-time scaling across held-out positions and Lichess puzzles](results/figures/pondera_base_scaling.svg)

---

## Current Milestone: Pondera-Base (Supervised Pretraining)

Pondera-Base is the **100M-parameter pretrained base checkpoint**, trained for one epoch over 24.6M Stockfish-derived search traces ([`kaupane/chess-reasoning`](https://huggingface.co/datasets/kaupane/chess-reasoning)) before reinforcement learning. Even from supervised pretraining alone, internalized tree search measurably improves playing strength and tactical accuracy as test-time thinking budget grows:

| Capability | Zero-Think (`0` tok) | With Internalized Search |
|---|---:|---:|
| **Estimated Playing Strength** (Stockfish 17.1 UCI Elo) | **~1515 Elo** (`+3.5` vs SF-1500, 300 games) | **~1640–1680 Elo** (`+124.5` H2H @ 512 tok; `-21.7` vs SF-1700 @ 256 tok) |
| **vs. Historical `ChessFormer-SL`** (`sf-d1` / `sf-d4` / `sf-d8`) | **+113 / +179 / +116 Elo** | — |
| **Held-Out Lichess Puzzle Elo** (96 stratified puzzles) | **1691** (`12.5%` on `≥2200`) | **1831 (+140 Elo)** (`25.0%` on `≥2200`, 2×) |
| **Held-Out Position Quality** (96 roots, SF 17.1 10k nodes) | `82.4` cp loss · `15.7%` blunders (`≥200cp`) | **`55.1` cp loss (-33%)** · **`8.3%` blunders** (-47%) |
| **Endgame Expected-Score Loss** (`≤12` pieces) | `0.131` | **`0.044` (-67%)** |
| **Internal Search Faithfulness** (50,353 searched moves) | — | **97.5% legal internal moves** · **98.1% exact `BOARD` checks** (5,915 checks) |

### What internalized search looks like in practice

On a 2471-rated held-out Lichess tactic (`r1bq1rk1/p5bp/2p3pn/2p1Np2/4P3/2NP2QP/PPP3P1/R1B2RK1 b - - 0 14`, Black to move), Pondera-Base's zero-think instinct blunders with `14... Nf7`. Given a thinking budget, it completes a 474-token strictly valid search trace:

1. Opens `DEPTH 1`, calculates the 6-ply tactical line `14... Qd4+ 15. Be3 Qxe5 16. Qxe5 Bxe5 17. Bxc5`, emits an exact 64-square `BOARD` self-check 6 plies deep, evaluates **`+0.997`**, and backs the score up the tree via `BACK` tokens.
2. Emits `RESET` to return to the root, tests its own zero-think move `14... Nf7` (`15. Nxf7 Rxf7 16. Be3`), checks the board 4 plies deep, and evaluates **`-0.978`**.
3. Commits to **`FINAL Qd4+ (+0.997) PV: Be3 Qxe5 Qxe5 Bxe5 Bxc5 END`**.

You can step through mind-changes like this live — or play directly against Pondera and watch its search tree grow node-by-node — in the [interactive HF Space](https://huggingface.co/spaces/kaupane/Pondera).

**Project status.** This is the Base pretraining milestone of an ongoing project. Reinforcement learning to push reasoning depth, value calibration, and playing strength beyond supervised imitation is the next phase.

---

## Quick Start

### Install

```bash
git clone https://github.com/Mtrya/pondera.git
cd pondera
uv sync --no-dev
```

Python 3.13+ and a Rust toolchain (Maturin compiles the chess rules extension) are required. For CUDA training kernels, pass `--extra cuda`; inference works out of the box on CPU and CUDA without `fla-core`. Install Stockfish and `fastchess` separately if you plan to run engine-graded evaluation or matches.

### Run inference with `kaupane/Pondera-Base`

```python
from pondera.inference.trace import Predictor

predictor = Predictor.from_pretrained("kaupane/Pondera-Base", device="cuda")

# Endgame position where zero-think plays Nf6+ (-521 cp) and thinking finds Nd6+ (0 cp)
fen = "4k3/5p1p/p6b/5b2/4N3/3p2P1/1r3P1P/R3K2R w - - 0 35"
result = predictor.generate(
    fen,
    reasoning_tokens=512,
    temperature=0.0,
    legal_decision=True,
)
print("Move:", result.answer.decision, "Value:", result.answer.value)
print("PV:", " ".join(result.answer.pv[:8]))
print("Tokens:", result.reasoning_tokens, "Valid:", result.answer.valid)
```

Use `predictor.stream(fen, reasoning_tokens=1024, legal_decision=True)` to receive token-by-token events while Pondera thinks, or serve Pondera directly over UCI:

```bash
uv run python -m pondera.inference.vanilla_uci --checkpoint kaupane/Pondera-Base --device cuda --reasoning-tokens 512
```

---

## Architecture & Data Overview

- **Unified trace representation**: Every position is encoded in the side-to-move's canonical frame as sparse `(square, piece)` atoms plus 8 metadata atoms, followed by a single token stream of tree-search operations (`DEPTH`, `MOVE`, `BACK`, `RESET`, `REFUTED`, `BOARD`, `VALUE` / `MATE`, `FINAL`, PV, `END`) compressed into an `8,192`-token merged vocabulary.
- **Looped hybrid Transformer (`99.83M` params)**: 16 unique blocks executed as 32 effective blocks (4 prelude + 8 middle blocks repeated 3× with gated cross-pass messages + 4 coda), combining Kimi Delta Attention (`9` chronological heads + `3` stack-following heads that roll back state on `BACK` / `RESET`), grouped-query softmax attention with chess-path navigation reads, Block Attention Residuals, and a factorized move head. See [`configs/train.toml`](configs/train.toml).
- **Training corpus**: [`kaupane/chess-reasoning`](https://huggingface.co/datasets/kaupane/chess-reasoning) (CC0-1.0) — 24.6M positions from Lichess Elite games and Lichess puzzles with multi-depth Stockfish 17.1 traces synthesized across four structural axes (`configs/data.toml`).

---

## Where to Go Next

| Goal | Resource |
|---|---|
| Play against Pondera & watch its live search tree | [Hugging Face Space (`kaupane/Pondera`)](https://huggingface.co/spaces/kaupane/Pondera) |
| Read the full Base evaluation, Elo breakdown & trace audit | [`results/pondera_base.md`](results/pondera_base.md) · [`results/leaderboard.md`](results/leaderboard.md) |
| Download weights & Model Card | [`kaupane/Pondera-Base`](https://huggingface.co/kaupane/Pondera-Base) (Apache-2.0) |
| Explore or stream the 24.6M training corpus | [`kaupane/chess-reasoning`](https://huggingface.co/datasets/kaupane/chess-reasoning) (CC0-1.0) · [`docs/data.md`](docs/data.md) |
| Reproduce training or inspect module boundaries | [`configs/train.toml`](configs/train.toml) · [`docs/architecture.md`](docs/architecture.md) |
| Run checkpoint evaluation or `fastchess` matches | [`configs/eval.toml`](configs/eval.toml) · [`src/pondera/evaluation/README.md`](src/pondera/evaluation/README.md) |

## Development

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run lint-imports
cargo fmt --manifest-path rust/chess/Cargo.toml --check
uv run python -m unittest discover -s tests -v
```
