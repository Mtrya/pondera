# Pondera-Base Evaluation & Behavioral Analysis

This report characterizes **Pondera-Base** (`kaupane/Pondera-Base`), the supervised pretraining milestone of Pondera (99.83M parameters, 1 single-pass epoch over 24.59M positions / 48.2B packed tokens from [`kaupane/chess-reasoning`](https://huggingface.co/datasets/kaupane/chess-reasoning)). The evaluation asks two questions: how strongly does the base model play with and without test-time thinking, and how faithfully does it internalize tree search inside its own token stream before reinforcement learning?

## Headline Summary

- **Playing strength (Stockfish 17.1 UCI Elo)**: Zero-think plays at roughly **~1515 Elo** across 300 paired games against Stockfish `UCI_LimitStrength` (`+139` vs 1320, `+3.5` vs 1500, `-104` vs 1700), outperforming the historical `ChessFormer-SL` baseline by **+113 to +179 Elo** across fixed depths `d1`, `d4`, and `d8` even with zero reasoning tokens. Allowing internalized tree search adds **~+125 to +160 Elo**, bringing `Pondera-Base` to **~1640–1680 Stockfish UCI Elo** (`+124.5 ± 99.2` head-to-head at 512 tokens vs zero-think; `-21.7 ± 138.2` directly against `sf-elo1700` at 256 tokens).
- **Test-time scaling on tactics & positions**: On 96 stratified held-out Lichess puzzles, Puzzle Elo rises from **1691 → 1831 (+140 Elo)** with thinking and whole-puzzle solve rate on `≥2200` master tactics doubles (**12.5% → 25.0%**). On 96 held-out game positions graded by Stockfish 17.1, mean centipawn loss drops **82.4 → 55.1 cp (-33%)**, severe blunders (`≥200 cp`) drop nearly in half (**15.7% → 8.3%**), and expected-score loss drops **38%** (`0.1091 → 0.0675`).
- **Faithful mental chess & tree search**: Across 50,353 internally generated search moves and 5,915 complete `BOARD` self-checks, internal move legality is **97.51%** and exact 64-square + metadata board reconstruction fidelity is **98.06%**. **83.3%** of full multi-thousand-token traces pass Pondera's strict rule-checked `replay()` end-to-end (**89.6%** excluding budget cutoffs mid-`BOARD`).
- **Clear targets for RL**: Supervised pretraining already unlocks real test-time scaling, yet puzzle accuracy plateaus around `1024–2048` tokens, root value calibration peaks at `256` tokens before drifting slightly on very long traces, and the model occasionally talks itself out of a good zero-think move.

![Pondera-Base test-time scaling on held-out positions and Lichess puzzles](figures/pondera_base_scaling.svg)

---

## 1. Playing Strength & Elo Anchoring

All matches use paired openings from [`openings.epd`](../src/pondera/evaluation/openings.epd), greedy decoding, legal-masked root decision selection, and zero external search. Stockfish `UCI_LimitStrength` anchors use `st=0.15s` per move (`Threads=1`, `Hash=16 MB`).

![Pondera-Base playing strength and game-phase breakdown](figures/pondera_base_strength.svg)

| Configuration | Opponent | Games | W–D–L | Score | Elo Diff (95% CI) | Implied Anchor |
|---|---|---:|---|---:|---:|---:|
| Pondera-Base (`0` tok) | Stockfish 17.1 `d1` | 100 | 9–56–35 | 0.370 | `-92.5 ± 52.4` | +113 vs `ChessFormer-SL` |
| Pondera-Base (`0` tok) | Stockfish 17.1 `d4` | 100 | 0–45–55 | 0.225 | `-214.9 ± 48.9` | +179 vs `ChessFormer-SL` |
| Pondera-Base (`0` tok) | Stockfish 17.1 `d8` | 100 | 0–6–94 | 0.030 | `-603.9 ± 173.3` | +116 vs `ChessFormer-SL` |
| Pondera-Base (`0` tok) | Stockfish 17.1 `UCI_Elo=1320` | 100 | 55–28–17 | 0.690 | `+139.0 ± 57.7` | ~1459 Elo |
| Pondera-Base (`0` tok) | Stockfish 17.1 `UCI_Elo=1500` | 100 | 41–19–40 | 0.505 | `+3.5 ± 63.5` | ~1503 Elo |
| Pondera-Base (`0` tok) | Stockfish 17.1 `UCI_Elo=1700` | 100 | 28–15–57 | 0.355 | `-103.7 ± 65.9` | ~1596 Elo |
| Pondera-Base (`256` tok) | Stockfish 17.1 `UCI_Elo=1700` | 32 | 14–2–16 | 0.469 | `-21.7 ± 138.2` | **~1678 Elo** |
| Pondera-Base (`512` tok) | Pondera-Base (`0` tok) | 32 | 15–13–4 | 0.672 | **`+124.5 ± 99.2`** | **~1640 Elo** |

In the 32-game `think 512` vs `zero` head-to-head match (15 White / 17 Black for thinking; 19 checkmates, 13 draw-rule terminations, mean length 68.9 plies), the 12 complete swapped-color opening pairs scored `10W–10D–4L` (`0.625`, `+88.7` Elo; 2 clean 2–0 sweeps and 4 wins by 1.5–0.5 against a single 0–2 pair loss).

---

## 2. Test-Time Scaling on Held-Out Positions & Puzzles

### Held-out game positions (`n = 96` validation roots)

Sampled deterministically from the held-out `validation` split of `kaupane/chess-reasoning` and graded with Stockfish 17.1 (`10,000` nodes per legal move, fresh search state per candidate). Each position generates one greedy prefix up to `4096` tokens and evaluates every nested budget cutoff with `FINAL`.

| Budget | Mean Tok | Truncated | Raw Legal | Valid Answer | Best Move | Mean CP Loss | Median CP Loss | Blunder `≥100cp` | Blunder `≥200cp` | Exp. Score Loss | Value MAE | Value `r` | Legal PV Plies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | 0 | — | 100.0% | 94.8% | 50.0% | 82.4 | 8.0 | 16.9% | 15.7% | 0.1091 | 0.227 | 0.758 | 14.0 |
| `256` | 242 | 84.4% | 100.0% | 93.8% | 46.9% | 67.8 | 8.0 | 15.5% | 13.1% | 0.0853 | **0.165** | **0.864** | 12.2 |
| `1024` | 805 | 64.6% | 100.0% | 92.7% | 49.0% | 70.5 | 8.0 | 14.3% | 13.1% | 0.0806 | 0.192 | 0.816 | 13.9 |
| `2048` | 1,417 | 50.0% | 100.0% | 92.7% | **51.0%** | 56.4 | 7.5 | **10.7%** | **8.3%** | **0.0675** | 0.223 | 0.797 | 14.6 |
| `4096` | 2,251 | 34.4% | 100.0% | 94.8% | **51.0%** | **55.1** | **7.0** | 11.9% | **8.3%** | 0.0684 | 0.248 | 0.782 | **15.0** |

### Held-out Lichess puzzles (strictly from the unseen 20% tail)

First, on the full **512-puzzle zero-think benchmark** (128 puzzles per rating bucket, 1,330 solver turns), `Pondera-Base` achieves **Puzzle Elo 1650.4**, raw move legality **99.77%** (`1327/1330`), first-move accuracy **63.3%**, and whole-puzzle accuracy **42.0%** (`<1400`: 78.9%, `1400–1800`: 50.8%, `1800–2200`: 27.3%, `≥2200`: 10.9%).

Across reasoning budgets on the **96-puzzle stratified slice** (24 per rating bucket, 254 solver turns):

| Budget | Mean Tok/Turn | Truncated | Raw Legal | First-Move | Whole-Puzzle | **Puzzle Elo** | `<1400` | `1400–1800` | `1800–2200` | `≥2200` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | 0 | — | 100.0% | 67.7% | 44.8% | **1691** | 87.5% | 45.8% | 33.3% | 12.5% |
| `256` | 237 | 81.1% | 100.0% | **71.9%** | 52.1% | **1814 (+123)** | **91.7%** | **62.5%** | 33.3% | 20.8% |
| `1024` | 684 | 49.2% | 100.0% | **71.9%** | **53.1%** | **1831 (+140)** | **91.7%** | **62.5%** | **37.5%** | 20.8% |
| `2048` | 1,135 | 36.6% | 100.0% | 70.8% | **53.1%** | **1831 (+140)** | **91.7%** | 58.3% | **37.5%** | **25.0%** |
| `4096` | 1,724 | 20.5% | 100.0% | **71.9%** | **53.1%** | **1831 (+140)** | **91.7%** | 58.3% | **37.5%** | **25.0%** |

On an extended **8,192-token tail check** (`n = 29` puzzles, 70 turns), natural-completion truncation falls all the way to **2.9%** (mean length `1,976` tokens/turn), while Base puzzle Elo stays flat from `256` through `8192` (`1695 → 1806`).

### Greedy vs. sampling comparison (`n = 48` puzzles @ `2048` tokens)

| Decoding | Mean Tok/Turn | Raw Legal | Valid Answer | First-Move | Whole-Puzzle | Puzzle Elo |
|---|---:|---:|---:|---:|---:|---:|
| Greedy (`T = 0.0`) | 1,170 | 100.0% | 86.3% | 75.0% | **54.2%** | **1848** |
| Sampled (`T = 0.5, top_p = 0.95`) | 1,245 | 100.0% | **90.6%** | **79.2%** | 52.1% | 1814 |

Moderate sampling preserves 100% move legality and actually improves answer-suffix validity and first-move hit rate while adding natural diversity across multi-turn sequences, making greedy (`T = 0.0`) the clean default for strongest play and `T ∈ [0.3, 0.6]` effective for varied games and RL rollout exploration.

---

## 3. Qualitative Characteristics of Internalized Search

### Where thinking helps most: game-phase asymmetry

| Game Phase | Positions | Zero-Think ESL | Thinking (`4096`) ESL | Relative Reduction | Zero Best-Move | Think Best-Move |
|---|---:|---:|---:|---:|---:|---:|
| Opening (`≤12` moves, `≥26` pieces) | 9 | 0.0404 | 0.0578 | +43% (noise) | 55.6% | 44.4% |
| Middlegame | 62 | 0.1101 | **0.0800** | **-27%** | 54.8% | 53.2% |
| Endgame (`≤12` pieces) | 25 | 0.1314 | **0.0435** | **-67%** | 36.0% | **48.0%** |

Zero-think intuition is already sharp in opening positions, where patterns are dense in the training distribution. In endgames — where a single tempo or king-square difference swings the evaluation by 500+ cp — internalized calculation cuts expected-score loss by two thirds.

### Internalized search-tree faithfulness

Auditing all 96 held-out root traces (`4096` budget) through Pondera's exact grammar and chess rules:

| Trace Property | Measured Value |
|---|---|
| Strict `replay()` end-to-end pass rate | **83.3%** (`80 / 96`; **89.6%** excluding 6 budget cutoffs mid-`BOARD`) |
| Strict failure breakdown across 96 traces | 6 `board_truncated` (budget cutoff), 5 `illegal_move`, 4 `move_after_terminal`, **1 `board_mismatch`** |
| Internal moves explored | **50,353** total (`524.5` / root) — **97.51% legal** |
| Complete internal `BOARD` self-checks | **5,915** total (`61.6` / root) — **98.06% exact match** (all 64 squares + metadata) |
| Search tree structure (per root) | Mean **9.69 `DEPTH` rounds**, **18.25 max ply depth**, **258.7 `REFUTED`**, **366.9 `BACK`**, **155.6 `RESET`** |

### Case study: refuting its own zero-think move (`Lichess #xDyai`, rating 2471)

Position (Black to move): `r1bq1rk1/p5bp/2p3pn/2p1Np2/4P3/2NP2QP/PPP3P1/R1B2RK1 b - - 0 14`

- **Zero-think (`0` tokens)**: Plays `14... Nf7`, blundering straight into `15. Nxf7 Rxf7 16. Be3`.
- **Internalized tree search (finishes naturally in 474 tokens, 310 steps, strictly valid under `replay()`)**:
  1. Opens `DEPTH 1`, plays `14... Qd4+`, emits an exact 32-piece `BOARD` snapshot, and calculates 6 plies deep: `15. Be3 Qxe5 16. Qxe5 Bxe5 17. Bxc5`.
  2. Emits a second exact `BOARD` snapshot 6 plies away from the root, evaluates **`+0.997`** (winning a piece), and backs that score up the stack through five `BACK` tokens.
  3. Emits `RESET` to return to the root, explicitly explores its own zero-think candidate `14... Nf7` (`15. Nxf7 Rxf7 16. Be3`), emits an exact `BOARD` snapshot 4 plies deep, and evaluates **`-0.978`** — directly refuting its initial instinct.
  4. Commits to **`FINAL Qd4+ (+0.997) PV: Be3 Qxe5 Qxe5 Bxe5 Bxc5 END`**.

Similar self-corrections appear across held-out endgames and middlegames, such as `4k3/5p1p/p6b/5b2/4N3/3p2P1/1r3P1P/R3K2R w - - 0 35` (`Nf6+` `-521 cp` → `Nd6+` `0 cp` in 256 tokens) and `6R1/8/2k2K2/8/7p/7P/5rP1/8 w - - 37 70` (`Kg5` `-686 cp` → `Ke5` `0 cp` in 256 tokens). Both positions are included as presets in the [live HF Space](https://huggingface.co/spaces/kaupane/Pondera).

### Limitations of supervised pretraining (targets for RL)

1. **Test-time saturation**: Roughly 90% of Base's puzzle Elo gain arrives within the first 256 tokens and plateaus around 1,024–2,048 tokens, even though natural traces run up to ~2,000 tokens on average.
2. **Value drift on long traces**: Root value calibration improves markedly at 256 tokens (`MAE 0.227 → 0.165`, `r = 0.758 → 0.864`) and then drifts back toward `0.248` at 4,096 tokens while move quality keeps improving — suggesting the value head over-conditions on noisy late-trace evaluations under imitation loss.
3. **Occasional self-talk-out mind-changes**: While mind-changes deliver strong net gains (`+44 cp` mean gain on changed roots at 256 tokens), Base occasionally switches away from an already-optimal zero-think move after a mis-evaluated interior branch. Outcome-grounded reinforcement learning directly addresses all three failure modes.

---

## 4. Technical Provenance

- **Weights**: `kaupane/Pondera-Base` (`99,829,544` parameters, FP32 `model.safetensors`, Apache-2.0)
- **Architecture**: `configs/train.toml` — `hidden_size = 768`, `intermediate_size = 1280`, `12` heads (`9` chronological KDA + `3` stack-following KDA, `num_kv_heads = 3`), `16` unique blocks executed as `32` effective blocks (4 prelude + 8 middle blocks repeated 3× + 4 coda), Block Attention Residuals, chess-path navigation reads, factorized move head, `8,192`-token merged vocabulary.
- **Training exposure**: `48,517` optimizer updates (`24,592,904` presented documents, 1 epoch over `kaupane/chess-reasoning`), Hyperball/Muon + AdamW cosine schedule.
- **Held-out corpus NLL** (`pondera.evaluation.loss`, all `2,000` validation documents / `3,792,419` labeled tokens, BF16): **`0.5370`**.
