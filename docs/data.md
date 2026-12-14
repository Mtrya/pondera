# Data pipeline and trace synthesis

Pondera prepares chess root positions from Lichess Elite games and Lichess Puzzles, runs an external instrumented Stockfish 17.1 teacher to record search trees, synthesizes training traces across varied traversal and pruning styles, and produces both Hugging Face Parquet datasets and packed token memory maps for training.

**Produce each document's base trace atoms once.** Curation writes the human-readable `trace_text`, the unmerged base `trace_atom_ids`, and the per-row `synthesis` metadata together in each local shard. Hugging Face export projects the shared columns directly from those accepted shards, and vocabulary fitting and encoding read the same stored base atoms.

---

## Chapter 1: Macro pipeline — from raw corpora to packed training streams

```mermaid
flowchart TD
    elite["Lichess Elite PGN archive"] --> prepare["1. Prepare roots"]
    puzzles["Pinned Lichess Puzzles Parquet"] --> prepare
    prepare --> roots["Immutable root pool<br/>roots.parquet + pool.manifest.json"]
    roots --> curate["2. Curate with instrumented Stockfish"]
    curate --> release["Accepted local release<br/>sharded Parquet + release.json"]
    release --> export["3. Export shared 11-column schema"]
    export --> hub["Hugging Face Parquet"]
    release -->|"First 500,000 train documents"| fit["4. Fit merge dictionary"]
    fit --> dictionary["Saved merge dictionary"]
    release -->|"Every accepted document"| encode["5. Encode documents"]
    dictionary --> encode
    encode --> packed["Packed token stream<br/>tokens.u16 + offsets.i64 + split/presentation"]
```

All four CLI stages live under `python -m pondera.data` (`prepare`, `curate`, `encode`, `probe-puzzles`) plus `tools/export_hf.py`, controlled by [configs/data.toml](../configs/data.toml). Paths are command arguments rather than config fields.

### 1.1 Prepare roots (`prepare`)

The corpus combines the November 2025 Lichess Elite PGN archive with an ordered prefix of a pinned Lichess Puzzles revision. [Elite archive](https://database.nikonoel.fr/lichess_elite_2025-11.zip) · [Pinned puzzles revision](https://huggingface.co/datasets/Lichess/chess-puzzles/commit/461725966ea46898ec6481372a6326de3281bfbd)

- **Elite games.** Replay legal standard-start PGN mainlines, counting the starting position in the repetition history. Omit a game's final position when it has no legal move, and omit any per-game position key whose last occurrence reaches fivefold repetition. Verify each downloaded archive against its configured SHA-256 digest before caching. Record archive URL, PGN member, zero-based game index, and ply so provenance recovers the exact game context.
- **Lichess Puzzles.** Read the configured prefix (`prefix_fraction = 0.80`) of raw rows in sorted Parquet filename order and stored row order before filtering or deduplication. Apply `Moves[0]` to the source FEN to reach the puzzle root, keep its FEN clocks, omit checkmate or stalemate roots, and assign `repetition = 1` with `root_after_moves = 1` and `repetition_is_assumed = true`.

Combined candidates are deduplicated by the first four canonical FEN fields (piece placement, side to move, castling rights, and en passant square only when a legal en passant capture exists). Duplicates keep the record with the highest repetition count, breaking ties by first occurrence with Elite processed before puzzles.

After deduplication, `validation_count` (2,000) roots are assigned to `val` by seeded rank on the canonical position key and the rest to `train`. The combined pool is deterministically shuffled under `seed` and written atomically as `roots.parquet` with `pool.manifest.json` (recording `pool_id` and per-source split counts). Each root is identified by `fen|repetition`.

### 1.2 Curate sharded traces (`curate`)

Curation reads active shard ranges from the immutable root pool using an external instrumented Stockfish 17.1 binary exposing the `TraceLog` UCI option. [Stockfish producer procedure](../.agents/skills/stockfish-trace/SKILL.md)

Each worker runs one single-threaded engine process (`Threads = 1`, configured `Hash` and optional Syzygy tablebases) and sends `ucinewgame` before every root so transposition tables, histories, and NNUE state never leak across roots. From `(seed, root_id)` alone, the pipeline deterministically draws the root's search `(width, depth)` pair, `presentation`, and synthesis parameters, making output invariant to worker count and shard-range partitioning.

Resilience and publication follow a strict ledger contract ([progress.py](../src/pondera/data/progress.py), [pipeline.py](../src/pondera/data/pipeline.py)):

- Completed individual roots stay checkpointed under `.roots/` until their shard is registered.
- Per-root search timeouts (`timeout_seconds`) are recorded as permanent drops and never retried. A sidecar above the decode budget (1 GiB) is recorded the same way, since parsing it would exceed a worker's memory. Other collection failures receive up to three attempts across runs before failing the run loudly.
- Complete shards publish atomically (`shard-XXXXXX/data.parquet` + `manifest.json`) and register in `.curation.sqlite`, which hashes the pool identity, shard size, teacher settings, and full synthesis recipe so incompatible resumes fail immediately.
- Disjoint half-open shard intervals (`start_shard` to `end_shard`) can target the same release directory concurrently. Once every root has either a published row or a recorded drop, `release.json` is written atomically.
- Independent validation (`validate_release`) replays every stored `trace_atom_ids` sequence from `fen` and `repetition` alone, verifies the final move, value/mate suffix, and per-row `synthesis` metadata invariants against the replayed steps, and writes `validation.json`.

### 1.3 Export to Hugging Face Parquet (`tools/export_hf.py`)

`tools/export_hf.py` projects an accepted local release into ordered `data/train-*.parquet` and `data/validation-*.parquet` files under the shared eleven-column `HF_SCHEMA`, rolling over parts at a 256 MiB compressed limit (a single oversized row is allowed to exceed the cap). Publication is atomic and restarts cleanly after interruption. [Schema definitions](../src/pondera/data/dataset.py)

| Arrow type | Columns |
| --- | --- |
| String | `fen`, `turn`, `trace_text`, `final_move`, `synthesis`, `source` |
| Int16 | `repetition`, `teacher_depth`, `teacher_width`, `mate_distance` |
| Float32 | `final_value` |

Local shards also store four machine-only columns (`root_id`, `split`, `trace_atom_ids`, `trace_atom_count`) omitted from the Hugging Face projection. `DATA_FORMAT_VERSION` is 14, `TRACE_GRAMMAR_VERSION` is 3, and `PACKED_FORMAT_VERSION` is 4.

### 1.4 Fit the merge dictionary and encode (`encode`)

`python -m pondera.data encode` fits one composite-token merge dictionary on the first `max_roots` (500,000) training documents in release order using each document's stored presentation (including `zero`, `full`, and `random` rows and documents longer than the training cap). `vocab_size` (8,192) counts both the fixed base vocabulary and learned composites of length 2 to 8 base atoms.

Fitting and encoding share identical merge boundaries ([trace_encoding.py](../src/pondera/data/trace_encoding.py)): `BACK`, `RESET`, `BOARD`, `FINAL`, `REFUTED`, `DEPTH`, and `END` remain standalone, as does the root decision atom immediately following `FINAL`. Each remaining trace segment is encoded with minimum token count under the fitted dictionary.

Encoding prepends the unmerged canonical root-perspective board atoms derived from `(fen, repetition)` via `encode_root_board` to each encoded trace, appends results to memory-mapped arrays in release order, saves a durable prefix checkpoint every 64 shards under `.packed.encoding/`, and publishes `packed/` atomically:

| File | Content |
| --- | --- |
| `tokens.u16` | Concatenated model token IDs (`uint16`) |
| `offsets.i64` | Document start/end offsets (`int64`, length `N + 1`) |
| `split.u8` | Split code per document (`0 = train`, `1 = val`) |
| `presentation.u8` | Presentation code per document (`0 = zero`, `1 = full`, `2 = random`), read from `synthesis` |
| `packing.json` | Source `dataset_id`, `grammar_version`, `tokenizer_version`, merge boundaries, ordered merge entries, and `max_document_tokens` |

Document `i` is `tokens[offsets[i]:offsets[i + 1]]`. During training, [packing.py](../src/pondera/data/packing.py) filters training documents by `max_document_tokens` (65,536), takes a seeded document prefix, and greedily packs whole documents without padding or truncation.

---

## Chapter 2: Micro anatomy — how a single trace is produced

Every curated row starts from one root position `(fen, repetition)` and ends as three synchronized views: unmerged base atoms (`trace_atom_ids`), human-readable text (`trace_text`), and realized structural metadata (`synthesis`).

```mermaid
flowchart LR
    root["Root position<br/>(fen, repetition)"] --> sf["Stockfish 17.1<br/>width × depth search"]
    sf --> sidecar["JSONL sidecar<br/>rounds, attempts, candidates, frontiers"]
    sidecar --> tree["Per-round search trees<br/>exact subtrees + refuted leaves"]
    tree --> trav["1. Traversal<br/>rounds, focus, DEPTH"]
    trav --> reord["2. Reorder<br/>shuffle exact siblings"]
    reord --> prune["3. Refuted<br/>sample keep rate"]
    prune --> board["4. Board<br/>inject BOARD snapshots"]
    board --> pres["5. Presentation & FINAL<br/>zero / full / random + label suffix"]
    pres --> row["Row output<br/>trace_atom_ids + trace_text + synthesis"]
```

### 2.1 Root framing, base atoms, and trace grammar (v3)

**Perspective framing.** Every document is encoded in the root player's canonical frame: a Black-to-move position and its exact White-to-move mirror produce token-for-token identical board observations (root prefix and interior `BOARD` snapshots) and corresponding move coordinates. The full documents are not identical, because search width/depth, presentation, and synthesis draws are seeded by the absolute root id. When Black is to move at the root, the root board prefix (`encode_root_board`), every interior `BOARD` snapshot (`mirror_board_tokens`), and every move coordinate (`reflect_uci`) are rank-mirrored with piece colors, castling rights (`KQ <-> kq`), en passant squares, and side-to-move (`w <-> b`) swapped, and board atoms are kept in canonical `a1..h8` and `K Q k q` order. Thus the model always plays "up the board" as the uppercase mover (`meta:side:w` at the root and even plies, `meta:side:b` at odd plies). `trace_text` and `final_move` always use absolute SAN and absolute UCI.

**Board prefix.** Every training document begins with the root position encoded by `encode_root_board(fen, repetition)` ([vocabulary.py](../src/pondera/chess/vocabulary.py), [codec.py](../src/pondera/chess/codec.py)): up to 32 occupied `(square, piece)` atoms in canonical `a1..h8` order plus 8 metadata atoms (`side`, four castling rights in `K Q k q` order, en passant square, halfmove clock capped at 100, and repetition count capped at 5). `trace_atom_ids` stores the trace starting immediately after this root board prefix.

**Trace operations and grammar v3.** A single rule-checked state machine (`_TraceState` behind `TraceWriter` and `replay` in [trace.py](../src/pondera/data/trace.py)) defines valid token sequences:

| Atom / family | Role in the thought tree |
| --- | --- |
| `DEPTH` | Optional marker at the root that opens a new search round and resets the root's per-round sibling records. Grammar v3 also allows thought to begin directly with a legal root `MOVE` (an implicit first round). |
| `MOVE` | Push a legal board move from the current node into its child. |
| `VALUE` (20 bins) / `MATE_WIN` / `MATE_LOSS` | Conclude the current node with an exact evaluation from the root player's perspective. Value bins quantize `(W − L) / 1000` in `[-1, 1]`; mate tokens record UCI move distance (`win` rounds plies up before halving, `loss` truncates toward zero). Writing a root evaluation closes the current round. |
| `REFUTED` | Immediately conclude a freshly entered non-root child without expanding it, asserting it failed to beat at least one other already-evaluated exact sibling at the same parent. |
| `BACK` / `RESET` | Navigate one ply up to the parent (`BACK`, illegal at root) or directly back to the root from any depth (`RESET`). |
| `BOARD` + board atoms | Emit the exact encoded board observation of the current interior node. |
| `FINAL` + decision + value [+ mate] + PV moves + `END` | End reasoning from any depth, commit to the root decision (a legal root move or `<claim_draw>`), emit its scalar value bin (plus an extreme-bin mate distance when forced mate), optional continuation PV moves, and `END`. |

**Rule tracking during traversal.** [PathTracker](../src/pondera/chess/tracker.py) runs Pondera's Rust chess engine (`pondera.chess._rules.Board`) along the active path from `root_fen`. On every `push`, it computes the canonical FIDE `position_key()` and increments its path occurrence count; `back` decrements it and `reset` restores the root. Interior `BOARD` observations encode the live position, halfmove clock, and `repetition` count (adding `root_repetition - 1` whenever the path returns to the root position). Search-terminal verdicts (`search_terminal`) follow Stockfish's own single-FEN search rule: checkmate yields `mate:0` for the mover, stalemate yields `value:0.0`, and below the root any path-internal repetition (second occurrence of a non-root position, third occurrence of the root) or `halfmove_clock >= 100` yields `value:0.0`.

### 2.2 What Stockfish executes and what the sidecar captures

For each root, the pipeline draws one `(width, depth)` pair from `[search].joint`:

| Width | Depth | Probability | Role in the mixture |
| --- | --- | --- | --- |
| `full` (all legal root moves) | 8 | 0.30 | Broad shallow coverage of every legal option |
| 8 | 10 | 0.25 | Wide tactical comparison |
| 3 | 16 | 0.25 | Focused multi-candidate calculation |
| 1 | 24 | 0.20 | Deep single-PV tactical calculation |

The engine caps MultiPV at the root's legal move count (`effective_width = min(width, legal_moves)`), receives `position fen {fen}` and `go depth {depth}`, and streams a JSONL sidecar containing:

1. **`round_start` / `round_end` (`round = 1..D`)**: one iterative-deepening iteration per depth. `round_end` records the accepted `attempt` count and the ordered `rank` list of the top `effective_width` moves with their `raw` score, `cp`, `wdl`, and `pv`. When Syzygy tablebases are active, `rank` follows Stockfish's tablebase-rank ordering rather than raw-score sorting, so `rank[0]` is always the authoritative round champion.
2. **`attempt`**: aspiration-window searches within a round. For `width > 1`, each MultiPV `line` (`0 .. effective_width - 1`) runs one or more attempts until its final attempt returns `bound = "exact"`. Synthesis reads only the accepted exact attempt(s) of each round and discards failed aspiration retries.
3. **`candidate`**: every searched move along the principal tree, tagged with its `path`, search `depth`, `window = {alpha, beta}`, `raw`/`cp`/`wdl`, `bound` (`exact`, `lower`, `upper`), and one of four call roles:
   - `first` and `promote`: full-window calls. When `bound == "exact"`, the call establishes a child's exact value and opens its recursive child subtree in the sidecar. At `ply == 1` these calls also record the line's `pv`.
   - `probe` and `rescore`: null-window (`beta - alpha == 1`) calls. When `bound == "lower"` (child failed high, meaning the parent's move failed low against the best sibling found so far), the candidate becomes a leaf `REFUTED` without expanding a subtree.
4. **`frontier`**: emitted whenever a `first` or `promote` call reaches search `depth <= 0` (entering quiescence), duplicating the candidate's exact evaluation so synthesis verifies leaf consistency.

From the accepted attempt(s) of any round `r`, synthesis builds a clean per-parent tree (`_CandidateGroups`): each parent node maps to an ordered list of exact subtrees and null-window refuted leaves. For MultiPV rounds (`width > 1`), each root move is narrated once from the accepted line pass that produced its last exact call, and root refutations come from the final line's accepted pass after all exact root candidates.

### 2.3 Operating on the search tree — the four synthesis axes and presentation

Faithfully narrating every Stockfish round `1..D` in Stockfish's exact move order teaches only one rigid iterative-deepening habit. To give downstream reinforcement learning broad trajectory support while keeping every evaluation and refutation mathematically grounded in Stockfish's real search tree, `_Synthesis` applies four independent, deterministically seeded operations (`seed:root_id:{style,layout,order,prune,board,random}`) before cutting the presentation.

#### Axis 1 — Traversal (`[synthesis.traversal]`)

`modes` selects one of seven concrete traversal modes (no hidden coin flips in code):

| Mode | Default weight | Rounds narrated | `DEPTH` markers | Root candidates | Root `REFUTED` |
| --- | --- | --- | --- | --- | --- |
| `full_id` | 0.25 | All rounds `1..D` | Yes | Full width | Allowed (subject to pruning) |
| `sparse_id` | 0.25 | Random subset of `1..D-1` plus `D` | Yes | Full width | Allowed (subject to pruning) |
| `deepest_full` | 0.125 | Deepest round `D` only | No | Full width | Allowed (subject to pruning) |
| `deepest_narrow` | 0.125 | Deepest round `D` only | No | `narrow_candidates` (`2..4`), always includes `rank[0]`, always shuffled | Omitted |
| `focused_rounds` | 0.125 | `focused_rounds` (`2..3`) increasing rounds ending at `D` | Yes | `focused_candidates` (`2..3`) across selected rounds | Omitted |
| `focused_interleaved` | 0.0625 | `focused_rounds` (`2..3`) increasing rounds ending at `D` | No | Same focused set, interleaved by depth (`A@r1 B@r1 A@D B@D`) | Omitted |
| `focused_per_move` | 0.0625 | `focused_rounds` (`2..3`) increasing rounds ending at `D` | No | Same focused set, deepened per move (`A@r1 A@D B@r1 B@D`) | Omitted |

Four invariants keep every traversal mode honest and free of degenerate shortcuts:

- **No top-1 narrowing.** `deepest_narrow` only narrows when the deepest round has strictly more than `narrow_candidates[0]` (at least 3) exact root candidates, always selects at least 2 distinct candidates including `rank[0]`, and always shuffles their order. When a root has too few exact candidates, it falls back cleanly to `deepest_full` and records `"requested": "deepest_narrow"`.
- **No hindsight-only focus.** All three `focused_*` modes construct their candidate set by seeding with the **earliest selected round's** `rank[0]` first, then filling from the deepest round's `rank` up to `focused_candidates`. When Stockfish changes its mind between shallow and deep rounds, the trace shows the shallow favorite reconsidered in the deep pass whenever that move has a deeper exact evaluation; if the deep pass recorded only a bound for it, it is omitted rather than narrated as exact, and the trace's final value still reflects the deep champion. In `focused_rounds`, an intermediate round emits its root summary evaluation only if that round's `rank[0]` was actually narrated. When `depth == 1`, `focused_*` falls back to `deepest_full`.
- **Truthful root refutations.** MultiPV root refutations are only guaranteed worse than the full set of `W` establishing lines. Narrowed (`deepest_narrow`) and focused (`focused_*`) passes therefore omit root `REFUTED` leaves completely while still preserving internal-node refutations inside each narrated subtree.
- **Sparse round bounds.** `sparse_extra_rounds = [1, 3]` draws the number of earlier rounds from `1..D-1` (capped at `D - 2` when `D >= 4` so at least one round is skipped; `D == 2` narrates `[2]`, `D == 3` narrates one earlier round plus `3`).

#### Axis 2 — Sibling reordering (`[synthesis.reorder]`)

At every parent node (root or internal) with at least two `exact` children, `probability` (default `0.40`) is the chance of shuffling a fresh copy of those exact children (`deepest_narrow` always shuffles its narrowed root subset). Whenever a parent's exact children are reordered, all `exact` children are emitted before any kept `REFUTED` children so every refutation still follows the exact sibling that established its bound.

#### Axis 3 — Refutation pruning (`[synthesis.refuted]`)

Each root first draws a per-sample retention rate:

- with probability `drop_all` (`0.30`), retention rate is `0.0` (clean positive-only calculation with zero `REFUTED` leaves);
- with probability `keep_all` (`0.30`), retention rate is `1.0` (all eligible `REFUTED` leaves kept);
- with the remaining probability (`0.40`), retention rate is drawn uniformly from `partial_keep_range` (`[0.20, 0.80]`).

Every eligible `REFUTED` leaf is then kept independently with that root's retention rate.

#### Axis 4 — Board observations (`[synthesis.board]`)

With probability `omit_all` (`0.0` by default), all interior `BOARD` observations are suppressed for the root. Otherwise, each move descending along an exact spine emits `BOARD` with probability `descent_hazard` (`0.15`), and each depth-0 exact leaf that did not already emit a `BOARD` on entry emits one with probability `frontier_p` (`0.50`). Checking entry state prevents duplicate consecutive `BOARD` tokens on the same node.

#### Presentation truncation and `FINAL` suffix (`[synthesis]`)

After synthesizing the full thought and appending the `FINAL` suffix, `_present()` produces the assigned presentation from `presentations = { zero = 0.10, full = 0.50, random = 0.40 }`:

- **`zero`**: drops the thought completely and writes only `FINAL ... END`.
- **`full`**: keeps the entire synthesized thought ending with the deepest round's root evaluation, followed by `FINAL ... END`.
- **`random`**: collects all interior operation boundaries strictly after the first root `MOVE` and strictly before `FINAL`, then draws an index uniformly inside `random_cut_range` (`[0.05, 0.95]`) of that boundary list. Sampling by operation index rather than raw atom offset avoids biasing cuts toward 35-atom `BOARD` blocks and guarantees every `random` row contains at least one root move.

The `FINAL` suffix always reflects the deepest completed round's `rank[0]`. When `claim_draw = true`, the root is draw-claimable (`repetition >= 3` or `halfmove_clock >= 100`), and `rank[0]["raw"] <= 1` (covering Stockfish's `{-1, 0, +1}` anti-cycling draw jitter), `FINAL` emits `<claim_draw>` with no PV; otherwise it emits `rank[0]["move"]`, the root WDL value bin (plus a signed mate token when the engine score is a mate score), the continuation PV moves `pv[1:]`, and `END`.

### 2.4 Per-row `synthesis` metadata column

The `synthesis` column in both local shards and Hugging Face Parquet stores a JSON object absorbing `presentation` and recording the realized four-axis summary of the **visible prefix actually stored in that row**.

For `zero` rows:

```json
{"presentation": "zero"}
```

For `full` and `random` rows (example from a real curated trace):

```json
{
  "presentation": "full",
  "traversal": {
    "mode": "focused_interleaved",
    "rounds": [9, 16],
    "depth_markers": false,
    "root_candidates": 3
  },
  "reorder": {
    "reordered_nodes": 34,
    "eligible_nodes": 91
  },
  "refuted": {
    "keep_rate": 0.3849,
    "kept": 325,
    "dropped": 402
  },
  "board": {
    "omitted": false,
    "count": 116
  }
}
```

- `traversal.mode`: realized traversal mode; when a fallback occurs (`deepest_narrow` or `focused_*` falling back to `deepest_full`), `traversal.requested` records the originally sampled mode.
- `traversal.rounds`: sorted teacher round numbers whose start appears before the row's cut.
- `traversal.depth_markers`: whether `DEPTH` tokens appear in the row's thought prefix.
- `traversal.root_candidates`: count of distinct root moves whose exact evaluation completes within the row's thought prefix.
- `reorder.eligible_nodes` / `reorder.reordered_nodes`: count of visited multi-exact parent nodes within the row's prefix and how many actually changed sibling order.
- `refuted.keep_rate` / `kept` / `dropped`: sampled retention rate (rounded to 4 decimals) and kept/dropped counts within the row's prefix.
- `board.omitted` / `count`: whether `omit_all` triggered and exact number of `BOARD` observations in the row's prefix.

`validate_release` cross-checks `board.count`, `refuted.kept`, `traversal.root_candidates`, and `traversal.depth_markers` directly against the independently replayed tokens for every `full` and `random` row.

### 2.5 Reference of all `configs/data.toml` knobs

| Section & key | Default | Meaning |
| --- | --- | --- |
| `seed` | `640` | Global seed driving validation split, pool shuffle, search sampling, presentation sampling, and all per-root synthesis RNG streams |
| `max_document_tokens` | `65536` | Training selection length cap recorded in `packing.json` (documents above this length remain stored in `packed/` and are filtered at train time) |
| `[roots].validation_count` | `2000` | Number of deduplicated roots reserved for `val` |
| `[roots].workers` | `4` | Worker count for PGN/puzzle preprocessing |
| `[sources.elite].*` | pinned URL + SHA-256 | Lichess Elite archive URL, checksum, and optional `limit_games` |
| `[sources.puzzles].*` | pinned revision, `0.80` | Lichess Puzzles HF repo, commit SHA, raw row `prefix_fraction`, and read `batch_size` |
| `[search].hash_mb` | `256` | Stockfish transposition table size per worker (MiB) |
| `[search].timeout_seconds` | `1800` | Per-root search deadline; exceeded roots are permanently dropped |
| `[search].syzygy_path`, `syzygy_probe_limit` | `"syzygy"`, `7` | Relative directory of Syzygy WDL/DTZ tables and max piece probe limit (`1..7`; set path empty to disable) |
| `[search].joint` | 4-entry table | Joint `(width, depth)` distribution for Stockfish searches |
| `[synthesis].claim_draw` | `true` | Emit `<claim_draw>` at `FINAL` when claimable and engine score `<= 1` |
| `[synthesis].presentations` | `0.10 / 0.50 / 0.40` | Independent per-root draw over `zero`, `full`, and `random` |
| `[synthesis].random_cut_range` | `[0.05, 0.95]` | Fractional index interval over eligible interior operation boundaries for `random` cuts |
| `[synthesis.traversal].modes` | 7-mode table | Probability distribution over traversal modes |
| `[synthesis.traversal].sparse_extra_rounds` | `[1, 3]` | Range of earlier rounds added before `D` in `sparse_id` |
| `[synthesis.traversal].narrow_candidates` | `[2, 4]` | Candidate count range for `deepest_narrow` (lower bound `>= 2`) |
| `[synthesis.traversal].focused_candidates` | `[2, 3]` | Focus-set size range for `focused_*` modes (lower bound `>= 2`) |
| `[synthesis.traversal].focused_rounds` | `[2, 3]` | Total selected round count range for `focused_*` modes (lower bound `>= 2`) |
| `[synthesis.reorder].probability` | `0.40` | Per-parent probability of shuffling `>= 2` exact siblings |
| `[synthesis.refuted].drop_all`, `keep_all`, `partial_keep_range` | `0.30`, `0.30`, `[0.20, 0.80]` | Per-root `REFUTED` retention-rate mixture |
| `[synthesis.board].omit_all`, `descent_hazard`, `frontier_p` | `0.0`, `0.15`, `0.50` | Root-level `BOARD` omission, per-move spine hazard, and depth-0 leaf observation probability |
| `[release].shard_size`, `workers`, `start_shard`, `end_shard` | `1024`, `55`, `0`, unset | Rows per shard, curation worker count, and optional half-open shard range |
| `[merge].*` | `vocab_size = 8192`, `max_roots = 500000`, etc. | Merge dictionary fitting sample, vocabulary cap, frequency/length thresholds, and worker/batch settings |
