# Leaderboard

Paired-opening matches against Stockfish 17.1 and head-to-head comparisons across reasoning budgets. Pondera uses legal-masked root decision selection with no external tree search or pondering. Elo differences are relative to the specified opponent configuration; undefined confidence intervals are preserved as reported.

| date | checkpoint | opponent | games | W-D-L | score | elo_diff | 95% CI | notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-24 | kaupane/Pondera-Base (zero) | sf-d1 | 100 | 9-56-35 | 0.370 | -92.46 | ±52.36 | 0 reasoning tokens, greedy, legal-masked |
| 2026-12-24 | kaupane/Pondera-Base (zero) | sf-d4 | 100 | 0-45-55 | 0.225 | -214.85 | ±48.93 | 0 reasoning tokens, greedy, legal-masked |
| 2026-12-24 | kaupane/Pondera-Base (zero) | sf-d8 | 100 | 0-6-94 | 0.030 | -603.86 | ±173.30 | 0 reasoning tokens, greedy, legal-masked |
| 2026-12-24 | kaupane/Pondera-Base (zero) | sf-elo1320 | 100 | 55-28-17 | 0.690 | +138.99 | ±57.66 | Stockfish 17.1 UCI_LimitStrength=1320 (st=0.15s) |
| 2026-12-24 | kaupane/Pondera-Base (zero) | sf-elo1500 | 100 | 41-19-40 | 0.505 | +3.47 | ±63.48 | Stockfish 17.1 UCI_LimitStrength=1500 (st=0.15s) |
| 2026-12-24 | kaupane/Pondera-Base (zero) | sf-elo1700 | 100 | 28-15-57 | 0.355 | -103.73 | ±65.87 | Stockfish 17.1 UCI_LimitStrength=1700 (st=0.15s) |
| 2026-12-24 | kaupane/Pondera-Base (think 256) | sf-elo1700 | 32 | 14-2-16 | 0.469 | -21.74 | ±138.20 | 256 reasoning tokens, greedy, legal-masked |
| 2026-12-24 | kaupane/Pondera-Base (think 512) | kaupane/Pondera-Base (zero) | 32 | 15-13-4 | 0.672 | +124.50 | ±99.19 | Head-to-head thinking gain (12 complete pairs: 10-10-4, +88.7) |
| 2026-09-15 22:58 | kaupane/ChessFormer-SL | sf-d1 | 32 | 4-7-21 | 0.234 | -205.64 | ±113.77 | Historical SL baseline |
| 2026-09-15 22:59 | kaupane/ChessFormer-SL | sf-d4 | 32 | 0-6-26 | 0.094 | -394.11 | ±140.93 | Historical SL baseline |
| 2026-09-15 23:00 | kaupane/ChessFormer-SL | sf-d8 | 32 | 0-1-31 | 0.016 | -719.74 | ±nan | Historical SL baseline |
| 2026-09-18 22:44 | policy-ce-15m-2epochs | sf-d1 | 32 | 0-5-27 | 0.078 | -428.75 | ±170.86 | 15M positions, two epochs |
| 2026-09-18 22:45 | policy-ce-15m-2epochs | sf-d4 | 32 | 0-1-31 | 0.016 | -719.74 | ±nan | 15M positions, two epochs |
| 2026-09-18 22:45 | policy-ce-15m-2epochs | sf-d8 | 32 | 0-1-31 | 0.016 | -719.74 | ±nan | 15M positions, two epochs |
| 2026-09-18 22:45 | policy-ce-15m-step-20000 | sf-d4 | 32 | 0-1-31 | 0.016 | -719.74 | ±nan | 15M positions, step 20000 |
| 2026-09-18 22:49 | kaupane/ChessFormer-SL | sf-d1 | 32 | 4-7-21 | 0.234 | -205.64 | ±113.77 | Baseline reproduction |
| 2026-09-18 22:50 | kaupane/ChessFormer-SL | sf-d4 | 32 | 0-6-26 | 0.094 | -394.11 | ±140.93 | Baseline reproduction |
