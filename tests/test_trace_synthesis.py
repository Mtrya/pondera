import json
import unittest
from dataclasses import replace
from pathlib import Path

from trace_fixtures import engine_order_sidecar_lines

from pondera.chess import _rules as rules
from pondera.chess.codec import mate_token, value_bin
from pondera.chess.tracker import PathTracker
from pondera.chess.vocabulary import (
    BOARD,
    DEPTH,
    END,
    FINAL,
    MATE_LOSS,
    MATE_WIN,
    REFUTED,
    VALUE,
)
from pondera.data.config import (
    FAITHFUL_MODES,
    TRAVERSAL_MODES,
    BoardConfig,
    RefutedConfig,
    ReorderConfig,
    TraversalConfig,
    load_config,
)
from pondera.data.trace import (
    DRAW_CLAIM_BOUND,
    PRESENTATIONS,
    SynthesisError,
    decode_sidecar,
    load_sidecar,
    mate_distance_moves,
    parse_sidecar,
    replay,
    synthesize_root,
)

FIXTURES = Path(__file__).parent / "fixtures" / "trace_v2"
CASES = {
    "start_d4": 4,
    "middlegame_black_d4": 4,
    "mate_in_1_d4": 4,
    "claim_draw_d4": 4,
    "capture_d4": 4,
    "rule_draw_d4": 4,
    "stalemate_d4": 4,
}
W3_CASES = {
    "middlegame_black_w3": 4,
    "mate_in_1_w3": 4,
    "two_moves_w3": 4,
}


def load_case(name, teacher_width=1):
    directory = FIXTURES / name
    sidecar = load_sidecar(directory / "sidecar.jsonl", teacher_width=teacher_width)
    root = json.loads((directory / "root.json").read_text(encoding="utf-8"))
    return sidecar, root


def faithful_config():
    config = load_config()
    return replace(
        config,
        synthesis=replace(
            config.synthesis,
            traversal=TraversalConfig(modes=FAITHFUL_MODES),
            reorder=ReorderConfig(probability=0.0),
            refuted=RefutedConfig(drop_all=0.0, keep_all=1.0),
        ),
    )


def mode_config(
    mode,
    *,
    reorder_p=None,
    refuted=None,
    board=None,
):
    config = load_config()
    modes = tuple(
        (name, 1.0 if name == mode else 0.0) for name in sorted(TRAVERSAL_MODES)
    )
    synthesis = replace(
        config.synthesis,
        traversal=replace(config.synthesis.traversal, modes=modes),
    )
    if reorder_p is not None:
        synthesis = replace(synthesis, reorder=ReorderConfig(probability=reorder_p))
    if refuted is not None:
        synthesis = replace(synthesis, refuted=refuted)
    if board is not None:
        synthesis = replace(synthesis, board=board)
    return replace(config, synthesis=synthesis)


def synthesize_case(name, seed=640, teacher_width=1, config=None):
    sidecar, root = load_case(name, teacher_width)
    config = faithful_config() if config is None else config
    return sidecar, root, synthesize_root(sidecar, root, config, seed=seed)


def accepted_events(sidecar):
    attempts = {(event["round"], event["attempt"]) for event in sidecar.round_ends}
    return {
        (event["round"], event["attempt"], tuple(event["path"])): event
        for event in sidecar.candidates
        if (event["round"], event["attempt"]) in attempts
    }


def round_of(steps, index):
    round_number = 0
    for step in steps[: index + 1]:
        if step.operation == "depth":
            round_number += 1
    return round_number


class MateConversionTests(unittest.TestCase):
    """Frozen format_score values, derived by hand from the UCI rule."""

    def test_win_rounds_up_and_loss_truncates_toward_zero(self):
        cases = {
            32000: 0,
            31999: 1,
            31998: 1,
            31997: 2,
            31996: 2,
            -32000: 0,
            -31999: 0,
            -31998: -1,
            -31997: -1,
            -31996: -2,
        }
        for raw, moves in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(mate_distance_moves(raw, 32000, 246), moves)


class SynthesisTests(unittest.TestCase):
    def test_assigned_presentation_preserves_the_row(self):
        config = load_config()
        sidecar, root, reference = synthesize_case(
            "middlegame_black_w3", teacher_width=3, config=config
        )
        for presentation in PRESENTATIONS:
            assigned = synthesize_root(
                sidecar, {**root, "presentation": presentation}, config
            )
            self.assertEqual(set(assigned.rows), {presentation})
            self.assertEqual(assigned.rows[presentation], reference.rows[presentation])

    def test_human_suffix_preserves_san_mate_and_draw_claim(self):
        # Frozen HF transcription examples: absolute SAN, binned values and mate moves.
        for case, width, expected in (
            ("mate_in_1_w3", 3, "FINAL Re8# value:+1.000 win:1 END"),
            ("claim_draw_d4", 1, "FINAL CLAIM_DRAW value:-0.003 END"),
            ("middlegame_black_d4", 1, "FINAL Nxe4 value:-1.000 dxe4 a6 a3 END"),
        ):
            with self.subTest(case=case):
                _, _, synthesized = synthesize_case(case, teacher_width=width)
                self.assertEqual(
                    synthesized.rows["zero"].trace_text.splitlines()[1:], [expected]
                )

    def test_decoded_producer_records_match_checked_records(self):
        for name in (*CASES, *W3_CASES):
            with self.subTest(case=name):
                path = FIXTURES / name / "sidecar.jsonl"
                width = 3 if name in W3_CASES else 1
                lines = path.read_text().splitlines()
                self.assertEqual(
                    decode_sidecar(lines), parse_sidecar(lines, teacher_width=width)
                )

    def test_incomplete_producer_output_surfaces(self):
        lines = (FIXTURES / "start_d4" / "sidecar.jsonl").read_text().splitlines()
        with self.assertRaises(SynthesisError):
            decode_sidecar(lines[:-1])

    def test_presentations_replay_and_share_the_suffix(self):
        for name in CASES:
            with self.subTest(case=name):
                sidecar, root, synthesized = synthesize_case(name)
                self.assertEqual(set(synthesized.rows), set(PRESENTATIONS))
                suffixes = set()
                for presentation, row in synthesized.rows.items():
                    program = replay(
                        row.tokens,
                        root["fen"],
                        root["repetition"],
                    )
                    self.assertEqual(tuple(program.tokens), row.tokens)
                    final = next(
                        step for step in program.steps if step.operation == "final"
                    )
                    suffixes.add(row.tokens[final.start :])
                    self.assertEqual(
                        row.final_move, synthesized.rows["full"].final_move
                    )
                self.assertEqual(len(suffixes), 1)
                full = synthesized.rows["full"]
                full_start = full.tokens.index(FINAL)
                self.assertEqual(
                    synthesized.rows["zero"].tokens, full.tokens[full_start:]
                )
                random = synthesized.rows["random"]
                random_start = random.tokens.index(FINAL)
                self.assertLessEqual(random_start, full_start)
                self.assertEqual(
                    random.tokens[:random_start], full.tokens[:random_start]
                )

    def test_every_refutation_maps_to_a_null_window_fail_low(self):
        for name in CASES:
            with self.subTest(case=name):
                sidecar, root, synthesized = synthesize_case(name)
                program = replay(
                    synthesized.rows["full"].tokens,
                    root["fen"],
                    root["repetition"],
                )
                events = accepted_events(sidecar)
                for index, step in enumerate(program.steps):
                    if step.operation != "refuted":
                        continue
                    round_number = round_of(program.steps, index)
                    key = (
                        round_number,
                        sidecar.round_ends[round_number - 1]["attempt"],
                        step.path,
                    )
                    event = events.get(key)
                    self.assertIsNotNone(event, key)
                    self.assertIn(event["call"], {"probe", "rescore"})
                    self.assertEqual(event["bound"], "lower")
                    window = event["window"]
                    self.assertEqual(window["beta"] - window["alpha"], 1)

    def test_exact_evals_map_to_sidecar_values(self):
        for name in CASES:
            with self.subTest(case=name):
                sidecar, root, synthesized = synthesize_case(name)
                program = replay(
                    synthesized.rows["full"].tokens,
                    root["fen"],
                    root["repetition"],
                )
                events = accepted_events(sidecar)
                previous_round = 0
                for index, step in enumerate(program.steps):
                    if step.operation == "depth":
                        previous_round += 1
                    if step.operation != "evaluate":
                        continue
                    token = int(program.tokens[step.start])
                    if not step.path:
                        top = sidecar.round_ends[previous_round - 1]["rank"][0]
                        if top.get("wdl") is None:
                            expected = mate_token(
                                abs(mate_distance_moves(top["raw"], 32000, 246)),
                                top["raw"] > 0,
                            )
                        else:
                            expected = VALUE + value_bin(
                                (top["wdl"][0] - top["wdl"][2]) / 1000
                            )
                        self.assertEqual(token, expected)
                        continue
                    key = (
                        previous_round,
                        sidecar.round_ends[previous_round - 1]["attempt"],
                        step.path,
                    )
                    event = events.get(key)
                    self.assertIsNotNone(event, key)
                    child = PathTracker(root["fen"], root["repetition"])
                    for move in step.path:
                        child.push(move)
                    terminal = child.search_terminal()
                    if terminal == "mate":
                        self.assertEqual(token, mate_token(0, len(step.path) % 2 == 1))
                        continue
                    if terminal == "draw":
                        self.assertEqual(token, VALUE + value_bin(0.0))
                        continue
                    self.assertEqual(event["bound"], "exact")
                    self.assertIn(event["call"], {"first", "promote"})
                    if event.get("wdl") is None:
                        expected = mate_token(
                            abs(
                                mate_distance_moves(
                                    event["raw"]
                                    if event["ply"] % 2 == 0
                                    else -event["raw"],
                                    32000,
                                    246,
                                )
                            ),
                            (event["raw"] if event["ply"] % 2 == 0 else -event["raw"])
                            > 0,
                        )
                    else:
                        scalar = (event["wdl"][0] - event["wdl"][2]) / 1000
                        if event["ply"] % 2:
                            scalar = -scalar
                        expected = VALUE + value_bin(scalar)
                    self.assertEqual(token, expected)

    def test_final_suffix_follows_the_deepest_accepted_round(self):
        # The fixture WDL scalars 0.096, -1, -0.002, 0.999, and 0 fall in these bins.
        expected_bins = {
            "start_d4": 13,
            "middlegame_black_d4": 0,
            "claim_draw_d4": 9,
            "capture_d4": 18,
            "rule_draw_d4": 10,
        }
        for name in CASES:
            with self.subTest(case=name):
                sidecar, root, synthesized = synthesize_case(name)
                full = synthesized.rows["full"]
                deepest = sidecar.round_ends[-1]["rank"][0]
                if full.final_move == "<claim_draw>":
                    self.assertLessEqual(deepest["raw"], DRAW_CLAIM_BOUND)
                else:
                    self.assertEqual(full.final_move, deepest["move"])
                final_start = full.tokens.index(FINAL)
                self.assertEqual(full.tokens[final_start], FINAL)
                self.assertEqual(full.tokens[-1], END)
                if deepest.get("wdl") is None:
                    self.assertEqual(
                        (full.tokens[full.tokens.index(FINAL) + 2] - VALUE),
                        19 if deepest["raw"] > 0 else 0,
                    )
                    self.assertEqual(
                        full.mate_distance,
                        mate_distance_moves(deepest["raw"], 32000, 246),
                    )
                else:
                    self.assertEqual(
                        (full.tokens[full.tokens.index(FINAL) + 2] - VALUE),
                        expected_bins[name],
                    )
                    self.assertIsNone(full.mate_distance)

    def test_even_ply_checkmate_evaluates_as_a_root_loss(self):
        sidecar, root = load_case("mate_in_2_loss_d2")
        config = faithful_config()
        synthesized = synthesize_root(sidecar, root, config, seed=640)
        full = synthesized.rows["full"]
        program = replay(
            full.tokens,
            root["fen"],
            root["repetition"],
        )
        terminal = next(
            step
            for step in program.steps
            if step.operation == "evaluate" and step.path == ("f4g5", "e4e5")
        )
        self.assertEqual(terminal.mate, 0)
        self.assertFalse(terminal.mate_win)
        self.assertEqual(full.tokens[terminal.start], MATE_LOSS)

    def test_round_end_evaluation_refreshes_the_visible_champion_value(self):
        sidecar, root, synthesized = synthesize_case("mate_in_1_d4")
        # Hand-derived from the fixture: all four rounds rank e1e8 at raw
        # 31999, mate in (32000 - 31999 + 1) / 2 = 1 move, while the terminal
        # child evaluation is mate in 0 moves. The round-end root evaluation,
        # not the inherited child token, is the visible value at the boundary.
        self.assertEqual(len(sidecar.round_ends), 4)
        self.assertEqual({end["rank"][0]["raw"] for end in sidecar.round_ends}, {31999})
        full = synthesized.rows["full"]
        program = replay(full.tokens, root["fen"], root["repetition"])
        root_evaluations = [
            full.tokens[step.start]
            for step in program.steps
            if step.operation == "evaluate" and not step.path
        ]
        self.assertEqual(root_evaluations, [MATE_WIN + 1] * 4)

    def test_claimable_root_with_a_nonpositive_value_claims_a_draw(self):
        sidecar, root, synthesized = synthesize_case("claim_draw_d4")
        self.assertEqual(root["repetition"], 3)
        self.assertEqual(sidecar.round_ends[-1]["rank"][0]["raw"], -18)
        full = synthesized.rows["full"]
        self.assertEqual(full.final_move, "<claim_draw>")
        final_start = full.tokens.index(FINAL)
        program = replay(full.tokens, root["fen"], root["repetition"])
        final = next(step for step in program.steps if step.operation == "final")
        self.assertEqual(final.uci, "<claim_draw>")
        self.assertEqual(
            [step.operation for step in program.steps if step.start >= final_start],
            ["final", "final_evaluate", "end"],
        )
        # WDL [2, 994, 4] gives -0.002, in bin 9 (-0.0065, -0.0005].
        self.assertEqual(full.tokens[final_start + 2], VALUE + 9)
        self.assertIsNone(full.mate_distance)

    def test_claim_gate_treats_the_draw_score_jitter_as_a_draw(self):
        sidecar, root, unmodified = synthesize_case("rule_draw_d4")
        self.assertEqual(sidecar.round_ends[-1]["rank"][0]["raw"], 1)
        # As recorded (repetition 1, halfmove 99) the root is not claimable.
        self.assertNotEqual(unmodified.rows["full"].final_move, "<claim_draw>")
        root["repetition"] = 3
        config = load_config()
        claimed = synthesize_root(sidecar, root, config, seed=640)
        full = claimed.rows["full"]
        self.assertEqual(full.final_move, "<claim_draw>")
        replay(full.tokens, root["fen"], root["repetition"])

    def test_wide_teacher_writes_one_exact_line_per_pv_line(self):
        for name in W3_CASES:
            with self.subTest(case=name):
                sidecar, root, synthesized = synthesize_case(name, teacher_width=3)
                full = synthesized.rows["full"]
                program = replay(
                    full.tokens,
                    root["fen"],
                    root["repetition"],
                )
                written = {}
                round_number = 0
                for step in program.steps:
                    if step.operation == "depth":
                        round_number += 1
                    if step.operation == "evaluate" and len(step.path) == 1:
                        written.setdefault(round_number, set()).add(step.path[0])
                for end in sidecar.round_ends:
                    self.assertTrue(
                        {entry["move"] for entry in end["rank"]}
                        <= written[end["round"]]
                    )
                deepest = sidecar.round_ends[-1]["rank"][0]
                self.assertEqual(full.final_move, deepest["move"])
                self.assertEqual(program.final_move, deepest["move"])

    def test_wide_teacher_width_is_capped_by_the_legal_root_moves(self):
        sidecar, root, synthesized = synthesize_case("two_moves_w3", teacher_width=3)
        board = rules.Board(root["fen"])
        self.assertFalse(board.is_checkmate() or board.is_stalemate())
        self.assertEqual(board.legal_move_count(), 2)
        self.assertEqual(sidecar.events[0]["schema"], 4)
        self.assertEqual(sidecar.session["options"]["multipv"], 3)
        self.assertEqual(sidecar.search_start["multi_pv"], 2)
        self.assertEqual(sidecar.width, 2)
        self.assertEqual(set(synthesized.rows), set(PRESENTATIONS))
        for row in synthesized.rows.values():
            replay(
                row.tokens,
                root["fen"],
                root["repetition"],
            )
        for end in sidecar.round_ends:
            self.assertEqual(len(end["rank"]), sidecar.width)

    def test_wide_round_evaluation_follows_engine_order(self):
        directory = FIXTURES / "middlegame_black_w3"
        lines = engine_order_sidecar_lines(
            (directory / "sidecar.jsonl").read_text(encoding="utf-8").splitlines(),
        )
        sidecar = parse_sidecar(lines, teacher_width=3)
        root = json.loads((directory / "root.json").read_text(encoding="utf-8"))
        config = faithful_config()
        synthesized = synthesize_root(sidecar, root, config, seed=640)
        top = sidecar.round_ends[0]["rank"]
        self.assertEqual([entry["move"] for entry in top[:2]], ["c5f2", "f6e4"])
        self.assertLess(top[0]["raw"], top[1]["raw"])
        full = synthesized.rows["full"]
        program = replay(full.tokens, root["fen"], root["repetition"])
        written = {
            step.path: full.tokens[step.start]
            for index, step in enumerate(program.steps)
            if step.operation == "evaluate"
            and len(step.path) <= 1
            and round_of(program.steps, index) == 1
        }
        # The first two ranked values are -1 (bin 0) and -0.9 (bin 3).
        self.assertEqual(written[("c5f2",)], VALUE)
        self.assertEqual(written[("f6e4",)], VALUE + 3)
        self.assertEqual(written[()], written[("c5f2",)])
        self.assertEqual(program.final_move, sidecar.round_ends[-1]["rank"][0]["move"])

    def test_wide_teacher_mate_suffix_matches_the_deepest_rank(self):
        sidecar, root, synthesized = synthesize_case("mate_in_1_w3", teacher_width=3)
        full = synthesized.rows["full"]
        deepest = sidecar.round_ends[-1]["rank"][0]
        self.assertEqual(
            full.mate_distance, mate_distance_moves(deepest["raw"], 32000, 246)
        )
        self.assertEqual(
            (full.tokens[full.tokens.index(FINAL) + 2] - VALUE),
            19 if deepest["raw"] > 0 else 0,
        )

    def test_schema_must_match_the_teacher_width(self):
        for name in W3_CASES:
            with self.subTest(case=name):
                with self.assertRaises(SynthesisError):
                    load_case(name)
        with self.assertRaises(SynthesisError):
            load_case("start_d4", teacher_width=3)
        sidecar, root, synthesized = synthesize_case("middlegame_black_d4")
        self.assertEqual(root["turn"], "black")
        full = synthesized.rows["full"]
        program = replay(full.tokens, root["fen"], root["repetition"])
        self.assertTrue(program.mirrored)
        # Replay returns absolute moves even though the stored tokens are
        # rank-reflected; every written move must be legal in the absolute frame.
        self.assertTrue(any(step.operation == "move" for step in program.steps))

    def test_seed_changes_only_presentation_and_board_choices(self):
        sidecar, root, first = synthesize_case("start_d4", seed=640)
        _, _, second = synthesize_case("start_d4", seed=641)
        left, right = first.rows["full"].tokens, second.rows["full"].tokens
        self.assertEqual(left[left.index(FINAL) :], right[right.index(FINAL) :])
        self.assertNotEqual(left, right)


class MalformedSidecarTests(unittest.TestCase):
    def read_lines(self, name):
        return (
            (FIXTURES / name / "sidecar.jsonl").read_text(encoding="utf-8").splitlines()
        )

    def renumber(self, lines):
        events = [json.loads(line) for line in lines]
        for index, event in enumerate(events, 1):
            event["seq"] = index
        return [json.dumps(event, separators=(",", ":")) for event in events]

    def test_rejects_wrong_schema_and_missing_wdl(self):
        lines = self.read_lines("start_d4")
        first = json.loads(lines[0])
        first["schema"] = 2
        with self.assertRaises(SynthesisError):
            parse_sidecar([json.dumps(first)] + lines[1:])
        events = [json.loads(line) for line in lines]
        for event in events:
            if event["type"] == "candidate" and "wdl" in event:
                del event["wdl"]
                break
        with self.assertRaises(SynthesisError):
            parse_sidecar([json.dumps(event) for event in events])

    def test_rejects_a_frontier_that_disagrees_with_its_call(self):
        lines = self.read_lines("start_d4")
        events = [json.loads(line) for line in lines]
        for event in events:
            if event["type"] == "frontier":
                event["raw"] += 1
                break
        with self.assertRaises(SynthesisError):
            parse_sidecar([json.dumps(event) for event in events])

    def test_rejects_a_root_fail_high_without_a_follow_up(self):
        lines = self.read_lines("mate_in_1_d4")
        events = [json.loads(line) for line in lines]
        # Round 1 probes e1e8 at a null window and then promotes it. Remove
        # the promote line and renumber the record.
        kept = []
        removed = False
        for event in events:
            if (
                not removed
                and event["type"] == "candidate"
                and event.get("call") == "promote"
                and event.get("move") == "e1e8"
                and event.get("round") == 1
            ):
                removed = True
                continue
            kept.append(event)
        self.assertTrue(removed)
        with self.assertRaises(SynthesisError):
            parse_sidecar(self.renumber([json.dumps(event) for event in kept]))

    def test_rejects_a_depth_zero_exact_child_without_a_frontier(self):
        lines = self.read_lines("start_d4")
        events = [json.loads(line) for line in lines]
        kept = [
            event
            for event in events
            if not (
                event["type"] == "frontier"
                and event.get("round") == 1
                and event.get("attempt") == 1
            )
        ]
        self.assertLess(len(kept), len(events))
        sidecar = parse_sidecar(self.renumber([json.dumps(event) for event in kept]))
        root = json.loads((FIXTURES / "start_d4" / "root.json").read_text())
        config = faithful_config()
        with self.assertRaises(SynthesisError):
            synthesize_root(sidecar, root, config, seed=640)


class DiversifiedSynthesisTests(unittest.TestCase):
    def test_all_modes_replay_and_match_sidecar_evidence_and_metadata(self):
        all_cases = [
            *((name, 1) for name in CASES),
            *((name, 3) for name in W3_CASES),
        ]
        for mode in TRAVERSAL_MODES:
            config = mode_config(
                mode,
                reorder_p=1.0,
                refuted=RefutedConfig(
                    drop_all=0.0, keep_all=0.0, partial_keep_range=(0.5, 0.5)
                ),
            )
            for name, width in all_cases:
                sidecar, root = load_case(name, teacher_width=width)
                exact_paths = {
                    tuple(event["path"])
                    for event in sidecar.candidates
                    if event["call"] in {"first", "promote"}
                    and event["bound"] == "exact"
                }
                refuted_paths = {
                    tuple(event["path"])
                    for event in sidecar.candidates
                    if event["call"] in {"probe", "rescore"}
                    and event["bound"] == "lower"
                    and event["window"]["beta"] - event["window"]["alpha"] == 1
                }
                for seed in (640, 641, 642):
                    with self.subTest(mode=mode, case=name, seed=seed):
                        synthesized = synthesize_root(sidecar, root, config, seed=seed)
                        full = synthesized.rows["full"]
                        full_prog = replay(full.tokens, root["fen"], root["repetition"])
                        rand = synthesized.rows["random"]
                        rand_prog = replay(rand.tokens, root["fen"], root["repetition"])
                        zero = synthesized.rows["zero"]
                        replay(zero.tokens, root["fen"], root["repetition"])
                        self.assertEqual(zero.synthesis, {"presentation": "zero"})
                        self.assertEqual(full.synthesis["presentation"], "full")
                        self.assertEqual(rand.synthesis["presentation"], "random")
                        self.assertEqual(
                            {full.final_move, rand.final_move, zero.final_move},
                            {full_prog.final_move},
                        )
                        rand_final = next(
                            step.start
                            for step in rand_prog.steps
                            if step.operation == "final"
                        )
                        full_final = next(
                            step.start
                            for step in full_prog.steps
                            if step.operation == "final"
                        )
                        self.assertLess(rand_final, full_final)
                        self.assertTrue(
                            any(
                                step.operation == "move" and len(step.path) == 1
                                for step in rand_prog.steps
                                if step.start < rand_final
                            )
                        )
                        thought_steps = [
                            step for step in full_prog.steps if step.start < full_final
                        ]
                        rand_thought = [
                            step for step in rand_prog.steps if step.start < rand_final
                        ]
                        self.assertEqual(thought_steps[-1].operation, "evaluate")
                        self.assertEqual(thought_steps[-1].path, ())
                        for row_meta, steps_slice, token_prefix in (
                            (full.synthesis, thought_steps, full.tokens[:full_final]),
                            (rand.synthesis, rand_thought, rand.tokens[:rand_final]),
                        ):
                            self.assertEqual(
                                row_meta["board"]["count"],
                                sum(step.operation == "board" for step in steps_slice),
                            )
                            self.assertEqual(
                                row_meta["refuted"]["kept"],
                                sum(
                                    step.operation == "refuted" for step in steps_slice
                                ),
                            )
                            self.assertEqual(
                                row_meta["traversal"]["root_candidates"],
                                len(
                                    {
                                        step.path[0]
                                        for step in steps_slice
                                        if step.operation == "evaluate"
                                        and len(step.path) == 1
                                    }
                                ),
                            )
                            self.assertEqual(
                                row_meta["traversal"]["depth_markers"],
                                DEPTH in token_prefix,
                            )
                            self.assertLessEqual(
                                row_meta["reorder"]["reordered_nodes"],
                                row_meta["reorder"]["eligible_nodes"],
                            )
                        for step in thought_steps:
                            if step.operation == "evaluate" and step.path:
                                self.assertIn(step.path, exact_paths)
                            elif step.operation == "refuted":
                                self.assertIn(step.path, refuted_paths)
                        for prev, curr in zip(thought_steps, thought_steps[1:]):
                            self.assertFalse(
                                prev.operation == "board" and curr.operation == "board"
                            )
                        if mode in {
                            "deepest_full",
                            "deepest_narrow",
                            "focused_interleaved",
                            "focused_per_move",
                        }:
                            self.assertNotIn(DEPTH, full.tokens)
                            self.assertEqual(thought_steps[0].operation, "move")
                        if mode.startswith("focused_"):
                            self.assertFalse(
                                any(
                                    step.operation == "refuted" and len(step.path) == 1
                                    for step in thought_steps
                                )
                            )

    def test_deepest_narrow_never_narrows_to_top_one_and_drops_root_refuted(self):
        sidecar, root = load_case("middlegame_black_w3", teacher_width=3)
        config = mode_config(
            "deepest_narrow",
            reorder_p=0.0,
            refuted=RefutedConfig(drop_all=0.0, keep_all=1.0),
        )
        first_moves = set()
        for seed in range(600, 620):
            synthesized = synthesize_root(sidecar, root, config, seed=seed)
            full = synthesized.rows["full"]
            self.assertEqual(full.synthesis["traversal"]["mode"], "deepest_narrow")
            program = replay(full.tokens, root["fen"], root["repetition"])
            final_start = next(
                step.start for step in program.steps if step.operation == "final"
            )
            thought = [step for step in program.steps if step.start < final_start]
            root_exacts = [
                step.path[0]
                for step in thought
                if step.operation == "evaluate" and len(step.path) == 1
            ]
            root_refuteds = [
                step
                for step in thought
                if step.operation == "refuted" and len(step.path) == 1
            ]
            self.assertEqual(len(root_exacts), 2)
            self.assertEqual(root_refuteds, [])
            first_moves.add(root_exacts[0])
        self.assertGreaterEqual(len(first_moves), 2)

        # Two-move root cannot be narrowed below 2: records fallback cleanly.
        two_sidecar, two_root = load_case("two_moves_w3", teacher_width=3)
        fallback = synthesize_root(two_sidecar, two_root, config, seed=640).rows["full"]
        self.assertEqual(fallback.synthesis["traversal"]["mode"], "deepest_full")
        self.assertEqual(fallback.synthesis["traversal"]["requested"], "deepest_narrow")

    def test_focused_preserves_shallow_leader_mind_change(self):
        # In start_d4, round 1 ranks e2e4 first while deepest round 4 ranks g1f3 first.
        sidecar, root = load_case("start_d4", teacher_width=1)
        self.assertNotEqual(
            sidecar.round_ends[0]["rank"][0]["move"],
            sidecar.round_ends[-1]["rank"][0]["move"],
        )
        for mode, expect_depth in (
            ("focused_rounds", True),
            ("focused_interleaved", False),
            ("focused_per_move", False),
        ):
            config = mode_config(mode)
            seen_both_leaders = False
            for seed in range(600, 630):
                synthesized = synthesize_root(sidecar, root, config, seed=seed)
                full = synthesized.rows["full"]
                program = replay(full.tokens, root["fen"], root["repetition"])
                final_start = next(
                    step.start for step in program.steps if step.operation == "final"
                )
                thought = [step for step in program.steps if step.start < final_start]
                self.assertEqual(DEPTH in full.tokens[:final_start], expect_depth)
                root_moves = {
                    step.path[0]
                    for step in thought
                    if step.operation == "evaluate" and len(step.path) == 1
                }
                if {
                    sidecar.round_ends[0]["rank"][0]["move"],
                    sidecar.round_ends[-1]["rank"][0]["move"],
                } <= root_moves:
                    seen_both_leaders = True
            self.assertTrue(seen_both_leaders, mode)

    def test_refuted_pruning_board_omission_and_cache_immutability(self):
        sidecar, root = load_case("middlegame_black_w3", teacher_width=3)
        baseline = synthesize_root(sidecar, root, faithful_config(), seed=640)
        self.assertIn(REFUTED, baseline.rows["full"].tokens)

        pruned = synthesize_root(
            sidecar,
            root,
            mode_config(
                "full_id",
                reorder_p=1.0,
                refuted=RefutedConfig(drop_all=1.0, keep_all=0.0),
                board=BoardConfig(omit_all=1.0, descent_hazard=0.15, frontier_p=0.5),
            ),
            seed=640,
        ).rows["full"]
        self.assertNotIn(REFUTED, pruned.tokens)
        self.assertNotIn(BOARD, pruned.tokens)
        self.assertEqual(pruned.synthesis["refuted"]["kept"], 0)
        self.assertGreater(pruned.synthesis["refuted"]["dropped"], 0)
        self.assertTrue(pruned.synthesis["board"]["omitted"])
        self.assertEqual(pruned.synthesis["board"]["count"], 0)

        # Re-synthesizing faithfully on the same Sidecar instance must reproduce
        # the exact baseline, proving cached candidate lists were not mutated.
        again = synthesize_root(sidecar, root, faithful_config(), seed=640)
        self.assertEqual(again.rows["full"], baseline.rows["full"])


if __name__ == "__main__":
    unittest.main()
