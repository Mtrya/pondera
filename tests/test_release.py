import json
import shutil
import tempfile
import threading
import tomllib
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tools.export_hf import export_hf
from trace_fixtures import read_release_rows, trace_config_text

from pondera.chess import _rules as rules
from pondera.chess.merge import MergeDictionary
from pondera.chess.vocabulary import DEPTH, FINAL
from pondera.data.config import (
    FAITHFUL_MODES,
    RefutedConfig,
    ReorderConfig,
    TraversalConfig,
    load_config,
    parse_recipe,
)
from pondera.data.dataset import (
    load_manifest,
    row_presentation,
    write_manifest,
    write_trace_rows,
)
from pondera.data.pipeline import (
    CollectionError,
    EngineTimeoutError,
    produce_shards,
    sample_root_settings,
    validate_release,
    validate_release_identity,
    verify_shard_files,
)
from pondera.data.roots.pool import root_id_for
from pondera.data.tokenize import encode_dataset
from pondera.data.trace import replay

FIXTURES = Path(__file__).parent / "fixtures" / "trace_v2"
CASES = (
    "start_d4",
    "middlegame_black_d4",
    "mate_in_1_d4",
    "claim_draw_d4",
    "stalemate_d4",
)
W3_CASES = (
    "middlegame_black_w3",
    "mate_in_1_w3",
    "two_moves_w3",
)
MIXED_RECIPE = """
[recipe]
joint = [{width = 1, depth = 4, probability = 0.5}, {width = 3, depth = 4, probability = 0.5}]
presentations = {zero = 0.2, full = 0.5, random = 0.3}
"""


def config_text(width=1, recipe_text=None):
    recipe = tomllib.loads(recipe_text)["recipe"] if recipe_text is not None else {}
    return trace_config_text(width=width, **recipe)


def build_run(
    directory, cases=CASES, width=1, sidecar_mutator=None, recipe_text=None, seed=640
):
    directory = Path(directory)
    config_path = directory / "trace.toml"
    config_path.write_text(
        config_text(width, recipe_text).replace("seed = 640", f"seed = {seed}"),
        encoding="utf-8",
    )
    config = load_config(config_path)
    run = directory / "run"
    run.mkdir(parents=True)
    roots = []
    provider = {}
    for case in cases:
        fixture = FIXTURES / case
        root = json.loads((fixture / "root.json").read_text(encoding="utf-8"))
        lines = (fixture / "sidecar.jsonl").read_text(encoding="utf-8").splitlines()
        if sidecar_mutator is not None:
            lines = sidecar_mutator(case, lines)
        provider[root["root_id"]] = lines
        roots.append(root)
    roots = sample_root_settings(roots, config, seed)
    return config, roots, run, provider


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config, self.roots, self.run, self.provider = build_run(self.root)
        base = self.run
        self.result = produce_shards(
            self.roots,
            base / "release",
            self.config,
            sidecar_for_root=self.provider,
            shard_size=2,
            workers=1,
        )
        self.release = base / "release"

    def test_release_layout_identity_and_validation(self):
        self.assertEqual(self.result["roots"], len(CASES))
        # One presentation per root: five roots produce 2 + 2 + 1 rows.
        self.assertEqual(self.result["shards"], 3)
        release = load_manifest(self.release / "release.json")
        self.assertEqual([shard["rows"] for shard in release["shards"]], [2, 2, 1])
        self.assertEqual(release["format_version"], 14)
        self.assertEqual(release["grammar_version"], 3)
        self.assertEqual(release["teacher"]["schema_version"], 3)
        self.assertEqual(
            release["search"],
            {
                "hash_mb": 256,
                "timeout_seconds": 3600,
                "syzygy_probe_limit": 0,
            },
        )
        self.assertEqual(release["recipe"], self.config.sampling.identity())
        self.assertEqual(release["engine"]["name"], "stockfish")
        self.assertEqual(release["presentation"], self.config.presentation_dict())
        self.assertEqual(
            validate_release_identity(release)["recipe"],
            self.config.sampling.identity(),
        )
        validation = validate_release(self.release, self.roots, workers=1)
        self.assertTrue(validation["ok"])
        self.assertEqual(validation["roots"], len(CASES))
        self.assertEqual(validation["rows"], len(CASES))
        self.assertEqual(validation["counts"]["train"], len(CASES))
        self.assertTrue((self.release / "validation.json").exists())

    def test_hf_columns_preserve_the_shared_scalar_contract(self):
        expected = {
            "fen": pa.string(),
            "repetition": pa.int16(),
            "turn": pa.string(),
            "teacher_depth": pa.int16(),
            "teacher_width": pa.int16(),
            "trace_text": pa.string(),
            "final_move": pa.string(),
            "final_value": pa.float32(),
            "mate_distance": pa.int16(),
            "synthesis": pa.string(),
            "source": pa.string(),
        }
        for shard in load_manifest(self.release / "release.json")["shards"]:
            table = pq.read_table(self.release / shard["path"] / "data.parquet")
            self.assertEqual(len(table.schema), 15)
            for name, dtype in expected.items():
                self.assertEqual(table.schema.field(name).type, dtype)
            for row in table.to_pylist():
                self.assertEqual(len(row["trace_atom_ids"]), row["trace_atom_count"])
                self.assertTrue(row["trace_text"].endswith(" END"))

    def test_parallel_validation_matches_sequential(self):
        sequential = validate_release(self.release, self.roots, workers=1)
        parallel = validate_release(self.release, self.roots, workers=4)
        self.assertEqual(parallel, sequential)

    def test_shards_store_legal_traces_and_final_answers(self):
        release = load_manifest(self.release / "release.json")
        root_ids = set()
        for shard in release["shards"]:
            manifest, rows, arrays = verify_shard_files(self.release, shard)
            self.assertEqual(manifest["rows"], shard["rows"])
            for row, tokens in zip(rows, arrays["trace_atom_ids"], strict=True):
                program = replay(tokens, row["fen"], row["repetition"])
                self.assertEqual(row["final_move"], program.final_move)
                root_ids.add(row["root_id"])
        self.assertEqual(root_ids, {root["root_id"] for root in self.roots})

    def test_resume_and_shard_recovery(self):

        again = produce_shards(
            self.roots,
            self.release,
            self.config,
            sidecar_for_root=self.provider,
            shard_size=2,
            workers=1,
        )
        self.assertEqual(again["roots"], len(CASES))
        self.assertEqual(again["shards"], 3)
        self.assertEqual(again, self.result)
        before = (self.release / "release.json").read_bytes()
        (self.release / "release.json").unlink()
        recovered = produce_shards(
            self.roots,
            self.release,
            self.config,
            sidecar_for_root=self.provider,
            shard_size=2,
            workers=1,
        )
        self.assertEqual(recovered["roots"], len(CASES))
        self.assertEqual(recovered, self.result)
        self.assertEqual((self.release / "release.json").read_bytes(), before)
        self.assertTrue(validate_release(self.release, self.roots, workers=1)["ok"])

    def test_resume_detects_a_missing_registered_shard(self):
        shutil.rmtree(self.release / "shard-000000")
        with self.assertRaises(FileNotFoundError):
            produce_shards(
                self.roots,
                self.release,
                self.config,
                sidecar_for_root=self.provider,
                shard_size=2,
                workers=1,
            )

    def test_resume_rejects_changed_root_provenance(self):
        roots = [
            {**root, "source": {"file": "another-input.pgn"}} for root in self.roots
        ]
        with self.assertRaises(ValueError):
            produce_shards(
                roots,
                self.release,
                self.config,
                sidecar_for_root=self.provider,
                shard_size=2,
                workers=1,
            )

    def test_resume_rejects_a_different_shard_layout(self):
        with self.assertRaisesRegex(ValueError, "different shard layout"):
            produce_shards(
                self.roots,
                self.release,
                self.config,
                sidecar_for_root=self.provider,
                shard_size=3,
                workers=1,
            )

    def test_resume_rejects_a_changed_joint_recipe(self):
        recipe = {
            **self.config.sampling.identity(),
            "joint": [
                {"width": 1, "depth": 4, "probability": 0.5},
                {"width": 3, "depth": 4, "probability": 0.5},
            ],
        }
        changed = replace(self.config, sampling=parse_recipe(recipe))
        with self.assertRaises(ValueError):
            produce_shards(
                self.roots,
                self.release,
                changed,
                sidecar_for_root=self.provider,
                shard_size=2,
                workers=1,
            )

    def test_validation_rejects_a_wrong_trace_length(self):
        path = self.release / "shard-000000" / "data.parquet"
        table = pq.read_table(path)
        rows = table.to_pylist()
        rows[0]["trace_atom_count"] += 1
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        with self.assertRaises(ValueError):
            validate_release(self.release, workers=1)

    def test_validation_requires_float32_thousandths_within_the_trace_bin(self):
        directory = self.root / "value"
        directory.mkdir()
        config, roots, run, provider = build_run(directory, cases=("rule_draw_d4",))
        release = run / "release"
        produce_shards(roots, release, config, sidecar_for_root=provider, workers=1)
        shard = load_manifest(release / "release.json")["shards"][0]
        path = release / shard["path"] / "data.parquet"
        table = pq.read_table(path)
        # The fixture value is zero. Both replacements are in its bin (-0.0005, 0.0045].
        for value in (0.001, 0.0004):
            pq.write_table(
                table.set_column(
                    table.schema.get_field_index("final_value"),
                    "final_value",
                    pa.array([value], type=pa.float32()),
                ),
                path,
            )
            if value == 0.001:
                self.assertTrue(validate_release(release, workers=1)["ok"])
            else:
                with self.assertRaises(ValueError):
                    validate_release(release, workers=1)

    def test_disjoint_jobs_merge_their_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(
                directory, cases=("start_d4", "middlegame_black_d4")
            )
            barrier = threading.Barrier(2)

            def synchronized(root):
                barrier.wait(timeout=10)
                return provider[root["root_id"]]

            release = run / "release"
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(
                        produce_shards,
                        roots,
                        release,
                        config,
                        sidecar_for_root=synchronized,
                        shard_size=1,
                        workers=1,
                        start_shard=start,
                        end_shard=start + 1,
                    )
                    for start in (0, 1)
                ]
                for future in futures:
                    future.result()
            manifest = load_manifest(release / "release.json")
            self.assertEqual(
                [shard["path"] for shard in manifest["shards"]],
                ["shard-000000", "shard-000001"],
            )
            self.assertTrue(validate_release(release, roots, workers=1)["ok"])

    def test_claim_root_is_materialized_without_a_variation(self):
        release = load_manifest(self.release / "release.json")
        claim_roots = set()
        for shard in release["shards"]:
            _, rows, _ = verify_shard_files(self.release, shard)
            for row in rows:
                if row["final_move"] == "<claim_draw>":
                    claim_roots.add(row["root_id"])
                    self.assertEqual(row["mate_distance"], None)
        claim = json.loads((FIXTURES / "claim_draw_d4" / "root.json").read_text())
        self.assertEqual(claim_roots, {claim["root_id"]})


class FailureIsolationTests(unittest.TestCase):
    """A failed root must not kill its shard mates, its run, or its resume."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config, self.roots, self.run, self.provider = build_run(self.root)
        produce_shards(
            self.roots,
            self.run / "baseline",
            self.config,
            sidecar_for_root=self.provider,
            shard_size=2,
            workers=1,
        )
        self.baseline = read_release_rows(self.run / "baseline")

    def produce(self, provider):
        return produce_shards(
            self.roots,
            self.run / "release",
            self.config,
            sidecar_for_root=provider,
            shard_size=2,
            workers=1,
        )

    def flaky(self, fail_id, times):
        calls = Counter()

        def provider(root):
            calls[root["root_id"]] += 1
            if root["root_id"] == fail_id and calls[fail_id] <= times:
                raise CollectionError("injected collection failure")
            return self.provider[root["root_id"]]

        return provider, calls

    def test_a_failed_root_is_retried_within_the_run(self):
        fail_id = self.roots[1]["root_id"]
        provider, calls = self.flaky(fail_id, times=1)
        result = self.produce(provider)
        self.assertEqual(result["roots"], len(CASES))
        self.assertEqual(calls[fail_id], 2)
        self.assertEqual(self.baseline, read_release_rows(self.run / "release"))
        self.assertTrue(
            validate_release(self.run / "release", self.roots, workers=1)["ok"]
        )
        self.assertFalse((self.run / "release" / ".roots").exists())

    def test_collected_roots_survive_a_failed_run(self):
        fail_id = self.roots[1]["root_id"]
        provider, _ = self.flaky(fail_id, times=2)
        with self.assertRaises(CollectionError):
            self.produce(provider)
        release = self.run / "release"
        self.assertFalse((release / "release.json").exists())
        self.assertEqual(
            sorted(path.name for path in release.glob("shard-*")),
            ["shard-000001", "shard-000002"],
        )

        provider, calls = self.flaky(fail_id, times=0)
        result = self.produce(provider)
        self.assertEqual(result["roots"], len(CASES))
        self.assertEqual(dict(calls), {fail_id: 1})
        self.assertEqual(self.baseline, read_release_rows(self.run / "release"))
        self.assertTrue(
            validate_release(self.run / "release", self.roots, workers=1)["ok"]
        )

    def test_a_root_that_keeps_failing_stops_being_retried(self):
        fail_id = self.roots[1]["root_id"]
        provider, calls = self.flaky(fail_id, times=10)
        for expected in (2, 3, 3):
            with self.assertRaises(CollectionError) as caught:
                self.produce(provider)
            self.assertEqual(calls[fail_id], expected)
        self.assertIn(fail_id, str(caught.exception))

    def test_a_timed_out_root_is_dropped_without_retry(self):
        drop_id = self.roots[1]["root_id"]
        calls = Counter()

        def provider(root):
            calls[root["root_id"]] += 1
            if root["root_id"] == drop_id:
                raise EngineTimeoutError("engine timed out")
            return self.provider[root["root_id"]]

        result = self.produce(provider)
        self.assertEqual(calls[drop_id], 1)
        self.assertEqual(result["roots"], len(CASES) - 1)
        self.assertEqual(result["dropped"], 1)
        release = load_manifest(self.run / "release" / "release.json")
        self.assertEqual(release["dropped"], [{"root_id": drop_id, "shard": 0}])
        self.assertTrue(
            validate_release(self.run / "release", self.roots, workers=1)["ok"]
        )
        expected = {
            key: value for key, value in self.baseline.items() if key[0] != drop_id
        }
        self.assertEqual(expected, read_release_rows(self.run / "release"))
        self.assertFalse((self.run / "release" / ".roots").exists())

    def test_all_dropped_roots_remain_recorded_without_a_release(self):
        roots = self.roots[:1]

        def timed_out(root):
            raise EngineTimeoutError("injected timeout")

        output = self.run / "release"
        with self.assertRaisesRegex(ValueError, "Every selected root was dropped"):
            produce_shards(
                roots, output, self.config, sidecar_for_root=timed_out, workers=1
            )
        self.assertFalse((output / "release.json").exists())
        self.assertEqual(
            load_manifest(output / "shard-000000" / "manifest.json"),
            {"rows": 0, "dropped": [roots[0]["root_id"]]},
        )
        with self.assertRaisesRegex(ValueError, "Every selected root was dropped"):
            produce_shards(
                roots, output, self.config, sidecar_for_root=self.provider, workers=1
            )

    def test_a_dropped_root_is_not_recollected_on_resume(self):
        drop_id = self.roots[1]["root_id"]
        fail_id = self.roots[3]["root_id"]

        def provider(root):
            if root["root_id"] == drop_id:
                raise EngineTimeoutError("engine timed out")
            if root["root_id"] == fail_id:
                raise CollectionError("injected collection failure")
            return self.provider[root["root_id"]]

        with self.assertRaises(CollectionError):
            self.produce(provider)

        calls = Counter()

        def counting(root):
            calls[root["root_id"]] += 1
            return self.provider[root["root_id"]]

        result = self.produce(counting)
        self.assertEqual(calls.get(drop_id, 0), 0)
        self.assertEqual(calls[fail_id], 1)
        self.assertEqual(result["dropped"], 1)
        self.assertTrue(
            validate_release(self.run / "release", self.roots, workers=1)["ok"]
        )

    def test_fen_derived_root_ids_are_cached_across_runs(self):
        # Root ids are opaque strings; FEN-derived ones contain "/" and "|".
        roots = []
        provider = {}
        for root in self.roots:
            renamed = dict(root)
            renamed["root_id"] = root_id_for(root["fen"], root["repetition"])
            roots.append(renamed)
            provider[renamed["root_id"]] = self.provider[root["root_id"]]
        fail_id = roots[1]["root_id"]
        calls = Counter()

        def flaky(root):
            calls[root["root_id"]] += 1
            if root["root_id"] == fail_id:
                raise CollectionError("injected collection failure")
            return provider[root["root_id"]]

        with self.assertRaises(CollectionError):
            produce_shards(
                roots,
                self.run / "release",
                self.config,
                sidecar_for_root=flaky,
                shard_size=2,
                workers=1,
            )

        calls = Counter()

        def counting(root):
            calls[root["root_id"]] += 1
            return provider[root["root_id"]]

        result = produce_shards(
            roots,
            self.run / "release",
            self.config,
            sidecar_for_root=counting,
            shard_size=2,
            workers=1,
        )
        self.assertEqual(result["roots"], len(CASES))
        # Only the root that failed the first run was recollected.
        self.assertEqual(dict(calls), {fail_id: 1})
        self.assertTrue(validate_release(self.run / "release", roots, workers=1)["ok"])

    def test_a_partial_range_run_keeps_the_cache_for_untouched_shards(self):
        fail_id = self.roots[4]["root_id"]  # shard 2 of 0..2
        provider, _ = self.flaky(fail_id, times=10)
        with self.assertRaises(CollectionError):
            self.produce(provider)

        release = self.run / "release"
        abandoned = release / f".shard-000001.{'a' * 32}.tmp"
        unrelated = release / f".shard-000002.{'b' * 32}.tmp"
        abandoned.mkdir()
        unrelated.mkdir()
        # A range-limited run that only republishes finished shards must not
        # wipe the failed root's retry budget.
        result = produce_shards(
            self.roots,
            self.run / "release",
            self.config,
            sidecar_for_root=self.provider,
            shard_size=2,
            workers=1,
            start_shard=0,
            end_shard=2,
        )
        self.assertEqual(result["pending"], 1)
        self.assertFalse(abandoned.exists())
        self.assertTrue(unrelated.is_dir())

        provider, calls = self.flaky(fail_id, times=10)
        with self.assertRaises(CollectionError):
            self.produce(provider)
        # Two attempts from the first run persisted; the cap is reached after
        # one more, so the third run collects the root exactly once.
        self.assertEqual(calls[fail_id], 1)

    def test_a_shard_whose_roots_all_time_out_publishes_empty(self):
        drop_ids = {self.roots[0]["root_id"], self.roots[1]["root_id"]}

        def provider(root):
            if root["root_id"] in drop_ids:
                raise EngineTimeoutError("engine timed out")
            return self.provider[root["root_id"]]

        result = self.produce(provider)
        self.assertEqual(result["roots"], len(CASES) - 2)
        self.assertEqual(result["dropped"], 2)
        release = load_manifest(self.run / "release" / "release.json")
        self.assertEqual([shard["rows"] for shard in release["shards"]], [0, 2, 1])
        self.assertEqual(
            sorted(release["dropped"], key=lambda entry: entry["root_id"]),
            [{"root_id": root_id, "shard": 0} for root_id in sorted(drop_ids)],
        )
        expected = {
            key: value for key, value in self.baseline.items() if key[0] not in drop_ids
        }
        self.assertEqual(expected, read_release_rows(self.run / "release"))
        self.assertTrue(
            validate_release(self.run / "release", self.roots, workers=1)["ok"]
        )

    def test_validation_rejects_a_dropped_root_that_is_present(self):
        release = load_manifest(self.run / "baseline" / "release.json")
        release["dropped"] = [{"root_id": self.roots[0]["root_id"], "shard": 0}]
        write_manifest(self.run / "baseline" / "release.json", release)
        with self.assertRaises(ValueError):
            validate_release(self.run / "baseline", self.roots, workers=1)

    def test_a_programming_error_is_not_isolated(self):
        def provider(root):
            raise ValueError("a real bug")

        with self.assertRaises(ValueError):
            self.produce(provider)


class WideReleaseTests(unittest.TestCase):
    def test_a_wide_recipe_release_validates_when_its_wide_roots_are_dropped(self):
        cases = ("start_d4", "middlegame_black_w3", "two_moves_w3")
        # Seed 10 assigns the widths (1, 3, 3) of these real sidecars.
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(
                directory,
                cases=cases,
                width=1,
                recipe_text=MIXED_RECIPE,
                seed=10,
            )
            wide = {root["root_id"] for root in roots if root["teacher_width"] > 1}
            self.assertEqual(len(wide), 2)

            def dropping(root):
                if root["root_id"] in wide:
                    raise EngineTimeoutError("engine timed out")
                return provider[root["root_id"]]

            result = produce_shards(
                roots,
                run / "release",
                config,
                sidecar_for_root=dropping,
                shard_size=2,
                workers=1,
            )
            self.assertEqual(result["dropped"], 2)
            release = load_manifest(run / "release" / "release.json")
            # The recipe keeps its wide schema even though no wide root
            # survived: the schema is a property of the recipe.
            self.assertEqual(release["teacher"]["schema_version"], 4)
            self.assertTrue(validate_release(run / "release", roots, workers=1)["ok"])

    def test_wide_teacher_release_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(directory, cases=W3_CASES, width=3)
            base = run
            produce_shards(
                roots,
                base / "release",
                config,
                sidecar_for_root=provider,
                shard_size=1,
                workers=1,
            )
            release = load_manifest(base / "release" / "release.json")
            self.assertEqual(release["teacher"]["schema_version"], 4)
            self.assertEqual(release["recipe"], config.sampling.identity())
            self.assertEqual(release["engine"]["name"], "stockfish")
            validation = validate_release(base / "release", roots, workers=1)
            self.assertTrue(validation["ok"])
            self.assertEqual(validation["rows"], len(W3_CASES))

    def test_mixed_width_recipe_release_and_validation(self):
        cases = ("start_d4", "middlegame_black_w3", "two_moves_w3")
        # Seed 10 assigns the widths (1, 3, 3) of these real sidecars.
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(
                directory,
                cases=cases,
                width=1,
                recipe_text=MIXED_RECIPE,
                seed=10,
            )
            self.assertEqual(
                {root["root_id"]: root["teacher_width"] for root in roots},
                {
                    "bc6ae1d761cf700dfb66ef956ac17bef4a90e0f4846624e57d22ba65f92426c7": 1,
                    "23fd2fbf6d032131267d358c35ba053a17fecb87facfabf0b3331e01e0bb8c55": 3,
                    "6c9691cab19e3988acbe741a28cf1739fe971be60fdba32fe431f2e43c89a59a": 3,
                },
            )
            base = run
            produce_shards(
                roots,
                base / "release",
                config,
                sidecar_for_root=provider,
                shard_size=2,
                workers=1,
            )
            release = load_manifest(base / "release" / "release.json")
            self.assertEqual(release["teacher"]["schema_version"], 4)
            self.assertEqual(release["recipe"], config.sampling.identity())
            validation = validate_release(base / "release", roots, workers=1)
            self.assertTrue(validation["ok"])
            self.assertEqual(validation["rows"], len(cases))
            records = read_release_rows(base / "release")
            self.assertEqual(
                {
                    row["root_id"]: row_presentation(row)
                    for row in (record["row"] for record in records.values())
                },
                {root["root_id"]: root["presentation"] for root in roots},
            )
            self.assertEqual(
                {
                    row["root_id"]: row["teacher_width"]
                    for row in (record["row"] for record in records.values())
                },
                {root["root_id"]: root["teacher_width"] for root in roots},
            )
            capped = next(
                root for root in roots if root["root_id"].startswith("6c9691")
            )
            self.assertEqual(rules.Board(capped["fen"]).legal_move_count(), 2)
            stored = records[capped["root_id"], capped["presentation"]]["row"]
            self.assertEqual(stored["teacher_width"], 3)
            self.assertNotIn("effective_width", stored)

    def test_single_width_distribution_uses_schema_three(self):
        recipe = """
[recipe]
joint = [{width = 1, depth = 4, probability = 1.0}]
"""
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(
                directory, cases=("start_d4",), width=3, recipe_text=recipe
            )
            self.assertEqual({root["teacher_width"] for root in roots}, {1})
            base = run
            produce_shards(
                roots,
                base / "release",
                config,
                sidecar_for_root=provider,
                shard_size=1,
                workers=1,
            )
            release = load_manifest(base / "release" / "release.json")
            self.assertEqual(release["teacher"]["schema_version"], 3)
            validation = validate_release(base / "release", roots, workers=1)
            self.assertTrue(validation["ok"])

    def test_validation_reconstructs_joint_settings(self):
        for width, depth in ((3, 4), (1, 5)):
            with (
                self.subTest(width=width, depth=depth),
                tempfile.TemporaryDirectory() as directory,
            ):
                config, roots, run, provider = build_run(directory, cases=("start_d4",))
                release_dir = run / "release"
                produce_shards(
                    roots, release_dir, config, sidecar_for_root=provider, workers=1
                )
                release_path = release_dir / "release.json"
                release = load_manifest(release_path)
                recipe = {
                    **release["recipe"],
                    "joint": [
                        {"width": 1, "depth": 4, "probability": 0.0},
                        {"width": width, "depth": depth, "probability": 1.0},
                    ],
                }
                release["recipe"] = recipe
                release_path.write_text(json.dumps(release))
                validate_release_identity(release)
                with self.assertRaises(ValueError):
                    validate_release(release_dir, workers=1)

    def test_presentation_sampling_is_deterministic_on_resume(self):
        cases = ("start_d4", "middlegame_black_w3", "two_moves_w3")
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(
                directory, cases=cases, recipe_text=MIXED_RECIPE, seed=10
            )
            produce_shards(
                roots,
                run / "release",
                config,
                sidecar_for_root=provider,
                shard_size=2,
                workers=1,
            )
            first = read_release_rows(run / "release")
            produce_shards(
                roots,
                run / "release",
                config,
                sidecar_for_root=provider,
                shard_size=2,
                workers=1,
            )
            second = read_release_rows(run / "release")
            self.assertEqual(first, second)
            self.assertEqual(len(second), len(cases))
            # Probabilities are part of identity even when these roots draw
            # the same settings under both distributions.
            recipe = config.sampling.identity()
            recipe["joint"][0]["probability"] = 0.51
            recipe["joint"][1]["probability"] = 0.49
            changed = replace(config, sampling=parse_recipe(recipe))
            self.assertEqual(roots, sample_root_settings(roots, changed, changed.seed))
            with self.assertRaises(ValueError):
                produce_shards(
                    roots,
                    run / "release",
                    changed,
                    sidecar_for_root=provider,
                    shard_size=2,
                    workers=1,
                )

    def test_legacy_grammar_v2_release_remains_readable_and_validatable(self):
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(directory, cases=("start_d4",))
            faithful = replace(
                config,
                synthesis=replace(
                    config.synthesis,
                    traversal=TraversalConfig(modes=FAITHFUL_MODES),
                    reorder=ReorderConfig(probability=0.0),
                    refuted=RefutedConfig(drop_all=0.0, keep_all=1.0),
                ),
            )
            release_dir = run / "release"
            produce_shards(
                roots, release_dir, faithful, sidecar_for_root=provider, workers=1
            )
            # Rewrite shard to legacy v13 schema (presentation column, no synthesis).
            shard_path = release_dir / "shard-000000" / "data.parquet"
            table = pq.read_table(shard_path)
            legacy_rows = []
            for row in table.to_pylist():
                pres = json.loads(row.pop("synthesis"))["presentation"]
                row["presentation"] = pres
                legacy_rows.append(row)
            legacy_schema = pa.schema(
                [
                    ("presentation", pa.string())
                    if field.name == "synthesis"
                    else field
                    for field in table.schema
                ]
            )
            pq.write_table(
                pa.Table.from_pylist(legacy_rows, schema=legacy_schema), shard_path
            )
            release_path = release_dir / "release.json"
            manifest = load_manifest(release_path)
            manifest["format_version"] = 13
            manifest["grammar_version"] = 2
            manifest["board"] = {
                "board_descent_hazard": 0.15,
                "board_frontier_p": 0.5,
            }
            manifest["presentation"] = {
                "zero": 0.1,
                "full": 0.5,
                "random": 0.4,
                "last_root": 0.0,
                "random_min_fraction": 0.05,
                "random_max_fraction": 0.95,
            }
            manifest["synthesis"] = {
                "confirmatory_repetition": "faithful",
                "claim_draw": True,
            }
            write_manifest(release_path, manifest)
            self.assertTrue(validate_release(release_dir, workers=1)["ok"])
            export_hf(release_dir, run / "hf")
            packed = run / "packed"
            encode_dataset(release_dir, packed, MergeDictionary(()), workers=1)
            self.assertEqual(
                load_manifest(packed / "packing.json")["grammar_version"], 2
            )

    def test_validation_rejects_depth_only_thought_without_root_move(self):
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(directory, cases=("start_d4",))
            release_dir = run / "release"
            produce_shards(
                roots, release_dir, config, sidecar_for_root=provider, workers=1
            )
            shard_dir = release_dir / "shard-000000"
            table = pq.read_table(shard_dir / "data.parquet")
            rows = table.to_pylist()
            for row in rows:
                if row["source"] is not None:
                    row["source"] = json.loads(row["source"])
                meta = json.loads(row["synthesis"])
                meta["presentation"] = "full"
                row["synthesis"] = meta
                tokens = list(row["trace_atom_ids"])
                suffix = tokens[tokens.index(FINAL) :]
                corrupted = [DEPTH, *suffix]
                row["trace_atom_ids"] = corrupted
                row["trace_atom_count"] = len(corrupted)
            write_trace_rows(shard_dir, rows)
            with self.assertRaises(ValueError):
                validate_release(release_dir, workers=1)

    def test_synthesis_recipe_change_blocks_mixed_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config, roots, run, provider = build_run(directory, cases=("start_d4",))
            release_dir = run / "release"
            produce_shards(
                roots, release_dir, config, sidecar_for_root=provider, workers=1
            )
            altered = replace(
                config,
                synthesis=replace(
                    config.synthesis, reorder=ReorderConfig(probability=0.15)
                ),
            )
            with self.assertRaises(ValueError):
                produce_shards(
                    roots, release_dir, altered, sidecar_for_root=provider, workers=1
                )


if __name__ == "__main__":
    unittest.main()
