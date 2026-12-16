"""Model invariants for causality, shared execution, and packed/cached parity."""

import copy
import math
import os
import unittest
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from pondera.chess import _rules as rules
from pondera.chess.codec import encode_board
from pondera.chess.merge import MergeDictionary
from pondera.chess.vocabulary import (
    BACK,
    BOARD,
    CHESS_VOCAB_SIZE,
    DEPTH,
    END,
    FINAL,
    MOVE,
    REPETITION,
    RESET,
    UCI_MOVE_TO_IDX,
    VALUE,
)
from pondera.models import PonderaModel
from pondera.models.block_attn_res import DepthRead, summarize
from pondera.models.config import validate_model_config
from pondera.models.delta import KimiDeltaAttention, delta_attention
from pondera.models.internals import Internals, attach, dashboard, detach
from pondera.models.navigation import navigation_table
from pondera.models.softmax import (
    CausalSelfAttention,
    eager_varlen_attention,
    situ_glu,
    tree_varlen_attention,
    varlen_attention,
)
from pondera.models.stack_topology import prepare_stack_kda, prepare_tree_attention
from pondera.training.muon import split_parameters

MODEL = dict(
    segments=[
        {"blocks": [{"attention": "kda", "group_end": True}]},
        {
            "repeat": 2,
            "blocks": [
                "kda",
                {"attention": "softmax", "group_end": True},
                {"attention": "kda", "group_end": True},
            ],
        },
        {"blocks": [{"attention": "softmax", "value_source": "token_embedding"}]},
    ],
    block_attn_res=True,
    hidden_size=32,
    intermediate_size=48,
    num_heads=4,
    num_kv_heads=2,
    vocab_size=61,
)


def packed_ids():
    return torch.randint(0, 61, (11,)), torch.tensor([0, 5, 11], dtype=torch.int32)


# Prelude, a looped core of four blocks, and a coda.
LOOP_SEGMENTS = (
    {"blocks": [{"attention": "kda", "group_end": True}]},
    {
        "repeat": 2,
        "blocks": [
            "kda",
            {"attention": "kda", "group_end": True},
            "kda",
            {"attention": "softmax", "group_end": True},
        ],
    },
    {"blocks": [{"attention": "softmax", "group_end": True}]},
)


def loop_config(repeat=2, block_attn_res=True):
    """Settings for a tiny model whose middle segment runs ``repeat`` times."""
    segments = [
        dict(LOOP_SEGMENTS[0]),
        {**LOOP_SEGMENTS[1], "repeat": repeat},
        dict(LOOP_SEGMENTS[2]),
    ]
    return dict(
        segments=segments,
        block_attn_res=block_attn_res,
        hidden_size=32,
        intermediate_size=48,
        num_heads=4,
        num_kv_heads=2,
        vocab_size=61,
    )


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model = PonderaModel(**MODEL).eval()
        with torch.no_grad():
            for read in self.model.depth_reads:
                read.query.normal_(std=0.15)

    def test_grouped_and_layerwise_loops_share_weights_in_their_declared_order(self):
        grouped = self.model
        prelude, core, coda = MODEL["segments"]
        split = PonderaModel(
            **{
                **MODEL,
                "segments": [
                    prelude,
                    *({"repeat": 2, "blocks": [block]} for block in core["blocks"]),
                    coda,
                ],
            }
        ).eval()
        ids, cu = packed_ids()
        for model, expected in (
            (grouped, [0, 1, 2, 3, 1, 2, 3, 4]),
            (split, [0, 1, 1, 2, 2, 3, 3, 4]),
        ):
            seen = []

            def record(index):
                return lambda *_: seen.append(index)

            hooks = [
                block.norm_attention.register_forward_pre_hook(record(index))
                for index, block in enumerate(model.blocks)
            ]
            try:
                with torch.no_grad():
                    model(ids, cu)
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertEqual(seen, expected)
            with torch.inference_mode():
                full = model(ids[:5], [0, 5])
                _, cache = model.forward_cached(ids[:4], [0, 4])
                logits, _ = model.forward_cached(ids[4:5], [0, 5], cache)
            torch.testing.assert_close(logits[-1], full[-1], rtol=1e-5, atol=2e-6)

    def test_later_documents_and_future_tokens_cannot_change_earlier_logits(self):
        ids, cu = packed_ids()
        with torch.no_grad():
            base = self.model(ids, cu)
            changed = ids.clone()
            changed[5:] = torch.randint(0, 61, (6,))
            altered = self.model(changed, cu)
        torch.testing.assert_close(base[:5], altered[:5], rtol=0, atol=0)
        changed = ids.clone()
        changed[7] = (changed[7] + 1) % 61
        with torch.no_grad():
            altered = self.model(changed, cu)
        torch.testing.assert_close(base[:7], altered[:7], rtol=0, atol=0)

    def test_packed_forward_equals_per_document_forward(self):
        ids, cu = packed_ids()
        with torch.no_grad():
            packed = self.model(ids, cu)
            separate = torch.cat(
                [
                    self.model(ids[s:e], torch.tensor([0, e - s], dtype=torch.int32))
                    for s, e in ((0, 5), (5, 11))
                ]
            )
        torch.testing.assert_close(packed, separate, rtol=1e-5, atol=3e-6)

    def test_activation_checkpointing_preserves_logits_and_gradients(self):
        ids, cu = packed_ids()
        labels = torch.randint(0, MODEL["vocab_size"], ids.shape)
        original = PonderaModel(**MODEL).train()
        recomputed = PonderaModel(**MODEL).train()
        original.load_state_dict(self.model.state_dict())
        recomputed.load_state_dict(original.state_dict())
        recomputed.activation_checkpointing = True

        def forward_with_saved_elements(model):
            saved = []

            def pack(tensor):
                saved.append(tensor.numel())
                return tensor

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                logits = model(ids, cu)
            return logits, sum(saved)

        logits, original_saved = forward_with_saved_elements(original)
        checkpointed_logits, checkpointed_saved = forward_with_saved_elements(
            recomputed
        )
        self.assertLess(checkpointed_saved, original_saved)
        torch.testing.assert_close(logits, checkpointed_logits, rtol=0, atol=0)
        torch.nn.functional.cross_entropy(logits, labels).backward()
        torch.nn.functional.cross_entropy(checkpointed_logits, labels).backward()
        for parameter, checkpointed in zip(
            original.parameters(), recomputed.parameters()
        ):
            torch.testing.assert_close(
                parameter.grad, checkpointed.grad, rtol=0, atol=0
            )

    def test_situ_glu_output_is_elementwise_bounded(self):
        gate = torch.randn(64, 8) * 100
        up = torch.randn(64, 8) * 100
        # |4·tanh(g/4)| ≤ 4, |σ(g)| ≤ 1, |25·tanh(u/25)| ≤ 25 → |out| ≤ 100.
        self.assertLessEqual(situ_glu(gate, up).abs().max().item(), 100.0)

    def test_internals_collection_does_not_change_model_outputs(self):
        ids, cu = packed_ids()
        with torch.no_grad():
            expected = self.model(ids, cu)
        internals = Internals()
        attach(self.model, internals)
        try:
            with torch.no_grad():
                observed = self.model(ids, cu)
        finally:
            detach(self.model)
        self.assertTrue(torch.equal(expected, observed))

    def test_internals_report_distinguishes_repeated_passes(self):
        ids, cu = packed_ids()
        with torch.no_grad():
            self.model.token_embedding.weight.fill_(0.25)
        internals = Internals()
        attach(self.model, internals)
        try:
            with torch.no_grad():
                self.model(ids, cu)
            report = internals.report()
        finally:
            detach(self.model)
        # The key names are the contract consumed by the per-update records
        # and the SwanLab panel.
        for key in (
            "residual/embedding",
            "residual/seg1/entry",
            "residual/seg1/pass1/exit",
            "residual/seg1/pass2/exit/token_rms_p99",
            "delta/seg1/pass1/grp1",
            "read/pos2/pass1/effective",
            "read/pos2/pass2/max_prob",
            "loop_msg/pos2/pass2/forget",
            "loop_msg/pos2/pass2/gain",
            "loop_msg/pos2/pass2/effective",
            "loop_msg/pos8/exit/pass2/gain",
            "kda/lay02/pass1/beta",
            "kda/lay02/pass2/retention",
            "kda/lay02/pass2/gate",
        ):
            self.assertIn(key, report)
            self.assertTrue(math.isfinite(report[key]))
        self.assertFalse(any(key.startswith("delta/seg1/pass2/") for key in report))
        # A constant embedding has RMS equal to the magnitude of its entries.
        self.assertEqual(report["residual/embedding"], 0.25)

    def test_cached_incremental_decode_matches_full_forward(self):
        ids, _ = packed_ids()
        cu = torch.tensor([0, 11], dtype=torch.int32)
        with torch.no_grad():
            full = self.model(ids, cu)
            caches = None
            steps = []
            for index in range(11):
                logits, caches = self.model.forward_cached(
                    ids[index : index + 1],
                    torch.tensor([0, index + 1], dtype=torch.int32),
                    caches,
                )
                steps.append(logits)
        # A batched projection and single-row projections accumulate FP32 sums differently.
        torch.testing.assert_close(full, torch.cat(steps), rtol=2e-5, atol=3e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "fused varlen needs CUDA")
    def test_fused_varlen_matches_eager_reference(self):
        torch.manual_seed(3)
        q = torch.randn(11, 4, 16, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(11, 2, 16, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(11, 2, 16, device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor([0, 5, 11], dtype=torch.int32, device="cuda")
        fused = varlen_attention(q, k, v, cu)
        reference = eager_varlen_attention(q, k, v, cu)
        self.assertLessEqual((fused - reference).abs().max().item(), 1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "cached FlashAttention needs CUDA")
    def test_cuda_cached_prefill_and_decode_match_full_attention(self):
        attention = CausalSelfAttention(64, 4, 2).cuda().eval()
        inputs = torch.randn(6, 64, device="cuda")
        offsets = torch.tensor([0, 6], dtype=torch.int32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            full = attention(inputs, attention.prepare(offsets, inputs.device))
            prefix, cache = attention.forward_cached(inputs[:-1], [0, 5])
            last, _ = attention.forward_cached(inputs[-1:], offsets, cache)
        torch.testing.assert_close(
            torch.cat((prefix, last)), full, rtol=0.02, atol=0.002
        )


class KDAOptionsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    @torch.no_grad()
    def test_kda_options_preserve_causality_packing_and_cached_parity(self):
        ids, cu = packed_ids()
        changed = ids.clone()
        changed[-1] = (changed[-1] + 1) % MODEL["vocab_size"]
        for readout_gate, signed_beta in ((True, False), (False, True), (True, True)):
            with self.subTest(readout_gate=readout_gate, signed_beta=signed_beta):
                model = PonderaModel(
                    **MODEL, kda_readout_gate=readout_gate, kda_signed_beta=signed_beta
                ).eval()
                packed = model(ids, cu)
                torch.testing.assert_close(
                    packed[:-1], model(changed, cu)[:-1], rtol=0, atol=0
                )
                for start, stop in zip(cu[:-1].tolist(), cu[1:].tolist()):
                    doc = ids[start:stop]
                    full = model(doc, [0, len(doc)])
                    torch.testing.assert_close(
                        packed[start:stop], full, rtol=2e-5, atol=3e-5
                    )
                    prefix, cache = model.forward_cached(doc[:-1], [0, len(doc) - 1])
                    last, _ = model.forward_cached(doc[-1:], [0, len(doc)], cache)
                    torch.testing.assert_close(
                        torch.cat((prefix, last)), full, rtol=2e-5, atol=3e-5
                    )

    def test_readout_parameters_split_between_adamw_and_muon(self):
        attention = KimiDeltaAttention(32, 4, 2, readout_gate=True)
        muon, adamw = split_parameters(attention)
        muon_ids = {id(param) for param in muon}
        adamw_ids = {id(param) for param in adamw}
        self.assertEqual(attention.readout_static.ndim, 1)
        self.assertIn(id(attention.readout_static), adamw_ids)
        self.assertIn(id(attention.readout_gate[1].bias), adamw_ids)
        for projection in attention.readout_gate:
            self.assertIn(id(projection.weight), muon_ids)
            self.assertGreater(projection.weight.norm().item(), 0.0)

    @torch.no_grad()
    def test_readout_static_changes_query_reads_and_preserves_state(self):
        attention = KimiDeltaAttention(2, 1, 1, readout_gate=True)
        x = torch.zeros(2, 2)
        basis = torch.eye(2)
        # Orthogonal keys write to separate rows. Large values make RMSNorm's
        # epsilon negligible when comparing uniformly scaled reads.
        vectors = torch.ones_like(x), basis, 16 * basis
        prepared = attention.prepare([0, 2], x.device)
        read, state = attention._memory(vectors, x, prepared, output_final_state=True)
        output = attention._output(x, read)

        attention.readout_static.mul_(2)
        scaled, scaled_state = attention._memory(
            vectors, x, prepared, output_final_state=True
        )
        torch.testing.assert_close(scaled_state, state, rtol=0, atol=0)
        torch.testing.assert_close(scaled, 2 * read, rtol=0, atol=0)
        torch.testing.assert_close(attention._output(x, scaled), output)

        attention.readout_static[0].mul_(2)
        changed, changed_state = attention._memory(
            vectors, x, prepared, output_final_state=True
        )
        torch.testing.assert_close(changed_state, state, rtol=0, atol=0)
        self.assertFalse(torch.allclose(attention._output(x, changed)[-1], output[-1]))

    def test_signed_beta_matches_value_and_slope_at_zero_and_extends_writes(self):
        attention = KimiDeltaAttention(1, 1, 1, signed_beta=True)
        unsigned = KimiDeltaAttention(1, 1, 1)
        x = torch.ones(1, 1)
        prepared = attention.prepare([0, 1], x.device)
        # A single unit key and value write beta into empty memory. At zero
        # logit, the ordinary sigmoid has value 1/2 and slope 1/4.
        vectors = x, 8 * x, x
        with torch.no_grad():
            attention.beta.weight.zero_()
        logits = []
        with attention.beta.register_forward_hook(
            lambda _module, _inputs, output: logits.append(output)
        ):
            _, state = attention._memory(vectors, x, prepared, output_final_state=True)
        (slope,) = torch.autograd.grad(state.sum(), logits[0])
        self.assertAlmostEqual(state.item(), 0.5, places=6)
        self.assertAlmostEqual(slope.item(), 0.25, places=6)

        with torch.no_grad():
            attention.beta.weight.fill_(10.0)
            unsigned.load_state_dict(attention.state_dict())
            _, signed_state = attention._memory(
                vectors, x, prepared, output_final_state=True
            )
            _, unsigned_state = unsigned._memory(
                vectors, x, prepared, output_final_state=True
            )
        self.assertGreater(signed_state.item(), 1.0)
        self.assertLess(signed_state.item(), 2.0)
        self.assertLess(unsigned_state.item(), 1.0)

    def test_kda_options_require_booleans(self):
        config = MODEL.copy()
        config.pop("vocab_size")
        for option in ("kda_readout_gate", "kda_signed_beta"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                validate_model_config({**config, option: 1})

    @torch.no_grad()
    def test_internals_reports_enabled_kda_metrics(self):
        ids, cu = packed_ids()
        for option, metric in (
            ("kda_readout_gate", "readout_gain"),
            ("kda_signed_beta", "beta_gt_1"),
        ):
            with self.subTest(option=option):
                model = PonderaModel(**MODEL, **{option: True}).eval()
                internals = Internals()
                attach(model, internals)
                model(ids, cu)
                self.assertEqual(
                    {
                        key
                        for key in internals.report()
                        if key.endswith(("/readout_gain", "/beta_gt_1"))
                    },
                    {
                        f"kda/{layer}/{metric}"
                        for layer in (
                            "lay01/pass1",
                            "lay02/pass1",
                            "lay02/pass2",
                            "lay04/pass1",
                            "lay04/pass2",
                        )
                    },
                )


class LoopExecutionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def routed_model(self, repeat, block_attn_res=True, seed=13):
        """A fresh training-mode model whose depth reads route actively."""
        torch.manual_seed(seed)
        model = PonderaModel(**loop_config(repeat, block_attn_res)).train()
        with torch.no_grad():
            for read in model.depth_reads:
                read.query.normal_(std=0.15)
        return model

    @staticmethod
    def decode_steps(model, ids, cu):
        """Decode each document token by token from its step zero."""
        steps = []
        for start, stop in zip(cu[:-1].tolist(), cu[1:].tolist()):
            caches = None
            for index in range(start, stop):
                logits, caches = model.forward_cached(
                    ids[index : index + 1],
                    torch.tensor([0, index + 1 - start], dtype=torch.int32),
                    caches,
                )
                steps.append(logits)
        return torch.cat(steps)

    def check_muon_split(self, model):
        muon_params, adamw_params = split_parameters(model)
        muon_ids = {id(param) for param in muon_params}
        adamw_ids = {id(param) for param in adamw_params}
        all_ids = {id(param) for param in model.parameters()}
        self.assertEqual(muon_ids | adamw_ids, all_ids)
        self.assertEqual(len(muon_ids) + len(adamw_ids), len(all_ids))
        for param in muon_params:
            self.assertEqual(param.ndim, 2)
            self.assertGreater(param.norm().item(), 0.0)
        for param in model.parameters():
            if param.ndim != 2:
                self.assertIn(id(param), adamw_ids)

    def test_repeat_one_matches_non_looped_baseline(self):
        torch.manual_seed(11)
        ids, cu = packed_ids()
        labels = torch.randint(0, 61, ids.shape)
        plain_config = loop_config(repeat=1)
        plain_config["segments"] = [
            {"blocks": segment["blocks"]} for segment in plain_config["segments"]
        ]
        torch.manual_seed(11)
        baseline = PonderaModel(**plain_config).train()
        torch.manual_seed(11)
        looped = PonderaModel(**loop_config(repeat=1)).train()
        expected_state = baseline.state_dict()
        observed_state = looped.state_dict()
        self.assertEqual(list(expected_state), list(observed_state))
        for key, tensor in expected_state.items():
            self.assertEqual(tensor.shape, observed_state[key].shape)
        looped.load_state_dict(expected_state)
        expected_logits = baseline(ids, cu)
        observed_logits = looped(ids, cu)
        torch.testing.assert_close(expected_logits, observed_logits, rtol=0, atol=0)
        torch.nn.functional.cross_entropy(expected_logits, labels).backward()
        torch.nn.functional.cross_entropy(observed_logits, labels).backward()
        for expected, observed in zip(baseline.parameters(), looped.parameters()):
            torch.testing.assert_close(expected.grad, observed.grad, rtol=0, atol=0)

    def test_repeated_passes_have_nonzero_step_zero_gradients(self):
        last_block = (
            len(LOOP_SEGMENTS[0]["blocks"]) + len(LOOP_SEGMENTS[1]["blocks"]) - 1
        )
        for block_attn_res in (True, False):
            with self.subTest(block_attn_res=block_attn_res):
                torch.manual_seed(12)
                model = PonderaModel(
                    **loop_config(repeat=3, block_attn_res=block_attn_res)
                ).train()
                exits = []
                original_block = model._block

                def tracked_block(index, *args, **kwargs):
                    residual, cache = original_block(index, *args, **kwargs)
                    if index == last_block:
                        residual.retain_grad()
                        exits.append(residual)
                    return residual, cache

                model._block = tracked_block
                ids, cu = packed_ids()
                labels = torch.randint(0, 61, ids.shape)
                torch.nn.functional.cross_entropy(model(ids, cu), labels).backward()
                self.assertEqual(len(exits), 3)
                for residual in exits:
                    norm = residual.grad.norm().item()
                    self.assertTrue(math.isfinite(norm))
                    self.assertGreater(norm, 0.0)
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                self.check_muon_split(model)

    def test_loop_causality_packed_cached_and_checkpointing(self):
        for repeat in (2, 3):
            for block_attn_res in (True, False):
                with self.subTest(repeat=repeat, block_attn_res=block_attn_res):
                    model = self.routed_model(repeat, block_attn_res)
                    ids, cu = packed_ids()
                    with torch.no_grad():
                        base = model(ids, cu)
                        changed = ids.clone()
                        changed[5:] = torch.randint(0, 61, (6,))
                        torch.testing.assert_close(
                            base[:5], model(changed, cu)[:5], rtol=0, atol=0
                        )
                        changed = ids.clone()
                        changed[7] = (changed[7] + 1) % 61
                        torch.testing.assert_close(
                            base[:7], model(changed, cu)[:7], rtol=0, atol=0
                        )
                        separate = torch.cat(
                            [
                                model(
                                    ids[start:stop],
                                    torch.tensor([0, stop - start], dtype=torch.int32),
                                )
                                for start, stop in ((0, 5), (5, 11))
                            ]
                        )
                    torch.testing.assert_close(base, separate, rtol=1e-3, atol=1e-4)
                    with torch.no_grad():
                        steps = self.decode_steps(model, ids, cu)
                    torch.testing.assert_close(base, steps, rtol=1e-3, atol=1e-4)
                    self.check_activation_checkpointing(repeat, block_attn_res, ids, cu)

    def check_activation_checkpointing(self, repeat, block_attn_res, ids, cu):
        labels = torch.randint(0, 61, ids.shape)
        original = self.routed_model(repeat, block_attn_res)
        recomputed = self.routed_model(repeat, block_attn_res)
        recomputed.load_state_dict(original.state_dict())
        recomputed.activation_checkpointing = True

        def forward_with_saved_elements(model):
            saved = []

            def pack(tensor):
                saved.append(tensor.numel())
                return tensor

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                logits = model(ids, cu)
            return logits, sum(saved)

        logits, saved_elements = forward_with_saved_elements(original)
        checkpointed_logits, checkpointed_saved = forward_with_saved_elements(
            recomputed
        )
        self.assertLess(checkpointed_saved, saved_elements)
        torch.testing.assert_close(logits, checkpointed_logits, rtol=0, atol=0)
        torch.nn.functional.cross_entropy(logits, labels).backward()
        torch.nn.functional.cross_entropy(checkpointed_logits, labels).backward()
        for expected, observed in zip(original.parameters(), recomputed.parameters()):
            torch.testing.assert_close(expected.grad, observed.grad, rtol=0, atol=0)

    def test_override_repetitions_and_internals(self):
        torch.manual_seed(14)
        ids, cu = packed_ids()
        model = self.routed_model(2, seed=14).eval()
        for repetitions in (1, 3):
            model.override_repetitions(repetitions)
            with torch.no_grad():
                full = model(ids, cu)
                steps = self.decode_steps(model, ids, cu)
            torch.testing.assert_close(full, steps, rtol=1e-3, atol=1e-4)

        non_looped = self.routed_model(1, seed=14).eval()
        with self.assertRaises(ValueError):
            non_looped.override_repetitions(2)

        internals_model = self.routed_model(2, seed=14).eval()
        with torch.no_grad():
            expected = internals_model(ids, cu)
        internals = Internals()
        attach(internals_model, internals)
        try:
            with torch.no_grad():
                observed = internals_model(ids, cu)
            report = internals.report()
        finally:
            detach(internals_model)
        self.assertTrue(torch.equal(expected, observed))
        for key in (
            "residual/seg1/entry",
            "residual/seg1/pass1/exit",
            "residual/seg1/pass2/exit",
        ):
            self.assertIn(key, report)
            self.assertTrue(math.isfinite(report[key]))
        self.assertTrue(all(math.isfinite(value) for value in report.values()))

    @unittest.skipUnless(
        torch.cuda.is_available(), "Triton depth_read check needs CUDA"
    )
    def test_triton_depth_read_matches_eager_for_extended_sources(self):
        from pondera.models._depth_read_triton import depth_read

        torch.manual_seed(15)
        device = torch.device("cuda")
        rows, width = 13, 32
        for source_count in (2, 7, 9, 12, 13, 17, 25):
            with self.subTest(sources=source_count):
                read = DepthRead(width).to(device)
                weight = torch.randn(width, device=device)
                with torch.no_grad():
                    read.query.copy_(weight)
                weight = weight.requires_grad_(True)
                # Separate leaves per path: the fused kernel folds the
                # inverse-RMS derivative into the value gradients, while
                # the eager reference derives it through autograd.
                seeded = [
                    torch.randn(rows, width, device=device) for _ in range(source_count)
                ]
                eager_values = [value.clone().requires_grad_(True) for value in seeded]
                triton_values = [value.clone().requires_grad_(True) for value in seeded]
                gradient = torch.randn(rows, width, device=device)

                expected = read(
                    sum(eager_values),
                    [summarize(value) for value in eager_values],
                )
                expected.backward(gradient)

                actual = source_count * depth_read(
                    [summarize(value) for value in triton_values],
                    weight,
                )
                actual.backward(gradient)

                torch.testing.assert_close(
                    expected.detach(), actual.detach(), rtol=1e-3, atol=1e-4
                )
                torch.testing.assert_close(
                    read.query.grad, weight.grad, rtol=1e-3, atol=1e-4
                )
                for eager_value, triton_value in zip(eager_values, triton_values):
                    torch.testing.assert_close(
                        eager_value.grad,
                        triton_value.grad,
                        rtol=1e-3,
                        atol=1e-4,
                    )


def stack_trace():
    def move(uci):
        return MOVE + UCI_MOVE_TO_IDX[uci]

    board = rules.Board()
    tokens = [BOARD, *encode_board(board.fen()).tolist()]
    root = tuple(range(len(tokens)))
    paths = [root[: t + 1] for t in root]
    reads, positions = set(), {}
    dictionary = MergeDictionary(
        [(move("d2d4"), move("d7d5")), (REPETITION, move("e7e5"))]
    )

    def token(name, atom, prefix, *, read=False):
        index = len(tokens)
        positions[name] = index
        tokens.append(atom)
        path = prefix if read else (*prefix, index)
        paths.append(path)
        if read:
            reads.add(index)
        return path

    token("depth", DEPTH, root, read=True)
    e4 = token("e4", move("e2e4"), root)
    board.push_uci("e2e4")
    e4 = token("board", BOARD, e4)
    for i, atom in enumerate(encode_board(board.fen()).tolist()[:-1]):
        e4 = token(f"board_{i}", atom, e4)
    token("board_move", dictionary.token_id(1), e4)
    token("back_after_board_move", BACK, e4, read=True)
    e5 = token("e5", move("e7e5"), e4)
    nf3 = token("nf3", move("g1f3"), e5)
    token("value", VALUE + 2, nf3)
    token("back_to_e5", BACK, e5, read=True)
    token("back_to_e4", BACK, e4, read=True)
    c5 = token("c5", move("c7c5"), e4)
    token("c5_value", VALUE + 3, c5)
    token("reset", RESET, root, read=True)
    for i in range(7):
        token(f"reset_{i}", RESET, root, read=True)
    d4_d5 = token("composite", dictionary.token_id(0), root)
    token("composite_value", VALUE + 4, d4_d5)
    token("back_to_d4", BACK, d4_d5, read=True)
    token("back_to_root", BACK, root, read=True)
    token("root_nf3", move("g1f3"), root)
    final = token("final", FINAL, root)
    decision = token("decision", move("e2e4"), final)
    evaluation = token("evaluation", VALUE + 5, decision)
    pv = token("pv_e5", move("e7e5"), evaluation)
    pv = token("pv_nf3", move("g1f3"), pv)
    token("end", END, pv)
    return torch.tensor(tokens), dictionary, paths, reads, positions


class StackTopologyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.ids, self.dictionary, self.paths, self.reads, self.positions = (
            stack_trace()
        )
        self.table = navigation_table(self.dictionary)

    def test_stack_kda_matches_chronological_active_paths_and_gradients(self):
        x = torch.randn(len(self.ids), 8)
        boundaries = [0, len(x)]
        plan = prepare_stack_kda(self.ids.tolist(), boundaries, self.table, x.device)
        for readout_gate in (False, True):
            with self.subTest(readout_gate=readout_gate):
                stack = KimiDeltaAttention(
                    8, 2, 1, stack_heads=2, readout_gate=readout_gate
                )
                chron = KimiDeltaAttention(8, 2, 1, readout_gate=readout_gate)
                chron.load_state_dict(stack.state_dict(), strict=True)
                actual = stack(x, stack.prepare(boundaries, x.device), stack_plan=plan)
                expected = self.chronological_kda(chron, x)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

                upstream = torch.randn_like(actual)
                actual.backward(upstream)
                expected.backward(upstream)
                for (name, param), reference in zip(
                    stack.named_parameters(), chron.parameters(), strict=True
                ):
                    torch.testing.assert_close(
                        param.grad,
                        reference.grad,
                        rtol=2e-4,
                        atol=2e-5,
                        msg=lambda message: f"{name}: {message}",
                    )

    def chronological_kda(self, chron, x):
        outputs = []
        for t, path in enumerate(self.paths):
            prefix = x[list(path)]
            cu = [0, len(prefix)]
            if t not in self.reads:
                outputs.append(chron(prefix, chron.prepare(cu, x.device))[-1:])
                continue
            _, (state, _) = chron.forward_cached(prefix, cu)
            sequence = torch.cat((prefix, x[t : t + 1]))
            vectors = chron._project(
                sequence, chron.prepare([0, len(sequence)], x.device)
            )
            q, *_ = chron._memory_inputs(vectors, sequence)
            q = q[-1:]
            # Zero decay and a zero write gate make ordinary KDA read the restored state.
            zero = torch.zeros_like(q)
            memory, _ = delta_attention(
                q,
                zero,
                zero,
                zero,
                zero[..., 0],
                chron.prepare([0, 1], x.device),
                cache=state,
                normalize_qk=chron.readout_gate is None,
            )
            outputs.append(chron._output(x[t : t + 1], memory))
        return torch.cat(outputs)

    def test_chunked_tree_gqa_matches_per_query_sdpa_gradients(self):
        root_only = self.ids[: self.positions["depth"]]
        offset = len(root_only)
        tokens = torch.cat((root_only, self.ids))
        paths = [list(range(t + 1)) for t in range(offset)]
        for t, path in enumerate(self.paths):
            active = [i + offset for i in path]
            paths.append([*active, t + offset] if t in self.reads else active)
        plan = prepare_tree_attention(
            tokens.tolist(), [0, offset, len(tokens)], self.table, tokens.device
        )

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                inputs = [
                    torch.randn(len(tokens), h, 4).to(dtype).requires_grad_()
                    for h in (8, 2, 2)
                ]
                q, k, v = [
                    tensor.detach().float().requires_grad_() for tensor in inputs
                ]
                with torch.autocast(
                    "cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
                ):
                    actual = tree_varlen_attention(*inputs, plan, query_chunk=4)
                expected = torch.cat(
                    [
                        F.scaled_dot_product_attention(
                            q[t : t + 1].transpose(0, 1),
                            k[active].repeat_interleave(4, dim=1).transpose(0, 1),
                            v[active].repeat_interleave(4, dim=1).transpose(0, 1),
                        ).transpose(0, 1)
                        for t, active in enumerate(paths)
                    ]
                )
                upstream = torch.randn_like(actual)
                actual_grads = torch.autograd.grad(actual, inputs, upstream)
                expected_grads = torch.autograd.grad(
                    expected, (q, k, v), upstream.float()
                )
                # The BF16 root receives rounded gradients from both attention calls.
                rtol, atol = (2e-5, 5e-6) if dtype == torch.float32 else (1e-2, 2e-2)
                for observed, reference in zip(
                    (actual, *actual_grads), (expected, *expected_grads), strict=True
                ):
                    torch.testing.assert_close(
                        observed.float(), reference, rtol=rtol, atol=atol
                    )

    @torch.no_grad()
    def test_tree_attention_matches_sdpa_and_ignores_popped_siblings(self):
        attention = CausalSelfAttention(24, 6, 3, tree_kv_heads=1)
        attention.o.weight.copy_(torch.eye(24))
        length = len(self.ids)
        q, k, v = (torch.randn(length, heads, 4) for heads in (6, 3, 3))
        plan = prepare_tree_attention(
            self.ids.tolist(), [0, length], self.table, q.device
        )
        prepared = attention.prepare([0, length], q.device)
        actual = attention.attend_projected(q, k, v, prepared, tree_plan=plan).view(
            length, 6, 4
        )

        for t, path in enumerate(self.paths):
            active = [*path, t] if t in self.reads else list(path)
            expected = F.scaled_dot_product_attention(
                q[t : t + 1, 4:].transpose(0, 1),
                k[active, 2:].repeat_interleave(2, dim=1).transpose(0, 1),
                v[active, 2:].repeat_interleave(2, dim=1).transpose(0, 1),
            )
            torch.testing.assert_close(
                actual[t, 4:], expected[:, 0], rtol=2e-6, atol=2e-6
            )
        expected_chron = F.scaled_dot_product_attention(
            q[:, :4].transpose(0, 1),
            k[:, :2].repeat_interleave(2, dim=1).transpose(0, 1),
            v[:, :2].repeat_interleave(2, dim=1).transpose(0, 1),
            is_causal=True,
        ).transpose(0, 1)
        torch.testing.assert_close(actual[:, :4], expected_chron)

        popped = [self.positions[name] for name in ("board_move", "e5", "nf3", "value")]
        later = [
            self.positions[name]
            for name in (
                "back_after_board_move",
                "back_to_e4",
                "c5",
                "reset",
                "composite",
                "final",
                "pv_e5",
            )
        ]
        changed_k, changed_v = k.clone(), v.clone()
        changed_k[popped] += 10
        changed_v[popped] -= 10
        changed = attention.attend_projected(
            q, changed_k, changed_v, prepared, tree_plan=plan
        ).view(length, 6, 4)
        torch.testing.assert_close(
            changed[later, 4:], actual[later, 4:], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(changed[later, :4], actual[later, :4]))

    @torch.no_grad()
    def test_topology_cached_packed_and_causal_model_execution(self):
        ids = self.ids
        length = len(ids)
        other = torch.tensor([3, 1, 4, BACK, FINAL])
        packed = torch.cat((ids, other))
        cu = [0, length, len(packed)]
        for stack_heads, tree_kv_heads in ((2, 0), (0, 1), (0, 2), (2, 1)):
            with self.subTest(stack_heads=stack_heads, tree_kv_heads=tree_kv_heads):
                combined = bool(stack_heads and tree_kv_heads)
                model = PonderaModel(
                    **{
                        **MODEL,
                        "vocab_size": CHESS_VOCAB_SIZE + len(self.dictionary),
                        "kda_stack_heads": stack_heads,
                        "kda_readout_gate": combined,
                        "kda_signed_beta": combined,
                        "segments": [
                            MODEL["segments"][0],
                            {
                                "repeat": 2,
                                "blocks": [
                                    "kda",
                                    {
                                        "attention": "softmax",
                                        "group_end": True,
                                        "tree_kv_heads": tree_kv_heads,
                                        "navigation": combined,
                                        "value_source": "token_embedding"
                                        if combined
                                        else "hidden",
                                    },
                                ],
                            },
                        ],
                    }
                ).eval()
                model.bind_tokenizer(self.dictionary)
                for read in model.navigation.values():
                    read.query.normal_(std=0.2)
                actual = model(packed, cu, host_tokens=packed.numpy())
                full = model(ids, [0, length])
                separate = torch.cat((full, model(other, [0, len(other)])))
                torch.testing.assert_close(actual, separate, rtol=2e-5, atol=4e-6)

                cut = self.positions["c5"]
                changed = packed.clone()
                changed[cut:length] = FINAL
                changed[length:] = VALUE
                altered = model(changed, cu)
                torch.testing.assert_close(
                    actual[:cut], altered[:cut], rtol=2e-5, atol=4e-6
                )
                changed[length:] = other
                torch.testing.assert_close(
                    actual[length:], model(changed, cu)[length:], rtol=0, atol=0
                )

                for start in (
                    1,
                    self.positions["board"] + 1,
                    self.positions["board_move"] + 1,
                    self.positions["composite"] + 1,
                ):
                    prefix, cache = model.forward_cached(ids[:start], [0, start])
                    steps = [prefix]
                    for index in range(start, length):
                        step, cache = model.forward_cached(
                            ids[index : index + 1],
                            [0, index + 1],
                            cache,
                            host_tokens=ids[index : index + 1].tolist(),
                        )
                        steps.append(step)
                    torch.testing.assert_close(
                        torch.cat(steps), full, rtol=3e-5, atol=1e-5
                    )

                pop = self.positions["back_to_d4"]
                _, cache = model.forward_cached(ids[:pop], [0, pop])
                model.forward_cached(ids[pop : pop + 1], [0, pop + 1], cache)
                alternative = torch.tensor([VALUE])
                from_saved, _ = model.forward_cached(alternative, [0, pop + 1], cache)
                alternative_full = model(
                    torch.cat((ids[:pop], alternative)), [0, pop + 1]
                )
                torch.testing.assert_close(
                    from_saved, alternative_full[-1:], rtol=3e-5, atol=5e-6
                )

    def test_topology_validation(self):
        config = {key: value for key, value in MODEL.items() if key != "vocab_size"}
        for heads in (-1, config["num_heads"] + 1, True):
            with self.subTest(kda_stack_heads=heads), self.assertRaises(ValueError):
                validate_model_config({**config, "kda_stack_heads": heads})
        for kind, tree_kv, kv_heads in (
            ("kda", 1, 2),
            ("softmax", -1, 2),
            ("softmax", True, 2),
            ("softmax", 3, 2),
            ("softmax", 2, 1),
        ):
            with (
                self.subTest(kind=kind, tree_kv_heads=tree_kv, kv_heads=kv_heads),
                self.assertRaises(ValueError),
            ):
                validate_model_config(
                    {
                        **config,
                        "num_kv_heads": kv_heads,
                        "segments": [
                            {"blocks": [{"attention": kind, "tree_kv_heads": tree_kv}]},
                        ],
                    }
                )

    def test_explicitly_disabled_options_match_omitted_options_bitwise(self):
        default = PonderaModel(**MODEL)
        segments = [
            {
                **segment,
                "blocks": [
                    (dict(attention=block) if isinstance(block, str) else block)
                    | {"tree_kv_heads": 0}
                    for block in segment["blocks"]
                ],
            }
            for segment in MODEL["segments"]
        ]
        disabled = PonderaModel(**{**MODEL, "segments": segments, "kda_stack_heads": 0})
        disabled.load_state_dict(default.state_dict(), strict=True)
        ids, cu = packed_ids()
        expected, actual = default(ids, cu), disabled(ids, cu)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.sum().backward()
        actual.sum().backward()
        for left, right in zip(
            default.parameters(), disabled.parameters(), strict=True
        ):
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)

    @torch.no_grad()
    def test_topology_internals_and_dashboard_metrics(self):
        model = PonderaModel(
            **{
                **MODEL,
                "vocab_size": CHESS_VOCAB_SIZE + len(self.dictionary),
                "kda_stack_heads": 2,
                "segments": [
                    MODEL["segments"][0],
                    {
                        "repeat": 2,
                        "blocks": [
                            "kda",
                            {
                                "attention": "softmax",
                                "group_end": True,
                                "tree_kv_heads": 1,
                            },
                        ],
                    },
                ],
            }
        ).eval()
        model.bind_tokenizer(self.dictionary)
        internals = Internals()
        attach(model, internals)
        try:
            model(self.ids, [0, len(self.ids)], host_tokens=self.ids.numpy())
        finally:
            detach(model)
        metrics = internals.report()
        for suffix in (
            "kda/lay01/pass1/stack_beta",
            "kda/lay01/pass1/chron_beta",
            "kda/lay01/pass1/stack_retention",
            "kda/lay01/pass1/chron_retention",
            "kda/lay01/pass1/stack_gate",
            "kda/lay01/pass1/chron_gate",
            "kda/lay01/pass1/stack_rms",
            "kda/lay01/pass1/chron_rms",
            "kda/lay01/pass1/stack_read_rms",
            "tree_attn/lay03/pass1/root_mass",
            "tree_attn/lay03/pass2/root_mass",
            "tree_attn/lay03/pass1/effective_keys",
            "tree_attn/lay03/pass1/max_prob",
            "tree_attn/lay03/pass1/tree_rms",
            "tree_attn/lay03/pass1/chron_rms",
        ):
            self.assertIn(suffix, metrics)
        self.assertGreaterEqual(metrics["tree_attn/lay03/pass1/root_mass"], 0.0)
        self.assertLessEqual(metrics["tree_attn/lay03/pass1/root_mass"], 1.0)
        self.assertGreaterEqual(metrics["tree_attn/lay03/pass1/effective_keys"], 1.0)
        panel = dashboard({"metrics": metrics})
        for key in (
            "internal/stack_kda/stack_gate",
            "internal/stack_kda/chron_gate",
            "internal/stack_kda/stack_retention",
            "internal/stack_kda/chron_retention",
            "internal/stack_kda/stack_read_rms",
            "internal/tree_attn/root_mass",
            "internal/tree_attn/effective_keys",
            "internal/tree_attn/max_prob",
            "internal/tree_attn/tree_rms",
            "internal/tree_attn/chron_rms",
        ):
            self.assertIn(key, panel)


class NPUAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec("torch_npu") is None:
            raise unittest.SkipTest("fused varlen needs torch_npu")
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise unittest.SkipTest("fused varlen needs an NPU")
        cls.device = torch.device("npu:0")
        torch.npu.set_device(cls.device)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(640)

    def test_fused_gqa_forward_gradients_and_isolation(self):
        cu = torch.tensor([0, 1, 4, 21, 150], dtype=torch.int32)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                rounded = [
                    torch.randn(150, heads, 64).to(dtype) for heads in (16, 4, 4)
                ]
                reference = [value.float().requires_grad_() for value in rounded]
                inputs = [value.to(self.device).requires_grad_() for value in rounded]
                gradient = torch.randn(150, 16, 64).to(dtype)
                # A cached mask first created in inference must also work in training.
                with torch.inference_mode():
                    varlen_attention(*inputs, cu)
                expected = eager_varlen_attention(*reference, cu)
                expected.backward(gradient.float())
                actual = varlen_attention(*inputs, cu)
                actual.backward(gradient.to(self.device))
                for measured, target in (
                    (actual, expected),
                    *((value.grad, ref.grad) for value, ref in zip(inputs, reference)),
                ):
                    difference = measured.detach().float().cpu() - target.detach()
                    self.assertLess(
                        (difference.norm() / target.detach().norm()).item(), 0.02
                    )

                with torch.no_grad():
                    changed = [value.detach().clone() for value in inputs]
                    changed[1][-1] += 10
                    changed[2][-1] -= 10
                    altered = varlen_attention(*changed, cu)
                    torch.testing.assert_close(
                        actual[:-1], altered[:-1], rtol=0, atol=0
                    )
                    changed = [value.detach().clone() for value in inputs]
                    changed[1][:21] += 10
                    changed[2][:21] -= 10
                    altered = varlen_attention(*changed, cu)
                    torch.testing.assert_close(
                        actual[21:], altered[21:], rtol=0, atol=0
                    )

    def test_document_split_preserves_outputs_and_value_gradients(self):
        # 1023 singleton documents, then lengths 3, 2, 1 across the split.
        cu = torch.tensor([*range(1024), 1026, 1028, 1029], dtype=torch.int32)
        q = torch.zeros(1029, 4, 64, dtype=torch.bfloat16, device=self.device)
        k = torch.zeros(1029, 2, 64, dtype=torch.bfloat16, device=self.device)
        v = torch.zeros_like(k)
        v[-6:] = torch.tensor([2, 4, 6, 8, 12, 20], device=self.device)[:, None, None]
        v.requires_grad_()
        actual = varlen_attention(q, k, v, cu)
        # Zero logits give uniform causal prefix averages within each document.
        expected = torch.zeros_like(q)
        expected[-6:] = torch.tensor([2, 3, 4, 8, 10, 20], device=self.device)[
            :, None, None
        ]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        # Each KV head serves two query heads; sum the causal averaging weights.
        expected_gradient = torch.full_like(v, 2)
        expected_gradient[-6:] = torch.tensor(
            [11 / 3, 5 / 3, 2 / 3, 3, 1, 2], device=self.device
        )[:, None, None]
        torch.testing.assert_close(v.grad, expected_gradient, rtol=0.01, atol=0.01)


@unittest.skipUnless(
    os.environ.get("TRITON_INTERPRET") == "1" or hasattr(torch, "npu"),
    "Triton interpreter or Ascend required",
)
class TrainingKernelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173)
        self.device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "npu"

    def compare(self, actual, expected, inputs, reference, tol):
        grad = torch.randn_like(expected)
        got = torch.autograd.grad(actual, inputs, grad.to(self.device))
        want = torch.autograd.grad(expected, reference, grad)
        for a, b in zip((actual, *got), (expected, *want), strict=True):
            err = (a.cpu().float() - b.float()).norm() / b.float().norm().clamp_min(
                1e-8
            )
            self.assertLess(err.item(), tol)

    def test_situ_glu(self):
        from pondera.models._gates_triton import SiTU

        # Interpreter casts truncate BF16. Check the math separately in FP32.
        for dtype, tol in [
            (torch.float32, 1e-5),
            (torch.bfloat16, 0.03 if self.device == "cpu" else 0.015),
        ]:
            ref = [
                torch.randn(7, 1456, dtype=dtype, requires_grad=True) for _ in range(2)
            ]
            args = [x.detach().to(self.device).requires_grad_() for x in ref]
            self.compare(SiTU.apply(*args), situ_glu(*ref), args, ref, tol)

    def test_loop_message(self):
        from pondera.models._gates_triton import loop_message
        from pondera.models.loop_message import LoopMessage

        ref = LoopMessage(704)
        torch.nn.init.normal_(ref.query)
        mod = copy.deepcopy(ref).to(self.device)
        xs = [torch.randn(7, 704, requires_grad=True) for _ in range(3)]
        args = [x.detach().to(self.device).requires_grad_() for x in xs]
        for mixed in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
                expected = ref(xs[0], tuple(map(summarize, xs[1:])))
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=mixed):
                actual = loop_message(mod, args[0], tuple(map(summarize, args[1:])))
            self.compare(
                actual,
                expected,
                [*args, *mod.parameters()],
                [*xs, *ref.parameters()],
                0.015 if mixed else 1e-4,
            )

    def test_gated_norm(self):
        from pondera.models._gates_triton import GatedNorm
        from pondera.models.softmax import RMSNorm

        norm = RMSNorm(88, eps=1e-5)
        torch.nn.init.normal_(norm.weight)
        for dtype, tol in [
            (torch.float32, 1e-5),
            (torch.bfloat16, 0.03 if self.device == "cpu" else 0.015),
        ]:
            x, g = [
                torch.randn(7, 8, 88, dtype=dtype, requires_grad=True) for _ in range(2)
            ]
            ref = [x, g, norm.weight]
            args = [v.detach().to(self.device).requires_grad_() for v in ref]
            self.compare(
                GatedNorm.apply(*args, norm.eps),
                (norm(x) * g.sigmoid()).to(dtype),
                args,
                ref,
                tol,
            )

    def test_depth_read(self):
        from pondera.models._depth_read_triton import depth_read

        read = DepthRead(704)
        torch.nn.init.normal_(read.query, std=0.04)
        values = [torch.randn(7, 704, requires_grad=True) for _ in range(6)]
        ref = [*values, read.query]
        args = [v.detach().to(self.device).requires_grad_() for v in ref]
        expected = read(sum(values), list(map(summarize, values)))
        actual = len(values) * depth_read(list(map(summarize, args[:-1])), args[-1])
        self.compare(actual, expected, args, ref, 1e-4)


if __name__ == "__main__":
    unittest.main()
