"""Model invariants for causality, shared execution, and packed/cached parity."""

import math
import unittest
from importlib.util import find_spec

import torch

from pondera.models import PonderaModel
from pondera.models.block_attn_res import DepthRead, summarize
from pondera.models.internals import Internals, attach, detach
from pondera.models.softmax import (
    CausalSelfAttention,
    eager_varlen_attention,
    situ_glu,
    varlen_attention,
)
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


NEW_LOOP_MODES = (
    "carry_forward",
    "carry_forward_modulated",
    "loopres",
    "gated_message",
)

# Prelude, a looped core of four blocks, and a coda. The core closes a group
# after its second block so LoopRes exercises both of its update keys.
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


def loop_config(loop_mode=None, repeat=2, block_attn_res=True):
    """Settings for a tiny model whose middle segment runs ``repeat`` times."""
    segments = [
        dict(LOOP_SEGMENTS[0]),
        {**LOOP_SEGMENTS[1], "repeat": repeat},
        dict(LOOP_SEGMENTS[2]),
    ]
    config = dict(
        segments=segments,
        block_attn_res=block_attn_res,
        hidden_size=32,
        intermediate_size=48,
        num_heads=4,
        num_kv_heads=2,
        vocab_size=61,
    )
    if loop_mode is not None:
        config["loop_mode"] = loop_mode
    return config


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
        split.load_state_dict(grouped.state_dict())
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

    def test_uniform_depth_attention_preserves_the_one_pass_function(self):
        model = PonderaModel(**MODEL).eval()
        ids, cu = packed_ids()
        with torch.inference_mode():
            repeated = model(ids, cu)
            model.override_repetitions(1)
            torch.testing.assert_close(repeated, model(ids, cu), rtol=1e-5, atol=2e-6)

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


class LoopVariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def routed_model(self, loop_mode, repeat, block_attn_res=True, seed=13):
        """A fresh training-mode model whose depth reads route actively."""
        torch.manual_seed(seed)
        model = PonderaModel(**loop_config(loop_mode, repeat, block_attn_res)).train()
        with torch.no_grad():
            for read in model.depth_reads:
                read.query.normal_(std=0.15)
            if model.loop_exit_reads is not None:
                for read in model.loop_exit_reads.values():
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

    def test_new_loop_modes_match_non_looped_baseline_at_repeat_one(self):
        torch.manual_seed(11)
        ids, cu = packed_ids()
        labels = torch.randint(0, 61, ids.shape)
        for loop_mode in NEW_LOOP_MODES:
            with self.subTest(loop_mode=loop_mode):
                torch.manual_seed(11)
                baseline = PonderaModel(**loop_config(repeat=1)).train()
                torch.manual_seed(11)
                looped = PonderaModel(**loop_config(loop_mode, repeat=1)).train()
                expected_state = baseline.state_dict()
                observed_state = looped.state_dict()
                self.assertEqual(list(expected_state), list(observed_state))
                for key, tensor in expected_state.items():
                    self.assertEqual(tensor.shape, observed_state[key].shape)
                looped.load_state_dict(expected_state)
                expected_logits = baseline(ids, cu)
                observed_logits = looped(ids, cu)
                torch.testing.assert_close(
                    expected_logits, observed_logits, rtol=0, atol=0
                )
                torch.nn.functional.cross_entropy(expected_logits, labels).backward()
                torch.nn.functional.cross_entropy(observed_logits, labels).backward()
                for expected, observed in zip(
                    baseline.parameters(), looped.parameters()
                ):
                    torch.testing.assert_close(
                        expected.grad, observed.grad, rtol=0, atol=0
                    )

    def test_new_loop_modes_have_nonzero_step_zero_gradients_on_every_pass(self):
        last_block = (
            len(LOOP_SEGMENTS[0]["blocks"]) + len(LOOP_SEGMENTS[1]["blocks"]) - 1
        )
        cases = [(mode, True) for mode in NEW_LOOP_MODES]
        cases += [(mode, False) for mode in NEW_LOOP_MODES if mode != "loopres"]
        for loop_mode, block_attn_res in cases:
            with self.subTest(loop_mode=loop_mode, block_attn_res=block_attn_res):
                torch.manual_seed(12)
                model = PonderaModel(
                    **loop_config(loop_mode, repeat=3, block_attn_res=block_attn_res)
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

    def test_new_loop_modes_causality_packed_cached_and_checkpointing(self):
        cases = [(mode, True) for mode in NEW_LOOP_MODES]
        cases += [(mode, False) for mode in NEW_LOOP_MODES if mode != "loopres"]
        for repeat in (2, 3):
            for loop_mode, block_attn_res in cases:
                with self.subTest(
                    loop_mode=loop_mode, repeat=repeat, block_attn_res=block_attn_res
                ):
                    model = self.routed_model(loop_mode, repeat, block_attn_res)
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
                    self.check_activation_checkpointing(
                        loop_mode, repeat, block_attn_res, ids, cu
                    )

    def check_activation_checkpointing(
        self, loop_mode, repeat, block_attn_res, ids, cu
    ):
        labels = torch.randint(0, 61, ids.shape)
        original = self.routed_model(loop_mode, repeat, block_attn_res)
        recomputed = self.routed_model(loop_mode, repeat, block_attn_res)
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

    def test_new_loop_modes_override_repetitions_and_internals(self):
        torch.manual_seed(14)
        ids, cu = packed_ids()
        cases = (
            ("carry_forward", 3, (1, 2), 4),
            ("carry_forward_modulated", 3, (1, 2), 4),
            ("loopres", 3, (1, 2), 4),
            ("gated_message", 2, (1, 3), None),
        )
        for loop_mode, trained, overrides, invalid in cases:
            with self.subTest(loop_mode=loop_mode):
                model = self.routed_model(loop_mode, trained, seed=14).eval()
                for repetitions in overrides:
                    model.override_repetitions(repetitions)
                    with torch.no_grad():
                        full = model(ids, cu)
                        steps = self.decode_steps(model, ids, cu)
                    torch.testing.assert_close(full, steps, rtol=1e-3, atol=1e-4)
                if invalid is not None:
                    with self.assertRaises(ValueError):
                        model.override_repetitions(invalid)
                internals_model = self.routed_model(loop_mode, 2, seed=14).eval()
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
    def test_triton_depth_read_matches_eager_for_extended_sources_and_bias(self):
        from pondera.models._depth_read_triton import depth_read

        torch.manual_seed(15)
        device = torch.device("cuda")
        rows, width = 13, 32
        for source_count in (2, 7, 9, 12, 13, 17, 25):
            for with_bias in (False, True):
                for residual_is_sum in (False, True):
                    with self.subTest(
                        sources=source_count,
                        bias=with_bias,
                        residual=residual_is_sum,
                    ):
                        read = DepthRead(width).to(device)
                        weight = torch.randn(width, device=device)
                        with torch.no_grad():
                            read.query.copy_(weight)
                        weight = weight.requires_grad_(True)
                        # Separate leaves per path: the fused kernel folds the
                        # inverse-RMS derivative into the value gradients, while
                        # the eager reference derives it through autograd.
                        seeded = [
                            torch.randn(rows, width, device=device)
                            for _ in range(source_count)
                        ]
                        eager_values = [
                            value.clone().requires_grad_(True) for value in seeded
                        ]
                        triton_values = [
                            value.clone().requires_grad_(True) for value in seeded
                        ]
                        eager_bias = (
                            torch.randn(source_count, device=device, requires_grad=True)
                            if with_bias
                            else None
                        )
                        triton_bias = (
                            eager_bias.detach().clone().requires_grad_(True)
                            if with_bias
                            else None
                        )
                        gradient = torch.randn(rows, width, device=device)

                        residual = sum(eager_values) if residual_is_sum else None
                        expected = read(
                            residual,
                            [summarize(value) for value in eager_values],
                            bias=eager_bias,
                        )
                        expected.backward(gradient)

                        actual = depth_read(
                            [summarize(value) for value in triton_values],
                            weight,
                            triton_bias,
                        )
                        if residual_is_sum:
                            actual = source_count * actual
                        actual.backward(gradient)

                        torch.testing.assert_close(
                            expected.detach(), actual.detach(), rtol=1e-3, atol=1e-4
                        )
                        torch.testing.assert_close(
                            read.query.grad, weight.grad, rtol=1e-3, atol=1e-4
                        )
                        for eager_value, triton_value in zip(
                            eager_values, triton_values
                        ):
                            torch.testing.assert_close(
                                eager_value.grad,
                                triton_value.grad,
                                rtol=1e-3,
                                atol=1e-4,
                            )
                        if with_bias:
                            torch.testing.assert_close(
                                eager_bias.grad,
                                triton_bias.grad,
                                rtol=1e-3,
                                atol=1e-4,
                            )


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


if __name__ == "__main__":
    unittest.main()
