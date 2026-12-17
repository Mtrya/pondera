"""Delta-memory arithmetic, document isolation and cached/full equivalence."""

import unittest
from importlib.util import find_spec
from itertools import accumulate

import torch

from pondera.models.delta import (
    KimiDeltaAttention,
    _l2_normalize_fp32,
    delta_attention,
    delta_recurrent,
)
from pondera.models.memory import convolution_step
from pondera.models.navigation import BACK, BOARD, ENTER, RESET, ROOT
from pondera.models.stack_topology import prepare_stack_kda, prepare_stack_kda_prefill


def accelerator():
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    raise unittest.SkipTest("CUDA or Ascend required")


class DeltaTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(640)
        self.table = tuple(
            (i,) for i in range(max(ENTER, ROOT, BOARD, BACK, RESET) + 1)
        )

    def test_scalar_residual_write_and_value_gradient(self):
        q = k = torch.ones(3, 1, 1)
        v = torch.tensor([[[2.0]], [[4.0]], [[8.0]]], requires_grad=True)
        g = torch.full((3, 1, 1), -0.6931471805599453)
        beta = torch.full((3, 1), 0.5)
        output, state = delta_recurrent(q, k, v, g, beta)
        # Half decay followed by a half residual correction gives a 1/4 carry.
        torch.testing.assert_close(output.flatten(), torch.tensor([1.0, 2.25, 4.5625]))
        torch.testing.assert_close(state, torch.tensor([[[4.5625]]]))
        output.sum().backward()
        torch.testing.assert_close(
            v.grad.flatten(), torch.tensor([0.65625, 0.625, 0.5])
        )

    def test_channel_decay_keeps_the_other_key_channel(self):
        q = torch.tensor([[[1.4142135623730951, 0.0]], [[0.0, 1.4142135623730951]]])
        k = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        v = torch.tensor([[[2.0]], [[8.0]]])
        g = torch.tensor([[[-0.6931471805599453, 0.0]]] * 2)
        output, state = delta_recurrent(q, k, v, g, torch.full((2, 1), 0.5))
        # The first association halves while the orthogonal key writes four.
        torch.testing.assert_close(output.flatten(), torch.tensor([1.0, 4.0]))
        torch.testing.assert_close(state, torch.tensor([[[0.5], [4.0]]]))

    def test_branching_stack_against_independent_chronological_paths(self):
        # The first document pops a deep branch. The second repeatedly
        # returns to one root, sharing it across several groups of siblings.
        tokens = [ROOT] + [ENTER] * 10 + [BACK] * 10
        paths = [list(range(i + 1)) for i in range(11)]
        paths.extend(list(range(n)) for n in range(10, 0, -1))
        reads = set(range(11, 21))
        root = len(tokens)
        tokens.append(ROOT)
        paths.append([root])
        for _ in range(36):
            paths.extend(([root, len(tokens)], [root]))
            tokens.extend((ENTER, RESET))
            reads.add(len(tokens) - 1)
        plan = prepare_stack_kda(tokens, [0, root, len(tokens)], self.table, "cpu")
        for heads in (2, 4):
            attention = KimiDeltaAttention(16, 4, 2, stack_heads=heads)
            x = torch.randn(len(tokens), 16, requires_grad=True)
            vectors = [torch.randn_like(x, requires_grad=True) for _ in range(3)]
            inputs = tuple(z[:, -heads:] for z in attention._memory_inputs(vectors, x))
            actual, _ = attention._stack_memory(inputs, plan)
            q, k, v, g, beta = inputs
            q, k = (_l2_normalize_fp32(z) for z in (q, k))
            outputs = []
            for t, path in enumerate(paths):
                indices = path + [t] if t in reads else path
                b = beta[indices]
                decay = g[indices]
                if t in reads:
                    # A zero write and unit retention leave the restored path unchanged.
                    b[-1] = 0
                    decay[-1] = 0
                outputs.append(
                    delta_recurrent(q[indices], k[indices], v[indices], decay, b)[0][-1]
                )
            expected = torch.stack(outputs)
            self.check_stack_gradients(actual, expected, inputs)

    def check_stack_gradients(self, actual, expected, inputs):
        upstream = torch.randn_like(actual)
        observed = torch.autograd.grad(actual, inputs, upstream, retain_graph=True)
        reference = torch.autograd.grad(expected, inputs, upstream)
        for a, b in zip((actual, *observed), (expected, *reference), strict=True):
            tol = 0.02 if actual.dtype == torch.bfloat16 else 1e-4
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)

    def test_cached_bf16_convolution_keeps_small_differences(self):
        # (1 + 2^-7)^2 - (1 + 2^-6) = 2^-14 before SiLU.
        window = torch.tensor(
            [[0], [0], [1 + 2**-7], [1 + 2**-6]], dtype=torch.bfloat16
        )
        weight = torch.tensor([[[0, 0, 1 + 2**-7, -1]]], dtype=torch.bfloat16)
        result, _ = convolution_step(window[-1:], weight, window[:-1])
        expected = torch.nn.functional.silu(torch.tensor([[2**-14]])).bfloat16()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_stack_unbranched_documents_and_extreme_decay(self):
        self.check_unbranched("cpu")

    def test_accelerator_stack_gradients(self):
        self.check_unbranched(accelerator())

    def check_unbranched(self, device):
        for lengths, d, dtype in (
            ((3, 2), 88, torch.float32),
            ((4,), 88, torch.bfloat16),
            ((4, 3), 64, torch.bfloat16),
            ((35,), 5, torch.float32),
        ):
            n = sum(lengths)
            boundaries = [0, *accumulate(lengths)]
            plan = prepare_stack_kda([BOARD] * n, boundaries, self.table, device)
            attention = KimiDeltaAttention(d * 2, 2, 1, stack_heads=2)
            q, k, v = [
                torch.randn(n, 2, d, dtype=dtype, requires_grad=True) for _ in range(3)
            ]
            g = -torch.rand(n, 2, d)
            g[1, :, ::2] = -1000
            beta = torch.rand(n, 2, requires_grad=True)
            inputs = q, k, v, g.requires_grad_(), beta
            actual, _ = attention._stack_memory(
                tuple(z.to(device) for z in inputs), plan
            )
            q, k = (_l2_normalize_fp32(z).to(dtype) for z in (q, k))
            expected = torch.cat(
                [
                    delta_recurrent(q[a:b], k[a:b], v[a:b], g[a:b], beta[a:b])[0]
                    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
                ]
            ).to(dtype)
            self.check_stack_gradients(actual.cpu(), expected, inputs)

    @torch.no_grad()
    def test_bf16_stack_write_matches_prefill_state(self):
        device = accelerator()
        if find_spec("fla") is None:
            self.skipTest("Fused recurrent KDA requires FLA")
        attention = KimiDeltaAttention(88, 1, 1, stack_heads=1)
        key = torch.zeros(1, 1, 88, device=device, dtype=torch.bfloat16)
        key[..., :2] = 1
        inputs = (
            key,
            key,
            torch.ones_like(key),
            torch.zeros_like(key).float(),
            torch.ones(1, 1, device=device),
        )
        plan, _, _ = prepare_stack_kda_prefill([ROOT], self.table, device)
        _, prefill = attention._stack_memory(inputs, plan, save=True)
        _, step = delta_attention(
            *inputs,
            attention.prepare([0, 1], device),
            output_final_state=True,
            stack_step=True,
        )
        torch.testing.assert_close(step, prefill, atol=0, rtol=0)

    def test_prefill_retains_active_states_and_their_gradients(self):
        tokens = [ROOT, ENTER, ENTER, BACK, ENTER]
        plan, _, retained = prepare_stack_kda_prefill(tokens, self.table, "cpu")
        attention = KimiDeltaAttention(8, 2, 1, stack_heads=2)
        q, k, v = (torch.randn(5, 2, 4, requires_grad=True) for _ in range(3))
        g = (-torch.rand_like(v)).requires_grad_()
        beta = torch.rand(5, 2, requires_grad=True)
        inputs = q, k, v, g, beta
        _, bank = attention._stack_memory(inputs, plan, save=True)
        slots = dict(retained)
        paths = ([0], [0, 1], [0, 1, 4])
        self.assertEqual(set(slots), {0, 1, 4})
        actual = torch.stack([bank[slots[path[-1]]] for path in paths])
        q, k = (_l2_normalize_fp32(z) for z in (q, k))
        expected = torch.stack(
            [
                delta_recurrent(q[path], k[path], v[path], g[path], beta[path])[1]
                for path in paths
            ]
        )
        self.check_stack_gradients(actual, expected, inputs[1:])

    def test_chunk_kda_packed(self):
        import os

        from pondera.models.memory import prepare_chunks

        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else accelerator()
        if device == "cuda":
            self.skipTest("Ascend or Triton interpreter required")
        from pondera.models._chunk_kda_triton import chunk_kda

        torch.manual_seed(640)
        torch.set_num_threads(1)
        boundaries = [0, 1, 24, 88, 159]
        shape = (boundaries[-1], 2, 64)
        q, k, v = [torch.randn(shape).bfloat16().float() for _ in range(3)]
        g = -torch.rand(shape) * 0.15
        g[28, 0, 0] = -150
        b = torch.rand(shape[:2])
        args = [t.requires_grad_() for t in (q, k, v, g, b)]
        dy = torch.randn(shape).bfloat16()
        norm = [_l2_normalize_fp32(x) for x in (q, k)]
        y = torch.cat(
            [
                delta_recurrent(*(x[a:z] for x in (*norm, v, g, b)))[0]
                for a, z in zip(boundaries, boundaries[1:])
            ]
        )
        refs = (y, *torch.autograd.grad(y, args, dy.float()))
        meta = prepare_chunks(torch.tensor(boundaries), device)
        xs = [
            t.detach()
            .to(device, torch.bfloat16 if i < 3 else torch.float32)
            .requires_grad_()
            for i, t in enumerate(args)
        ]

        def run(keep):
            out = chunk_kda(*xs, meta, keep)
            return (out.detach(), *torch.autograd.grad(out, xs, dy.to(device)))

        values = run(True)
        for i, (x, ref, again) in enumerate(zip(values, refs, run(False), strict=True)):
            self.assertTrue(torch.equal(x, again))
            error = (x.float().cpu() - ref).norm() / ref.norm()
            self.assertLess(error, 0.01 if i == 0 else 0.015)
