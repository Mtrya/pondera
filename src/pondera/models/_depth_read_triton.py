"""Gather and differentiate token-local depth attention without stacking sources."""

import torch
import triton
import triton.language as tl

MAX_SOURCES = 12


@triton.jit
def _forward(
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    v8,
    v9,
    v10,
    v11,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    weight,
    output,
    normalizer,
    rows,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SOURCE_COUNT: tl.constexpr,
):
    values = (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    inverse_rms = (r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11)
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_WIDTH)
    offset = row[:, None] * WIDTH + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < WIDTH)
    query = tl.load(weight + col, col < WIDTH, 0)
    maximum = tl.full((BLOCK_ROWS,), float("-inf"), tl.float32)
    denominator = tl.full((BLOCK_ROWS,), 0, tl.float32)
    numerator = tl.full((BLOCK_ROWS, BLOCK_WIDTH), 0, tl.float32)

    for source in tl.static_range(SOURCE_COUNT):
        value = tl.load(values[source] + offset, valid, 0)
        inverse = tl.load(inverse_rms[source] + row, row < rows, 0)
        score = tl.sum(value * query[None, :], 1) * inverse
        updated_maximum = tl.maximum(maximum, score)
        previous = tl.exp(maximum - updated_maximum)
        current = tl.exp(score - updated_maximum)
        denominator = denominator * previous + current
        numerator = numerator * previous[:, None] + value * current[:, None]
        maximum = updated_maximum

    tl.store(output + offset, numerator / denominator[:, None], valid)
    tl.store(normalizer + row, tl.log(denominator) + maximum, row < rows)


@triton.jit
def _backward(
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    v8,
    v9,
    v10,
    v11,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    weight,
    output,
    normalizer,
    grad_output,
    grad_lse,
    g0,
    g1,
    g2,
    g3,
    g4,
    g5,
    g6,
    g7,
    g8,
    g9,
    g10,
    g11,
    grad_weight_tiles,
    rows,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    TILES_PER_PROGRAM: tl.constexpr,
    SOURCE_COUNT: tl.constexpr,
    HAS_GRAD_LSE: tl.constexpr,
):
    values = (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    inverse_rms = (r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11)
    grad_values = (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11)
    program = tl.program_id(0)
    col = tl.arange(0, BLOCK_WIDTH)
    query = tl.load(weight + col, col < WIDTH, 0)
    query_grad = tl.full((BLOCK_ROWS, BLOCK_WIDTH), 0, tl.float32)
    for tile in range(TILES_PER_PROGRAM):
        row = (program * TILES_PER_PROGRAM + tile) * BLOCK_ROWS + tl.arange(
            0, BLOCK_ROWS
        )
        offset = row[:, None] * WIDTH + col[None, :]
        valid = (row[:, None] < rows) & (col[None, :] < WIDTH)
        out = tl.load(output + offset, valid, 0)
        grad = tl.load(grad_output + offset, valid, 0)
        log_normalizer = tl.load(normalizer + row, row < rows, 0)
        grad_center = tl.sum(grad * out, 1)
        lse_grad = tl.load(grad_lse + row, row < rows, 0) if HAS_GRAD_LSE else 0
        for source in tl.static_range(SOURCE_COUNT):
            value = tl.load(values[source] + offset, valid, 0)
            inverse = tl.load(inverse_rms[source] + row, row < rows, 0)
            dot = tl.sum(value * query[None, :], 1)
            probability = tl.exp(dot * inverse - log_normalizer)
            score_grad = probability * (
                tl.sum(grad * value, 1) - grad_center + lse_grad
            )
            dot_grad = score_grad * inverse
            norm_grad = -(dot_grad * dot * inverse * inverse) / WIDTH
            value_grad = (
                probability[:, None] * grad
                + dot_grad[:, None] * query[None, :]
                + norm_grad[:, None] * value
            )
            tl.store(grad_values[source] + offset, value_grad, valid)
            query_grad += dot_grad[:, None] * value

    tl.store(
        grad_weight_tiles + program * WIDTH + col, tl.sum(query_grad, 0), col < WIDTH
    )


def _pointers(tensors):
    # The Ascend launcher accepts individual tensor arguments.
    return (*tensors, *((tensors[0],) * (MAX_SOURCES - len(tensors))))


class _DepthRead(torch.autograd.Function):
    return_lse = False

    @classmethod
    def forward(cls, ctx, weight, *inputs):
        source_count = len(inputs) // 2
        values, inverse_rms = inputs[:source_count], inputs[source_count:]
        output = torch.empty_like(values[0])
        rows, width = output.shape
        normalizer = output.new_empty(rows)
        block_rows = 4
        _forward[(triton.cdiv(rows, block_rows),)](
            *_pointers(values),
            *_pointers(inverse_rms),
            weight,
            output,
            normalizer,
            rows,
            width,
            width
            if output.device.type == "npu" and width == 704
            else triton.next_power_of_2(width),
            block_rows,
            source_count,
        )
        ctx.save_for_backward(weight, output, normalizer, *inputs)
        ctx.source_count = source_count
        return (output, normalizer) if cls.return_lse else output

    @staticmethod
    def backward(ctx, grad_output, grad_lse=None):
        weight, output, normalizer, *inputs = ctx.saved_tensors
        source_count = ctx.source_count
        values, inverse_rms = tuple(inputs[:source_count]), tuple(inputs[source_count:])
        rows, width = output.shape
        block_rows, tiles_per_program = 4, 8
        programs = triton.cdiv(rows, block_rows * tiles_per_program)
        grad_values = tuple(torch.empty_like(value) for value in values)
        grad_weight_tiles = output.new_empty((programs, width))
        _backward[(programs,)](
            *_pointers(values),
            *_pointers(inverse_rms),
            weight,
            output,
            normalizer,
            grad_output.contiguous(),
            grad_lse.contiguous() if grad_lse is not None else weight,
            *_pointers(grad_values),
            grad_weight_tiles,
            rows,
            width,
            width
            if output.device.type == "npu" and width == 704
            else triton.next_power_of_2(width),
            block_rows,
            tiles_per_program,
            source_count,
            grad_lse is not None,
        )
        # The fused value gradient already includes the derivative through inverse_rms.
        return (
            grad_weight_tiles.sum(0).view_as(weight),
            *grad_values,
            *((None,) * source_count),
        )


class _DepthReadChunk(_DepthRead):
    return_lse = True


def depth_read(sources, weight):
    """Read contiguous FP32 values with tokenwise inverse RMS."""
    source_count = len(sources)
    if source_count == 0:
        raise ValueError("Fused depth read requires at least one source")
    values, inverse_rms = zip(*sources, strict=True)
    if source_count <= MAX_SOURCES:
        return _DepthRead.apply(weight, *values, *inverse_rms)

    outputs, lses = [], []
    for start in range(0, source_count, MAX_SOURCES):
        chunk = slice(start, start + MAX_SOURCES)
        output, lse = _DepthReadChunk.apply(
            weight,
            *values[chunk],
            *inverse_rms[chunk],
        )
        outputs.append(output)
        lses.append(lse)
    weights = torch.stack(lses, dim=-1).softmax(dim=-1)
    return sum(
        output * probability.unsqueeze(-1)
        for output, probability in zip(outputs, weights.unbind(-1), strict=True)
    )
