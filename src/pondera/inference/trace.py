"""Architecture-independent autoregressive generation, streaming, and checkpoint IO."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from pondera.chess import _rules as rules
from pondera.chess.codec import decode_value_token, encode_root_board
from pondera.chess.merge import MergeDictionary, MergeDictionaryError, decode
from pondera.chess.symmetry import reflect_uci
from pondera.chess.vocabulary import (
    CHESS_VOCAB_SIZE,
    END,
    FINAL,
    IDX_TO_UCI_MOVE,
    MATE_LOSS,
    MATE_WIN,
    MOVE,
    PAD,
    UCI_MOVE_TO_IDX,
    VALUE,
    VALUE_BINS,
)
from pondera.data.trace import TRACE_GRAMMAR_VERSION
from pondera.models import PonderaModel
from pondera.models.decode import StaticDecoder

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
TOKENIZER_FILE = "tokenizer.json"


@dataclass
class Answer:
    final_found: bool = False
    end_found: bool = False
    format_valid: bool = False
    move_legal: bool = False
    pv_legal: bool = False
    decision: str | None = None
    value_bin: int | None = None
    value: float | None = None
    mate_distance: int | None = None
    pv: list[str] = field(default_factory=list)
    legal_pv_plies: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def valid(self):
        return self.format_valid and self.move_legal and self.pv_legal


def parse_answer(tokens, dictionary, fen, repetition=1):
    """Parse expanded atoms; the reasoning before FINAL is deliberately opaque.

    No canonical tokenization is required. A composite may cross value/PV or
    decision/value boundaries. PV moves follow the decision, in the root frame.
    """
    answer = Answer()
    try:
        atoms = decode(tokens, dictionary).tolist()
    except (MergeDictionaryError, IndexError):
        answer.errors.append("invalid_token_id")
        return answer
    finals = [index for index, atom in enumerate(atoms) if atom == FINAL]
    answer.final_found = bool(finals)
    answer.end_found = END in atoms
    if not finals:
        answer.errors.append("missing_final")
        return answer
    if len(finals) != 1:
        answer.errors.append("multiple_final")
        return answer
    suffix = atoms[finals[0] + 1 :]
    end_after_final = END in suffix
    if not end_after_final:
        answer.errors.append("missing_end")
    elif suffix[-1] != END or suffix.count(END) != 1:
        answer.errors.append("trailing_after_end")
    body = suffix[: suffix.index(END)] if end_after_final else suffix
    if not body or not MOVE <= body[0] < VALUE:
        answer.errors.append("missing_decision")
        return answer
    board = rules.Board(fen)
    mirrored = board.turn == rules.BLACK

    def move_name(atom):
        move = IDX_TO_UCI_MOVE[atom - MOVE]
        return reflect_uci(move) if mirrored and move != "<claim_draw>" else move

    answer.decision = move_name(body[0])
    claim = answer.decision == "<claim_draw>"
    answer.move_legal = (
        not board.is_game_over()
        and repetition < 5
        and (
            repetition >= 3 or board.halfmove_clock >= 100
            if claim
            else board.is_legal(rules.Move.from_uci(answer.decision))
        )
    )
    if not answer.move_legal:
        answer.errors.append("illegal_decision")
    if len(body) < 2 or not VALUE <= body[1] < MATE_WIN:
        answer.errors.append("missing_value")
        return answer
    answer.value_bin = body[1] - VALUE
    answer.value = decode_value_token(body[1])
    position = 2
    if position < len(body) and MATE_WIN <= body[position] < PAD:
        atom = body[position]
        win = atom < MATE_LOSS
        answer.mate_distance = atom - MATE_WIN if win else -(atom - MATE_LOSS)
        if answer.value_bin != (VALUE_BINS - 1 if win else 0):
            answer.errors.append("mate_value_mismatch")
        position += 1
    for atom in body[position:]:
        if not MOVE <= atom < VALUE or IDX_TO_UCI_MOVE[atom - MOVE] == "<claim_draw>":
            answer.errors.append("invalid_pv_token")
            return answer
        answer.pv.append(move_name(atom))
    answer.format_valid = not any(
        error != "illegal_decision" for error in answer.errors
    )
    if claim:
        answer.pv_legal = answer.move_legal and not answer.pv
        if answer.pv:
            answer.format_valid = False
            answer.errors.append("claim_with_pv")
        return answer
    if not answer.move_legal:
        return answer
    board.push_uci(answer.decision)
    for move in answer.pv:
        parsed = rules.Move.from_uci(move)
        if board.is_game_over() or not board.is_legal(parsed):
            answer.errors.append("illegal_pv")
            return answer
        board.push(parsed)
        answer.legal_pv_plies += 1
    answer.pv_legal = True
    return answer


def legal_root_move_tokens(fen) -> list[int]:
    """Return canonical vocabulary token ids for all legal board moves at ``fen``."""
    position = rules.Board(fen)
    tokens = []
    for move in position.legal_moves:
        uci = move.uci()
        framed = reflect_uci(uci) if not position.turn else uci
        if framed in UCI_MOVE_TO_IDX:
            tokens.append(MOVE + UCI_MOVE_TO_IDX[framed])
    if not tokens:
        raise ValueError("No legal move has a vocabulary token")
    return sorted(tokens)


def _sample_token(
    logits, *, temperature=0.0, top_p=1.0, generator=None, allowed_tokens=None
) -> int:
    if temperature < 0.0:
        raise ValueError("Require nonnegative temperature")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("Require top_p in (0, 1]")
    if allowed_tokens is not None:
        index = torch.tensor(allowed_tokens, dtype=torch.long, device=logits.device)
        subset = logits[index]
        chosen = _sample_token(
            subset, temperature=temperature, top_p=top_p, generator=generator
        )
        return allowed_tokens[chosen]
    if temperature == 0.0:
        return int(logits.argmax())
    scaled = logits.float().cpu() / temperature
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        keep = (cumulative - probs) < top_p
        keep[0] = True
        filtered = probs.where(keep, torch.zeros_like(probs))
        filtered = filtered / filtered.sum()
        picked = int(torch.multinomial(filtered, 1, generator=generator).item())
        return int(sorted_indices[picked].item())
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


@dataclass
class Generation:
    tokens: list[int]
    answer: Answer
    reasoning_tokens: int
    answer_tokens: int
    generated_tokens: int
    forced_final: bool
    stop: str
    seconds: float
    expanded_atoms: int


@dataclass(frozen=True)
class StreamStep:
    token: int
    atoms: tuple[int, ...]
    phase: str
    forced: bool
    reasoning_tokens: int
    answer_tokens: int
    done: bool = False
    generation: Generation | None = None


@dataclass
class _DecodeState:
    caches: tuple | None = None
    consumed: int = 0
    max_total_tokens: int | None = None


@dataclass
class Predictor:
    model: torch.nn.Module
    dictionary: MergeDictionary
    metadata: dict
    _decoder: StaticDecoder | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_pretrained(cls, source, device="cpu", *, revision=None):
        """Load a predictor from a local checkpoint, export directory, or HF repo id."""
        return load_checkpoint(source, device=device, revision=revision)

    def enable_fast_decode(
        self,
        *,
        dtype: torch.dtype | None = None,
        max_seq_len: int = 2048,
        max_slots: int = 128,
        cudagraph: bool = True,
    ):
        """Attach a fused static-buffer single-token decoder to this predictor."""
        self.model.eval()
        decoder = StaticDecoder(
            self.model, dtype=dtype, max_seq_len=max_seq_len, max_slots=max_slots
        )
        if cudagraph and decoder.device.type == "cuda":
            decoder.compile(mode=None, cudagraph=True)
        self._decoder = decoder
        return self

    def _next_logits(self, prefix, tokens, state):
        context = prefix + tokens
        if self._decoder is not None:
            if state.consumed == 0 or len(context) <= state.consumed:
                logits = self._decoder.prefill(
                    context, max_total_tokens=state.max_total_tokens
                )
                state.consumed = len(context)
                return logits
            logits = None
            while state.consumed < len(context):
                logits = self._decoder.step(context[state.consumed])
                state.consumed += 1
            return logits
        device = next(self.model.parameters()).device
        if state.caches is None or len(context) <= state.consumed:
            ids = torch.tensor(context, dtype=torch.long, device=device)
            offsets = torch.tensor([0, len(context)], dtype=torch.int32)
            logits, state.caches = self.model.forward_cached(
                ids, offsets, None, host_tokens=context
            )
            state.consumed = len(context)
            return logits[-1]
        # Cached attention advances one token per call; when FINAL is inserted
        # after the last sampled token, step through the two unseen tokens
        # incrementally instead of discarding the entire prefix cache.
        logits = None
        while state.consumed < len(context):
            token = [context[state.consumed]]
            ids = torch.tensor(token, dtype=torch.long, device=device)
            offsets = torch.tensor([0, state.consumed + 1], dtype=torch.int32)
            logits, state.caches = self.model.forward_cached(
                ids, offsets, state.caches, host_tokens=token
            )
            state.consumed += 1
        return logits[-1]

    def _expand(self, token: int) -> tuple[int, ...]:
        if token >= CHESS_VOCAB_SIZE:
            return self.dictionary.expansion(token)
        return (token,)

    def _step(
        self,
        prefix,
        tokens,
        state,
        *,
        temperature=0.0,
        top_p=1.0,
        generator=None,
        allowed_tokens=None,
    ):
        logits = self._next_logits(prefix, tokens, state)
        token = _sample_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            generator=generator,
            allowed_tokens=allowed_tokens,
        )
        tokens.append(token)
        return token, self._expand(token)

    def _make_generator(self, temperature, seed):
        if temperature == 0.0 or seed is None:
            return None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        return generator

    @torch.inference_mode()
    def decision_logits(
        self,
        fen,
        repetition=1,
        *,
        reasoning_tokens=0,
        temperature=0.0,
        top_p=1.0,
        seed=None,
    ):
        """Return the root-decision logits after generating a reasoning prefix."""
        if reasoning_tokens < 0:
            raise ValueError("Require nonnegative reasoning tokens")
        if temperature < 0.0:
            raise ValueError("Require nonnegative temperature")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("Require top_p in (0, 1]")
        self.model.eval()
        prefix = encode_root_board(fen, repetition).tolist()
        tokens = []
        state = _DecodeState(max_total_tokens=len(prefix) + reasoning_tokens + 4)
        generator = self._make_generator(temperature, seed)
        stop = "answer_budget"
        forced = True
        for _ in range(reasoning_tokens):
            _, expanded = self._step(
                prefix,
                tokens,
                state,
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            if FINAL in expanded:
                forced = False
                stop = "end" if END in expanded else "answer_budget"
                break
            if END in expanded:
                forced = False
                stop = "end_before_final"
                break
        if forced:
            tokens.append(FINAL)
        if stop != "answer_budget":
            tokens = [FINAL]
            state = _DecodeState()
        return self._next_logits(prefix, tokens, state)

    @torch.inference_mode()
    def stream(
        self,
        fen,
        repetition=1,
        *,
        reasoning_tokens=0,
        answer_tokens=128,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        legal_decision=False,
    ):
        """Stream decoded tokens step by step; the final yielded step carries ``Generation``.

        Budgets count model calls, not expanded atoms. The answer allowance
        counts tokens after FINAL. A model-emitted FINAL consumes a reasoning
        call; inserting FINAL at the limit consumes no call. END is never forced.
        When ``legal_decision`` is true, the root decision token immediately
        following FINAL is masked to legal board moves (without masking reasoning
        or subsequent answer tokens).
        """
        if reasoning_tokens < 0 or answer_tokens < 1:
            raise ValueError(
                "Require nonnegative reasoning and positive answer budgets"
            )
        if temperature < 0.0:
            raise ValueError("Require nonnegative temperature")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("Require top_p in (0, 1]")
        legal_tokens = legal_root_move_tokens(fen) if legal_decision else None
        prefix = encode_root_board(fen, repetition).tolist()
        tokens: list[int] = []
        reasoning_count = 0
        answer_count = 0
        self.model.eval()
        started = time.monotonic()
        state = _DecodeState(
            max_total_tokens=len(prefix) + reasoning_tokens + answer_tokens + 4
        )
        generator = self._make_generator(temperature, seed)

        def finish(stop, forced):
            return Generation(
                tokens=list(tokens),
                answer=parse_answer(tokens, self.dictionary, fen, repetition),
                reasoning_tokens=reasoning_count,
                answer_tokens=answer_count,
                generated_tokens=reasoning_count + answer_count,
                forced_final=forced,
                stop=stop,
                seconds=time.monotonic() - started,
                expanded_atoms=len(decode(tokens, self.dictionary)),
            )

        forced = False
        stop = "answer_budget"
        decision_pending = False
        for count in range(1, reasoning_tokens + 1):
            token, expanded = self._step(
                prefix,
                tokens,
                state,
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            reasoning_count = count
            if FINAL in expanded:
                if END in expanded:
                    stop = "end"
                    yield StreamStep(
                        token=token,
                        atoms=expanded,
                        phase="final",
                        forced=False,
                        reasoning_tokens=reasoning_count,
                        answer_tokens=0,
                        done=True,
                        generation=finish(stop, False),
                    )
                    return
                decision_pending = expanded[-1] == FINAL
                yield StreamStep(
                    token=token,
                    atoms=expanded,
                    phase="final",
                    forced=False,
                    reasoning_tokens=reasoning_count,
                    answer_tokens=0,
                )
                break
            if END in expanded:
                stop = "end_before_final"
                yield StreamStep(
                    token=token,
                    atoms=expanded,
                    phase="reasoning",
                    forced=False,
                    reasoning_tokens=reasoning_count,
                    answer_tokens=0,
                    done=True,
                    generation=finish(stop, False),
                )
                return
            yield StreamStep(
                token=token,
                atoms=expanded,
                phase="reasoning",
                forced=False,
                reasoning_tokens=reasoning_count,
                answer_tokens=0,
            )
        else:
            forced = True
            decision_pending = True
            tokens.append(FINAL)
            yield StreamStep(
                token=FINAL,
                atoms=(FINAL,),
                phase="final",
                forced=True,
                reasoning_tokens=reasoning_count,
                answer_tokens=0,
            )

        for step_idx in range(1, answer_tokens + 1):
            allowed = legal_tokens if (legal_decision and decision_pending) else None
            token, expanded = self._step(
                prefix,
                tokens,
                state,
                temperature=temperature,
                top_p=top_p,
                generator=generator,
                allowed_tokens=allowed,
            )
            decision_pending = False
            answer_count = step_idx
            hit_end = END in expanded
            is_last = hit_end or step_idx == answer_tokens
            if hit_end:
                stop = "end"
            yield StreamStep(
                token=token,
                atoms=expanded,
                phase="answer",
                forced=False,
                reasoning_tokens=reasoning_count,
                answer_tokens=answer_count,
                done=is_last,
                generation=finish(stop, forced) if is_last else None,
            )
            if hit_end:
                return

    @torch.inference_mode()
    def generate(
        self,
        fen,
        repetition=1,
        *,
        reasoning_tokens=0,
        answer_tokens=128,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        legal_decision=False,
    ):
        """Cached decoding with optional sampling and legal-move decision masking."""
        last = None
        for step in self.stream(
            fen,
            repetition,
            reasoning_tokens=reasoning_tokens,
            answer_tokens=answer_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            legal_decision=legal_decision,
        ):
            last = step
        assert last is not None and last.generation is not None
        return last.generation


def _build_predictor(config_meta, state_dict, identity, device):
    arch = config_meta.get("arch")
    if arch != PonderaModel.architecture:
        raise ValueError(f"Unsupported checkpoint architecture: {arch}")
    model_config = config_meta["model_config"]
    model = PonderaModel(**model_config)
    model.load_state_dict(state_dict)
    grammar = identity.get("grammar_version")
    if grammar != TRACE_GRAMMAR_VERSION:
        raise ValueError(
            f"Checkpoint grammar version {grammar!r} is incompatible with the"
            f" current root-frame encoding (grammar {TRACE_GRAMMAR_VERSION});"
            " serve it under the revision that produced it"
        )
    entries = tuple(tuple(entry) for entry in identity.get("merge_entries", ()))
    dictionary = MergeDictionary(entries)
    if model.vocab_size != CHESS_VOCAB_SIZE + len(dictionary):
        raise ValueError("Checkpoint vocabulary and merge entries disagree")
    model.bind_tokenizer(dictionary)
    metadata = {
        key: config_meta[key]
        for key in ("arch", "model_config", "update", "presented_documents")
        if key in config_meta
    }
    metadata["tokenizer_identity"] = {
        **identity,
        "merge_entries": [list(entry) for entry in dictionary.entries],
    }
    return Predictor(model.to(device).eval(), dictionary, metadata)


def _load_bundle_dir(directory: Path):
    config_meta = json.loads((directory / CONFIG_FILE).read_text())
    identity = json.loads((directory / TOKENIZER_FILE).read_text())
    state_dict = load_safetensors(str(directory / WEIGHTS_FILE), device="cpu")
    return config_meta, state_dict, identity


def load_checkpoint(source, device="cpu", *, revision=None):
    """Load a training ``.pth`` checkpoint, local safetensors directory, or HF Hub repo id."""
    candidate = Path(source)
    if candidate.is_dir():
        config_meta, state_dict, identity = _load_bundle_dir(candidate)
        return _build_predictor(config_meta, state_dict, identity, device)
    if candidate.is_file():
        state = torch.load(candidate, map_location="cpu", weights_only=True)
        return _build_predictor(
            state,
            state["model_state_dict"],
            state.get("tokenizer_identity", {}),
            device,
        )
    repo_id = str(source)
    if "/" not in repo_id:
        raise FileNotFoundError(f"Checkpoint path not found: {source}")
    config_path = Path(
        hf_hub_download(repo_id=repo_id, filename=CONFIG_FILE, revision=revision)
    )
    tokenizer_path = Path(
        hf_hub_download(repo_id=repo_id, filename=TOKENIZER_FILE, revision=revision)
    )
    weights_path = Path(
        hf_hub_download(repo_id=repo_id, filename=WEIGHTS_FILE, revision=revision)
    )
    config_meta = json.loads(config_path.read_text())
    identity = json.loads(tokenizer_path.read_text())
    state_dict = load_safetensors(str(weights_path), device="cpu")
    return _build_predictor(config_meta, state_dict, identity, device)


def export_checkpoint(checkpoint, output_dir, *, dtype=torch.float32) -> Path:
    """Export an inference-only safetensors + JSON bundle from a checkpoint."""
    predictor = load_checkpoint(checkpoint, device="cpu")
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    tensors = {
        name: tensor.detach().to(device="cpu", dtype=dtype).contiguous()
        for name, tensor in predictor.model.state_dict().items()
    }
    save_safetensors(tensors, str(target / WEIGHTS_FILE))
    config_meta = {
        key: predictor.metadata[key]
        for key in ("arch", "model_config", "update", "presented_documents")
        if key in predictor.metadata
    }
    (target / CONFIG_FILE).write_text(json.dumps(config_meta, indent=2) + "\n")
    identity = dict(predictor.metadata["tokenizer_identity"])
    identity["merge_entries"] = [list(entry) for entry in predictor.dictionary.entries]
    identity["base_vocab_size"] = CHESS_VOCAB_SIZE
    identity["vocab_size"] = predictor.model.vocab_size
    (target / TOKENIZER_FILE).write_text(json.dumps(identity, indent=2) + "\n")
    return target
