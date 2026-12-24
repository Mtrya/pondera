"""Resilient incremental parser converting Pondera's atom stream into a live search tree."""

from dataclasses import dataclass, field

import chess

from pondera.chess.codec import decode_board, decode_value_token
from pondera.chess.symmetry import TOKEN_MIRROR, reflect_uci
from pondera.chess.vocabulary import (
    BACK,
    BOARD,
    DEPTH,
    END,
    FINAL,
    IDX_TO_UCI_MOVE,
    MATE_LOSS,
    MATE_WIN,
    META_END,
    MOVE,
    PAD,
    REFUTED,
    RESET,
    SIDE,
    VALUE,
)

OBSERVATION_METADATA = 8


@dataclass
class TreeNode:
    id: int
    parent_id: int | None
    uci: str
    san: str
    fen: str
    depth: int
    eval: float | None = None
    mate: int | None = None
    refuted: bool = False
    board_checked: bool = False
    board_ok: bool | None = None
    illegal: bool = False
    children: list[int] = field(default_factory=list)
    child_by_uci: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "uci": self.uci,
            "san": self.san,
            "fen": self.fen,
            "depth": self.depth,
            "eval": round(self.eval, 3) if self.eval is not None else None,
            "mate": self.mate,
            "refuted": self.refuted,
            "board_checked": self.board_checked,
            "board_ok": self.board_ok,
            "illegal": self.illegal,
            "children": self.children,
        }


class LiveTreeParser:
    """Incrementally parses Pondera base atoms into a visualizable search tree.

    Never raises on unexpected model output; malformed or illegal interior
    operations are flagged on the affected node while keeping the tree intact.
    """

    def __init__(self, root_fen: str, repetition: int = 1):
        self.root_fen = root_fen
        self.repetition = repetition
        self.root_board = chess.Board(root_fen)
        self.mirrored = self.root_board.turn == chess.BLACK
        self.root_turn_white = self.root_board.turn == chess.WHITE

        self.rounds: list[dict] = []
        self.nodes: dict[int, TreeNode] = {}
        self._next_id = 1

        self._cur_round_root_id: int | None = None
        self._stack: list[tuple[int, chess.Board, bool]] = []
        self._in_board = False
        self._board_buf: list[int] = []
        self._board_meta_seen = 0
        self._in_final = False
        self._final_atoms: list[int] = []
        self._done = False

        self.raw_parts: list[str] = []
        self.nodes_explored = 0
        self.max_depth = 0
        self.board_checks = 0
        self.board_matches = 0
        self.refutations = 0
        self.illegal_internal_moves = 0

    def _to_abs_uci(self, atom: int) -> str:
        uci = IDX_TO_UCI_MOVE[atom - MOVE]
        if uci == "<claim_draw>":
            return uci
        return reflect_uci(uci) if self.mirrored else uci

    def _open_round(self):
        rid = self._next_id
        self._next_id += 1
        root_node = TreeNode(
            id=rid,
            parent_id=None,
            uci="",
            san="root",
            fen=self.root_board.fen(),
            depth=0,
        )
        self.nodes[rid] = root_node
        round_num = len(self.rounds) + 1
        self.rounds.append({"round": round_num, "root_id": rid})
        self._cur_round_root_id = rid
        self._stack = [(rid, self.root_board.copy(stack=False), True)]

    def _ensure_round(self):
        if self._cur_round_root_id is None:
            self._open_round()

    def _finish_board_obs(self):
        self._in_board = False
        if not self._stack:
            self._board_buf.clear()
            self._board_meta_seen = 0
            return
        node_id, board, board_valid = self._stack[-1]
        node = self.nodes[node_id]
        self.board_checks += 1
        node.board_checked = True
        try:
            tokens = (
                [int(TOKEN_MIRROR[t]) for t in self._board_buf]
                if self.mirrored
                else list(self._board_buf)
            )
            obs_fen, _obs_rep = decode_board(tokens)
            obs_fields = obs_fen.split()
            true_fields = board.fen(en_passant="fen").split()
            ok = (
                board_valid
                and obs_fields[:4] == true_fields[:4]
                and obs_fields[4] == str(min(int(true_fields[4]), 100))
            )
            node.board_ok = ok
            if ok:
                self.board_matches += 1
            self.raw_parts.append("BOARD[ok]" if ok else "BOARD[mismatch]")
        except Exception:
            node.board_ok = False
            self.raw_parts.append("BOARD[invalid]")
        self._board_buf.clear()
        self._board_meta_seen = 0

    def feed_atoms(self, atoms) -> bool:
        """Feed one token's expanded base atoms. Returns True on structural milestones."""
        milestone = False
        for atom in atoms:
            atom = int(atom)
            if self._done:
                continue
            if self._in_final:
                if atom == END:
                    self._done = True
                    self.raw_parts.append("END")
                    milestone = True
                else:
                    self._final_atoms.append(atom)
                continue

            if self._in_board:
                if 0 <= atom < SIDE and self._board_meta_seen == 0:
                    self._board_buf.append(atom)
                    continue
                if SIDE <= atom <= META_END:
                    self._board_buf.append(atom)
                    self._board_meta_seen += 1
                    if self._board_meta_seen == OBSERVATION_METADATA:
                        self._finish_board_obs()
                    continue
                # Unexpected early termination of BOARD sequence (e.g. forced FINAL at budget cutoff)
                if atom == FINAL:
                    self._in_board = False
                    self._board_buf.clear()
                    self._board_meta_seen = 0
                else:
                    self._finish_board_obs()

            if atom == FINAL:
                self._in_final = True
                self.raw_parts.append("FINAL")
                milestone = True
            elif atom == END:
                self._done = True
                self.raw_parts.append("END")
                milestone = True
            elif atom == DEPTH:
                self._open_round()
                self.raw_parts.append(f"\nDEPTH {len(self.rounds)}")
                milestone = True
            elif atom == BOARD:
                self._ensure_round()
                self._in_board = True
                self._board_buf.clear()
                self._board_meta_seen = 0
            elif atom == BACK:
                if len(self._stack) > 1:
                    self._stack.pop()
                self.raw_parts.append("BACK")
            elif atom == RESET:
                self._ensure_round()
                self._stack = [
                    (self._cur_round_root_id, self.root_board.copy(stack=False), True)
                ]
                self.raw_parts.append("RESET")
            elif atom == REFUTED:
                self._ensure_round()
                node_id = self._stack[-1][0]
                self.nodes[node_id].refuted = True
                self.refutations += 1
                self.raw_parts.append("REFUTED")
            elif MOVE <= atom < VALUE:
                self._ensure_round()
                uci = self._to_abs_uci(atom)
                parent_id, parent_board, parent_valid = self._stack[-1]
                parent_node = self.nodes[parent_id]
                if uci in parent_node.child_by_uci:
                    cid = parent_node.child_by_uci[uci]
                    child = self.nodes[cid]
                    child_board = (
                        chess.Board(child.fen)
                        if not child.illegal
                        else parent_board.copy(stack=False)
                    )
                    self._stack.append((cid, child_board, not child.illegal))
                    self.raw_parts.append(child.san)
                else:
                    cid = self._next_id
                    self._next_id += 1
                    depth = len(self._stack)
                    self.nodes_explored += 1
                    if depth > self.max_depth:
                        self.max_depth = depth
                    illegal = True
                    san = uci
                    next_board = parent_board.copy(stack=False)
                    if parent_valid and uci != "<claim_draw>":
                        try:
                            mv = chess.Move.from_uci(uci)
                            if next_board.is_legal(mv):
                                san = next_board.san(mv)
                                next_board.push(mv)
                                illegal = False
                        except ValueError:
                            pass
                    if illegal:
                        self.illegal_internal_moves += 1
                    node = TreeNode(
                        id=cid,
                        parent_id=parent_id,
                        uci=uci,
                        san=san,
                        fen=next_board.fen(),
                        depth=depth,
                        illegal=illegal,
                    )
                    self.nodes[cid] = node
                    parent_node.children.append(cid)
                    parent_node.child_by_uci[uci] = cid
                    self._stack.append((cid, next_board, not illegal))
                    self.raw_parts.append(f"{san}!" if illegal else san)
            elif VALUE <= atom < PAD:
                self._ensure_round()
                node_id = self._stack[-1][0]
                node = self.nodes[node_id]
                val = decode_value_token(atom)
                node.eval = val
                if MATE_WIN <= atom < MATE_LOSS:
                    dist = atom - MATE_WIN
                    node.mate = dist
                    self.raw_parts.append(f"[+M{dist}]")
                elif MATE_LOSS <= atom < PAD:
                    dist = atom - MATE_LOSS
                    node.mate = -dist
                    self.raw_parts.append(f"[-M{dist}]")
                else:
                    self.raw_parts.append(f"[{val:+.2f}]")
        return milestone

    def parse_final_summary(self, legal_decision_uci: str | None = None) -> dict | None:
        if not self._in_final and legal_decision_uci is None:
            return None
        atoms = self._final_atoms
        raw_decision = None
        val = None
        mate = None
        pv_uci: list[str] = []
        pv_san: list[str] = []

        idx = 0
        if idx < len(atoms) and MOVE <= atoms[idx] < VALUE:
            raw_decision = self._to_abs_uci(atoms[idx])
            idx += 1
        if idx < len(atoms) and VALUE <= atoms[idx] < MATE_WIN:
            val = decode_value_token(atoms[idx])
            idx += 1
        if idx < len(atoms) and MATE_WIN <= atoms[idx] < PAD:
            a = atoms[idx]
            mate = (a - MATE_WIN) if a < MATE_LOSS else -(a - MATE_LOSS)
            idx += 1

        chosen_uci = legal_decision_uci or raw_decision
        decision_san = chosen_uci
        board = self.root_board.copy(stack=False)
        if chosen_uci and chosen_uci != "<claim_draw>":
            try:
                mv = chess.Move.from_uci(chosen_uci)
                if board.is_legal(mv):
                    decision_san = board.san(mv)
                    board.push(mv)
            except ValueError:
                pass

        for a in atoms[idx:]:
            if MOVE <= a < VALUE:
                u = self._to_abs_uci(a)
                if u == "<claim_draw>":
                    break
                pv_uci.append(u)
                try:
                    mv = chess.Move.from_uci(u)
                    if board.is_legal(mv):
                        pv_san.append(board.san(mv))
                        board.push(mv)
                    else:
                        pv_san.append(u)
                        break
                except ValueError:
                    break

        return {
            "decision_uci": chosen_uci,
            "decision_san": decision_san,
            "raw_decision_uci": raw_decision,
            "value": round(val, 3) if val is not None else None,
            "white_value": (
                round(val if self.root_turn_white else -val, 3)
                if val is not None
                else None
            ),
            "mate": mate,
            "pv_uci": pv_uci,
            "pv_san": pv_san,
        }

    def snapshot(
        self,
        *,
        reasoning_tokens: int,
        answer_tokens: int,
        budget: int,
        elapsed_s: float,
        phase: str,
        forced_final: bool = False,
        done: bool = False,
        legal_decision_uci: str | None = None,
    ) -> dict:
        active_id = self._stack[-1][0] if self._stack else None
        total_tok = reasoning_tokens + answer_tokens
        return {
            "phase": phase,
            "done": done,
            "root_fen": self.root_fen,
            "root_turn": "w" if self.root_turn_white else "b",
            "active_node_id": active_id,
            "rounds": self.rounds,
            "nodes": {str(k): v.to_dict() for k, v in self.nodes.items()},
            "raw_text": " ".join(self.raw_parts).strip(),
            "final": self.parse_final_summary(legal_decision_uci),
            "stats": {
                "reasoning_tokens": reasoning_tokens,
                "answer_tokens": answer_tokens,
                "budget": budget,
                "elapsed_s": round(elapsed_s, 2),
                "tok_per_s": round(total_tok / elapsed_s, 1)
                if elapsed_s > 0.01
                else 0.0,
                "forced_final": forced_final,
                "nodes_explored": self.nodes_explored,
                "max_depth": self.max_depth,
                "rounds_count": len(self.rounds),
                "board_checks": self.board_checks,
                "board_matches": self.board_matches,
                "refutations": self.refutations,
                "illegal_internal_moves": self.illegal_internal_moves,
            },
        }
