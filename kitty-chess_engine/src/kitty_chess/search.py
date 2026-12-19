"""Iterative-deepening negamax search with alpha-beta pruning."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Protocol

import chess


MATE_SCORE = 100_000
INFINITY = 1_000_000


class Evaluator(Protocol):
    def evaluate_white(self, board: chess.Board) -> int: ...


class SearchTimeout(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    move: chess.Move
    score: int
    depth: int
    nodes: int
    elapsed_ms: int


class Searcher:
    def __init__(self, evaluator: Evaluator) -> None:
        self.evaluator = evaluator
        self.nodes = 0
        self._deadline: float | None = None

    def search(
        self,
        board: chess.Board,
        *,
        max_depth: int = 3,
        time_limit_ms: int | None = None,
    ) -> SearchResult:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("cannot search a finished position")

        started = time.monotonic()
        self._deadline = (
            started + time_limit_ms / 1000.0 if time_limit_ms is not None else None
        )
        self.nodes = 0
        best_move = legal_moves[0]
        white_score = self.evaluator.evaluate_white(board)
        best_score = white_score if board.turn == chess.WHITE else -white_score
        completed_depth = 0

        for depth in range(1, max_depth + 1):
            try:
                score, move = self._search_root(board, depth, best_move)
            except SearchTimeout:
                break
            best_score, best_move = score, move
            completed_depth = depth
            if abs(score) >= MATE_SCORE - 100:
                break

        elapsed_ms = round((time.monotonic() - started) * 1000)
        return SearchResult(best_move, best_score, completed_depth, self.nodes, elapsed_ms)

    def _search_root(
        self, board: chess.Board, depth: int, previous_best: chess.Move
    ) -> tuple[int, chess.Move]:
        alpha = -INFINITY
        beta = INFINITY
        best_move = previous_best
        ordered = self._ordered_moves(board, preferred=previous_best)
        for move in ordered:
            self._check_time()
            board.push(move)
            try:
                score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()
            if score > alpha:
                alpha = score
                best_move = move
        return alpha, best_move

    def _negamax(
        self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int
    ) -> int:
        self._check_time()
        self.nodes += 1
        if board.is_checkmate():
            return -MATE_SCORE + ply
        if board.is_game_over(claim_draw=True):
            return 0
        if depth <= 0:
            white_score = self.evaluator.evaluate_white(board)
            return white_score if board.turn == chess.WHITE else -white_score

        best = -INFINITY
        for move in self._ordered_moves(board):
            board.push(move)
            try:
                score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best

    def _ordered_moves(
        self, board: chess.Board, preferred: chess.Move | None = None
    ) -> list[chess.Move]:
        def priority(move: chess.Move) -> tuple[int, int]:
            preferred_score = int(move == preferred) * 1_000_000
            capture_score = 0
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                victim_value = 1 if victim is None else victim.piece_type
                attacker_value = 1 if attacker is None else attacker.piece_type
                capture_score = 10 * victim_value - attacker_value
            check_score = int(board.gives_check(move)) * 100
            promotion_score = (move.promotion or 0) * 10
            return preferred_score, capture_score + check_score + promotion_score

        return sorted(board.legal_moves, key=priority, reverse=True)

    def _check_time(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise SearchTimeout
