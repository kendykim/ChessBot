"""Self-play driver used to generate fresh learning experience."""

from __future__ import annotations

from dataclasses import dataclass
import random

import chess

from .engine import KittyEngine
from .learning import LearningReport


@dataclass(frozen=True)
class SelfPlayResult:
    result: str
    termination: str
    plies: int
    moves: tuple[str, ...]
    learning: LearningReport | None


def play_self_game(
    engine: KittyEngine,
    *,
    depth: int = 3,
    time_limit_ms: int | None = None,
    max_plies: int = 300,
    opening_random_plies: int = 4,
    seed: int | None = None,
) -> SelfPlayResult:
    if max_plies < 1:
        raise ValueError("max_plies must be at least 1")
    if opening_random_plies < 0:
        raise ValueError("opening_random_plies cannot be negative")

    randomizer = random.Random(seed)
    board = chess.Board()
    san_moves: list[str] = []
    engine.start_game()

    while not board.is_game_over(claim_draw=True) and len(san_moves) < max_plies:
        engine.observe_position(board)
        if len(san_moves) < opening_random_plies:
            move = _random_opening_move(board, randomizer)
        else:
            move = engine.choose_move(
                board, max_depth=depth, time_limit_ms=time_limit_ms
            )
        san_moves.append(board.san(move))
        board.push(move)

    engine.observe_position(board)
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        result = "*"
        termination = "max_plies"
        learning = None
        engine.start_game()
    else:
        result = outcome.result()
        termination = outcome.termination.name.lower()
        learning = engine.finish_game(result)
    return SelfPlayResult(
        result=result,
        termination=termination,
        plies=len(san_moves),
        moves=tuple(san_moves),
        learning=learning,
    )


def _random_opening_move(board: chess.Board, randomizer: random.Random) -> chess.Move:
    moves = list(board.legal_moves)

    def opening_score(move: chess.Move) -> int:
        destination_file = chess.square_file(move.to_square)
        destination_rank = chess.square_rank(move.to_square)
        center_distance = abs(destination_file - 3.5) + abs(destination_rank - 3.5)
        piece = board.piece_at(move.from_square)
        develops_piece = int(piece is not None and piece.piece_type in {chess.KNIGHT, chess.BISHOP})
        return round(20 - 3 * center_distance + 4 * develops_piece)

    moves.sort(key=opening_score, reverse=True)
    candidate_count = min(6, len(moves))
    return randomizer.choice(moves[:candidate_count])
