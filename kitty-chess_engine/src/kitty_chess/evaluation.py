"""Position features and the engine's built-in static evaluator."""

from __future__ import annotations

from collections.abc import Sequence

import chess


FEATURE_NAMES: tuple[str, ...] = (
    "pawn_balance",
    "knight_balance",
    "bishop_balance",
    "rook_balance",
    "queen_balance",
    "bishop_pair_balance",
    "passed_pawn_balance",
    "isolated_pawn_balance",
    "mobility_balance",
    "tempo",
)

DEFAULT_WEIGHTS: tuple[float, ...] = (
    100.0,
    320.0,
    330.0,
    500.0,
    900.0,
    35.0,
    24.0,
    12.0,
    4.0,
    10.0,
)

# Per-feature safety rails shared by loader and online learner.
WEIGHT_BOUNDS: tuple[tuple[float, float], ...] = (
    (70.0, 140.0),
    (240.0, 420.0),
    (250.0, 440.0),
    (380.0, 650.0),
    (700.0, 1150.0),
    (-80.0, 120.0),
    (-60.0, 120.0),
    (-80.0, 100.0),
    (-12.0, 18.0),
    (-50.0, 50.0),
)


def _piece_balance(board: chess.Board, piece_type: chess.PieceType) -> float:
    return float(
        len(board.pieces(piece_type, chess.WHITE))
        - len(board.pieces(piece_type, chess.BLACK))
    )


def _bishop_pair(board: chess.Board, color: chess.Color) -> int:
    return int(len(board.pieces(chess.BISHOP, color)) >= 2)


def _isolated_pawns(board: chess.Board, color: chess.Color) -> int:
    pawns = board.pieces(chess.PAWN, color)
    total = 0
    for square in pawns:
        file_index = chess.square_file(square)
        neighbor_files = 0
        if file_index > 0:
            neighbor_files |= int(chess.BB_FILES[file_index - 1])
        if file_index < 7:
            neighbor_files |= int(chess.BB_FILES[file_index + 1])
        if not (int(pawns) & neighbor_files):
            total += 1
    return total


def _passed_pawns(board: chess.Board, color: chess.Color) -> int:
    enemy_pawns = board.pieces(chess.PAWN, not color)
    count = 0
    for square in board.pieces(chess.PAWN, color):
        rank = chess.square_rank(square)
        file_index = chess.square_file(square)
        files = range(max(0, file_index - 1), min(7, file_index + 1) + 1)
        blocked = False
        for enemy_square in enemy_pawns:
            enemy_rank = chess.square_rank(enemy_square)
            enemy_file = chess.square_file(enemy_square)
            is_ahead = enemy_rank > rank if color == chess.WHITE else enemy_rank < rank
            if enemy_file in files and is_ahead:
                blocked = True
                break
        if not blocked:
            count += 1
    return count


def _mobility(board: chess.Board, color: chess.Color) -> int:
    copy = board.copy(stack=False)
    copy.turn = color
    return copy.legal_moves.count()


def extract_features(board: chess.Board) -> tuple[float, ...]:
    """Return stable, white-centric features for a legal chess position."""

    white_isolated = _isolated_pawns(board, chess.WHITE)
    black_isolated = _isolated_pawns(board, chess.BLACK)
    return (
        _piece_balance(board, chess.PAWN),
        _piece_balance(board, chess.KNIGHT),
        _piece_balance(board, chess.BISHOP),
        _piece_balance(board, chess.ROOK),
        _piece_balance(board, chess.QUEEN),
        float(_bishop_pair(board, chess.WHITE) - _bishop_pair(board, chess.BLACK)),
        float(_passed_pawns(board, chess.WHITE) - _passed_pawns(board, chess.BLACK)),
        float(black_isolated - white_isolated),
        float(_mobility(board, chess.WHITE) - _mobility(board, chess.BLACK)),
        1.0 if board.turn == chess.WHITE else -1.0,
    )


class StaticEvaluator:
    """Linear centipawn evaluator whose weights can later be learned."""

    def __init__(self, weights: Sequence[float] = DEFAULT_WEIGHTS) -> None:
        if len(weights) != len(FEATURE_NAMES):
            raise ValueError("weight count must match feature count")
        self.weights = list(weights)

    def evaluate_white(self, board: chess.Board) -> int:
        features = extract_features(board)
        return round(sum(weight * value for weight, value in zip(self.weights, features)))
