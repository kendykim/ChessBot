import re
from pathlib import Path

import chess


DEFAULT_PERSONALITIES_PATH = Path("rodent-iv-master/personalities")
OPTION_PATTERN = re.compile(
    r"^\s*setoption\s+name\s+(.+?)\s+value\s+(-?\d+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)


def discover_rodent_styles(directory=DEFAULT_PERSONALITIES_PATH):
    root = Path(directory)
    if not root.is_dir():
        return {}
    return {
        path.stem.lower(): path
        for path in sorted(root.glob("*.txt"), key=lambda item: item.stem.lower())
    }


def load_rodent_style(name, directory=DEFAULT_PERSONALITIES_PATH):
    if str(name).strip().lower() == "improvisational":
        return ImprovisationalRodentStyle(directory)
    path = discover_rodent_styles(directory).get(str(name).strip().lower())
    if path is None:
        return None
    options = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = OPTION_PATTERN.match(line)
        if match:
            options[match.group(1).lower()] = float(match.group(2))
    return RodentStyle(path.stem, options)


class RodentStyle:
    """Convert Rodent personality parameters into a light Maia move bias."""

    def __init__(self, name, options):
        self.name = str(name)
        self.options = dict(options)

    def value(self, key, default=100.0):
        return self.options.get(key.lower(), default)

    def score_move(self, board, candidate_move):
        try:
            move = chess.Move.from_uci(str(candidate_move))
        except ValueError:
            return float("-inf")
        if move not in board.legal_moves:
            return float("-inf")

        mover = board.turn
        moving_piece = board.piece_at(move.from_square)
        is_capture = board.is_capture(move)
        before_distance = None
        enemy_king = board.king(not mover)
        if moving_piece and enemy_king is not None:
            before_distance = chess.square_distance(move.from_square, enemy_king)

        after = board.copy(stack=False)
        after.push(move)
        score = 0.0
        if after.is_check():
            score += self.value("OwnAttack") / 120.0
        if is_capture:
            score += self.value("Material") / 250.0
        score += (
            len(list(after.legal_moves)) * self.value("OwnMobility") / 10000.0
        )
        if moving_piece and enemy_king is not None and before_distance is not None:
            approach = before_distance - chess.square_distance(move.to_square, enemy_king)
            score += approach * self.value("KingTropism") / 300.0
        if moving_piece and moving_piece.piece_type == chess.PAWN:
            score += self.value("PassedPawns") / 500.0
            score += self.value("PawnStructure") / 1000.0
        keep_key = {
            chess.KNIGHT: "KeepKnight",
            chess.BISHOP: "KeepBishop",
            chess.ROOK: "KeepRook",
            chess.QUEEN: "KeepQueen",
        }.get(moving_piece.piece_type if moving_piece else None)
        if keep_key and is_capture:
            score -= self.value(keep_key, 0.0) / 120.0
        return round(score, 4)


class ImprovisationalRodentStyle:
    """Select a Rodent personality from the needs of the current position."""

    PIECE_VALUES = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
    }

    def __init__(self, directory=DEFAULT_PERSONALITIES_PATH):
        self.name = "improvisational"
        self.styles = {
            name: load_rodent_style(name, directory)
            for name in (
                "dynamic", "defender", "petrosian", "tal", "morphy",
                "karpov", "strangler",
            )
        }

    @classmethod
    def _material_balance(cls, board):
        mover = board.turn
        return sum(
            len(board.pieces(piece_type, mover)) * value
            - len(board.pieces(piece_type, not mover)) * value
            for piece_type, value in cls.PIECE_VALUES.items()
        )

    def active_style_name(self, board):
        balance = self._material_balance(board)
        non_pawn_material = sum(
            len(board.pieces(piece_type, color)) * self.PIECE_VALUES[piece_type]
            for color in (chess.WHITE, chess.BLACK)
            for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        )
        if board.is_check():
            return "defender"
        if balance <= -3:
            return "petrosian"
        if non_pawn_material <= 12:
            return "karpov"
        if balance >= 3:
            return "strangler"
        if board.fullmove_number <= 10:
            return "morphy"
        tactical_moves = sum(
            1 for move in board.legal_moves
            if board.is_capture(move) or board.gives_check(move)
        )
        return "tal" if tactical_moves >= 3 else "dynamic"

    def score_move(self, board, candidate_move):
        style = self.styles.get(self.active_style_name(board))
        return style.score_move(board, candidate_move) if style is not None else 0.0
