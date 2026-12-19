from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import chess


MODEL_PATH = Path(__file__).with_name("models") / "chess-tiles-v2.onnx"
LABELS = "1KQRBNPkqrbnp"


@dataclass(frozen=True)
class RecognitionResult:
    placement: str
    confidences: tuple
    minimum_confidence: float
    mean_confidence: float
    is_plausible: bool
    player_is_white: bool

    def fen(self, white_to_move):
        board = chess.Board(f"{self.placement} w - - 0 1")
        rights = []
        white_king = board.piece_at(chess.E1)
        black_king = board.piece_at(chess.E8)
        if white_king == chess.Piece(chess.KING, chess.WHITE):
            if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
                rights.append("K")
            if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
                rights.append("Q")
        if black_king == chess.Piece(chess.KING, chess.BLACK):
            if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
                rights.append("k")
            if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
                rights.append("q")
        castling = "".join(rights) or "-"
        return (
            f"{self.placement} {'w' if white_to_move else 'b'} "
            f"{castling} - 0 1"
        )

    def with_player(self, player_is_white):
        return RecognitionResult(
            self.placement, self.confidences, self.minimum_confidence,
            self.mean_confidence, self.is_plausible, player_is_white,
        )


class PositionRecognizer:
    """Recognize all 64 squares of a cropped, top-down digital board."""

    def __init__(self, model_path=MODEL_PATH):
        self.network = cv.dnn.readNetFromONNX(str(model_path))

    @staticmethod
    def _tiles(board_image):
        gray = cv.cvtColor(board_image, cv.COLOR_BGR2GRAY)
        board = cv.resize(gray, (256, 256), interpolation=cv.INTER_LINEAR).astype(
            np.float32
        ) / 255.0
        tiles = []
        for rank in range(8):
            source_row = 7 - rank
            for file_index in range(8):
                tile = board[
                    source_row * 32:(source_row + 1) * 32,
                    file_index * 32:(file_index + 1) * 32,
                ]
                tiles.append(tile.reshape(-1))
        return np.asarray(tiles, dtype=np.float32)

    @staticmethod
    def _compress(names):
        ranks = []
        for rank in range(7, -1, -1):
            row = names[rank * 8:(rank + 1) * 8]
            output = ""
            empty = 0
            for piece in row:
                if piece == "1":
                    empty += 1
                else:
                    if empty:
                        output += str(empty)
                        empty = 0
                    output += piece
            if empty:
                output += str(empty)
            ranks.append(output)
        return "/".join(ranks)

    @staticmethod
    def _infer_white_at_bottom(placement):
        white_ranks = []
        black_ranks = []
        for row_index, row in enumerate(placement.split("/")):
            rank = 8 - row_index
            for piece in row:
                if piece == "P":
                    white_ranks.append(rank)
                elif piece == "p":
                    black_ranks.append(rank)
        if white_ranks and black_ranks:
            return np.mean(white_ranks) < np.mean(black_ranks)
        return True

    @staticmethod
    def _rotate_placement(placement):
        """Rotate square locations without turning the upright piece artwork."""
        expanded = []
        for rank in placement.split("/"):
            row = []
            for value in rank:
                row.extend(["1"] * int(value) if value.isdigit() else [value])
            expanded.append(row)
        rotated = [list(reversed(row)) for row in reversed(expanded)]
        ranks = []
        for row in rotated:
            output = ""
            empty = 0
            for piece in row:
                if piece == "1":
                    empty += 1
                else:
                    if empty:
                        output += str(empty)
                        empty = 0
                    output += piece
            if empty:
                output += str(empty)
            ranks.append(output)
        return "/".join(ranks)

    def recognize(self, board_image, player_is_white=None):
        if board_image is None or board_image.size == 0:
            raise ValueError("Board image is empty")

        self.network.setInput(self._tiles(board_image))
        probabilities = self.network.forward()
        indices = probabilities.argmax(axis=1)
        names = [LABELS[index] for index in indices]
        confidences = probabilities[np.arange(64), indices]
        placement = self._compress(names)

        if player_is_white is None:
            player_is_white = self._infer_white_at_bottom(placement)
        if not player_is_white:
            # Chess.com rotates square positions for Black, but keeps every piece
            # glyph upright. Rotating the bitmap turns glyphs upside down and the
            # classifier mistakes most of them for rooks. Rotate the recognized
            # square matrix instead.
            placement = self._rotate_placement(placement)
            confidences = confidences[::-1]

        plausible = placement.count("K") == 1 and placement.count("k") == 1
        return RecognitionResult(
            placement=placement,
            confidences=tuple(float(value) for value in confidences),
            minimum_confidence=float(confidences.min()),
            mean_confidence=float(confidences.mean()),
            is_plausible=plausible,
            player_is_white=bool(player_is_white),
        )

    @staticmethod
    def _last_move_highlight_candidates(board_image):
        board = cv.resize(board_image, (256, 256), interpolation=cv.INTER_LINEAR)
        colours = []
        for row in range(8):
            for column in range(8):
                tile = board[row * 32:(row + 1) * 32, column * 32:(column + 1) * 32]
                colours.append(np.median(tile[3:9, 3:9, :3], axis=(0, 1)))
        bases = {
            parity: np.median(
                [colour for index, colour in enumerate(colours)
                 if (index // 8 + index % 8) % 2 == parity], axis=0
            )
            for parity in (0, 1)
        }
        scores = [
            float(np.linalg.norm(colour - bases[(index // 8 + index % 8) % 2]))
            for index, colour in enumerate(colours)
        ]
        highlighted = sorted(range(64), key=lambda index: scores[index], reverse=True)[:2]
        return highlighted, scores

    @staticmethod
    def has_last_move_highlights(board_image):
        """Return whether two Chess.com last-move highlight squares are visible."""
        highlighted, scores = PositionRecognizer._last_move_highlight_candidates(
            board_image
        )
        return min(scores[index] for index in highlighted) >= 25.0

    @staticmethod
    def infer_white_to_move(board_image, result, fallback=None):
        """Infer the next side from Chess.com's two last-move highlights."""
        highlighted, scores = PositionRecognizer._last_move_highlight_candidates(
            board_image
        )
        if min(scores[index] for index in highlighted) < 25.0:
            return fallback

        if not result.player_is_white:
            fen_highlighted = [63 - index for index in highlighted]
        else:
            fen_highlighted = highlighted

        expanded = []
        for rank in result.placement.split("/"):
            row = ""
            for value in rank:
                row += "." * int(value) if value.isdigit() else value
            expanded.extend(row)
        occupied = [expanded[index] for index in fen_highlighted if expanded[index] != "."]
        if len(occupied) == 1:
            moved_piece = occupied[0]
            return not moved_piece.isupper()
        elif len(occupied) == 2:
            if all(piece.isupper() for piece in occupied):
                return False
            elif all(piece.islower() for piece in occupied):
                return True
            return fallback
        return fallback

    @staticmethod
    def infer_en_passant_square(board_image, result, white_to_move):
        """Infer an en-passant target from a highlighted two-square pawn move."""
        highlighted, scores = PositionRecognizer._last_move_highlight_candidates(
            board_image
        )
        if min(scores[index] for index in highlighted) < 25.0:
            return None
        fen_indices = (
            highlighted
            if result.player_is_white
            else [63 - index for index in highlighted]
        )
        squares = [
            chess.square(index % 8, 7 - index // 8)
            for index in fen_indices
        ]
        if chess.square_file(squares[0]) != chess.square_file(squares[1]):
            return None
        ranks = {chess.square_rank(square) for square in squares}
        board = chess.Board(result.fen(white_to_move))
        file_index = chess.square_file(squares[0])
        if white_to_move and ranks == {4, 6}:
            destination = chess.square(file_index, 4)
            if board.piece_at(destination) == chess.Piece(chess.PAWN, chess.BLACK):
                return chess.square_name(chess.square(file_index, 5))
        if not white_to_move and ranks == {1, 3}:
            destination = chess.square(file_index, 3)
            if board.piece_at(destination) == chess.Piece(chess.PAWN, chess.WHITE):
                return chess.square_name(chess.square(file_index, 2))
        return None
