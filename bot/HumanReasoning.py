import math
import random
from dataclasses import dataclass
from typing import Optional

import chess

from .config import (
    DEFAULT_ENGINE_ELO,
    DEFAULT_LC0_ELO,
    DEFAULT_V3_BASE_THINK_TIME,
    DEFAULT_V3_ELO_SWING,
    MAX_ENGINE_ELO,
    MAX_LC0_ELO,
    MIN_ENGINE_ELO,
    MIN_LC0_ELO,
    Config,
)


PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
}


@dataclass
class HumanDecision:
    delay_seconds: float
    effective_elo: int
    mood_offset: int
    mood_description: str
    reason_code: str
    reason_description: str
    complexity_score: float

    @property
    def mood_desc(self) -> str:
        return self.mood_description

    @property
    def reason_desc(self) -> str:
        return self.reason_description

    @property
    def complexity(self) -> float:
        return self.complexity_score


class HumanReasoning:
    """Simulates human-like chess reasoning with dynamic mood-based Elo and realistic thinking time."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        if getattr(self.config, "engine_type", "stockfish") == "lc0":
            self.base_elo = getattr(self.config, "lc0_elo", DEFAULT_LC0_ELO)
            self.minimum_elo = MIN_LC0_ELO
            self.maximum_elo = MAX_LC0_ELO
        else:
            self.base_elo = getattr(self.config, "engine_elo", DEFAULT_ENGINE_ELO)
            self.minimum_elo = MIN_ENGINE_ELO
            self.maximum_elo = MAX_ENGINE_ELO
        self.elo_swing = getattr(self.config, "v3_elo_swing", DEFAULT_V3_ELO_SWING)
        self.base_think_time = getattr(
            self.config, "v3_base_think_time", DEFAULT_V3_BASE_THINK_TIME
        )
        self.opening_fast = getattr(self.config, "v3_opening_fast", True)
        self.instant_recapture = getattr(self.config, "v3_instant_recapture", True)
        self.think_deep_complex = getattr(self.config, "v3_think_deep_complex", True)
        self.human_move_diversity = getattr(
            self.config, "v3_human_move_diversity", True
        )
        self.check_material_risk = getattr(
            self.config, "v3_check_material_risk", True
        )

        # Stateful momentum tracking a player's psychological form across turns
        self.momentum = 0.0
        self.reset_game()

    def reset_game(self):
        """Reset mental form momentum at the start of a new game."""
        if self.elo_swing > 0:
            # Slight random initial match-day mood offset
            self.momentum = random.gauss(0, self.elo_swing * 0.3)
            self.momentum = max(-float(self.elo_swing), min(float(self.elo_swing), self.momentum))
        else:
            self.momentum = 0.0
        self.last_decision: Optional[HumanDecision] = None

    def compute_complexity(self, board: chess.Board) -> float:
        """Evaluate tactical complexity of the board between 0.0 and 1.0."""
        score = 0.2

        legal_moves_count = len(list(board.legal_moves))
        if legal_moves_count > 35:
            score += 0.25
        elif legal_moves_count > 24:
            score += 0.12
        elif legal_moves_count < 12:
            score -= 0.10

        # Tension: number of attacked pieces
        attacked_pieces = 0
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is not None:
                if board.is_attacked_by(not piece.color, sq):
                    attacked_pieces += 1

        if attacked_pieces >= 4:
            score += 0.30
        elif attacked_pieces >= 2:
            score += 0.15

        # Tactical triggers: in check, or queen clashes
        if board.is_check():
            score += 0.18

        has_white_queen = bool(board.pieces(chess.QUEEN, chess.WHITE))
        has_black_queen = bool(board.pieces(chess.QUEEN, chess.BLACK))
        if has_white_queen and has_black_queen:
            score += 0.07

        return min(1.0, max(0.0, score))

    @staticmethod
    def _material_balance(board: chess.Board, color: chess.Color) -> float:
        own = sum(
            len(board.pieces(piece_type, color)) * value
            for piece_type, value in PIECE_VALUES.items()
        )
        opponent = sum(
            len(board.pieces(piece_type, not color)) * value
            for piece_type, value in PIECE_VALUES.items()
        )
        return own - opponent

    def material_risk_score(self, board: chess.Board, candidate_move: str) -> float:
        """Estimate material that can be lost after a move and one best recapture.

        The result is measured in pawn units. Captures and promotions made by the
        candidate are credited, so equal exchanges are not classified as risky.
        """
        try:
            move = chess.Move.from_uci(str(candidate_move))
        except ValueError:
            return float("inf")
        if move not in board.legal_moves:
            return float("inf")

        mover = board.turn
        baseline = self._material_balance(board, mover)
        after_move = board.copy(stack=False)
        after_move.push(move)
        if after_move.is_checkmate():
            return 0.0

        worst_outcome = self._material_balance(after_move, mover)
        for reply in list(after_move.legal_moves):
            is_capture = after_move.is_capture(reply)
            after_reply = after_move.copy(stack=False)
            after_reply.push(reply)
            if after_reply.is_checkmate():
                return 100.0
            if not is_capture:
                continue

            best_recovery = self._material_balance(after_reply, mover)
            for recovery in list(after_reply.legal_moves):
                if not after_reply.is_capture(recovery):
                    continue
                after_recovery = after_reply.copy(stack=False)
                after_recovery.push(recovery)
                best_recovery = max(
                    best_recovery,
                    self._material_balance(after_recovery, mover),
                )
            worst_outcome = min(worst_outcome, best_recovery)

        return round(max(0.0, baseline - worst_outcome), 2)

    def tactical_bait_score(self, board: chess.Board, candidate_move: str) -> float:
        """Score a bait that can win material after the moved piece is captured."""
        try:
            move = chess.Move.from_uci(str(candidate_move))
        except ValueError:
            return 0.0
        if move not in board.legal_moves:
            return 0.0

        mover = board.turn
        baseline = self._material_balance(board, mover)
        after_move = board.copy(stack=False)
        after_move.push(move)
        best_trap = 0.0
        for reply in list(after_move.legal_moves):
            if not after_move.is_capture(reply) or reply.to_square != move.to_square:
                continue
            after_reply = after_move.copy(stack=False)
            after_reply.push(reply)
            for recovery in list(after_reply.legal_moves):
                if (
                    after_reply.is_capture(recovery)
                    and recovery.to_square == reply.to_square
                ):
                    after_recovery = after_reply.copy(stack=False)
                    after_recovery.push(recovery)
                    best_trap = max(
                        best_trap,
                        self._material_balance(after_recovery, mover) - baseline,
                    )
        return round(max(0.0, best_trap), 2)

    def is_recapture(
        self,
        board: chess.Board,
        candidate_move: Optional[str] = None,
        last_move: Optional[str] = None,
    ) -> bool:
        """Check if candidate_move directly recaptures a piece taken on the previous move."""
        if last_move is None and candidate_move is not None:
            last_move = candidate_move
            candidate_move = None

        if not last_move or len(last_move) < 4:
            return False

        try:
            previous = chess.Move.from_uci(last_move.lower())
        except (ValueError, IndexError):
            return False

        if board.move_stack:
            before = board.copy(stack=1)
            if before.pop() != previous or not before.is_capture(previous):
                return False

        if candidate_move is not None:
            try:
                move = chess.Move.from_uci(candidate_move.lower())
            except ValueError:
                return False
            return (
                move.to_square == previous.to_square
                and move in board.legal_moves
                and board.is_capture(move)
            )

        return any(
            move.to_square == previous.to_square and board.is_capture(move)
            for move in board.legal_moves
        )

    def compute_human_delay(
        self,
        board: chess.Board,
        candidate_move: Optional[str] = None,
        last_move: Optional[str] = None,
        language: str = "vi",
        **kwargs,
    ) -> tuple:
        """Calculate human-like thinking delay with contextual heuristics."""
        last_move = last_move or kwargs.get("last_opponent_move")
        is_vi = language == "vi"
        legal_moves_count = len(list(board.legal_moves))
        fullmove = kwargs.get("move_number", board.fullmove_number)
        complexity = kwargs.get("complexity")
        if complexity is None:
            complexity = self.compute_complexity(board)

        # 1. Forced move: only 1 legal move
        if legal_moves_count <= 1:
            target = random.uniform(0.55, 1.10)
            reason_code = "forced"
            desc = "Nước đi bắt buộc" if is_vi else "Forced move"
            return self._apply_log_normal_timing(target), reason_code, desc, complexity

        # 2. Direct recapture reflex
        if self.instant_recapture and self.is_recapture(board, candidate_move, last_move):
            target = random.uniform(0.70, 1.45)
            reason_code = "recapture"
            desc = "Bắt lại quân tức thì (Phản xạ)" if is_vi else "Instant recapture reflex"
            return self._apply_log_normal_timing(target), reason_code, desc, complexity

        # 3. Fast book opening phase (moves 1 - 7)
        if self.opening_fast and fullmove <= 7 and not board.is_check() and complexity < 0.58:
            if fullmove == 1:
                target = random.uniform(0.80, 1.60)
            elif fullmove <= 4:
                target = random.uniform(1.10, 2.20)
            else:
                target = random.uniform(1.60, 2.90)
            reason_code = "opening"
            desc = "Khai cuộc bài bản (Lý thuyết)" if is_vi else "Opening theory"
            return self._apply_log_normal_timing(target), reason_code, desc, complexity

        # 4. Escaping check
        if board.is_check():
            if legal_moves_count <= 3:
                target = random.uniform(0.90, 1.80)
            else:
                target = random.uniform(1.80, 3.20)
            reason_code = "check_escape"
            desc = "Thoát chiếu" if is_vi else "Evading check"
            return self._apply_log_normal_timing(target), reason_code, desc, complexity

        # 5. Deep calculation in complex tactical positions
        if self.think_deep_complex and complexity >= 0.58:
            multiplier = 1.35 + 1.25 * ((complexity - 0.58) / 0.42)
            target = self.base_think_time * multiplier
            reason_code = "complex"
            desc = "Thế cờ then chốt (Tính toán sâu)" if is_vi else "Critical position (Deep calculation)"
            return self._apply_log_normal_timing(target), reason_code, desc, complexity

        # 6. Quiet positional maneuvering
        if complexity <= 0.32:
            multiplier = 0.65 + 0.35 * (complexity / 0.32)
            target = self.base_think_time * multiplier
            reason_code = "quiet"
            desc = "Thế cờ tĩnh (Cơ động vị trí)" if is_vi else "Quiet positional maneuvering"
            return self._apply_log_normal_timing(target), reason_code, desc, complexity

        # 7. Standard middlegame move
        target = self.base_think_time * random.uniform(0.85, 1.15)
        reason_code = "normal"
        desc = "Phát triển thế cờ (Cân nhắc nước đi)" if is_vi else "Standard positional development"
        return self._apply_log_normal_timing(target), reason_code, desc, complexity

    def _apply_log_normal_timing(self, target_seconds: float) -> float:
        """Apply cognitive log-normal time variance and physical hesitation jitter."""
        # Mean-corrected log-normal distribution around target_seconds
        sigma = 0.20
        z = random.gauss(0, 1)
        factor = math.exp(sigma * z - (sigma ** 2) / 2)
        hesitation = random.uniform(0.04, 0.16)
        result = target_seconds * factor + hesitation
        return min(30.0, max(0.4, round(result, 2)))

    def evaluate_mood_elo(self, board: chess.Board, language: str = "vi") -> tuple:
        """Update psychological momentum and compute effective turn Elo."""
        is_vi = language == "vi"
        if self.elo_swing > 0:
            # Autoregressive momentum update with mean reversion
            shock = random.gauss(0, self.elo_swing * 0.40)
            self.momentum = 0.72 * self.momentum + 0.28 * shock
            self.momentum = max(-float(self.elo_swing), min(float(self.elo_swing), self.momentum))
        else:
            self.momentum = 0.0

        # Contextual mood adjustment
        context_bonus = 0
        fullmove = board.fullmove_number

        # Material calculation
        piece_values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
        }
        my_color = board.turn
        my_material = sum(
            len(board.pieces(pt, my_color)) * val for pt, val in piece_values.items()
        )
        opp_material = sum(
            len(board.pieces(pt, not my_color)) * val for pt, val in piece_values.items()
        )
        material_lead = my_material - opp_material

        is_relaxed = False
        if material_lead >= 8:
            context_bonus -= int(min(30, self.elo_swing * 0.2))
            is_relaxed = True
        elif fullmove <= 7 and abs(material_lead) <= 2:
            # Standard book openings are played with high confidence
            context_bonus += int(min(60, self.elo_swing * 0.4))
        elif board.is_check():
            # Heightened adrenaline in sharp defense
            context_bonus += int(min(45, self.elo_swing * 0.3))

        total_offset = int(round(self.momentum + context_bonus))
        effective_elo = min(
            self.maximum_elo,
            max(self.minimum_elo, int(self.base_elo + total_offset)),
        )

        # Mood label
        if is_relaxed:
            mood_label = f"Thảnh thơi ({total_offset:+d})" if is_vi else f"Relaxed ({total_offset:+d})"
        elif total_offset >= 55:
            mood_label = f"Rất hưng phấn (+{total_offset})" if is_vi else f"Inspired (+{total_offset})"
        elif total_offset >= 18:
            mood_label = f"Tự tin (+{total_offset})" if is_vi else f"Confident (+{total_offset})"
        elif total_offset >= -18:
            mood_label = f"Ổn định ({total_offset:+d})" if is_vi else f"Steady ({total_offset:+d})"
        elif total_offset >= -55:
            mood_label = f"Hơi chùng ({total_offset})" if is_vi else f"Hesitant ({total_offset})"
        else:
            mood_label = f"Áp lực ({total_offset})" if is_vi else f"Pressured ({total_offset})"

        return effective_elo, total_offset, mood_label

    def evaluate_turn(
        self,
        board: chess.Board,
        candidate_move: Optional[str] = None,
        last_move: Optional[str] = None,
        language: str = "vi",
        **kwargs,
    ) -> HumanDecision:
        """Generate a complete HumanDecision for the current turn."""
        last_move = last_move or kwargs.get("last_opponent_move")
        delay, code, reason_desc, complexity = self.compute_human_delay(
            board, candidate_move, last_move, language, **kwargs
        )
        eff_elo, offset, mood_desc = self.evaluate_mood_elo(board, language)
        decision = HumanDecision(
            delay_seconds=delay,
            effective_elo=eff_elo,
            mood_offset=offset,
            mood_description=mood_desc,
            reason_code=code,
            reason_description=reason_desc,
            complexity_score=complexity,
        )
        self.last_decision = decision
        return decision
