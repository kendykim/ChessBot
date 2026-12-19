from dataclasses import dataclass, replace

import chess
import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class GameResult:
    outcome: str
    reason: str
    winner_is_white: bool | None
    source: str
    analysis_report: object | None = None
    player_score: int | None = None
    opponent_score: int | None = None

    def with_analysis(self, report):
        return replace(self, analysis_report=report)


class GameEndDetector:
    """Recognize rule-based endings and Chess.com end-of-game overlays."""

    _DRAW_REASONS = {
        "stalemate": "stalemate",
        "insufficient_material": "insufficient_material",
        "seventyfive_moves": "fifty_moves",
        "fivefold_repetition": "repetition",
        "fifty_moves": "fifty_moves",
        "threefold_repetition": "repetition",
    }

    @classmethod
    def from_board(cls, board, player_is_white):
        # A claimable threefold/fifty-move draw is not a finished game until a
        # player actually claims it.  Stopping here would end live games early.
        outcome = board.outcome(claim_draw=False)
        if outcome is None:
            return None
        termination = outcome.termination.name.lower()
        if outcome.winner is None:
            result = "draw"
            reason = cls._DRAW_REASONS.get(termination, "draw")
        else:
            result = "win" if outcome.winner == player_is_white else "loss"
            reason = "checkmate" if termination == "checkmate" else termination
        return GameResult(result, reason, outcome.winner, "board")

    @staticmethod
    def _modal_bounds(board_image):
        height, width = board_image.shape[:2]
        gray = cv.cvtColor(board_image, cv.COLOR_BGR2GRAY)
        dark = np.uint8(gray < 88) * 255
        kernel_size = max(5, min(width, height) // 64)
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))
        dark = cv.morphologyEx(dark, cv.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv.findContours(dark, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        board_area = float(width * height)
        candidates = []
        for contour in contours:
            x, y, w, h = cv.boundingRect(contour)
            center_x = x + w / 2.0
            center_y = y + h / 2.0
            if not (0.3 * width <= center_x <= 0.7 * width):
                continue
            if not (0.3 * height <= center_y <= 0.7 * height):
                continue
            if w < 0.4 * width or h < 0.28 * height:
                continue
            if cv.contourArea(contour) < 0.12 * board_area:
                continue
            ratio = float(np.mean(gray[y:y + h, x:x + w] < 88))
            if ratio >= 0.45:
                candidates.append((w * h, (x, y, w, h)))
        return max(candidates, default=(0, None))[1]

    @staticmethod
    def _has_crown(screen, center, square_width, square_height):
        height, width = screen.shape[:2]
        cx, cy = map(int, center)
        radius_x = max(8, int(square_width * 0.8))
        radius_y = max(8, int(square_height * 0.8))
        x1, x2 = max(0, cx - radius_x), min(width, cx + radius_x)
        y1, y2 = max(0, cy - radius_y), min(height, cy + radius_y)
        patch = screen[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
        green = cv.inRange(hsv, (38, 120, 165), (52, 255, 255))
        contours, _ = cv.findContours(green, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        square_area = float(square_width * square_height)
        for contour in contours:
            area = cv.contourArea(contour)
            if not 0.015 * square_area <= area <= 0.35 * square_area:
                continue
            x, y, w, h = cv.boundingRect(contour)
            if h == 0 or not 0.6 <= w / float(h) <= 1.5:
                continue
            inset = patch[y:y + h, x:x + w]
            inset_hsv = cv.cvtColor(inset, cv.COLOR_BGR2HSV)
            white = cv.inRange(inset_hsv, (0, 0, 210), (179, 70, 255))
            if cv.countNonZero(white) >= max(4, int(0.004 * square_area)):
                return True
        return False

    @staticmethod
    def _has_draw_badge(screen, center, square_width, square_height):
        """Detect Chess.com's neutral circular ½ badge beside a king."""
        height, width = screen.shape[:2]
        cx, cy = map(float, center)
        badge_x = int(cx + 0.44 * square_width)
        badge_y = int(cy - 0.34 * square_height)
        radius = max(10, int(0.32 * min(square_width, square_height)))
        x1, x2 = max(0, badge_x - radius), min(width, badge_x + radius + 1)
        y1, y2 = max(0, badge_y - radius), min(height, badge_y + radius + 1)
        patch = screen[y1:y2, x1:x2]
        if patch.shape[0] < radius or patch.shape[1] < radius:
            return False
        hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
        local_x = badge_x - x1
        local_y = badge_y - y1
        yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        circle = (
            (xx - local_x) ** 2 + (yy - local_y) ** 2
            <= (0.78 * radius) ** 2
        )
        circle_pixels = int(np.count_nonzero(circle))
        if circle_pixels == 0:
            return False
        neutral_dark = (
            (hsv[:, :, 2] <= 115)
            & (hsv[:, :, 1] <= 105)
            & circle
        )
        glyph_white = (
            (hsv[:, :, 2] >= 190)
            & (hsv[:, :, 1] <= 90)
            & circle
        )
        dark_ratio = np.count_nonzero(neutral_dark) / float(circle_pixels)
        white_ratio = np.count_nonzero(glyph_white) / float(circle_pixels)
        return dark_ratio >= 0.38 and 0.045 <= white_ratio <= 0.32

    @staticmethod
    def _red_badge_features(screen, center, square_width, square_height):
        """Return shared colour/geometry features for a red king badge."""
        height, width = screen.shape[:2]
        cx, cy = map(float, center)
        badge_x = int(cx + 0.44 * square_width)
        badge_y = int(cy - 0.34 * square_height)
        radius = max(10, int(0.32 * min(square_width, square_height)))
        x1, x2 = max(0, badge_x - radius), min(width, badge_x + radius + 1)
        y1, y2 = max(0, badge_y - radius), min(height, badge_y + radius + 1)
        patch = screen[y1:y2, x1:x2]
        if patch.shape[0] < radius or patch.shape[1] < radius:
            return None
        hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
        local_x = badge_x - x1
        local_y = badge_y - y1
        yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        dx = xx - local_x
        dy = yy - local_y
        distance = np.sqrt(dx ** 2 + dy ** 2)
        badge_circle = distance <= 0.78 * radius
        circle_pixels = int(np.count_nonzero(badge_circle))
        if circle_pixels == 0:
            return None
        red = (
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 130)
            & badge_circle
        )
        white = (
            (hsv[:, :, 2] >= 190)
            & (hsv[:, :, 1] <= 90)
            & badge_circle
        )
        red_ratio = np.count_nonzero(red) / float(circle_pixels)
        white_ratio = np.count_nonzero(white) / float(circle_pixels)
        return (
            radius,
            local_x,
            local_y,
            xx,
            yy,
            distance,
            white,
            red_ratio,
            white_ratio,
        )

    @classmethod
    def _has_checkmate_badge(cls, screen, center, square_width, square_height):
        """Detect Chess.com's red result badge beside the losing king."""
        features = cls._red_badge_features(
            screen, center, square_width, square_height
        )
        if features is None:
            return False
        red_ratio = features[-2]
        white_ratio = features[-1]
        return red_ratio >= 0.30 and 0.025 <= white_ratio <= 0.36

    @classmethod
    def _has_timeout_badge(cls, screen, center, square_width, square_height):
        """Detect the red badge containing a white clock face."""
        features = cls._red_badge_features(
            screen, center, square_width, square_height
        )
        if features is None:
            return False
        (
            radius,
            local_x,
            local_y,
            xx,
            yy,
            _distance,
            white,
            red_ratio,
            _white_ratio,
        ) = features
        if red_ratio < 0.25:
            return False

        # A clock has a white ring spanning most directions around its centre.
        # Other red result icons have white glyphs but no near-complete ring.
        ring_radius = 0.40 * radius
        probe_radius = max(1, int(0.08 * radius))
        ring_hits = 0
        for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            probe_x = local_x + ring_radius * np.cos(angle)
            probe_y = local_y + ring_radius * np.sin(angle)
            probe = (
                (xx - probe_x) ** 2 + (yy - probe_y) ** 2
                <= probe_radius ** 2
            )
            if np.count_nonzero(white & probe) >= 2:
                ring_hits += 1
        return ring_hits >= 9

    @classmethod
    def from_screen(
        cls,
        screen,
        board_rect,
        board,
        field_coordinates,
        square_width,
        square_height,
        player_is_white,
    ):
        if screen is None or not isinstance(screen, np.ndarray) or screen.ndim < 2:
            return None
        x, y, width, height = map(int, board_rect)
        if width <= 0 or height <= 0:
            return None
        crop = screen[max(0, y):y + height, max(0, x):x + width]
        if crop.shape[0] < height // 2 or crop.shape[1] < width // 2:
            return None
        modal_bounds = cls._modal_bounds(crop)
        if modal_bounds is None:
            return None

        winners = []
        draw_badges = []
        checkmate_badges = []
        timeout_badges = []
        for colour in (chess.WHITE, chess.BLACK):
            king_square = board.king(colour)
            square_name = chess.square_name(king_square) if king_square is not None else None
            center = field_coordinates.get(square_name) if square_name else None
            if center and cls._has_crown(screen, center, square_width, square_height):
                winners.append(colour)
            if center and cls._has_draw_badge(
                screen, center, square_width, square_height
            ):
                draw_badges.append(colour)
            if center:
                if cls._has_timeout_badge(
                    screen, center, square_width, square_height
                ):
                    timeout_badges.append(colour)
                elif cls._has_checkmate_badge(
                    screen, center, square_width, square_height
                ):
                    checkmate_badges.append(colour)

        # The neutral ½ badge is an explicit result marker. Prefer it over a
        # nearby winner-shaped colour patch, which can be produced by check or
        # other board decorations while the result modal is visible.
        if draw_badges:
            return GameResult("draw", "draw", None, "overlay")

        if len(timeout_badges) == 1:
            winner = not timeout_badges[0]
            result = "win" if winner == player_is_white else "loss"
            return GameResult(result, "timeout", winner, "overlay")

        if len(checkmate_badges) == 1:
            winner = not checkmate_badges[0]
            result = "win" if winner == player_is_white else "loss"
            return GameResult(result, "checkmate", winner, "overlay")

        winner = winners[0] if len(winners) == 1 else None
        if winner is None:
            return None
        result = "win" if winner == player_is_white else "loss"
        return GameResult(result, "external_result", winner, "overlay")
