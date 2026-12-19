from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .GameEndDetector import GameEndDetector, GameResult


@dataclass(frozen=True)
class PuzzleMoveConfirmation:
    confirmed: bool
    opponent_move: str | None = None
    cancelled: bool = False
    next_puzzle: "PuzzleBattlePosition | None" = None
    failed: bool = False

    def __post_init__(self):
        terminal_flags = int(bool(self.cancelled)) + int(bool(self.failed))
        if terminal_flags > 1 or (self.confirmed and terminal_flags):
            raise ValueError("Puzzle move confirmation has contradictory states")
        if (self.opponent_move or self.next_puzzle) and not self.confirmed:
            raise ValueError("Puzzle reply data requires a confirmed move")


@dataclass(frozen=True)
class PuzzleBattlePosition:
    """A stable, fully validated position for the next Puzzle Battle board."""

    board: chess.Board
    player_is_white: bool

    def __post_init__(self):
        if self.board.turn != bool(self.player_is_white):
            raise ValueError("Puzzle Battle orientation must match the side to move")
        object.__setattr__(self, "board", self.board.copy(stack=False))


class PuzzleBattleResultDetector:
    """Read the final left-player/right-opponent scores from the Battle modal."""

    END_TITLES = ("Ván cờ kết thúc", "Game over")

    @classmethod
    @lru_cache(maxsize=1)
    def _title_templates(cls):
        templates = []
        font_paths = [path for path in PuzzleTurnDetector.FONT_PATHS if path.exists()]
        if not font_paths:
            font_paths = [None]
        for title in cls.END_TITLES:
            for font_path in font_paths:
                for size in range(18, 31, 2):
                    templates.append(PuzzleTurnDetector._text_template(
                        title, font_path, size, 0, 255
                    ))
        return templates

    @classmethod
    def _has_end_title(cls, modal_gray):
        title_region = modal_gray[:max(1, int(modal_gray.shape[0] * 0.3)), :]
        for template in cls._title_templates():
            if (
                template.shape[0] <= title_region.shape[0]
                and template.shape[1] <= title_region.shape[1]
                and float(cv.minMaxLoc(cv.matchTemplate(
                    title_region, template, cv.TM_CCOEFF_NORMED
                ))[1]) >= 0.52
            ):
                return True
        return False

    @classmethod
    @lru_cache(maxsize=1)
    def _digit_contours(cls):
        contours = {digit: [] for digit in range(10)}
        font_paths = [
            path for path in PuzzleTurnDetector.FONT_PATHS
            if path.exists() and path.stem.lower() in {"arialbd", "seguisb"}
        ]
        if not font_paths:
            font_paths = [None]
        for digit in range(10):
            for font_path in font_paths:
                template = PuzzleTurnDetector._text_template(
                    str(digit), font_path, 42, 0, 255
                )
                binary = np.uint8(template > 127) * 255
                found, _ = cv.findContours(
                    binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
                )
                if found:
                    contours[digit].append(max(found, key=cv.contourArea))
        return contours

    @classmethod
    def _classify_digit(cls, contour):
        x, y, width, height = cv.boundingRect(contour)
        aspect = width / float(max(1, height))
        best = (float("inf"), None)
        for digit, templates in cls._digit_contours().items():
            for template in templates:
                tx, ty, tw, th = cv.boundingRect(template)
                template_aspect = tw / float(max(1, th))
                score = cv.matchShapes(contour, template, cv.CONTOURS_MATCH_I1, 0.0)
                score += abs(aspect - template_aspect) * 0.18
                if score < best[0]:
                    best = (score, digit)
        return best[1] if best[0] <= 1.0 else None

    @classmethod
    def _read_score(cls, modal_gray, left_half):
        height, width = modal_gray.shape[:2]
        x1 = int(width * (0.08 if left_half else 0.52))
        x2 = int(width * (0.48 if left_half else 0.92))
        y1, y2 = int(height * 0.24), int(height * 0.72)
        region = modal_gray[y1:y2, x1:x2]
        _, binary = cv.threshold(region, 175, 255, cv.THRESH_BINARY)
        found, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in found:
            x, y, digit_width, digit_height = cv.boundingRect(contour)
            if digit_height < max(12, int(height * 0.09)):
                continue
            if digit_height > int(height * 0.28) or digit_width < 2:
                continue
            if cv.contourArea(contour) < digit_height * 0.08:
                continue
            digit = cls._classify_digit(contour)
            if digit is not None:
                candidates.append((x, digit, digit_height))
        if not candidates:
            return None
        tallest = max(item[2] for item in candidates)
        digits = [item for item in candidates if item[2] >= tallest * 0.75]
        digits.sort()
        return int("".join(str(item[1]) for item in digits))

    @classmethod
    def from_screen(cls, screen, board_rect):
        if screen is None or board_rect is None:
            return None
        x, y, width, height = map(int, board_rect)
        board_image = screen[y:y + height, x:x + width]
        if board_image.size == 0:
            return None
        bounds = GameEndDetector._modal_bounds(board_image)
        if bounds is None:
            return None
        modal_x, modal_y, modal_width, modal_height = bounds
        modal = board_image[
            modal_y:modal_y + modal_height, modal_x:modal_x + modal_width
        ]
        gray = cv.cvtColor(modal, cv.COLOR_BGR2GRAY)
        if not cls._has_end_title(gray):
            return None
        player_score = cls._read_score(gray, True)
        opponent_score = cls._read_score(gray, False)
        if player_score is None or opponent_score is None:
            return None
        outcome = (
            "win" if player_score > opponent_score
            else "loss" if player_score < opponent_score
            else "draw"
        )
        return GameResult(
            outcome,
            "puzzle_battle_finished",
            None,
            "puzzle",
            player_score=player_score,
            opponent_score=opponent_score,
        )


class PuzzleTurnDetector:
    """Recognize Chess.com's small White/Black-to-move puzzle prompt."""

    PHRASES = {
        True: (
            "White to move",
            "White to\nmove",
            "Đến lượt quân trắng",
            "Đến lượt quân\ntrắng",
        ),
        False: (
            "Black to move",
            "Black to\nmove",
            "Đến lượt quân đen",
            "Đến lượt quân\nđen",
        ),
    }
    CUE_PHRASES = {
        True: ("White to move", "quân trắng"),
        False: ("Black to move", "quân đen"),
    }
    UNIVERSAL_TURN_CUES = (
        "Đến lượt quân",
        "Đến lượt",
        "to move",
        "White to move",
        "Black to move",
        "White to",
        "Black to",
    )
    MINIMUM_SCORE = 0.62
    MINIMUM_MARGIN = 0.035
    FONT_PATHS = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/seguisb.ttf"),
    )

    @staticmethod
    def _text_template(phrase, font_path, size, background, foreground):
        font = (
            ImageFont.truetype(str(font_path), size)
            if font_path is not None
            else ImageFont.load_default()
        )
        probe = Image.new("L", (320, 80), background)
        bounds = ImageDraw.Draw(probe).textbbox((0, 0), phrase, font=font)
        width = bounds[2] - bounds[0]
        height = bounds[3] - bounds[1]
        image = Image.new("L", (width + 12, height + 12), background)
        ImageDraw.Draw(image).text(
            (6 - bounds[0], 6 - bounds[1]),
            phrase,
            font=font,
            fill=foreground,
        )
        return np.asarray(image, dtype=np.uint8)

    @classmethod
    @lru_cache(maxsize=None)
    def _templates(cls):
        templates = {label: [] for label in cls.PHRASES}
        font_paths = [path for path in cls.FONT_PATHS if path.exists()]
        if not font_paths:
            font_paths = [None]
        for label, phrases in cls.PHRASES.items():
            if isinstance(phrases, str):
                phrases = (phrases,)
            for phrase in phrases:
                for font_path in font_paths:
                    for size in range(8, 23):
                        templates[label].append(
                            cls._text_template(
                                phrase, font_path, size, 255, 25
                            )
                        )

        return templates

    @classmethod
    @lru_cache(maxsize=None)
    def _dark_templates(cls):
        """Build a small white-on-dark set for the adjacent Battle card."""
        templates = {label: [] for label in cls.PHRASES}
        font_paths = [
            path for path in cls.FONT_PATHS
            if path.exists() and path.stem.lower() in {"arialbd", "seguisb"}
        ]
        if not font_paths:
            font_paths = [None]
        for label, full_phrases in cls.PHRASES.items():
            phrases = cls.CUE_PHRASES.get(label) or full_phrases
            if isinstance(phrases, str):
                phrases = (phrases,)
            for phrase in phrases:
                for font_path in font_paths:
                    for size in range(20, 29):
                        templates[label].append(
                            cls._text_template(
                                phrase, font_path, size, 0, 255
                            )
                        )
        return templates

    @staticmethod
    def _inside_board(location, template, board_rect):
        if board_rect is None:
            return False
        x, y = location
        height, width = template.shape[:2]
        center_x = x + width / 2
        center_y = y + height / 2
        board_x, board_y, board_width, board_height = map(float, board_rect)
        return (
            board_x <= center_x <= board_x + board_width
            and board_y <= center_y <= board_y + board_height
        )

    @staticmethod
    def _prompt_regions(screen, gray, board_rect):
        if screen.ndim == 2:
            colour = cv.cvtColor(screen, cv.COLOR_GRAY2BGR)
        else:
            colour = screen[..., :3]
        hsv = cv.cvtColor(colour, cv.COLOR_BGR2HSV)
        light = cv.inRange(hsv, (0, 0, 232), (179, 65, 255))
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (9, 5))
        light = cv.morphologyEx(light, cv.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv.findContours(light, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        screen_height, screen_width = gray.shape[:2]
        regions = []
        for contour in contours:
            x, y, width, height = cv.boundingRect(contour)
            if not (100 <= width <= min(600, int(screen_width * 0.75))):
                continue
            if not (45 <= height <= min(260, int(screen_height * 0.45))):
                continue
            if cv.contourArea(contour) < 0.45 * width * height:
                continue
            padding = 6
            x1, y1 = max(0, x - padding), max(0, y - padding)
            x2 = min(screen_width, x + width + padding)
            y2 = min(screen_height, y + height + padding)
            regions.append((gray[y1:y2, x1:x2], (x1, y1)))

        return regions

    @staticmethod
    def _dark_prompt_region(gray, board_rect):
        if board_rect is None:
            return []
        screen_height, screen_width = gray.shape[:2]
        board_x, board_y, board_width, board_height = map(float, board_rect)
        x1 = max(0, int(board_x + board_width))
        y1 = max(0, int(board_y - board_height * 0.04))
        x2 = min(screen_width, int(x1 + max(260, min(420, board_width * 0.65))))
        y2 = min(screen_height, int(board_y + max(120, board_height * 0.20)))
        if x2 - x1 < 100 or y2 - y1 < 45:
            return []
        return [(gray[y1:y2, x1:x2], (x1, y1))]

    @classmethod
    def _best_score(cls, regions, templates, board_rect):
        best = -1.0
        for region, origin in regions:
            for template in templates:
                if (
                    region.shape[0] < template.shape[0]
                    or region.shape[1] < template.shape[1]
                ):
                    continue
                scores = cv.matchTemplate(region, template, cv.TM_CCOEFF_NORMED)
                _, score, _, location = cv.minMaxLoc(scores)
                absolute_location = (
                    origin[0] + location[0], origin[1] + location[1]
                )
                if not cls._inside_board(
                    absolute_location, template, board_rect
                ):
                    best = max(best, float(score))
        return best

    def _detect_label(self, screen, board_rect=None):
        if screen is None or not isinstance(screen, np.ndarray) or screen.ndim < 2:
            return None
        if screen.ndim == 2:
            gray = screen.astype(np.uint8, copy=False)
        else:
            gray = cv.cvtColor(screen[..., :3], cv.COLOR_BGR2GRAY)
        searches = (
            (self._prompt_regions(screen, gray, board_rect), self._templates()),
            (self._dark_prompt_region(gray, board_rect), self._dark_templates()),
        )
        for regions, templates_by_label in searches:
            if not regions:
                continue
            scores = {
                label: self._best_score(regions, templates, board_rect)
                for label, templates in templates_by_label.items()
            }
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            if ranked[0][1] < self.MINIMUM_SCORE:
                continue
            if ranked[0][1] - ranked[1][1] < self.MINIMUM_MARGIN:
                continue
            return ranked[0][0]
        return None

    @classmethod
    def _detect_square_turn(cls, region_gray):
        h_reg, w_reg = region_gray.shape[:2]
        if h_reg < 30 or w_reg < 50:
            return None

        best_score = 0.0
        best_loc = None
        for fp in cls.FONT_PATHS:
            if not fp.exists():
                continue
            for sz in (8, 9, 10, 11, 12, 14, 16, 18):
                for cue in cls.UNIVERSAL_TURN_CUES:
                    tmpl = cls._text_template(cue, fp, sz, 255, 25)
                    if tmpl.shape[0] > h_reg or tmpl.shape[1] > w_reg:
                        continue
                    res = cv.matchTemplate(region_gray, tmpl, cv.TM_CCOEFF_NORMED)
                    score, loc = cv.minMaxLoc(res)[1:4:2]
                    if score > best_score:
                        best_score = score
                        best_loc = loc

        if best_score < 0.60 or best_loc is None:
            return None

        _, binary = cv.threshold(region_gray, 200, 255, cv.THRESH_BINARY_INV)
        contours, _ = cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

        candidates = []
        for c in contours:
            x, y, w, h = cv.boundingRect(c)
            if not (7 <= w <= 32 and 7 <= h <= 32):
                continue
            aspect = w / float(h)
            if not (0.72 <= aspect <= 1.38):
                continue
            if y > int(h_reg * 0.70):
                continue
            if not (best_loc[0] - 55 <= x <= best_loc[0] + 35):
                continue
            if abs(y - best_loc[1]) > 25:
                continue

            margin_x = max(2, w // 4)
            margin_y = max(2, h // 4)
            inner = region_gray[y + margin_y : y + h - margin_y, x + margin_x : x + w - margin_x]
            if inner.size == 0:
                continue
            inner_mean = float(np.mean(inner))

            border_top = region_gray[y, x:x+w]
            border_bot = region_gray[y+h-1, x:x+w]
            border_left = region_gray[y:y+h, x]
            border_right = region_gray[y:y+h, x+w-1]
            border_edge = np.concatenate([border_top, border_bot, border_left, border_right])
            border_mean = float(np.mean(border_edge))

            pad = 4
            y1, y2 = max(0, y - pad), min(h_reg, y + h + pad)
            x1, x2 = max(0, x - pad), min(w_reg, x + w + pad)
            surrounding_mean = float(np.mean(region_gray[y1:y2, x1:x2]))

            if inner_mean >= 195 and border_mean < 215 and (inner_mean - border_mean >= 20):
                candidates.append((True, abs(x - best_loc[0])))
            elif inner_mean <= 115 and surrounding_mean >= 165:
                candidates.append((False, abs(x - best_loc[0])))

        if candidates:
            candidates.sort(key=lambda item: item[1])
            return candidates[0][0]
        return None

    def detect_side_to_move(self, screen, board_rect=None):
        label = self._detect_label(screen, board_rect)
        if label is not None:
            return label
        if screen is None or not isinstance(screen, np.ndarray) or screen.ndim < 2:
            return None
        if screen.ndim == 2:
            gray = screen.astype(np.uint8, copy=False)
        else:
            gray = cv.cvtColor(screen[..., :3], cv.COLOR_BGR2GRAY)

        prompt_regs = self._prompt_regions(screen, gray, board_rect)
        for reg, origin in prompt_regs:
            sq_turn = self._detect_square_turn(reg)
            if sq_turn is not None:
                return sq_turn
        return None


class PuzzleResultDetector(PuzzleTurnDetector):
    """Recognize explicit success/failure evidence from the puzzle coach card."""

    PHRASES = {
        "solved": (
            "Puzzle Complete!",
            "Puzzle Complete",
            "You solved it!",
            "You solved it",
            "Hoàn thành thế cờ!",
            "Hoàn thành thế cờ",
            "Bạn đã giải đúng!",
            "Bạn đã giải đúng",
            "Chính xác!",
            "Chính xác",
            "Xuất sắc!",
            "Xuất sắc",
            "Tuyệt vời!",
            "Tuyệt vời",
        ),
        "failed": (
            "Try again",
            "Sai",
            "Sai.",
            "This wasn't the way forward",
            "wasn't the way forward",
            "give it another try",
            "give it another",
            "another try",
            "This wasn't",
            "You missed a key idea",
            "Missed a key idea",
            "Want to give it another try",
            "That wasn't it",
            "That's not the move",
            "Incorrect move",
            "Puzzle failed",
            "Thử lại",
            "Đó không phải nước đi",
            "Nước đi không chính xác",
            "Thế cờ thất bại",
            "Không đúng",
        ),
    }
    CUE_PHRASES = {
        "solved": (
            "Puzzle Complete", "solved it", "Hoàn thành", "giải đúng", "Chính xác",
            "Xuất sắc", "Tuyệt vời",
        ),
        "failed": (
            "Try again", "missed a key idea", "give it another try",
            "wasn't the way forward", "way forward", "wasn't it",
            "not the move", "Incorrect move", "Puzzle failed",
            "Thử lại", "không phải nước đi", "không chính xác", "thất bại",
            "Sai", "This wasn't", "another try",
        ),
    }

    def detect_result(self, screen, board_rect=None):
        return self._detect_label(screen, board_rect=board_rect)
