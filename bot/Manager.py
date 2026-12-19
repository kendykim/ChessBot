import ctypes
import sys
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import cv2 as cv
import numpy as np
import pyautogui
from PyQt5 import QtGui, sip, uic
from PyQt5.QtWidgets import (
    QApplication,
    QBoxLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QComboBox,
    QGraphicsDropShadowEffect,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from PyQt5.QtCore import QEvent, QObject, QPoint, QRectF, QThread, QTimer, Qt, pyqtSignal

from .ChessBoard import ChessBoard
from .config import Config, parse_mouse_waypoints
from .ImageDetection import ImageDetection
from .MouseControl import MouseControl
from .MarqueeLabel import MarqueeLabel
from .PositionRecognizer import PositionRecognizer
from .PuzzleMode import (
    PuzzleBattlePosition,
    PuzzleBattleResultDetector,
    PuzzleMoveConfirmation,
    PuzzleResultDetector,
    PuzzleTurnDetector,
)
from .EngineFactory import (
    EngineConfigurationError,
    create_engine_manager,
    create_puzzle_engine_manager,
    create_rescue_engine_manager,
)
from .GameEndDetector import GameEndDetector, GameResult
from .HumanReasoning import HumanReasoning
from .HumanV4 import HumanV4
from .logger import Logger
from .OpponentAnalyzer import MINIMUM_SAMPLES, OpponentAnalyzer
from .RodentStyle import discover_rodent_styles, load_rodent_style
from .SettingsWindow import SettingsWindow
from .StockfishManager import StockfishManager
from .i18n import translate
from .theme import (
    ThemeController,
    apply_native_title_bar,
    apply_theme_palette,
    main_window_stylesheet,
    theme_color,
)


def choose_non_overlapping_position(board, window, screen, margin=12):
    """Choose a window origin that does not cover the captured board."""
    bx, by, bw, bh = map(int, board)
    wx, wy, ww, wh = map(int, window)
    sx, sy, sw, sh = map(int, screen)

    def overlaps(x, y):
        return x < bx + bw and x + ww > bx and y < by + bh and y + wh > by

    if not overlaps(wx, wy):
        return wx, wy
    candidates = (
        (bx + bw + margin, min(max(wy, sy), sy + sh - wh)),
        (bx - ww - margin, min(max(wy, sy), sy + sh - wh)),
        (min(max(wx, sx), sx + sw - ww), by + bh + margin),
        (min(max(wx, sx), sx + sw - ww), by - wh - margin),
    )
    for x, y in candidates:
        if sx <= x and sy <= y and x + ww <= sx + sw and y + wh <= sy + sh:
            if not overlaps(x, y):
                return int(x), int(y)
    return None


def infer_turn_from_initial_position(placement):
    """Infer the turn for the initial position or any position after White's first move."""
    initial = chess.Board()
    if initial.board_fen() == placement:
        return chess.WHITE
    for move in initial.legal_moves:
        candidate = initial.copy(stack=False)
        candidate.push(move)
        if candidate.board_fen() == placement:
            return chess.BLACK
    return None


def recognition_is_reliable(result):
    """Allow a few highlighted/noisy squares without trusting a weak board."""
    minimum = float(getattr(result, "minimum_confidence", 0.0))
    mean = float(getattr(result, "mean_confidence", minimum))
    confidences = tuple(getattr(result, "confidences", ()) or (minimum,))
    weak_squares = sum(value < 0.35 for value in confidences)
    return bool(
        result.is_plausible
        and mean >= 0.70
        and weak_squares <= 4
    )


def engine_status_text(config, language):
    engine_type = getattr(config, "engine_type", "stockfish")
    if engine_type == "kitty":
        return translate(language, "engine_kitty", depth=config.kitty_depth)
    if engine_type == "maia":
        return translate(language, "engine_maia", elo=config.maia_elo)
    if engine_type == "lc0":
        return translate(language, "engine_lc0", elo=config.lc0_elo)
    return translate(language, "engine_elo", elo=config.engine_elo)



class Manager(QObject):
    
    finished = pyqtSignal()
    stopped_bot = pyqtSignal()
    
    progress = pyqtSignal(int)
    show_image = pyqtSignal(str)
    write_label = pyqtSignal(str)
    update_elo_status = pyqtSignal(str)
    bot_move_update = pyqtSignal(str)
    opponent_move_update = pyqtSignal(str)
    opponent_analysis_update = pyqtSignal(str)
    opponent_analysis_report_update = pyqtSignal(object)
    game_result_update = pyqtSignal(object)
    reasoning_update = pyqtSignal(str)
    playing_style_update = pyqtSignal(str)
    auto_move_update = pyqtSignal()
    board_found = pyqtSignal(bool)
    board_state_changed = pyqtSignal(str)
    player_color_detected = pyqtSignal(bool)

    set_board_coordinates = pyqtSignal(list)
    set_field_height = pyqtSignal(int)
    set_field_width = pyqtSignal(int)
    set_board_height = pyqtSignal(int)
    set_board_width = pyqtSignal(int)


    path = "pictures/"
    turn_img = f"{path}turn_screen.png"
    game_running = True
    bar_update_counter = 0
    moves_counter = 0
    auto_move = False
    first_move = True
    game_stopped = False
    def __init__(self, parant, logger: Logger, auto_move = None, board_coordinates = None, field_height = None, field_width = None, board_height = None, board_width = None, initial_board_fen = None, initial_player_is_white = None):
        super(Manager, self).__init__()
        
        # The worker's run loop occupies its QThread event loop. Direct connections
        # make Stop and auto-move changes effective immediately and only mutate flags.
        parant.stopped.connect(self.stopped, Qt.DirectConnection)
        if hasattr(parant, "pause_changed"):
            parant.pause_changed.connect(self.set_paused, Qt.DirectConnection)
        parant.automatic_move_change.connect(self.checkbox_change, Qt.DirectConnection)
        if hasattr(parant, "player_color_change"):
            parant.player_color_change.connect(self.player_color_changed, Qt.DirectConnection)
        
        self.logger = logger
        self.config = Config()
        self.language = self.config.language
        self.board_coordinates = board_coordinates
        self.field_height = field_height
        self.field_width = field_width
        self.board_height = board_height
        self.board_width = board_width
        self.puzzle_solver_enabled = bool(self.config.puzzle_solver_enabled)
        self.puzzle_solver_always = bool(self.config.puzzle_solver_always)
        self.puzzle_battle_enabled = bool(self.config.puzzle_battle_enabled)
        self.puzzle_mode = False
        self._puzzle_highlight_side_to_move = None
        self._puzzle_highlight_player_is_white = None
        self.auto_move = auto_move
        self.initial_board_fen = initial_board_fen
        self.initial_player_is_white = initial_player_is_white
        self.player_is_white = initial_player_is_white
        self.player_colour_is_automatic = initial_player_is_white is None
        self.locked_player_is_white = initial_player_is_white
        self.game_running = True
        self.game_stopped = False
        self.paused = False
        self.first_move = True
        self.bar_update_counter = 0
        self.auto_move_failures = 0
        self.pending_resync = None
        self._position_recognizer = None
        self._puzzle_turn_detector = None
        self._puzzle_result_detector = None
        self._puzzle_wait_started = None
        self._puzzle_result_signature = None
        self._puzzle_result_hits = 0
        self._puzzle_prompt_sync_candidate = None
        self._puzzle_prompt_sync_hits = 0
        self._puzzle_rejected_moves = {}
        self._puzzle_retry_waiting = False
        self._puzzle_retry_reset_hits = 0
        self._puzzle_last_rejected_move = None
        self._puzzle_battle_candidate = None
        self._puzzle_battle_candidate_hits = 0
        self._puzzle_battle_failure_hits = 0
        self._puzzle_recovery_current_hits = 0
        self.puzzle_battle_count = 0
        self.human_reasoning = HumanReasoning(self.config)
        self.current_turn_decision = None
        self.maia_risk_reduction = self.config.maia_risk_reduction
        self.rodent_style = (
            load_rodent_style(getattr(self.config, "maia_rodent_style", "default"))
            if getattr(self.config, "maia_rodent_style", "default") != "default"
            else None
        )
        self.opponent_analyzer = None
        self.opponent_analysis_engine = None
        self._owns_opponent_analysis_engine = False
        self._opponent_analysis_executor = None
        self.adaptive_stockfish_engine = None
        self.maia_rescue_engine = None
        self.engine_manager = None
        self._adaptive_rescue_active = False
        self._endgame_rescue_active = False
        self.last_opponent_report = None
        self._last_game_end_check = 0.0
        self._overlay_end_hits = 0
        self._overlay_end_signature = None
        self._game_result_emitted = False
        self._engine_shutdown_lock = threading.RLock()
        self._engine_shutdown_thread = None

    def position_recognizer(self):
        if self._position_recognizer is None:
            self._position_recognizer = PositionRecognizer()
        return self._position_recognizer

    def detect_puzzle_mode_from_screen(self, screen, requested_player_is_white=None):
        """Classify puzzle mode, optionally forcing highlighted boards into it."""
        self._puzzle_highlight_side_to_move = None
        self._puzzle_highlight_player_is_white = None
        battle_enabled = getattr(self, "puzzle_battle_enabled", False)
        if not (getattr(self, "puzzle_solver_enabled", False) or battle_enabled):
            return False
        if screen is None:
            raise ValueError("Screenshot could not be loaded")
        x, y = map(int, self.board_coordinates[0])
        board_image = screen[
            y:y + int(self.board_height), x:x + int(self.board_width)
        ]
        if board_image.size == 0:
            raise ValueError("Board crop is empty")
        recognizer = self.position_recognizer()
        result = recognizer.recognize(
            board_image,
            None if battle_enabled else requested_player_is_white,
        )
        if not recognition_is_reliable(result):
            raise ValueError("Could not classify puzzle mode from an unreliable board")
        has_highlights = recognizer.has_last_move_highlights(board_image)
        prompt_side = None
        detector_fn = getattr(self, "puzzle_turn_detector", None)
        if callable(detector_fn):
            try:
                prompt_side = detector_fn().detect_side_to_move(
                    screen,
                    (x, y, self.board_width, self.board_height),
                )
            except Exception:
                prompt_side = None

        if prompt_side is not None:
            self._puzzle_highlight_side_to_move = bool(prompt_side)
            self._puzzle_highlight_player_is_white = (
                bool(prompt_side)
                if battle_enabled or requested_player_is_white is None
                else requested_player_is_white
            )
            return True

        if getattr(self, "puzzle_solver_always", False) or battle_enabled:
            side_to_move = None
            if has_highlights:
                side_to_move = recognizer.infer_white_to_move(
                    board_image, result, fallback=None
                )
            if battle_enabled:
                self._puzzle_highlight_player_is_white = (
                    bool(side_to_move) if side_to_move is not None else None
                )
            elif has_highlights:
                self._puzzle_highlight_player_is_white = bool(result.player_is_white)
            self._puzzle_highlight_side_to_move = (
                bool(side_to_move) if side_to_move is not None else None
            )
            return True
        if result.placement == chess.STARTING_BOARD_FEN:
            return False
        return not has_highlights

    def puzzle_turn_detector(self):
        if self._puzzle_turn_detector is None:
            self._puzzle_turn_detector = PuzzleTurnDetector()
        return self._puzzle_turn_detector

    def puzzle_result_detector(self):
        if self._puzzle_result_detector is None:
            self._puzzle_result_detector = PuzzleResultDetector()
        return self._puzzle_result_detector

    def puzzle_battle_failed(self, screen):
        """Require repeated explicit wrong-move feedback before stopping."""
        if not (
            getattr(self, "puzzle_mode", False)
            or getattr(self, "puzzle_battle_enabled", False)
        ):
            return False
        board_rect = (
            self.board_coordinates[0][0],
            self.board_coordinates[0][1],
            self.board_width,
            self.board_height,
        )
        detected = self.puzzle_result_detector().detect_result(
            screen, board_rect=board_rect
        )
        if detected == "failed":
            self._puzzle_battle_failure_hits = (
                getattr(self, "_puzzle_battle_failure_hits", 0) + 1
            )
        else:
            self._puzzle_battle_failure_hits = 0
        return self._puzzle_battle_failure_hits >= 2

    @staticmethod
    def board_field_coordinates(
        board_coordinates, field_width, field_height, player_is_white
    ):
        """Build square centres without touching screenshots during a battle."""
        start_x, start_y = map(int, board_coordinates[0])
        field_width = int(field_width)
        field_height = int(field_height)
        files = "abcdefgh" if player_is_white else "hgfedcba"
        ranks = "87654321" if player_is_white else "12345678"
        return {
            f"{file_name}{rank}": [
                start_x + column * field_width + field_width // 2,
                start_y + row * field_height + field_height // 2,
            ]
            for row, rank in enumerate(ranks)
            for column, file_name in enumerate(files)
        }

    def _reset_puzzle_battle_candidate(self):
        self._puzzle_battle_candidate = None
        self._puzzle_battle_candidate_hits = 0

    @staticmethod
    def _legal_moves_to_placement(board, placement):
        matches = []
        for legal_move in board.legal_moves:
            candidate = board.copy(stack=False)
            candidate.push(legal_move)
            if candidate.board_fen() == placement:
                matches.append(legal_move.uci())
        return matches

    @staticmethod
    def _placement_is_legal_successor(board, placement):
        return (
            placement == board.board_fen()
            or bool(Manager._legal_moves_to_placement(board, placement))
        )

    def observe_puzzle_battle_position(self, screen, current_board):
        """Return a new battle position only after two identical safe frames."""
        if not getattr(self, "puzzle_battle_enabled", False) or screen is None:
            return None
        try:
            x, y = map(int, self.board_coordinates[0])
            board_image = screen[
                y:y + int(self.board_height), x:x + int(self.board_width)
            ]
            if board_image.size == 0:
                Manager._reset_puzzle_battle_candidate(self)
                return None
            recognizer = self.position_recognizer()
            result = recognizer.recognize(board_image, None)
            if not recognition_is_reliable(result):
                Manager._reset_puzzle_battle_candidate(self)
                return None

            side_to_move = self.puzzle_turn_detector().detect_side_to_move(
                screen,
                (x, y, self.board_width, self.board_height),
            )
            if side_to_move is None:
                side_to_move = recognizer.infer_white_to_move(
                    board_image, result, fallback=None
                )
            if side_to_move is None:
                Manager._reset_puzzle_battle_candidate(self)
                return None
            side_to_move = bool(side_to_move)
            if bool(result.player_is_white) != side_to_move:
                # Sparse endgames can make pawn-distribution orientation
                # inference ambiguous. Once the Battle card identifies the
                # solver's side, recognize the square matrix again in that
                # explicit orientation instead of discarding a valid puzzle.
                result = recognizer.recognize(board_image, side_to_move)
                if not recognition_is_reliable(result):
                    Manager._reset_puzzle_battle_candidate(self)
                    return None
            if Manager._placement_is_legal_successor(
                current_board, result.placement
            ):
                Manager._reset_puzzle_battle_candidate(self)
                return None
            player_is_white = side_to_move
            board = chess.Board(result.fen(side_to_move))
            en_passant = recognizer.infer_en_passant_square(
                board_image, result, side_to_move
            )
            if isinstance(en_passant, str):
                board.ep_square = chess.parse_square(en_passant)
            if not board.is_valid():
                Manager._reset_puzzle_battle_candidate(self)
                return None
            signature = (board.fen(), player_is_white)
            if signature == getattr(self, "_puzzle_battle_candidate", None):
                self._puzzle_battle_candidate_hits += 1
            else:
                self._puzzle_battle_candidate = signature
                self._puzzle_battle_candidate_hits = 1
            if self._puzzle_battle_candidate_hits < 2:
                return None
            Manager._reset_puzzle_battle_candidate(self)
            return PuzzleBattlePosition(board, player_is_white)
        except (ValueError, RuntimeError, cv.error) as error:
            Manager._reset_puzzle_battle_candidate(self)
            self.logger.warning(f"Puzzle Battle transition recognition failed: {error}")
            return None

    def activate_puzzle_battle_position(self, chess_board, position):
        """Atomically replace local state when Chess.com loads the next puzzle."""
        chess_board.board = position.board.copy(stack=False)
        self.player_is_white = bool(position.player_is_white)
        self.locked_player_is_white = self.player_is_white
        self.field_Cords = Manager.board_field_coordinates(
            self.board_coordinates,
            self.field_width,
            self.field_height,
            self.player_is_white,
        )
        self.myturn = chess_board.getBoard().turn == self.player_is_white
        self.first_move = True
        self.pending_resync = None
        self.auto_move_failures = 0
        self._puzzle_wait_started = None
        self._puzzle_result_signature = None
        self._puzzle_result_hits = 0
        self._puzzle_battle_failure_hits = 0
        Manager._reset_puzzle_battle_candidate(self)
        self.puzzle_battle_count = getattr(self, "puzzle_battle_count", 0) + 1
        self.board_state_changed.emit(chess_board.getFen())
        self.player_color_detected.emit(self.player_is_white)
        self.write_label.emit(translate(
            self.language, "puzzle_battle_next", count=self.puzzle_battle_count
        ))
        self.reasoning_update.emit(translate(
            self.language, "puzzle_battle_verified"
        ))
        self.logger.info(
            f"Puzzle Battle advanced to puzzle {self.puzzle_battle_count}: "
            f"{chess_board.getFen()}"
        )

    def wait_for_puzzle_side(self, initial_screen=None, timeout=3.0):
        """Wait for Chess.com's White/Black-to-move prompt before puzzle play."""
        if not getattr(self, "puzzle_mode", False):
            return None, initial_screen
        screen = initial_screen
        started = time.monotonic() if timeout is not None else None
        while not self.game_stopped:
            if screen is not None:
                side = self.puzzle_turn_detector().detect_side_to_move(
                    screen,
                    (
                        self.board_coordinates[0][0],
                        self.board_coordinates[0][1],
                        self.board_width,
                        self.board_height,
                    ),
                )
                if side is not None:
                    return bool(side), screen
            self.write_label.emit(translate(
                getattr(self, "language", "vi"), "puzzle_waiting_side"
            ))
            if timeout is not None and time.monotonic() - started >= timeout:
                raise ValueError("Could not recognize the puzzle side-to-move prompt")
            time.sleep(0.2)
            screen = self.capture_screen_array()
        raise ValueError("Puzzle detection stopped")

    def requested_player_colour(self):
        """Keep an automatically detected colour fixed for this game."""
        if self.player_colour_is_automatic:
            return getattr(self, "locked_player_is_white", self.player_is_white)
        return self.player_is_white

    def saved_puzzle_side_to_move(self):
        """Reuse Detect Board's turn for a forced single-puzzle session."""
        if not (
            not getattr(self, "puzzle_battle_enabled", False)
            and getattr(self, "puzzle_solver_enabled", False)
            and getattr(self, "initial_board_fen", None)
        ):
            return None
        try:
            board = chess.Board(self.initial_board_fen)
            if getattr(self, "puzzle_solver_always", False) or board.board_fen() != chess.STARTING_BOARD_FEN:
                return bool(board.turn)
        except ValueError:
            return None
        return None

    def _initial_puzzle_side_from_screen(self, screen, saved_side):
        """Prefer the live Puzzle prompt; use persisted turn only as fallback."""
        if screen is not None:
            try:
                board_rect = (
                    self.board_coordinates[0][0],
                    self.board_coordinates[0][1],
                    self.board_width,
                    self.board_height,
                )
                live_side = self.puzzle_turn_detector().detect_side_to_move(
                    screen, board_rect=board_rect
                )
                if live_side is not None:
                    live_side = bool(live_side)
                    if saved_side is not None and live_side != bool(saved_side):
                        logger = getattr(self, "logger", None)
                        if logger is not None:
                            logger.info(
                                "Live Puzzle prompt overrides stale saved turn: "
                                f"saved={'white' if saved_side else 'black'}, "
                                f"live={'white' if live_side else 'black'}"
                            )
                    return live_side
            except (IndexError, TypeError, ValueError, cv.error) as error:
                logger = getattr(self, "logger", None)
                if logger is not None:
                    logger.debug(f"Could not read initial Puzzle turn prompt: {error}")
        return None if saved_side is None else bool(saved_side)

    def _select_initial_board(self, saved_board, recognized_board, puzzle_side_to_move):
        """Restore metadata when the visible placement still matches the saved board."""
        if saved_board is None:
            return recognized_board
        saved = saved_board.getBoard()
        recognized = recognized_board.getBoard()
        if saved.board_fen() != recognized.board_fen():
            return recognized_board
        if saved.turn == recognized.turn:
            return saved_board
        if self.puzzle_mode and puzzle_side_to_move is not None:
            saved.turn = recognized.turn
            # En-passant validity depends on whose turn it is and cannot be
            # recovered from pixels. Do not retain a right tied to the stale turn.
            saved.ep_square = None
            self.logger.info(
                "Corrected stale saved Puzzle turn from the live prompt while "
                "preserving position metadata"
            )
            return saved_board
        return recognized_board

    def lock_player_colour(self, player_is_white):
        player_is_white = bool(player_is_white)
        self.player_is_white = player_is_white
        if self.player_colour_is_automatic and self.locked_player_is_white is None:
            self.locked_player_is_white = player_is_white
        return self.requested_player_colour()

    def run(self):
        
        screenshot = pyautogui.screenshot()
        screenshot.save(self.turn_img)
        imageDet = ImageDetection(self, self.logger)
        puzzle_side_to_move = None
        
        try:
            configured_player_is_white = {
                "white": True,
                "black": False,
            }.get(self.config.player_color)
            requested_player_is_white = (
                self.initial_player_is_white
                if self.initial_player_is_white is not None
                else configured_player_is_white
            )
            if self.puzzle_battle_enabled:
                requested_player_is_white = None
            initial_screen = cv.imread(self.turn_img)
            saved_puzzle_side = self.saved_puzzle_side_to_move()
            if saved_puzzle_side is not None:
                self.puzzle_mode = True
                puzzle_side_to_move = self._initial_puzzle_side_from_screen(
                    initial_screen, saved_puzzle_side
                )
                if puzzle_side_to_move is not None:
                    requested_player_is_white = puzzle_side_to_move
            else:
                self.puzzle_mode = self.detect_puzzle_mode_from_screen(
                    initial_screen, requested_player_is_white
                )
            if self.puzzle_mode:
                if puzzle_side_to_move is None:
                    puzzle_side_to_move = self._puzzle_highlight_side_to_move
                if puzzle_side_to_move is None:
                    puzzle_side_to_move, ready_screen = self.wait_for_puzzle_side(
                        initial_screen
                    )
                    cv.imwrite(self.turn_img, ready_screen)
                    requested_player_is_white = puzzle_side_to_move
                elif requested_player_is_white is None:
                    requested_player_is_white = (
                        self._puzzle_highlight_player_is_white
                    )
                if requested_player_is_white is None:
                    requested_player_is_white = (
                        puzzle_side_to_move
                        if puzzle_side_to_move is not None
                        else getattr(self, "current_player_is_white", True)
                    )
            self.field_Cords, player_is_white = imageDet.calculate_field_cords(
                self.board_coordinates[0], self.field_height, self.field_width, self,
                requested_player_is_white,
            )
        except (IndexError, TypeError, ValueError) as error:
            self.logger.error(f"Invalid board geometry: {error}")
            self.write_label.emit(translate(self.language, "board_not_visible"))
            self.game_stopped = True
            self.stopped_bot.emit()
            return
        saved_board = None
        if self.initial_board_fen:
            try:
                saved_board = ChessBoard(self.initial_board_fen)
            except ValueError as error:
                self.logger.warning(f"Invalid saved board state: {error}")

        try:
            recognized_board, recognized_player_is_white = self.recognize_position_from_file(
                self.turn_img,
                player_is_white,
                fallback_white_to_move=(
                    saved_board.getBoard().turn if saved_board is not None else None
                ),
                fallback_placement=(
                    saved_board.getBoard().board_fen() if saved_board is not None else None
                ),
                puzzle_side_to_move=puzzle_side_to_move,
            )
        except (ValueError, RuntimeError, cv.error) as error:
            self.logger.error(f"Initial position synchronization failed: {error}")
            self.write_label.emit(translate(self.language, "position_recognition_failed"))
            self.game_stopped = True
            self.stopped_bot.emit()
            return

        # Preserve castling/en-passant metadata only when the saved state is the
        # exact position still visible. A different placement means a new game or
        # that the board changed while the bot was stopped, so the fresh screen wins.
        chessBoard = self._select_initial_board(
            saved_board, recognized_board, puzzle_side_to_move
        )
        if chessBoard is recognized_board:
            if self.initial_board_fen:
                self.logger.info("Discarded stale saved board state; synchronized from screen")
        player_is_white = recognized_player_is_white
        player_is_white = self.lock_player_colour(player_is_white)
        self.player_color_detected.emit(player_is_white)
        self.myturn = chessBoard.getBoard().turn == player_is_white
        self.logger.info(
            f"Turn sync: player={'white' if player_is_white else 'black'}, "
            f"board_turn={'white' if chessBoard.getBoard().turn else 'black'}, "
            f"myturn={self.myturn}"
        )
        if saved_board is chessBoard:
            self.logger.info(f"Restored board state: {self.initial_board_fen}")

        try:
            if self.puzzle_mode:
                engine_manager = create_puzzle_engine_manager(self.config)
            elif getattr(self.config, "delay_mode", "fixed") == "human_v4":
                engine_manager = HumanV4(self.config, self.logger)
            else:
                engine_manager = create_engine_manager(self.config)
            if not self._register_engine("engine_manager", engine_manager):
                self.stopped_bot.emit()
                return
            if isinstance(engine_manager, HumanV4):
                engine_manager.start()
                if self.game_stopped:
                    self.stopped_bot.emit()
                    return
            if hasattr(engine_manager, "observe_position"):
                engine_manager.observe_position(chessBoard.getBoard())
        except Exception as error:
            self.logger.error(f"Could not start chess engine: {error}")
            if isinstance(error, EngineConfigurationError):
                self.write_label.emit(
                    translate(
                        self.language,
                        error.translation_key,
                        **error.context,
                    )
                )
            else:
                self.write_label.emit(
                    translate(self.language, "engine_start_failed", error=str(error))
                )
            self.game_stopped = True
            self.shutdown_engines(force=True)
            self.stopped_bot.emit()
            return
        if (
            not self.puzzle_battle_enabled
            and not isinstance(engine_manager, HumanV4)
            and getattr(self.config, "engine_type", "stockfish") == "maia"
            and (
                getattr(self.config, "maia_adaptive_stockfish", False)
                or getattr(self.config, "maia_endgame_stockfish", False)
            )
            ):
            try:
                rescue_engine = create_rescue_engine_manager(self.config)
                self._register_engine("maia_rescue_engine", rescue_engine)
            except Exception as error:
                rescue_name = self._rescue_engine_name()
                self.logger.warning(f"Maia rescue engine could not start: {error}")
                self.reasoning_update.emit(translate(
                    self.language,
                    "adaptive_rescue_unavailable",
                    engine=rescue_name,
                    error=str(error),
                ))
        if self.config.opponent_analysis_enabled and not self.puzzle_battle_enabled:
            self.opponent_analyzer = OpponentAnalyzer(
                self.config.opponent_analysis_time_limit
            )
            try:
                analysis_engine = StockfishManager(
                    self.config.stockfish_path_name,
                    limit_strength=False,
                )
                if self._register_engine(
                    "opponent_analysis_engine", analysis_engine, owned=True
                ):
                    with self._engine_shutdown_lock:
                        if (
                            not self.game_stopped
                            and self.opponent_analysis_engine is analysis_engine
                        ):
                            self._opponent_analysis_executor = ThreadPoolExecutor(
                                max_workers=1,
                                thread_name_prefix="opponent-analysis",
                            )
            except Exception as error:
                self.logger.warning(
                    f"Opponent analysis engine could not start: {error}"
                )
                self.opponent_analyzer = None
                self.opponent_analysis_update.emit(translate(
                    self.language,
                    "opponent_analysis_unavailable",
                    error=str(error),
                ))
        bot_move = "xxx"
        opponent_move = "xxx"
        try:
            while self.game_running and not self.game_stopped:
                if self.paused:
                    time.sleep(0.05)
                    continue

                pending_resync = self.pending_resync
                if pending_resync is not None:
                    resync_success = False
                    for attempt in range(3):
                        try:
                            recovery_screen = (
                                self.capture_screen_array()
                                if self.puzzle_battle_enabled else None
                            )
                            overlay_result = self._poll_game_end_overlay(
                                chessBoard.getBoard(),
                                screen=recovery_screen,
                                force=True,
                            )
                            if overlay_result is not None:
                                self._queue_game_result(overlay_result)
                                resync_success = True
                                break
                            if self.puzzle_battle_enabled:
                                if self._recover_puzzle_battle_state(
                                    chessBoard, recovery_screen
                                ):
                                    resync_success = True
                                    break
                                raise ValueError(
                                    "Puzzle Battle board is still transitioning"
                                )
                            chessBoard, player_is_white = self.recognize_current_position(
                                pending_resync[0],
                                chessBoard.getBoard().turn,
                                chessBoard.getBoard().board_fen(),
                                fallback_fen=chessBoard.getFen(),
                            )
                            player_is_white = self.lock_player_colour(player_is_white)
                            self.field_Cords, _ = imageDet.calculate_field_cords(
                                self.board_coordinates[0],
                                self.field_height,
                                self.field_width,
                                self,
                                player_is_white,
                            )
                            self.player_color_detected.emit(player_is_white)
                            self.board_state_changed.emit(chessBoard.getFen())
                            self.myturn = chessBoard.getBoard().turn == player_is_white
                            self.first_move = True
                            self.pending_resync = None
                            # A successful full-position rebuild starts a new
                            # confirmation sequence. Do not let an earlier
                            # missed animation consume the second/fatal attempt.
                            self.auto_move_failures = 0
                            self._reset_opponent_analysis()
                            self.write_label.emit(translate(self.language, "position_resynced"))
                            imageDet = ImageDetection(self, self.logger)
                            self.show_new_image(self.turn_img, imageDet)
                            resync_success = True
                            break
                        except (ValueError, RuntimeError) as error:
                            self.logger.warning(
                                f"Position resync attempt {attempt + 1}/3 failed: {error}"
                            )
                            if attempt < 2:
                                time.sleep(0.4)
                    if not resync_success:
                        self.write_label.emit(translate(self.language, "position_recognition_failed"))
                        if self.puzzle_battle_enabled:
                            self.logger.warning(
                                "Puzzle Battle resync batch failed; continuing "
                                "recognition-only recovery"
                            )
                        else:
                            self.logger.error(
                                "Position resync permanently failed after retries"
                            )
                        if self._defer_failed_puzzle_battle_resync():
                            time.sleep(0.2)
                        continue
                    if not self.game_running:
                        break

                tmp_turn = self.myturn

                board_result = (
                    None
                    if self.puzzle_battle_enabled
                    else GameEndDetector.from_board(
                        chessBoard.getBoard(), self.player_is_white
                    )
                )
                if board_result is not None:
                    self._queue_game_result(board_result)
                    break
                overlay_result = self._poll_game_end_overlay(chessBoard.getBoard())
                if overlay_result is not None:
                    self._queue_game_result(overlay_result)
                    break
                if self.myturn:
                    self.progress.emit(self.bar_update_counter)

                    bot_move = self.bot_Turn(engine_manager, chessBoard, opponent_move)
                else:

                    opponent_move = self.opponent_Turn(bot_move, chessBoard)
                if tmp_turn != self.myturn and self.game_running:
                    self.show_new_image(self.turn_img, imageDet)
                    self.moves_counter += 1
                self.auto_move_update.emit()
                time.sleep(0.1)
        except Exception as error:
            self.logger.exception(f"Bot runtime failure: {error}")
            self.write_label.emit(translate(self.language, "runtime_error", error=str(error)))
            self.game_stopped = True
        finally:
            self.shutdown_engines(force=True)
        if self.game_stopped:
            self.stopped_bot.emit()
        else:
            self.finished.emit()

    def _defer_failed_puzzle_battle_resync(self):
        """Keep Battle alive while a transition/modal temporarily covers the board."""
        if not getattr(self, "puzzle_battle_enabled", False):
            self.game_stopped = True
            return False
        # Retain the request so the main loop remains in recognition-only mode;
        # it must not analyse or click again while local state is stale.
        if self.pending_resync is None:
            self.pending_resync = (self.requested_player_colour(),)
        self.auto_move_failures = 0
        self.first_move = True
        self.logger.warning(
            "Puzzle Battle resync deferred; waiting for a stable board or final result"
        )
        return True

    def _recover_puzzle_battle_state(self, chess_board, screen):
        """Recover only from orientation-safe evidence while Battle is unstable."""
        next_position = self.observe_puzzle_battle_position(
            screen, chess_board.getBoard()
        )
        if next_position is not None:
            self.activate_puzzle_battle_position(chess_board, next_position)
            self._puzzle_recovery_current_hits = 0
            return True

        # A first stable observation of a potential new puzzle must get its
        # second frame before any old-orientation recognition is considered.
        if getattr(self, "_puzzle_battle_candidate", None) is not None:
            self._puzzle_recovery_current_hits = 0
            return False

        try:
            x, y = map(int, self.board_coordinates[0])
            board_image = screen[
                y:y + int(self.board_height), x:x + int(self.board_width)
            ]
            recognized = self.position_recognizer().recognize(
                board_image, self.player_is_white
            )
            unchanged = (
                recognition_is_reliable(recognized)
                and recognized.placement == chess_board.getBoard().board_fen()
            )
        except (ValueError, RuntimeError, cv.error):
            unchanged = False
        self._puzzle_recovery_current_hits = (
            getattr(self, "_puzzle_recovery_current_hits", 0) + 1
            if unchanged else 0
        )
        if self._puzzle_recovery_current_hits < 2:
            return False
        self._puzzle_recovery_current_hits = 0
        self.pending_resync = None
        self.auto_move_failures = 0
        self.first_move = True
        self.write_label.emit(translate(self.language, "position_resynced"))
        return True
    
    def show_new_image(self, path_name, imageDet):    
        screenshot = pyautogui.screenshot()
        screenshot.save(path_name)
        imageDet.saveResizedImag(path_name,
            self.board_coordinates[0][0], self.board_coordinates[0][1], self.board_coordinates[0][0]+self.board_width, self.board_coordinates[0][1]+self.board_height)
        self.update_image(path_name)
        
    def _get_maia_move(self, engine_manager, board):
        config = self.__dict__.get("config")
        rodent_style = self.__dict__.get("rodent_style")
        return engine_manager.get_human_move(
            board,
            allow_diversity=False,
            risk_level=(
                self.maia_risk_reduction
                if getattr(config, "maia_avoid_bad_trades", True)
                else "default"
            ),
            material_risk_checker=self.human_reasoning.material_risk_score,
            tactical_bait_checker=(
                self.human_reasoning.tactical_bait_score
                if getattr(config, "maia_tactical_bait", False)
                else None
            ),
            style_scorer=(rodent_style.score_move if rodent_style else None),
        )

    def _get_stockfish_move(self, engine_manager, board, human=False):
        rodent_style = self.__dict__.get("rodent_style")
        if rodent_style is not None and hasattr(engine_manager, "get_styled_move"):
            return engine_manager.get_styled_move(
                board, rodent_style.score_move, time_limit=0.4 if human else 0.5
            )
        if human and hasattr(engine_manager, "get_human_move"):
            return engine_manager.get_human_move(
                board,
                allow_diversity=getattr(
                    self.config, "v3_human_move_diversity", True
                ),
            )
        return engine_manager.get_best_move(board)

    def _publish_active_style(self, board):
        style = self.__dict__.get("rodent_style")
        if style is None:
            self.playing_style_update.emit("default")
            return
        active_name = (
            style.active_style_name(board)
            if hasattr(style, "active_style_name")
            else style.name
        )
        self.playing_style_update.emit(str(active_name))

    @staticmethod
    def promotion_menu_coordinates(
        move, field_coordinates, field_height, board_coordinates, board_height
    ):
        """Return the Chess.com promotion-menu center for a UCI promotion move."""
        move = str(move).lower()
        if len(move) < 5 or move[4] not in "qnrb":
            return None
        destination_x, destination_y = field_coordinates[move[2:4]]
        board_top = int(board_coordinates[0][1])
        board_middle = board_top + int(board_height) / 2
        inward_direction = 1 if destination_y < board_middle else -1
        menu_index = {"q": 0, "n": 1, "r": 2, "b": 3}[move[4]]
        return (
            int(destination_x),
            int(destination_y + inward_direction * int(field_height) * menu_index),
        )

    def promotion_menu_is_visible(self, move, before_screen, current_screen):
        """Detect the picker overlay in its rook/bishop rows, away from the pawn."""
        if before_screen is None or current_screen is None:
            return False
        if before_screen.shape != current_screen.shape:
            return False
        rook_center = self.promotion_menu_coordinates(
            f"{str(move)[:4]}r",
            self.field_Cords,
            self.field_height,
            self.board_coordinates,
            self.board_height,
        )
        bishop_center = self.promotion_menu_coordinates(
            f"{str(move)[:4]}b",
            self.field_Cords,
            self.field_height,
            self.board_coordinates,
            self.board_height,
        )
        if rook_center is None or bishop_center is None:
            return False
        half_width = max(2, int(self.field_width * 0.45))
        half_height = max(2, int(self.field_height * 0.45))
        height, width = current_screen.shape[:2]
        x1 = max(0, rook_center[0] - half_width)
        x2 = min(width, rook_center[0] + half_width)
        y1 = max(0, min(rook_center[1], bishop_center[1]) - half_height)
        y2 = min(height, max(rook_center[1], bishop_center[1]) + half_height)
        if x2 <= x1 or y2 <= y1:
            return False
        before_region = before_screen[y1:y2, x1:x2].astype(np.int16)
        current_region = current_screen[y1:y2, x1:x2].astype(np.int16)
        difference = np.abs(current_region - before_region)
        changed_pixels = np.max(difference, axis=2) >= 30
        return float(difference.mean()) >= 15.0 and float(changed_pixels.mean()) >= 0.20

    def wait_for_promotion_menu(self, move, before_screen, timeout=1.0):
        """Wait until Chess.com's promotion picker is visibly open."""
        deadline = time.monotonic() + timeout
        while not self.game_stopped and not self.paused and time.monotonic() < deadline:
            current_screen = self.capture_screen_array()
            if self.promotion_menu_is_visible(move, before_screen, current_screen):
                return True
            time.sleep(0.04)
        return False

    def puzzle_wrong_marker_visible(self, screen, move, before_screen=None):
        """Detect a newly appearing red wrong marker at the destination square."""
        if screen is None or not isinstance(screen, np.ndarray) or screen.ndim < 3:
            return False
        center = self.field_Cords.get(str(move)[2:4])
        if center is None:
            return False
        half_w = max(6, int(self.field_width * 0.48))
        half_h = max(6, int(self.field_height * 0.48))
        height, width = screen.shape[:2]
        x1, x2 = max(0, int(center[0]) - half_w), min(width, int(center[0]) + half_w)
        y1, y2 = max(0, int(center[1]) - half_h), min(height, int(center[1]) + half_h)
        def red_ratio(image):
            region = image[y1:y2, x1:x2, :3]
            if region.size == 0:
                return 0.0
            hsv = cv.cvtColor(region, cv.COLOR_BGR2HSV)
            red = cv.inRange(hsv, (0, 100, 135), (15, 255, 255))
            red |= cv.inRange(hsv, (165, 100, 135), (179, 255, 255))
            return float(np.count_nonzero(red)) / float(red.size)

        current_ratio = red_ratio(screen)
        if current_ratio < 0.006:
            return False
        if (
            before_screen is None
            or before_screen.shape[:2] != screen.shape[:2]
        ):
            return True
        return current_ratio >= red_ratio(before_screen) + 0.004

    def bot_Turn(self, engine_manager, chessBoard, opponnentMove):
        board = chessBoard.getBoard()
        if self.puzzle_mode and getattr(self, "_puzzle_retry_waiting", False):
            retry_screen = self.capture_screen_array()
            reset_visible = self.screen_position_matches(board, screen=retry_screen)
            self._puzzle_retry_reset_hits = (
                getattr(self, "_puzzle_retry_reset_hits", 0) + 1
                if reset_visible else 0
            )
            if self._puzzle_retry_reset_hits < 2:
                self.write_label.emit(translate(self.language, "puzzle_waiting_retry"))
                return None
            self._puzzle_retry_waiting = False
            self._puzzle_retry_reset_hits = 0
            self._puzzle_battle_failure_hits = 0
        mode = (
            "fixed"
            if self.puzzle_mode
            else getattr(self.config, "delay_mode", "fixed")
        )
        turn_engine = (
            engine_manager
            if self.puzzle_mode or mode == "human_v4"
            else self._select_adaptive_engine(engine_manager, board)
        )
        self._publish_active_style(board)
        engine_type = (
            getattr(self.config, "maia_rescue_engine", "stockfish")
            if turn_engine is not engine_manager
            else getattr(self.config, "engine_type", "stockfish")
        )
        decision = None
        if mode != "human_v3":
            self.reasoning_update.emit(
                translate(self.language, "engine_calculating")
            )
        if mode == "human_v4":
            started_at = time.monotonic()
            try:
                style = self.rodent_style
                best_move, engines, disagreement = turn_engine.choose_move(
                    board, self.human_reasoning, style.score_move if style else None
                )
            except Exception as error:
                if not self.game_stopped:
                    self.logger.error(f"Human V4 could not choose a move: {error}")
                    self.game_stopped = True
                return None
            if self.game_stopped or self.paused:
                return None
            complexity = min(
                1.0, self.human_reasoning.compute_complexity(board) + 0.35 * disagreement
            )
            decision = self.human_reasoning.evaluate_turn(
                board,
                candidate_move=best_move,
                last_opponent_move=opponnentMove,
                language=self.language,
                complexity=complexity,
            )
            if self.human_reasoning.think_deep_complex and decision.reason_code in ("quiet", "normal"):
                decision.delay_seconds = min(30.0, decision.delay_seconds * (1 + 0.45 * disagreement))
            self.current_turn_decision = decision
            self.reasoning_update.emit(decision.reason_desc)
            labels = {"maia": "Maia", "stockfish": "Stockfish", "lc0": "Lc0", "kitty": "Kitty"}
            self.update_elo_status.emit("Human V4 · " + ", ".join(labels[name] for name in engines))
        elif mode == "human_v3":
            if not hasattr(self, "human_reasoning") or self.human_reasoning is None:
                self.human_reasoning = HumanReasoning(self.config)
            decision = self.human_reasoning.evaluate_turn(
                board,
                move_number=board.fullmove_number,
                language=self.language,
            )
            self.current_turn_decision = decision
            self.reasoning_update.emit(decision.reason_desc)
            if engine_type == "kitty":
                self.update_elo_status.emit(
                    translate(
                        self.language,
                        "engine_kitty",
                        depth=self.config.kitty_depth,
                    )
                )
            elif engine_type in ("stockfish", "lc0"):
                if turn_engine is not engine_manager:
                    self.update_elo_status.emit(
                        self._rescue_status_text()
                    )
                else:
                    if hasattr(turn_engine, "configure_elo"):
                        turn_engine.configure_elo(decision.effective_elo)
                    self.update_elo_status.emit(
                        translate(
                            self.language,
                            "engine_elo_dynamic",
                            elo=decision.effective_elo,
                            mood=decision.mood_desc,
                        )
                    )
            else:
                self.update_elo_status.emit(
                    translate(self.language, "engine_maia", elo=self.config.maia_elo)
                )
            try:
                if hasattr(turn_engine, "get_human_move"):
                    if engine_type == "maia":
                        best_move = self._get_maia_move(turn_engine, board)
                    else:
                        best_move = self._get_stockfish_move(
                            turn_engine, board, human=True
                        )
                else:
                    best_move = turn_engine.get_best_move(board)
            except Exception as e:
                self.logger.error(f"Failed to get engine human move: {e}")
                self.game_stopped = True
                return None
        else:
            try:
                if (
                    getattr(self, "puzzle_battle_enabled", False)
                    and hasattr(turn_engine, "get_verified_puzzle_move")
                ):
                    best_move = turn_engine.get_verified_puzzle_move(board)
                elif self.puzzle_mode:
                    position_key = self._puzzle_position_key(board)
                    rejected = self._puzzle_rejected_moves.get(position_key, set())
                    if hasattr(turn_engine, "get_retry_puzzle_move"):
                        best_move = turn_engine.get_retry_puzzle_move(
                            board, rejected, retry_count=len(rejected)
                        )
                    elif rejected:
                        raise RuntimeError(
                            "Puzzle engine cannot exclude a rejected move"
                        )
                    else:
                        # Compatibility for custom engines on the first attempt.
                        # Retries never use this path, so a rejected move cannot
                        # accidentally be repeated.
                        best_move = turn_engine.get_best_move(board)
                elif engine_type == "maia" and hasattr(turn_engine, "get_human_move"):
                    best_move = self._get_maia_move(turn_engine, board)
                else:
                    best_move = self._get_stockfish_move(turn_engine, board)
            except Exception as e:
                self.logger.error(f"Failed to get engine best move: {e}")
                self.game_stopped = True
                return None

        if self.paused:
            return None

        risk_adjustment = getattr(turn_engine, "last_risk_adjustment", None)
        if risk_adjustment:
            risk_message = translate(
                self.language,
                "maia_risk_avoided",
                original=risk_adjustment["original_move"],
                selected=risk_adjustment["selected_move"],
                risk=risk_adjustment["original_risk"],
            )
            if (
                mode == "human_v3"
                and self.human_reasoning.check_material_risk
                and risk_adjustment["selected_risk"] > 0
            ):
                risk_message += " " + translate(
                    self.language,
                    "material_risk_warning",
                    move=risk_adjustment["selected_move"],
                    risk=risk_adjustment["selected_risk"],
                )
            self.reasoning_update.emit(risk_message)
            self.logger.info(
                "Maia risk filter changed "
                f"{risk_adjustment['original_move']} to {risk_adjustment['selected_move']} "
                f"(material risk {risk_adjustment['original_risk']:.2f})"
            )
        elif (
            mode == "human_v3"
            and self.human_reasoning.check_material_risk
        ):
            remaining_risk = self.human_reasoning.material_risk_score(board, best_move)
            if remaining_risk > 0:
                self.reasoning_update.emit(translate(
                    self.language,
                    "material_risk_warning",
                    move=best_move,
                    risk=remaining_risk,
                ))

        try:
            proposed_move = chess.Move.from_uci(best_move)
        except ValueError:
            proposed_move = None
        if proposed_move is None or proposed_move not in board.legal_moves:
            self.logger.error(
                f"Engine proposed illegal move {best_move}; in_check={board.is_check()}, "
                f"fen={board.fen()}"
            )
            self.pending_resync = (self.requested_player_colour(),)
            self.write_label.emit(translate(self.language, "turn_desync"))
            self.first_move = True
            return None

        source_piece = board.piece_at(chess.parse_square(best_move[:2]))
        if (
            self.player_is_white is not None
            and (source_piece is None or source_piece.color != self.player_is_white)
        ):
            expected = "white" if self.player_is_white else "black"
            actual = (
                "empty" if source_piece is None
                else "white" if source_piece.color else "black"
            )
            self.logger.error(
                f"Turn desync: engine proposed {best_move} from {actual} piece "
                f"while player is {expected}"
            )
            self.write_label.emit(translate(self.language, "turn_desync"))
            self.game_stopped = True
            return None

        if self.first_move and not self.screen_position_matches(board):
            self.logger.warning(
                "Visible board does not match the engine position; requesting resync"
            )
            self.pending_resync = (self.requested_player_colour(),)
            self.write_label.emit(translate(self.language, "turn_desync"))
            self.first_move = True
            return None
            
        if self.auto_move:
            self.first_move = True
            if mode == "human_v3" and decision is not None:
                if (
                    decision.reason_code != "forced"
                    and self.human_reasoning.instant_recapture
                    and opponnentMove
                    and self.human_reasoning.is_recapture(board, best_move, opponnentMove)
                ):
                    (
                        decision.delay_seconds,
                        decision.reason_code,
                        decision.reason_description,
                        _,
                    ) = self.human_reasoning.compute_human_delay(
                        board,
                        candidate_move=best_move,
                        last_move=opponnentMove,
                        language=self.language,
                        complexity=decision.complexity,
                    )
                self.reasoning_update.emit(decision.reason_desc)
            timing = {"started_at": started_at} if mode == "human_v4" else {}
            if not self.wait_before_auto_move(chessBoard.getBoard(), best_move, **timing):
                return None
            before_move_screen = self.capture_screen_array()
            if not self.screen_position_matches(
                chessBoard.getBoard(), screen=before_move_screen
            ):
                overlay_result = self._poll_game_end_overlay(
                    chessBoard.getBoard(), screen=before_move_screen, force=True
                )
                if overlay_result is not None:
                    self._queue_game_result(overlay_result)
                    return None
                time.sleep(0.15)
                stable_screen = self.capture_screen_array()
                if self.screen_position_matches(
                    chessBoard.getBoard(), screen=stable_screen
                ):
                    before_move_screen = stable_screen
                else:
                    overlay_result = self._poll_game_end_overlay(
                        chessBoard.getBoard(), screen=stable_screen, force=True
                    )
                    if overlay_result is not None:
                        self._queue_game_result(overlay_result)
                        return None
                    self.logger.warning(
                        "Board changed during move delay on two consecutive frames; "
                        "refusing to click and requesting resync"
                    )
                    self.pending_resync = (self.requested_player_colour(),)
                    self.write_label.emit(translate(self.language, "turn_desync"))
                    return None
            mouseContr = MouseControl()
            try:
                source = self.field_Cords[best_move[:2]]
                destination = self.field_Cords[best_move[2:4]]
                use_drag = mode == "human_v4" and getattr(self.config, "v4_mouse_mode", "click") == "drag"

                def can_move_mouse():
                    return not self.game_stopped and not self.paused

                if use_drag:
                    if not mouseContr.drag_piece(
                        source, destination, self.config.v4_mouse_speed,
                        parse_mouse_waypoints(self.config.v4_mouse_waypoints),
                        can_move_mouse,
                    ):
                        return None
                else:
                    mouseContr.mousePos(*source)
                    mouseContr.mouseClick()
                    mouseContr.mousePos(*destination)
                    mouseContr.mouseClick()
                if proposed_move.promotion is not None:
                    if not self.wait_for_promotion_menu(
                        best_move, before_move_screen
                    ):
                        raise RuntimeError("Promotion menu did not appear")
                    promotion_coordinates = self.promotion_menu_coordinates(
                        best_move,
                        self.field_Cords,
                        self.field_height,
                        self.board_coordinates,
                        self.board_height,
                    )
                    if promotion_coordinates is None:
                        raise ValueError(
                            f"Unsupported promotion move: {best_move}"
                        )
                    if use_drag:
                        if not mouseContr.move_cursor(
                            promotion_coordinates, self.config.v4_mouse_speed, can_move_mouse
                        ):
                            return None
                    else:
                        mouseContr.mousePos(*promotion_coordinates)
                    mouseContr.mouseClick()
            except Exception as e:
                self.logger.error(f"Mouse control failed: {e}")
                self.game_stopped = True
                return None

            puzzle_confirmation = None
            if self.puzzle_mode:
                puzzle_confirmation = self.confirm_puzzle_auto_move(
                    chessBoard,
                    best_move,
                    before_move_screen,
                    timeout=(1.5 if self.puzzle_battle_enabled else 3.5),
                )
                if puzzle_confirmation.cancelled:
                    self.pending_resync = (self.requested_player_colour(),)
                    self.myturn = True
                    return None
                if puzzle_confirmation.failed:
                    if getattr(self, "puzzle_battle_enabled", False):
                        self._queue_game_result(GameResult(
                            "loss", "puzzle_failed", not self.player_is_white, "puzzle"
                        ))
                    else:
                        key = self._puzzle_position_key(chessBoard.getBoard())
                        self._puzzle_rejected_moves.setdefault(key, set()).add(best_move)
                        self._puzzle_retry_waiting = True
                        self._puzzle_retry_reset_hits = 0
                        self._puzzle_last_rejected_move = best_move
                        self._puzzle_battle_failure_hits = 0
                        self.myturn = True
                        self.logger.info(
                            f"Puzzle move {best_move} rejected; retry will exclude it"
                        )
                        self.write_label.emit(
                            translate(self.language, "puzzle_retry_analysis")
                        )
                    return None
                move_confirmed = puzzle_confirmation.confirmed
            else:
                move_confirmed = self.confirm_auto_move(
                    chessBoard, best_move, before_move_screen
                )
            if not move_confirmed:
                self.auto_move_failures += 1
                self.logger.warning(
                    f"Automatic move was not confirmed on screen: {best_move} "
                    f"(attempt {self.auto_move_failures}/2)"
                )
                if getattr(self, "puzzle_battle_enabled", False):
                    self.logger.warning(
                        "Puzzle Battle move was not confirmed; entering "
                        "recognition-only recovery without stopping"
                    )
                    self.auto_move_failures = 0
                    self.pending_resync = (self.requested_player_colour(),)
                    self.write_label.emit(translate(self.language, "turn_desync"))
                elif self.auto_move_failures >= 2:
                        self.write_label.emit(
                            translate(self.language, "move_failed", move=best_move)
                        )
                        self.game_stopped = True
                elif self.puzzle_mode:
                    self.logger.warning(
                        "Puzzle move was not confirmed; resyncing before any retry"
                    )
                    self.auto_move_failures = 0
                    self.pending_resync = (self.requested_player_colour(),)
                    self.write_label.emit(translate(self.language, "turn_desync"))
                else:
                    self.write_label.emit(
                        translate(self.language, "move_not_confirmed", move=best_move)
                    )
                # Critical invariant: do not update FEN or change turn until the
                # move is visible on the real board.
                self.myturn = True
                return None

            self.auto_move_failures = 0
            self.bot_move_update.emit(best_move)

            if puzzle_confirmation and puzzle_confirmation.next_puzzle:
                self.activate_puzzle_battle_position(
                    chessBoard, puzzle_confirmation.next_puzzle
                )
                return best_move

            if self.puzzle_mode:
                position_key = self._puzzle_position_key(chessBoard.getBoard())
                self._puzzle_rejected_moves.pop(position_key, None)
                self._puzzle_last_rejected_move = None
            self.apply_move(chessBoard, best_move)

            if puzzle_confirmation and puzzle_confirmation.opponent_move:
                reply = puzzle_confirmation.opponent_move
                self.apply_move(chessBoard, reply)
                self.opponent_move_update.emit(reply)
                self._puzzle_wait_started = None
                self._puzzle_result_signature = None
                self._puzzle_result_hits = 0
                self.myturn = True
            else:
                self.myturn = False
                if self.puzzle_mode:
                    self._puzzle_wait_started = time.monotonic()
                    self._puzzle_result_signature = None
                    self._puzzle_result_hits = 0
            return best_move
        else:
            
            if self.first_move:
                self.write_label.emit(translate(self.language, "best_move", move=best_move))
                imageDet = ImageDetection(self, self.logger)
                screenshot = pyautogui.screenshot()
                screenshot.save(self.turn_img)
                half_field_w = int(self.field_width/2)
                half_hield_h = int(self.field_height/2)
                imageDet.draw_rec_on_img(
                    self.turn_img,
                    self.field_Cords[best_move[:2]][0]-half_field_w,
                    self.field_Cords[best_move[:2]][1]-half_hield_h,
                    self.field_Cords[best_move[:2]][0]+half_field_w,
                    self.field_Cords[best_move[:2]][1]+half_hield_h)
                imageDet.draw_rec_on_img(
                    self.turn_img,
                    self.field_Cords[best_move[2:4]][0]-half_field_w,
                    self.field_Cords[best_move[2:4]][1]-half_hield_h,
                    self.field_Cords[best_move[2:4]][0]+half_field_w,
                    self.field_Cords[best_move[2:4]][1]+half_hield_h)
                imageDet.saveResizedImag(self.turn_img,
                    self.board_coordinates[0][0], self.board_coordinates[0][1], self.board_coordinates[0][0]+self.board_width, self.board_coordinates[0][1]+self.board_height)
                self.update_image(self.turn_img)
                self.first_move = False


            self.bar_update_counter += 2
            if self.bar_update_counter > 98:
                self.bar_update_counter = 2
                
            move = self.detect_move(chessBoard, opponnentMove)

            if move:
                try:
                    self.apply_move(chessBoard, move)
                    self.myturn = False
                    self.bot_move_update.emit(move)
                    self.progress.emit(100)
                    self.bar_update_counter = 0
                    self.first_move = True
                    if self.puzzle_mode:
                        self._puzzle_wait_started = time.monotonic()
                        self._puzzle_result_signature = None
                        self._puzzle_result_hits = 0
                    return move
                except ValueError as e:
                    self.logger.warning(f"Something wrong with your move: {e}")

    def confirm_auto_move(self, chessBoard, expected_move, before_screen=None, timeout=4.0):
        """Require both move highlights and real piece relocation in two frames."""
        if before_screen is None:
            self.logger.warning("Cannot confirm automatic move without a pre-click screenshot")
            return False
        expected_position = None
        try:
            parsed_move = chess.Move.from_uci(expected_move)
            if parsed_move.promotion is not None:
                expected_position = chessBoard.getBoard().copy(stack=False)
                expected_position.push(parsed_move)
        except ValueError:
            return False
        deadline = time.monotonic() + timeout
        consecutive_confirmations = 0
        image_detector = ImageDetection(self, self.logger)
        while not self.game_stopped and not self.paused and time.monotonic() < deadline:
            after_screen = self.capture_screen_array()
            if expected_position is not None:
                move_confirmed = self.screen_position_matches(
                    expected_position, screen=after_screen
                )
            else:
                observed_move = self.detect_move(chessBoard, screen=after_screen)
                piece_relocated = image_detector.has_piece_relocated(
                    before_screen,
                    after_screen,
                    self.field_Cords,
                    self.field_height,
                    self.field_width,
                    chessBoard.getBoard(),
                    expected_move,
                )
                move_confirmed = observed_move == expected_move and piece_relocated
            if move_confirmed:
                consecutive_confirmations += 1
            else:
                consecutive_confirmations = 0
            if consecutive_confirmations >= 2:
                self.logger.info(f"Confirmed automatic move on screen: {expected_move}")
                return True
            time.sleep(0.08)
        return False

    def confirm_puzzle_auto_move(
        self, chessBoard, expected_move, before_screen=None, timeout=4.0
    ):
        """Confirm our puzzle move, including an opponent reply that was instant."""
        if before_screen is None:
            return PuzzleMoveConfirmation(False)
        if self.paused:
            return PuzzleMoveConfirmation(False, cancelled=True)
        expected_board = chessBoard.getBoard().copy(stack=False)
        try:
            expected_board.push_uci(expected_move)
        except ValueError:
            return PuzzleMoveConfirmation(False)
        deadline = time.monotonic() + timeout
        self._puzzle_battle_failure_hits = 0
        own_position_hits = 0
        own_position_since = None
        reply_candidate = None
        reply_hits = 0
        move_seen = False
        reset_position_hits = 0
        image_detector = ImageDetection(self, self.logger)
        board_rect = (
            self.board_coordinates[0][0], self.board_coordinates[0][1],
            self.board_width, self.board_height,
        )
        # Chess.com may leave the previous "Try again" card visible after the
        # board has reset. Do not treat that stale card as a second rejection
        # until the retried piece has visibly moved.
        result_detector_factory = getattr(self, "puzzle_result_detector", None)
        failure_armed = True
        if result_detector_factory is not None:
            failure_armed = (
                result_detector_factory().detect_result(
                    before_screen, board_rect=board_rect
                ) != "failed"
            )
        current_failure_visible = not failure_armed
        required_own_position_hits = 2
        while not self.game_stopped and not self.paused and time.monotonic() < deadline:
            screen = self.capture_screen_array()
            piece_relocated = False
            marker_detector = getattr(
                self, "puzzle_wrong_marker_visible", None
            )
            fresh_wrong_marker = (
                marker_detector(screen, expected_move, before_screen)
                if marker_detector is not None else False
            )
            if fresh_wrong_marker:
                self.logger.info(
                    f"Puzzle move {expected_move} received a fresh wrong marker"
                )
                return PuzzleMoveConfirmation(False, failed=True)
            if result_detector_factory is not None:
                current_failure_visible = (
                    result_detector_factory().detect_result(
                        screen, board_rect=board_rect
                    ) == "failed"
                )
                if failure_armed and current_failure_visible:
                    self.logger.info(
                        f"Puzzle move {expected_move} received a fresh failure card"
                    )
                    return PuzzleMoveConfirmation(False, failed=True)
                if not failure_armed:
                    failure_armed = not current_failure_visible
            try:
                x, y = map(int, self.board_coordinates[0])
                board_image = screen[
                    y:y + int(self.board_height), x:x + int(self.board_width)
                ]
                result = self.position_recognizer().recognize(
                    board_image, self.player_is_white
                )
                if not recognition_is_reliable(result):
                    own_position_hits = 0
                    own_position_since = None
                    time.sleep(0.05)
                    continue
                piece_relocated = image_detector.has_piece_relocated(
                    before_screen,
                    screen,
                    self.field_Cords,
                    self.field_height,
                    self.field_width,
                    chessBoard.getBoard(),
                    expected_move,
                )
                move_seen = move_seen or piece_relocated
                if move_seen and result.placement == chessBoard.getBoard().board_fen():
                    reset_position_hits += 1
                    if reset_position_hits >= 2:
                        self.logger.info(
                            f"Puzzle move {expected_move} was visibly reverted"
                        )
                        return PuzzleMoveConfirmation(False, failed=True)
                else:
                    reset_position_hits = 0
                if result.placement == expected_board.board_fen() and piece_relocated:
                    reply_candidate = None
                    reply_hits = 0
                    if own_position_since is None:
                        own_position_since = time.monotonic()
                    own_position_hits += 1
                    if own_position_hits >= required_own_position_hits:
                        if getattr(self, "puzzle_battle_enabled", False):
                            failure_detector = getattr(
                                self, "puzzle_battle_failed", None
                            )
                            if (
                                failure_armed
                                and failure_detector is not None
                                and failure_detector(screen)
                            ):
                                return PuzzleMoveConfirmation(False, failed=True)
                        if (
                            getattr(self, "puzzle_battle_enabled", False)
                            or time.monotonic() - own_position_since >= 0.30
                        ):
                            return PuzzleMoveConfirmation(True)
                else:
                    own_position_hits = 0
                    own_position_since = None
                    replies = Manager._legal_moves_to_placement(
                        expected_board, result.placement
                    )
                    if len(replies) == 1 and piece_relocated:
                        if replies[0] == reply_candidate:
                            reply_hits += 1
                        else:
                            reply_candidate = replies[0]
                            reply_hits = 1
                        if reply_hits >= 2:
                            if getattr(self, "puzzle_battle_enabled", False):
                                failure_detector = getattr(
                                    self, "puzzle_battle_failed", None
                                )
                                if (
                                    failure_armed
                                    and failure_detector is not None
                                    and failure_detector(screen)
                                ):
                                    return PuzzleMoveConfirmation(False, failed=True)
                            return PuzzleMoveConfirmation(True, replies[0])
                    else:
                        reply_candidate = None
                        reply_hits = 0
                    if getattr(self, "puzzle_battle_enabled", False):
                        next_puzzle = self.observe_puzzle_battle_position(
                            screen, expected_board
                        )
                        if next_puzzle is not None:
                            return PuzzleMoveConfirmation(
                                True, next_puzzle=next_puzzle
                            )
            except (ValueError, RuntimeError, cv.error) as error:
                self.logger.warning(f"Puzzle move confirmation failed: {error}")
            if getattr(self, "puzzle_battle_enabled", False):
                failure_detector = getattr(self, "puzzle_battle_failed", None)
                if (
                    failure_armed
                    and failure_detector is not None
                    and failure_detector(screen)
                ):
                    return PuzzleMoveConfirmation(False, failed=True)
            time.sleep(0.05)
        if self.paused:
            return PuzzleMoveConfirmation(False, cancelled=True)
        return PuzzleMoveConfirmation(False)

    def puzzle_result_if_finished(self, board, screen, now=None):
        """Finish a puzzle when no automatic reply follows a confirmed move."""
        if not getattr(self, "puzzle_mode", False):
            return None
        if getattr(self, "puzzle_battle_enabled", False):
            if Manager.puzzle_battle_failed(self, screen):
                return GameResult(
                    "loss", "puzzle_failed", not self.player_is_white, "puzzle"
                )
            return None
        wait_started = getattr(self, "_puzzle_wait_started", None)
        if wait_started is None:
            return None
        board_rect = None
        if getattr(self, "board_coordinates", None):
            board_rect = (
                self.board_coordinates[0][0],
                self.board_coordinates[0][1],
                self.board_width,
                self.board_height,
            )
        detected = self.puzzle_result_detector().detect_result(
            screen, board_rect=board_rect
        )
        if detected is None:
            self._puzzle_result_signature = None
            self._puzzle_result_hits = 0
            return None
        if detected == getattr(self, "_puzzle_result_signature", None):
            self._puzzle_result_hits = getattr(self, "_puzzle_result_hits", 0) + 1
        else:
            self._puzzle_result_signature = detected
            self._puzzle_result_hits = 1
        if self._puzzle_result_hits < 2:
            return None
        if detected == "solved":
            return GameResult(
                "win", "puzzle_solved", self.player_is_white, "puzzle"
            )
        if detected == "failed":
            return GameResult(
                "loss", "puzzle_failed", not self.player_is_white, "puzzle"
            )
        return None

    def get_move_delay(self, board=None, best_move=None):
        if self.__dict__.get("puzzle_mode", False):
            return 0.03
        mode = getattr(
            self.config,
            "delay_mode",
            "random" if getattr(self.config, "random_delay", False) else "fixed",
        )
        if mode in ("human_v3", "human_v4"):
            decision = self.__dict__.get("current_turn_decision")
            if decision is not None:
                delay = decision.delay_seconds
                self.logger.info(
                    f"{mode} target time: {delay:.2f}s "
                    f"(reason: {decision.reason_desc}, "
                    f"complexity: {decision.complexity:.2f})"
                )
                return delay
            reasoner = self.__dict__.get("human_reasoning")
            if reasoner is None:
                reasoner = HumanReasoning(self.__dict__.get("config"))
                self.human_reasoning = reasoner
            b = board or chess.Board()
            decision = reasoner.evaluate_turn(
                b,
                candidate_move=best_move,
                last_move=None,
                language=self.__dict__.get("language", "vi"),
            )
            return decision.delay_seconds
        if mode == "random":
            return random.uniform(
                self.config.random_delay_min,
                self.config.random_delay_max,
            )
        if mode == "smart" and board is not None and best_move:
            reasons = self.get_urgent_move_reasons(board, best_move)
            if reasons:
                delay = random.uniform(
                    self.config.smart_urgent_min,
                    self.config.smart_urgent_max,
                )
                self.logger.info(
                    f"Smart delay V2: {delay:.2f}s (urgent: {', '.join(reasons)})"
                )
                return delay
            delay = random.uniform(
                self.config.smart_normal_min,
                self.config.smart_normal_max,
            )
            self.logger.info(f"Smart delay V2: {delay:.2f}s (normal move)")
            return delay
        return self.config.move_delay

    def apply_move(self, chessBoard, move):
        chessBoard.makeMove(move)
        fen = chessBoard.getFen()
        self.current_turn_decision = None
        self.logger.info(f"Applied move: {move}; FEN: {fen}")
        self.board_state_changed.emit(fen)

    def get_urgent_move_reasons(self, board, best_move):
        reasons = []
        legal_moves = list(board.legal_moves)
        selected_move = next(
            (move for move in legal_moves if move.uci() == best_move.lower()),
            None,
        )
        if selected_move is None:
            return reasons
        if self.config.smart_speed_in_check and board.is_check():
            reasons.append("in check")
        if (
            self.config.smart_speed_forced
            and len(legal_moves) <= self.config.smart_forced_max_moves
        ):
            reasons.append("few legal moves")
        if self.config.smart_speed_capture and board.is_capture(selected_move):
            reasons.append("capture")
        if self.config.smart_speed_gives_check and board.gives_check(selected_move):
            reasons.append("gives check")
        return reasons

    def wait_before_auto_move(self, board=None, best_move=None, *, started_at=None):
        """Wait without making the Stop button unresponsive."""
        start = time.monotonic() if started_at is None else started_at
        deadline = start + self.get_move_delay(board, best_move)
        while not self.game_stopped:
            if self.paused:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))
        return False
                
                            

    def capture_screen_array(self):
        screenshot = pyautogui.screenshot()
        # Keep polling captures in memory. Saving and immediately reopening the
        # same PNG raced with the Qt preview on Windows and intermittently
        # produced an unreadable/locked file, leaving the bot waiting forever.
        rgb = np.asarray(screenshot)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError("Screenshot has an unsupported pixel format")
        return cv.cvtColor(rgb[..., :3], cv.COLOR_RGB2BGR)

    def screen_position_matches(self, board, screen=None):
        """Require all 64 visible squares to match the engine position."""
        try:
            if screen is None:
                screen = self.capture_screen_array()
            x, y = map(int, self.board_coordinates[0])
            board_image = screen[
                y:y + int(self.board_height), x:x + int(self.board_width)
            ]
            # Automatic means detect once per game, not on every frame. Midgame
            # positions often lack enough back-rank material to infer orientation.
            requested_colour = Manager.requested_player_colour(self)
            result = self.position_recognizer().recognize(
                board_image, requested_colour
            )
            if not recognition_is_reliable(result):
                return False
            if (
                self.player_colour_is_automatic
                and result.player_is_white != self.player_is_white
            ):
                self.logger.warning(
                    "Automatic board orientation changed; refusing to act"
                )
                return False
            return result.placement == board.board_fen()
        except (ValueError, RuntimeError, cv.error) as error:
            self.logger.warning(f"Could not validate visible board position: {error}")
            return False

    def detect_move(self, chessBoard, excluded_move=None, screen=None):
        if screen is None:
            screen = self.capture_screen_array()
        move = self.detect_move_from_position(
            screen, chessBoard.getBoard(), excluded_move
        )
        if move:
            return move
        imagDet = ImageDetection(self, self.logger)
        return imagDet.detect_legal_move(
            screen,
            self.field_Cords,
            self.field_height,
            self.field_width,
            chessBoard.getBoard(),
            excluded_move,
        )

    def detect_move_from_position(self, screen, board, excluded_move=None):
        """Find the one legal move whose resulting placement matches the screen."""
        try:
            x, y = map(int, self.board_coordinates[0])
            board_image = screen[
                y:y + int(self.board_height), x:x + int(self.board_width)
            ]
            result = self.position_recognizer().recognize(board_image, self.player_is_white)
            if not recognition_is_reliable(result):
                return None
            excluded = (excluded_move or "").lower()[:4]
            matches = []
            for legal_move in board.legal_moves:
                uci = legal_move.uci()
                if uci[:4] == excluded:
                    continue
                candidate = board.copy(stack=False)
                candidate.push(legal_move)
                if candidate.board_fen() == result.placement:
                    matches.append(uci)
            if len(matches) == 1:
                self.logger.info(f"Detected move from full position: {matches[0]}")
                return matches[0]
        except (ValueError, RuntimeError, cv.error) as error:
            self.logger.warning(f"Full-position move detection failed: {error}")
        return None
            
    def opponent_Turn(self, bot_move, chessBoard):
        if self.bar_update_counter == 0:
            self.write_label.emit(translate(self.language, "waiting_opponent"))
            self.reasoning_update.emit(translate(self.language, "observing_board"))
        self.bar_update_counter += 2
        if self.bar_update_counter > 98:
            self.bar_update_counter = 2
        self.progress.emit(self.bar_update_counter)
        
        screen = self.capture_screen_array() if self.puzzle_mode else None
        if self.puzzle_mode and self._sync_puzzle_turn_from_prompt(screen, chessBoard):
            self.progress.emit(100)
            self.bar_update_counter = 0
            return None
        move = self.detect_move(chessBoard, bot_move, screen=screen)

        if move:
            try:
                self.logger.info(f"Observed opponent move on screen: {move}")
                analysis_board = chessBoard.getBoard().copy(stack=False)
                self.apply_move(chessBoard, move)
                self.myturn = True
                self._puzzle_wait_started = None
                self._puzzle_result_signature = None
                self._puzzle_result_hits = 0
                self.opponent_move_update.emit(move)
                self._start_opponent_analysis(analysis_board, move)
                self.progress.emit(100)
                self.bar_update_counter = 0
                return move
            except ValueError as e:
                self.logger.warning(f"Something wrong with opponent move: {e}")
        elif getattr(self, "puzzle_battle_enabled", False):
            result = self.puzzle_result_if_finished(
                chessBoard.getBoard(), screen
            )
            if result is not None:
                self._queue_game_result(result)
            else:
                next_puzzle = self.observe_puzzle_battle_position(
                    screen, chessBoard.getBoard()
                )
                if next_puzzle is not None:
                    self.activate_puzzle_battle_position(chessBoard, next_puzzle)
        elif self.puzzle_mode:
            result = self.puzzle_result_if_finished(
                chessBoard.getBoard(), screen
            )
            if result is not None:
                self._queue_game_result(result)

    def _sync_puzzle_turn_from_prompt(self, screen, chess_board):
        """Recover a stale puzzle FEN when prompt and visible board say it is our turn."""
        board_rect = (
            self.board_coordinates[0][0],
            self.board_coordinates[0][1],
            self.board_width,
            self.board_height,
        )
        side_to_move = self.puzzle_turn_detector().detect_side_to_move(
            screen, board_rect=board_rect
        )
        if side_to_move is None or side_to_move != self.player_is_white:
            self._puzzle_prompt_sync_candidate = None
            self._puzzle_prompt_sync_hits = 0
            return False
        try:
            x, y = map(int, self.board_coordinates[0])
            board_image = screen[
                y:y + int(self.board_height), x:x + int(self.board_width)
            ]
            recognized = self.position_recognizer().recognize(
                board_image, self.player_is_white
            )
            if not recognition_is_reliable(recognized):
                raise ValueError("unreliable visible puzzle position")
            visible_board = chess.Board(recognized.fen(side_to_move))
            if not visible_board.is_valid():
                raise ValueError("invalid visible puzzle position")
        except (ValueError, RuntimeError, cv.error):
            self._puzzle_prompt_sync_candidate = None
            self._puzzle_prompt_sync_hits = 0
            return False

        current = chess_board.getBoard()
        if current.board_fen() == visible_board.board_fen():
            if current.turn == self.player_is_white:
                # FEN is already authoritative; repair only the derived flag
                # and preserve castling/en-passant/counters.
                transition = "myturn_only"
            elif (
                self.pending_resync is not None
                or getattr(self, "auto_move_failures", 0) > 0
                or getattr(self, "_puzzle_retry_waiting", False)
            ):
                # Flipping the FEN turn requires explicit recovery evidence;
                # a stale coach prompt alone must never let the bot move twice.
                transition = "turn_only_sync"
            else:
                self._puzzle_prompt_sync_candidate = None
                self._puzzle_prompt_sync_hits = 0
                return False
        else:
            if current.turn == self.player_is_white:
                return False
            successor_moves = Manager._legal_moves_to_placement(
                current, visible_board.board_fen()
            )
            rollback_moves = Manager._legal_moves_to_placement(
                visible_board, current.board_fen()
            )
            last_rejected = getattr(self, "_puzzle_last_rejected_move", None)
            if last_rejected and rollback_moves != [last_rejected]:
                rollback_moves = []
            transition = (
                "opponent_reply" if len(successor_moves) == 1
                else "unapplied_bot_move" if len(rollback_moves) == 1
                else None
            )
        if transition is None:
            self._puzzle_prompt_sync_candidate = None
            self._puzzle_prompt_sync_hits = 0
            return False

        signature = (visible_board.board_fen(), bool(side_to_move), transition)
        if signature == getattr(self, "_puzzle_prompt_sync_candidate", None):
            self._puzzle_prompt_sync_hits += 1
        else:
            self._puzzle_prompt_sync_candidate = signature
            self._puzzle_prompt_sync_hits = 1
        if self._puzzle_prompt_sync_hits < 2:
            return False

        if transition == "turn_only_sync":
            chess_board.getBoard().turn = bool(side_to_move)
        elif transition != "myturn_only":
            chess_board.board = visible_board.copy(stack=False)
        self.myturn = True
        self.first_move = True
        self.pending_resync = None
        self.auto_move_failures = 0
        self._puzzle_prompt_sync_candidate = None
        self._puzzle_prompt_sync_hits = 0
        self.board_state_changed.emit(chess_board.getFen())
        self.logger.info(
            "Puzzle turn recovered from two stable prompt-and-position frames: "
            f"{chess_board.getFen()}"
        )
        self.write_label.emit(translate(self.language, "position_resynced"))
        return True

    @staticmethod
    def _puzzle_position_key(board):
        return (
            board.board_fen(),
            bool(board.turn),
            board.castling_xfen(),
            chess.square_name(board.ep_square) if board.ep_square is not None else "-",
        )

    def _start_opponent_analysis(self, board, move):
        with self._engine_shutdown_lock:
            executor = self._opponent_analysis_executor
            if executor is None:
                return
            try:
                executor.submit(
                    self._analyze_and_emit_opponent_move,
                    board,
                    move,
                )
            except RuntimeError:
                return

    def _select_adaptive_engine(self, maia_engine, board):
        rescue = (
            getattr(self, "maia_rescue_engine", None)
            or getattr(self, "adaptive_stockfish_engine", None)
        )
        if rescue is None:
            return maia_engine
        endgame_enabled = getattr(self.config, "maia_endgame_stockfish", False)
        is_endgame = endgame_enabled and self._is_endgame_phase(board)
        if is_endgame:
            if not self._endgame_rescue_active:
                self._endgame_rescue_active = True
                self.reasoning_update.emit(
                    translate(
                        self.language,
                        "endgame_rescue_on",
                        engine=self._rescue_engine_name(),
                    )
                )
                self.update_elo_status.emit(
                    self._rescue_status_text()
                )
            return rescue
        self._endgame_rescue_active = False
        if not getattr(self.config, "maia_adaptive_stockfish", False):
            return maia_engine
        try:
            score = rescue.evaluate_position(board, self.player_is_white)
        except Exception as error:
            self.logger.warning(f"Adaptive position evaluation failed: {error}")
            return rescue if self._adaptive_rescue_active else maia_engine

        if not self._adaptive_rescue_active and score <= -150:
            self._adaptive_rescue_active = True
            self.reasoning_update.emit(translate(
                self.language,
                "adaptive_rescue_on",
                score=score / 100.0,
                engine=self._rescue_engine_name(),
            ))
            self.update_elo_status.emit(self._rescue_status_text())
        elif self._adaptive_rescue_active and score >= -30:
            self._adaptive_rescue_active = False
            self.reasoning_update.emit(translate(
                self.language, "adaptive_stockfish_off", score=score / 100.0
            ))
            self.update_elo_status.emit(
                translate(self.language, "engine_maia", elo=self.config.maia_elo)
            )
        return rescue if self._adaptive_rescue_active else maia_engine

    def _rescue_engine_name(self):
        key = (
            "engine_lc0_name"
            if getattr(self.config, "maia_rescue_engine", "stockfish") == "lc0"
            else "engine_stockfish"
        )
        return translate(self.language, key)

    def _rescue_status_text(self):
        return translate(
            self.language,
            "engine_rescue",
            engine=self._rescue_engine_name(),
        )

    @staticmethod
    def _is_endgame_phase(board):
        """Detect a genuine low-material endgame using weighted game phase.

        Knights/bishops count 1, rooks 2, and queens 4. Queenless positions
        enter the endgame at phase 6; with a queen present the stricter phase-4
        threshold prevents heavy-piece middlegames from switching too early.
        """
        phase_weights = {
            chess.KNIGHT: 1,
            chess.BISHOP: 1,
            chess.ROOK: 2,
            chess.QUEEN: 4,
        }
        phase = sum(
            len(board.pieces(piece_type, colour)) * weight
            for piece_type, weight in phase_weights.items()
            for colour in (chess.WHITE, chess.BLACK)
        )
        queens_remain = bool(
            board.pieces(chess.QUEEN, chess.WHITE)
            or board.pieces(chess.QUEEN, chess.BLACK)
        )
        return phase <= (4 if queens_remain else 6)

    def _shutdown_opponent_analysis(self):
        """Cancel queued analysis without delaying game termination."""
        executor = self._opponent_analysis_executor
        self._opponent_analysis_executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def shutdown_engines(self, force=True):
        """Stop work and close every owned engine exactly once."""
        self.game_stopped = True
        self.game_running = False
        with self._engine_shutdown_lock:
            executor = self._opponent_analysis_executor
            self._opponent_analysis_executor = None

            engines = []
            for engine in (
                self.engine_manager,
                self.maia_rescue_engine,
                self.adaptive_stockfish_engine,
                self.opponent_analysis_engine
                if self._owns_opponent_analysis_engine
                else None,
            ):
                if engine is not None and all(engine is not item for item in engines):
                    engines.append(engine)

            self.engine_manager = None
            self.maia_rescue_engine = None
            self.adaptive_stockfish_engine = None
            self.opponent_analysis_engine = None
            self._owns_opponent_analysis_engine = False

        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        for engine in engines:
            try:
                engine.close(force=force)
            except TypeError:
                engine.close()
            except Exception as error:
                self.logger.warning(f"Could not force-close chess engine: {error}")

    def _shutdown_engines_async(self):
        """Interrupt blocking engine work without blocking the Qt GUI caller."""
        self.game_stopped = True
        self.game_running = False
        with self._engine_shutdown_lock:
            shutdown_thread = self._engine_shutdown_thread
            if shutdown_thread is not None and shutdown_thread.is_alive():
                return shutdown_thread
            shutdown_thread = threading.Thread(
                target=self.shutdown_engines,
                kwargs={"force": True},
                name="chess-engine-shutdown",
                daemon=True,
            )
            self._engine_shutdown_thread = shutdown_thread
        shutdown_thread.start()
        return shutdown_thread

    def _register_engine(self, attribute, engine, owned=False):
        """Publish a newly created engine unless shutdown already started."""
        with self._engine_shutdown_lock:
            if self.game_stopped:
                accepted = False
            else:
                setattr(self, attribute, engine)
                if owned and attribute == "opponent_analysis_engine":
                    self._owns_opponent_analysis_engine = True
                accepted = True
        if accepted:
            return True
        try:
            engine.close(force=True)
        except TypeError:
            engine.close()
        except Exception as error:
            self.logger.warning(f"Could not close late-starting chess engine: {error}")
        return False

    def _analyze_and_emit_opponent_move(self, board, move):
        analysis_text = self._analyze_opponent_move(board, move)
        if self.last_opponent_report is not None:
            self.opponent_analysis_report_update.emit(self.last_opponent_report)
        if analysis_text:
            self.opponent_analysis_update.emit(analysis_text)

    def _reset_opponent_analysis(self):
        if self.opponent_analyzer is None:
            return
        with self._engine_shutdown_lock:
            executor = self._opponent_analysis_executor
            if executor is None:
                self.opponent_analyzer.reset(preserve_peak=True)
                self.last_opponent_report = None
                return
            try:
                executor.submit(self._reset_opponent_analysis_data)
            except RuntimeError:
                return

    def _reset_opponent_analysis_data(self):
        self.opponent_analyzer.reset(preserve_peak=True)
        self.last_opponent_report = None

    def _analyze_opponent_move(self, board, move):
        if self.opponent_analyzer is None or self.opponent_analysis_engine is None:
            return None
        try:
            report = self.opponent_analyzer.analyze_move(
                self.opponent_analysis_engine,
                board.copy(stack=False),
                move,
            )
            self.last_opponent_report = report
        except Exception as error:
            self.logger.warning(f"Opponent move analysis failed for {move}: {error}")
            return translate(
                self.language,
                "opponent_analysis_unavailable",
                error=str(error),
            )

        if not report.informative:
            return translate(
                self.language,
                "opponent_analysis_skipped",
                samples=report.sample_count,
            )
        if not report.has_enough_samples:
            return translate(
                self.language,
                "opponent_analysis_collecting",
                samples=report.sample_count,
                engine_samples=report.engine_sample_count,
                minimum=MINIMUM_SAMPLES,
                acpl=report.average_cp_loss,
            )
        return translate(
            self.language,
            "opponent_analysis_result",
            elo_low=report.elo_low,
            elo_high=report.elo_high,
            confidence=translate(
                self.language,
                f"opponent_analysis_{report.confidence}",
            ),
            risk=translate(
                self.language,
                f"opponent_analysis_{report.engine_likelihood}",
            ),
            samples=report.sample_count,
        )

    def _poll_game_end_overlay(self, board, screen=None, force=False):
        now = time.monotonic()
        if not force and now < self._last_game_end_check + 0.35:
            return None
        self._last_game_end_check = now
        if not self.board_coordinates or not self.field_Cords:
            return None
        captured_screen = screen if screen is not None else self.capture_screen_array()
        board_rect = (
            self.board_coordinates[0][0],
            self.board_coordinates[0][1],
            self.board_width,
            self.board_height,
        )
        try:
            if getattr(self, "puzzle_battle_enabled", False):
                battle_result = PuzzleBattleResultDetector.from_screen(
                    captured_screen, board_rect
                )
                if battle_result is not None:
                    result = battle_result
                else:
                    result = GameEndDetector.from_screen(
                        captured_screen,
                        board_rect,
                        board,
                        self.field_Cords,
                        self.field_width,
                        self.field_height,
                        self.player_is_white,
                    )
            else:
                result = GameEndDetector.from_screen(
                    captured_screen,
                    board_rect,
                    board,
                    self.field_Cords,
                    self.field_width,
                    self.field_height,
                    self.player_is_white,
                )
        except (ValueError, cv.error) as error:
            self.logger.warning(f"Game-end overlay detection failed: {error}")
            return None
        if result is None:
            self._overlay_end_hits = 0
            self._overlay_end_signature = None
            return None
        signature = (
            result.outcome,
            result.winner_is_white,
            result.source,
            result.reason,
            result.player_score,
            result.opponent_score,
        )
        if signature == self._overlay_end_signature:
            self._overlay_end_hits += 1
        else:
            self._overlay_end_signature = signature
            self._overlay_end_hits = 1
        return result if self._overlay_end_hits >= 2 else None

    def _queue_game_result(self, result):
        if self._game_result_emitted:
            return
        self._game_result_emitted = True
        self.game_running = False
        engine_manager = getattr(self, "engine_manager", None)
        if (
            not getattr(self, "puzzle_mode", False)
            and result.source != "puzzle"
            and engine_manager is not None
            and hasattr(engine_manager, "finish_game")
        ):
            for attempt in range(2):
                try:
                    learning_report = engine_manager.finish_game(result)
                    if learning_report is not None:
                        self.logger.info(
                            "Kitty learned game result; "
                            f"model version {learning_report.model_version}"
                        )
                    break
                except OSError as error:
                    if attempt == 0:
                        self.logger.warning(
                            f"Kitty model save failed; retrying once: {error}"
                        )
                        continue
                    self.logger.warning(f"Kitty could not save game result: {error}")
                except Exception as error:
                    self.logger.warning(f"Kitty could not learn game result: {error}")
                    break
        # Never put the result behind a possibly blocked engine-analysis job.
        self._emit_game_result(result)

    def _emit_game_result(self, result):
        report = (
            self.opponent_analyzer.report(final=True)
            if self.opponent_analyzer
            else None
        )
        self.last_opponent_report = report
        self.game_result_update.emit(result.with_analysis(report))





    def detect_board(self):
        if not getattr(self, "use_existing_detection_screenshot", False):
            screenshot = pyautogui.screenshot()
            screenshot.save(f"{self.path}screen.png")

        imageDet = ImageDetection(self, self.logger)

        try:
            boardFound, self.board_coordinates, self.field_height, self.field_width, self.board_height, self.board_width = imageDet.searchBoard(
                f"{self.path}screen.png")
            self.set_board_coordinates.emit(self.board_coordinates)
            self.set_field_height.emit(self.field_height)
            self.set_field_width.emit(self.field_width)
            self.set_board_height.emit(self.board_height)
            self.set_board_width.emit(self.board_width)
        except TypeError as e:
            boardFound = False
            self.logger.warning(f"Board not detected")

        if not boardFound:
            self.write_label.emit(translate(self.language, "board_not_visible"))
            self.board_found.emit(False)
        else:
            try:
                puzzle_side_to_move = None
                configured = {
                    "white": True, "black": False,
                }.get(self.config.player_color)
                requested = (
                    self.initial_player_is_white
                    if self.initial_player_is_white is not None else configured
                )
                if self.puzzle_battle_enabled:
                    requested = None
                initial_screen = cv.imread(f"{self.path}screen.png")
                self.puzzle_mode = self.detect_puzzle_mode_from_screen(
                    initial_screen, requested
                )
                if self.puzzle_mode:
                    puzzle_side_to_move = self._puzzle_highlight_side_to_move
                    if puzzle_side_to_move is None:
                        puzzle_side_to_move, ready_screen = self.wait_for_puzzle_side(
                            initial_screen
                        )
                        cv.imwrite(f"{self.path}screen.png", ready_screen)
                        requested = puzzle_side_to_move
                    elif requested is None:
                        requested = self._puzzle_highlight_player_is_white
                    if requested is None:
                        requested = (
                            puzzle_side_to_move
                            if puzzle_side_to_move is not None
                            else getattr(self, "current_player_is_white", True)
                        )
                chess_board, player_is_white = self.recognize_position_from_file(
                    f"{self.path}screen.png",
                    requested,
                    puzzle_side_to_move=puzzle_side_to_move,
                )
                self.board_state_changed.emit(chess_board.getFen())
                self.player_color_detected.emit(player_is_white)
                self.logger.info(f"Recognized active position: {chess_board.getFen()}")
            except (ValueError, RuntimeError) as error:
                self.logger.error(f"Position recognition failed: {error}")
                self.write_label.emit(translate(self.language, "position_recognition_failed"))
                self.board_found.emit(False)
                self.finished.emit()
                return
            self.board_found.emit(True)
            self.write_label.emit("")
        self.finished.emit()

    def recognize_position_from_file(
        self, screenshot_path, requested_player_is_white=None,
        fallback_white_to_move=None, fallback_placement=None,
        puzzle_side_to_move=None, fallback_fen=None,
    ):
        screen = cv.imread(screenshot_path)
        if screen is None:
            raise ValueError("Screenshot could not be loaded")
        x, y = map(int, self.board_coordinates[0])
        board_image = screen[y:y + int(self.board_height), x:x + int(self.board_width)]
        recognition_colour = (
            requested_player_is_white
            if requested_player_is_white is not None
            else puzzle_side_to_move
        )
        result = PositionRecognizer().recognize(board_image, recognition_colour)
        if not recognition_is_reliable(result):
            weak_squares = sum(value < 0.35 for value in result.confidences)
            raise ValueError(
                "Unreliable position "
                f"(minimum={result.minimum_confidence:.2f}, "
                f"mean={result.mean_confidence:.2f}, weak_squares={weak_squares})"
            )
        safe_fallback = (
            fallback_white_to_move
            if fallback_placement == result.placement
            else None
        )
        if puzzle_side_to_move is not None:
            white_to_move = bool(puzzle_side_to_move)
        else:
            white_to_move = PositionRecognizer.infer_white_to_move(
                board_image, result, fallback=safe_fallback
            )
        if white_to_move is None:
            white_to_move = Manager._infer_turn_from_placement_transition(
                fallback_placement, fallback_white_to_move, result.placement,
                fallback_fen,
            )
        if white_to_move is None:
            if result.placement == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR":
                white_to_move = True
            elif infer_turn_from_initial_position(result.placement) is not None:
                white_to_move = infer_turn_from_initial_position(result.placement)
            else:
                raise ValueError("Could not infer side to move from highlights")
        chess_board = ChessBoard(result.fen(white_to_move))
        if not chess_board.getBoard().is_valid():
            raise ValueError("Recognized position is not a valid chess position")
        return chess_board, result.player_is_white

    @staticmethod
    def _infer_turn_from_placement_transition(
        previous_placement, previous_turn, visible_placement, previous_fen=None
    ):
        """Infer turn when the visible placement is exactly one legal move ahead."""
        if previous_placement is None or previous_turn is None:
            return None
        try:
            if previous_fen is not None:
                previous = chess.Board(previous_fen)
            else:
                side = "w" if bool(previous_turn) else "b"
                previous = chess.Board(
                    f"{previous_placement} {side} - - 0 1"
                )
        except ValueError:
            return None
        matching_turns = set()
        for move in previous.legal_moves:
            candidate = previous.copy(stack=False)
            candidate.push(move)
            if candidate.board_fen() == visible_placement:
                matching_turns.add(bool(candidate.turn))
        return matching_turns.pop() if len(matching_turns) == 1 else None

    def recognize_current_position(
        self, requested_player_is_white=None, fallback_white_to_move=None,
        fallback_placement=None, puzzle_side_to_move=None, fallback_fen=None,
    ):
        screenshot = pyautogui.screenshot()
        screenshot.save(self.turn_img)
        return self.recognize_position_from_file(
            self.turn_img, requested_player_is_white, fallback_white_to_move,
            fallback_placement, puzzle_side_to_move, fallback_fen,
        )
            
    def update_bar(self, counter):
        self.progress.emit(counter)
    def update_image(self, img_path):
        self.show_image.emit(img_path)

    def checkbox_change(self, checked):
        if not self.auto_move == checked:
            self.bar_update_counter = 0
        self.auto_move = checked

    def player_color_changed(self, player_is_white):
        # A single tuple assignment gives the polling worker a coherent command,
        # including the meaningful Automatic value None.
        self.player_colour_is_automatic = player_is_white is None
        self.locked_player_is_white = player_is_white
        self.pending_resync = (player_is_white,)

    def stopped(self):
        self._shutdown_engines_async()

    def set_paused(self, paused):
        paused = bool(paused)
        if self.paused == paused:
            return
        self.paused = paused
        if not paused and not self.game_stopped:
            # Manual moves may have changed both the placement and the turn.
            # Resume only after rebuilding the engine board from the screen.
            self.pending_resync = (self.requested_player_colour(),)

class CornerMascot(QWidget):
    """Paint the upper half of the mascot peeking into the window."""

    def __init__(self, parent):
        super().__init__(parent)
        logo_path = Path(__file__).resolve().parents[1] / "ico" / "logo.png"
        self.logo = QtGui.QPixmap(str(logo_path))
        self.art_bounds = QtGui.QRegion(self.logo.mask()).boundingRect()
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFixedSize(172, 130)

    def paintEvent(self, event):
        if self.art_bounds.isEmpty():
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.setOpacity(0.24)
        painter.translate(self.width() - 16, self.height() + 4)
        painter.rotate(-25)
        height = 234
        width = height * self.art_bounds.width() / self.art_bounds.height()
        painter.drawPixmap(
            QRectF(-width / 2, -128, width, height),
            self.logo,
            QRectF(self.art_bounds),
        )


class GUI(QMainWindow):

    stopped = pyqtSignal()
    automatic_move_change = pyqtSignal(bool)
    player_color_change = pyqtSignal(object)
    pause_changed = pyqtSignal(bool)

    def __init__(self):
        super(GUI, self).__init__()

        self.logger = Logger()
        self.config = Config()
        self.language = self.config.language
        self.theme_controller = ThemeController(self.apply_theme, parent=self)
        self.games_played = 0
        self.current_board_fen = None
        self.current_player_is_white = None

        self.started = False
        self.paused = False
        self._close_pending = False
        uic.loadUi("gui/main.ui", self)
        self._displayed_image_path = None
        self._compact_layout = None
        self._transparent_for_detection = False
        self.setup_responsive_layout()
        self.corner_mascot = CornerMascot(self.centralwidget)
        self.theme_controller.set_mode(self.config.theme)
        self.set_label_text("")
        self.reset_activity_panels()
        self.b_start.setEnabled(False)
        
        self.board_detected = False
        
        self.b_start.clicked.connect(self.start_bot)
        self.b_pause.clicked.connect(self.toggle_pause)
        self.b_detect.clicked.connect(self.detect_board)
        self.b_Settings.clicked.connect(self.show_settings)
        self.b_checkDetection.clicked.connect(self.check_detection)
        self.combo_player_color.currentIndexChanged.connect(self.on_player_color_changed)
        self.combo_engine_type.currentIndexChanged.connect(self.on_engine_type_changed)
        self.combo_maia_style.currentIndexChanged.connect(self.on_maia_style_changed)
        self.apply_translations()
        self.show()
        
        self.logger.info(f"Init Main Window")

    def setup_responsive_layout(self):
        """Replace the legacy absolute positioning with adaptive Qt layouts."""
        self.setMinimumSize(820, 660)
        self.resize(1160, 700)

        self.board_panel = QFrame(self.centralwidget)
        self.board_panel.setObjectName("boardPanel")
        self.board_layout = QVBoxLayout(self.board_panel)
        self.board_layout.setContentsMargins(16, 14, 16, 14)
        self.board_layout.setSpacing(10)

        self.board_heading = QLabel(self.board_panel)
        self.board_heading.setObjectName("boardHeading")
        self.board_subtitle = QLabel(self.board_panel)
        self.board_subtitle.setObjectName("panelSubtitle")
        self.board_layout.addWidget(self.board_heading)
        self.board_layout.addWidget(self.board_subtitle)

        self.board_workspace = QFrame(self.board_panel)
        self.board_workspace.setObjectName("boardWorkspace")
        self.board_workspace.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )
        self.board_workspace_layout = QBoxLayout(
            QBoxLayout.LeftToRight,
            self.board_workspace,
        )
        self.board_workspace_layout.setContentsMargins(0, 0, 0, 0)
        self.board_workspace_layout.setSpacing(12)
        self.board_workspace.installEventFilter(self)

        self.label_image.setAlignment(Qt.AlignCenter)
        self.label_image.setMinimumSize(260, 260)
        self.label_image.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.label_image.installEventFilter(self)
        self.board_workspace_layout.addWidget(
            self.label_image,
            1,
            Qt.AlignCenter,
        )
        self.board_layout.addWidget(self.board_workspace, 1)
        self._build_game_result_overlay()

        detection_row = QHBoxLayout()
        detection_row.setSpacing(10)
        self.b_checkDetection.setMinimumHeight(34)
        self.b_checkDetection.setMaximumWidth(180)
        self.label_board_found.setMinimumWidth(0)
        self.label_board_found.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        detection_row.addWidget(self.b_checkDetection, 0)
        detection_row.addWidget(self.label_board_found, 1)
        self.board_layout.addLayout(detection_row)

        self.control_panel = QFrame(self.centralwidget)
        self.control_panel.setObjectName("controlPanel")
        self.control_layout = QGridLayout(self.control_panel)
        self.control_layout.setContentsMargins(16, 14, 16, 14)
        self.control_layout.setHorizontalSpacing(10)
        self.control_layout.setVerticalSpacing(8)

        self.control_header = QFrame(self.control_panel)
        self.control_header.setObjectName("controlHeader")
        control_header_layout = QVBoxLayout(self.control_header)
        control_header_layout.setContentsMargins(0, 0, 0, 2)
        control_header_layout.setSpacing(2)
        self.control_heading = QLabel(self.control_header)
        self.control_heading.setObjectName("panelHeading")
        self.control_subtitle = QLabel(self.control_header)
        self.control_subtitle.setObjectName("panelSubtitle")
        control_header_layout.addWidget(self.control_heading)
        control_header_layout.addWidget(self.control_subtitle)

        self.b_pause = QPushButton(self.control_panel)
        self.b_pause.setObjectName("b_pause")
        self.b_pause.setEnabled(False)
        for button in (self.b_start, self.b_pause, self.b_detect, self.b_Settings):
            button.setMinimumHeight(40)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.b_start.setMinimumHeight(44)
        self.b_detect.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.b_Settings.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.box_automove.setMinimumHeight(30)

        self.secondary_actions = QFrame(self.control_panel)
        self.secondary_actions.setObjectName("secondaryActions")
        secondary_layout = QHBoxLayout(self.secondary_actions)
        secondary_layout.setContentsMargins(0, 0, 0, 0)
        secondary_layout.setSpacing(8)
        secondary_layout.addWidget(self.b_pause, 1)
        secondary_layout.addWidget(self.b_detect, 1)
        secondary_layout.addWidget(self.b_Settings, 1)
        self.label_player_color = QLabel(self.control_panel)
        self.combo_player_color = QComboBox(self.control_panel)
        self.combo_player_color.addItems(("", "", ""))
        self.combo_player_color.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.combo_player_color.setCurrentIndex(
            {"auto": 0, "white": 1, "black": 2}.get(self.config.player_color, 0)
        )
        self.label_player_state = QLabel(self.control_panel)
        self.label_player_state.setObjectName("playerState")
        self.label_player_state.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.label_elo = MarqueeLabel(self.control_panel)
        self.label_elo.setObjectName("labelElo")
        self.label_elo.setMinimumHeight(40)
        self.label_elo.setToolTip(engine_status_text(self.config, self.language))
        self.label_engine_type = QLabel(self.control_panel)
        self.label_engine_type.setObjectName("fieldLabel")
        self.combo_engine_type = QComboBox(self.control_panel)
        self.combo_engine_type.setObjectName("engineSelector")
        self.combo_engine_type.addItem("Stockfish", "stockfish")
        self.combo_engine_type.addItem("Maia Chess", "maia")
        self.combo_engine_type.addItem("Lc0", "lc0")
        self.combo_engine_type.addItem("Kitty Chess", "kitty")
        self.combo_engine_type.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.combo_engine_type.setCurrentIndex(max(
            0, self.combo_engine_type.findData(self.config.engine_type)
        ))
        self.label_maia_style = QLabel(self.control_panel)
        self.label_maia_style.setObjectName("fieldLabel")
        self.combo_maia_style = QComboBox(self.control_panel)
        self.combo_maia_style.setObjectName("maiaStyleSelector")
        self.combo_maia_style.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.combo_maia_style.addItem("Mặc định Maia", "default")
        self.combo_maia_style.addItem("Tùy hứng theo thế cờ", "improvisational")
        for style_name in discover_rodent_styles():
            if style_name == "default":
                continue
            self.combo_maia_style.addItem(style_name.replace("_", " ").title(), style_name)
        style_index = self.combo_maia_style.findData(self.config.maia_rodent_style)
        self.combo_maia_style.setCurrentIndex(max(0, style_index))
        self._update_maia_style_enabled()

        self.player_style_row = QFrame(self.control_panel)
        self.player_style_row.setObjectName("playerStyleRow")
        player_style_layout = QHBoxLayout(self.player_style_row)
        player_style_layout.setContentsMargins(0, 0, 0, 0)
        player_style_layout.setSpacing(8)
        self.player_color_field = QFrame(self.player_style_row)
        self.player_color_field.setObjectName("selectorField")
        player_color_layout = QVBoxLayout(self.player_color_field)
        player_color_layout.setContentsMargins(9, 6, 9, 8)
        player_color_layout.setSpacing(3)
        player_color_layout.addWidget(self.label_player_color)
        player_color_layout.addWidget(self.combo_player_color)
        self.maia_style_field = QFrame(self.player_style_row)
        self.maia_style_field.setObjectName("selectorField")
        maia_style_layout = QVBoxLayout(self.maia_style_field)
        maia_style_layout.setContentsMargins(9, 6, 9, 8)
        maia_style_layout.setSpacing(3)
        maia_style_layout.addWidget(self.label_maia_style)
        maia_style_layout.addWidget(self.combo_maia_style)
        player_style_layout.addWidget(self.player_color_field, 1)
        player_style_layout.addWidget(self.maia_style_field, 1)

        self.moves_panel = QFrame(self.control_panel)
        self.moves_panel.setObjectName("activityPanel")
        self.moves_panel.setMinimumHeight(124)
        self.moves_panel.setMaximumHeight(136)
        self.moves_panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        moves_layout = QVBoxLayout(self.moves_panel)
        moves_layout.setContentsMargins(10, 8, 10, 9)
        moves_layout.setSpacing(5)
        self.moves_title = QLabel(self.moves_panel)
        self.moves_title.setObjectName("sectionTitle")
        moves_layout.addWidget(self.moves_title)
        move_tiles = QHBoxLayout()
        move_tiles.setSpacing(8)
        self.opponent_move_card, self.opponent_move_caption, self.label_opponent_move = (
            self._create_move_card("opponentMoveCard")
        )
        self.bot_move_card, self.bot_move_caption, self.label_bot_move = (
            self._create_move_card("botMoveCard")
        )
        move_tiles.addWidget(self.opponent_move_card, 1)
        move_tiles.addWidget(self.bot_move_card, 1)
        moves_layout.addLayout(move_tiles)
        moves_layout.addStretch(1)

        self.status_panel = QFrame(self.control_panel)
        self.status_panel.setObjectName("activityPanel")
        self.status_panel.setMinimumHeight(116)
        self.status_panel.setMaximumHeight(148)
        self.status_panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        status_layout = QVBoxLayout(self.status_panel)
        status_layout.setContentsMargins(12, 10, 12, 12)
        status_layout.setSpacing(5)
        self.status_title = QLabel(self.status_panel)
        self.status_title.setObjectName("sectionTitle")
        self.board_status_caption = QLabel(self.status_panel)
        self.board_status_caption.setObjectName("fieldCaption")
        self.label_text.setWordWrap(True)
        self.label_text.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.label_text.setMinimumHeight(26)
        self.label_text.setObjectName("boardStatusValue")
        self.reasoning_caption = QLabel(self.status_panel)
        self.reasoning_caption.setObjectName("fieldCaption")
        self.label_reasoning = QLabel(self.status_panel)
        self.label_reasoning.setObjectName("reasoningValue")
        self.label_reasoning.setWordWrap(True)
        self.label_reasoning.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.label_reasoning.setMinimumHeight(34)
        status_layout.addWidget(self.status_title)
        status_layout.addWidget(self.board_status_caption)
        status_layout.addWidget(self.label_text)
        status_layout.addWidget(self.reasoning_caption)
        status_layout.addWidget(self.label_reasoning)
        status_layout.addStretch(1)

        self.activity_row = QFrame(self.control_panel)
        self.activity_row.setObjectName("activityRow")
        self.activity_row.setMinimumHeight(124)
        self.activity_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.activity_layout = QBoxLayout(
            QBoxLayout.LeftToRight,
            self.activity_row,
        )
        self.activity_layout.setContentsMargins(0, 0, 0, 0)
        self.activity_layout.setSpacing(8)
        self.activity_layout.addWidget(self.moves_panel, 1)

        self.opponent_analysis_panel = QFrame(self.control_panel)
        self.opponent_analysis_panel.setObjectName("opponentAnalysisPanel")
        analysis_layout = QVBoxLayout(self.opponent_analysis_panel)
        analysis_layout.setContentsMargins(12, 10, 12, 12)
        analysis_layout.setSpacing(7)
        self.opponent_analysis_title = QLabel(self.opponent_analysis_panel)
        self.opponent_analysis_title.setObjectName("sectionTitle")
        self.opponent_analysis_hint = QLabel(self.opponent_analysis_panel)
        self.opponent_analysis_hint.setObjectName("panelSubtitle")
        self.opponent_analysis_hint.setWordWrap(True)
        analysis_layout.addWidget(self.opponent_analysis_title)
        analysis_layout.addWidget(self.opponent_analysis_hint)
        self.analysis_metrics_layout = QBoxLayout(QBoxLayout.LeftToRight)
        self.analysis_metrics_layout.setSpacing(6)
        (
            self.opponent_elo_metric,
            self.opponent_elo_caption,
            self.opponent_elo_value,
            self.opponent_elo_note,
        ) = self._create_analysis_metric("eloMetric")
        (
            self.opponent_engine_metric,
            self.opponent_engine_caption,
            self.opponent_engine_value,
            self.opponent_engine_note,
        ) = self._create_analysis_metric("engineMetric")
        engine_layout = self.opponent_engine_metric.layout()
        self.engine_status_divider = QFrame(self.opponent_engine_metric)
        self.engine_status_divider.setObjectName("engineStatusDivider")
        self.engine_status_divider.setFixedHeight(1)
        self.opponent_status_value = QLabel(self.opponent_engine_metric)
        self.opponent_status_value.setObjectName("metricValue")
        self.opponent_status_value.setWordWrap(True)
        self.opponent_status_value.setMinimumHeight(30)
        self.opponent_status_note = QLabel(self.opponent_engine_metric)
        self.opponent_status_note.setObjectName("metricNote")
        self.opponent_status_note.setWordWrap(True)
        engine_layout.addSpacing(5)
        engine_layout.addWidget(self.engine_status_divider)
        engine_layout.addSpacing(4)
        engine_layout.addWidget(self.opponent_status_value)
        engine_layout.addWidget(self.opponent_status_note)
        for metric in (
            self.opponent_elo_metric,
            self.opponent_engine_metric,
        ):
            metric.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.analysis_metrics_layout.addWidget(
                metric,
                2 if metric is self.opponent_engine_metric else 1,
            )
        analysis_layout.addLayout(self.analysis_metrics_layout, 1)

        self.label_opponent_move.setText("—")
        self.label_bot_move.setText("—")
        self.label_reasoning.setText("—")
        self._reset_opponent_analysis_metrics()
        self.progressBar.setMinimumHeight(6)
        self.progressBar.setMaximumHeight(6)

        self.main_layout = QGridLayout(self.centralwidget)
        self.main_layout.setContentsMargins(16, 16, 16, 16)
        self.main_layout.setHorizontalSpacing(16)
        self.main_layout.setVerticalSpacing(16)
        self.main_layout.addWidget(self.board_panel, 0, 0)

        self._update_responsive_layout(force=True)

    def _build_game_result_overlay(self):
        self.game_result_overlay = QFrame(self.label_image)
        self.game_result_overlay.setObjectName("gameResultOverlay")
        self.game_result_overlay.setMinimumWidth(300)
        self.game_result_overlay.setMaximumWidth(430)
        overlay_layout = QVBoxLayout(self.game_result_overlay)
        overlay_layout.setContentsMargins(22, 18, 22, 18)
        overlay_layout.setSpacing(7)
        self.result_kicker = QLabel(self.game_result_overlay)
        self.result_kicker.setObjectName("resultKicker")
        self.result_title = QLabel(self.game_result_overlay)
        self.result_title.setObjectName("resultTitle")
        self.result_title.setWordWrap(True)
        self.result_reason = QLabel(self.game_result_overlay)
        self.result_reason.setObjectName("resultReason")
        self.result_analysis = QLabel(self.game_result_overlay)
        self.result_analysis.setObjectName("resultAnalysis")
        self.result_analysis.setWordWrap(True)
        self.result_close_button = QPushButton(self.game_result_overlay)
        self.result_close_button.setObjectName("resultCloseButton")
        self.result_close_button.setMinimumHeight(38)
        self.result_close_button.clicked.connect(self.game_result_overlay.hide)
        overlay_layout.addWidget(self.result_kicker)
        overlay_layout.addWidget(self.result_title)
        overlay_layout.addWidget(self.result_reason)
        overlay_layout.addSpacing(7)
        overlay_layout.addWidget(self.result_analysis)
        overlay_layout.addSpacing(5)
        overlay_layout.addWidget(self.result_close_button)
        shadow = QGraphicsDropShadowEffect(self.game_result_overlay)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 8)
        shadow.setColor(QtGui.QColor(33, 38, 30, 150))
        self.game_result_overlay.setGraphicsEffect(shadow)
        self.game_result_overlay.hide()

    def _create_analysis_metric(self, object_name):
        metric = QFrame(self.opponent_analysis_panel)
        metric.setObjectName(object_name)
        layout = QVBoxLayout(metric)
        layout.setContentsMargins(8, 7, 8, 8)
        layout.setSpacing(2)
        caption = QLabel(metric)
        caption.setObjectName("metricCaption")
        value = QLabel(metric)
        value.setObjectName("metricValue")
        value.setWordWrap(True)
        value.setMinimumHeight(32)
        note = QLabel(metric)
        note.setObjectName("metricNote")
        note.setWordWrap(True)
        note.setMinimumHeight(24)
        layout.addWidget(caption)
        layout.addWidget(value)
        layout.addWidget(note)
        return metric, caption, value, note

    @staticmethod
    def _set_metric_level(label, level):
        label.setProperty("level", level)
        label.style().unpolish(label)
        label.style().polish(label)

    def _create_move_card(self, object_name):
        card = QFrame(self.control_panel)
        card.setObjectName(object_name)
        layout = QVBoxLayout(card)
        card.setMinimumHeight(70)
        card.setMaximumHeight(82)
        layout.setContentsMargins(10, 7, 10, 9)
        layout.setSpacing(3)
        caption = QLabel(card)
        caption.setObjectName("moveCaption")
        value = QLabel(card)
        value.setObjectName("moveValue")
        value.setMinimumHeight(28)
        value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        value.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        layout.addWidget(caption)
        layout.addWidget(value)
        return card, caption, value

    def _clear_control_positions(self):
        for widget in (
            self.control_header,
            self.box_automove,
            self.label_player_color,
            self.combo_player_color,
            self.label_player_state,
            self.label_elo,
            self.label_engine_type,
            self.combo_engine_type,
            self.label_maia_style,
            self.combo_maia_style,
            self.player_style_row,
            self.b_start,
            self.secondary_actions,
            self.activity_row,
            self.status_panel,
            self.opponent_analysis_panel,
            self.progressBar,
        ):
            self.control_layout.removeWidget(widget)

    def _place_controls(self, compact, portrait=False, wide=False):
        self._clear_control_positions()
        self.board_layout.removeWidget(self.activity_row)
        self.board_workspace_layout.removeWidget(self.activity_row)
        analysis_enabled = bool(self.config.opponent_analysis_enabled)
        for row in range(14):
            self.control_layout.setRowStretch(row, 0)
        self.control_layout.setColumnStretch(0, 1)
        self.control_layout.setColumnStretch(1, 1)
        self.control_layout.addWidget(self.control_header, 0, 0, 1, 2)
        low_compact = bool(
            compact
            and self._compact_layout
            and self._compact_layout[1]
        )
        self.control_layout.addWidget(
            self.label_elo, 1, 0, 1, 1 if low_compact or not compact else 2
        )
        if low_compact:
            self.control_layout.addWidget(self.box_automove, 1, 1)
            self.control_layout.addWidget(self.label_engine_type, 2, 0)
            self.control_layout.addWidget(self.combo_engine_type, 2, 1)
            self.control_layout.addWidget(self.player_style_row, 3, 0, 1, 2)
            next_row = 4
        elif compact:
            self.control_layout.addWidget(self.label_engine_type, 2, 0)
            self.control_layout.addWidget(self.combo_engine_type, 2, 1)
            self.control_layout.addWidget(self.player_style_row, 3, 0, 1, 2)
            self.control_layout.addWidget(self.box_automove, 4, 0, 1, 2)
            next_row = 5
        else:
            self.control_layout.addWidget(self.box_automove, 1, 1)
            self.control_layout.addWidget(self.label_engine_type, 2, 0)
            self.control_layout.addWidget(self.combo_engine_type, 2, 1)
            self.control_layout.addWidget(self.player_style_row, 3, 0, 1, 2)
            next_row = 4
        self.control_layout.addWidget(
            self.label_player_state, next_row, 0, 1, 2
        )
        self.control_layout.addWidget(self.b_start, next_row + 1, 0, 1, 2)
        self.control_layout.addWidget(
            self.secondary_actions, next_row + 2, 0, 1, 2
        )
        # Move history belongs to the board context and remains directly below
        # the live board at every responsive breakpoint.
        self.board_layout.insertWidget(3, self.activity_row)
        status_row = next_row + 3
        self.control_layout.addWidget(
            self.status_panel, status_row, 0, 1, 2
        )
        if not analysis_enabled:
            self.control_layout.setRowStretch(status_row, 1)
            self.control_layout.addWidget(
                self.progressBar, status_row + 1, 0, 1, 2
            )
            return
        analysis_row = status_row + 1
        self.control_layout.setRowStretch(analysis_row, 1)
        self.control_layout.addWidget(
            self.opponent_analysis_panel, analysis_row, 0, 1, 2
        )
        self.control_layout.addWidget(
            self.progressBar, analysis_row + 1, 0, 1, 2
        )

    def _update_board_viewport(self):
        if not hasattr(self, "board_panel") or self.board_panel.width() <= 0:
            return
        subtitle_height = (
            self.board_subtitle.sizeHint().height()
            if self.board_subtitle.isVisible()
            else 0
        )
        reserved_height = (
            self.board_heading.sizeHint().height()
            + subtitle_height
            + self.b_checkDetection.sizeHint().height()
            + 76
        )
        workspace_width = self.board_workspace.width()
        workspace_height = self.board_workspace.height()
        if workspace_width <= 0 or workspace_height <= 0:
            workspace_width = self.board_panel.width() - 32
            workspace_height = self.board_panel.height() - reserved_height
        available_width = max(260, workspace_width)
        available_height = max(260, workspace_height)
        board_size = int(min(available_width, available_height))
        if (
            self.label_image.width() != board_size
            or self.label_image.height() != board_size
        ):
            self.label_image.setFixedSize(board_size, board_size)
            self._refresh_displayed_image()
            self._position_game_result_overlay()
        # The workspace can be resized indirectly when the right control panel
        # changes mode. Re-activate its local layout so the fixed square is
        # centered immediately instead of retaining coordinates from the
        # previous window width until the next paint pass.
        self.board_workspace_layout.invalidate()
        self.board_workspace_layout.setGeometry(self.board_workspace.rect())

    def _update_responsive_layout(self, force=False):
        if not hasattr(self, "main_layout"):
            return
        width = self.width()
        low_height = self.height() < 780
        if width < 1050 and self.height() >= 820:
            mode = "portrait"
        elif width < 1050:
            mode = "compact"
        elif width >= 1450:
            mode = "wide"
        else:
            mode = "standard"
        signature = (mode, low_height)
        analysis_enabled = bool(self.config.opponent_analysis_enabled)
        visibility_changed = (
            getattr(self, "_analysis_panel_enabled", None) != analysis_enabled
        )
        self._analysis_panel_enabled = analysis_enabled
        self.opponent_analysis_panel.setVisible(analysis_enabled)
        if (
            not force
            and not visibility_changed
            and self._compact_layout == signature
        ):
            QTimer.singleShot(0, self._update_board_viewport)
            return
        self._compact_layout = signature
        compact = mode in ("compact", "portrait")
        portrait = mode == "portrait"
        wide = mode == "wide"
        short_standard = low_height and not compact
        self.board_subtitle.setVisible(not low_height)
        self.control_subtitle.setVisible(not low_height)
        self.label_player_state.setVisible(not low_height)
        self.opponent_analysis_hint.setVisible(analysis_enabled and not low_height)
        self.opponent_analysis_panel.setMinimumHeight(
            (
                170
                if analysis_enabled and short_standard
                else 150 if analysis_enabled and low_height else 0
            )
        )
        margin = 12 if compact else 16
        gap = 12 if compact else 16
        self.main_layout.setContentsMargins(margin, margin, margin, margin)
        self.main_layout.setHorizontalSpacing(gap)
        self.control_layout.setContentsMargins(
            12 if compact else 16,
            12,
            12 if compact else 16,
            12,
        )
        # Keep the full opponent panel above the progress bar on short windows.
        self.control_layout.setVerticalSpacing(5 if short_standard else 6 if compact or low_height else 8)
        move_panel_height = 106 if low_height else 116
        self.activity_row.setMinimumHeight(move_panel_height)
        self.activity_row.setMaximumHeight(move_panel_height)
        self.activity_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.moves_panel.setMinimumHeight(move_panel_height)
        self.moves_panel.setMaximumHeight(move_panel_height)
        self.moves_panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.status_panel.setMinimumHeight(100 if short_standard else 116)
        self.activity_layout.setDirection(QBoxLayout.LeftToRight)
        # Keep the related summary metrics side by side. Stacking them made the
        # short Elo content consume a mostly empty full-width row.
        self.analysis_metrics_layout.setDirection(QBoxLayout.LeftToRight)
        self.activity_row.setMinimumWidth(0)
        self.activity_row.setMaximumWidth(16777215)
        self.opponent_analysis_panel.setSizePolicy(
            QSizePolicy.Expanding if not analysis_enabled else QSizePolicy.Preferred,
            QSizePolicy.Expanding if not analysis_enabled else QSizePolicy.Preferred,
        )
        if analysis_enabled:
            self.status_panel.setMaximumHeight(114 if short_standard else 158)
            self.status_panel.setSizePolicy(
                QSizePolicy.Ignored,
                QSizePolicy.Fixed,
            )
        else:
            self.status_panel.setMaximumHeight(16777215)
            self.status_panel.setSizePolicy(
                QSizePolicy.Ignored,
                QSizePolicy.Expanding,
            )
        self.main_layout.removeWidget(self.control_panel)
        self._place_controls(compact, portrait, wide)
        panel_widths = {
            "compact": (420, 440),
            "portrait": (370, 410),
            "standard": (400, 440),
            "wide": (480, 520),
        }
        minimum_width, maximum_width = panel_widths[mode]
        self.control_panel.setMinimumWidth(minimum_width)
        self.control_panel.setMaximumWidth(maximum_width)
        self.main_layout.addWidget(self.control_panel, 0, 1)
        self.main_layout.setColumnStretch(0, 1)
        self.main_layout.setColumnStretch(1, 0)
        QTimer.singleShot(0, self._update_board_viewport)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_responsive_layout()
        if hasattr(self, "corner_mascot"):
            self.corner_mascot.move(
                self.centralwidget.width() - self.corner_mascot.width(),
                self.centralwidget.height() - self.corner_mascot.height(),
            )
            self.corner_mascot.raise_()
        QTimer.singleShot(0, self._refresh_displayed_image)
        QTimer.singleShot(0, self._update_board_viewport)
        QTimer.singleShot(0, self._position_game_result_overlay)

    def _position_game_result_overlay(self):
        if not hasattr(self, "game_result_overlay"):
            return
        available_width = max(300, self.label_image.width() - 28)
        self.game_result_overlay.setFixedWidth(min(430, available_width))
        self.game_result_overlay.adjustSize()
        x = max(0, (self.label_image.width() - self.game_result_overlay.width()) // 2)
        y = max(0, (self.label_image.height() - self.game_result_overlay.height()) // 2)
        self.game_result_overlay.move(x, y)
        if self.game_result_overlay.isVisible():
            self.game_result_overlay.raise_()

    def eventFilter(self, watched, event):
        if (
            watched is getattr(self, "board_workspace", None)
            and event.type() == QEvent.Resize
        ):
            QTimer.singleShot(0, self._update_board_viewport)
        if watched is getattr(self, "label_image", None) and event.type() == QEvent.Resize:
            QTimer.singleShot(0, self._refresh_displayed_image)
            QTimer.singleShot(0, self._position_game_result_overlay)
        return super().eventFilter(watched, event)
        
        

    def check_detection(self):
        if self.board_detected:
            self.clear_image()
            screenshot = pyautogui.screenshot()
            screenshot.save(f"pictures/check_detection.png")
            imageDet = ImageDetection(self, self.logger)
            imageDet.saveResizedImag(f"pictures/check_detection.png",
                                     self.boardCoordinates[0][0], self.boardCoordinates[0][1],
                                     self.boardCoordinates[0][0]+self.boardWidth, self.boardCoordinates[0][1]+self.boardHeight)
            self.show_image(f"pictures/check_detection.png")
            try:
                board_image = cv.imread("pictures/check_detection.png")
                requested = (None, True, False)[self.combo_player_color.currentIndex()]
                result = PositionRecognizer().recognize(board_image, requested)
                if not recognition_is_reliable(result):
                    raise ValueError("unreliable piece recognition")
                fallback = None
                fallback_placement = None
                if self.current_board_fen:
                    fallback_board = ChessBoard(self.current_board_fen).getBoard()
                    fallback = fallback_board.turn
                    fallback_placement = fallback_board.board_fen()
                white_to_move = PositionRecognizer.infer_white_to_move(
                    board_image,
                    result,
                    fallback=(fallback if fallback_placement == result.placement else None),
                )
                if white_to_move is None:
                    white_to_move = infer_turn_from_initial_position(result.placement)
                if white_to_move is None:
                    raise ValueError("side to move is ambiguous")
                recognized = ChessBoard(result.fen(white_to_move))
                if not recognized.getBoard().is_valid():
                    raise ValueError("invalid chess position")
                self.set_current_board_fen(recognized.getFen())
                self.set_current_player_color(result.player_is_white)
                if self.started and getattr(self, "manager", None) is not None:
                    self.player_color_change.emit(result.player_is_white)
                self.set_label_text(translate(
                    self.language, "recognition_verified", fen=recognized.getFen()
                ))
            except (ValueError, RuntimeError) as error:
                self.logger.error(f"Recognition check failed: {error}")
                self.set_label_text(translate(self.language, "position_recognition_failed"))
            

        else:
            self.set_label_text(translate(self.language, "detect_first"))
            
    def start_bot(self):
        existing_thread = self.__dict__.get("thread")
        if not self.started and self._worker_thread_is_running(existing_thread):
            if not getattr(self, "_start_after_worker", False):
                self._start_after_worker = True
                existing_thread.finished.connect(
                    lambda thread=existing_thread: self._start_after_worker_finished(
                        thread
                    )
                )
            self.b_start.setEnabled(False)
            self.b_start.setText(translate(self.language, "starting_bot"))
            return

        if not self.started:
            self.game_result_overlay.hide()
            self._last_game_result = None
            self.logger.info(f"Started bot. Games played: {self.games_played}")
            
            self.games_played += 1
            
            
            self.started = True
            self.paused = False
            self.b_pause.setEnabled(True)
            self.b_pause.setText(translate(self.language, "pause_bot"))
            self.set_label_text("")
            self.set_reasoning_text(translate(self.language, "engine_calculating"))
            self.b_Settings.setEnabled(False)
            self.combo_engine_type.setEnabled(False)
            self.combo_maia_style.setEnabled(False)
            self.b_start.setText(translate(self.language, "stop_bot"))
            self.b_detect.setEnabled(False)
            
            selected_player_is_white = (
                None, True, False
            )[self.combo_player_color.currentIndex()]
            if selected_player_is_white is None and self.current_player_is_white is not None:
                selected_player_is_white = self.current_player_is_white
            self.manager = Manager(
                self,
                self.logger,
                self.checkbox_automove_isChecked(),
                self.boardCoordinates,
                self.fieldHeight,
                self.fieldWidth,
                self.boardHeight,
                self.boardWidth,
                self.current_board_fen,
                selected_player_is_white,
            )
            self.thread = QThread()
            self.manager.moveToThread(self.thread)
            
            self.thread.started.connect(self.manager.run)
            self.manager.finished.connect(self.thread.quit)
            self.manager.stopped_bot.connect(self.thread.quit)
            
            self.manager.write_label.connect(self.set_label_text)
            self.manager.progress.connect(self.progressBarUpdate)
            self.manager.show_image.connect(self.show_image)
            self.manager.auto_move_update.connect(self.sent_checkbox_isChecked)
            self.manager.board_state_changed.connect(self.set_current_board_fen)
            self.manager.player_color_detected.connect(self.set_current_player_color)
            self.manager.update_elo_status.connect(self.set_elo_text)
            self.manager.bot_move_update.connect(self.set_bot_move)
            self.manager.opponent_move_update.connect(self.set_opponent_move)
            self.manager.opponent_analysis_update.connect(self.set_opponent_analysis_text)
            self.manager.opponent_analysis_report_update.connect(
                self.set_opponent_analysis_report
            )
            self.manager.game_result_update.connect(self.show_game_result)
            self.manager.reasoning_update.connect(self.set_reasoning_text)
            self.manager.playing_style_update.connect(self.set_active_playing_style)
            
            self.delete_later()        
            self.thread.start()

            self.manager.finished.connect(
                lambda: self.set_label_text(translate(self.language, "game_finished"))
            )
            self.manager.finished.connect(self.reset_board_state)
            self.thread.finished.connect(
                lambda: self.b_Settings.setEnabled(True)
            )
            
            self.thread.finished.connect(
                lambda: self.b_start.setText(translate(self.language, "start_bot"))
            )
            self.at_finish()
            


        else:
            self.logger.info("Stop button pressed")
            self.paused = False
            self.b_pause.setEnabled(False)
            self.b_pause.setText(translate(self.language, "pause_bot"))
            self.b_start.setEnabled(False)
            self.b_start.setText(translate(self.language, "stopping_bot"))
            self.stopped.emit()

    @staticmethod
    def _worker_thread_is_running(thread):
        if thread is None:
            return False
        try:
            if sip.isdeleted(thread):
                return False
        except TypeError:
            # Test doubles and alternate Qt wrappers are not accepted by sip.
            pass
        try:
            return bool(thread.isRunning())
        except RuntimeError:
            return False

    def _start_after_worker_finished(self, finished_thread):
        if not getattr(self, "_start_after_worker", False):
            return
        self._start_after_worker = False
        if self.__dict__.get("thread") is finished_thread:
            self.thread = None
        if not self.started and self.board_detected:
            QTimer.singleShot(0, self.start_bot)

    def toggle_pause(self):
        if not self.started:
            return

        self.paused = not self.paused
        self.pause_changed.emit(self.paused)
        self.b_pause.setText(
            translate(self.language, "resume_bot" if self.paused else "pause_bot")
        )
        if self.paused:
            self.set_label_text(translate(self.language, "bot_paused"))
            self.set_reasoning_text(translate(self.language, "manual_intervention"))
        else:
            self.set_label_text(translate(self.language, "bot_resuming"))
            self.set_reasoning_text(translate(self.language, "resyncing_position"))
        
            
    def board_found(self, found):
        if found:
            self.b_start.setEnabled(True)
            self.board_detected = True
            self.label_board_found.setText(translate(self.language, "board_detected"))
            self._apply_board_found_style()
            self.b_checkDetection.setEnabled(True)
            self._move_window_away_from_board()

    def _move_window_away_from_board(self):
        """Prevent screenshots from capturing this window instead of the game."""
        if not self.boardCoordinates or not self.boardWidth or not self.boardHeight:
            return
        board_x, board_y = self.boardCoordinates[0]
        center = QPoint(
            int(board_x + self.boardWidth / 2), int(board_y + self.boardHeight / 2)
        )
        screen = QApplication.screenAt(center) or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        frame = self.frameGeometry()
        position = choose_non_overlapping_position(
            (board_x, board_y, self.boardWidth, self.boardHeight),
            (frame.x(), frame.y(), frame.width(), frame.height()),
            (available.x(), available.y(), available.width(), available.height()),
        )
        if position is not None:
            self.move(*position)

    def detect_board(self):
        # Detect Board is the explicit start of a new board/game. Stop/Start alone
        # preserves the FEN so a paused game can resume without losing its turn.
        self.current_board_fen = None
        self.current_player_is_white = None
        self.reset_activity_panels()
        self.b_detect.setEnabled(False)
        # Make the existing window transparent for one capture. Keeping it
        # logically visible avoids a hide/show cycle that looks like a restart.
        self._transparent_for_detection = True
        self.setWindowOpacity(0.0)
        QApplication.processEvents()
        
        self.thread = QThread()
        selected_player_is_white = (None, True, False)[self.combo_player_color.currentIndex()]
        self.manager = Manager(
            self,
            self.logger,
            initial_player_is_white=selected_player_is_white,
        )
        self.manager.use_existing_detection_screenshot = True
        self.manager.moveToThread(self.thread)
        
        self.thread.started.connect(self.manager.detect_board)
        
        self.manager.finished.connect(self.thread.quit)
        self.manager.progress.connect(self.progressBarUpdate)
        self.manager.write_label.connect(self.set_label_text)
        self.manager.show_image.connect(self.show_image)
        
        self.manager.set_board_coordinates.connect(self.set_boardCoordinates)
        self.manager.set_field_height.connect(self.set_fieldHeight)
        self.manager.set_field_width.connect(self.set_fieldWidth)
        self.manager.set_board_height.connect(self.set_boardHeight)
        self.manager.set_board_width.connect(self.set_boardWidth)
        self.manager.board_found.connect(self.board_found)
        self.manager.board_state_changed.connect(self.set_current_board_fen)
        self.manager.player_color_detected.connect(self.set_current_player_color)
        
        self.delete_later()
        
        QTimer.singleShot(200, self._capture_detection_screen_and_start)
        
        self.at_finish()

    def _capture_detection_screen_and_start(self):
        """Capture without our preview, then restore opacity before recognition."""
        try:
            screenshot = pyautogui.screenshot()
            screenshot.save(f"{Manager.path}screen.png")
        except Exception as error:
            self.logger.error(f"Could not capture screen for board detection: {error}")
            self.set_label_text(translate(self.language, "board_not_visible"))
            self.b_detect.setEnabled(True)
            return
        finally:
            self._transparent_for_detection = False
            self.setWindowOpacity(1.0)
            QApplication.processEvents()
        self.thread.start()

    def at_finish(self):
        worker_thread = self.thread
        worker_thread.finished.connect(
            lambda: self.progressBarUpdate(0)
        )
        worker_thread.finished.connect(
            lambda: self.b_detect.setEnabled(True)
        )
        worker_thread.finished.connect(
            lambda thread=worker_thread: self.on_thread_finished(thread)
        )

    def on_thread_finished(self, finished_thread=None):
        if self._transparent_for_detection:
            self._transparent_for_detection = False
            self.setWindowOpacity(1.0)
        self.started = False
        self.paused = False
        self.b_pause.setEnabled(False)
        self.b_pause.setText(translate(self.language, "pause_bot"))
        self.b_start.setEnabled(self.board_detected)
        self.b_start.setText(translate(self.language, "start_bot"))
        self.combo_engine_type.setEnabled(True)
        self._update_maia_style_enabled()
        self._reset_playing_style_text()
        self.set_elo_text(engine_status_text(self.config, self.language))
        if finished_thread is None or self.__dict__.get("thread") is finished_thread:
            self.thread = None
        

        
        
    def delete_later(self):
        self.manager.finished.connect(self.manager.deleteLater)
        self.manager.stopped_bot.connect(self.manager.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        

    def set_boardCoordinates(self, board_coordinates):
        self.boardCoordinates = board_coordinates

    def set_current_board_fen(self, fen):
        self.current_board_fen = fen

    def set_current_player_color(self, is_white):
        self.current_player_is_white = is_white
        if hasattr(self, "label_player_state"):
            self.label_player_state.setText(
                translate(self.language, "detected_player_color", color=(
                    translate(self.language, "white") if is_white
                    else translate(self.language, "black")
                ))
            )

    def on_player_color_changed(self, index):
        selected = (None, True, False)[index]
        if selected is not None:
            self.current_player_is_white = selected
        if self.started and getattr(self, "manager", None) is not None:
            self.player_color_change.emit(selected)
        self.set_current_player_color(
            self.current_player_is_white if selected is None else selected
        ) if self.current_player_is_white is not None else None

    def on_engine_type_changed(self, index):
        engine_type = self.combo_engine_type.itemData(index) or "stockfish"
        self.config.engine_type = Config.save_engine_type(engine_type)
        status = engine_status_text(self.config, self.language)
        self.set_elo_text(status)
        self._update_maia_style_enabled()

    def on_maia_style_changed(self, index):
        style = self.combo_maia_style.itemData(index) or "default"
        self.config.maia_rodent_style = Config.save_maia_rodent_style(style)
        self._reset_playing_style_text()

    def _update_maia_style_enabled(self):
        if hasattr(self, "combo_maia_style"):
            self.label_maia_style.setVisible(True)
            self.combo_maia_style.setVisible(True)
            self.combo_maia_style.setEnabled(not self.started)

    def _reset_playing_style_text(self):
        if hasattr(self, "combo_maia_style") and self.combo_maia_style.count() > 1:
            self.combo_maia_style.setItemText(
                1, translate(self.language, "maia_style_improvisational")
            )

    def set_active_playing_style(self, style_name):
        self._reset_playing_style_text()
        if self.combo_maia_style.currentData() != "improvisational":
            return
        active = str(style_name).replace("_", " ").title()
        self.combo_maia_style.setItemText(1, translate(
            self.language, "playing_style_active", style=active
        ))

    def set_elo_text(self, text):
        self.label_elo.setText(text)
        self.label_elo.setToolTip(text)
        rescue_labels = {
            translate(self.language, "engine_stockfish_rescue"),
            translate(
                self.language,
                "engine_rescue",
                engine=translate(self.language, "engine_stockfish"),
            ),
            translate(
                self.language,
                "engine_rescue",
                engine=translate(self.language, "engine_lc0_name"),
            ),
        }
        if text in rescue_labels:
            effective_theme = getattr(self, "_effective_theme", "light")
            self.label_elo.setStyleSheet(
                "color: {text}; background: {background}; border-color: {border}; "
                "font-weight: 700;".format(
                    text=theme_color(effective_theme, "danger_text"),
                    background=theme_color(effective_theme, "danger_bg"),
                    border=theme_color(effective_theme, "danger_border"),
                )
            )
        else:
            self.label_elo.setStyleSheet("")

    @staticmethod
    def _format_move(move):
        if not move or len(move) < 4:
            return move or "—"
        castling = {
            "e1g1": "O-O",
            "e8g8": "O-O",
            "e1c1": "O-O-O",
            "e8c8": "O-O-O",
        }
        normalized = move.lower()
        if normalized[:4] in castling:
            return castling[normalized[:4]]
        promotion = f"={move[4].upper()}" if len(move) > 4 else ""
        return f"{move[:2]} → {move[2:4]}{promotion}"

    def set_bot_move(self, move):
        self.label_bot_move.setText(self._format_move(move))

    def set_opponent_move(self, move):
        self.label_opponent_move.setText(self._format_move(move))

    def set_reasoning_text(self, text):
        self.label_reasoning.setText(text or "—")

    def set_opponent_analysis_text(self, text):
        self.opponent_status_note.setText(text or "—")

    @staticmethod
    def _opponent_elo_level(elo):
        if elo is None or elo < 1200:
            return "slate"
        if elo < 1800:
            return "blue"
        if elo < 2200:
            return "green"
        if elo < 2600:
            return "amber"
        return "red"

    def _engine_metric_text(self, likelihood, engine_samples=0, finalized=False):
        if engine_samples <= 0:
            return translate(self.language, "opponent_engine_unknown"), "slate"
        if engine_samples < 4 and not finalized:
            return translate(self.language, "opponent_engine_tracking"), "blue"
        mapping = {
            "low": ("opponent_engine_no", "green"),
            "medium": ("opponent_engine_suspected", "amber"),
            "high": ("opponent_engine_likely", "red"),
        }
        key, level = mapping.get(likelihood, ("opponent_engine_unknown", "slate"))
        return translate(self.language, key), level

    @staticmethod
    def _engine_sample_count(report):
        return getattr(report, "engine_sample_count", report.sample_count)

    def _opponent_status_state(self, report):
        samples = report.sample_count
        engine_samples = self._engine_sample_count(report)
        if getattr(report, "finalized", False):
            return "opponent_status_complete", "green"
        if samples <= 0:
            return "opponent_status_waiting", "slate"
        if engine_samples <= 0:
            return "opponent_status_elo_only", "blue"
        if engine_samples < 4:
            return "opponent_status_baseline", "blue"
        if engine_samples < 8:
            return "opponent_status_comparing", "blue"
        if engine_samples < MINIMUM_SAMPLES:
            return "opponent_status_verifying", "blue"
        if report.engine_likelihood == "high":
            return "opponent_status_alert", "red"
        if report.engine_likelihood == "medium":
            return "opponent_status_reviewing", "amber"
        return "opponent_status_monitoring", "green"

    def set_opponent_analysis_report(self, report):
        if report is None:
            return
        samples = report.sample_count
        engine_samples = self._engine_sample_count(report)
        if samples and report.estimated_elo is not None:
            self.opponent_elo_value.setText(f"{report.elo_low}–{report.elo_high}")
            self.opponent_elo_note.setText(translate(
                self.language,
                "opponent_confidence",
                confidence=translate(
                    self.language, f"opponent_analysis_{report.confidence}"
                ),
            ))
            self._set_metric_level(
                self.opponent_elo_value,
                self._opponent_elo_level(report.estimated_elo),
            )
        else:
            self.opponent_elo_value.setText("—")
            self.opponent_elo_note.setText(
                translate(self.language, "opponent_no_samples")
            )
            self._set_metric_level(self.opponent_elo_value, "slate")

        engine_text, engine_level = self._engine_metric_text(
            report.engine_likelihood,
            engine_samples,
            getattr(report, "finalized", False),
        )
        self.opponent_engine_value.setText(engine_text)
        self.opponent_engine_note.setText(translate(
            self.language,
            "opponent_engine_samples",
            engine_samples=engine_samples,
            minimum=MINIMUM_SAMPLES,
            samples=samples,
        ))
        self._set_metric_level(self.opponent_engine_value, engine_level)
        status_key, status_level = self._opponent_status_state(report)
        self.opponent_status_value.setText(translate(self.language, status_key))
        note_key = (
            "opponent_final_samples"
            if getattr(report, "finalized", False)
            else "opponent_tracking_samples"
            if engine_samples >= MINIMUM_SAMPLES
            else "opponent_engine_samples"
        )
        self.opponent_status_note.setText(translate(
            self.language,
            note_key,
            engine_samples=engine_samples,
            minimum=MINIMUM_SAMPLES,
            samples=samples,
        ))
        self._set_metric_level(self.opponent_status_value, status_level)

    def _reset_opponent_analysis_metrics(self):
        if not hasattr(self, "opponent_elo_value"):
            return
        self.opponent_elo_value.setText("—")
        self.opponent_elo_note.setText(translate(self.language, "opponent_no_samples"))
        self.opponent_engine_value.setText(
            translate(self.language, "opponent_engine_unknown")
        )
        self.opponent_engine_note.setText("—")
        status_key = (
            "opponent_status_waiting" if self.config.opponent_analysis_enabled
            else "opponent_analysis_disabled"
        )
        self.opponent_status_value.setText(translate(self.language, status_key))
        self.opponent_status_note.setText(translate(
            self.language,
            "opponent_samples",
            samples=0,
        ))
        for label in (
            self.opponent_elo_value,
            self.opponent_engine_value,
            self.opponent_status_value,
        ):
            self._set_metric_level(label, "slate")

    def show_game_result(self, result):
        self._last_game_result = result
        # Reflect termination immediately; worker cleanup completes asynchronously.
        self.b_start.setEnabled(False)
        self.b_start.setText(translate(self.language, "stopping_bot"))
        self.b_pause.setEnabled(False)
        outcome_key = f"game_result_{result.outcome}"
        reason_key = f"game_reason_{result.reason}"
        self.result_kicker.setText(translate(self.language, "game_result_kicker"))
        self.result_title.setText(translate(self.language, outcome_key))
        self.result_reason.setText(translate(self.language, reason_key))
        report = result.analysis_report
        has_battle_score = (
            result.player_score is not None and result.opponent_score is not None
        )
        if report is not None:
            self.set_opponent_analysis_report(report)
            self.opponent_status_value.setText(
                translate(self.language, "opponent_status_complete")
            )
            self._set_metric_level(self.opponent_status_value, "green")
        if has_battle_score:
            summary = translate(
                self.language,
                "puzzle_battle_final_score",
                player=result.player_score,
                opponent=result.opponent_score,
            )
        elif report is None or report.estimated_elo is None:
            summary = translate(self.language, "game_result_analysis_empty")
        else:
            engine_text, _ = self._engine_metric_text(
                report.engine_likelihood,
                self._engine_sample_count(report),
                getattr(report, "finalized", False),
            )
            summary = translate(
                self.language,
                "game_result_analysis",
                elo_low=report.elo_low,
                elo_high=report.elo_high,
                engine=engine_text.lower(),
                samples=report.sample_count,
            )
        self.result_analysis.setText(summary)
        self.result_analysis.setVisible(
            has_battle_score or self.config.opponent_analysis_enabled
        )
        self.result_close_button.setText(translate(self.language, "close_result"))
        self.set_label_text(
            f"{translate(self.language, outcome_key)} · {translate(self.language, reason_key)}"
        )
        self._position_game_result_overlay()
        self.game_result_overlay.show()
        self.game_result_overlay.raise_()

    def reset_activity_panels(self):
        if hasattr(self, "label_bot_move"):
            self.label_bot_move.setText("—")
            self.label_opponent_move.setText("—")
            self.label_reasoning.setText("—")
            self._reset_opponent_analysis_metrics()
            self.game_result_overlay.hide()
            self._last_game_result = None

    def reset_board_state(self):
        self.current_board_fen = None
        self.current_player_is_white = None
        self.set_elo_text(engine_status_text(self.config, self.language))
    def set_fieldHeight(self, field_h):
        self.fieldHeight = int(field_h)
    def set_fieldWidth(self, field_w):
        self.fieldWidth = int(field_w)
    def set_boardHeight(self, board_h):
        self.boardHeight = int(board_h)
    def set_boardWidth(self, board_w):
        self.boardWidth = int(board_w)

    def show_settings(self):
        self.settings_window = SettingsWindow(self)
        self.settings_window.settings_saved.connect(self.reload_settings)
        self.settings_window.show()

    def apply_theme(self, effective_theme):
        self._effective_theme = effective_theme
        self.setStyleSheet("")
        apply_theme_palette(self, effective_theme)
        self.setStyleSheet(main_window_stylesheet(effective_theme))
        apply_native_title_bar(self, effective_theme)
        if getattr(self, "board_detected", False):
            self._apply_board_found_style()
        if hasattr(self, "label_elo"):
            self.set_elo_text(self.label_elo.text())

    def _apply_board_found_style(self):
        color = theme_color(
            getattr(self, "_effective_theme", "light"), "success"
        )
        self.label_board_found.setStyleSheet(
            f"color: {color}; font-weight: 600;"
        )

    def reload_settings(self):
        self.config = Config()
        self.language = self.config.language
        self.theme_controller.set_mode(self.config.theme)
        self.combo_engine_type.blockSignals(True)
        self.combo_engine_type.setCurrentIndex(max(
            0, self.combo_engine_type.findData(self.config.engine_type)
        ))
        self.combo_engine_type.blockSignals(False)
        self.combo_maia_style.blockSignals(True)
        style_index = self.combo_maia_style.findData(self.config.maia_rodent_style)
        self.combo_maia_style.setCurrentIndex(max(0, style_index))
        self.combo_maia_style.blockSignals(False)
        self._update_maia_style_enabled()
        self.apply_translations()
        self._update_responsive_layout(force=True)

    def apply_translations(self):
        self.setWindowTitle(translate(self.language, "window_title"))
        self.b_detect.setText(translate(self.language, "detect_board"))
        self.b_start.setText(translate(self.language, "stop_bot" if self.started else "start_bot"))
        self.b_pause.setText(
            translate(self.language, "resume_bot" if self.paused else "pause_bot")
        )
        self.b_Settings.setText(translate(self.language, "settings"))
        self.box_automove.setText(translate(self.language, "auto_mouse"))
        self.set_elo_text(engine_status_text(self.config, self.language))
        self.label_engine_type.setText(translate(self.language, "engine_selector_label"))
        self.combo_engine_type.setItemText(0, translate(self.language, "engine_stockfish"))
        self.combo_engine_type.setItemText(1, translate(self.language, "engine_maia_name"))
        self.combo_engine_type.setItemText(2, translate(self.language, "engine_lc0_name"))
        self.combo_engine_type.setItemText(3, translate(self.language, "engine_kitty_name"))
        self.combo_engine_type.setToolTip(translate(self.language, "engine_selector_tooltip"))
        self.label_maia_style.setText(translate(self.language, "maia_style_label"))
        self.combo_maia_style.setItemText(0, translate(self.language, "maia_style_default"))
        self.combo_maia_style.setItemText(
            1, translate(self.language, "maia_style_improvisational")
        )
        self.combo_maia_style.setToolTip(translate(self.language, "maia_style_tooltip"))
        self.b_checkDetection.setText(translate(self.language, "check_detection"))
        self.label_player_color.setText(translate(self.language, "player_color"))
        self.combo_player_color.setItemText(0, translate(self.language, "auto_color"))
        self.combo_player_color.setItemText(1, translate(self.language, "white"))
        self.combo_player_color.setItemText(2, translate(self.language, "black"))
        self.board_heading.setText(translate(self.language, "board_preview_title"))
        self.board_subtitle.setText(translate(self.language, "board_preview_subtitle"))
        self.control_heading.setText(translate(self.language, "control_panel_title"))
        self.control_subtitle.setText(translate(self.language, "control_panel_subtitle"))
        if not self._displayed_image_path:
            self.label_image.setText(translate(self.language, "board_empty_state"))
        self.moves_title.setText(translate(self.language, "moves_panel"))
        self.opponent_move_caption.setText(translate(self.language, "opponent_last_move"))
        self.bot_move_caption.setText(translate(self.language, "bot_last_move"))
        self.status_title.setText(translate(self.language, "status_panel"))
        self.board_status_caption.setText(translate(self.language, "board_status"))
        self.reasoning_caption.setText(translate(self.language, "reasoning_status"))
        self.opponent_analysis_title.setText(
            translate(self.language, "opponent_analysis_panel")
        )
        self.opponent_analysis_hint.setText(
            translate(self.language, "opponent_analysis_panel_hint")
        )
        self.opponent_elo_caption.setText(
            translate(self.language, "opponent_elo_metric")
        )
        self.opponent_engine_caption.setText(
            translate(self.language, "opponent_engine_metric")
        )
        if not self.started:
            self._reset_opponent_analysis_metrics()
        if getattr(self, "_last_game_result", None) is not None:
            self.show_game_result(self._last_game_result)
        if not self.board_detected:
            self.label_board_found.setText(translate(self.language, "board_not_detected"))

    def closeEvent(self, event):
        manager = getattr(self, "manager", None)
        if manager is not None:
            self.stopped.emit()
            try:
                manager.shutdown_engines(force=True)
            except Exception as error:
                self.logger.warning(f"Could not stop all engines during exit: {error}")
        # QObject already has a thread() method, so getattr(self, "thread") is not
        # a safe way to check whether our worker QThread has been created.
        thread = self.__dict__.get("thread")
        if thread is not None and not sip.isdeleted(thread) and thread.isRunning():
            if not self._close_pending:
                self._close_pending = True
                thread.finished.connect(self._finish_deferred_close)
            event.ignore()
            return
        event.accept()

    def _finish_deferred_close(self):
        self._close_pending = False
        QTimer.singleShot(0, self.close)

    def show_image(self, img_path):
        self._displayed_image_path = img_path
        self._refresh_displayed_image()

    def _refresh_displayed_image(self):
        if not getattr(self, "_displayed_image_path", None):
            return
        pixmap = QtGui.QPixmap(self._displayed_image_path)
        if pixmap.isNull():
            self.logger.error(f"Could not display image: {self._displayed_image_path}")
            return
        available = self.label_image.contentsRect().size()
        if available.width() <= 0 or available.height() <= 0:
            return
        self.label_image.setPixmap(
            pixmap.scaled(available, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self.label_image.show()

    def clear_image(self):
        self._displayed_image_path = None
        self.label_image.clear()
        self.label_image.setText(translate(self.language, "board_empty_state"))
    
    def sent_checkbox_isChecked(self):
        self.automatic_move_change.emit(self.checkbox_automove_isChecked())

    def checkbox_automove_isChecked(self):
        return self.box_automove.isChecked()

    def progressBarUpdate(self, value):
        self.progressBar.setValue(value)

    def set_label_text(self, text):
        self.label_text.setText(text or "—")






def main():
    try:
        if sys.platform == "win32":
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ChessBot.Desktop")
        app = QApplication([])
        icon_path = Path(__file__).resolve().parents[1] / "ico" / "logo.ico"
        app.setWindowIcon(QtGui.QIcon(str(icon_path)))
        window = GUI()
        app.exec_()
    except Exception as e:
        print(e)

    
