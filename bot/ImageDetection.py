import cv2 as cv
import numpy as np
import chess

from bot.BoardDetector import find_board



class ImageDetection:
    def __init__(self, manager, logger):
        self.manager = manager
        self.logger = logger

    def searchBoard(self, screenshot_path):
        """
        Search board on screen, rescale if not found (100x times)

        Returns:
            [[(int),(int)], int, int , int, int]: Boad coordinates left, upper corner and right lower corner x and y,
                                                single field height, single field width, board height, board width
        """
        screenshot = cv.imread(screenshot_path, cv.IMREAD_UNCHANGED)
        detected = find_board(screenshot)
        if detected is not None:
            x, y, board_w, board_h = detected
            top_left = (x, y)
            field_height = max(1, board_h // 8)
            field_width = max(1, board_w // 8)
            self.logger.info("Board detected from 8x8 grid")
            cv.imwrite("pictures/board_detection.png", screenshot[y:y + board_h, x:x + board_w])
            self.manager.update_image("pictures/board_detection.png")
            self.manager.update_bar(100)
            return True, [top_left, (x + field_width, y + field_height)], field_height, field_width, board_h, board_w

        board_layout1 = cv.imread("pictures/layout1.PNG")

        maxValue1 = 0
        #dots = "."
        threshold = 0.9
        print("Searching board", end="\r")
        for c in range(100):
            if getattr(self.manager, "game_stopped", False):
                return None
            self.manager.update_bar(c)
            #print(f"Searching board {dots*c}", end="\r")
            board_result1 = cv.matchTemplate(
                screenshot, board_layout1, cv.TM_CCOEFF_NORMED)

            _, max_val1, _, max_loc1 = cv.minMaxLoc(
                board_result1)
            if max_val1 > maxValue1:
                maxValue1 = max_val1
                maxLoc1 = max_loc1
                board_w1 = int(board_layout1.shape[1])
                board_h1 = int(board_layout1.shape[0])
            width1 = int(board_layout1.shape[1] * 99/100)
            higth1 = int(board_layout1.shape[0] * 99/100)
            board_layout1 = cv.resize(board_layout1, (width1, higth1))
            if maxValue1 >= threshold:
                self.logger.info(f"Board detected")
                cv.imwrite("pictures/board_detection.png",
                           screenshot[maxLoc1[1]:int(maxLoc1[1]+board_h1), maxLoc1[0]:int(maxLoc1[0]+board_w1)])
                self.manager.update_image("pictures/board_detection.png")
                field_height = max(1, board_h1 // 8)
                field_width = max(1, board_w1 // 8)
                return True, [maxLoc1, (maxLoc1[0] + field_width, maxLoc1[1] + field_height)], field_height, field_width, board_h1, board_w1


    def _detect_player_is_white(self, screenimg, top_left, field_h, field_w):
        """Infer orientation from every starting-rank piece, not one fragile pixel."""
        row_luminance = []
        radius = max(2, int(min(field_h, field_w) * 0.15))
        for row in range(8):
            samples = []
            for column in range(8):
                center_x = int(top_left[0] + (column + 0.5) * field_w)
                center_y = int(top_left[1] + (row + 0.5) * field_h)
                patch = screenimg[
                    max(0, center_y - radius):center_y + radius + 1,
                    max(0, center_x - radius):center_x + radius + 1,
                    :3,
                ]
                if patch.size == 0:
                    raise ValueError("Board coordinates outside screenshot")
                # OpenCV stores BGR. These weights calculate perceived luminance.
                luminance = (
                    patch[..., 0] * 0.114
                    + patch[..., 1] * 0.587
                    + patch[..., 2] * 0.299
                )
                samples.append(float(np.median(luminance)))
            row_luminance.append(float(np.median(samples)))

        top_pieces = float(np.median(row_luminance[:2]))
        bottom_pieces = float(np.median(row_luminance[-2:]))
        confidence = abs(bottom_pieces - top_pieces)
        if confidence < 12.0:
            try:
                from .PositionRecognizer import PositionRecognizer
                board_crop = screenimg[
                    top_left[1]:top_left[1] + field_h * 8,
                    top_left[0]:top_left[0] + field_w * 8,
                ]
                if board_crop.size > 0:
                    rec = PositionRecognizer()
                    rec_result = rec.recognize(board_crop)
                    if rec_result.is_plausible:
                        self.logger.info(
                            f"Board orientation inferred from piece placement: player={'white' if rec_result.player_is_white else 'black'}"
                        )
                        return rec_result.player_is_white
            except Exception:
                pass
            self.logger.warning(
                f"Low confidence ({confidence:.1f}) in starting-rank luminance; defaulting to White orientation"
            )
            return True
        player_is_white = bottom_pieces > top_pieces
        self.logger.info(
            f"Board orientation: player={'white' if player_is_white else 'black'}, "
            f"confidence={confidence:.1f}"
        )
        return player_is_white

    def calculate_field_cords(self, top_left, field_h, field_w, manager, player_is_white=None):
        field_h = int(field_h)
        field_w = int(field_w)
        if field_h <= 0 or field_w <= 0:
            raise ValueError(f"Invalid board field size: {field_w}x{field_h}")

        screenimg = cv.imread("pictures/turn_screen.png", cv.IMREAD_UNCHANGED)
        if screenimg is None:
            raise ValueError("Could not load pictures/turn_screen.png")
        bottom_right = (int(top_left[0]+field_w), int(top_left[1]+field_h))
        start_X = top_left[0]
        start_Y = top_left[1]
        firstX = True
        firstY = True
        fields_Cords = {}
        abc = "abcdefgh"
        oneTwothree = "87654321"
        if player_is_white is None and manager is not None:
            for attr in (
                "player_is_white",
                "locked_player_is_white",
                "initial_player_is_white",
                "current_player_is_white",
            ):
                val = getattr(manager, attr, None)
                if val is not None:
                    player_is_white = bool(val)
                    break
        if player_is_white is None:
            player_is_white = self._detect_player_is_white(
                screenimg, top_left, field_h, field_w
            )
        #cv.circle(
        #    screenimg, (start_X+int(field_w/2), top_left[1]+int(field_h/2)), 5, color=(35, 120, 255))
        #cv.imwrite("test.png", screenimg)
        center_y = top_left[1] + field_h // 2
        center_x = start_X + field_w // 2
        if not (0 <= center_y < screenimg.shape[0] and 0 <= center_x < screenimg.shape[1]):
            raise ValueError(
                f"Board coordinates outside screenshot: center=({center_x}, {center_y}), "
                f"screenshot={screenimg.shape[1]}x{screenimg.shape[0]}"
            )
        if not player_is_white:
            oneTwothree = "12345678"
            abc = "hgfedcba"
        for c in range(8):
            firstX = True
            if not firstY:
                tmp = list(top_left)
                tmp[1] = int(tmp[1]+field_h)
                tmp[0] = int(start_X)
                top_left = tuple(tmp)
            else:
                firstY = False
            for c1 in range(8):
                if not firstX:
                    tmp = list(top_left)
                    tmp[0] = int(tmp[0]+field_w)
                    top_left = tuple(tmp)
                    bottom_right = (
                        int(top_left[0]+field_w), int(top_left[1]+field_h))

                else:
                    firstX = False
                #fields_Cords.append([int(top_left[0] + ( field_w / 2 )), int( top_left[1] + ( field_h / 2 ))])
                fields_Cords.update(
                    {str(abc[c1]+oneTwothree[c]): [int(top_left[0] + (field_w / 2)), int(top_left[1] + (field_h / 2))]})
                cv.rectangle(screenimg, top_left, bottom_right, color=(
                    0, 255, 0), thickness=2, lineType=cv.LINE_4)

        for key, c in fields_Cords.items():
            #print(key, c)
            cv.circle(screenimg, tuple(c), 5, color=(0, 0, 255))
            cv.putText(screenimg, str(key), tuple(
                c), cv.FONT_HERSHEY_SIMPLEX, fontScale=1, thickness=2, color=(142, 142, 142))
        #cv.imshow('Result', screenimg)
        #cv.imwrite("pictures/board_result.jpg", screenimg)
        #screenimg = cv.imread("pictures/board_result.jpg")
        cv.imwrite("pictures/board_detection.png",
                   screenimg[start_Y:int(start_Y+(field_h*8)), start_X:int(start_X+(field_w*8))])
        manager.update_image("pictures/board_detection.png")
        return fields_Cords, player_is_white

    def saveResizedImag(self, img_path, x1, y1, x2, y2):
        img = cv.imread(img_path)
        cv.imwrite(img_path,
                   img[y1:y2, x1:x2])

    def loadImag(self, img_path):
        return cv.imread(img_path)

    def detect_legal_move(self, screen, field_cords, field_height, field_width, board, excluded_move=None):
        """Detect the highlighted move using the board's own colours and legal moves.

        Chess.com changes theme colours over time, so fixed RGB ranges are brittle. The
        normal light/dark square colours are learned from the current screenshot. Legal
        chess moves then disambiguate the highlighted source and destination squares.
        """
        if screen is None or not field_cords or board is None:
            return None

        field_height = int(field_height)
        field_width = int(field_width)
        samples = {}
        parity_colours = {0: [], 1: []}

        for index, (square, (x, y)) in enumerate(field_cords.items()):
            # Sample four inset corners. A single fixed point is easily covered
            # by coordinate text, a piece edge, or Android scaling artifacts.
            offset_x = max(3, int(field_width * 0.27))
            offset_y = max(3, int(field_height * 0.27))
            radius = max(2, int(min(field_width, field_height) * 0.06))
            corner_colours = []
            for dx, dy in (
                (-offset_x, -offset_y), (offset_x, -offset_y),
                (-offset_x, offset_y), (offset_x, offset_y),
            ):
                sample_x, sample_y = int(x + dx), int(y + dy)
                if not (
                    radius <= sample_y < screen.shape[0] - radius
                    and radius <= sample_x < screen.shape[1] - radius
                ):
                    return None
                corner_colours.append(np.median(
                    screen[
                        sample_y - radius:sample_y + radius + 1,
                        sample_x - radius:sample_x + radius + 1,
                        :3,
                    ],
                    axis=(0, 1),
                ))
            colour = np.median(np.asarray(corner_colours), axis=0).astype(float)
            parity = (index // 8 + index % 8) % 2
            samples[square] = (colour, parity)
            parity_colours[parity].append(colour)

        normal_colours = {
            parity: np.median(np.asarray(colours), axis=0)
            for parity, colours in parity_colours.items()
        }
        anomaly_scores = {
            square: float(np.linalg.norm(colour - normal_colours[parity]))
            for square, (colour, parity) in samples.items()
        }

        excluded = (excluded_move or "").lower()[:4]
        excluded_endpoints = {excluded[:2], excluded[2:4]} if len(excluded) >= 4 else set()

        ranked_squares = sorted(
            anomaly_scores.keys(), key=lambda s: anomaly_scores[s], reverse=True
        )
        if len(ranked_squares) < 2:
            return None

        top1, top2 = ranked_squares[0], ranked_squares[1]
        top1_score = anomaly_scores[top1]
        top2_score = anomaly_scores[top2]

        if top2_score < 30.0:
            return None

        # If both endpoints of the previous move are still highlighted on screen,
        # the board is still showing the stale highlights of that move and no new move was made.
        if len(excluded_endpoints) >= 2 and all(
            anomaly_scores.get(sq, 0.0) >= 30.0 for sq in excluded_endpoints
        ):
            return None

        matches_by_endpoints = {}
        for move in board.legal_moves:
            uci = move.uci()
            endpoints = uci[:4]
            if endpoints == excluded:
                continue
            source, destination = uci[:2], uci[2:4]
            source_score = anomaly_scores.get(source, 0.0)
            destination_score = anomaly_scores.get(destination, 0.0)
            # Both endpoints must visibly differ from their normal square colour.
            if min(source_score, destination_score) >= 30.0:
                # Discard candidates whose endpoints do not include at least one of the top highlighted squares
                if source not in (top1, top2) and destination not in (top1, top2):
                    continue
                candidate = (source_score + destination_score, uci)
                if endpoints not in matches_by_endpoints:
                    matches_by_endpoints[endpoints] = candidate
                elif len(uci) > 4:
                    # Highlights cannot distinguish Q/R/B/N on identical endpoints.
                    # Let full-position recognition identify the promoted piece.
                    matches_by_endpoints[endpoints] = None

        matches = [candidate for candidate in matches_by_endpoints.values() if candidate]
        if not matches:
            return None
        matches.sort(reverse=True)
        # Avoid guessing when two legal moves have effectively identical evidence.
        if len(matches) > 1 and abs(matches[0][0] - matches[1][0]) < 5.0:
            return None
        return matches[0][1]

    @staticmethod
    def _piece_texture_score(screen, center, field_height, field_width):
        """Measure piece-like edges in the middle of a square, ignoring its border."""
        if screen is None:
            return 0.0
        x, y = map(int, center)
        half_w = max(3, int(field_width * 0.30))
        half_h = max(3, int(field_height * 0.30))
        y1, y2 = max(0, y - half_h), min(screen.shape[0], y + half_h + 1)
        x1, x2 = max(0, x - half_w), min(screen.shape[1], x + half_w + 1)
        patch = screen[y1:y2, x1:x2, :3].astype(np.float32)
        if patch.shape[0] < 3 or patch.shape[1] < 3:
            return 0.0
        gray = patch[..., 0] * 0.114 + patch[..., 1] * 0.587 + patch[..., 2] * 0.299
        horizontal = np.abs(np.diff(gray, axis=1))
        vertical = np.abs(np.diff(gray, axis=0))
        return float(np.mean(horizontal) + np.mean(vertical))

    def has_piece_relocated(
        self,
        before_screen,
        after_screen,
        field_cords,
        field_height,
        field_width,
        board,
        expected_move,
    ):
        """Verify that pixels show the expected piece leaving source and reaching target."""
        source, destination = expected_move[:2], expected_move[2:4]
        if source not in field_cords or destination not in field_cords:
            return False

        source_before = self._piece_texture_score(
            before_screen, field_cords[source], field_height, field_width
        )
        source_after = self._piece_texture_score(
            after_screen, field_cords[source], field_height, field_width
        )
        destination_before = self._piece_texture_score(
            before_screen, field_cords[destination], field_height, field_width
        )
        destination_after = self._piece_texture_score(
            after_screen, field_cords[destination], field_height, field_width
        )

        source_drop = source_before - source_after
        source_cleared = (
            source_before >= 1.0
            and source_drop >= max(1.0, source_before * 0.30)
            and source_after <= source_before * 0.70
        )
        destination_was_occupied = board.piece_at(chess.parse_square(destination)) is not None
        destination_gain = destination_after - destination_before
        destination_filled = destination_was_occupied or (
            destination_after >= 1.0
            and destination_gain >= max(0.8, destination_after * 0.20)
        )
        self.logger.info(
            "Move pixel verification "
            f"{expected_move}: source={source_before:.2f}->{source_after:.2f}, "
            f"destination={destination_before:.2f}->{destination_after:.2f}, "
            f"verified={source_cleared and destination_filled}"
        )
        return source_cleared and destination_filled

    def draw_circle_on_img(self, img_path, x, y):
        img = cv.imread(img_path)
        cv.circle(img, (x, y), 5, color=(0, 0, 255))
        cv.imwrite(img_path, img)
        
    def draw_rec_on_img(self, img_path, x1, y1, x2, y2):
        img = cv.imread(img_path)
        cv.rectangle(img, (x1, y1), (x2, y2), color=(
        0, 0, 255), thickness=2, lineType=cv.LINE_4)
        cv.imwrite(img_path, img)
