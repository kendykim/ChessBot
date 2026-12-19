import unittest

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.PuzzleMode import PuzzleBattleResultDetector


class PuzzleBattleResultDetectorTests(unittest.TestCase):
    @staticmethod
    def result_screen(left_score, right_score):
        screen = np.full((720, 1000, 3), 190, dtype=np.uint8)
        cv.rectangle(screen, (120, 120), (760, 650), (118, 148, 82), -1)
        cv.rectangle(screen, (285, 255), (600, 545), (35, 34, 32), -1)
        image = Image.fromarray(cv.cvtColor(screen, cv.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 45)
        title_font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
        draw.text(
            (345, 275), "Ván cờ kết thúc", font=title_font,
            fill=(245, 245, 245),
        )
        draw.text((345, 370), str(left_score), font=font, fill=(245, 245, 245))
        draw.text((500, 370), str(right_score), font=font, fill=(245, 245, 245))
        return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

    def test_end_modal_reports_left_as_player_and_right_as_opponent(self):
        result = PuzzleBattleResultDetector.from_screen(
            self.result_screen(22, 27), (120, 120, 640, 530)
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.outcome, "loss")
        self.assertEqual(result.reason, "puzzle_battle_finished")
        self.assertEqual(result.player_score, 22)
        self.assertEqual(result.opponent_score, 27)

    def test_higher_left_score_reports_win(self):
        result = PuzzleBattleResultDetector.from_screen(
            self.result_screen(31, 19), (120, 120, 640, 530)
        )

        self.assertEqual(result.outcome, "win")
        self.assertEqual((result.player_score, result.opponent_score), (31, 19))

    def test_dark_numeric_modal_without_end_title_is_rejected(self):
        screen = self.result_screen(22, 27)
        cv.rectangle(screen, (285, 255), (600, 335), (35, 34, 32), -1)

        result = PuzzleBattleResultDetector.from_screen(
            screen, (120, 120, 640, 530)
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
