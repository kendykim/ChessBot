import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bot.config import (
    Config,
    MAX_ENGINE_ELO,
    MAX_LC0_ELO,
    MIN_ENGINE_ELO,
    MIN_LC0_ELO,
)


class ConfigTests(unittest.TestCase):
    def test_theme_mode_round_trip_and_invalid_value_falls_back_to_system(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save("stockfish.exe", "vi", theme="dark")
                self.assertEqual(Config().theme, "dark")

                config_file.write_text(
                    "[general]\nlanguage = vi\ntheme = unsupported\n",
                    encoding="utf-8",
                )
                self.assertEqual(Config().theme, "system")

    def test_stockfish_elo_is_clamped_to_supported_range(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save("stockfish.exe", "vi", engine_elo=9999)
                self.assertEqual(Config().engine_elo, MAX_ENGINE_ELO)

                Config.save("stockfish.exe", "vi", engine_elo=1)
                self.assertEqual(Config().engine_elo, MIN_ENGINE_ELO)

    def test_engine_type_can_be_saved_from_main_window(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                self.assertEqual(Config.save_engine_type("maia"), "maia")
                self.assertEqual(Config().engine_type, "maia")

                self.assertEqual(Config.save_engine_type("lc0"), "lc0")
                self.assertEqual(Config().engine_type, "lc0")

                self.assertEqual(Config.save_engine_type("unsupported"), "stockfish")
                self.assertEqual(Config().engine_type, "stockfish")

    def test_maia_engine_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    stockfish_path="stockfish.exe",
                    language="vi",
                    engine_type="maia",
                    maia_lc0_path="lc0.exe",
                    maia_models_path="maia-models",
                    maia_elo=1900,
                    maia_reasoning_mode="advanced",
                )
                config = Config()

            self.assertEqual(config.engine_type, "maia")
            self.assertEqual(config.maia_lc0_path, "lc0.exe")
            self.assertEqual(config.maia_models_path, "maia-models")
            self.assertEqual(config.maia_elo, 1900)
            self.assertEqual(config.maia_reasoning_mode, "advanced")

    def test_lc0_engine_and_maia_rescue_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    stockfish_path="stockfish.exe",
                    language="vi",
                    engine_type="lc0",
                    lc0_path="lc0/lc0.exe",
                    lc0_weights_path="lc0/network.pb.gz",
                    lc0_elo=2450,
                    maia_rescue_engine="lc0",
                )
                config = Config()

            self.assertEqual(config.engine_type, "lc0")
            self.assertEqual(config.lc0_path, "lc0/lc0.exe")
            self.assertEqual(config.lc0_weights_path, "lc0/network.pb.gz")
            self.assertEqual(config.lc0_elo, 2450)
            self.assertEqual(config.maia_rescue_engine, "lc0")

    def test_kitty_engine_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    stockfish_path="stockfish.exe",
                    language="vi",
                    engine_type="kitty",
                    kitty_model_path="models/kitty-bot.json",
                    kitty_depth=5,
                    kitty_learning=False,
                )
                config = Config()

            self.assertEqual(config.engine_type, "kitty")
            self.assertEqual(config.kitty_model_path, "models/kitty-bot.json")
            self.assertEqual(config.kitty_depth, 5)
            self.assertFalse(config.kitty_learning)

    def test_quick_engine_selector_accepts_kitty(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                self.assertEqual(Config.save_engine_type("kitty"), "kitty")
                self.assertEqual(Config().engine_type, "kitty")

    def test_lc0_elo_is_clamped_to_supported_range(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save("stockfish.exe", "vi", lc0_elo=9999)
                self.assertEqual(Config().lc0_elo, MAX_LC0_ELO)

                Config.save("stockfish.exe", "vi", lc0_elo=1)
                self.assertEqual(Config().lc0_elo, MIN_LC0_ELO)

    def test_smart_delay_v2_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    "stockfish.exe", "vi", 0.8, False, 1.0, 2.0,
                    "smart", 1.1, 2.4, 0.2, 0.6, 4,
                    True, True, False, True, 1850,
                )
                config = Config()

            self.assertEqual(config.delay_mode, "smart")
            self.assertEqual((config.smart_normal_min, config.smart_normal_max), (1.1, 2.4))
            self.assertEqual((config.smart_urgent_min, config.smart_urgent_max), (0.2, 0.6))
            self.assertEqual(config.smart_forced_max_moves, 4)
            self.assertTrue(config.smart_speed_in_check)
            self.assertFalse(config.smart_speed_capture)
            self.assertEqual(config.engine_elo, 1850)

    def test_human_reasoning_v3_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    stockfish_path="stockfish.exe",
                    language="vi",
                    delay_mode="human_v3",
                    engine_elo=2200,
                    v3_base_think_time=3.5,
                    v3_elo_swing=200,
                    v3_opening_fast=True,
                    v3_instant_recapture=True,
                    v3_think_deep_complex=True,
                    v3_human_move_diversity=True,
                    v3_check_material_risk=False,
                    maia_risk_reduction="strict",
                )
                config = Config()

            self.assertEqual(config.delay_mode, "human_v3")
            self.assertEqual(config.engine_elo, 2200)
            self.assertEqual(config.v3_base_think_time, 3.5)
            self.assertEqual(config.v3_elo_swing, 200)
            self.assertTrue(config.v3_opening_fast)
            self.assertTrue(config.v3_instant_recapture)
            self.assertTrue(config.v3_think_deep_complex)
            self.assertTrue(config.v3_human_move_diversity)
            self.assertFalse(config.v3_check_material_risk)
            self.assertEqual(config.maia_risk_reduction, "strict")

    def test_opponent_analysis_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    "stockfish.exe",
                    "vi",
                    opponent_analysis_enabled=True,
                    opponent_analysis_time_limit=0.35,
                )
                config = Config()

            self.assertTrue(config.opponent_analysis_enabled)
            self.assertEqual(config.opponent_analysis_time_limit, 0.35)

    def test_puzzle_solver_setting_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.cfg"
            with patch("bot.config.CONFIG_FILE", config_file):
                Config.save(
                    "stockfish.exe",
                    "vi",
                    puzzle_solver_enabled=True,
                    puzzle_solver_always=True,
                    puzzle_battle_enabled=True,
                )
                config = Config()

            self.assertTrue(config.puzzle_solver_enabled)
            self.assertTrue(config.puzzle_solver_always)
            self.assertTrue(config.puzzle_battle_enabled)


if __name__ == "__main__":
    unittest.main()
