import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bot.EngineFactory import (
    EngineConfigurationError,
    create_engine_manager,
    create_puzzle_engine_manager,
    create_rescue_engine_manager,
)


class EngineFactoryTests(unittest.TestCase):
    @patch("bot.EngineFactory.MaiaManager")
    def test_creates_maia_from_the_selected_discovered_rating(self, manager_class):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lc0 = root / "lc0.exe"
            weights = root / "maia-1900.pb.gz"
            lc0.touch()
            weights.touch()
            config = SimpleNamespace(
                engine_type="maia",
                maia_lc0_path=str(lc0),
                maia_models_path=str(root),
                maia_elo=1900,
                maia_reasoning_mode="advanced",
            )

            created = create_engine_manager(config)

        manager_class.assert_called_once_with(
            str(lc0), str(weights), 1900, reasoning_mode="advanced"
        )
        self.assertIs(created, manager_class.return_value)

    def test_missing_lc0_reports_an_actionable_configuration_error(self):
        config = SimpleNamespace(
            engine_type="maia",
            maia_lc0_path="missing-lc0.exe",
            maia_models_path="maia-chess_path/maia_weights",
            maia_elo=1900,
        )

        with self.assertRaisesRegex(EngineConfigurationError, "lc0.exe"):
            create_engine_manager(config)

    def test_missing_selected_model_lists_available_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lc0 = root / "lc0.exe"
            lc0.touch()
            (root / "maia-1900.pb.gz").touch()
            config = SimpleNamespace(
                engine_type="maia",
                maia_lc0_path=str(lc0),
                maia_models_path=str(root),
                maia_elo=2100,
            )

            with self.assertRaisesRegex(
                EngineConfigurationError, "Available models: 1900"
            ):
                create_engine_manager(config)

    @patch("bot.EngineFactory.StockfishManager")
    def test_stockfish_remains_the_default_engine(self, manager_class):
        config = SimpleNamespace(
            engine_type="stockfish",
            stockfish_path_name="stockfish.exe",
            engine_elo=2600,
        )

        created = create_engine_manager(config)

        manager_class.assert_called_once_with("stockfish.exe", 2600)
        self.assertIs(created, manager_class.return_value)

    @patch("bot.EngineFactory.StockfishManager")
    def test_puzzle_battle_always_uses_unlimited_stockfish(self, manager_class):
        config = SimpleNamespace(stockfish_path_name="stockfish.exe")

        created = create_puzzle_engine_manager(config)

        manager_class.assert_called_once_with(
            "stockfish.exe", limit_strength=False
        )
        self.assertIs(created, manager_class.return_value)

    @patch("bot.EngineFactory.Lc0Manager")
    def test_creates_independent_lc0_engine(self, manager_class):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "lc0.exe"
            weights = root / "network.pb.gz"
            executable.touch()
            weights.touch()
            config = SimpleNamespace(
                engine_type="lc0",
                lc0_path=str(executable),
                lc0_weights_path=str(weights),
                lc0_elo=2450,
            )

            created = create_engine_manager(config)

        manager_class.assert_called_once_with(
            str(executable), str(weights), 2450
        )
        self.assertIs(created, manager_class.return_value)

    @patch("bot.EngineFactory.KittyManager")
    def test_creates_kitty_engine_with_learning_settings(self, manager_class):
        config = SimpleNamespace(
            engine_type="kitty",
            kitty_model_path="kitty-chess_engine/data/bot-model.json",
            kitty_depth=4,
            kitty_learning=True,
        )

        created = create_engine_manager(config)

        manager_class.assert_called_once_with(
            "kitty-chess_engine/data/bot-model.json",
            depth=4,
            learning_enabled=True,
        )
        self.assertIs(created, manager_class.return_value)

    @patch("bot.EngineFactory.Lc0Manager")
    def test_maia_can_choose_lc0_as_rescue_engine(self, manager_class):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "lc0.exe"
            weights = root / "network.pb.gz"
            executable.touch()
            weights.touch()
            config = SimpleNamespace(
                maia_rescue_engine="lc0",
                lc0_path=str(executable),
                lc0_weights_path=str(weights),
                lc0_elo=2750,
            )

            created = create_rescue_engine_manager(config)

        manager_class.assert_called_once_with(
            str(executable), str(weights), 2750
        )
        self.assertIs(created, manager_class.return_value)


if __name__ == "__main__":
    unittest.main()
