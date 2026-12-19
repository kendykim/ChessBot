import io
import logging
import unittest
import uuid
from unittest.mock import patch

from bot.logger import Logger


class LoggerTests(unittest.TestCase):
    def test_console_logging_preserves_vietnamese_on_legacy_windows_encoding(self):
        raw_console = io.BytesIO()
        legacy_console = io.TextIOWrapper(
            raw_console, encoding="cp1258", errors="strict", write_through=True
        )
        service = f"unicode_{uuid.uuid4().hex}"
        old_raise_exceptions = logging.raiseExceptions
        logging.raiseExceptions = False
        try:
            with patch("sys.stderr", legacy_console), patch(
                "bot.logger.logging.FileHandler",
                return_value=logging.NullHandler(),
            ):
                logger = Logger(service)
                logger.info("Bắt lại quân tức thì")
            legacy_console.flush()
            output = raw_console.getvalue().decode("utf-8")
            self.assertIn("Bắt lại quân tức thì", output)
        finally:
            logging.raiseExceptions = old_raise_exceptions
            named_logger = logging.getLogger(f"{service}_logger")
            for handler in named_logger.handlers[:]:
                handler.close()
                named_logger.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()
