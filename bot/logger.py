import logging.handlers
import sys


def _utf8_console_stream(stream):
    """Make Windows console streams accept all translated bot messages."""
    try:
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, OSError, ValueError):
        pass
    return stream

class Logger:
    def __init__(self, logging_service="chessbot"):
        self.Logger = logging.getLogger(f"{logging_service}_logger")
        self.Logger.setLevel(logging.DEBUG)
        if self.Logger.handlers:
            return
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt='%m/%d/%Y %I:%M:%S %p')
        fh = logging.FileHandler(
            f"logs/{logging_service}_logger.txt",
            encoding="utf-8",
            errors="backslashreplace",
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        self.Logger.addHandler(fh)

        # logging to console
        ch = logging.StreamHandler(_utf8_console_stream(sys.stderr))
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        self.Logger.addHandler(ch)
        
    def info(self, msg):
      self.Logger.info(msg)
    def error(self, msg):
      self.Logger.error(msg)
    def debug(self, msg):
      self.Logger.debug(msg)
    def warning(self, msg):
      self.Logger.warning(msg)
    def exception(self, msg):
      self.Logger.exception(msg)
