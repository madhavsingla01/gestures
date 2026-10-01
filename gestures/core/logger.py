import logging
import sys
from pathlib import Path

# Create a custom logger
logger = logging.getLogger("gestures")
logger.setLevel(logging.DEBUG)  # Capture everything at the root level

# Prevent log messages from being propagated to the root logger twice
logger.propagate = False

# Ensure we don't add handlers multiple times if imported multiple times
if not logger.handlers:
    # 1. Console Handler (INFO level) - the only default!
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - [%(levelname)s] - %(name)s: %(message)s', datefmt='%H:%M:%S')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

def get_logger(name: str) -> logging.Logger:
    """Returns a child logger for a specific module."""
    return logger.getChild(name)

def enable_file_logging(filepath: str | Path = "gestures.log") -> None:
    """Enables writing detailed DEBUG logs to a specific file.
    
    Args:
        filepath: The path to save the log file.
    """
    log_file = Path(filepath)
    
    # Check if a file handler already exists to prevent duplicate logs
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            logger.warning(f"File logging is already enabled (logging to {handler.baseFilename}).")
            return
            
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s - [%(levelname)s] - %(name)s - %(module)s.%(funcName)s (%(lineno)d): %(message)s')
    file_handler.setFormatter(file_format)
    
    logger.addHandler(file_handler)
    logger.info(f"File logging enabled. Writing debug logs to: {log_file.absolute()}")
