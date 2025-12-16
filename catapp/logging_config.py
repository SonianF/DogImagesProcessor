import logging
import logging.config
from pathlib import Path


def setup_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('{levelname} - {message}', style="{")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    log_file = Path('./app.log')
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_format = logging.Formatter(
        fmt='{asctime} - {levelname} - {filename}:{lineno} - {message}',
        datefmt='%Y-%m-%d %H:%M:%S',
        style='{'
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    return logger
