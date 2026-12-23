import logging
from pathlib import Path


def setup_logger(name: str, level: str = "INFO",
                 log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        if log_file is not None:
            fh = logging.FileHandler(str(log_file), encoding="utf-8")
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger
