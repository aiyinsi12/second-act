import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re


def _redact(message):
    message = re.sub(r"([a-z][a-z0-9+.-]*://[^:\s/@]*:)[^@\s]+(@)", r"\1[redacted]\2", message, flags=re.I)
    return re.sub(
        r"([\"']?(?:api[_ -]?key|(?:[a-z]+_)?password|authorization)[\"']?\s*[=:]\s*[\"']?(?:Bearer\s+)?)[^\s,\"';}]+",
        r"\1[redacted]", message, flags=re.I,
    )


class CredentialFilter(logging.Filter):
    def filter(self, record):
        record.msg, record.args = _redact(record.getMessage()), ()
        return True


class CredentialFormatter(logging.Formatter):
    def format(self, record):
        return _redact(super().format(record))


def get_logger(name="actfrist"):
    logger = logging.getLogger(name)
    if not any(isinstance(item, CredentialFilter) for item in logger.filters):
        logger.addFilter(CredentialFilter())
    return logger


def configure_logging(directory):
    """Configure a bounded project log; child logger records are filtered too."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / "actfrist.log").resolve()
    logger = get_logger("actfrist")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        if isinstance(handler, RotatingFileHandler):
            if Path(handler.baseFilename) == target:
                return logger
            logger.removeHandler(handler)
            handler.close()
    handler = RotatingFileHandler(target, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    handler.addFilter(CredentialFilter())
    handler.setFormatter(CredentialFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
