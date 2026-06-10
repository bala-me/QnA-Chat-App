"""
Coloured, structured logger for the RAG ingestion pipeline.
Every stage writes stage-prefixed lines so you can see exactly where
the pipeline is at a glance.
"""
import logging
import sys
from colorama import Fore, Style, init

init(autoreset=True)

STAGE_COLORS = {
    "EXTRACT":  Fore.CYAN,
    "CHUNK":    Fore.YELLOW,
    "EMBED":    Fore.MAGENTA,
    "STORE":    Fore.GREEN,
    "PIPELINE": Fore.BLUE,
    "ERROR":    Fore.RED,
}

class StageFormatter(logging.Formatter):
    def format(self, record):
        stage = getattr(record, "stage", "PIPELINE")
        color = STAGE_COLORS.get(stage, Fore.WHITE)
        prefix = f"{color}[{stage:8s}]{Style.RESET_ALL}"
        level  = f"{Fore.WHITE}{record.levelname:7s}{Style.RESET_ALL}"
        return f"{prefix} {level} {record.getMessage()}"

def get_logger(name: str = "rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StageFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    return logger

def stage_log(logger, stage: str, level: str, msg: str):
    """Convenience: emit a log with a stage tag."""
    extra = {"stage": stage}
    getattr(logger, level)(msg, extra=extra)
