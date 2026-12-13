from typing import List
from engine.logger import get_logger

logger = get_logger()

class ExecutionLogger:
    def __init__(self, silent: bool = False):
        self.silent = silent
        self.logs: List[str] = []

    def log_event(self, time_str: str, message: str) -> None:
        """
        Logs a structured event with the specified timestamp and message.
        Formats the message with a divider line and prints to stdout if not silent.
        """
        if self.silent:
            return
        formatted = f"{time_str}\n{message}\n" + "-"*33
        self.logs.append(formatted)
        logger.debug(f"[EXEC] {time_str} - {message.replace(chr(10), ' | ')}")
        print(formatted)

    def clear(self) -> None:
        self.logs.clear()
