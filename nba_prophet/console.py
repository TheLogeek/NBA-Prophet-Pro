"""Terminal progress output for long-running actions.

Streamlit shows a spinner in the browser; this shows what is actually happening
in the terminal that launched the app. Uses ASCII only so it works on Windows
consoles with cp1252 encoding.
"""

from __future__ import annotations

import os
import re
import sys
import time
from typing import Any, Callable

_RATIO = re.compile(r"(\d+)\s*/\s*(\d+)")
Reporter = Callable[[str], None]


class ConsoleProgress:
    """Prints one updating line, with a bar when a `done/total` appears."""

    def __init__(self, label: str, width: int = 24, stream: Any = None) -> None:
        self.label = label
        self.width = width
        self.stream = stream or sys.stdout
        self.started = time.monotonic()
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)()) and not os.getenv("PYTEST_CURRENT_TEST")
        self._last = ""
        self._last_at = 0.0
        self._last_ratio_print_at = 0.0
        self._painted = False
        self._width = 0

    def __call__(self, message: str) -> None:
        text = str(message)
        match = _RATIO.search(text)
        if match:
            done, total = int(match.group(1)), int(match.group(2))
            if total > 0:
                fraction = min(1.0, max(0.0, done / total))
                filled = round(fraction * self.width)
                bar = "#" * filled + "." * (self.width - filled)
                text = f"[{bar}] {fraction * 100:3.0f}% {text}"
        line = f"{self.label}: {text}"
        now = time.monotonic()
        if line == self._last and now - self._last_at < 1.0:
            return
        self._last, self._last_at = line, now
        if self.tty:
            self.stream.write("\r" + " " * self._width + "\r" + line[:118])
            self.stream.flush()
            self._width = min(len(line), 118)
            self._painted = True
        elif not match or now - self._last_ratio_print_at >= 2.0:
            print(line, file=self.stream, flush=True)
            if match:
                self._last_ratio_print_at = now

    def done(self, message: str) -> None:
        """Finish the line cleanly, even when a progress bar was painted."""
        elapsed = time.monotonic() - self.started
        self._clear()
        print(f"{self.label}: {message} ({elapsed:.1f}s)", file=self.stream, flush=True)
        self._painted = False
        self._width = 0

    def error(self, message: str) -> None:
        self._clear()
        print(f"{self.label}: FAILED - {message}", file=self.stream, flush=True)
        self._painted = False
        self._width = 0

    def _clear(self) -> None:
        if self.tty and self._painted:
            self.stream.write("\r" + " " * self._width + "\r")
            self.stream.flush()


class FanoutProgress:
    """Sends progress to the terminal and to an optional UI callback."""

    def __init__(self, *reporters: Reporter) -> None:
        self.reporters = reporters

    def __call__(self, message: str) -> None:
        for reporter in self.reporters:
            reporter(message)

    def done(self, message: str) -> None:
        for reporter in self.reporters:
            finish = getattr(reporter, "done", None)
            if finish:
                finish(message)
            else:
                reporter(message)

    def error(self, message: str) -> None:
        for reporter in self.reporters:
            fail = getattr(reporter, "error", None)
            if fail:
                fail(message)
            else:
                reporter(message)


def console_progress(label: str, width: int = 24) -> ConsoleProgress:
    return ConsoleProgress(label, width=width)
