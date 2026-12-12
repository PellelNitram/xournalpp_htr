"""The log of the last ``xournalpp_htr run``, which the plugin asks for.

Xournal++ has no console, so a failed run would otherwise leave no trace. The
plugin passes ``--log-file``, a file in its own folder; ``doctor`` shows it.
It holds the last run only, so it never grows.
"""

import sys
import traceback
from datetime import datetime
from pathlib import Path

from xournalpp_htr.utils import REPORT_HINT

LOG_NAME = "run.log"
FAILED = "Run failed."
FINISHED = "Run finished."


class _Tee:
    """A text stream that writes to the original stream and to the log."""

    def __init__(self, stream, log):
        self._stream = stream
        self._log = log

    def write(self, text):
        written = self._stream.write(text)
        self._log.write(text)
        self._log.flush()
        return written

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def run_logged(function, log_file: Path | None, description: str) -> int:
    """Call ``function()``, copying its output to ``log_file``; returns the exit code.

    An error is written to the log and to stderr as a traceback, and gives 1.
    With no ``log_file``, or one that cannot be written, ``function`` runs as is.
    """
    if log_file is None:
        function()
        return 0
    try:
        log = open(log_file, "w", encoding="utf-8", errors="replace")
    except OSError as error:
        print(f"Cannot write the log {log_file}: {error}", file=sys.stderr)
        function()
        return 0

    with log:
        log.write(f"{datetime.now().isoformat(timespec='seconds')} {description}\n")
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out, log), _Tee(err, log)
        try:
            function()
        except BaseException as error:  # also `SystemExit`: it is a way to fail
            if isinstance(error, SystemExit) and not error.code:
                code = 0
            else:
                code = error.code if isinstance(error, SystemExit) else 1
                if not isinstance(error, SystemExit):
                    traceback.print_exc()
                    print(REPORT_HINT, file=sys.stderr)
            sys.stdout, sys.stderr = out, err
            log.write((FINISHED if code == 0 else FAILED) + "\n")
            return code if isinstance(code, int) else 1
        finally:
            sys.stdout, sys.stderr = out, err
        log.write(FINISHED + "\n")
    return 0


def last_failure(log_file: Path, lines: int = 8) -> str | None:
    """The end of the log if the last run failed, otherwise ``None``."""
    try:
        text = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.rstrip().endswith(FAILED):
        return None
    tail = [line for line in text.splitlines() if line.strip()][-lines - 1 : -1]
    return "\n".join(tail)
