"""One place that decides what operators see when Gemini cannot be used.

Whatever the cause (network, quota, account, provider outage), the cockpit and the console show
one plain message, and the stack carries on with the rule-based parser. The full error is kept
in logs/gemini_errors.log for whoever maintains the stack. Set TALON_DEBUG_LLM=1 to print it too.
"""

import os
import threading
import time

UNREACHABLE = "Gemini is unreachable right now; commands are handled by the onboard rule-based parser."
VOICE_UNREACHABLE = "Gemini voice transcription is unreachable right now; please type the command."

_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "gemini_errors.log")
_lock = threading.Lock()


def record(source: str, err: BaseException) -> None:
    """Keep the real error for debugging, out of the operator's view."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{source}] {type(err).__name__}: {err}\n"
    try:
        with _lock:
            os.makedirs(os.path.dirname(_LOG), exist_ok=True)
            with open(_LOG, "a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        pass
    if os.environ.get("TALON_DEBUG_LLM") == "1":
        print(line.rstrip(), flush=True)
