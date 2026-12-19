"""Opt-in, bounded host timing. No GPU synchronization is added by this module."""

import atexit
import csv
import functools
import os
import threading
import time
from pathlib import Path

# Read once at startup. No wrappers or event allocations when disabled.
OUTPUT = os.environ.get("VISOMASTER_PROFILE_DIR")
ENABLED = bool(OUTPUT)
MAX_EVENTS = 250_000
_FIELDS = (
    "thread", "frame", "scope", "scope_id", "parent_scope_id", "model",
    "phase", "start_ms", "duration_ms", "status",
)
_origin = time.perf_counter_ns()
_local = threading.local()
_events = []
_lock = threading.Lock()
_dropped = 0


def _append(rows):
    global _dropped
    with _lock:
        room = max(0, MAX_EVENTS - len(_events))
        _events.extend(rows[:room])
        _dropped += max(0, len(rows) - room)


def _context():
    return getattr(_local, "context", ("", "", "", ""))


def _row(context, model, phase, start, end, status="ok"):
    frame, scope, scope_id, parent = context
    return (
        threading.get_ident(), frame, scope, scope_id, parent, model, phase,
        (start - _origin) / 1e6, (end - start) / 1e6, status,
    )


def profile_scope(label, frame_attribute=False):
    """Time a full call and attribute nested ORT timings to its scope."""
    def decorate(fn):
        if not ENABLED:
            return fn

        @functools.wraps(fn)
        def wrapped(self, *args, **kwargs):
            previous = _context()
            start = time.perf_counter_ns()
            frame = getattr(self, "frame_number", "") if frame_attribute else previous[0]
            context = (frame, label, f"{threading.get_ident()}-{start}", previous[2])
            _local.context = context
            status = "ok"
            try:
                return fn(self, *args, **kwargs)
            except BaseException:
                status = "error"
                raise
            finally:
                end = time.perf_counter_ns()
                _local.context = previous
                _append([_row(context, "", "scope_total", start, end, status)])
        return wrapped
    return decorate


class _OrtTrace:
    def __init__(self, models, session):
        self.model = next(
            (name for name, value in models.copy().items() if value is session),
            type(session).__name__,
        )
        self.context = _context()
        self.last = time.perf_counter_ns()
        self.rows = []

    def mark(self, phase):
        now = time.perf_counter_ns()
        self.rows.append(_row(self.context, self.model, phase, self.last, now))
        self.last = now

    def finish(self, completed):
        if not completed:
            now = time.perf_counter_ns()
            self.rows.append(
                _row(self.context, self.model, "interrupted", self.last, now, "error")
            )
        _append(self.rows)


def start_ort(models, session):
    return _OrtTrace(models, session) if ENABLED else None


def _save():
    if not ENABLED:
        return
    with _lock:
        rows, dropped = list(_events), _dropped
    if not rows:
        return
    try:
        directory = Path(OUTPUT).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"visomaster-trace-{os.getpid()}-{time.time_ns()}.csv"
        with path.open("x", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(_FIELDS)
            writer.writerows(rows)
        print(f"[PROFILE] {len(rows)} events saved to {path}; dropped={dropped}")
        if dropped:
            print("[PROFILE] Event limit reached; use a shorter clip.")
    except OSError as exc:
        print(f"[PROFILE] Could not save trace: {exc}")


if ENABLED:
    atexit.register(_save)
