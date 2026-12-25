import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar


class StageTimer:
    """Accumulate wall-clock milliseconds for named stages."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            self.ms[name] = self.ms.get(name, 0.0) + elapsed


_current: ContextVar[StageTimer | None] = ContextVar("retrieval_stage_timer", default=None)


@contextmanager
def retrieval_timer():
    timer = StageTimer()
    token = _current.set(timer)
    try:
        yield timer
    finally:
        _current.reset(token)


def time_stage(name: str):
    """Record a stage on the active retrieval timer, or do nothing."""
    timer = _current.get()
    if timer is None:
        return nullcontext()
    return timer.stage(name)
