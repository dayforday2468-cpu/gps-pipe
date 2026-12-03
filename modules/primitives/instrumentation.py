from dataclasses import dataclass
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from modules.primitives.config import TIMING_LOG_DIR
from modules.primitives.logger import get_logger


@dataclass(slots=True)
class TimingFrame:
    span_id: str
    parent_id: str | None
    start: float
    child_time: float = 0.0


class TimingRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    span_id: str
    parent_id: str | None
    name: str
    started_at: datetime
    inclusive_time: float
    exclusive_time: float
    status: Literal["completed", "failed"]


_timing_stack: list[TimingFrame] = []
_records: list[TimingRecord] = []
_output_path: Path | None = None


def initialize_instrumentation(
    script_path: str,
) -> Path:
    global _output_path

    if _timing_stack or _records:
        raise RuntimeError("Cannot initialize instrumentation with pending measurements")

    log_dir = Path(TIMING_LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_path = log_dir / f"{timestamp}_{Path(script_path).stem}.jsonl"
    output_path.touch(exist_ok=False)
    _output_path = output_path
    return output_path


def _save_timing_records() -> None:
    if _output_path is None:
        raise RuntimeError("Instrumentation is not initialized")

    with _output_path.open("a", encoding="utf-8") as file:
        for record in _records:
            file.write(record.model_dump_json() + "\n")

    _records.clear()


def measure_time(func):
    logger = get_logger(f"{func.__module__}.{func.__name__}")

    @wraps(func)
    def wrapper(*args, **kwargs):
        if _output_path is None:
            raise RuntimeError("Call initialize_instrumentation() before measured functions")

        parent = _timing_stack[-1] if _timing_stack else None
        frame = TimingFrame(
            span_id=uuid4().hex,
            parent_id=parent.span_id if parent else None,
            start=perf_counter(),
        )
        started_at = datetime.now(timezone.utc)
        status: Literal["completed", "failed"] = "completed"
        _timing_stack.append(frame)

        try:
            return func(*args, **kwargs)
        except BaseException:
            status = "failed"
            raise
        finally:
            elapsed = perf_counter() - frame.start
            _timing_stack.pop()
            if parent is not None:
                parent.child_time += elapsed
            _records.append(
                TimingRecord(
                    span_id=frame.span_id,
                    parent_id=frame.parent_id,
                    name=f"{func.__module__}.{func.__qualname__}",
                    started_at=started_at,
                    inclusive_time=elapsed,
                    exclusive_time=max(0.0, elapsed - frame.child_time),
                    status=status,
                )
            )
            if parent is None:
                _save_timing_records()
                logger.info("%s in %.4f sec", status, elapsed)

    return wrapper
