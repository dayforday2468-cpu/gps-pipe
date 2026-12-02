from functools import wraps
from time import perf_counter

from modules.primitives.logger import get_logger


def measure_time(func):
    logger = get_logger(f"{func.__module__}.{func.__name__}")

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()

        result = func(*args, **kwargs)

        elapsed = perf_counter() - start

        logger.info(
            "completed in %.4f sec",
            elapsed,
        )

        return result

    return wrapper
