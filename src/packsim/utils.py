import numbers
import os
from typing import Any

import numpy as np


class ReadOnlyArrays:
    def __setstate__(self, state: dict[str, Any]) -> None:
        # NumPy restores pickled arrays as writeable, including fields of frozen dataclasses.
        for value in state.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        self.__dict__.update(state)


def locked(values: Any, dtype: type) -> np.ndarray:
    array = np.array(values, dtype=dtype)
    array.flags.writeable = False
    return array


def available_cpus() -> int:
    process_count = getattr(os, "process_cpu_count", None)
    if process_count is not None:
        count = process_count()
        if count is not None:
            return max(1, count)
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return max(1, len(affinity(0)))
        except OSError:
            pass
    return os.cpu_count() or 1


def resolve_workers(workers: int | None) -> int:
    if workers is None:
        return 1
    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral):
        raise TypeError("workers must be None, -1, or a positive integer")
    workers = int(workers)
    if workers == -1:
        return available_cpus()
    if workers <= 0:
        raise ValueError("workers must be -1 or a positive integer")
    return workers
