"""Keep native physics, rendering and worker execution in separate processes."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context


@contextmanager
def worker_map(workers, *, initializer=None):
    """Ordered map with a serial path for notebooks and isolated runtimes."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive number of workers")
    if workers == 1:
        if initializer is not None:
            initializer()
        yield map
        return
    # Forking after native threads have started can deadlock a child.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=initializer
    ) as pool:
        yield pool.map
