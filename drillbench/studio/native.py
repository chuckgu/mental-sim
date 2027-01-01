"""Small C++ kernels that are built once for every state of their source."""

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

FLAGS = "-std=c++17 -O3 -ffp-contract=off -fPIC -shared".split()


@lru_cache(maxsize=None)
def library(name):
    """The library made from `name.cpp` beside this file."""
    source = Path(__file__).with_name(f"{name}.cpp")
    cache = source.parents[2] / ".build" / "native"
    cache.mkdir(parents=True, exist_ok=True)
    state = sha256(source.read_bytes() + " ".join(FLAGS).encode()).hexdigest()
    made = cache / f"{name}-{state[:24]}.so"
    if not made.exists():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            part = Path(folder) / made.name
            subprocess.run(["g++", *FLAGS, source, "-o", part], check=True)
            part.replace(made)
    return ct.CDLL(str(made))
