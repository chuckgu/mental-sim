"""Lines of JSON from a program outside, read strictly.

This stands apart from the web server. A sealed round binds the code that its referee
imports, and no change of a page should break the seal.
"""

import json
import os
from select import select
from time import monotonic

LIMIT = 1024  # bytes of a line


class Reader:
    """Bound both the reply size and the elapsed time for a complete line."""

    def __init__(self, fd, timeout):
        if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
            raise ValueError("Choose a finite response timeout in (0, 3600] seconds")
        self.fd = fd
        self.timeout = timeout
        self.buffer = bytearray()

    def line(self):
        deadline = monotonic() + self.timeout
        while True:
            cut = self.buffer.find(b"\n")
            if cut > LIMIT or (cut == -1 and len(self.buffer) > LIMIT):
                raise ValueError("Policy reply too long")
            if cut >= 0:
                msg = bytes(self.buffer[:cut])
                del self.buffer[: cut + 1]
                return msg
            left = deadline - monotonic()
            if left <= 0 or not select([self.fd], [], [], left)[0]:
                raise ValueError(
                    f"Policy reply timeout after {self.timeout:g} s. Send and flush "
                    "one line per observation. Check the deadline in hello. "
                    "In practice, allow more time with --timeout."
                )
            chunk = os.read(self.fd, LIMIT + 1 - len(self.buffer))
            if not chunk:
                raise ValueError("Policy input closed before a full reply")
            self.buffer.extend(chunk)


def unique_keys(items):
    out = dict(items)
    if len(out) != len(items):
        raise ValueError("The same key twice")
    return out


def invalid_number(value):
    raise ValueError("Non-finite number")


def load(line):
    """The value of one line. No key may come twice, and every number is finite."""
    return json.loads(
        line.decode("utf-8"),
        object_pairs_hook=unique_keys,
        parse_constant=invalid_number,
    )
