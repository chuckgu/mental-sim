"""Keep the synthetic lab's CUDA context out of the project server.

Never run graph capture and project rendering on sibling threads in one
process because capture can include another thread's work on the same stream.
"""

import logging
from multiprocessing import get_context

from .mill_replay import Trials


def _run(pipe):
    class Reporter(Trials):
        def update(self, name, done, total):
            pipe.send(("progress", (name, done, total)))

    with pipe:
        lab = Reporter()
        while True:
            try:
                message = pipe.recv()
            except EOFError:
                return
            if message is None:
                return
            try:
                result = lab.request(message)
            except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
                pipe.send(("invalid", None))
            except Exception:
                logging.getLogger("studio").exception("Replay failed")
                # A fatal device error may surface at a later allocation or copy.
                # Never reuse a potentially compromised renderer or cached state.
                pipe.send(("failed", None))
                return
            else:
                pipe.send(("result", result))


class Playback:
    """One lazy process per server. Service serializes everything except polls."""

    def __init__(self):
        self.proc = self.link = None
        self.progress = Trials()

    def _start(self):
        ctx = get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_run, args=(child,), daemon=True)
        try:
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.proc, self.link = proc, parent

    def request(self, data):
        if data["op"] == "mill-progress":
            return self.progress.request(data)
        if self.proc is not None and not self.proc.is_alive():
            self.close()
        if self.proc is None:
            self._start()
        try:
            self.link.send(data)
            while True:
                kind, payload = self.link.recv()
                if kind == "progress":
                    self.progress.update(*payload)
                elif kind == "result":
                    return payload
                elif kind == "invalid":
                    raise ValueError("Invalid replay request")
                else:
                    self.close()
                    raise RuntimeError("Replay computation failed")
        except (EOFError, OSError) as exc:
            self.close()
            raise RuntimeError("Replay process lost") from exc

    def close(self):
        if self.proc is not None:
            self.progress = Trials()
            self.link.close()
            self.proc.join(5)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(5)
            self.proc = self.link = None
