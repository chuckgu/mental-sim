"""Local synchronous simulator. Distinct browser tabs own separate episodes."""

import argparse
import json
import secrets
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from threading import Lock

import cv2 as cv
import numpy as np

from ..spine.export import b64
from ..transfer.serve import Viewer
from . import ROOT
from .env import ACTIONS, Episode, Rig
from .policies import POLICIES, CommandQueue, decide, red_area
from .publish import publish


def packet(env, include_cap):
    w = env.world
    ch = env.channel
    tip = w.arm.tip
    d = env.diagnostics()
    d["red"] = red_area(env.rgb)
    d["applied"] = bool(ch.applied)
    u = np.rint(w.layers.u * 10000)
    nz = np.flatnonzero(u)
    y = ch.indices[1][0]
    temp = ch.temp[:, y, :]
    ok, buf = cv.imencode(".jpg", env.rgb[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Image encoder")
    item = dict(
        stats=d,
        jpeg=b64(buf, "u1"),
        spec=asdict(env.spec),
        done=env.done,
        delta=b64(np.c_[nz, u[nz]], "<i4"),
        deleted=w.stock.removed.copy(),
        pose=w.arm.transforms(),
        tip=tip.tolist(),
        phase=float(env.phase),
        sealed=ch.seal.tolist(),
        broken=ch.broken.tolist(),
        hot=b64(np.clip(temp * 85.0, 0, 255), "u1"),
    )
    if include_cap:
        cap = w.scene.bone.initial.ravel()
        idx = np.flatnonzero(cap != env.rig.scene.bone.initial.ravel())
        item.update(indices=b64(idx, "<u4"), values=b64(cap[idx], "<f4"))
    return item


class Conflict(Exception):
    pass


class Session:
    def __init__(self, rig, seed, lag=0):
        self.queue = CommandQueue(lag)
        self.env = Episode(rig, seed)
        self.revision = 0
        self.checkpoint = None
        self.history = []
        self.policies = {key: p() for key, p in POLICIES.items()}

    def advance(self, key):
        e = self.env
        # All policies observe the same prefix even when the user takes over.
        choices = {name: decide(p, e) for name, p in self.policies.items()}
        a = self.queue.push(choices.get(key, key))
        e.step(a)
        self.history.append(dict(action=a, source_policy=key, **e.diagnostics()))

    def run(self, op, key):
        if op == "step":
            if self.env.done:
                raise Conflict()
            if type(key) is not str or (key not in ACTIONS and key not in POLICIES):
                raise ValueError("Action")
            self.advance(key)
        elif op == "bookmark":
            self.checkpoint = (
                self.env.snapshot(),
                deepcopy(self.policies),
                self.history.copy(),
                deepcopy(self.queue),
            )
        elif op == "restore":
            if self.checkpoint is None:
                raise Conflict()
            snap, policies, history, queue = self.checkpoint
            self.queue = deepcopy(queue)
            self.env.restore(snap)
            self.policies = deepcopy(policies)
            self.history = history.copy()
        else:
            raise ValueError("Operation")
        self.revision += 1


class Service:
    def __init__(self, rig):
        self.rig = rig
        self.lock = Lock()
        self.sessions = OrderedDict()

    def request(self, data):
        with self.lock:
            start = time.perf_counter()
            op = data.get("op")
            token = data.get("token")
            if op == "new":
                session = Session(self.rig, data.get("seed", 0), data.get("lag", 0))
                if isinstance(token, str):
                    self.sessions.pop(token, None)
                token = secrets.token_hex(16)
                self.sessions[token] = session
                while len(self.sessions) > 5:
                    self.sessions.popitem(last=False)
            else:
                if type(token) is not str or token not in self.sessions:
                    raise Conflict()
                session = self.sessions[token]
                if type(data.get("revision")) is not int or data["revision"] != session.revision:
                    raise Conflict()
                self.sessions.move_to_end(token)
                session.run(op, data.get("action"))
            result = packet(session.env, op == "new")
            result.update(
                request=session.queue.last,
                lag=session.queue.lag,
                token=token,
                revision=session.revision,
                bookmark=None if not session.checkpoint else len(session.checkpoint[2]),
                last=session.history[-1]["action"] if session.history else "reset",
                elapsed_ms=round(1000 * (time.perf_counter() - start), 2),
            )
            return result


class Live(Viewer):
    root = ROOT

    def do_POST(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        if (
            self.path != "/api"
            or self.headers.get("Host") != host
            or self.headers.get("Origin") != "http://" + host
        ):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < n <= 1024:
                raise ValueError("Length")
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                raise ValueError("Payload")
            reply = self.server.service.request(data)
            body = json.dumps(reply, separators=(",", ":"), allow_nan=False).encode()
        except (ValueError, TypeError, KeyError):
            return self.send_error(400)
        except Conflict:
            return self.send_error(409)
        except RuntimeError:
            return self.send_error(422)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8769)
    args = p.parse_args()
    publish()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Live) as server:
        server.service = Service(Rig())
        print("http://127.0.0.1:%d/" % server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
