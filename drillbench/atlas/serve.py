"""Loopback-only live simulator. One serialized GPU and separate tab histories."""

import argparse
import secrets
from collections import OrderedDict
from copy import deepcopy
from http.server import ThreadingHTTPServer
from threading import Lock

import cv2 as cv

from ..interactive.serve import Conflict, Live
from ..spine.export import b64
from . import CASES, ROOT
from .env import ACTIONS, MAX_STEPS, Episode, Lab
from .policies import POLICIES, Controller
from .publish import encode, publish
from .section import section


def jpeg(img):
    ok, buf = cv.imencode(".jpg", img[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Encoding failed")
    return b64(buf, "u1")


class Session:
    def __init__(self, lab, case, lag, bias):
        if (
            case not in CASES
            or type(lag) is not int
            or lag not in (0, 1)
            or type(bias) is not int
            or bias not in (-1, 0, 1)
        ):
            raise ValueError("Invalid settings")
        self.lag = lag
        self.bias = bias
        self.env = Episode(lab, case)
        self.policies = {
            a: Controller(a, bias if a in ("planned", "fine_stop", "margin") else 0)
            for a in POLICIES
        }
        self.checkpoint = None
        self.revision = 0

    def run(self, op, key, count):
        e = self.env
        if op == "step":
            if e.k >= MAX_STEPS:
                raise Conflict()
            if (
                type(key) is not str
                or key not in ACTIONS + POLICIES
                or type(count) is not int
                or not 1 <= count <= MAX_STEPS
            ):
                raise ValueError("Invalid command")
            end = min(MAX_STEPS, e.k + count)
            while e.k < end:
                choices = {k: p.act(e) for k, p in self.policies.items()}
                row = e.step(choices.get(key, key), lag=self.lag, render=e.k + 1 == end)
                row["source"] = key
        elif op == "bookmark":
            self.checkpoint = e.snapshot(), deepcopy(self.policies), e.k
        elif op == "restore":
            if self.checkpoint is None:
                raise Conflict()
            snap, policies, _ = self.checkpoint
            e.restore(snap)
            self.policies = deepcopy(policies)
        else:
            raise ValueError("Operation")
        self.revision += 1

    def packet(self):
        e = self.env
        if e.mesh_count != len(e.stock.removed):
            e.lab.render(e)
        geo = encode(e.patch)
        for data in e.tissue.meshes():
            geo.extend(encode(data))
        return dict(
            stats=e.record(),
            scope=jpeg(e.observe()),
            section=jpeg(section(e, self.bias)),
            history=e.history,
            pose=e.arm.transforms(),
            phase=float(e.phase),
            geo=geo,
            case=e.bone.meta["case"],
            lag=self.lag,
            bias=self.bias,
            revision=self.revision,
            bookmark=self.checkpoint[2] if self.checkpoint else None,
            done=e.k == MAX_STEPS,
        )


class Service:
    def __init__(self, lab=None):
        self.lab = lab if lab is not None else Lab()
        self.lock = Lock()
        self.sessions = OrderedDict()

    def create(self, data):
        return Session(self.lab, data.get("case", "005"), data.get("lag", 0), data.get("bias", 0))

    def advance(self, session, data):
        session.run(data.get("op"), data.get("action"), data.get("count", 1))

    def request(self, data):
        with self.lock:
            token = data.get("token")
            op = data.get("op")
            if op == "new":
                session = self.create(data)
                if type(token) is str:
                    self.sessions.pop(token, None)
                token = secrets.token_hex(16)
                self.sessions[token] = session
                while len(self.sessions) > 5:
                    self.sessions.popitem(last=False)
            else:
                if type(token) is not str or token not in self.sessions:
                    raise Conflict()
                session = self.sessions[token]
                revision = data.get("revision")
                if type(revision) is not int or revision != session.revision:
                    raise Conflict()
                self.sessions.move_to_end(token)
                self.advance(session, data)
            return dict(token=token, **session.packet())


class Server(Live):
    root = ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8770)
    publish()
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Server) as server:
        server.service = Service()
        print("http://127.0.0.1:%d/" % server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
