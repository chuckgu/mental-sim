"""DrillBench Studio. Loopback only, one serialized physics/render context."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import signal
import sqlite3
from threading import BoundedSemaphore, Lock
from urllib.parse import urlsplit

import mujoco
import numpy as np

from ..atlas import BASE
from ..atlas.env import ACTIONS, MAX_STEPS
from ..atlas.publish import encode, export_case
from ..atlas.section import section
from ..atlas.serve import jpeg
from ..navigation import CASES, DEVELOPMENT
from .cases import case_ids, describe, is_local
from ..spine.arm import TCP
from ..spine.export import arm_meshes
from . import VERSION, coupled, rig
from .bench import report
from .competition import PROTOCOLS, protocol, baseline_spec, entry_spec
from .references import references, rankings
from .catalog import Catalog, Conflict, Missing, clean_document
from .core import MAX_PATHS, PROGRAMS, Runtime, asset_id, check, integer, score
from .jobs import Worker, groups
from .observations import sensor
from .section import fields, targets, attenuation
from .checks import Checks
from .evaluation import Evaluation
from .home_scores import overview
from .fixtures import ready_cases

CACHE = BASE / ".build/studio/meshes"
WEB = BASE / "web/studio"
HOME = WEB / "home"
FACE = WEB / "face"
APP = WEB / "research"
STATIC = {
    "/": (HOME / "index.html", "text/html"),
    "/home.css": (HOME / "home.css", "text/css"),
    "/home.js": (HOME / "home.js", "text/javascript"),
    "/body.js": (HOME / "body.js", "text/javascript"),
    "/body.bin": (BASE / "assets/body/body.bin", "application/octet-stream"),
    "/face": (FACE / "index.html", "text/html"),
    "/face.css": (FACE / "face.css", "text/css"),
    "/face.js": (FACE / "face.js", "text/javascript"),
    "/view3d.js": (FACE / "view.js", "text/javascript"),
    "/face.bin": (BASE / "assets/face/face.bin", "application/octet-stream"),
    "/spine": (APP / "index.html", "text/html"),
    "/classic": (WEB / "index.html", "text/html"),
    "/style.css": (WEB / "style.css", "text/css"),
    "/studio.js": (WEB / "studio.js", "text/javascript"),
    "/scene.js": (WEB / "scene.js", "text/javascript"),
    "/three.min.js": (BASE / "web/v3/three.min.js", "text/javascript"),
    "/THREE-LICENSE": (BASE / "web/v3/THREE-LICENSE", "text/plain"),
    "/UR5e-LICENSE": (BASE / "assets/v3/ur5e/LICENSE", "text/plain"),
    "/research.css": (APP / "research.css", "text/css"),
    "/LUCIDE-LICENSE": (APP / "LUCIDE-LICENSE", "text/plain"),
    "/pretendard.woff2": (APP / "fonts/PretendardVariable.woff2", "font/woff2"),
    "/PRETENDARD-LICENSE": (APP / "fonts/PRETENDARD-LICENSE", "text/plain"),
    "/mark.svg": (APP / "mark.svg", "image/svg+xml"),
    "/evaluation": (APP / "evaluation.html", "text/html"),
    "/evaluation.css": (APP / "evaluation.css", "text/css"),
    "/frame.css": (APP / "frame.css", "text/css"),
    "/check": (APP / "check.html", "text/html"),
    "/check.css": (APP / "check.css", "text/css"),
    **{
        "/" + n + ".js": (APP / (n + ".js"), "text/javascript")
        for n in (
            "theme",
            "app",
            "appearance",
            "view",
            "milling",
            "planes",
            "struts",
            "plume",
            "lamps",
            "locales",
            "ui",
            "icons",
            "workspace",
            "studies",
            "charts",
            "setup",
            "review",
            "retraction",
            "contact",
            "export",
            "board",
            "evaluation",
            "lamina",
            "ligament",
            "sac",
            "cheek",
            "skin",
            "micro",
            "check",
            "frame",
        )
    },
}
LOG = logging.getLogger("studio")
MAX_REQUEST = 65536


def pack(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def unique_keys(items):
    out = dict(items)
    check(len(out) == len(items))
    return out


def invalid_number(value):
    raise ValueError("Non-finite number")


class Rejected(Exception):
    pass


def focus_step(project, rows):
    if project["engine"] not in (coupled.ENGINE, rig.ENGINE):
        return None
    if project["policy"] == "rig_guard" and rows[-1]["alarm"] is not None:
        return rows[-1]["alarm"]
    if project["policy"] == "rig_heat":
        return max((r["step"] for r in rows if r["command"] == "heat"), default=0)
    return max(
        (r["step"] for r in rows if r["tool"] == "probe" and r["command"] == "lower"),
        default=max(
            (r["step"] for r in rows if r["command"] in ("fine", "drill")), default=0
        ),
    )


class Service:
    def __init__(self, workspace=None, evaluation=None):
        self.available = ready_cases()
        self.tracks = tuple(
            k for k, codes in PROTOCOLS.items() if set(codes).issubset(self.available)
        )
        self.lease = None
        self.workspace = Path(workspace or BASE / "runs/studio/workspace")
        self.workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lease = (self.workspace / ".owner").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lease.close()
            raise RuntimeError(
                "Workspace already in use. Stop your previous server or pass "
                "both a different --workspace and a free --port."
            ) from exc
        self.store = Catalog(self.workspace / "studio.sqlite")
        unavailable = []
        for job in self.store.studies():
            if job["state"] == "queued":
                try:
                    self.check_inputs(job["spec"])
                except Rejected:
                    unavailable.append(job["id"])
        self.store.recover(unavailable=unavailable)
        self.worker = Worker(self.store)
        self.jobs_lock = Lock()
        self.engine = Runtime(self.workspace)
        self.lock = Lock()
        self.assets_lock = Lock()
        self.frames = OrderedDict()
        self.previews = {}
        self.milling = None
        self.milling_lock = Lock()
        self.evaluation = Evaluation(evaluation)
        self.checks = Checks()
        self.scene = (
            b"const world="
            + pack(
                dict(
                    version=VERSION,
                    arm=arm_meshes(self.engine.lab.robot),
                    tcp=TCP * 1000,
                    cases=self.available,
                    tracks=self.tracks,
                    totalCases=len(CASES),
                    localCases=case_ids(self.workspace),
                    development=[c for c in DEVELOPMENT if c in self.available],
                    programs=PROGRAMS,
                    layered=list(coupled.PROGRAMS),
                    rigPrograms=list(rig.PROGRAMS),
                    defaults=rig.Rig().data(),
                    bounds=rig.LIMITS,
                    actions=ACTIONS,
                    steps=MAX_STEPS,
                    maxPaths=MAX_PATHS,
                )
            )
            + b";"
        )
        if any(r["state"] == "queued" for r in self.store.studies()):
            self.worker.start()

    def close(self):
        if self.lease and not self.lease.closed:
            self.worker.close()
            if self.milling is not None:
                self.milling.close()
            self.lease.close()

    def anatomy(self, code):
        if code in CASES and code not in self.available:
            raise ValueError("Public CT unavailable")
        with self.assets_lock:
            base = self.workspace / "meshes" if is_local(code) else CACHE
            folder = base / self.engine.asset(code)
            path = folder / (code + ".json")
            if not path.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                export_case(code, loader=self.engine.load_case, folder=folder)
            return path.read_bytes()

    def status(self):
        scope = self.engine.lab.scope
        return dict(
            version=VERSION,
            python=platform.python_version(),
            os=platform.system(),
            arch=platform.machine(),
            mujoco=mujoco.__version__,
            numpy=np.__version__,
            device=str(scope.device) if scope else None,
            worker=self.worker.alive,
            free=shutil.disk_usage(self.workspace).free,
            cache=len(self.frames),
            engine=rig.ENGINE,
            ct=len(self.available),
            total_ct=len(CASES),
            tracks=self.tracks,
            local_ct=len(case_ids(self.workspace)),
            simulation_hz=500,
            cases={code: asset_id(code) for code in self.available},
        )

    def check_inputs(self, payload):
        check(isinstance(payload, dict))
        key = payload.get("protocol")
        if isinstance(key, str) and key in PROTOCOLS and key not in self.tracks:
            raise Rejected("unprepared")
        codes = payload.get("cases", [])
        check(isinstance(codes, (list, tuple)))
        for code in [payload.get("case"), *codes]:
            if code in CASES and code not in self.available:
                raise Rejected("unprepared")

    def request(self, d):
        check(isinstance(d, dict) and type(d.get("op")) is str)
        op = d["op"]
        s = self.store
        for payload in (
            d,
            d.get("project", {}),
            d.get("spec", {}),
            d.get("submission", {}),
        ):
            self.check_inputs(payload)
        if isinstance(d.get("document"), dict):
            self.check_inputs(d["document"].get("project", {}))
        if op == "resume":
            self.check_inputs(s.study(d["id"])["spec"])
        if op == "status":
            return self.status()
        if op == "cases":
            return {"local": list(case_ids(self.workspace))}
        if op == "caseInfo":
            info = describe(self.workspace, d["case"])
            return {
                k: info[k]
                for k in (
                    "case",
                    "spacing_mm",
                    "sampled_thickness_mm",
                    "clipped",
                    "goal_cells",
                )
            }
        if op == "projects":
            return dict(items=s.projects(d.get("archived", False)))
        if op == "history":
            return dict(items=s.history(d["id"]))
        if op == "project":
            return s.project(d["id"], d.get("revision"))
        if op == "archive":
            return s.archive(d["id"], d["revision"], d["archived"])
        if op == "studies":
            with self.jobs_lock:
                if self.worker.proc and not self.worker.alive:
                    s.recover()
            return dict(items=s.studies())
        if op == "leaders":
            key = d["protocol"]
            p = protocol(key)
            items = rankings(s, key)
            return dict(items=items, protocol=p)
        if op == "study":
            if isinstance(d["id"], str) and d["id"].startswith("ref-"):
                item = next(
                    (
                        r
                        for name in self.tracks
                        for r in references(name)
                        if r["id"] == d["id"]
                    ),
                    None,
                )
                if not item:
                    raise Missing()
            else:
                item = s.study(d["id"])
            return dict(item, groups=groups(item), version=VERSION)
        if op == "challenge":
            spec = (
                entry_spec(d["submission"])
                if "submission" in d
                else baseline_spec(d["protocol"], d["policy"])
            )
            d = dict(title=spec["agent"], spec=spec)
            op = "submit"
        if op in ("submit", "resume", "cancel"):
            with self.jobs_lock:
                if self.worker.proc and not self.worker.alive:
                    s.recover()
                item = (
                    s.submit(d["title"], d["spec"])
                    if op == "submit"
                    else s.transition(d["id"], op)
                )
                if op != "cancel":
                    self.worker.start()
                return item
        if op == "benches":
            return overview(self.evaluation.published)
        if op == "evaluation-sets":
            return dict(sets=self.evaluation.sets())
        if op == "evaluation":
            return self.evaluation.board(d.get("set"))
        if op == "evaluation-episode":
            return self.evaluation.episode(d["case"], d["policy"])
        if op == "check-round":
            return self.checks.round(d["seed"])
        if op == "check-answer":
            return self.checks.answer(d["id"])
        if op == "mill-progress":
            from .mill_replay import Trials

            # This read never queues behind the long simulated trajectory.
            return (self.milling or Trials()).request(d)
        if op in ("mill", "mill-frame", "mill-data"):
            from .playback import Playback

            # The synthetic lab has its own world. A cold solve must not
            # serialize interactive project operations behind it.
            with self.milling_lock:
                if self.milling is None:
                    self.milling = Playback()
                return self.milling.request(d)
        with self.lock:
            e = self.engine
            if op == "bundle":
                from .exchange import bundle

                return bundle(e, d["document"])
            if op == "intervene":
                from .intervention import evaluate

                result = evaluate(
                    e, d["document"], rule=d.get("rule", "clearance"), at=d.get("at")
                )
                return dict(
                    document=result["document"],
                    report=result["report"],
                    clearance={
                        k: result[k]["clearance_mm"].tolist()
                        for k in ("original", "alternative")
                    },
                )
            if op == "contact":
                from .contact import compare

                pair = compare(e, d["document"], d["density"])
                a, b, c = pair["reference"], pair["alternative"], pair["reaction"]

                def magnitude(v):
                    return np.linalg.norm(v, axis=1).tolist()

                return dict(
                    report=pair["report"],
                    series=dict(
                        time_s=a["time_s"].tolist(),
                        contact_n=magnitude(c["contact_n"]),
                        moment_nm=magnitude(c["contact_moment_nm"]),
                        tip_delta_mm=magnitude(a["tip_mm"] - b["tip_mm"]),
                        a_force_n=magnitude(a["force_n"]),
                        b_force_n=magnitude(b["force_n"]),
                        a_guard=a["guard_overlap"].tolist(),
                        b_guard=b["guard_overlap"].tolist(),
                    ),
                )
            if op == "instant":
                from .instant import instant

                frame = instant(e, d["document"], d["sample"])
                return {key: frame[key] for key in ("meta", "rgb", "section")}
            if op == "mechanics":
                from .instrument import sample_project

                audit = sample_project(e, d["document"])
                raw = audit["signals"]
                series = {
                    key: np.linalg.norm(raw[key], axis=1).tolist()
                    for key in ("force_n", "tissue_n", "bone_n")
                }
                for key in (
                    "time_s",
                    "clearance_mm",
                    "ligament_n",
                    "protected_n",
                    "tracking_mm",
                    "cut_mm3",
                    "overrun_mm3",
                    "guard_overlap",
                ):
                    series[key] = raw[key].tolist()
                eligible = (
                    bool(audit["overlaps"])
                    and not np.any(raw["tool"] == "blade")
                    and all(item["source"] == "stock" for item in audit["overlaps"])
                )
                return dict(summary=audit["summary"], series=series, contact=eligible)
            if op == "preview":
                code = d["case"]
                e.asset(code)
                if code not in self.previews:
                    w = rig.RigWorld(e.lab, code, rig.Rig())
                    w.geo.compose(w, w.smooth)
                    geo = encode(w.patch)
                    for item in w.tissue.meshes():
                        geo.extend(encode(item))
                    self.previews[code] = dict(
                        geo=geo,
                        goal=targets(w.bone, w.stock.field),
                        layer_center=w.bone.bottom + float(w.tissue.p.fit[0]),
                        limit=w.bone.limit,
                        case=code,
                        pose=w.arm.transforms(),
                    )
                return self.previews[code]
            if op == "inspect":
                e.asset(d["case"])
                result = rig.inspect_rig(e.lab, d["case"], rig.Rig.from_json(d["rig"]))
                result["ct"] = attenuation(e.lab.get(d["case"]).b, result["start"][1])
                return result
            if op == "save":
                doc = clean_document(d["document"])
                e.validate(doc["project"])
                return s.save(
                    d["title"], d.get("notes", ""), doc, d.get("id"), d.get("revision")
                )
            return self._simulation(d)

    def _simulation(self, d):
        op = d["op"]
        e = self.engine
        tick = d["tick"]
        check(integer(tick, 0, MAX_STEPS))
        if op == "report":
            return report(e, d["project"], d["index"], d["compare"], tick)
        if op == "record":
            d = {**d, "policy": "recorded"}
            op = "open"
        if op == "open":
            cfg = d.get("rig")
            if d["policy"] in rig.PROGRAMS or d["policy"] == "recorded":
                e.asset(d["case"])
                cfg = rig.Rig.from_json(cfg) if "rig" in d else rig.Rig()
                proof = rig.inspect_rig(e.lab, d["case"], cfg)
                if proof["status"] != "ok":
                    raise Rejected(proof["reason"])
            project = e.open(
                d["case"], d["policy"], d["lag"], rig=cfg, tape=d.get("tape")
            )
            index, compare = 0, 0
        else:
            project, index, compare = d["project"], d["index"], d["compare"]
            if op == "control":
                project, compare = e.control(project)
                index = 0
            elif op == "fork":
                project = e.fork(project, index, tick, d["count"], d["action"])
                compare, index = index, len(project["paths"]) - 1
                tick += d["count"]
            else:
                check(op in ("seek", "frame", "sensor"))
        paths = e.validate(project)
        check(integer(compare, 0, len(paths) - 1) and integer(index, 0, len(paths) - 1))
        if op == "sensor":
            return sensor(e.seek(project, index, tick))
        focus = focus_step(project, paths[0])
        if focus is not None and op == "open" and d.get("focus") is True:
            tick = focus
        key = (
            project["asset"],
            project["engine"],
            project.get("setup"),
            project["paths"][index]["digest"],
            tick,
        )
        if key not in self.frames:
            state = e.seek(project, index, tick)
            img = state.observe()
            geo = encode(state.patch)
            for data in state.tissue.meshes():
                geo.extend(encode(data))
            self.frames[key] = dict(
                tick=tick,
                case=project["case"],
                stats=state.record(),
                pose=state.arm.transforms(),
                geo=geo,
                scope=jpeg(img),
                section=jpeg(section(state)),
                fields=fields(state),
                limit=state.bone.limit,
                layer_center=state.bone.bottom + float(state.tissue.p.fit[0])
                if focus is not None
                else None,
                fixture_to_ras=state.bone.meta["fixture_to_ras"],
            )
            if len(self.frames) > 220:
                self.frames.popitem(last=False)
        else:
            self.frames.move_to_end(key)
        data = dict(self.frames[key], index=index, compare=compare, focus=focus)
        if op == "frame":
            return data
        return dict(
            data,
            project=project,
            trace=paths[index],
            other=paths[compare] if compare != index else None,
            scores=[score(rows) for rows in paths],
        )


class StudioHTTP(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 32

    def __init__(self, *args, **kwargs):
        self.slots = BoundedSemaphore(16)
        super().__init__(*args, **kwargs)

    def process_request(self, request, address):
        if not self.slots.acquire(timeout=0.25):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class Server(BaseHTTPRequestHandler):
    server_version = "DrillBench"
    sys_version = ""
    timeout = 15

    def log_message(self, fmt, *args):
        # No URLs, document titles, request bodies or project metadata in logs.
        if (
            len(args) >= 2
            and type(args[1]) is str
            and args[1].isdigit()
            and int(args[1]) >= 500
        ):
            LOG.warning("HTTP %s", args[1])

    def send(self, mime, body, code=200):
        self.send_response(code)
        if mime == "application/zip":
            self.send_header("Content-Type", mime)
            self.send_header(
                "Content-Disposition", 'attachment; filename="drillbench-frame.zip"'
            )
        else:
            plain = mime in ("image/jpeg", "application/octet-stream")
            text = "" if plain else "; charset=utf-8"
            self.send_header("Content-Type", mime + text)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'",
        )
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def fail(self, code, error):
        return self.send("application/json", pack(dict(error=error)), code)

    @property
    def host(self):
        return "127.0.0.1:" + str(self.server.server_port)

    def local(self):
        return self.headers.get_all("Host") == [self.host] and self.headers.get(
            "Sec-Fetch-Site"
        ) not in ("cross-site", "same-site")

    def picture(self, path):
        """/evaluation/<case>/<policy>/<decision>.jpg, or .lit.jpg, or only film"""
        _, _, case, policy, name = path.split("/")
        served = self.server.service.evaluation
        if name == "film":
            return "application/octet-stream", served.film(case, policy)
        k, _, kind = name.partition(".")
        check(k.isdecimal() and kind in ("jpg", "lit.jpg"))
        return "image/jpeg", served.frame(case, policy, int(k), kind == "lit.jpg")

    def do_GET(self):
        if not self.local():
            return self.fail(403, "origin")
        if not self.path.startswith("/") or self.requestline.split()[1].startswith(
            "//"
        ):
            return self.fail(404, "missing")
        try:
            path, query = urlsplit(self.path)[2:4]
            if path == "/" and query.startswith(("page=", "lab=", "preset=")):
                path = "/spine"  # where these addresses led before the first page
            if path == "/spine" and query.startswith("lab=contact"):
                path = "/classic"
            if path in STATIC:
                file, mime = STATIC[path]
                return self.send(mime, file.read_bytes())
            if path == "/world.js":
                return self.send("text/javascript", self.server.service.scene)
            if path.startswith("/evaluation/"):
                return self.send(*self.picture(path))
            if path.startswith("/check/"):
                picture = self.server.service.checks.picture(path[7:])
                return self.send("image/jpeg", picture)
            if path == "/status.json":
                return self.send("application/json", pack(self.server.service.status()))
            if path.endswith(".json") and (path[1:-5] in CASES or is_local(path[1:-5])):
                return self.send(
                    "application/json", self.server.service.anatomy(path[1:-5])
                )
        except (FileNotFoundError, ValueError, Missing):
            pass
        return self.fail(404, "missing")

    do_HEAD = do_GET

    def do_POST(self):
        if (
            self.path != "/api"
            or not self.local()
            or self.headers.get_all("Origin") != ["http://" + self.host]
        ):
            return self.fail(403, "origin")
        try:
            check(
                "Transfer-Encoding" not in self.headers
                and len(self.headers.get_all("Content-Length", [])) == 1
            )
            size = int(self.headers["Content-Length"])
            if size > MAX_REQUEST:
                return self.fail(413, "size")
            check(size > 0 and self.headers.get_content_type() == "application/json")
            raw = self.rfile.read(size)
            check(len(raw) == size)
            data = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=unique_keys,
                parse_constant=invalid_number,
            )
            result = self.server.service.request(data)
            if isinstance(result, bytes):
                return self.send("application/zip", result)
            body = pack(result)
        except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
            return self.fail(400, "invalid")
        except Rejected as exc:
            return self.fail(422, str(exc))
        except RuntimeError:
            return self.fail(422, "integration")
        except Missing:
            return self.fail(404, "missing")
        except Conflict:
            return self.fail(409, "conflict")
        except (sqlite3.Error, OSError):
            return self.fail(503, "storage")
        except Exception:
            LOG.exception("Request failed")
            return self.fail(500, "unexpected")
        self.send("application/json", body)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument(
        "--workspace", type=Path, default=os.environ.get("DRILLBENCH_WORKSPACE")
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=os.environ.get("DRILLBENCH_EVALUATION"),
        help="folder with the records of laminotomy_study",
    )
    args = parser.parse_args(argv)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    service = None
    try:
        with StudioHTTP(("127.0.0.1", args.port), Server) as server:
            server.service = service = Service(args.workspace, args.evaluation)
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if service:
            service.close()


if __name__ == "__main__":
    main()
