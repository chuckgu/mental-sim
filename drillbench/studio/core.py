"""One physical state per cursor. Durable projects are replayable action edits."""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json

from ..atlas import ASSETS
from ..atlas.env import ACTIONS, MAX_STEPS, Episode, Lab
from ..atlas.policies import Controller
from ..navigation import ASSETS as EXTRA, CASES, DEVELOPMENT
from ..navigation.fixtures import bone
from . import coupled, rig as fixture
from .fixtures import PINS
from .cases import describe, folder, is_local, local_bone

FORMAT = "drillbench.project/1"
ENGINE = "atlas-l4/1"
TASK = "l4-bone/1"
PROGRAMS = {
    **coupled.PROGRAMS,
    **fixture.PROGRAMS,
    "recorded": "외부 명령열",
    "exchange": "절삭 · 열 탐침 · 세척",
    "fine_stop": "감속 절삭",
    "margin": "여유를 둔 절삭",
    "sham": "절삭 · 탐침 대기 · 세척",
}
MAX_PATHS = 12


def check(ok):
    if not ok:
        raise ValueError("Invalid or incompatible project")


def integer(x, low, high):
    return type(x) is int and low <= x <= high


@lru_cache(maxsize=len(CASES))
def asset_id(code):
    check(code in CASES)
    folder = ASSETS if code in DEVELOPMENT else EXTRA
    digest = sha256()
    pins = json.loads(PINS.read_text())
    for suffix in (".npz", "_outer.npz"):
        name = code + suffix
        try:
            raw = (folder / name).read_bytes()
        except FileNotFoundError as exc:
            raise ValueError(f"CT {code} is missing. Run ./studio prepare.") from exc
        if sha256(raw).hexdigest() != pins[name]:
            raise ValueError(
                f"CT {code} does not match the benchmark. Run ./studio prepare."
            )
        digest.update(raw)
    return digest.hexdigest()


def tape_tuple(value):
    check(isinstance(value, (list, tuple)) and len(value) == MAX_STEPS)
    check(all(type(c) is str and c in ACTIONS for c in value))
    return tuple(value)


def identity(policy):
    if policy in fixture.PROGRAMS or policy == "recorded":
        return fixture.ENGINE, fixture.TASK
    if policy in coupled.PROGRAMS:
        return coupled.ENGINE, coupled.TASK
    return ENGINE, TASK


def episode(lab, code, policy, rig=None):
    if rig is not None:
        return fixture.RigWorld(lab, code, rig)
    cls = coupled.Coupled if policy in coupled.PROGRAMS else Episode
    return cls(lab, code, render=False)


def score(rows):
    """Same L4 benchmark as atlas.bench. No credit for stopping before the target."""
    end = rows[-1]
    check(end["step"] == MAX_STEPS)
    result = {
        "complete": end["coverage"] >= 95
        and end["spill"] == 0
        and end["peak_protected"] == 0,
        **{
            k: end[k]
            for k in (
                "coverage",
                "cut",
                "spill",
                "peak_n",
                "peak_protected",
                "leak",
                "peak_heat",
                "swaps",
                "blocked",
            )
        },
        "peak_nerve": max(r["nerve"] for r in rows),
    }

    if "first_touch" in end:
        result.update(
            probe_contact=end["first_touch"] is not None,
            first_touch=end["first_touch"],
            peak_drill_load=end["peak_drill_load"],
            peak_probe_load=end["peak_probe_load"],
            peak_ligament=max(r["ligament"] for r in rows),
            max_force_step=end["max_force_step"],
        )
    if "alarm" in end:
        result.update(
            parked=end["z"] >= 38.5 and end["rotor"] <= 0.05,
            alarm=end["alarm"],
            first_spill=end["first_spill"],
            first_block=end["first_block"],
            max_error=end["max_error"],
            peak_effort=end["peak_effort"],
            limit_ticks=end["limit_ticks"],
            joint_margin=end["joint_margin"],
            drill_contact=end["peak_drill_load"] > 1.0e-6,
            deepest_clearance=min(r["clearance"] for r in rows if r["tool"] == "drill"),
            peak_nerve_heat=end["nerve_heat"],
            heating_s=end["heating_s"],
            max_balance=max(
                max(
                    abs(r["cut"] - r["dust"] - r["dust_out"]),
                    abs(r["issued"] - r["active"] - r["drained"]),
                )
                for r in rows
            ),
        )
    return result


def evidence(rows):
    return sha256(
        json.dumps(
            rows, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


class Runtime:
    """Serialize access to one runtime. A cache miss always replays from reset."""

    def __init__(self, workspace=None):
        self.workspace = workspace
        self.lab = Lab(loader=self.load_case)
        self._run = lru_cache(maxsize=32)(self._calculate)
        self._digests = lru_cache(maxsize=32)(self._proof)
        self._known = {}
        self._cursor = None

    def load_case(self, code):
        return bone(code) if code in CASES else local_bone(self.workspace, code)

    def asset(self, code):
        if code in CASES:
            return asset_id(code)
        root = folder(self.workspace, code)
        try:
            stamps = tuple(
                (root / name).stat().st_ctime_ns
                for name in (code + ".npz", code + "_outer.npz", "fixture.json")
            )
        except FileNotFoundError as exc:
            raise ValueError("Local CT unavailable in this workspace") from exc
        if code not in self._known or stamps != self._known[code][0]:
            value = describe(self.workspace, code)["asset"]
            if code in self._known:
                check(self._known[code][1] == value)
            self._known[code] = (stamps, value)
        return self._known[code][1]

    def _proof(self, *key):
        return tuple(evidence(rows) for rows in self._run(*key))

    def _calculate(self, code, policy, lag, edits, rig, tape):
        world = episode(self.lab, code, policy, rig)
        rows = [dict(request="reset", **world.record())]
        if edits:
            # Keep the original requests after the override, including rejected requests.
            parent, start, count, action = edits[-1]
            base = self._run(code, policy, lag, edits[:-1], rig, tape)[parent]
            requests = [row["request"] for row in base[1:]]
            requests[start : start + count] = [action] * count
            for request in requests:
                rows.append(world.step(request, lag=lag, render=False))
        elif rig is not None:
            for request in (
                tape if tape is not None else fixture.drive(world, policy, lag)
            ):
                rows.append(world.step(request, lag=lag, render=False))
        elif policy in coupled.PROGRAMS:
            for request in coupled.requests(world, policy):
                rows.append(world.step(request, lag=lag, render=False))
        else:
            policy_driver = Controller(policy)
            for _ in range(MAX_STEPS):
                rows.append(world.step(policy_driver.act(world), lag=lag, render=False))
        prev = self._run(code, policy, lag, edits[:-1], rig, tape) if edits else ()
        return prev + (tuple(rows),)

    def record(self, case, lag, rig, actions):
        return self.open(case, "recorded", lag, rig=rig, tape=actions)

    def open(self, case="005", policy="exchange", lag=0, *, rig=None, tape=None):
        check(
            isinstance(policy, str)
            and policy in PROGRAMS
            and (
                case in CASES
                or (
                    is_local(case)
                    and (policy in fixture.PROGRAMS or policy == "recorded")
                )
            )
            and integer(lag, 0, 1)
        )
        asset = self.asset(case)
        if policy == "recorded":
            tape = tape_tuple(tape)
        else:
            check(tape is None)
        if policy in fixture.PROGRAMS or policy == "recorded":
            if rig is None:
                rig = fixture.Rig()
            elif type(rig) is not fixture.Rig:
                rig = fixture.Rig.from_json(rig)
        else:
            check(rig is None)
        rows = self._run(case, policy, lag, (), rig, tape)[0]
        engine, task = identity(policy)
        project = dict(
            format=fixture.FORMAT if rig else FORMAT,
            engine=engine,
            task=task,
            case=case,
            asset=asset,
            policy=policy,
            lag=lag,
            paths=[dict(digest=evidence(rows))],
        )

        if tape is not None:
            project["tape"] = list(tape)
        if rig is not None:
            project["rig"] = rig.data()
            project["setup"] = self._setup(project, rig)
        return project

    @staticmethod
    def _setup(p, rig):
        fields = [p["engine"], p["task"], p["asset"], p["policy"], p["lag"], rig.data()]
        if p["policy"] == "recorded":
            fields.append(p["tape"])
        return evidence(fields)

    @staticmethod
    def _parse(p, *, metadata=False):
        check(isinstance(p, dict) and isinstance(p.get("policy"), str))
        recorded = p["policy"] == "recorded"
        is_rig = p["policy"] in fixture.PROGRAMS or recorded
        keys = {"format", "engine", "task", "case", "asset", "policy", "lag", "paths"}
        if is_rig:
            keys.update(("rig", "setup"))
        if recorded:
            keys.add("tape")
        check(p.keys() == keys)
        tape = tape_tuple(p["tape"]) if recorded else None
        rig = fixture.Rig.from_json(p["rig"]) if is_rig else None
        if is_rig:
            check(p["setup"] == Runtime._setup(p, rig))
        check(
            isinstance(p["policy"], str)
            and p["format"] == (fixture.FORMAT if is_rig else FORMAT)
            and (p["engine"], p["task"]) == identity(p["policy"])
        )
        check(
            type(p["asset"]) is str
            and len(p["asset"]) == 64
            and all(c in "0123456789abcdef" for c in p["asset"])
        )
        if is_local(p["case"]):
            check(is_rig)
        else:
            check(
                p["case"] in CASES and (metadata or asset_id(p["case"]) == p["asset"])
            )
        check(
            isinstance(p["policy"], str)
            and p["policy"] in PROGRAMS
            and integer(p["lag"], 0, 1)
        )
        paths = p["paths"]
        check(isinstance(paths, list) and 1 <= len(paths) <= MAX_PATHS)
        check(isinstance(paths[0], dict) and paths[0].keys() == {"digest"})
        edits = []
        for i, edit in enumerate(paths[1:], 1):
            check(
                isinstance(edit, dict)
                and edit.keys() == {"parent", "start", "count", "action", "digest"}
            )
            parent, start, count, action = (
                edit[k] for k in ("parent", "start", "count", "action")
            )
            check(integer(parent, 0, i - 1) and integer(start, 0, MAX_STEPS - 1))
            check(integer(count, 1, MAX_STEPS - start) and action in ACTIONS)
            edits.append((parent, start, count, action))
        return p["case"], p["policy"], p["lag"], tuple(edits), rig, tape

    def validate(self, project):
        key = self._parse(project)
        check(self.asset(project["case"]) == project["asset"])
        paths = self._run(*key)
        for digest, meta in zip(self._digests(*key), project["paths"], strict=True):
            check(digest == meta["digest"])
        # Each row holds only scalar readings. External callers may annotate
        # their copy without modifying cached benchmark evidence.
        return tuple(tuple(row.copy() for row in rows) for rows in paths)

    def rerun(self, project):
        """Use the declared inputs as a recipe for a fresh experiment.

        The source trace is untrusted. Only an explicit rerun may replace digests
        in a new copy. Ordinary project and benchmark validation stays exact.
        """
        key = self._parse(project)
        check(self.asset(project["case"]) == project["asset"])
        for path in project["paths"]:
            digest = path["digest"]
            check(
                type(digest) is str
                and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest)
            )
        result = deepcopy(project)
        for path, digest in zip(result["paths"], self._digests(*key), strict=True):
            path["digest"] = digest
        self.validate(result)
        return result

    def fork(self, project, parent, start, count, action):
        self.validate(project)
        edit = dict(parent=parent, start=start, count=count, action=action, digest=None)
        result = {
            **project,
            "paths": [path.copy() for path in project["paths"]] + [edit],
        }
        if "rig" in result:
            result["rig"] = result["rig"].copy()
        if "tape" in result:
            result["tape"] = result["tape"].copy()
        edit["digest"] = evidence(self._run(*self._parse(result))[-1])
        return result

    def control(self, project):
        """Pair the original with a matched no-cut or no-heat request interval."""
        rows = self.trace(project, 0)
        policy = project["policy"]
        if policy == "rig_heat":
            target = "heat"
        elif policy in ("contact", "rig_access", "rig_partial"):
            target = "drill"
        else:
            raise ValueError("No matched control for this policy")
        steps = [i for i, row in enumerate(rows[1:]) if row["request"] == target]
        if not steps:
            raise ValueError("The requested action is outside the trial horizon")
        check(steps[-1] - steps[0] + 1 == len(steps))
        edit = dict(parent=0, start=steps[0], count=len(steps), action="hold")
        for i, node in enumerate(project["paths"]):
            if edit.items() <= node.items():
                return project, i
        return self.fork(project, **edit), len(project["paths"])

    def trace(self, project, index):
        paths = self.validate(project)
        check(integer(index, 0, len(paths) - 1))
        return paths[index]

    def seek(self, project, index, tick):
        """Reuse the cursor only if all requests, including the latency queue, match."""
        check(integer(tick, 0, MAX_STEPS))
        rows = self.trace(project, index)
        code, lag = project["case"], project["lag"]
        rig = fixture.Rig.from_json(project["rig"]) if "rig" in project else None
        cursor_id = code, lag, project["engine"], rig
        todo = tuple(r["request"] for r in rows[1 : tick + 1])
        if self._cursor is not None:
            key, prefix, world = self._cursor
        if self._cursor is None or key != cursor_id or prefix != todo[: len(prefix)]:
            world = episode(self.lab, code, project["policy"], rig)
        self._cursor = None
        for action in todo[world.k :]:
            world.step(action, lag=lag, render=False)
        # Optical readings only exist after rendering. They never feed the score.
        state = world.record()
        for field, value in state.items():
            if field not in ("tip_px", "transmission") and value != rows[tick][field]:
                raise RuntimeError("Physics replay diverged")
        self._cursor = (cursor_id, todo, world)
        return world
