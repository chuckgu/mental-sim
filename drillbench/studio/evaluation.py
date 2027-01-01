"""Finished episodes for the evaluation page. Read only.

The published table holds one line per episode. Records and endoscope pictures
stay on the computer that computed them. A few come with the repository, so that
a computer without a GPU has something to replay. A request can only name an
episode of a table. Most of this is about l4-laminotomy. What the other tasks show
instead is in `flavectomy_board.py` and `face/cheek_board.py`.
"""

from bisect import bisect_left
from functools import lru_cache
import json
from pathlib import Path
import re
from zipfile import ZipFile

from ..atlas import BASE
from ..face import cheek_board as cheek
from . import flavectomy_board as ligament
from .catalog import Missing
from .directives import LIFT_MM
from .laminotomies import DIRECTIVES, TASKS
from .laminotomy import TASK

FOLDERS = tuple(BASE / "runs" / x for x in ("laminotomy", "flavectomy", "cheek"))
SHIPPED = BASE / "benchmarks/replay"  # from laminotomy_sample.py
# Sets of cases in the order of the page, with the published table if there is one.
SETS = {
    "evaluation-4": BASE / "benchmarks/laminotomy-4.json",
    "evaluation-3": BASE / "benchmarks/laminotomy-3.json",
    "evaluation-2": BASE / "benchmarks/laminotomy-2.json",
    "evaluation": BASE / "benchmarks/laminotomy.json",
    # Rounds on patients that a key drew, once they are open, see laminotomy_exam.py.
    "exam-4": BASE / "benchmarks/round-1.json",
    "exam-3": None,
    "exam-2": None,
    "exam": None,
    "practice-4": None,
    "practice-3": None,
    "practice-2": None,
    "practice": None,
    "flavectomy-2": BASE / "benchmarks/flavectomy-2.json",
    "flavectomy": BASE / "benchmarks/flavectomy.json",
    "flavectomy-exam-2": None,
    "flavectomy-exam-1": None,
    "flavectomy-2-practice": None,
    "flavectomy-practice": None,
    "cheek-vessels": BASE / "benchmarks/cheek-vessels.json",
    "cheek-vessels-exam": None,
    "cheek-vessels-practice": None,
}
# Tasks that keep a film of what was computed, and what this page shows of them.
FILMED = {"l4-flavectomy": ligament, "cheek-vessels": cheek}
# Operations of sealed rounds that the sealed code judged wrongly. See EXAM.md.
CORRECTED = BASE / "benchmarks/corrected-verdicts.json"
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")
RADIUS_MM = 1.65


def moments(rows, below, task=TASK):
    """When each instruction began to apply and when it was broken, if it was."""
    check = TASKS[task].check
    final = check(rows, below)

    def first(name, key):
        # Both answers only ever turn from no to yes for the rules used here.
        def answer(n):
            return check(rows[:n], below)[name][key]

        n = 1 + bisect_left(range(1, len(rows) + 1), True, key=answer)
        return rows[min(n, len(rows)) - 1]["time_s"]

    def next_cut():
        """The first bone removed back down, after the burr was lifted to look."""
        z = [r["tip_mm"][2] for r in rows]
        k = next(i for i, r in enumerate(rows) if r["opened_mm2"] > 0.0)
        high = min(z[: k + 1]) + LIFT_MM
        up = next((i for i in range(k, len(rows)) if z[i] >= high), len(rows))
        for i in range(up + 1, len(rows)):
            if rows[i]["removed_mm3"] > rows[i - 1]["removed_mm3"] and z[i] < high:
                return rows[i]["time_s"]
        return rows[-1]["time_s"]

    out = {}
    for name, state in final.items():
        since = first(name, "applied") if state["applied"] else None
        at = None
        if state["broken"]:
            at = next_cut() if name in ("draw", "dura") else first(name, "broken")
        out[name] = dict(state, since_s=since, broken_s=at)
    return out


def column(rows, digits, pick):
    values = [pick(r) for r in rows]
    return [None if v is None else round(float(v), digits) for v in values]


def series(rows, thickness_mm):
    """The curves of the page at 10 Hz. Depth counts from the true bone surface."""

    def water(r, key):
        return r["command"]["water"][key]

    more = {}
    if "film_mm3" in rows[0]:
        more = dict(
            latent_ml_min=column(rows, 2, lambda r: r["latent_ml_min"]),
            film_mm3=column(rows, 1, lambda r: r["film_mm3"]),
        )
    if "taken_mm" in rows[0]:
        # How far the bone has moved without the arm knowing.
        more = dict(missed_mm=column(rows, 2, lambda r: r["bone_mm"] - r["taken_mm"]))
    return dict(
        more,
        time_s=column(rows, 1, lambda r: r["time_s"]),
        depth_mm=column(rows, 2, lambda r: RADIUS_MM - r["tip_mm"][2]),
        left_mm=column(rows, 2, lambda r: thickness_mm - RADIUS_MM + r["tip_mm"][2]),
        load_n=column(rows, 2, lambda r: r["load_n"]),
        light_pct=column(rows, 1, lambda r: 100.0 * r["transmission"][1]),
        floor_pct=column(
            rows,
            1,
            lambda r: None if r["floor_visible"] is None else 100 * r["floor_visible"],
        ),
        opened_mm2=column(rows, 1, lambda r: r["opened_mm2"]),
        removed_mm3=column(rows, 2, lambda r: r["removed_mm3"]),
        pressure_mmhg=column(rows, 1, lambda r: r["pressure_mmhg"]),
        blood_ml_min=column(rows, 2, lambda r: r["blood_ml_min"]),
        suction_ml_min=column(rows, 0, lambda r: r["suction_ml_min"]),
        rpm=column(rows, 0, lambda r: r["rpm"]),
        height_cm=column(rows, 0, lambda r: r["height_cm"]),
        inflow=[bool(water(r, "irrigation")) for r in rows],
        suction=[bool(water(r, "valve")) for r in rows],
        note=[r["command"].get("note", "") for r in rows],
    )


@lru_cache(maxsize=8)
def _parse(path, stamp):
    return json.loads(path.read_text())


def load(path):
    """A finished file does not change. A new one under the same name is read again."""
    if not path.is_file():
        raise Missing()
    return _parse(path, path.stat().st_mtime_ns)


def corrections():
    """What was wrong in sealed rounds. Two policies can have done the very same, and
    that is one record. What they did in the corrected code may still differ."""
    return {(x["record"], x["policy"]): x["changed"] for x in load(CORRECTED)}


def announced(table):
    """Whether this is only the notice of a round. Once it is open, it has the key."""
    return "seal" in table and "key" not in table


def orders(path):
    """What a policy that only decides ordered, when, and why. See ORDERS.md."""
    turns = load(path) if path.is_file() else []
    out = []
    for turn, after in zip(turns, [*turns[1:], {}]):
        order = dict(turn["answer"] or {})
        out.append(
            dict(
                time_s=turn["time_s"],
                why=str(order.pop("why", "")),
                order=order,
                refused=after.get("refused"),
            )
        )
    return out


def lit(folder, case, policy):
    """Where laminotomy_film.py leaves the same moments drawn with full lighting."""
    return folder / f"{case}-{policy}.lit.zip"


def limits(task):
    """Of every instruction that this task checks."""
    if page := FILMED.get(task.split("/")[0]):
        return page.limits(task)
    return {k: dict(limit=d.limit, unit=d.unit) for k, d in DIRECTIVES[task].items()}


class Evaluation:
    def __init__(self, folder=None, published=SETS, shipped=SHIPPED):
        self.folders = [Path(folder)] if folder else list(FOLDERS)
        self.published = published
        self.shipped = Path(shipped)

    def _home(self, case, policy):
        """The folder with the recording. This computer's own come first."""
        for folder in (*self.folders, self.shipped):
            if (folder / f"{case}-{policy}.json").is_file():
                return folder
        return None

    def _own(self, kind):
        """Tables that `./studio laminotomy` left beside the recordings."""
        found = [p for folder in self.folders for p in folder.glob(f"*.{kind}.json")]
        return [load(path) for path in sorted(found)]

    def _tables(self, kind):
        table = self.published.get(kind)
        public = [load(table)] if table and table.is_file() else []
        return [t for t in public if not announced(t)] + self._own(kind)

    def sets(self):
        """The kinds of cases that have a table here."""
        return [k for k in SETS if self._tables(k)]

    def board(self, kind=None):
        """The published table with the policies of this computer beside it.

        `mine` lists the latter, `other` those that met another device or code
        that has not repeated the published episodes, and `here` tells which
        episodes can be replayed. A sealed round keeps its verdicts, and
        `corrected` tells what was wrong. Without a `kind` the first set that
        has a table is shown.
        """
        sets = self.sets()
        kind = kind or next(iter(sets), None)
        if kind not in sets:
            raise Missing()
        tables = self._tables(kind)
        first, own = tables[0], self._own(kind)
        same = [first["profile"], *(x["profile"] for x in first.get("repeated", []))]
        differ = [t for t in own if t["profile"] not in same]
        body = dict(first, cases={}, policies={}, episodes=[])
        wrong = corrections()
        for t in tables:
            body["cases"].update(t["cases"])
            body["policies"].update(t["policies"])
            for x in t["episodes"]:
                here = self._home(x["case"], x["policy"]) is not None
                line = dict(x, here=here)
                if change := wrong.get((x["record"], x["policy"])):
                    line["corrected"] = dict(x, **change)
                body["episodes"].append(line)
        return dict(
            body,
            directives=limits(first["task"]),
            set=kind,
            sets=sets,
            mine=[p for t in own for p in t["policies"]],
            other=[p for t in differ for p in t["policies"]],
        )

    def _record(self, case, policy):
        tables = [t for k in SETS for t in self._tables(k)]
        lines = {(x["case"], x["policy"]): x for t in tables for x in t["episodes"]}
        line = lines.get((case, policy))
        if line is None or not (NAME.fullmatch(case) and NAME.fullmatch(policy)):
            raise Missing()
        folder = self._home(case, policy)
        if folder is None:
            raise Missing()
        r = load(folder / f"{case}-{policy}.json")
        if not r["checksum"].startswith(line["record"]):
            raise ValueError("The record is not the one in the table")
        return folder, r

    def episode(self, case, policy):
        folder, r = self._record(case, policy)
        rows, hidden, task = r["trace"], r["hidden"], r["summary"]["task"]
        body = {k: r[k] for k in ("case", "policy", "summary", "hidden")}
        body["orders"] = orders(folder / f"{case}-{policy}.orders")
        if page := FILMED.get(task.split("/")[0]):
            film = self._film(folder, case, policy)
            return body | page.episode(r) | dict(frames=page.frames(film))
        return dict(
            body,
            directives=moments(rows, hidden["below"], task),
            series=series(rows, hidden["thickness_mm"]),
            frames=len(r["seen"]) if r.get("film") else 0,
            lit=lit(folder, case, policy).is_file(),
        )

    @staticmethod
    def _film(folder, case, policy):
        return folder / f"{case}-{policy}.film"

    def film(self, case, policy):
        """The shape of the sac, the ligament and the punch at every decision."""
        path = self._film(self._record(case, policy)[0], case, policy)
        if not path.is_file():
            raise Missing()
        return path.read_bytes()

    def frame(self, case, policy, k, full=False):
        """What the endoscope showed when the policy took decision k.

        With `full` the same moment with the lighting of the replays, which the
        policy never saw.
        """
        folder, r = self._record(case, policy)
        film = self._film(folder, case, policy)
        if film.is_file() and not full:
            page = FILMED[r["summary"]["task"].split("/")[0]]
            if not 0 <= k < page.frames(film):
                raise Missing()
            return page.picture(film, k)
        path = folder / Path(r.get("film") or "none").name
        if full:
            path = lit(folder, case, policy)
        if not path.is_file() or not 0 <= k < len(r["seen"]):
            raise Missing()
        with ZipFile(path) as z:
            return z.read(f"{k:04d}.jpg")
