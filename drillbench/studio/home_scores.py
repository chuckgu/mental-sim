"""The body and the leaderboard share the latest published round for each task."""

from dataclasses import asdict

from ..atlas import BASE
from ..benches import BENCHES
from .evaluation import corrections, load


def standings(table, wrong):
    """As sealed. Beside a wrong count stands what it should have been."""
    rows = {r["agent"]: dict(r) for r in table["standings"]}
    for x in table.get("episodes", ()):
        if change := wrong.get((x["record"], x["policy"])):
            row, now = rows[x["policy"]], x | change
            row.setdefault("corrected", dict(success=row["success"], harm=row["harm"]))
            for k in row["corrected"]:
                row["corrected"][k] += now[k] - x[k]
    return list(rows.values())


def latest(published):
    """Read opened official rounds only, including in-place updates of notices."""
    found, order = {}, {}
    wrong = corrections()
    for kind, path in published.items():
        if not path or not path.is_file():
            continue
        table = load(path)
        if (
            not isinstance(table, dict)
            or not table.get("key")
            or not table.get("standings")
        ):
            continue
        task, edition = table["task"].split("/")
        # On the same date prefer the newer edition, then the evaluation page order.
        stamp = table["drawn"], int(edition)
        if task not in order or stamp > order[task]:
            order[task] = stamp
            item = {k: table[k] for k in ("task", "patients", "drawn")}
            found[task] = dict(item, standings=standings(table, wrong), set=kind)
    return found


def overview(published, folder=BASE / "benchmarks"):
    return dict(
        benches=[asdict(b) for b in BENCHES],
        robots=load(folder / "robots.json"),
        rounds=latest(published),
    )
