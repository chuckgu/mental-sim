"""The body and the leaderboard share the latest published round for each task."""

from dataclasses import asdict

from ..atlas import BASE
from ..benches import BENCHES
from .evaluation import load


def latest(published):
    """Read opened official rounds only, including in-place updates of notices."""
    found, order = {}, {}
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
            item = {k: table[k] for k in ("task", "patients", "drawn", "standings")}
            found[task] = dict(item, set=kind)
    return found


def overview(published, folder=BASE / "benchmarks"):
    return dict(
        benches=[asdict(b) for b in BENCHES],
        robots=load(folder / "robots.json"),
        rounds=latest(published),
    )
