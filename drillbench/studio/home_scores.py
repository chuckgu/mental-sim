"""The body and the leaderboard share the latest published round for each task."""

from dataclasses import asdict
import re

from ..atlas import BASE
from ..benches import BENCHES
from .evaluation import load


def latest(published, folder):
    """Only opened exams shipped in benchmarks. Never look in the user's runs.

    Results can arrive before a replay set exists. A seal on its own must
    neither reveal a result nor displace the last opened round.
    """
    # A task's evaluation path may itself hold the official round. The file
    # changes from notice to results in place, without a new set name.
    sets = {p: kind for kind, p in published.items() if p}
    paths = {*sets, *folder.glob("*round*.json"), *folder.glob("*exam*.json")}
    found, order = {}, {}
    for path in paths:
        if not path.is_file():
            continue
        table = load(path)
        if (
            not isinstance(table, dict)
            or not table.get("key")
            or not table.get("standings")
        ):
            continue
        task, edition = table["task"].split("/")
        # Use the round number to break ties between draws on the same date.
        numbers = tuple(map(int, re.findall(r"\d+", path.stem)))
        stamp = table["drawn"], int(edition), numbers, path.name
        if task not in order or stamp > order[task]:
            order[task] = stamp
            item = {k: table[k] for k in ("task", "patients", "drawn", "standings")}
            found[task] = dict(item, set=sets.get(path))
    return found


def overview(published, folder=BASE / "benchmarks"):
    return dict(
        benches=[asdict(b) for b in BENCHES],
        robots=load(folder / "robots.json"),
        rounds=latest(published, folder),
    )
