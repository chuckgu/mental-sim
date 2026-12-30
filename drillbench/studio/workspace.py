"""A portable catalogue snapshot. Restore to a new directory only."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile

from ..atlas import BASE
from .catalog import Catalog
from .cases import ROOT, case_ids, describe
from .fixtures import digest, pair
from .core import check

FORMAT = "drillbench.workspace/1"
DATABASE = "studio.sqlite"


def workspace(path=None):
    return Path(
        path or os.environ.get("DRILLBENCH_WORKSPACE") or BASE / "runs/studio/workspace"
    )


def case_files(root):
    for code in case_ids(root):
        describe(root, code)
        for filename in ("fixture.json", *pair(code)):
            yield Path(ROOT) / code / filename


def checksums(root):
    return {
        str(name): digest(root / name) for name in [Path(DATABASE), *case_files(root)]
    }


def check_tree(root):
    manifest = json.loads((root / "manifest.json").read_text())
    check(manifest["format"] == FORMAT)
    check(manifest["sha256"] == checksums(root))
    return manifest


def copy_workspace(source, dest, *, restore=False):
    """SQLite backup is consistent even when Studio has pending WAL writes."""
    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise FileExistsError(f"Choose a new destination: {dest}")
    if not (source / DATABASE).is_file():
        raise FileNotFoundError(f"No catalogue in {source}")
    if restore:
        check_tree(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".copy-", dir=dest.parent))
    try:
        if not restore:
            db = Catalog(source / DATABASE)
            db.backup(tmp / DATABASE)
        for name in case_files(source):
            (tmp / name).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(source / name, tmp / name)
            (tmp / name).chmod(0o600)
        if restore:
            shutil.copyfile(source / DATABASE, tmp / DATABASE)
            (tmp / DATABASE).chmod(0o600)
            src = json.loads((source / "manifest.json").read_text())
            check(src["sha256"] == checksums(tmp))
            db = Catalog(tmp / DATABASE)
            with db.connection(write=True) as conn:
                check(conn.execute("PRAGMA integrity_check").fetchall()[0][0] == "ok")
                check(not conn.execute("PRAGMA foreign_key_check").fetchall())
                conn.execute(
                    "UPDATE studies SET state='paused', claim=NULL WHERE state IN ('running','queued')"
                )
            db.projects()
            db.projects(archived=True)
            for job in db.studies():
                db.study(job["id"])
        else:
            manifest = dict(format=FORMAT, sha256=checksums(tmp))
            (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            check_tree(tmp)
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
