"""Local single-owner project catalogue. Transactions never evaluate physics."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import unicodedata
from uuid import uuid4

from ..atlas.env import MAX_STEPS
from .core import Runtime, check, evidence, integer


class Conflict(Exception):
    """The operation referred to a stale version or a finished run."""


class Missing(Exception):
    """An identifier did not correspond to an object in this catalogue."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def text_field(s, *, title):
    check(type(s) is str)
    s = unicodedata.normalize("NFC", s.strip())
    check((not title or s) and len(s) <= (120 if title else 2000))
    check(
        all(unicodedata.category(c)[0] != "C" or (not title and c in "\n\t") for c in s)
    )
    return s


def clean_document(doc, *, metadata=False):
    check(
        isinstance(doc, dict) and doc.keys() == {"project", "tick", "index", "compare"}
    )
    Runtime._parse(doc["project"], metadata=metadata)
    n = len(doc["project"]["paths"])
    check(
        integer(doc["tick"], 0, MAX_STEPS)
        and all(integer(doc[k], 0, n - 1) for k in ("index", "compare"))
    )
    check(len(dump(doc)) <= 16384)
    return doc


def _id(value):
    check(
        type(value) is str
        and len(value) == 32
        and all(c in "0123456789abcdef" for c in value)
    )
    return value


def _get(db, sql, params):
    row = db.execute(sql, params).fetchone()
    if not row:
        raise Missing()
    return dict(row)


def check_revision(current, revision):
    check(integer(revision, 1, 2**31 - 1))
    if current["revision"] != revision:
        raise Conflict()


SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS projects(
    id TEXT PRIMARY KEY, revision INTEGER NOT NULL, archived INTEGER NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS revisions(
    id TEXT NOT NULL REFERENCES projects(id), revision INTEGER NOT NULL, title TEXT NOT NULL,
    notes TEXT NOT NULL, updated TEXT NOT NULL, document TEXT NOT NULL, checksum TEXT NOT NULL,
    PRIMARY KEY(id,revision)
);
CREATE TABLE IF NOT EXISTS studies(
    id TEXT PRIMARY KEY, title TEXT NOT NULL, spec TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
    total INTEGER NOT NULL, done INTEGER NOT NULL DEFAULT 0, errors INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL, claim TEXT
);
CREATE TABLE IF NOT EXISTS results(
    id TEXT NOT NULL REFERENCES studies(id), slot INTEGER NOT NULL, result TEXT NOT NULL,
    checksum TEXT NOT NULL, PRIMARY KEY(id,slot)
);
PRAGMA user_version=1;
COMMIT;
"""
PROJECT = "SELECT p.*,r.title,r.notes,r.updated,r.document,r.checksum FROM projects p JOIN revisions r USING(id,revision)"
JOB = "SELECT id,title,spec,created,updated,total,done,errors,state FROM studies"


def _study(row):
    d = dict(row)
    d["spec"] = json.loads(d["spec"])
    return d


def _project(row):
    row = dict(row)
    # Listing and recovering intact metadata must work before the CT is installed.
    # Runtime.validate independently checks the fixture on every replay.
    doc = clean_document(json.loads(row.pop("document")), metadata=True)
    check(row.pop("checksum") == evidence([row["title"], row["notes"], doc]))
    p = doc["project"]
    row.update(
        case=p["case"],
        policy=p["policy"],
        lag=p["lag"],
        paths=len(p["paths"]),
        document=doc,
        archived=bool(row.get("archived", False)),
    )
    return row


class Catalog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch(mode=0o600)
        with self.connection() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("Unsupported catalogue version")
            db.execute("PRAGMA journal_mode=WAL")
            if version == 0:
                db.executescript(SCHEMA)

    @contextmanager
    def connection(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=8, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def backup(self, target):
        target = Path(target)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        try:
            with self.connection() as db:
                replica = sqlite3.connect(target)
                try:
                    db.backup(replica)
                    if replica.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise ValueError("Backup validation failed")
                    replica.execute("PRAGMA journal_mode=DELETE")
                finally:
                    replica.close()
        except BaseException:
            target.unlink(missing_ok=True)
            raise

    def projects(self, archived=False):
        check(type(archived) is bool)
        with self.connection() as db:
            rows = db.execute(
                PROJECT + " WHERE p.archived=? ORDER BY updated DESC,p.rowid DESC",
                (archived,),
            )
            items = []
            for row in rows:
                item = _project(row)
                item.pop("document")
                items.append(item)
            return items

    def project(self, id, revision=None):
        with self.connection() as db:
            if revision is None:
                row = _get(db, PROJECT + " WHERE id=?", (_id(id),))
            else:
                check(integer(revision, 1, 2**31 - 1))
                row = _get(
                    db,
                    "SELECT * FROM revisions WHERE id=? AND revision=?",
                    (_id(id), revision),
                )
            return _project(row)

    def history(self, id):
        with self.connection() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT revision,title,updated,notes FROM revisions WHERE id=? ORDER BY revision DESC",
                    (_id(id),),
                )
            ]

    def save(self, title, notes, document, id=None, revision=None):
        title = text_field(title, title=True)
        notes = text_field(notes, title=False)
        doc = clean_document(document)
        updated = now()
        with self.connection(write=True) as db:
            if id is None:
                check(revision is None)
                id = uuid4().hex
                revision = 1
                db.execute(
                    "INSERT INTO projects VALUES(?,?,0,?)", (id, revision, updated)
                )
            else:
                row = _get(db, "SELECT * FROM projects WHERE id=?", (_id(id),))
                check_revision(row, revision)
                if row["archived"]:
                    raise Conflict()
                revision += 1
                db.execute("UPDATE projects SET revision=? WHERE id=?", (revision, id))
            db.execute(
                "INSERT INTO revisions VALUES(?,?,?,?,?,?,?)",
                (
                    id,
                    revision,
                    title,
                    notes,
                    updated,
                    dump(doc),
                    evidence([title, notes, doc]),
                ),
            )
            return _project(_get(db, PROJECT + " WHERE id=?", (id,)))

    def archive(self, id, revision, archived):
        check(type(archived) is bool)
        with self.connection(write=True) as db:
            row = _get(db, "SELECT * FROM projects WHERE id=?", (_id(id),))
            check_revision(row, revision)
            if row["archived"] == archived:
                raise Conflict()
            db.execute("UPDATE projects SET archived=? WHERE id=?", (archived, id))
            return dict(id=id, archived=archived)

    def submit(self, title, spec):
        from .jobs import validate_spec, schedule

        title = text_field(title, title=True)
        spec = validate_spec(spec, workspace=self.path.parent)
        total = len(schedule(spec))
        id = uuid4().hex
        ts = now()
        with self.connection(write=True) as db:
            pending = db.execute(
                "SELECT count(*) FROM studies WHERE state IN ('queued','running')"
            ).fetchone()[0]
            if pending >= 20:
                raise Conflict()
            db.execute(
                "INSERT INTO studies(id,title,spec,created,updated,total,state) VALUES(?,?,?,?,?,?,'queued')",
                (id, title, dump(spec), ts, ts, total),
            )
            return _study(_get(db, JOB + " WHERE id=?", (id,)))

    def studies(self):
        with self.connection() as db:
            return [
                _study(r) for r in db.execute(JOB + " ORDER BY created DESC,rowid DESC")
            ]

    def record_evaluation(self, spec, results):
        """Publish an entire locally computed CLI evaluation in one transaction.

        The HTTP service never accepts results. Repeating a CLI run with the
        same agent, actions and engine trajectories is idempotent.
        """
        from .competition import aggregate, entry_spec
        from .references import wrap

        spec = entry_spec(spec)
        item = wrap(spec, results)
        summary = aggregate(item, spec["protocol"])
        check(summary is not None)
        identity = evidence([spec, summary["digest"]])[:32]
        with self.connection(write=True) as db:
            row = db.execute(
                "SELECT id FROM studies WHERE id=?", (identity,)
            ).fetchone()
            if not row:
                db.execute(
                    "INSERT INTO studies VALUES(?,?,?,?,?,?,?,?,'done',NULL)",
                    (
                        identity,
                        spec["agent"],
                        dump(spec),
                        item["created"],
                        item["updated"],
                        item["total"],
                        item["done"],
                        item["errors"],
                    ),
                )
                db.executemany(
                    "INSERT INTO results VALUES(?,?,?,?)",
                    [(identity, r["slot"], dump(r), evidence(r)) for r in results],
                )
        return self.study(identity)

    def study(self, id):
        with self.connection() as db:
            db.execute("BEGIN")
            item = _study(_get(db, JOB + " WHERE id=?", (_id(id),)))
            result = []
            for r in db.execute(
                "SELECT result,checksum FROM results WHERE id=? ORDER BY slot", (id,)
            ):
                detail = json.loads(r["result"])
                check(evidence(detail) == r["checksum"])
                result.append(detail)
            check(len(result) == item["done"])
            return dict(item, results=result)

    def recover(self, *, unavailable=()):
        with self.connection(write=True) as db:
            if unavailable:
                db.executemany(
                    "UPDATE studies SET state='paused',claim=NULL,updated=? WHERE id=? AND state='queued'",
                    [(now(), _id(key)) for key in unavailable],
                )
            return db.execute(
                "UPDATE studies SET state='paused',claim=NULL,updated=? WHERE state='running'",
                (now(),),
            ).rowcount

    def transition(self, id, action):
        check(action in ("resume", "cancel"))
        with self.connection(write=True) as db:
            item = _get(db, JOB + " WHERE id=?", (_id(id),))
            allowed = (
                ("cancelled", "paused")
                if action == "resume"
                else ("queued", "running", "paused")
            )
            if item["state"] not in allowed:
                raise Conflict()
            state = "queued" if action == "resume" else "cancelled"
            db.execute(
                "UPDATE studies SET state=?,claim=NULL,updated=? WHERE id=?",
                (state, now(), id),
            )
            return _study(_get(db, JOB + " WHERE id=?", (id,)))

    def claim(self):
        from .jobs import schedule

        with self.connection(write=True) as db:
            row = db.execute(
                JOB
                + " WHERE state IN ('queued','running') AND claim IS NULL ORDER BY rowid LIMIT 1"
            ).fetchone()
            if not row:
                return None
            job = _study(row)
            slot = job["done"]
            token = uuid4().hex
            db.execute(
                "UPDATE studies SET state='running',claim=?,updated=? WHERE id=?",
                (token, now(), job["id"]),
            )
            return dict(
                id=job["id"], slot=slot, token=token, **schedule(job["spec"])[slot]
            )

    def finish(self, task, result):
        with self.connection(write=True) as db:
            id = task["id"]
            row = _get(db, "SELECT * FROM studies WHERE id=?", (_id(id),))
            if (row["state"], row["claim"], row["done"]) != (
                "running",
                task["token"],
                task["slot"],
            ):
                return False
            check(result["slot"] == task["slot"])
            db.execute(
                "INSERT INTO results VALUES(?,?,?,?)",
                (id, task["slot"], dump(result), evidence(result)),
            )
            state = "done" if row["done"] + 1 == row["total"] else "running"
            db.execute(
                "UPDATE studies SET done=done+1,errors=errors+?,state=?,claim=NULL,updated=? WHERE id=?",
                (int(result.get("error") is not None), state, now(), id),
            )
            return True
