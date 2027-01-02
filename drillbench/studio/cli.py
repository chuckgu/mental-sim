"""Local Studio commands. Only a user-run Python process may execute a policy."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import errno
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from .workers import worker_map
from ..atlas.env import MAX_STEPS
from ..face.cheek_vessels import TASK as LASER
from ..navigation import CASES
from . import VERSION, serve
from .catalog import Catalog, clean_document
from .cases import case_ids, import_pair, describe
from .competition import PROTOCOLS, baselines, tasks, entry_spec, protocol
from .core import Runtime, check, score
from .exchange import bundle, data, save_sequence, verify_bundle
from .fixtures import (
    ensure,
    digest,
    pair,
    PINS,
    ASSETS,
    EXTRA,
    DEVELOPMENT,
    ready_cases,
    offline,
)
from .jobs import execute
from .laminotomies import TASKS
from .references import rankings, references, verify
from .rig import Rig, PROGRAMS, inspect_rig
from .sdk import make_entry, example_policy, read_tape
from .workspace import DATABASE, workspace, copy_workspace


def read_json(path, maximum=65536):
    with Path(path).open("rb") as stream:
        raw = stream.read(maximum + 1)
    check(0 < len(raw) <= maximum)
    return json.loads(
        raw.decode("utf-8-sig"),
        object_pairs_hook=serve.unique_keys,
        parse_constant=serve.invalid_number,
    )


def write(path, obj):
    """Publish atomically without truncating another experiment."""
    payload = obj if isinstance(obj, bytes) else data(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    print(path)


def doctor(codes):
    import mujoco
    import numpy
    from ..layers.physics import library

    print(
        f"Studio {VERSION}  {platform.system()} {platform.machine()}  Python {platform.python_version()}"
    )
    print(f"MuJoCo {mujoco.__version__}  NumPy {numpy.__version__}")
    for tool in ("g++",) if offline() else ("g++", "curl"):
        if not shutil.which(tool):
            raise ValueError("Missing executable " + tool)
    library()
    pins = json.loads(PINS.read_text())
    missing = []
    for code in codes:
        root = ASSETS if code in DEVELOPMENT else EXTRA
        for filename in pair(code):
            path = root / filename
            if not path.is_file() or digest(path) != pins[filename]:
                missing.append(filename)
    if missing:
        raise ValueError(
            f"Run ./studio prepare first. Missing or changed: {', '.join(missing)}"
        )
    print(f"Verified {len(codes)} CT fixtures and native kernel")
    e = Runtime()
    p = e.open(codes[0], "rig_goal")
    w = e.seek(p, 0, 27)
    with redirect_stdout(sys.stderr):
        first = w.observe()
    check(first.ndim == 3 and first.shape[2] == 3 and first.std() > 0)
    print(
        f"Replay {p['paths'][0]['digest'][:16]}  renderer {e.lab.scope.device}  RGB {first.shape[1]}×{first.shape[0]}"
    )


def show(items):
    print("Rank  Score  Success  Adverse  Idle  Errors  Agent")
    for r in items:
        success = f"{r['success']}/{r['total']}"
        print(
            f"{r['rank']:>4} {r['score']:>6.1f}  {success:>7}  {r['adverse']:>7} {r['abandoned']:>5} {r['errors']:>7}  {r['agent']}"
        )


def play(args):
    e = Runtime(workspace(args.workspace))
    if args.action == "run":
        rig = Rig.from_json(read_json(args.rig)) if args.rig else Rig()
        proof = inspect_rig(e.lab, args.case, rig)
        if proof["status"] != "ok":
            raise ValueError("Rig rejected: " + proof["reason"])
        lag = args.lag_ms // 100
        if args.commands:
            if args.commands.stat().st_size > 16384:
                raise ValueError("Command CSV too large")
            p = e.record(
                args.case,
                lag,
                rig,
                read_tape(args.commands.read_text(encoding="utf-8")),
            )
        else:
            p = e.open(args.case, args.policy or "rig_goal", lag, rig=rig)
        doc = clean_document(
            dict(
                project=p,
                index=0,
                compare=0,
                tick=args.tick if args.tick is not None else MAX_STEPS,
            )
        )
    else:
        if args.project.suffix.lower() == ".zip":
            if args.project.stat().st_size > 128 * 1024 * 1024:
                raise ValueError("Frame ZIP too large")
            verify_bundle(args.project.read_bytes())
            with ZipFile(args.project) as z:
                doc = clean_document(json.loads(z.read("project.json")))
        else:
            doc = clean_document(read_json(args.project))
        p = doc["project"]
        if args.tick is not None:
            doc["tick"] = args.tick
        if args.index is not None:
            doc["index"] = args.index
        clean_document(doc)
    rows = e.trace(p, doc["index"])
    summary = score(rows)
    print(
        f"CT {p['case']}  {p['policy']}  lag {p['lag'] * 100} ms  {p['paths'][doc['index']]['digest']}"
    )
    print(
        f"Coverage {summary['coverage']:.2f}%  spill {summary['spill']:.4f} mm³  peak {summary['peak_n']:.3f} N"
    )
    if args.action == "run":
        write(args.out, doc)
    elif args.action == "control":
        if doc["index"]:
            raise ValueError(
                "Matched controls use the original path. Select --index 0."
            )
        paired, compare = e.control(p)
        other = e.trace(paired, compare)
        write(args.out, dict(doc, project=paired, compare=compare))
        print(f"Control path {compare}: {paired['paths'][compare]['digest']}")
        for name in ("cut", "peak_probe_load", "leak", "issued", "peak_heat"):
            if name in rows[-1]:
                print(f"{name}: {rows[-1][name]:.6g} vs {other[-1][name]:.6g}")
    elif args.action == "intervene":
        from .intervention import evaluate, save

        result = evaluate(e, doc, rule=args.rule, at=args.at)
        save(result, args.out)
        print(json.dumps(result["report"], indent=2))
    elif args.action == "contact":
        from .contact import compare, save

        result = compare(e, doc, args.density)
        save(result, args.out)
        print(json.dumps(result["report"], indent=2))
    elif args.action == "instant":
        from .instant import instant, save, select
        from .instrument import sample_project

        i = (
            args.sample
            if args.event is None
            else select(sample_project(e, doc), args.event)
        )
        result = instant(e, doc, i, arrays=True)
        save(result, args.out)
        meta = result["meta"]
        print(
            f"Sample {i}  {meta['time_s']:.3f} s  {meta['request']} -> {meta['applied']}"
        )
        print(
            f"Clearance {meta['clearance_mm']:.4f} mm  tracking {meta['tracking_mm']:.4f} mm  guard centres {meta['witness_count']}"
        )
    elif args.action == "audit":
        from .instrument import sample_project, save_audit

        audit = sample_project(e, doc)
        save_audit(audit, args.out)
        print(json.dumps(audit["summary"], indent=2))
    elif args.action == "replay" and args.out:
        from .bench import report

        write(args.out, report(e, **doc))
    elif args.action == "export":
        if args.sequence:
            ticks = list(range(args.start, args.stop + 1, args.stride))
            save_sequence(e, doc, args.out, ticks)
            print(f"{len(ticks)} frames in {args.out}")
        else:
            blob = bundle(e, doc)
            verify_bundle(blob)
            write(args.out, blob)


def run(args):
    action = args.action
    path = workspace(getattr(args, "workspace", None))
    out = getattr(args, "out", None)
    if out and out.exists():
        raise FileExistsError(f"Choose a new path: {out}")
    if action in ("doctor", "prepare"):
        codes = PROTOCOLS[args.track] if args.track else CASES
        if action == "prepare":
            ensure(codes)
        else:
            doctor(codes)
    elif action == "serve":
        options = ["--workspace", str(path), "--port", str(args.port)]
        if args.evaluation:
            options += ["--evaluation", str(args.evaluation)]
        serve.main(options)
    elif action == "dry":
        from .dry_stream import run as practice

        practice(args)
    elif action == "laminotomy":
        from scripts.research.laminotomy_outside import evaluate

        if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            print(
                "CUDA is hidden. Simulating water on CPU can take hours. "
                "For a CPU motion test use ./studio dry --case p01.4.",
                file=sys.stderr,
            )
        evaluate(args)
    elif action == "flavectomy":
        from scripts.research.flavectomy_outside import evaluate

        evaluate(args)
    elif action == "cheek":
        from scripts.research.cheek_outside import evaluate

        evaluate(args)
    elif action == "demos":
        from scripts.research.demos import generate

        generate(
            args.folder,
            args.task,
            args.policy,
            args.patients,
            args.workers,
            with_practice=args.with_practice,
        )
    elif action == "lesson":
        from scripts.research.lesson import run as lesson

        lesson(args)
    elif action == "locate":
        from ..registration.files import run as locate

        locate(args)
    elif action == "exam":
        from scripts.research import flavectomy_exam

        # Only 'new' chooses a task. Later commands use the host's notice or
        # the standalone public table, never a default supplied by the client.
        task = args.task
        if args.step != "new":
            path = args.folder
            if path.is_dir():
                path = (
                    next(path.glob("round.*.json"), path / "notice.json")
                    if args.step == "check"
                    else path / "notice.json"
                )
            task = json.loads(path.read_text())["task"]
        if task in flavectomy_exam.EDITIONS:
            flavectomy_exam.hold(args)
        elif task == LASER:
            from scripts.research.cheek_exam import hold

            hold(args)
        else:
            from scripts.research.laminotomy_exam import hold

            hold(args)
    elif action == "mill":
        from .lamina import Experiment, Lamina
        from .sweep import simulate, archive

        if out and out.suffix != ".npz":
            raise ValueError("Milling traces use an .npz file")
        second = args.model == 2
        if args.net is not None and not second:
            raise ValueError("--net needs --model 2")
        law = "fluted-size/2" if second and args.burr == "fluted" else None
        net = (args.net or 0) if second else None
        case = Experiment(
            lamina=Lamina(fraction=args.fraction, net=net),
            burr=args.burr,
            increment=args.layer,
            feed=args.feed,
            width=args.stroke,
            rpm=args.rpm,
            power=args.power,
            normal_ratio=args.ratio,
            edges=args.edges,
            diamond_law=args.diamond_law,
            fluted_law=law,
        )
        # The struts are drawn by Warp, which greets on standard output.
        with redirect_stdout(sys.stderr):
            trial = simulate(
                case, h=1 / args.grid, dt=args.interval_ms * 0.001, capture=bool(out)
            )
        if out:
            write(out, archive(trial))
        print(json.dumps(trial.summary, indent=2, allow_nan=False))
    elif action == "protocol":
        write(out, protocol(args.track))
    elif action == "rig":
        write(out, Rig().data())
    elif action == "import-ct":
        info = import_pair(
            path, args.ct, args.labels, labels=args.label_ids, assume_mm=args.assume_mm
        )
        Catalog(path / DATABASE)
        print(info["case"])
        print(
            "Local experiment only. Processed CT data remains private in the workspace."
        )
        if out:
            write(out, info)
    elif action == "cases":
        info = [describe(path, c) for c in case_ids(path)]
        available = ready_cases()
        print("Prepared public CTs:", " ".join(available) or "none")
        if len(available) < len(CASES):
            print("Run ./studio prepare for the full public catalogue.")
        for row in info:
            print(
                row["case"],
                row["sampled_thickness_mm"],
                "mm",
                row["goal_cells"],
                "goal cells",
            )
        if out:
            write(out, dict(public=CASES, prepared=available, local=info))
    elif action == "challenge":
        write(out, make_entry(args.track, args.agent, example_policy))
    elif action == "stream":
        from .stream import session

        if args.track and (args.rig or args.lag_ms is not None or args.workspace):
            raise ValueError(
                "Only a single case accepts rig, latency and workspace options"
            )
        if args.case and args.agent:
            raise ValueError("Agent names apply to benchmark submissions")
        if args.case and args.case not in CASES + case_ids(path):
            raise ValueError("Unknown CT fixture")
        channel = sys.stdout.buffer
        with redirect_stdout(sys.stderr):
            session(
                fd=sys.stdin.fileno(),
                output=channel,
                publish=lambda raw: write(out, raw),
                runtime=Runtime(path),
                track=args.track,
                agent=args.agent if args.agent is not None else "stream-v1",
                case=args.case,
                rig=Rig.from_json(read_json(args.rig)) if args.rig else None,
                lag=(args.lag_ms or 0) // 100,
                rgb_every=args.rgb_every,
                timeout=args.timeout,
            )
    elif action in ("leaders", "score"):
        study = None
        if action == "score":
            spec = entry_spec(read_json(args.submission))
            key = spec["protocol"]
            e = Runtime()
            results = [
                execute(e, dict(slot=i, **task)) for i, task in enumerate(tasks(spec))
            ]
            store = Catalog(path / DATABASE)
            study = store.record_evaluation(spec, results)
        else:
            key = args.track
            store = Catalog(path / DATABASE)
        items = rankings(store, key)
        show(items)
        if out:
            write(out, dict(protocol=protocol(key), study=study, leaders=items))
        if study and study["errors"]:
            raise ValueError(
                "Some trials failed. Their errors are counted in the result."
            )
    elif action in ("rank", "verify-ranking"):
        from . import ranking

        if action == "rank":
            entries = [read_json(file, 250000) for file in args.submissions]
            board = ranking.build(args.track, entries, out, workers=args.workers)
            print(out / "index.html")
        else:
            board = ranking.verify(args.folder, workers=args.workers)
            print("Ranking reproduced")
        print(f"{len(board['trials'])} trials · {board['result_id']}")
        show(board["standings"])
    elif action == "rerun":
        source = clean_document(read_json(args.project))
        fresh = Runtime(path).rerun(source["project"])
        paths = fresh["paths"]
        changes = sum(
            old["digest"] != new["digest"]
            for old, new in zip(source["project"]["paths"], paths, strict=True)
        )
        write(out, dict(source, project=fresh))
        print(
            f"New experiment, {changes}/{len(paths)} path digests changed. "
            "Use replay on the source to verify the original results."
        )
    elif action in (
        "run",
        "replay",
        "export",
        "audit",
        "control",
        "intervene",
        "instant",
        "contact",
    ):
        play(args)
    elif action == "cloud":
        from .recording import Recording, pointcloud_ply

        seq = Recording(args.sequence)
        if args.tick not in seq.ticks:
            raise ValueError("No frame at that decision tick")
        raw = pointcloud_ply(seq.at(args.tick), args.stride)
        write(out, raw)
        print("Keep the sequence README.txt with this geometry.")
    elif action == "check-data":
        from .recording import Recording
        from .camera_check import compare_sequence

        result = compare_sequence(
            Runtime(path), Recording(args.sequence), rays=args.rays
        )
        if out:
            write(out, result)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("ticks", "checks")},
                indent=2,
            )
        )
        if any(
            result[k] for k in ("hit_mismatches", "label_mismatches", "depth_outliers")
        ):
            raise ValueError(
                "Independent rays disagree with the exported frame. Inspect the saved diagnostics."
            )
    elif action == "calibrate":
        from .calibrate import report, save

        if args.measurements.stat().st_size > 4 * 1024**2:
            raise ValueError("Measurement CSV too large")
        cfg = Rig.from_json(read_json(args.rig)) if args.rig else Rig()
        result = report(
            args.measurements.read_bytes().decode("utf-8"),
            workspace=path,
            base=cfg,
            workers=args.workers,
            commands=args.commands_dir,
        )
        save(result, out)
        card = result["card"]
        print("Source:", card["source"])
        print("Material factors:", card["selection"]["parameters"])
        print(
            "Ambiguous:",
            card["selection"]["ambiguous"],
            "At search bounds:",
            card["selection"]["at_limit"],
        )
        print("Held-out RMSE")
        for name, item in card["metrics"]["validation"].items():
            print(
                f"{name:<16} {item['baseline']['rmse']:.5f} -> {item['fitted']['rmse']:.5f}"
            )
        print("Report:", out / "fit.json")
    elif action == "validate":
        from .metrology import validation

        result = validation(args.workers, args.controls)
        write(out, result)
        print(json.dumps(result["collision"], indent=2))
        if args.controls:
            print(json.dumps(result["aggregates"], indent=2))
    elif action == "verify":
        keys = [args.track] if args.track else list(PROTOCOLS)
        jobs = []
        for key in keys:
            items = references(key)
            check([i["spec"]["baseline"] for i in items] == list(baselines(key)))
            jobs.extend(items)
        with worker_map(args.workers) as apply:
            total = sum(apply(verify, jobs))
        print(
            f"Verified {total} simulated baseline trials across {len(keys)} protocol(s)"
        )
    elif action == "backup":
        copy_workspace(path, out)
        print(out)
    elif action == "restore":
        copy_workspace(args.snapshot, path, restore=True)
        print(path)
    else:
        raise ValueError(action)


def parser():
    root = argparse.ArgumentParser(
        prog="./studio", description="DrillBench Studio · local L4 research simulator"
    )
    root.add_argument("--version", action="version", version=VERSION)
    actions = root.add_subparsers(dest="action", required=True)

    def sub(name, help, *, out=False, track=False, store=False):
        cmd = actions.add_parser(name, help=help, description=help)
        if out:
            cmd.add_argument(
                "--out", type=Path, required=out == "required", help="New output path"
            )
        if track:
            cmd.add_argument(
                "--track",
                choices=PROTOCOLS,
                default=None if track == "all" else "quick",
            )
        if store:
            cmd.add_argument(
                "--workspace",
                type=Path,
                required=store == "required",
                help="Project folder. Each running server needs its own workspace.",
            )
        return cmd

    cmd = sub("mill", "Run the synthetic M1 lamina experiment", out=True)
    cmd.add_argument("--burr", choices=("fluted", "diamond"), default="fluted")
    cmd.add_argument("--feed", type=float, default=2.5, help="Lateral command in mm/s")
    cmd.add_argument(
        "--layer",
        type=float,
        default=0.75,
        help="Requested layer in mm, adjusted to equal passes",
    )
    cmd.add_argument(
        "--stroke",
        type=float,
        default=3.0,
        help="Length of each sweep in mm, zero for a narrow entry",
    )
    cmd.add_argument(
        "--rpm",
        type=float,
        help="Spindle target, default 80000 fluted or 40000 diamond",
    )
    cmd.add_argument(
        "--fraction", type=float, default=0.24, help="Assumed trabecular BV/TV"
    )
    cmd.add_argument(
        "--model",
        type=int,
        choices=(1, 2),
        default=1,
        help="2 cuts single struts and counts the flutes by position",
    )
    cmd.add_argument("--net", type=int, help="Piece of the strut net, 0 to 31")
    cmd.add_argument("--power", type=int, choices=(60, 90, 120), default=90)
    cmd.add_argument("--edges", type=int, choices=(4, 8, 12))
    cmd.add_argument("--ratio", type=float, choices=(0.3, 0.5, 1.0, 1.5, 2.5))
    cmd.add_argument("--diamond-law", choices=("size:bite", "size-slip:speed"))
    cmd.add_argument("--grid", type=int, choices=(3, 6), default=3, help="Cells per mm")
    cmd.add_argument("--interval-ms", type=float, choices=(1.0, 2.0), default=2.0)
    sub("prepare", "Download and checksum public VerSe training pairs", track="all")
    sub(
        "doctor",
        "Check fixtures, native kernel, physics and first RGB frame",
        track="all",
    )
    cmd = sub("serve", "Start the loopback web app", store=True)
    cmd.add_argument("--port", type=int, default=8780, help="Local port (default 8780)")
    cmd.add_argument(
        "--evaluation",
        type=Path,
        help="Result folder from --folder or exam open, including the table "
        "and replay files. Open /evaluation on this server.",
    )
    cmd = sub("dry", "Practise on a breathing lamina using only the CPU")
    mode = cmd.add_mutually_exclusive_group()
    mode.add_argument(
        "--policy",
        choices=(
            "force",
            "still",
            "follow",
            "stay",
            "go_on",
            "feel",
            "feel_twice",
            "tilted",
            "wary",
            "peek",
        ),
        default="follow",
    )
    mode.add_argument(
        "--stdio", action="store_true", help="Exchange JSON Lines with your policy"
    )
    cmd.add_argument(
        "--train",
        type=int,
        metavar="N",
        help="Draw N training cases instead of practice",
    )
    cmd.add_argument(
        "--case",
        nargs="+",
        help="Practice p01.4 (default) to p10.4, or labels from --train",
    )
    cmd.add_argument(
        "--timeout", type=float, default=60.0, help="Seconds per external answer"
    )
    shape = cmd.add_mutually_exclusive_group()
    shape.add_argument(
        "--lamina",
        metavar="SITE",
        help="Use a CT-derived L3, L4 or L5 site, e.g. 034-L4-L",
    )
    shape.add_argument(
        "--laminae",
        action="store_true",
        help="List practice sites. With --train, also draw the shape",
    )
    cmd.add_argument(
        "--lens",
        choices=("tail", "head"),
        help="View from this end. By default wary and peek look from the thicker "
        "end in the CT reading. Other policies start at the tail.",
    )
    cmd.add_argument(
        "--area",
        choices=("visible", "once", "estimate", "opposite"),
        help="When to stop widening in CT practice (wary or peek)",
    )
    agent = "Use a non-reserved name, e.g. lab-v1. Finished cases under it are reused."
    output = "Save results here. Pass the same folder to ./studio serve --evaluation."
    cmd = sub("laminotomy", "Score a JSON Lines policy that opens a lamina by sight")
    cmd.add_argument("--agent", required=True, help=agent)
    cmd.add_argument("--folder", type=Path, required=True, help=output)
    cmd.add_argument(
        "--practice", action="store_true", help="Ten other cases, for development"
    )
    cmd.add_argument(
        "--case",
        nargs="*",
        help="Match the suffix to --task, e.g. p02.4 with --practice for version 4, "
        "c02.4 for evaluation. Omit for the whole set.",
    )
    versions = list(TASKS)
    cmd.add_argument(
        "--task",
        choices=versions,
        default=versions[0],
        help="2 lets the saline in around the lens, 3 has bone wax, 4 a breath",
    )
    talk = "The policy gives orders such as cut and look"
    cmd.add_argument("--orders", action="store_true", help=talk)
    wait = "Seconds per answer, 60 if left out and 600 for orders"
    cmd.add_argument("--timeout", type=float, help=wait)
    from scripts.research.flavectomy_editions import EDITIONS

    cmd = sub("flavectomy", "Score a JSON Lines policy that removes the ligament on CPU")
    cmd.add_argument("--agent", required=True, help=agent)
    cmd.add_argument("--folder", type=Path, required=True, help=output)
    cmd.add_argument(
        "--practice", action="store_true", help="Other patients, for development"
    )
    cmd.add_argument(
        "--task",
        choices=list(EDITIONS),
        default=next(iter(EDITIONS)),
        help="2 has a lens that looks under the ligament, and arteries that bleed",
    )
    cmd.add_argument(
        "--case",
        nargs="*",
        help="With --practice use q09.f2 for version 2 or q09.f for version 1. "
        "Omit for the whole set.",
    )
    wait = "Seconds per answer (default 60)"
    cmd.add_argument("--timeout", type=float, default=60.0, help=wait)
    cmd = sub("cheek", "Score a JSON Lines policy that closes vessels with a laser")
    cmd.add_argument("--agent", required=True, help=agent)
    cmd.add_argument("--folder", type=Path, required=True, help=output)
    cmd.add_argument(
        "--practice", action="store_true", help="Other patients, for development"
    )
    case = "With --practice use q05.v. Omit for the whole set."
    cmd.add_argument("--case", nargs="*", help=case)
    cmd.add_argument("--timeout", type=float, default=60.0, help=wait)
    cmd = sub("demos", "Record teacher decisions on a public training draw")
    cmd.add_argument("folder", type=Path, help="Local episodes and separate outcomes")
    cmd.add_argument("--task", choices=versions, default=versions[1])
    cmd.add_argument(
        "--policy", default="careful", help="Reference policy, without privileged state"
    )
    cmd.add_argument("--patients", type=int, default=100)
    cmd.add_argument(
        "--workers", type=int, default=1, help="Concurrent simulator processes"
    )
    cmd.add_argument(
        "--with-practice",
        action="store_true",
        help="Also record the ten practice cases in a separate subfolder",
    )
    cmd = sub(
        "lesson", "Run one local practice or training episode with a final reward"
    )
    cmd.add_argument("case", help="Practice p01.2 or demonstration d01.2, for example")
    cmd.add_argument(
        "--receipt", required=True, type=Path, help="New file for the terminal reward"
    )
    cmd.add_argument("--task", choices=versions, default=versions[1])
    cmd.add_argument(
        "--patients", type=int, default=100, help="Size of the training draw"
    )
    cmd.add_argument("--timeout", type=float, default=60.0)
    cmd = sub("locate", "Find a vertebra of a CT in X-ray pictures", out=True)
    cmd.add_argument("ct", type=Path, nargs="?", help="NIfTI file")
    cmd.add_argument("labels", type=Path, nargs="?", help="Its vertebrae, NIfTI file")
    cmd.add_argument(
        "carm", type=Path, nargs="?", help="JSON file with pictures, matrices, guess"
    )
    cmd.add_argument("--level", help="Such as L4")
    cmd.add_argument(
        "--numbering", choices=("verse", "totalsegmentator"), default="verse"
    )
    cmd.add_argument("--example", type=Path, help="Only write example files there")
    cmd = sub("exam", "Hold a ranked round on patients nobody has seen")
    cmd.add_argument(
        "step",
        choices=("new", "mix", "run", "compare", "rank", "open", "check"),
        help="new draws a key, mix adds a public word, run lets a policy in, compare"
        " adds policies of the program, rank shows totals, open publishes the key,"
        " check verifies an opened round",
    )
    cmd.add_argument(
        "folder",
        type=Path,
        help="Private round folder. For check alone, a published table also works.",
    )
    tasks = [*versions, *EDITIONS, LASER]
    cmd.add_argument("--task", choices=tasks, default=versions[1])
    cmd.add_argument("--patients", type=int, default=18)
    cmd.add_argument(
        "--word-from", default="", help="new: a public value that nobody knows yet"
    )
    cmd.add_argument("--word", help="mix: that value, once it is known")
    cmd.add_argument("--agent", help="run: name of the policy in the ranking")
    cmd.add_argument("--orders", action="store_true", help=f"run: {talk}")
    cmd.add_argument("--timeout", type=float, help=f"run: {wait}")
    cmd.add_argument(
        "--policy",
        nargs="+",
        help="compare: reference policies, e.g. plan touch for l4-flavectomy/2",
    )
    cmd.add_argument("--workers", type=int, default=2, help="compare: at a time")
    cmd.add_argument(
        "--again", nargs="+", default=(), help="check: compute x01.2-lab-v1 once more"
    )
    sub("rig", "Write the default editable rig configuration", out="required")
    sub("protocol", "Write a benchmark protocol", out="required", track=True)
    cmd = sub(
        "challenge",
        "Run the example policy and produce a submission",
        out="required",
        track=True,
    )
    cmd.add_argument("--agent", default="sdk-example-v1")
    cmd = sub(
        "stream",
        "Exchange live observations and actions over JSON Lines",
        out="required",
        store=True,
    )
    task = cmd.add_mutually_exclusive_group(required=True)
    task.add_argument(
        "--track", choices=PROTOCOLS, help="Return a leaderboard submission"
    )
    task.add_argument("--case", help="Return a replayable, single-case Studio project")
    cmd.add_argument("--agent", help="Submission display name (track only)")
    cmd.add_argument("--rig", type=Path, help="Rig JSON (single-case only)")
    cmd.add_argument(
        "--lag-ms", type=int, choices=(0, 100), help="Command delay (single-case only)"
    )
    cmd.add_argument(
        "--rgb-every",
        type=int,
        default=0,
        metavar="N",
        help="Send an RGB PNG at steps divisible by N (0 disables images)",
    )
    cmd.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Seconds to receive each complete action line",
    )
    cmd = sub(
        "score",
        "Resimulate all actions and persist their local rank",
        out=True,
        store=True,
    )
    cmd.add_argument("submission", type=Path)
    cmd = sub(
        "rank",
        "Recompute references and submitted action files into one portable leaderboard",
        out="required",
        track=True,
    )
    cmd.add_argument("submissions", type=Path, nargs="*")
    cmd.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    cmd = sub("verify-ranking", "Reproduce an event from its included submissions")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    sub(
        "leaders",
        "Print the local leaderboard with baseline entries",
        out=True,
        store=True,
        track=True,
    )
    cmd = sub(
        "verify", "Recompute fixed baseline trials and compare digests", track="all"
    )
    cmd.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    cmd = sub(
        "import-ct",
        "Build a local experiment from aligned NIfTI CT and labels",
        store=True,
        out=True,
    )
    cmd.add_argument("--ct", type=Path, required=True)
    cmd.add_argument("--labels", type=Path, required=True)
    cmd.add_argument(
        "--label-ids",
        type=int,
        nargs=3,
        metavar=("L3", "L4", "L5"),
        default=(22, 23, 24),
    )
    cmd.add_argument(
        "--assume-mm",
        action="store_true",
        help="Both inputs use millimetres even if units are unset",
    )
    sub("cases", "List available CT fixtures", store=True, out=True)
    cmd = sub(
        "cloud",
        "Unproject a sequence frame to binary XYZ, RGB and class PLY",
        out="required",
    )
    cmd.add_argument("sequence", type=Path)
    cmd.add_argument(
        "--tick", type=int, required=True, help="Exported decision step 0..105"
    )
    cmd.add_argument("--stride", type=int, default=1, help="Pixel stride 1..720")
    cmd = sub(
        "check-data",
        "Replay a sequence and independently trace depth and label samples",
        out=True,
        store=True,
    )
    cmd.add_argument("sequence", type=Path)
    cmd.add_argument(
        "--rays",
        type=int,
        default=128,
        help="0..4096 samples per frame. Zero disables tracing.",
    )
    cmd = sub(
        "calibrate",
        "Fit bounded material factors with a disjoint validation cohort",
        out="required",
        store=True,
    )
    cmd.add_argument("measurements", type=Path)
    cmd.add_argument("--rig", type=Path)
    cmd.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    cmd.add_argument("--commands-dir", type=Path)
    cmd = sub("validate", "Run geometric and time refinement checks", out="required")
    cmd.add_argument(
        "--controls",
        action="store_true",
        help="Include 72 high-rate controls across 12 public scans",
    )
    cmd.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    sub(
        "rerun",
        "Run a JSON project's inputs as a new experiment without verifying its results",
        out="required",
        store=True,
    ).add_argument("project", type=Path)
    for action, help in (
        ("run", "Run one case and save its Studio project"),
        ("control", "Pair the original path with a no-heat or no-cut control"),
        (
            "intervene",
            "Compare a retraction request with its original trajectory at 500 Hz",
        ),
        ("audit", "Record a branch at the 500 Hz mechanical integration rate"),
        ("contact", "Compare experimental off-axis shaft and probe loads at 500 Hz"),
        (
            "instant",
            "Capture one 2 ms state with RGB-D, labels and overlap coordinates",
        ),
        ("replay", "Check a project or frame ZIP and optionally write a full report"),
        ("export", "Export an observation and state ZIP, or an aligned PNG sequence"),
    ):
        cmd = sub(
            action, help, out=True if action == "replay" else "required", store=True
        )
        if action == "contact":
            cmd.set_defaults(tick=None)
            cmd.add_argument(
                "--density",
                type=float,
                default=27.0,
                help="Experimental stiffness density [0, 81] N/mm^4",
            )
        elif action == "instant":
            from .instant import EVENTS

            cmd.set_defaults(tick=None)
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--sample", type=int, metavar="0..5250")
            source.add_argument(
                "--event",
                choices=EVENTS,
                help="First guard overlap, crossing or protected load, or peak force or tracking error",
            )
        elif action == "intervene":
            from .intervention import RULES

            cmd.set_defaults(tick=None)
            source = cmd.add_mutually_exclusive_group()
            source.add_argument("--rule", choices=RULES, default="clearance")
            source.add_argument(
                "--at",
                type=int,
                metavar="0..104",
                help="Override after this many completed 100 ms requests",
            )
        else:
            cmd.add_argument("--tick", type=int, metavar="0..105")
        if action == "run":
            cmd.add_argument("--case", default="005")
            cmd.add_argument("--rig", type=Path)
            cmd.add_argument("--lag-ms", type=int, choices=(0, 100), default=0)
            one = cmd.add_mutually_exclusive_group()
            one.add_argument("--policy", choices=PROGRAMS)
            one.add_argument("--commands", type=Path)
        else:
            cmd.add_argument("project", type=Path)
            cmd.add_argument("--index", type=int, help="Zero-based path index")
        if action == "export":
            cmd.add_argument("--sequence", action="store_true")
            cmd.add_argument("--start", type=int, default=0)
            cmd.add_argument("--stop", type=int, default=MAX_STEPS)
            cmd.add_argument("--stride", type=int, default=1)
    sub(
        "backup",
        "Snapshot the local workspace into a new folder",
        store=True,
        out="required",
    )
    sub(
        "restore",
        "Validate and restore a snapshot to a new workspace",
        store="required",
    ).add_argument("snapshot", type=Path)
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.action == "run" and args.case not in CASES + case_ids(
            workspace(args.workspace)
        ):
            raise ValueError("Unknown CT fixture")
        if args.action == "export":
            check(
                0 <= args.start <= args.stop <= MAX_STEPS
                and 1 <= args.stride <= MAX_STEPS
            )
            if not args.sequence and (args.start, args.stop, args.stride) != (
                0,
                MAX_STEPS,
                1,
            ):
                raise ValueError("Specify --sequence to export a range")
        run(args)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        OverflowError,
        RecursionError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        message = str(exc)
        if message == "Policy input closed before a full reply":
            message += (
                ". Check the robot's stderr and flush each JSON reply with a newline."
            )
        elif (
            args.action == "serve"
            and isinstance(exc, OSError)
            and exc.errno == errno.EADDRINUSE
        ):
            message += (
                ". Use a free --port and a separate --workspace, "
                "or stop your previous server."
            )
        root.error(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
