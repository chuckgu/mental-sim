"""Generate a public training cohort with the ranked-round sampler.

Only the simulator receives a case. A teacher is given the same observations as
an external policy. Its notes, the referee's trace and case parameters never
enter the observation or command. The draw is reproducible from the public key.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import cv2 as cv
import numpy as np

from drillbench.studio import laminotomy_stream as wire
from drillbench.studio.laminotomies import begin, TASKS
from drillbench.studio.laminotomy import Report, SAMPLES
from examples.learning import records

from . import laminotomy_exam as exam
from . import laminotomy_outside as outside
from . import laminotomy_study as study


KEY = "drillbench-train/1"
PUBLISHED = Path(__file__).resolve().parents[2] / "benchmarks"


def identity(case):
    """Replaying the same patient with new sensor noise or phase is still a repeat."""
    values = asdict(case) if is_dataclass(case) else dict(case)
    for nuisance in ("seed", "offset_ms"):
        values.pop(nuisance, None)
    return records.dump(values)


def training(task, n, *, published=PUBLISHED):
    if n < 1:
        raise ValueError("Choose a positive number of patients")
    reserved = {
        identity(case)
        for draw in (outside.practice, study.cases)
        for _, case in draw(task)
    }
    # An unopened notice discloses no cases. Never load a private key. Recheck
    # each opened round published alongside the benchmark on every invocation.
    for path in sorted(published.glob("round*.json")):
        public = json.loads(path.read_text())
        if public.get("task") == task:
            reserved.update(identity(c) for c in public.get("cases", {}).values())
    cases = {}
    for label, case in exam.patients(task, n, KEY):
        key = identity(case)
        if key in reserved:
            raise ValueError("Training overlap with another trial or a reserved case")
        reserved.add(key)
        cases["d" + label[1:]] = case
    return cases


def teacher(task, name):
    choices = study.policies(task)
    choices.pop("oracle", None)
    if name not in choices:
        raise ValueError(f"Choose a demonstration policy from {', '.join(choices)}")
    return choices[name](None)


def manifest(task, policy, labels, profile):
    return dict(
        format=records.FORMAT,
        task=task,
        policy=policy,
        key=KEY,
        episodes=list(labels),
        fps=10,
        image_shape=[wire.WIDTH, wire.WIDTH, 3],
        arm=dict(channels=list(TASKS[task].channels), rows=SAMPLES, step_s=0.002),
        plan=asdict(TASKS[task].plan),
        camera=wire.CAMERA,
        profile=profile,
    )


def action(command):
    if isinstance(command, Report):
        return dict(report=asdict(command))
    arm = {k: getattr(command.arm, k) for k in wire.ARM}
    for field in wire.RIDE:
        if hasattr(command.arm, field):
            arm[field] = getattr(command.arm, field)
    water = {k: getattr(command.water, k) for k in wire.WATER}
    more = {"wax": command.wax} if hasattr(command, "wax") else {}
    return dict(arm=arm, water=water, **more)


def record(folder, label, env, policy):
    count, obs = 0, env.observe()
    with records.writer(folder, label) as add:
        while not env.done:
            rgb = obs.image
            if rgb.dtype != np.uint8 or rgb.shape != (wire.WIDTH, wire.WIDTH, 3):
                raise ValueError("Expected a full RGB endoscope observation")
            ok, encoded = cv.imencode(".png", rgb[..., ::-1])
            if not ok:
                raise ValueError("Could not encode observation")
            command = policy(obs)
            add(wire.signals(obs), action(command), encoded.tobytes())
            count += 1
            obs = env.step(command)
        result = env.result()
    separate = {
        k: result[k]
        for k in ("end", "time_s", "verdict", "success", "harm", "directives")
    }
    return records.receipt(folder, label, count, separate)


def _run(folder, label, case, task, policy):
    cv.setNumThreads(1)
    return record(folder, label, begin(case), teacher(task, policy))


def partitions(folder, task, patients, with_practice):
    draws = [(folder, KEY, training(task, patients))]
    if with_practice:
        draws.append(
            (folder / "practice", records.PRACTICE, dict(outside.practice(task)))
        )
    return draws


def generate(folder, task, policy, patients, workers, *, with_practice=False):
    if workers < 1:
        raise ValueError("Choose a positive number of workers")
    teacher(task, policy)
    draws = partitions(folder, task, patients, with_practice)
    from drillbench.engine import wp

    if not wp.get_device().is_cuda:
        raise RuntimeError("Recording new episodes requires a CUDA simulator host")
    profile = study.profile(task)
    pending = []
    total = 0
    for destination, key, cases in draws:
        spec = manifest(task, policy, cases, profile)
        spec["key"] = key
        # The draw has its own source file outside the task profile.
        draw = records.dump({k: asdict(c) for k, c in cases.items()})
        spec["draw_sha256"] = sha256(draw.encode()).hexdigest()
        records.prepare(destination, spec)
        remaining = [
            (destination, k, c)
            for k, c in cases.items()
            if not records.finished(destination, k)
        ]
        pending.extend(remaining)
        total += len(cases)
        print(
            f"{task} {policy} on {key}: {len(cases) - len(remaining)}/{len(cases)} ready",
            flush=True,
        )
    done = total - len(pending)
    if not pending:
        return
    with ProcessPoolExecutor(
        min(workers, len(pending)), mp_context=get_context("spawn")
    ) as pool:
        jobs = [pool.submit(_run, dest, k, c, task, policy) for dest, k, c in pending]
        for job in as_completed(jobs):
            result = job.result()
            done += 1
            print(
                f"{done}/{total} {result['episode']} {result['decisions']} decisions "
                f"{result['verdict']}",
                flush=True,
            )
