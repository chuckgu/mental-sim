"""Make and verify an official LeRobotDataset v3.0 in a new local directory.

Run with python -m examples.learning.convert SOURCE DESTINATION. No uploads.
"""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import features as f
from . import records

LOCAL = "local/drillbench-laminotomy-2"
TASK_TEXT = "Inspect the opening, then complete the lamina window or hand over at dura."


def dataset_class():
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_DATASETS_OFFLINE="1"
    )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset


def rgb(png):
    bgr = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (360, 360, 3):
        raise ValueError("Invalid endoscope frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def cohort(src):
    spec = records.read_manifest(src)
    if (
        spec["task"] != f.TASK
        or spec["fps"] != 10
        or spec["image_shape"] != [360, 360, 3]
        or spec["arm"]["rows"] != 50
        or tuple(spec["arm"]["channels"]) != f.CHANNELS
        or not spec["episodes"]
    ):
        raise ValueError("Expected 10 Hz l4-laminotomy/2 demonstrations")
    for name in spec["episodes"]:
        if not records.outcome(src, name).is_file():
            raise ValueError(f"Unfinished demonstration {name}")
    return spec


class Quality:
    """PSNR over all RGB samples, including identical frames."""

    def __init__(self):
        self.error = 0
        self.size = 0
        self.worst = 0

    def add(self, expected, returned):
        if returned.shape != expected.shape or returned.dtype != np.uint8:
            raise ValueError("Decoded image has wrong shape or dtype")
        gap = expected.astype(np.int32) - returned
        self.worst = max(self.worst, int(np.abs(gap).max()))
        self.error += int(np.sum(gap * gap, dtype=np.int64))
        self.size += gap.size

    @property
    def psnr_db(self):
        return (
            "infinite"
            if self.error == 0
            else 10 * math.log10(255**2 * self.size / self.error)
        )


def verify(src, dst):
    """Use LeRobot's own reader. Inspect floats before its float32 tensor transform."""
    spec = cohort(src)
    data = dataset_class()(LOCAL, root=dst, video_backend="pyav")
    if data.meta.info["codebase_version"] != "v3.0" or data.num_episodes != len(
        spec["episodes"]
    ):
        raise ValueError("Wrong format or episode count")
    table = data.hf_dataset.with_format(None)
    quality = Quality()
    index = 0
    for k, name in enumerate(spec["episodes"]):
        for i, (obs, command, png) in enumerate(records.decisions(src, name)):
            row = table[index]
            if (
                row["episode_index"] != k
                or row["frame_index"] != i
                or abs(row["timestamp"] - obs["time_s"]) > 1.0e-4
            ):
                raise ValueError(f"Misaligned observation {name} frame {i}")
            if f.observation(row[f.STATE]) != obs or f.reply(row[f.ACTION]) != command:
                raise ValueError(f"Round trip failed at {name} frame {i}")
            if not np.array_equal(row[f.STATE], f.state(obs)) or not np.array_equal(
                row[f.ACTION], f.action(command)
            ):
                raise ValueError(f"Numeric precision lost at {name} frame {i}")
            quality.add(rgb(png), np.asarray(row[f.CAMERA]))
            index += 1
    if index != len(data) or not index:
        raise ValueError("Wrong frame count")
    if quality.worst:
        raise ValueError(f"Lossless image changed (PSNR {quality.psnr_db} dB)")
    return dict(
        episodes=data.num_episodes,
        frames=index,
        state_max_error=0.0,
        action_max_error=0.0,
        rgb_max_error=quality.worst,
        psnr_db=quality.psnr_db,
    )


def export(src, dst):
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    spec = cohort(src)
    cv2.setNumThreads(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as scratch:
        root = Path(scratch) / "dataset"
        dataset = dataset_class().create(
            repo_id=LOCAL,
            root=root,
            fps=spec["fps"],
            features=f.schema(),
            robot_type="drillbench",
            use_videos=False,
            video_backend="pyav",
        )
        try:
            for i, name in enumerate(spec["episodes"], 1):
                for obs, command, png in records.decisions(src, name):
                    dataset.add_frame(
                        {
                            f.CAMERA: rgb(png),
                            f.STATE: f.state(obs),
                            f.ACTION: f.action(command),
                            "task": TASK_TEXT,
                        }
                    )
                dataset.save_episode()
                print(f"{i}/{len(spec['episodes'])} {name}", flush=True)
        finally:
            dataset.finalize()
        result = verify(src, root)
        # Keep provenance out of model features. The library owns the whole dataset layout.
        proof = dict(
            task=spec["task"],
            policy=spec["policy"],
            key=spec["key"],
            labels=spec["episodes"],
            manifest_sha256=records.hash_file(src / "manifest.json"),
            episodes=[
                records.hash_file(records.episode(src, k)) for k in spec["episodes"]
            ],
            verification=result,
        )
        (root / "verification.json").write_text(json.dumps(proof, indent=2) + "\n")
        root.rename(dst)
    return result


def practice_path(dataset):
    return dataset.with_name(dataset.name + "-practice")


def pair(src, dst, *, check=False):
    """Keep practice out of all training rows, metadata and statistics."""
    op = verify if check else export
    practice = src / "practice"
    if not practice.is_dir():
        return op(src, dst)
    a, b = cohort(src), cohort(practice)
    if (
        b["key"] != records.PRACTICE
        or a["key"] == b["key"]
        or any(a.get(k) != b.get(k) for k in ("task", "policy", "profile"))
    ):
        raise ValueError("Invalid or mismatched practice archive")
    held = practice_path(dst)
    if not check and (held.exists() or dst.exists()):
        raise FileExistsError("Choose new training and practice directories")
    return dict(train=op(src, dst), practice=op(practice, held))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--check", action="store_true", help="Verify an existing conversion")
    args = p.parse_args()
    print(json.dumps(pair(args.source, args.destination, check=args.check), indent=2))


if __name__ == "__main__":
    main()
