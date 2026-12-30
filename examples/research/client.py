"""Standalone experiment client. Use with Python 3.10+ and no simulator imports."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

FORMAT = "drillbench.policy-stream/1"


def drive(command, decide, *, terminal=None):
    """Start the local Studio executable and respond to its observations."""
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        seen = sha256()
        images = 0

        def read(observation=False):
            raw = process.stdout.readline(4 * 1024 * 1024)
            if not raw:
                raise RuntimeError("Studio stopped before the result. See stderr.")
            if not raw.endswith(b"\n"):
                raise ValueError("Truncated or oversized record")
            if observation:
                seen.update(raw)
            return json.loads(raw)

        try:
            hello = read()
            if hello.get("format") != FORMAT or hello.get("type") != "hello":
                raise ValueError("Unsupported stream")
            identifier = 0
            for slot in range(hello["episodes"]):
                for step in range(hello["horizon"] + 1):
                    msg = read(observation=True)
                    obs = msg["obs"]
                    images += int("rgb_png" in obs)
                    if msg["episode"] != slot or obs["step"] != step:
                        raise ValueError("Out-of-order observation")
                    if step == hello["horizon"]:
                        if msg["type"] != "terminal" or not obs["done"]:
                            raise ValueError("Missing final observation")
                        if terminal is not None:
                            terminal(obs)
                        break
                    if (
                        msg["type"] != "observe"
                        or msg["id"] != identifier
                        or obs["done"]
                    ):
                        raise ValueError("Unexpected request")
                    action = decide(obs)
                    if action not in hello["actions"]:
                        raise ValueError("Controller returned an unknown action")
                    payload = json.dumps(dict(id=identifier, request=action))
                    process.stdin.write(payload.encode("utf-8") + b"\n")
                    process.stdin.flush()
                    identifier += 1
            process.stdin.close()
            result = read()
            if (
                result["type"] != "complete"
                or result["requests"] != identifier
                or result["episodes"] != hello["episodes"]
                or result["observations"] != identifier + hello["episodes"]
                or result["images"] != images
                or result["observation_sha256"] != seen.hexdigest()
                or process.stdout.read(1)
                or process.wait() != 0
            ):
                raise ValueError("Incomplete stream")
            return result
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def decide(obs):
    """Replace this function with your local policy. Reset history at step 0."""
    if obs["applied"] == "lift" or obs["queued"] == "lift" or obs["status"] != "ok":
        return "lift"
    v = obs["feed_mm_s"]
    queued = {"drill": v, "fine": 1.0}.get(obs["queued"], 0.0) * 0.1
    z = obs["axis"][2]
    extent = obs["tool_radius_mm"] * math.sqrt(
        1 + (obs["tool_aspect"] ** 2 - 1) * z * z
    )
    gap = obs["commanded_mm"][2] - obs["planned_plane"] - extent - queued * z
    if gap > 0.1 * v * z + 0.45:
        return "drill"
    return "fine" if gap > 0.04 else "lift"


def main():
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Python standard-library client for ./studio stream",
        epilog=(
            "Pass --track quick|stress|precision for submissions or --case 005 "
            "for a replay project. Additional options such as --rgb-every and "
            "--timeout are forwarded to ./studio stream. See ./studio stream --help."
        ),
    )
    parser.add_argument(
        "--studio", type=Path, default=Path(__file__).resolve().parents[2] / "studio"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--receipt", type=Path, help="Also save observation and output hashes"
    )
    args, extra = parser.parse_known_args()
    if args.receipt and (
        args.receipt.exists() or args.receipt.resolve() == args.out.resolve()
    ):
        parser.error("Choose a new receipt path distinct from --out")
    cmd = [str(args.studio.resolve()), "stream", "--out", str(args.out), *extra]
    result = drive(cmd, decide)
    if sha256(args.out.read_bytes()).hexdigest() != result["sha256"]:
        raise RuntimeError("Output did not match the stream receipt")
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(f"{result['episodes']} trials, {result['requests']} requests, {args.out}")


if __name__ == "__main__":
    main()
