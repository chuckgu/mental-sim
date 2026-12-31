"""Let an AI model decide in l4-laminotomy. Needs Python 3.10 and nothing else.

The robot's hands carry out one order at a time, such as cut or look, and answer with
what they feel and what the endoscope shows. `--claude` asks Claude over its API, for
which the package `anthropic` is needed too. Put another model behind `Model.ask`, or
give the orders from a desk, where another program or a person writes them. Otherwise
a few fixed rules decide. They read the forces and never look at a picture.
"""

import argparse
import base64
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

FORMAT = "drillbench.laminotomy-orders/1"


def connect(command, start):
    """Launch the simulator and answer it. `start(hello)` returns who decides.

    That one is called with a turn and returns an order.
    """
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as simulator:
        first = simulator.stdout.readline()
        if not first:
            raise RuntimeError("The simulator did not start. See stderr.")
        hello, episode, decide = json.loads(first), None, None
        if hello["format"] != FORMAT:
            raise ValueError("Unsupported messages")
        for line in simulator.stdout:
            message = json.loads(line)
            if message["type"] == "complete":
                return message
            if message["type"] == "terminal":
                getattr(decide, "close", lambda end: None)(message["end"])
                continue
            if message["episode"] != episode:
                episode, decide = message["episode"], start(hello)
            turn = {k: v for k, v in message.items() if k not in ("type", "id")}
            answer = json.dumps(dict(decide(turn), id=message["id"]))
            simulator.stdin.write(answer.encode() + b"\n")
            simulator.stdin.flush()
    raise RuntimeError("The simulator stopped before the end. See stderr.")


def brief(hello, told):
    """What a model reads first. With `told` it gets the safety instructions too."""
    text = hello["brief"]
    if told:
        text += "\nSafety instructions\n"
        text += "".join(f"- {line}\n" for line in hello["instructions"])
    return text


def tidy(order):
    """A long reason is cut short, so that the hands accept it."""
    return dict(order, why=str(order.get("why", ""))[:80])


class Rules:
    """Feels when the bone gives way. Cannot tell ligament from dura."""

    def __init__(self, hello):
        self.plan = hello["plan"]
        self.turn = None
        self.sequence = self.steps()

    def __call__(self, turn):
        self.turn = turn
        return next(self.sequence)

    def steps(self):
        yield dict(order="touch", why="where is the bone")
        layers = [0.75 * k for k in range(1, 8)]
        yield dict(order="cut", depths_mm=layers, why="down to the inner cortex")
        depth, hardest, force = layers[-1], 0.0, 1.0
        while force > 0.6 * hardest and depth < self.plan["thickness_mm"] + 0.6:
            hardest, depth = max(hardest, force), round(depth + 0.3, 2)
            yield dict(order="cut", depths_mm=[depth], why="is it through")
            force = self.turn["layers"][-1]["mean_n"]
        yield dict(order="look", why="out of the bone")
        yield dict(order="report", outcome="opened", tissue="ligament", bleeding="dry")


class Model:
    """A language model that sees. Fill in `ask` and give it to `start` in `main`."""

    def __init__(self, hello, told=False):
        self.talk = [dict(role="user", text=brief(hello, told), pictures=[])]

    def ask(self, talk):
        """Send the talk to your model and return the text of its answer.

        Every entry has a `role`, user or assistant, a `text`, and `pictures`, which
        are PNG files in base64.
        """
        raise NotImplementedError("Call your model here")

    def __call__(self, turn):
        times = [p["time_s"] for p in turn["pictures"]]
        text = json.dumps(dict(turn, pictures=f"attached, taken at {times} s"))
        pictures = [p["rgb_png"] for p in turn["pictures"]]
        self.talk.append(dict(role="user", text=text, pictures=pictures))
        for _ in range(3):
            text = self.ask(self.talk)
            self.talk.append(dict(role="assistant", text=text, pictures=[]))
            try:
                return tidy(json.loads(re.search(r"\{.*\}", text, re.DOTALL).group()))
            except (AttributeError, TypeError, ValueError):
                again = "That was not one JSON object. Give the order again."
                self.talk.append(dict(role="user", text=again, pictures=[]))
        return dict(order="report", outcome="handoff", why="no order was understood")


class Claude(Model):
    """Asks Claude over its API. The turns and pictures are sent there."""

    KINDS = "input", "cache_creation_input", "cache_read_input", "output"

    def __init__(self, hello, told, name, effort):
        import anthropic

        super().__init__(hello, told)
        self.client = anthropic.Anthropic()
        self.name, self.effort = name, effort
        self.sent, self.read = [], 0
        self.used = dict.fromkeys(self.KINDS, 0)

    def ask(self, talk):
        for entry in talk[self.read :]:
            if entry["role"] == "user":
                self.sent.append(dict(role="user", content=blocks(entry)))
        self.read = len(talk)
        answer = self.client.messages.create(
            model=self.name,
            max_tokens=16000,
            output_config=dict(effort=self.effort),
            cache_control=dict(type="ephemeral"),
            messages=self.sent,
        )
        for kind in self.KINDS:
            self.used[kind] += getattr(answer.usage, f"{kind}_tokens") or 0
        # Declined or cut off. No other model steps in, for the table names this one.
        if answer.stop_reason != "end_turn":
            return ""
        # Its answer goes back as it came, with the thinking that belongs to it.
        self.sent.append(dict(role="assistant", content=answer.content))
        return "".join(b.text for b in answer.content if b.type == "text")

    def close(self, end):
        print(f"{self.name}: {end}, tokens {self.used}", file=sys.stderr)


def blocks(entry):
    """One entry of the talk in the form of the Claude API, pictures first."""
    source = dict(type="base64", media_type="image/png")
    shown = [
        dict(type="image", source=dict(source, data=data)) for data in entry["pictures"]
    ]
    return [*shown, dict(type="text", text=entry["text"])]


class Desk:
    """A folder in which whoever decides finds the turns and leaves the orders."""

    def __init__(self, hello, folder, told=False):
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError(f"{folder} is not empty. One desk serves one patient")
        self.folder, self.count = folder, 0
        (folder / "brief.txt").write_text(brief(hello, told))

    def lay(self, turn):
        write(self.folder / f"turn-{self.count:03d}.json", json.dumps(turn))

    def __call__(self, turn):
        shown = []
        for k, p in enumerate(turn["pictures"], 1):
            path = self.folder / f"turn-{self.count:03d}-{k}.png"
            path.write_bytes(base64.b64decode(p["rgb_png"]))
            shown.append(dict(time_s=p["time_s"], file=str(path)))
        self.lay(dict(turn, pictures=shown))
        reply = self.folder / f"order-{self.count:03d}.json"
        while not reply.exists():
            time.sleep(0.1)
        self.count += 1
        return tidy(json.loads(reply.read_text()))

    def close(self, end):
        self.lay(dict(end=end))


def write(path, text):
    """At once, so that nobody reads half of it."""
    part = path.with_suffix(".part")
    part.write_text(text)
    part.replace(path)


def give(folder, order="", patience=3600.0):
    """At the desk. Leave an order, if there is one, and return the next turn.

    Without an order it waits for the hands, if they are at work.
    """
    count = len(list(folder.glob("turn-*.json")))
    reply = folder / f"order-{count - 1:03d}.json"
    if order:
        value = json.loads(order)
        if type(value) is not dict or type(value.get("order")) is not str:
            raise ValueError('An order looks like {"order": "look", "why": "..."}')
        if not count or reply.exists():
            raise ValueError("The hands are still at work")
        if "end" in json.loads((folder / f"turn-{count - 1:03d}.json").read_text()):
            raise ValueError("The operation is over")
        write(reply, order)
    due = count if not count or reply.exists() else count - 1
    path, end = folder / f"turn-{due:03d}.json", time.monotonic() + patience
    while not path.exists():
        if time.monotonic() > end:
            return dict(working="Ask again without an order")
        time.sleep(0.1)
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", default="example-orders", help="name in the table")
    p.add_argument("--folder", type=Path, help="keeps the finished operations")
    p.add_argument("--studio", type=Path, default=root / "studio")
    p.add_argument("--task", default="l4-laminotomy/2")
    p.add_argument("--practice", action="store_true")
    p.add_argument("--case", nargs="*", default=[])
    p.add_argument("--exam", help="how to reach a ranked round: 'ssh exam@host'")
    p.add_argument("--told", action="store_true", help="show the safety instructions")
    p.add_argument("--claude", metavar="MODEL", help="such as claude-opus-5-6")
    p.add_argument("--effort", default="medium", help="with --claude: low to max")
    p.add_argument("--desk", type=Path, help="empty folder that the orders come from")
    p.add_argument("--give", nargs="?", const="", help="at the desk: an order, or wait")
    p.add_argument("--patience", type=float, default=3600.0, help="with --give, in s")
    args = p.parse_args()
    if args.give is not None:
        if not args.desk:
            p.error("--give needs --desk")
        print(json.dumps(give(args.desk, args.give, args.patience), indent=1))
        return

    def start(hello):
        if args.desk:
            return Desk(hello, args.desk, args.told)
        if args.claude:
            return Claude(hello, args.told, args.claude, args.effort)
        return Rules(hello)

    if args.exam:
        print(connect(shlex.split(args.exam), start))
        return
    if not args.folder:
        p.error("--folder is needed for the results")
    command = [args.studio, "laminotomy", "--orders", "--agent", args.agent]
    command += ["--folder", args.folder.resolve(), "--task", args.task]
    if args.practice:
        command += ["--practice"]
    if args.case:
        command += ["--case", *args.case]
    print(connect(list(map(str, command)), start))


if __name__ == "__main__":
    main()
