"""Sealed rounds whose published table can be judged again line by line, and the steps of
`./studio exam` for them."""

from contextlib import redirect_stdout
import json
import re
import sys

from . import rounds

NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")


def named(agent, taken):
    """Raises an error unless an outside policy may be called so."""
    if not NAME.fullmatch(agent):
        raise ValueError(
            "--agent needs 1 to 40 lowercase letters, digits, . _ or -. "
            "Start with a letter or digit, e.g. lab-v1."
        )
    if agent in taken:
        raise ValueError(
            f"{agent} is a reference policy. Choose another --agent, e.g. lab-v1."
        )


class Round(rounds.Round):
    """Each line of the table holds what its verdict follows from."""

    ends = "report", "time_limit"  # without harm no episode ends otherwise

    @classmethod
    def judge(cls, task, line):
        """The verdict again. An invalid report raises ValueError."""
        raise NotImplementedError

    @classmethod
    def check(cls, body, folder=None):
        rules = cls.task_for(body["task"])
        if not 2 <= body["patients"] <= rules.maximum:
            raise ValueError("Patient count is outside the announced task limits")
        if body["plan"] != json.loads(json.dumps(rules.plan)):
            raise ValueError("This is not the announced plan")
        for line in body["episodes"]:
            if not NAME.fullmatch(line["policy"]):
                raise ValueError("Invalid policy name")
            if (line["end"] == "report") != (line["report"] is not None):
                raise ValueError("The end reason and report disagree")
            judged = cls.judge(body["task"], line)
            if line["end"] not in cls.ends and not judged["harm"]:
                raise ValueError("Unknown end reason for a completed attempt")
            if any(line[k] != v for k, v in judged.items()):
                raise ValueError(
                    f"{line['case']}-{line['policy']} has a different verdict"
                )
        met = super().check(body, folder)
        if rules.summarise(body["episodes"], body["cases"]) != body["policies"]:
            raise ValueError("The per-policy totals do not match the episodes")
        return met


def hold(args, Round, again):
    """One step of a round. `Round` is the one of this task, and `again` repeats one of
    its episodes. While a policy talks, only messages go to standard output."""
    if args.orders:
        raise ValueError("This task accepts commands, not --orders")
    home = args.folder
    if args.step == "new":
        notice = Round.new(home, args.task, args.patients, args.word_from)
        print(json.dumps(notice, indent=1))
        print(f"Publish notice.json only. Keep {home / 'key.txt'} private.")
    elif args.step == "check":
        if home.is_dir():
            path = next(home.glob("round.*.json"), None)
            if path is None:
                raise ValueError("Open the round before checking it")
        else:
            path, home = home, None
        body = json.loads(path.read_text())
        met = Round.check(body, home)
        for name in args.again:
            again(body, home or path.parent, name)
            print(f"{name}: computed again, the same")
        print(rounds.markdown(body["standings"], body["patients"]))
        print(f"{met} meetings. Key, patients, verdicts and ranking fit together.")
        print(f"The seal announced on {body['drawn']} must have been {body['seal']}")
        if "referee" in body:
            same = Round.task_for(body["task"]).referee() == body["referee"]
            print("It covers the code." + " This program is another one." * (not same))
        if body["word"]:
            print(f"{body['word']} must be what this gave: {body['word_from']}")
    else:
        play = Round(home)
        if args.step == "run":
            if not args.agent:
                raise ValueError("Name the policy with --agent")
            output = sys.stdout.buffer
            with redirect_stdout(sys.stderr):
                play.play(
                    args.agent,
                    fd=sys.stdin.fileno(),
                    output=output,
                    timeout=60.0 if args.timeout is None else args.timeout,
                )
        elif args.step == "mix":
            play.mix(args.word)
        elif args.step == "open":
            print(play.open())
        else:
            if args.step == "compare":
                for _ in play.compare(args.policy, args.workers):
                    pass
            print(rounds.markdown(play.ranking(), play.n))
