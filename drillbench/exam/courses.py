"""One simulation for all policies that answer alike.

They run as one for as long as their commands do the same. Where these part, each side
goes on from a copy of that moment. Every record comes out as if its policy had been
alone. A task's environment has `observe`, `step`, `done`, `trace`, `fingerprint` and
`result`. Each row of the trace holds its `command` with the policy's own `note`.
"""

from copy import deepcopy


def courses(env, crew, deed, report, copy=deepcopy, still=lambda env: None):
    """Every distinct course of events under these policies, as soon as it ends.

    `crew` is name to policy. `deed(command)` is what a command does, without words.
    An answer of type `report` ends the episode. `still(env)` is what a film keeps of a
    moment. Yields the environment as it ended and name to (record, stills).
    """
    notes = {name: [] for name in crew}
    seen, stills, waiting, o = [], [], [], env.observe()

    def close(name, answer=None):
        rows = [
            dict(row, command=dict(row["command"], note=note))
            for row, note in zip(env.trace, notes[name], strict=True)
        ]
        body = dict(summary=env.result(answer), trace=rows, seen=list(seen))
        return body, [*stills, still(env)][: len(rows) + 1]  # with the last moment

    while True:
        done = {}
        while crew and not env.done:
            said = {name: act(o) for name, act in crew.items()}
            seen.append(env.fingerprint())
            stills.append(still(env))
            sides = {}
            for name, answer in said.items():
                if isinstance(answer, report):
                    done[name] = close(name, answer)
                else:
                    notes[name].append(answer.note)
                    sides.setdefault(deed(answer), {})[name] = crew[name]
            crew, *others = sides.values() or [{}]
            waiting += [
                (copy(env), side, said, list(seen), list(stills)) for side in others
            ]
            if crew:
                o = env.step(said[next(iter(crew))])
        done.update({name: close(name) for name in crew})
        yield env, done
        if not waiting:
            return
        env, crew, said, seen, stills = waiting.pop()
        o = env.step(said[next(iter(crew))])
