"""Share only identical actions. Copy the CPU arm before policies disagree."""

from collections import defaultdict

from drillbench.studio import dry_lamina as ct, laminotomy_four as four
from drillbench.studio.branch import Moment
from . import dry_shapes


def command_id(a):
    if not isinstance(a, four.Motion):
        return a
    goal = tuple(a.target_mm) if a.target_mm is not None else None
    return goal, a.speed_mm_s, a.rpm, a.follow, a.bone_mm


def _play(env, agents, o):
    # Each policy has its own generator and sees only its own observations.
    # A branch never returns to another policy's generator.
    while not env.done:
        groups = defaultdict(dict)
        actions = {}
        for rule, policy in agents.items():
            action = policy(o)
            token = command_id(action)
            groups[token][rule] = policy
            actions[token] = action
        if len(groups) == 1:
            o = env.step(action)
            continue
        here = Moment(env)
        results = {}
        for i, (token, subgroup) in enumerate(groups.items()):
            if i:
                here.back()
            results.update(_play(env, subgroup, env.step(actions[token])))
        return results
    return {rule: env.result() for rule in agents}


def paired(specimen, name, lens, rules):
    if not rules or len(set(rules)) != len(rules):
        raise ValueError("Expected distinct opening rules")
    env = ct.Lamina(specimen, lens=lens)
    agents = {
        key: dry_shapes.policy(name, specimen.reading, rule=key, lens=lens)
        for key in rules
    }
    return _play(env, agents, env.observe())
