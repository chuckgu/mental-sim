"""Smallest value of a function that is rough and has no slope, by CMA-ES.

Covariance matrix adaptation as in Hansen's tutorial (arXiv:1604.00772), plain form.
"""

import numpy as np


def smallest(cost, start, spread, *, count, rounds, seed, least=0.01, bound=None):
    """`cost` takes many places at once, one per row.

    Stops after `rounds`, or when the spread falls below `least` in every direction.
    Returns the middle of the last round and the best place that was tried.
    """
    draw = np.random.default_rng(seed)
    middle = np.array(start, float)
    n, keep = len(middle), count // 2
    share = np.log(keep + 0.5) - np.log(np.arange(1, keep + 1))
    share /= share.sum()
    mass = 1.0 / (share @ share)
    c_step = (mass + 2) / (n + mass + 5)
    damp = 1 + c_step + 2 * max(0.0, np.sqrt((mass - 1) / (n + 1)) - 1)
    c_path = (4 + mass / n) / (n + 4 + 2 * mass / n)
    c_one = 2 / ((n + 1.3) ** 2 + mass)
    c_many = min(1 - c_one, 2 * (mass - 2 + 1 / mass) / ((n + 2) ** 2 + mass))
    usual = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    step_path, path, shape = np.zeros(n), np.zeros(n), np.eye(n)
    best = np.inf, middle
    for turn in range(1, rounds + 1):
        size, axes = np.linalg.eigh(shape)
        size = np.sqrt(np.maximum(size, 1.0e-20))
        ways = draw.normal(size=(count, n)) * size @ axes.T
        places = middle + spread * ways
        if bound is not None:
            places = np.clip(places, -bound, bound)
            ways = (places - middle) / spread
        values = np.asarray(cost(places))
        order = np.argsort(values, kind="stable")[:keep]
        if values[order[0]] < best[0]:
            best = float(values[order[0]]), places[order[0]].copy()
        way = share @ ways[order]
        middle = middle + spread * way
        white = axes @ (axes.T @ way / size)
        step_path *= 1 - c_step
        step_path += np.sqrt(c_step * (2 - c_step) * mass) * white
        fade = np.sqrt(1 - (1 - c_step) ** (2 * turn))
        calm = np.linalg.norm(step_path) / fade < (1.4 + 2 / (n + 1)) * usual
        path = (1 - c_path) * path
        path += calm * np.sqrt(c_path * (2 - c_path) * mass) * way
        late = (1 - calm) * c_path * (2 - c_path)
        shape = (
            (1 - c_one - c_many) * shape
            + c_one * (np.outer(path, path) + late * shape)
            + c_many * (ways[order].T * share) @ ways[order]
        )
        spread *= np.exp(c_step / damp * (np.linalg.norm(step_path) / usual - 1))
        if spread * size.max() < least:
            break
    return middle, best
