"""Synthetic planar coupon for the posterior arch, millimetres and SI loads."""

from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np

from .contact_law import Patch, ball_contact, quadrature, reaction
from .cut import Layer
from .fluted import RATIOS, EDGES, FLUTED, SPACED, spaced
from .material import Composition
from .milling import Mill, POWER_BUDGETS

# The pose lies in the Studio laboratory frame. The material dimensions
# are from a dry-bone and a separate CT study, not a specific subject.
TOP = np.array([-5.0, -8.0, 35.5])
RADIUS = 1.65


def _interval(v, lo, hi):
    return type(v) in (float, int) and lo <= v <= hi


@dataclass(frozen=True, slots=True)
class Lamina:
    thickness: float = 6.0
    shell: float = 1.22
    transition: float = 1 / 3
    fraction: float = 0.24
    net: int | None = None  # which piece of the strut net, or an even mixture

    def __post_init__(self):
        if not (
            _interval(self.thickness, 4.0, 8.0)
            and _interval(self.shell, 0.5, 1.8)
            and _interval(self.transition, 0.1, 0.6)
            and _interval(self.fraction, 0.13, 0.35)
            and 2 * (self.shell + self.transition) < self.thickness
            and (self.net is None or type(self.net) is int and 0 <= self.net < 32)
        ):
            raise ValueError("Invalid lamina geometry or composition")


@dataclass(frozen=True, slots=True)
class Experiment:
    lamina: Lamina = Lamina()
    burr: str = "fluted"
    feed: float = 2.5
    increment: float = 0.75
    width: float = 3.0
    rpm: float | None = None
    power: float = 90.0
    normal_ratio: float | None = None
    edges: int | None = None
    diamond_law: str | None = None
    fluted_law: str | None = None

    def __post_init__(self):
        bulk = self.burr == "fluted"
        tool = Mill.for_stage("bulk" if bulk else "finish")
        if self.rpm is None:
            object.__setattr__(self, "rpm", tool.rpm)
        if bulk:
            if self.diamond_law is not None:
                raise ValueError("A fluted burr cannot use --diamond-law")
            if self.normal_ratio is None:
                object.__setattr__(self, "normal_ratio", tool.normal_ratio)
            if self.edges is None:
                object.__setattr__(self, "edges", tool.edges)
            if self.fluted_law is None:
                object.__setattr__(self, "fluted_law", tool.law)
            valid = (
                self.fluted_law in (FLUTED, SPACED)
                and self.normal_ratio in RATIOS
                and type(self.edges) is int
                and self.edges in EDGES
            )
        else:
            if self.edges is not None or self.normal_ratio is not None:
                raise ValueError("A diamond burr cannot use --edges or --ratio")
            if self.fluted_law is not None:
                raise ValueError("A diamond burr has no flutes")
            if self.diamond_law is None:
                object.__setattr__(self, "diamond_law", tool.law)
            valid = self.diamond_law in ("size:bite", "size-slip:speed")
        if not (
            isinstance(self.lamina, Lamina)
            and self.burr in ("fluted", "diamond")
            and _interval(self.feed, 0.5, 7.0)
            and _interval(self.increment, 0.3, 1.0)
            and _interval(self.width, 0.0, 5.0)
            and _interval(self.rpm, 0.0, 80000.0)
            and self.power in POWER_BUDGETS
            and valid
        ):
            raise ValueError("Invalid experiment")

    def mill(self):
        if self.burr == "fluted":
            m = replace(
                Mill.for_stage("bulk"),
                law=self.fluted_law,
                normal_ratio=self.normal_ratio,
                edges=self.edges,
            )
        else:
            m = replace(Mill.for_stage("finish"), law=self.diamond_law)
        return replace(
            m,
            rpm=self.rpm,
            max_power_w=self.power,
            composition=Composition(trabecular=self.lamina.fraction),
        )

    @property
    def version(self):
        """1 is an even mixture under the first force law, anything newer is 2."""
        return 1 if self.lamina.net is None and self.fluted_law != SPACED else 2

    @property
    def passes(self):
        t = self.lamina.thickness
        return max(math.ceil(t), min(math.floor(t / 0.3), round(t / self.increment)))

    @property
    def layer_mm(self):
        return self.lamina.thickness / self.passes


PRESETS = {
    "sweep": Experiment(),
    "narrow": Experiment(width=0.0),
    "forced": Experiment(feed=7.0, rpm=20000.0, power=60.0, increment=1.0),
    "locked": Experiment(rpm=0.0, feed=7.0, increment=1.0),
}


def specimen(case, h=1 / 3):
    from .milling import CuttingGrid

    if not _interval(h, 0.1, 0.5):
        raise ValueError("Unsupported pitch")
    sample = case.lamina
    if type(sample) is not Lamina:
        from .wedge import Wedge, specimen as wedge_specimen

        if isinstance(sample, Wedge):
            return wedge_specimen(case, h)
    n = math.ceil(5.0 / h)
    nx = math.ceil(4.0 / h)
    a = np.arange(-nx - 2, nx + 3)
    b = np.arange(-n - 2, n + 3)
    nz = round(sample.thickness / h)
    z = (np.arange(-nz - 2, 3) + 0.5) * h
    shape = (len(a), len(b), len(z))
    inside = (
        (np.abs(a[:, None, None]) <= nx)
        & (np.abs(b[None, :, None]) <= n)
        & (z < 0.0)
        & (z >= -nz * h)
    )
    depth = np.minimum(-z, z + nz * h)
    layers = np.where(
        depth < sample.shell,
        Layer.CORTEX,
        np.where(
            depth < sample.shell + sample.transition, Layer.TRANSITION, Layer.TRABECULAR
        ),
    )
    mill = case.mill()
    share = None
    if sample.net is not None:
        from .struts import mineral

        share = mineral(sample, (a * h, b * h, z), nz * h, mill.composition.cortex)
    grid = CuttingGrid(
        (a * h + TOP[0], b * h + TOP[1], z + TOP[2]),
        inside.astype("f"),
        np.broadcast_to(layers, shape).astype("u1"),
        mill,
        mineral=share,
    )
    return grid


def normal_sweep(tool, layer, feed, *, tilt=90.0, previous=False):
    """Steady analytic reference for a pass in a new or previously swept slot."""
    r = tool.radius
    if not 0 < layer <= r or not feed > 0 or tool.rpm <= 0:
        raise ValueError("Invalid engagement")
    if not previous:
        return reaction(
            ball_contact(
                r,
                layer,
                feed,
                tool.rpm,
                tool.edges,
                tilt_deg=tilt,
                spin=-1,
                order=96,
                passing=spaced if tool.law == SPACED else None,
            ),
            tool.coefficients,
        )
    # At a transverse coordinate x the last pass exposed a cylindrical
    # surface. Integrate the material band from its floor down to the new
    # floor. In (x, polar angle about x) coordinates dA=R dx dtheta.
    nodes, weights = quadrature(96)
    x = (2 * nodes - 1) * r
    arc = np.sqrt(r * r - x * x)
    stop = np.arccos(np.clip(1.0 - layer / arc, -1.0, 1.0))
    theta = stop[:, None] * nodes
    area = 2 * r * r * stop[:, None] * np.outer(weights, weights)
    outward = (
        np.stack(
            [
                np.broadcast_to(x[:, None], theta.shape),
                arc[:, None] * np.sin(theta),
                -arc[:, None] * np.cos(theta),
            ],
            axis=-1,
        ).reshape(-1, 3)
        / r
    )
    a = math.radians(tilt)
    axis = np.array([-math.cos(a), 0.0, -math.sin(a)])
    tangent = np.cross(axis, outward)
    norm = np.linalg.norm(tangent, axis=1)
    omega = math.tau * tool.rpm / 60.0
    velocity = np.array([0.0, feed, 0.0])
    approach = outward @ velocity
    patch = Patch(
        area.ravel(),
        outward,
        tangent / norm[:, None],
        norm * r,
        norm * r * omega * 0.001,
        approach * 60000.0 / (tool.rpm * tool.flutes(norm * r)),
        area.ravel() * approach,
        velocity,
        omega,
    )
    return reaction(patch, tool.coefficients)


def _limits(peak):
    # Experimental policy thresholds, not tissue injury or hardware limits.
    alarm = math.ceil(1.25 * peak * 4) / 4
    return alarm, 2.0 * alarm


@lru_cache(maxsize=2)
def entry_limit(law=FLUTED):
    """Axial feed at 1 mm/s anywhere up to full hemisphere engagement."""
    ref = Mill.for_stage("bulk")
    passing = spaced if law == SPACED else None
    peak = 0.0
    for z in EDGES:
        for rpm in (60000.0, 80000.0):
            patch = ball_contact(
                ref.radius,
                ref.radius,
                1.0,
                rpm,
                z,
                plunge=True,
                order=96,
                passing=passing,
            )
            for k in RATIOS:
                tool = replace(ref, law=law, normal_ratio=k, edges=z, rpm=rpm)
                peak = max(
                    peak, math.hypot(*reaction(patch, tool.coefficients).force_n)
                )
    return _limits(peak)


@lru_cache(maxsize=64)
def alarm_and_limit(layer, law=FLUTED):
    if not 0.3 - 1.0e-8 <= layer <= 1.0 + 1.0e-8:
        raise ValueError("Outside the layer study")
    # The front and the previous groove can each be half a nominal
    # cell away from the continuous profile. Keep the guard fixed on refinement.
    engagement = layer + 1 / 3
    ref = Mill.for_stage("bulk")
    peak = 0.0
    for z in EDGES:
        for k in RATIOS:
            for rpm in (60000.0, 80000.0):
                for repeated in (False, True):
                    r = normal_sweep(
                        replace(ref, law=law, normal_ratio=k, edges=z, rpm=rpm),
                        engagement,
                        3.0,
                        previous=repeated,
                    )
                    peak = max(peak, math.hypot(*r.force_n))
    return _limits(peak)
