"""Live cut with implicit tool loads and a moving, fully wetted lower boundary."""

from dataclasses import replace
import math
import numpy as np

from . import live, bleed
from .blood_optics import observe
from .cannula import Roof
from .capacity import Inlet, Packing
from .flex_drive import attach
from .flex_window import Deep
from .mixture import Mixture
from .particles import Particles
from .visibility import FACTOR


class Run(live.LiveRun):
    def __init__(self, machine, *, window, **settings):
        self.window = window
        self.points = window.body.rest
        self.pending = {}
        self.changed = 0
        self.peak_cells = 0
        self.mouth_error_mm = 0.0
        self._wet_pose = None
        self._expected = None
        self._preview = None
        super().__init__(machine, **settings)
        machine.world.drive.record = self._accepted

    def _timeline(self):
        # The ordinary bath constructs a +/-8 mm chamber. Allocate the
        # deeper buffers here, before ChamberRun binds and captures its
        # pressure flow, blood, packing and optics. No existing task changes.
        super()._timeline()
        r = self.resolution
        box = Deep(r.pitch)
        g = self.machine.world.grid
        self.fluid = f = Mixture(box, device=self.fluid.device)
        self.cloud = p = Particles(f, self.source, parent_h=g.h)
        self.inlet = Inlet(f)
        p.kind = self.inlet.space
        self.packing = Packing(p, r.fill, exponent=r.hindered_n)
        self.mapping = box.index_map(g)
        self.soft, room = self.window.masks(box)
        self.original = self.soft
        self.inlet.room.assign(room.astype(np.int32))

    def _stock(self, tick):
        return super()._stock(tick) | self.soft

    def _refresh(self):
        super()._refresh()
        f = self.fluid
        key = (id(self.points), self.motion.mouth)
        if self._wet_pose != key:
            self.influence = self.window.influence(self.motion.mouth, self.points)
            self._wet_pose = key
        # Restrict the raster capacity by the continuous opening at the
        # same mouth. Never impose a sink if it has no connected faces.
        n = f.areas[0]
        self.raster_open = float(f.areas[3] / n) if n else 0.0
        f.open_fraction = min(self.raster_open, self.influence.open_fraction)

    def _accepted(self, time_s, trial):
        if self._preview is not None:
            self._expected = self._preview
        if trial is not None:
            self.pending[round(time_s * 1e6)] = trial.x

    def extend(self, part):
        super().extend(part)
        if self.pending:
            self.events = np.union1d(
                self.events, np.array(list(self.pending), np.int64)
            )

    def _step_tube(self, stop):
        stop = super()._step_tube(stop)
        # Same accepted interval as the tube. Never use the last shape
        # from the arm batch for earlier intervals of the fluid.
        if stop in self.pending:
            self.points = self.pending.pop(stop)
            solid, room = self.window.masks(self.fluid.box, self.points)
            if not np.array_equal(self.soft, solid):
                self.soft = solid
                self.changed += 1
                self.peak_cells = max(
                    self.peak_cells, int(np.count_nonzero(solid ^ self.original))
                )
                self.inlet.room.assign(room.astype(np.int32))
                self.stamp = None
        return stop

    def _forecast(self, time_s, dt, a, b):
        # A provisional translation uses exactly the same uncut roof and
        # moving shaft as the subsequent Path. Keep retries side-effect free.
        p = replace(self._expected)
        p.move(dt, self._goal, a, b, self._roof)
        self._preview = p
        return p.mouth

    def couple(self, command):
        d = self.machine.world.drive
        goal = command.mouth_mm
        d.applied = None
        self._goal = goal
        self._preview = None
        # Far from the floor the stock and shaft are still checked by Path.
        # A 100 ms batch is allowed only when no suction load can reach it.
        m = self.motion
        if min(m.mouth[2], goal[2]) > self.points[:, 2].max() + 0.5:
            self._expected = None
            d.mouth_at = lambda *args: m.mouth
            return False
        self._roof = Roof(d.grid, self.tape.solid(self.tick(), fluid=True))
        self._expected = replace(m.tool)
        d.mouth_at = self._forecast
        # Explicit hydraulic traction from the last accepted wet geometry,
        # before either the shaft or lip advances. Only obstruction by tissue
        # is assigned to its nodes. Pressure is gauge pressure in mmHg.
        if command.valve and self.influence.open_fraction < 1.0:
            f = self.fluid
            tube = f.circuit.tube
            dp = f.pressure - command.vacuum_mmhg
            s = f.open_fraction
            rate = tube.flow(dp, s)
            seal = tube.load_mn(dp, rate, s)
            d.applied = self.influence.load(seal, s)
        return True

    def confirm(self):
        if self.failure:
            return
        if self.pending or self.elapsed_us != self.machine.elapsed_us:
            raise RuntimeError("Mismatched fluid and mechanical clocks")
        if self._expected is not None:
            err = math.dist(self.motion.mouth, self._expected.mouth)
            self.mouth_error_mm = max(self.mouth_error_mm, err)
            if err > 1.0e-8:
                raise RuntimeError(
                    f"Tube preview missed the accepted position by {err} mm"
                )


class Entry(live.Entry):
    """10 Hz commands. Close the suction loop at the mechanical period."""

    def __init__(self, machine, *, window, **settings):
        attach(machine.world, window.body)
        super().__init__(machine, window=window, build=Run, **settings)

    def drive_until(self, stop_us, command, motion):
        b = self.bath
        if (
            self.done
            or not isinstance(command, bleed.Control)
            or command.drill_stop
            or command.hemostasis
            or not b.elapsed_us < stop_us <= b.total
        ):
            raise ValueError("Invalid motion or water command")
        dt = round(self.machine.world.dt * 1.0e6)
        if (stop_us - b.elapsed_us) % dt:
            raise ValueError("End on a mechanical tick")
        if isinstance(motion, live.Motion):
            motion = motion(self.machine.world)
        blind = self.reading.field.combined[bleed.GREEN] < bleed.BLIND
        while b.elapsed_us < stop_us and not b.failure:
            near = b.couple(command)
            end = min(stop_us, b.elapsed_us + dt) if near else stop_us
            b.extend(self.machine.run(end, motion))
            b.advance(end / 1e6, command, blind=blind)
            b.confirm()
        self.action = command
        depth = (
            (
                self.machine.world.case.lamina.thickness
                - self.machine.world.case.lamina.shell
            )
            if b.tick() >= b.tape.wash_tick
            else None
        )
        self.reading = observe(self.meter, self.path, depth)
        self.tau = self.meter.tau.numpy() / FACTOR

    def step(self, command, motion):
        self.drive_until(
            min(self.bath.elapsed_us + bleed.PERIOD_US, self.bath.total),
            command,
            motion,
        )
        return self.observe()
