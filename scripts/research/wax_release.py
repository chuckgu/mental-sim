"""One notch with no coating or one of two holding pressures. Close both lines for 5 s."""

import argparse
from dataclasses import asdict, replace
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from drillbench.studio import field_view
from drillbench.studio.blood import Blood
from drillbench.studio.blood_optics import PathLength, observe
from drillbench.studio.cloud import Source
from drillbench.studio.current import Boundary
from drillbench.studio.occult import Feed, Rig
from drillbench.studio.particles import Particles
from drillbench.studio.visibility import Aperture
from drillbench.studio.wax import Face, Wax
from drillbench.studio.wax_flow import WaxFlow, WaxWound
from drillbench.studio.wound import Lesion

PULSE_MS = 300
TEST_MS = 5000
SETTLE_MS = 1000
CONTACT = (1.5, 0.0, -19 / 6)
LESION = Lesion(49.1)
MATERIAL = Wax()
OPEN = Feed()
SHUT = Feed(irrigation=False)


def variants():
    return dict(
        control=MATERIAL, hold40=MATERIAL, hold60=replace(MATERIAL, hold_mmhg=60.0)
    )


def fixture(device, wax=MATERIAL):
    """The fixed notch from the wound tests. Place the tip by coordinates only."""
    flow = WaxFlow(circuit=Rig(), device=device)
    b = flow.box
    x, y, z = b.xyz
    stock = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
    tissue = stock & (z < -1.8) & (z > -4.2)
    wound = WaxWound(flow, stock, tissue, LESION, wax=wax)
    stock &= ~((x < 1.5) & (x > -0.5) & (abs(y) < 1) & (z > -4))
    flow.geometry(stock, Boundary(tip=(0, 0, 13), irrigation=0), sources=wound)
    cell = np.rint((CONTACT - b.lower) / b.pitch + [1, 0.5, 0.5]).astype(int)
    touch = Face(tuple(cell), -1)
    if not wound.lumen or not np.allclose(touch.center(b), CONTACT, atol=1e-10, rtol=0):
        raise ValueError("Unexpected notch geometry")
    return flow, wound, stock, touch


def optics(blood):
    # No drill or powder in these branches. Use the same rays as the occult task.
    a = np.empty(0)
    v = np.empty((0, 3))
    source = Source(a, v, v, a, a, a, np.empty(0, dtype=int))
    meter = Aperture(Particles(blood.water, source))
    return PathLength(blood, meter)


def sample(ms, wound, blood, path, flow, views=None):
    reading = observe(path.meter, path)
    view = field_view.combine(path.meter.tau.numpy(), path.mm)
    if views is not None and ms in (0, TEST_MS):
        views["before" if ms == 0 else "after"] = field_view.pack(view)
    report = blood.report()
    return dict(
        since_clamp_s=ms / 1000,
        pressure_mmhg=flow.pressure_mmhg,
        wall_ml_min=flow.wall,
        vein_ml_min=flow.vein,
        latent_ml_min=wound.latent_ml_min,
        released_ml=report.released_ml,
        film_mm3=wound.film.volume_mm3,
        rgb=reading.field.combined,
        view_digest=hashlib.sha256(view.tobytes()).hexdigest(),
        dark_cells=round(
            field_view.dark_fraction(view) * np.count_nonzero(field_view.COUNTS)
        ),
    )


def fingerprint(f, blood):
    h = hashlib.sha256()
    for v in (f.face, f.phi, f.previous_phi, f.star, blood.concentration, blood.volume):
        h.update(v.numpy().tobytes())
    h.update(
        np.asarray([f.pressure, blood.stored, blood.capacity], np.float64).tobytes()
    )
    h.update(blood.amounts.tobytes())
    return h.hexdigest()


def trial(press, device, wax=MATERIAL):
    f, w, stock, tip = fixture(device, wax)
    views = {}
    b = Blood(f)
    path = optics(b)
    trace = []
    integral = 0.0
    peak_flux = 0.0
    first_break = None
    pressed_ms = 0
    for ms in range(-SETTLE_MS - PULSE_MS + 1, TEST_MS + 1):
        if press and -PULSE_MS < ms <= 0:
            w.film.press(stock, tip, CONTACT, 0.001)
            pressed_ms += 1
        version = w.film.version
        r = f.drive(OPEN if ms <= 0 else SHUT, w.model)
        if r.air or r.dt_s != 0.001 or (ms > 0 and (r.inlet or r.suction)):
            raise RuntimeError("Invalid release interval")
        b.advance(r.dt_s)
        if ms == 0:
            # Observe immediately on lifting, before the first closed step.
            w.film.lift()
        peak_flux = max(peak_flux, f.flux_error)
        integral += r.blood * r.dt_s / 60
        if ms > 0 and version != w.film.version and first_break is None:
            first_break = ms / 1000
        if ms >= -PULSE_MS and ms % 100 == 0:
            trace.append(sample(ms, w, b, path, r, views))
            if ms == -PULSE_MS:
                state = fingerprint(f, b)
    report = b.report()
    if not math.isclose(report.released_ml, integral, rel_tol=1.0e-6, abs_tol=1.0e-12):
        raise RuntimeError("Blood ledger differs from the circuit integral")
    return dict(
        initial=state,
        material=asdict(wax),
        views=views,
        pressed_ms=pressed_ms,
        first_break_s=first_break,
        trace=trace,
        blood=asdict(report),
        blood_relative=report.relative,
        integrated_ml=integral,
        peak_flux_relative=peak_flux,
        wall_mm2=w.area_mm2,
        lumen_mm2=w.lumen_mm2,
    )


def compare(control, pressed):
    if (
        control["initial"] != pressed["initial"]
        or control["trace"][0] != pressed["trace"][0]
    ):
        raise ValueError("The two histories did not start from the same state")
    if control["pressed_ms"] != 0 or pressed["pressed_ms"] != PULSE_MS:
        raise ValueError("Expected an untouched control and a timed press")
    if not control["trace"][0]["vein_ml_min"] > 0:
        raise ValueError("The channel was not bleeding at the start")
    for arm in (control, pressed):
        times = [row["since_clamp_s"] for row in arm["trace"]]
        if times != [t / 1000 for t in range(-PULSE_MS, TEST_MS + 1, 100)]:
            raise ValueError("Missing a matched observation")
    return dict(
        format="wax-release/2",
        lesion=asdict(LESION),
        height_cm=OPEN.height_cm,
        contact_mm=CONTACT,
        warmup_s=SETTLE_MS / 1000,
        press_s=PULSE_MS / 1000,
        clamped_s=TEST_MS / 1000,
        pitch_mm=1 / 3,
        dt_s=0.001,
        active_cells=int(np.count_nonzero(field_view.COUNTS)),
    )


def difference(a, b):
    """Compare quantized policy inputs, never the labels or the vein flow."""
    v = (a.astype(np.int16) - b.astype(np.int16))[field_view.COUNTS > 0]
    return dict(
        changed_cells=int(np.count_nonzero(np.any(v != 0, axis=1))),
        peak_byte=int(np.abs(v).max()),
        mean_abs_rgb=np.abs(v).mean(axis=0).tolist(),
    )


def matched(arms):
    plan = variants()
    if set(arms) != set(plan):
        raise ValueError("Expected the untreated, 40 and 60 mmHg histories")
    for name, wax in plan.items():
        if arms[name]["material"] != asdict(wax):
            raise ValueError("Wax changed outside the prescribed contrast")
    spec = compare(arms["control"], arms["hold40"])
    compare(arms["control"], arms["hold60"])

    def view(name, key):
        arm = arms[name]
        v = field_view.unpack(arm["views"][key])
        t = 0.0 if key == "before" else TEST_MS / 1000
        frame = next(r for r in arm["trace"] if r["since_clamp_s"] == t)
        if hashlib.sha256(v.tobytes()).hexdigest() != frame["view_digest"]:
            raise ValueError("Comparison byte view differs from the timed trace")
        return v

    differences = {
        a + "_" + b: {
            key: difference(view(a, key), view(b, key)) for key in ("before", "after")
        }
        for a, b in combinations(plan, 2)
    }
    public = {k: {key: v for key, v in arms[k].items() if key != "views"} for k in plan}
    return dict(**spec, arms=public, differences=differences)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default=None)
    p.add_argument("--views", type=Path, help="Optional six local byte observations")
    args = p.parse_args()
    arms = {}
    for label, wax in variants().items():
        arms[label] = trial(label != "control", args.device, wax)
        row = arms[label]
        print(label, row["first_break_s"], row["trace"][-1], flush=True)
    bundle = matched(arms)
    if args.views:
        args.views.write_text(
            json.dumps({k: a["views"] for k, a in arms.items()}) + "\n"
        )
    args.out.write_text(json.dumps(bundle, allow_nan=False, indent=2) + "\n")
    print(bundle["differences"])


if __name__ == "__main__":
    main()
