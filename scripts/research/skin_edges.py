"""Choose the optical boundary before using it with the thermal model.

Primary metric: sum of absolute differences of perimeter epidermal
joules, pooled over the grazing and three partial spots. Report the
centred spot separately because it deposits very little at the edge.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from drillbench.skin import Beam, Patch
from .skin_fixture import tree, thickness, field


def transport(width, device):
    p = Patch(
        size_mm=(width, width),
        pitch_mm=0.02,
        dz_mm=0.01,
        epidermis_mm=thickness,
        melanin=field,
        vessels=tree(),
    )
    return p.medium(595, device=device, aggregate_xy=5, counts_z=[len(p.z)])


def run(device, repeats=4, rays=6 << 20):
    near = transport(16, device)
    full = transport(24, device)
    data = []
    selected = []
    for centre, theta in [(0, 0), (3, 0), (5, 0), (6.5, 0), (6.5, 20)]:
        spot = Beam(10, 6, (centre, 0), theta)
        first_seed = 97000 + len(data) * repeats
        modes = {}
        maps = {}
        for label, grid, edge in [
            ("reference", full, "open"),
            ("open", near, "open"),
            ("mirror", near, "mirror"),
        ]:
            maps[label] = []
            loss = []
            side = []
            errors = []
            for i in range(repeats):
                q = grid.shoot(spot, rays=rays, seed=first_seed + i, sides=edge)
                stats = q.fractions()
                if label == "reference" and q.outside_j:
                    raise ValueError("Spot must fit the larger reference")
                loss.append(q.outside_j)
                side.append(stats["side"] * q.incident_j)
                errors.append(stats["error"])
                epi = q.epidermis_j
                if label == "reference":
                    epi = epi[4:-4, 4:-4]
                # 60 unique square-millimetre fields. Four edges, corners once.
                maps[label].append(
                    np.r_[epi[:, -1], epi[:, 0], epi[0, 1:-1], epi[-1, 1:-1]]
                )
            v = np.array(maps[label])
            ref = np.array(maps["reference"])
            diff = v.mean(axis=0) - ref.mean(axis=0)
            modes[label] = dict(
                outside_j=float(np.mean(loss)),
                escape_j=float(np.mean(side)),
                max_balance_error=max(errors),
                perimeter_j=v.mean(axis=0).tolist(),
                l1=float(abs(diff).sum() / ref.mean(axis=0).sum()),
                right_bias=float(diff[:16].sum() / ref[:, :16].mean(axis=0).sum()),
                paired_abs_j=abs(v - ref).sum(axis=1).tolist(),
            )
        data.append(dict(center_x_mm=centre, tilt_deg=theta, seed=first_seed, **modes))
        if centre:
            selected.append(
                np.stack(
                    [np.mean(maps[m], axis=0) for m in ("reference", "open", "mirror")]
                )
            )
    v = np.stack(selected)
    error = abs(v[:, 1:, :] - v[:, 0:1, :]).sum(axis=(0, 2)) / v[:, 0, :].sum()
    return dict(
        rays=rays,
        repeats=repeats,
        beam_mm=10,
        wavelength_nm=595,
        fluence_j_cm2=6,
        pooled_perimeter_l1=dict(open=float(error[0]), mirror=float(error[1])),
        closer=("open", "mirror")[int(np.argmin(error))],
        cases=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(run(a.device), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)
