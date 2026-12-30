"""Check electrical coefficients locally against a supplied IT'IS v4.1 archive."""

from argparse import ArgumentParser
import csv
import io
import math
from pathlib import Path
from zipfile import ZipFile

from drillbench.studio.rf_media import HZ, Tissue, tissue_table

EPSILON = 8.8541878128e-12
SHEET = "Thermal_dielectric_acoustic_MR properties_database_V4.1(Excel).txt"
MAPPING = {
    "Blood": Tissue.BLOOD,
    "Blood Vessel Wall": Tissue.VESSEL,
    "Bone (Cancellous)": Tissue.CANCELLOUS,
    "Bone (Cortical)": Tissue.CORTICAL,
    "Cerebrospinal Fluid": Tissue.WATER,
    "Dura": Tissue.DURA,
    "Fat": Tissue.FAT,
    "Nerve": Tissue.NERVE,
    r"Tendon\Ligament": Tissue.LIGAMENT,
}


def conductivity(parameters, hz):
    """Recover Re(j ω ε) in S/m with the e^(j ωt) convention."""
    p = list(map(float, parameters))
    if (
        not math.isfinite(hz)
        or hz <= 0
        or len(p) != 14
        or not all(math.isfinite(u) and u >= 0 for u in p)
    ):
        raise ValueError("Invalid dispersion coefficients or frequency")
    w = 2 * math.pi * hz
    z = p[0]
    for i, m in zip((1, 4, 8, 11), (1e-12, 1e-9, 1e-6, 1e-3), strict=True):
        if p[i + 2] > 1:
            raise ValueError("Invalid Cole-Cole exponent")
        z += p[i] / (1 + (1j * w * m * p[i + 1]) ** (1 - p[i + 2]))
    return p[7] - w * EPSILON * z.imag


def verify(path):
    with ZipFile(path) as archive:
        [table] = [n for n in archive.namelist() if n.endswith("/" + SHEET)]
        text = archive.read(table).decode("cp1252", errors="replace")
    source = csv.reader(io.StringIO(text), delimiter="\t")
    rows = {}
    for row in source:
        if row and row[0] in (*MAPPING, "Fat (Not Infiltrated)"):
            if row[0] in rows:
                raise ValueError("Duplicate material")
            rows[row[0]] = conductivity(row[26:40], HZ)
    values = tissue_table()
    if set(rows) != {*MAPPING, "Fat (Not Infiltrated)"}:
        raise ValueError("Incomplete material table")
    for name, t in MAPPING.items():
        if abs(rows[name] - values[t]) > 5e-10:
            raise ValueError(f"Disagreement for {name}")
    if round(rows["Fat (Not Infiltrated)"], 3) != 0.025:
        raise ValueError("Unexpected adipose comparator")
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    for name, value in verify(parser.parse_args().database).items():
        print(f"{name}  {value:.9g} S/m")
