"""Prespecified material perturbations of the existing off-centre press-and-slide."""

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class Trial:
    tissue: str
    tool: str
    kpa: float = 100.0
    slack: float | None = None
    variant: str = "nominal"
    n: int = 8
    us: int = 2000
    penalty: float = 4.0


def design():
    for tool in ("ball", "tube"):
        iso = Trial("dura", tool)
        yield iso
        for slack in (0.0, 0.01, 0.03):
            yield replace(iso, slack=slack)
        tight = replace(iso, slack=0.0)
        yield replace(tight, variant="step", us=1000)
        yield replace(tight, variant="sampling", n=16)
        yield replace(tight, variant="pressure", penalty=8.0)
        for kpa in (100.0, 49.5, 82.7, 7.0, 218.5):
            yield Trial("ligament", tool, kpa=kpa)
