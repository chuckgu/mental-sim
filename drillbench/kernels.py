"""One order for the kernels of a module, so that every installation computes the same.

Warp keeps the kernels of a module in a set and hands them to the compiler in its order,
which is another one in every process. With another order the compiler joins other
products and sums into one rounding. Two installations of the same version then part in
the last digit, and some seconds later the powder lies elsewhere.

`FIRST` is the order behind the published numbers. What is not in it follows by name.
"""

import warp as wp

FIRST = {
    "drillbench.skin.heat": "_step _saturated _prolong _restrict",
    "drillbench.skin.photons": "_tiles _follow",
    "drillbench.skin.readout": "_sectors _read _ir",
    "drillbench.skin.refill": "_split _exchange",
    "drillbench.skin.refinement": "_lift _clear _collapse",
    "drillbench.skin.wall": "_wall_state _advance",
    "drillbench.studio.blood": "_prepare _limits _flux _move",
    "drillbench.studio.capacity": "_compact _peak _seeds _local _overfull _links"
    " _connected _spill _deposits _bins",
    "drillbench.studio.current": "_walls _poisson _meter _faces _sor _impose _project"
    " _centres",
    "drillbench.studio.endoscope": "_specks _survey _expose _settle _drown _gather",
    "drillbench.studio.enthalpy": "_recover _wet _carry",
    "drillbench.studio.heat_transfer": "_join _return _assemble",
    "drillbench.studio.mixture": "_predict _exchange _solve _project _equation"
    " _mixture _rotor",
    "drillbench.studio.particles": "_unfinished _motion _keep _read_history _distances"
    " _append",
    "drillbench.studio.pressure_flow": "_flux _ports _impose",
    "drillbench.studio.reflection": "_forward _carry _reverse",
    "drillbench.studio.rf_collar": "_gather _extend",
    "drillbench.studio.rf_phase": "_partition _decode",
    "drillbench.studio.sheath": "_arrive _fresh _label _gather _outflow _set _close"
    " _open",
    "drillbench.studio.veil": "_stamp _splat _paint _level _march",
    "drillbench.studio.window_eye": "_portrait _density",
}


def order(module, kernels):
    """The kernels as they go to the compiler."""
    first = FIRST.get(module, "").split()
    place = {name: i for i, name in enumerate(first)}
    return sorted(kernels, key=lambda k: (place.get(k.key, len(place)), k.key))


def fix():
    """Have Warp ask `order`, and have it name what it compiles by that. What was compiled
    in another order is then not taken from its cache."""
    kind = type(wp.get_module(__name__))
    held = getattr(kind, "_get_live_kernels", None)
    resolved = getattr(kind, "resolve_options", None)
    if held is None or resolved is None or hasattr(kind, "ordered"):
        return  # another version of Warp, or done already
    kind.ordered = True
    kind._get_live_kernels = lambda m: order(m.name, held(m))
    kind.resolve_options = lambda m, config: resolved(m, config) | {"kernel_order": 1}


fix()
