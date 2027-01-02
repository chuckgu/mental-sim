"""One optional, cell-aligned refinement box in optical coordinates."""

from ..engine import wp


@wp.func
def local_index(x: int, y: int, z: int, corner: wp.vec3i, span: wp.vec3i):
    i = x - corner[0]
    j = y - corner[1]
    k = z - corner[2]
    if i >= 0 and j >= 0 and k >= 0 and i < span[0] and j < span[1] and k < span[2]:
        return (k * span[1] + j) * span[0] + i
    return -1


@wp.func
def nothing():
    """Record of a parent whose refined cells are up to date. It adds nothing to them."""
    return wp.vec4(-1.0e30, 1.0e30, 0.0, 0.0)


@wp.func
def awake(pending: int, parent: wp.vec4):
    """Is a refined cell more recent than its parent? For `pending` 2, ask the parent."""
    return pending == 0 or (pending == 2 and parent[0] < parent[1])


@wp.func
def combined(history: wp.vec4, delta: wp.vec4):
    """Merge parent increments since the last detailed step just once."""
    return wp.vec4(
        wp.max(history[0], delta[0]),
        wp.min(history[1], delta[1]),
        history[2] + delta[2],
        history[3] + delta[3],
    )
