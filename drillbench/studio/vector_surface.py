"""Rest tangent of an elastic volume, condensed to a whole free surface.

The interface retains x, y and z in mm. Loads are in N. The linear
extension to hidden nodes is for kinetic energy and validity diagnostics.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu

from .mouth_patch import Aperture, upper_faces


def _array(a, shape):
    a = np.asarray(a, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Expected finite Cartesian components")
    return a


class Surface:
    def __init__(self, tissue, solid, density_kg_m3):
        n = len(tissue.rest)
        if not (
            np.array_equal(tissue.rest, solid.points[:n])
            and np.array_equal(tissue.fixed, solid.fixed[:n])
            and 0 < density_kg_m3 < np.inf
        ):
            raise ValueError("Mismatched surface, supports or density")
        self.faces = upper_faces(tissue)
        self.rest = solid.points.copy()
        upper = np.unique(self.faces)
        self.nodes = upper[~solid.fixed[upper]]
        r = (3 * self.nodes[:, None] + np.arange(3)).ravel()
        i = np.setdiff1d(solid.free, r, assume_unique=True)
        # Solve internal equilibrium with each retained coordinate set to
        # one in turn. No inverse of the complete stiffness is required.
        k = solid.tangent(solid.points)
        b = np.zeros((k.shape[0], len(r)))
        b[r] = np.eye(len(r))
        if len(i):
            inner = k[i, :]
            lu = splu(inner[:, i].tocsc(), permc_spec="MMD_AT_PLUS_A")
            b[i] = lu.solve(-inner[:, r].toarray())
            if np.max(np.abs(inner @ b)) > 1e-10:
                raise ArithmeticError("Interior equilibrium failed")
        s = k[r, :] @ b
        self.basis = b
        self.stiff_n_mm = (s + s.T) / 2
        self._factor = cho_factor(self.stiff_n_mm)
        # Lump a quarter of each tetrahedron's mass at each vertex before
        # the same extension is applied to all three velocity components.
        mass = np.bincount(
            solid.cells.ravel(),
            weights=np.repeat(density_kg_m3 * 1e-9 * solid.volume / 4, 4),
            minlength=len(self.rest),
        )
        m = b.T @ (np.repeat(mass, 3)[:, None] * b)
        self.mass_kg = (m + m.T) / 2

    def solve(self, load_n):
        """Static motion of every vertex under the retained nodal forces."""
        forces = _array(load_n, (len(self.nodes), 3))
        x = cho_solve(self._factor, forces.ravel())
        return (self.basis @ x).reshape(self.rest.shape)


class Grip:
    """A disk bonded to an arbitrary material patch in the rest shape.

    The mean displacement and total traction are work conjugates. The
    constraints apply to their three components, not individual vertices.
    """

    def __init__(self, surface, centre_mm, radius_mm):
        centre = _array(centre_mm, (2,))
        disk = Aperture(
            surface.rest - np.append(centre, 0.0),
            surface.faces,
            radius_mm,
            radius_mm + 0.2,
            sectors=64,
            rings=12,
        )
        w = disk.weights.mean(axis=0)
        if w.sum() <= 0 or abs(w.sum() - w[surface.nodes].sum()) > 1e-12:
            raise ValueError("Grip cannot miss the surface or load a fixed node")
        self.area_mm2 = float(disk.area_mm2 * w.sum())
        self.weights = w / w.sum()
        injection = np.kron(self.weights[surface.nodes, None], np.eye(3))
        motion = cho_solve(surface._factor, injection)
        self.compliance_mm_n = injection.T @ motion
        self._response = surface.basis @ motion

    def impose(self, target_mm):
        target = _array(target_mm, (3,))
        force = np.linalg.solve(self.compliance_mm_n, target)
        return force, (self._response @ force).reshape(-1, 3)
