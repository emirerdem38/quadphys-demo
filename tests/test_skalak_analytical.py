"""Compare analytical Skalak forces against the slow finite-difference reference."""

from __future__ import annotations

import numpy as np

from quadphys.core.membrane import (
    MembraneParams,
    build_connectivity,
    compute_skalak_forces,
    compute_skalak_forces_fast,
)
from quadphys.numerics.surface_mesh import make_sphere_mesh


def test_analytical_matches_finite_difference_reference():
    grid = make_sphere_mesh(radius=1.0e-6, refinement=2)
    params = MembraneParams(mu_s=4.0e-6, C=10.0)
    conn = build_connectivity(grid.elements, grid.vertices.shape[1])

    rng = np.random.default_rng(0)
    perturb = 0.02 * grid.minimum_element_diameter
    verts = grid.vertices + perturb * rng.standard_normal(grid.vertices.shape)

    slow = compute_skalak_forces(grid.vertices, verts, conn, params)
    fast = compute_skalak_forces_fast(grid.vertices, verts, grid.elements, params)

    slow_norm = float(np.linalg.norm(slow))
    err = float(np.linalg.norm(fast - slow))
    rel = err / max(slow_norm, 1.0e-30)
    assert rel < 1.0e-4, f"Skalak fast path mismatch: rel={rel:.3e}"


if __name__ == "__main__":
    test_analytical_matches_finite_difference_reference()
    print("skalak fast-path tests passed")
