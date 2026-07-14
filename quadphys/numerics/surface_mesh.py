"""
Small surface-mesh utilities for closed triangulated particles.

The standard sphere and ellipsoid meshes are generated in-house from an
icosahedron subdivision.  This avoids depending on Gmsh for the common FSI
validation and capsule-startup cases.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SurfaceMesh:
    """Minimal grid object used by QuadPhys solvers."""

    vertices: np.ndarray
    elements: np.ndarray

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float)
        self.elements = np.asarray(self.elements, dtype=int)
        if self.vertices.ndim != 2 or self.vertices.shape[0] != 3:
            raise ValueError("vertices must have shape (3, n_vertices)")
        if self.elements.ndim != 2 or self.elements.shape[0] != 3:
            raise ValueError("elements must have shape (3, n_elements)")
        self._orient_outward()

    @property
    def number_of_vertices(self) -> int:
        return self.vertices.shape[1]

    @property
    def number_of_elements(self) -> int:
        return self.elements.shape[1]

    @property
    def maximum_element_diameter(self) -> float:
        return float(self._element_diameters().max())

    @property
    def minimum_element_diameter(self) -> float:
        return float(self._element_diameters().min())

    def _element_diameters(self) -> np.ndarray:
        v0 = self.vertices[:, self.elements[0]]
        v1 = self.vertices[:, self.elements[1]]
        v2 = self.vertices[:, self.elements[2]]
        e01 = np.linalg.norm(v1 - v0, axis=0)
        e12 = np.linalg.norm(v2 - v1, axis=0)
        e20 = np.linalg.norm(v0 - v2, axis=0)
        return np.maximum.reduce([e01, e12, e20])

    def _orient_outward(self) -> None:
        """Make element orientation consistent and outward-facing.

        Topology-aware fix for non-convex meshes (e.g. RBC dimple).  The
        previous centroid-vs-mesh-centre heuristic mis-flipped triangles
        whose outward normal happened to point towards the global
        centroid (common in concave regions).

        Algorithm
        ---------
        1. Flood-fill across edge-adjacent triangles, swapping any neighbour
           whose shared edge is traversed in the *same* direction (in a
           consistently oriented closed manifold a shared edge appears in
           opposite directions in its two triangles).
        2. Once orientation is globally consistent, compute the signed
           enclosed volume via the divergence theorem.  Positive means
           outward normals; negative means we have a consistently inward
           mesh and we flip every triangle once.
        """
        elems = self.elements.copy()
        elems = _make_consistent_orientation(elems)
        if _signed_volume(self.vertices, elems) < 0.0:
            elems[[1, 2]] = elems[[2, 1]]
        self.elements = elems


# ---------------------------------------------------------------------------
# Orientation helpers
# ---------------------------------------------------------------------------


def _make_consistent_orientation(elements: np.ndarray) -> np.ndarray:
    """Reorient triangles so that every shared edge is traversed in opposite
    directions across the two triangles that share it (a property of any
    consistently-oriented closed 2-manifold).

    Implementation is a BFS over edge-adjacent triangles, starting from
    triangle 0; non-manifold edges (shared by != 2 triangles) are
    tolerated by ignoring those neighbours, so the routine still produces
    a well-defined output for slightly damaged meshes.
    """
    elems = np.ascontiguousarray(elements, dtype=np.int64).copy()
    n_tri = elems.shape[1]
    if n_tri == 0:
        return elems

    # Build an edge -> list[(triangle, oriented edge)] map.
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for t in range(n_tri):
        for k in range(3):
            a = int(elems[k, t])
            b = int(elems[(k + 1) % 3, t])
            key = (min(a, b), max(a, b))
            edge_map.setdefault(key, []).append((t, a, b))

    visited = np.zeros(n_tri, dtype=bool)
    visited[0] = True
    stack: list[int] = [0]
    while stack:
        t = stack.pop()
        for k in range(3):
            a = int(elems[k, t])
            b = int(elems[(k + 1) % 3, t])
            key = (min(a, b), max(a, b))
            for (t2, a2, b2) in edge_map.get(key, ()):
                if t2 == t or visited[t2]:
                    continue
                # If the neighbour traverses the same edge in the same
                # direction, its winding is opposite to ours -> swap.
                if a2 == a and b2 == b:
                    elems[1, t2], elems[2, t2] = elems[2, t2], elems[1, t2]
                    # Refresh edges incident to t2 in the map so later
                    # neighbours of t2 are compared against the swapped
                    # winding.  Cheaper than rebuilding the whole map.
                    _refresh_triangle_edges(edge_map, elems, t2)
                visited[t2] = True
                stack.append(t2)
    return elems


def _refresh_triangle_edges(
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]],
    elems: np.ndarray,
    t: int,
) -> None:
    """Replace the entries for triangle ``t`` in ``edge_map`` after it has
    been re-wound, so subsequent BFS comparisons see the new orientation.
    """
    for k in range(3):
        a = int(elems[k, t])
        b = int(elems[(k + 1) % 3, t])
        key = (min(a, b), max(a, b))
        bucket = edge_map.get(key)
        if not bucket:
            continue
        edge_map[key] = [entry for entry in bucket if entry[0] != t]
        edge_map[key].append((t, a, b))


def _signed_volume(vertices: np.ndarray, elements: np.ndarray) -> float:
    """Signed enclosed volume via the divergence theorem.

    Positive value means outward-oriented normals.  This is a robust
    global probe of mesh orientation for any closed manifold; unlike
    the previous centroid heuristic it works for non-convex surfaces.
    """
    v0 = vertices[:, elements[0]]
    v1 = vertices[:, elements[1]]
    v2 = vertices[:, elements[2]]
    cross = np.cross(v1.T, v2.T).T          # (3, N)
    return float(np.einsum("ij,ij->", v0, cross)) / 6.0


def _base_icosahedron() -> tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=float,
    )
    verts /= np.linalg.norm(verts, axis=1)[:, None]

    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=int,
    )
    return verts, faces


def _subdivide_unit_sphere(
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vert_list = [v.copy() for v in verts]
    midpoint_cache: dict[tuple[int, int], int] = {}

    def midpoint(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in midpoint_cache:
            v = 0.5 * (vert_list[i] + vert_list[j])
            v /= np.linalg.norm(v)
            midpoint_cache[key] = len(vert_list)
            vert_list.append(v)
        return midpoint_cache[key]

    new_faces = []
    for i0, i1, i2 in faces:
        a = midpoint(i0, i1)
        b = midpoint(i1, i2)
        c = midpoint(i2, i0)
        new_faces.extend(
            [
                [i0, a, c],
                [i1, b, a],
                [i2, c, b],
                [a, b, c],
            ]
        )

    return np.array(vert_list, dtype=float), np.array(new_faces, dtype=int)


def make_icosphere_mesh(radius: float = 1.0e-6, refinement: int = 2) -> SurfaceMesh:
    """
    Create a closed triangular sphere mesh.

    ``refinement`` is the number of 1-to-4 subdivision rounds:
    0 -> 20 triangles, 1 -> 80, 2 -> 320, 3 -> 1280.
    """
    if refinement < 0:
        raise ValueError("refinement must be non-negative")

    verts, faces = _base_icosahedron()
    for _ in range(refinement):
        verts, faces = _subdivide_unit_sphere(verts, faces)

    verts = (radius * verts).T
    return SurfaceMesh(vertices=verts, elements=faces.T)


def make_icoellipsoid_mesh(
    rx: float = 1.0e-6,
    ry: float = 1.0e-6,
    rz: float = 0.4e-6,
    refinement: int = 2,
) -> SurfaceMesh:
    """Create an ellipsoid mesh by scaling an in-house icosphere."""
    mesh = make_icosphere_mesh(radius=1.0, refinement=refinement)
    verts = mesh.vertices.copy()
    verts[0] *= rx
    verts[1] *= ry
    verts[2] *= rz
    return SurfaceMesh(vertices=verts, elements=mesh.elements)


def make_rbc_mesh(
    radius: float = 3.91e-6,
    refinement: int = 3,
    tau_min: float = 0.81e-6,
    tau_max: float = 2.52e-6,
    d: float = 2.76e-6,
    coefficient_mode: str = "erdem",
) -> SurfaceMesh:
    """
    Create a biconcave red-blood-cell-like surface mesh.

    OTGO / Erdem Evans–Fung form (``RBC.m``, ``genMeshRBC.m``):

        h = S sqrt((1 - s) (c0 + c1 s + c2 s^2))

    with ``s = rho^2``, ``rho = sqrt(x^2 + y^2) / R``, and
    ``S = 10^floor(log10(R))`` the OTGO SI scale-back factor.

    The topology comes from the same in-house icosphere as the sphere and
    ellipsoid generators.
    """
    sphere = make_icosphere_mesh(radius=1.0, refinement=refinement)
    direction = sphere.vertices.copy()
    rho = np.clip(np.sqrt(direction[0] ** 2 + direction[1] ** 2), 0.0, 1.0)
    phi = np.arctan2(direction[1], direction[0])
    sign_z = np.where(direction[2] >= 0.0, 1.0, -1.0)

    half_thickness = evans_fung_half_thickness(
        rho,
        radius=radius,
        tau_min=tau_min,
        tau_max=tau_max,
        d=d,
        coefficient_mode=coefficient_mode,
    )

    verts = np.empty_like(direction)
    verts[0] = radius * rho * np.cos(phi)
    verts[1] = radius * rho * np.sin(phi)
    verts[2] = sign_z * half_thickness
    return SurfaceMesh(vertices=verts, elements=sphere.elements)


def otgo_working_scale(radius: float) -> float:
    """OTGO ``RBC.m`` upscaling factor ``10^(-floor(log10(r)))`` for numerics."""
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    return float(10.0 ** (-np.floor(np.log10(abs(radius)))))


def otgo_si_length_scale(radius: float) -> float:
    """OTGO ``RBC.m`` SI scale-back factor ``S = 10^floor(log10(r))``."""
    return float(1.0 / otgo_working_scale(radius))


def evans_fung_coefficients(
    radius: float = 3.91e-6,
    tau_min: float = 0.81e-6,
    tau_max: float = 2.52e-6,
    d: float = 2.76e-6,
) -> tuple[float, float, float]:
    """
    OTGO / Erdem Evans–Fung shape coefficients (``RBC.m`` / ``genMeshRBC.m`` v1.0.0).

    Closed forms are evaluated after upscaling lengths by ``otgo_working_scale(r)``
    (micron numerics for micro-scale cells).  For the default healthy RBC this
    gives ``(c0, c1, c2) ≈ (0.1036, 3.6700, 0.1138)``.
    """
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if tau_min <= 0.0 or tau_max <= 0.0:
        raise ValueError("tau_min and tau_max must be positive")
    if not (0.0 < d < radius):
        raise ValueError("d must satisfy 0 < d < radius")

    scale = otgo_working_scale(radius)
    r = float(radius) * scale
    d_len = float(d) * scale
    t_min = float(tau_min) * scale
    t_max = float(tau_max) * scale

    c0 = t_min / (2.0 * r)
    asym = 5.0 * d_len * d_len - 16.0 * r * r
    delta_c1 = 4.0 * r * r - d_len * d_len
    delta_c2 = 16.0 * r * r - d_len * d_len
    if delta_c1 <= 0.0 or delta_c2 <= 0.0:
        raise ValueError("rim radius d must be smaller than cell radius r")
    denom_c1 = delta_c1 ** 1.5
    denom_c2 = delta_c2 ** 1.5
    c1 = (4.0 * r * r / (2.0 * d_len * d_len)) * (
        -4.0 * c0 + t_max * abs(asym) / denom_c1
    )
    sgn = 1.0 if asym >= 0.0 else -1.0
    # OTGO ``RBC.m`` / ``genMeshRBC.m`` use ``(16r^2 - d^2)^(3/2)`` in C2, not ``(4r^2 - d^2)^(3/2)``.
    c2 = (16.0 * r * r / (2.0 * d_len ** 4)) * (
        2.0 * c0 + t_max * (16.0 * r * r - 3.0 * d_len * d_len) / (sgn * denom_c2)
    )
    return float(c0), float(c1), float(c2)


def valchev_coefficients() -> tuple[float, float, float]:
    """Valchev/Tognato RBC polynomial coefficients used in older RBC scripts."""
    return 0.81, 7.83, -4.39


def rbc_shape_coefficients(
    radius: float = 3.91e-6,
    tau_min: float = 0.81e-6,
    tau_max: float = 2.52e-6,
    d: float = 2.76e-6,
    *,
    coefficient_mode: str = "erdem",
) -> tuple[float, float, float]:
    """Return RBC shape coefficients in the OTGO unit-scaled convention."""
    if coefficient_mode == "erdem":
        return evans_fung_coefficients(radius, tau_min, tau_max, d)
    if coefficient_mode == "valchev":
        return valchev_coefficients()
    raise ValueError("coefficient_mode must be 'erdem' or 'valchev'")


def evans_fung_half_thickness(
    rho: np.ndarray,
    *,
    radius: float = 3.91e-6,
    tau_min: float = 0.81e-6,
    tau_max: float = 2.52e-6,
    d: float = 2.76e-6,
    coefficient_mode: str = "erdem",
) -> np.ndarray:
    """Half-thickness profile ``h(rho)`` with ``rho = r/R`` in ``[0, 1]`` (OTGO form)."""
    c0, c1, c2 = rbc_shape_coefficients(
        radius,
        tau_min,
        tau_max,
        d,
        coefficient_mode=coefficient_mode,
    )
    z_scale = otgo_si_length_scale(radius)
    rho = np.asarray(rho, dtype=float)
    s = np.clip(rho, 0.0, 1.0) ** 2
    p = c0 + c1 * s + c2 * s * s
    shell = np.maximum(1.0 - s, 0.0)
    return z_scale * np.sqrt(shell * np.maximum(p, 0.0))


def evans_fung_thickness(
    rho: np.ndarray,
    radius: float = 3.91e-6,
    tau_min: float = 0.81e-6,
    tau_max: float = 2.52e-6,
    d: float = 2.76e-6,
) -> np.ndarray:
    """Return full RBC thickness as a function of normalized radius rho."""
    return 2.0 * evans_fung_half_thickness(
        rho,
        radius=radius,
        tau_min=tau_min,
        tau_max=tau_max,
        d=d,
    )


# ---------------------------------------------------------------------------
# Backwards-compatible mesh wrappers and geometry utilities
# ---------------------------------------------------------------------------
#
# These were previously defined in ``quadphys.numerics.bem_solver``.  They
# are pure mesh helpers and do not belong with the BEM operators, so the
# canonical home is now this module.  ``bem_solver.py`` keeps thin
# re-exports for downstream notebook compatibility.


def make_sphere_mesh(radius: float = 1.0e-6, refinement: int = 3) -> SurfaceMesh:
    """
    Closed sphere mesh.  Refinement levels:
    1 -> 80 triangles, 2 -> 320, 3 -> 1280, 4 -> 5120.
    """
    return make_icosphere_mesh(radius=radius, refinement=refinement)


def make_ellipsoid_mesh(
    rx: float = 1.0e-6,
    ry: float = 1.0e-6,
    rz: float = 0.4e-6,
    refinement: int = 3,
) -> SurfaceMesh:
    """Ellipsoid surface mesh.  Useful for oblate RBC-like shapes."""
    return make_icoellipsoid_mesh(rx=rx, ry=ry, rz=rz, refinement=refinement)


def make_mesh_from_stl(stl_path: str, refinement: int = 3) -> SurfaceMesh:
    """STL import — intentionally unimplemented in the commercial-safe path.

    A previous prototype used Gmsh, which is GPL with a commercial license
    option.  Either implement a commercial-safe importer (numpy + manifold
    check, no Gmsh) here, or rely on ``quadphys.geometry.ImportedSurfaceGeometry``
    via meshio for already-clean STL/OBJ/VTK inputs.
    """
    raise NotImplementedError(
        "STL remeshing previously used Gmsh.  Gmsh is GPL with a commercial "
        "license option, so it is not used in the default commercial-safe "
        "path.  Use make_sphere_mesh / make_ellipsoid_mesh, or load via "
        "quadphys.geometry.ImportedSurfaceGeometry for already-clean meshes."
    )


def mesh_info(grid: SurfaceMesh) -> dict:
    """Summary statistics for a SurfaceMesh-like grid."""
    return {
        "n_elements": grid.number_of_elements,
        "n_vertices": grid.number_of_vertices,
        "h_max": grid.maximum_element_diameter,
        "h_min": grid.minimum_element_diameter,
    }


def extract_surface_geometry(
    grid: SurfaceMesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract triangle centroids, areas, and outward unit normals.

    Returns
    -------
    centroids : (3, N)   barycentres  [m]
    areas     : (N,)     triangle areas  [m^2]
    normals   : (3, N)   outward unit normals

    Notes
    -----
    Triangle normals are taken directly from the mesh element winding.
    ``SurfaceMesh`` runs a topology-aware orientation pass at
    construction (flood-fill + signed-volume), so the cross product of
    the edge vectors is already an outward-pointing vector for any
    closed manifold input.  No further flipping is applied here.
    """
    verts = grid.vertices                  # (3, n_verts)
    elems = grid.elements                  # (3, n_tri)

    v0 = verts[:, elems[0]]
    v1 = verts[:, elems[1]]
    v2 = verts[:, elems[2]]

    centroids = (v0 + v1 + v2) / 3.0       # (3, N)

    cross = np.cross((v1 - v0).T, (v2 - v0).T).T   # (3, N)
    areas = 0.5 * np.linalg.norm(cross, axis=0)    # (N,)

    # Avoid division by zero on degenerate triangles.
    safe = np.maximum(2.0 * areas, 1.0e-300)
    normals = cross / safe[None, :]

    return centroids, areas, normals
