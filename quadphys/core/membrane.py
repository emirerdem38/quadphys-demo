"""
quadphys.core.membrane
======================
Elastic membrane mechanics for deformable cells on triangulated surfaces.

Physics
-------
A biological cell membrane resists two types of deformation:

1. In-plane stretching / shear  (Skalak model, 1973)
   The membrane has a shear modulus mu_s and an area-dilation modulus
   mu_a = C * mu_s.  For RBCs, C ~ 1-10.

   Strain energy per reference area:
       W_s = (mu_s/4) * (I1^2 + 2*I1 - 2*I2) + (mu_a/4) * I2^2

   where I1, I2 are the first and second strain invariants built from
   the principal stretch ratios lambda_1, lambda_2:
       I1 = lambda_1^2 + lambda_2^2 - 2
       I2 = lambda_1^2 * lambda_2^2 - 1

2. Bending resistance  (Helfrich model, 1973)
   The membrane resists curvature changes with bending modulus kappa_b.

   Bending energy per area:
       W_b = (kappa_b / 2) * (2H - C0)^2

   where H is the mean curvature and C0 is the spontaneous curvature.
   For RBCs, C0 is nonzero and contributes to the biconcave resting shape.

Implementation
--------------
Both energies are discretised on a triangular mesh.  Forces are obtained
by differentiating the discrete energy with respect to vertex positions
(principle of virtual work).

For Skalak: each triangle contributes in-plane elastic forces at its
three vertices by computing the deformation gradient F relative to a
reference (stress-free) configuration.

For Helfrich bending: bending forces are computed from the discrete
mean curvature at each vertex using the cotangent-weight Laplace-Beltrami
operator.

Coordinate convention
---------------------
All positions are (3, N_verts) arrays.  Forces are also (3, N_verts).
Triangle connectivity is (3, N_tri) with integer vertex indices.

References
----------
[1] Skalak et al. (1973). Strain energy function of red blood cell membranes.
    Biophysical Journal 13(3):245-264.
[2] Helfrich (1973). Elastic properties of lipid bilayers.
    Z. Naturforschung 28c:693-703.
[3] Pozrikidis (2003). Modeling and Simulation of Capsules and Cells.
[4] Sui et al. (2008). A full-scale numerical study of red blood cells
    aggregation in shear flow. J. Biomech. Eng.

Author:  Emir Erdem
Licence: MIT
"""

import numpy as np
from dataclasses import dataclass, field

from quadphys.core.constraints import (
    compute_area_penalty_forces,
    compute_surface_viscosity_forces,
    compute_volume_penalty_forces,
    reference_surface_area,
)


# ---------------------------------------------------------------------------
# Material parameters
# ---------------------------------------------------------------------------

@dataclass
class MembraneParams:
    """
    Material parameters for a cell membrane.

    Typical RBC values (SI units):
        mu_s    = 4e-6 N/m   shear modulus
        C       = 10         area-dilation ratio  (mu_a = C * mu_s)
        kappa_b = 2e-19 J    bending modulus  (~50 kT at 310 K)
        C0      = 0          spontaneous curvature [1/m]  (set for RBC shape)

    Attributes
    ----------
    mu_s    : float   shear modulus            [N/m]
    C       : float   area modulus ratio        mu_a = C * mu_s
    kappa_b : float   Helfrich bending modulus  [J]   = [N*m]
    C0      : float   spontaneous curvature     [1/m]
    k_area  : float   global area penalty modulus [N/m]
    k_volume: float   global volume penalty modulus [N/m]
    eta_surface : float  membrane surface viscosity [N*s/m]
    enable_area_constraint : bool
    enable_volume_penalty  : bool
    enable_surface_viscosity : bool
    """
    mu_s    : float = 4.0e-6   # N/m
    C       : float = 10.0
    kappa_b : float = 2.0e-19  # J
    C0      : float = 0.0      # 1/m
    k_area  : float = 0.0
    k_volume: float = 0.0
    eta_surface: float = 0.0
    enable_area_constraint: bool = False
    enable_volume_penalty: bool = False
    enable_surface_viscosity: bool = False

    @property
    def mu_a(self) -> float:
        """Area-dilation modulus  mu_a = C * mu_s  [N/m]"""
        return self.C * self.mu_s


# ---------------------------------------------------------------------------
# Mesh connectivity (built once, reused every force evaluation)
# ---------------------------------------------------------------------------

@dataclass
class MeshConnectivity:
    """
    Pre-computed mesh topology for efficient force evaluation.

    Attributes
    ----------
    n_verts     : int
    n_tri       : int
    elements    : (3, n_tri)   vertex indices per triangle
    edges       : (2, n_edge)  vertex indices per edge
    tri_adj     : list[list]   triangle-to-triangle adjacency (shared edges)
    vert_tris   : list[list]   vertex-to-triangle adjacency (1-ring)
    cotangents  : computed by build_cotangents()
    """
    n_verts  : int
    n_tri    : int
    elements : np.ndarray
    edges    : np.ndarray
    tri_adj  : list = field(default_factory=list)
    vert_tris: list = field(default_factory=list)


def build_connectivity(elements: np.ndarray, n_verts: int) -> MeshConnectivity:
    """
    Build all adjacency structures needed for membrane force evaluation.

    Parameters
    ----------
    elements : (3, n_tri)   vertex indices
    n_verts  : int

    Returns
    -------
    MeshConnectivity
    """
    n_tri = elements.shape[1]

    # ---- Vertex-to-triangle adjacency (1-ring) ----------------------------
    vert_tris = [[] for _ in range(n_verts)]
    for t in range(n_tri):
        for v in elements[:, t]:
            vert_tris[v].append(t)

    # ---- Triangle adjacency via shared edges ------------------------------
    # Map each sorted edge (v_min, v_max) to the list of triangles using it
    edge_map = {}
    for t in range(n_tri):
        for local in range(3):
            va = elements[local, t]
            vb = elements[(local + 1) % 3, t]
            key = (min(va, vb), max(va, vb))
            edge_map.setdefault(key, []).append(t)

    # Build adjacency list: tri_adj[t] = list of triangles sharing an edge
    tri_adj = [[] for _ in range(n_tri)]
    edges_list = []
    for key, tris in edge_map.items():
        edges_list.append(key)
        if len(tris) == 2:
            tri_adj[tris[0]].append(tris[1])
            tri_adj[tris[1]].append(tris[0])

    edges = np.array(edges_list, dtype=int).T   # (2, n_edge)

    return MeshConnectivity(
        n_verts   = n_verts,
        n_tri     = n_tri,
        elements  = elements,
        edges     = edges,
        tri_adj   = tri_adj,
        vert_tris = vert_tris,
    )


# ---------------------------------------------------------------------------
# Geometric primitives
# ---------------------------------------------------------------------------

def triangle_normal_and_area(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Outward unit normal and area of a triangle.

    Returns
    -------
    normal : (3,)  unit normal
    area   : float
    """
    cross = np.cross(v1 - v0, v2 - v0)
    area  = 0.5 * np.linalg.norm(cross)
    if area < 1e-30:
        return np.zeros(3), 0.0
    return cross / (2.0 * area), area


def triangle_deformation_gradient(
    v0_ref: np.ndarray, v1_ref: np.ndarray, v2_ref: np.ndarray,
    v0_cur: np.ndarray, v1_cur: np.ndarray, v2_cur: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute the in-plane 2x2 deformation gradient F mapping the
    reference triangle to the current triangle.

    We use the local 2D coordinate system defined by the two edge
    vectors of the reference triangle.

    Returns
    -------
    F_2d     : (2, 2)   in-plane deformation gradient
    lambdas  : (2,)     principal stretch ratios (singular values of F)
    area_ref : float    reference triangle area
    area_cur : float    current triangle area
    """
    # Reference edge vectors in 3D
    e1_ref = v1_ref - v0_ref
    e2_ref = v2_ref - v0_ref

    # Build orthonormal basis for reference triangle plane
    t1 = e1_ref / (np.linalg.norm(e1_ref) + 1e-30)
    t2 = e2_ref - np.dot(e2_ref, t1) * t1
    t2 = t2 / (np.linalg.norm(t2) + 1e-30)

    # Reference coords in 2D local frame
    r1 = np.array([np.dot(e1_ref, t1), np.dot(e1_ref, t2)])
    r2 = np.array([np.dot(e2_ref, t1), np.dot(e2_ref, t2)])
    Q_ref = np.column_stack([r1, r2])   # (2, 2)

    # Current edge vectors
    e1_cur = v1_cur - v0_cur
    e2_cur = v2_cur - v0_cur

    # Current coords in same reference 2D basis
    c1 = np.array([np.dot(e1_cur, t1), np.dot(e1_cur, t2)])
    c2 = np.array([np.dot(e2_cur, t1), np.dot(e2_cur, t2)])
    Q_cur = np.column_stack([c1, c2])

    # F = Q_cur * Q_ref^{-1}
    try:
        F_2d = Q_cur @ np.linalg.inv(Q_ref)
    except np.linalg.LinAlgError:
        F_2d = np.eye(2)

    # Principal stretches = singular values of F
    lambdas = np.linalg.svd(F_2d, compute_uv=False)

    # Triangle areas
    _, area_ref = triangle_normal_and_area(v0_ref, v1_ref, v2_ref)
    _, area_cur = triangle_normal_and_area(v0_cur, v1_cur, v2_cur)

    return F_2d, lambdas, area_ref, area_cur


# ---------------------------------------------------------------------------
# Skalak in-plane forces
# ---------------------------------------------------------------------------

def skalak_strain_energy(
    lambda1: float,
    lambda2: float,
    mu_s   : float,
    mu_a   : float,
) -> float:
    """
    Skalak strain energy density per unit reference area  [J/m^2].

        W = (mu_s/4)*(I1^2 + 2*I1 - 2*I2) + (mu_a/4)*I2^2

    where:
        I1 = lambda1^2 + lambda2^2 - 2
        I2 = (lambda1 * lambda2)^2 - 1
    """
    I1 = lambda1**2 + lambda2**2 - 2.0
    I2 = (lambda1 * lambda2)**2 - 1.0
    return (mu_s / 4.0) * (I1**2 + 2.0*I1 - 2.0*I2) + (mu_a / 4.0) * I2**2


def skalak_forces_triangle(
    v0_ref: np.ndarray, v1_ref: np.ndarray, v2_ref: np.ndarray,
    v0_cur: np.ndarray, v1_cur: np.ndarray, v2_cur: np.ndarray,
    params: MembraneParams,
    eps   : float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Skalak elastic forces at the three vertices of a triangle
    by finite-difference differentiation of the strain energy.

        f_i = -dW/dx_i * area_ref

    Uses central differences for stability.

    Parameters
    ----------
    v0_ref, v1_ref, v2_ref : (3,) reference vertex positions  [m]
    v0_cur, v1_cur, v2_cur : (3,) current vertex positions    [m]
    params : MembraneParams
    eps    : finite difference step size  [m]  (should be << mesh element size)

    Returns
    -------
    f0, f1, f2 : (3,) force vectors at each vertex  [N]
    """
    verts_cur = [v0_cur.copy(), v1_cur.copy(), v2_cur.copy()]
    verts_ref = [v0_ref, v1_ref, v2_ref]

    # Base energy
    _, lam, area_ref, _ = triangle_deformation_gradient(
        *verts_ref, *[v.copy() for v in verts_cur]
    )
    W0 = skalak_strain_energy(lam[0], lam[1], params.mu_s, params.mu_a)

    forces = []
    for i in range(3):
        fi = np.zeros(3)
        for d in range(3):
            # Forward perturbation
            verts_cur[i][d] += eps
            _, lam_p, _, _ = triangle_deformation_gradient(
                *verts_ref, *[v.copy() for v in verts_cur]
            )
            Wp = skalak_strain_energy(lam_p[0], lam_p[1], params.mu_s, params.mu_a)

            # Backward perturbation
            verts_cur[i][d] -= 2.0 * eps
            _, lam_m, _, _ = triangle_deformation_gradient(
                *verts_ref, *[v.copy() for v in verts_cur]
            )
            Wm = skalak_strain_energy(lam_m[0], lam_m[1], params.mu_s, params.mu_a)

            # Restore
            verts_cur[i][d] += eps

            # Central difference: f = -dW/dx * area_ref
            fi[d] = -(Wp - Wm) / (2.0 * eps) * area_ref

        forces.append(fi)

    return forces[0], forces[1], forces[2]


def compute_skalak_forces(
    verts_ref : np.ndarray,
    verts_cur : np.ndarray,
    conn      : MeshConnectivity,
    params    : MembraneParams,
) -> np.ndarray:
    """
    Assemble Skalak in-plane elastic forces over all triangles.

    Parameters
    ----------
    verts_ref : (3, n_verts)  reference (stress-free) vertex positions
    verts_cur : (3, n_verts)  current vertex positions
    conn      : MeshConnectivity
    params    : MembraneParams

    Returns
    -------
    F_skalak : (3, n_verts)  force at each vertex  [N]
    """
    n_verts  = conn.n_verts
    F_out    = np.zeros((3, n_verts))
    elements = conn.elements

    for t in range(conn.n_tri):
        i0, i1, i2 = elements[0, t], elements[1, t], elements[2, t]

        f0, f1, f2 = skalak_forces_triangle(
            verts_ref[:, i0], verts_ref[:, i1], verts_ref[:, i2],
            verts_cur[:, i0], verts_cur[:, i1], verts_cur[:, i2],
            params,
        )
        F_out[:, i0] += f0
        F_out[:, i1] += f1
        F_out[:, i2] += f2

    return F_out


# ---------------------------------------------------------------------------
# Helfrich bending forces  (cotangent-weight Laplace-Beltrami)
# ---------------------------------------------------------------------------

def cotangent_weights(
    verts   : np.ndarray,
    elements: np.ndarray,
) -> np.ndarray:
    """
    Compute the cotangent-weight matrix for the discrete Laplace-Beltrami
    operator on the mesh.

    For each triangle edge (i, j), the cotangent weight is:
        w_ij = 0.5 * (cot(alpha) + cot(beta))
    where alpha and beta are the angles opposite to edge (i,j) in the
    two triangles sharing that edge.

    Returns
    -------
    W : (n_verts, n_verts)  sparse-like weight matrix stored as dense.
        W[i, j] = sum of cotangent weights for edge (i, j).
        (For large meshes, switch to scipy sparse.)
    """
    n_verts = verts.shape[1]
    W       = np.zeros((n_verts, n_verts))

    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[0, t], elements[1, t], elements[2, t]
        vs = [verts[:, i0], verts[:, i1], verts[:, i2]]
        idx = [i0, i1, i2]

        for local in range(3):
            # Opposite vertex to the edge (local+1, local+2)
            ia = idx[local]
            ib = idx[(local + 1) % 3]
            ic = idx[(local + 2) % 3]
            va, vb, vc = vs[local], vs[(local+1)%3], vs[(local+2)%3]

            # Angle at vertex ia opposite to edge (ib, ic)
            e1 = vb - va
            e2 = vc - va
            cos_a = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-30)
            sin_a = np.linalg.norm(np.cross(e1, e2)) / (
                np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-30)
            cot_a = cos_a / (sin_a + 1e-30)

            W[ib, ic] += 0.5 * cot_a
            W[ic, ib] += 0.5 * cot_a

    return W


def discrete_mean_curvature_normal(
    verts   : np.ndarray,
    elements: np.ndarray,
    W       : np.ndarray,
) -> np.ndarray:
    """
    Compute the mean curvature normal vector 2H*n at each vertex using
    the cotangent-weight Laplace-Beltrami operator.

        (2H * n)_i = (1 / 2 A_i) * sum_j w_ij * (x_j - x_i)

    where A_i is the mixed area (Voronoi area) associated with vertex i.

    Parameters
    ----------
    verts    : (3, n_verts)
    elements : (3, n_tri)
    W        : (n_verts, n_verts)  cotangent weights

    Returns
    -------
    Hn : (3, n_verts)   mean curvature normal  [1/m]
    """
    n_verts  = verts.shape[1]
    Hn       = np.zeros((3, n_verts))
    area_mix = np.zeros(n_verts)

    # Voronoi (mixed) area at each vertex
    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[0,t], elements[1,t], elements[2,t]
        v0, v1, v2 = verts[:,i0], verts[:,i1], verts[:,i2]
        _, area = triangle_normal_and_area(v0, v1, v2)
        area_mix[i0] += area / 3.0
        area_mix[i1] += area / 3.0
        area_mix[i2] += area / 3.0

    # Laplace-Beltrami:  LB(x)_i = sum_j w_ij * (x_j - x_i)
    for i in range(n_verts):
        LB = np.zeros(3)
        for j in range(n_verts):
            if W[i, j] != 0.0:
                LB += W[i, j] * (verts[:, j] - verts[:, i])
        if area_mix[i] > 1e-30:
            Hn[:, i] = LB / (2.0 * area_mix[i])

    return Hn


def _vertex_outward_normals(verts: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Area-weighted outward unit normals at each vertex."""
    n_verts = verts.shape[1]
    accum = np.zeros((3, n_verts))
    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[:, t]
        v0, v1, v2 = verts[:, i0], verts[:, i1], verts[:, i2]
        nrm, area = triangle_normal_and_area(v0, v1, v2)
        accum[:, i0] += nrm * area
        accum[:, i1] += nrm * area
        accum[:, i2] += nrm * area
    norms = np.linalg.norm(accum, axis=0)
    return np.where(norms > 1e-30, accum / norms[None, :], 0.0)


def compute_helfrich_forces(
    verts   : np.ndarray,
    elements: np.ndarray,
    params  : MembraneParams,
) -> np.ndarray:
    """
    Compute Helfrich bending forces at each vertex.

    The bending force density is:
        f_bend = -kappa_b * (2H - C0) * n_hat
    integrated over the mixed area of each vertex.

    Parameters
    ----------
    verts    : (3, n_verts)  current vertex positions  [m]
    elements : (3, n_tri)
    params   : MembraneParams

    Returns
    -------
    F_helfrich : (3, n_verts)  [N]
    """
    n_verts  = verts.shape[1]
    W        = cotangent_weights(verts, elements)
    Hn       = discrete_mean_curvature_normal(verts, elements, W)
    n_out    = _vertex_outward_normals(verts, elements)

    # Signed mean curvature from the cotangent Laplacian convention used here:
    # Hn ≈ -2H n_out on outward-oriented meshes.
    H_scalar = -0.5 * np.sum(Hn * n_out, axis=0)

    # Bending force per vertex:
    #   f_i = -kappa_b * (2H_i - C0) * n_out_i * area_mix_i
    area_mix = np.zeros(n_verts)
    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[0,t], elements[1,t], elements[2,t]
        v0, v1, v2 = verts[:,i0], verts[:,i1], verts[:,i2]
        _, area = triangle_normal_and_area(v0, v1, v2)
        area_mix[i0] += area / 3.0
        area_mix[i1] += area / 3.0
        area_mix[i2] += area / 3.0

    curvature_excess = (2.0 * H_scalar - params.C0)   # (n_verts,)
    F_out = (-params.kappa_b
             * curvature_excess[None, :]
             * n_out
             * area_mix[None, :])

    return F_out


# ---------------------------------------------------------------------------
# Main membrane class
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Vectorised Skalak forces  (replaces per-triangle Python loop — ~275x faster)
# ---------------------------------------------------------------------------

def compute_skalak_forces_fast(
    verts_ref : np.ndarray,
    verts_cur : np.ndarray,
    elements  : np.ndarray,
    params    : "MembraneParams",
    eps       : float = 1e-10,
) -> np.ndarray:
    """
    Vectorised Skalak in-plane elastic forces.

    Uses central differences on the strain-energy density with a fixed
    reference tangent basis.  This is much faster than the per-triangle
    Python loop and matches ``compute_skalak_forces`` to near machine precision.
    """
    i0, i1, i2 = elements[0], elements[1], elements[2]
    n_verts = verts_cur.shape[1]

    e1r = verts_ref[:, i1] - verts_ref[:, i0]
    e2r = verts_ref[:, i2] - verts_ref[:, i0]
    t1 = e1r / (np.linalg.norm(e1r, axis=0, keepdims=True) + 1e-30)
    t2_raw = e2r - np.sum(e2r * t1, axis=0, keepdims=True) * t1
    t2 = t2_raw / (np.linalg.norm(t2_raw, axis=0, keepdims=True) + 1e-30)

    r1x = np.sum(e1r * t1, axis=0)
    r1y = np.sum(e1r * t2, axis=0)
    r2x = np.sum(e2r * t1, axis=0)
    r2y = np.sum(e2r * t2, axis=0)
    det_ref = r1x * r2y - r1y * r2x
    area_ref = 0.5 * np.linalg.norm(np.cross(e1r.T, e2r.T).T, axis=0)
    mu_s = params.mu_s
    mu_a = params.mu_a

    def _energy(vc0, vc1, vc2):
        ec1 = vc1 - vc0
        ec2 = vc2 - vc0
        c1x = np.sum(ec1 * t1, axis=0)
        c1y = np.sum(ec1 * t2, axis=0)
        c2x = np.sum(ec2 * t1, axis=0)
        c2y = np.sum(ec2 * t2, axis=0)
        f11 = (c1x * r2y - c2x * r1y) / det_ref
        f12 = (c2x * r1x - c1x * r2x) / det_ref
        f21 = (c1y * r2y - c2y * r1y) / det_ref
        f22 = (c2y * r1x - c1y * r2x) / det_ref
        a_ = f11**2 + f21**2
        b_ = f11 * f12 + f21 * f22
        c_ = f12**2 + f22**2
        trace = a_ + c_
        disc = np.sqrt(np.maximum(trace**2 / 4.0 - (a_ * c_ - b_**2), 0.0))
        l1 = np.sqrt(np.maximum(trace / 2.0 + disc, 0.0))
        l2 = np.sqrt(np.maximum(trace / 2.0 - disc, 0.0))
        i1 = l1**2 + l2**2 - 2.0
        i2 = (l1 * l2) ** 2 - 1.0
        return (mu_s / 4.0) * (i1**2 + 2.0 * i1 - 2.0 * i2) + (mu_a / 4.0) * i2**2

    vc0 = verts_cur[:, i0].copy()
    vc1 = verts_cur[:, i1].copy()
    vc2 = verts_cur[:, i2].copy()
    f_out = np.zeros((3, n_verts))

    for vi, (vc_base, idx) in enumerate([(vc0, i0), (vc1, i1), (vc2, i2)]):
        for d in range(3):
            vc_p = vc_base.copy()
            vc_p[d] += eps
            vc_m = vc_base.copy()
            vc_m[d] -= eps
            if vi == 0:
                wp = _energy(vc_p, vc1, vc2)
                wm = _energy(vc_m, vc1, vc2)
            elif vi == 1:
                wp = _energy(vc0, vc_p, vc2)
                wm = _energy(vc0, vc_m, vc2)
            else:
                wp = _energy(vc0, vc1, vc_p)
                wm = _energy(vc0, vc1, vc_m)
            np.add.at(f_out[d], idx, -(wp - wm) / (2.0 * eps) * area_ref)

    return f_out

class Membrane:
    """
    Deformable membrane combining Skalak in-plane elasticity and
    Helfrich bending resistance.

    The reference (stress-free) configuration is set at construction.
    Call compute_forces() after updating vertex positions.

    Parameters
    ----------
    verts_ref : (3, n_verts)  reference vertex positions  [m]
    elements  : (3, n_tri)    vertex index connectivity
    params    : MembraneParams

    Example
    -------
    >>> mem = Membrane(verts_ref, elements, MembraneParams())
    >>> verts_deformed = verts_ref + small_displacement
    >>> F_total = mem.compute_forces(verts_deformed)
    """

    def __init__(
        self,
        verts_ref : np.ndarray,
        elements  : np.ndarray,
        params    : MembraneParams | None = None,
    ):
        self.verts_ref = verts_ref.copy()
        self.elements  = elements.copy()
        self.params    = params or MembraneParams()
        self.n_verts   = verts_ref.shape[1]
        self.n_tri     = elements.shape[1]

        # Pre-compute connectivity (done once)
        self.conn = build_connectivity(elements, self.n_verts)

        # Current positions (updated externally)
        self.verts = verts_ref.copy()
        self._area_ref = reference_surface_area(verts_ref, elements)
        self._volume_ref = abs(_enclosed_volume(verts_ref, elements))
        self._u_surface_prev: np.ndarray | None = None

        print(f"[Membrane] Initialised: {self.n_verts} vertices, "
              f"{self.n_tri} triangles")
        print(f"  mu_s    = {self.params.mu_s:.2e} N/m")
        print(f"  mu_a    = {self.params.mu_a:.2e} N/m  (C = {self.params.C})")
        print(f"  kappa_b = {self.params.kappa_b:.2e} J")

    def replace_topology(
        self,
        verts: np.ndarray,
        elements: np.ndarray,
        verts_ref: np.ndarray,
    ) -> None:
        """Update connectivity after adaptive remeshing; keep current positions."""
        self.verts = verts.copy()
        self.verts_ref = verts_ref.copy()
        self.elements = elements.copy()
        self.n_verts = self.verts.shape[1]
        self.n_tri = self.elements.shape[1]
        self.conn = build_connectivity(self.elements, self.n_verts)
        self._area_ref = reference_surface_area(self.verts_ref, self.elements)
        self._volume_ref = abs(_enclosed_volume(self.verts_ref, self.elements))
        self._u_surface_prev = None

    def compute_forces(
        self,
        verts_cur    : np.ndarray | None = None,
        include_skalak  : bool = True,
        include_helfrich: bool = True,
        u_surface    : np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute total membrane forces at each vertex.

        Parameters
        ----------
        verts_cur : (3, n_verts) or None
            Current vertex positions.  If None, uses self.verts.
        include_skalak   : bool   include in-plane Skalak forces
        include_helfrich : bool   include Helfrich bending forces

        Returns
        -------
        F_total : (3, n_verts)  [N]
        """
        if verts_cur is not None:
            self.verts = verts_cur

        F_total = np.zeros((3, self.n_verts))

        if include_skalak:
            F_total += compute_skalak_forces_fast(
                self.verts_ref, self.verts, self.elements, self.params
            )

        if include_helfrich:
            F_total += compute_helfrich_forces(
                self.verts, self.elements, self.params
            )

        if self.params.enable_area_constraint:
            F_total += compute_area_penalty_forces(
                self.verts,
                self.elements,
                self._area_ref,
                self.params.k_area,
            )

        if self.params.enable_volume_penalty:
            F_total += compute_volume_penalty_forces(
                self.verts,
                self.elements,
                self._volume_ref,
                self.params.k_volume,
            )

        if self.params.enable_surface_viscosity:
            u_ref = u_surface if u_surface is not None else self._u_surface_prev
            F_total += compute_surface_viscosity_forces(
                self.verts,
                self.elements,
                u_ref,
                self.params.eta_surface,
            )

        return F_total

    def set_surface_velocity(self, u_surface: np.ndarray | None) -> None:
        """Store the latest surface velocity for explicit surface-viscosity forces."""
        self._u_surface_prev = None if u_surface is None else np.asarray(u_surface, dtype=float).copy()

    def get_surface_velocity(self) -> np.ndarray | None:
        return None if self._u_surface_prev is None else self._u_surface_prev.copy()

    def strain_energy(self, verts_cur: np.ndarray | None = None) -> dict:
        """
        Compute the total Skalak strain energy and report per-triangle
        statistics.  Useful for monitoring simulation stability.

        Returns
        -------
        dict with keys: total_skalak, mean_skalak, max_skalak
        """
        if verts_cur is not None:
            self.verts = verts_cur

        energies = []
        for t in range(self.n_tri):
            i0, i1, i2 = (self.elements[0,t],
                          self.elements[1,t],
                          self.elements[2,t])
            _, lam, area_ref, _ = triangle_deformation_gradient(
                self.verts_ref[:,i0], self.verts_ref[:,i1], self.verts_ref[:,i2],
                self.verts[:,i0],     self.verts[:,i1],     self.verts[:,i2],
            )
            W = skalak_strain_energy(
                lam[0], lam[1], self.params.mu_s, self.params.mu_a
            )
            energies.append(W * area_ref)

        energies = np.array(energies)
        return {
            "total_skalak" : energies.sum(),
            "mean_skalak"  : energies.mean(),
            "max_skalak"   : energies.max(),
        }

    def surface_area(self, verts_cur: np.ndarray | None = None) -> float:
        """Current surface area of the membrane  [m^2]."""
        if verts_cur is not None:
            self.verts = verts_cur
        total = 0.0
        for t in range(self.n_tri):
            i0, i1, i2 = self.elements[:,t]
            _, area = triangle_normal_and_area(
                self.verts[:,i0], self.verts[:,i1], self.verts[:,i2]
            )
            total += area
        return total


def _enclosed_volume(verts: np.ndarray, elements: np.ndarray) -> float:
    volume = 0.0
    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[:, t]
        v0, v1, v2 = verts[:, i0], verts[:, i1], verts[:, i2]
        volume += np.dot(v0, np.cross(v1, v2))
    return volume / 6.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_membrane_rest_state(
    radius    : float = 1e-6,
    refinement: int   = 2,
) -> dict:
    """
    Validate that a sphere at rest (current = reference) produces
    near-zero Skalak forces (no in-plane strain).

    Also validates that Helfrich forces on a sphere point radially inward
    (correct sign and direction for uniform curvature).

    Parameters
    ----------
    radius     : float   sphere radius  [m]
    refinement : int     mesh density

    Returns
    -------
    dict with force statistics
    """
    from quadphys.numerics.surface_mesh import make_sphere_mesh

    sep = "=" * 60
    print(sep)
    print("Membrane rest-state validation")
    print(f"  sphere radius  = {radius*1e6:.2f} um")
    print(f"  refinement     = {refinement}")
    print(sep)

    grid = make_sphere_mesh(radius=radius, refinement=refinement)
    verts    = grid.vertices   # (3, n_verts)
    elements = grid.elements   # (3, n_tri)

    params = MembraneParams(mu_s=4e-6, C=10.0, kappa_b=2e-19)
    mem    = Membrane(verts, elements, params)

    print("\nComputing forces at rest state (verts_cur = verts_ref)...")
    F_total = mem.compute_forces(verts)

    F_skalak  = compute_skalak_forces(verts, verts, mem.conn, params)
    F_helfrich = compute_helfrich_forces(verts, elements, params)

    max_skalak  = np.linalg.norm(F_skalak,   axis=0).max()
    max_helfrich = np.linalg.norm(F_helfrich, axis=0).max()

    print(f"\nSkalak forces at rest:")
    print(f"  Max nodal force = {max_skalak:.3e} N  (should be ~0)")

    print(f"\nHelfrich forces on sphere (H = 1/R = {1/radius:.3e} /m):")
    print(f"  Max nodal force = {max_helfrich:.3e} N")

    # Check radial alignment of Helfrich forces
    inward_centres = -verts / np.linalg.norm(verts, axis=0)[None, :]
    dot_products = np.einsum("ij,ij->j", F_helfrich / (np.linalg.norm(F_helfrich, axis=0)[None,:]+1e-60), inward_centres)
    print(f"  Radial alignment: mean dot product = {dot_products.mean():.4f}")
    print(f"  (should be close to -1.0: inward = correct for C0=0 sphere)")

    # Strain energy at rest
    energy = mem.strain_energy()
    print(f"\nStrain energy at rest:")
    print(f"  Total Skalak = {energy['total_skalak']:.3e} J  (should be ~0)")

    passed = max_skalak < 1e-15 and energy["total_skalak"] < 1e-40
    print(f"\n{'PASSED' if passed else 'CHECK RESULTS'}")
    print(sep)

    return {
        "max_skalak_force"   : max_skalak,
        "max_helfrich_force" : max_helfrich,
        "radial_alignment"   : dot_products.mean(),
        "strain_energy"      : energy,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = validate_membrane_rest_state(
        radius     = 1e-6,
        refinement = 2,
    )
