"""
quadphys.core.fsi
=================
Fluid-Structure Interaction (FSI) coupling for a deformable cell
in Stokes flow.

Physics
-------
A deformable cell is modelled as a closed elastic membrane enclosing
a viscous fluid, immersed in an outer viscous fluid.  At each timestep
the following balance holds at every point on the membrane:

    f_fluid_outer(x) - f_fluid_inner(x) + f_elastic(x) = 0

In the Stokes (Re=0) limit and for the first matched-viscosity backend,
this reduces to:

    The surface velocity u(x) is determined by a Stokes mobility
    problem driven by the elastic membrane forces.

The coupling algorithm (explicit first-order, Pozrikidis 2003):

    1. Compute elastic forces  f_e = F_skalak + F_helfrich  [N/vertex]
    2. Convert membrane forces into a Stokes surface velocity
    3. Add background flow if present
    4. Recover the surface velocity field u(x)
    5. Update vertex positions:  x(t+dt) = x(t) + u(x) * dt
    6. Optionally add Brownian kicks: dx_B ~ N(0, 2*D*dt)

Step 2 detail
-------------
The initial fluid backend applies a regularized single-layer mobility:

    u_i = (1/8*pi*eta) * sum_j G_eps(x_i - x_j) F_j

This deliberately avoids the unreliable centroid double-layer quadrature.
The interface is kept small so a later volume-FEM backend can replace it.

Timestep stability
------------------
The explicit scheme is conditionally stable.  The critical timestep is:

    dt_crit ~ eta * h^3 / kappa_b   (bending-dominated)
    dt_crit ~ eta * h   / mu_s      (shear-dominated)

where h is the mesh element size.  A good default is:

    dt = 0.1 * min(dt_crit_bend, dt_crit_shear)

Volume conservation
-------------------
The incompressibility of the enclosed fluid means the enclosed volume
should remain constant.  We monitor volume drift and apply a small
global penalty correction each step (Pozrikidis volume correction).

References
----------
[1] Pozrikidis (2003). Modeling and Simulation of Capsules and Cells.
[2] Sui et al. (2008). A full-scale numerical study of RBC aggregation.
[3] Freund (2007). Leukocyte margination in a model microvessel.
[4] Lac et al. (2004). Spherical capsules in 3D unbounded Stokes flow.

Author:  Emir Erdem
Licence: MIT
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable

import scipy.sparse.linalg as spla


class SolverCancelled(Exception):
    """Raised inside a step when the user requests stop/pause, so the run can be
    interrupted promptly even mid-solve rather than only at step boundaries."""

from quadphys.numerics.surface_mesh import make_sphere_mesh
from quadphys.numerics.fsi_fluid import SurfaceStokesMobilitySolver
from quadphys.core.membrane import (
    Membrane, MembraneParams,
    triangle_normal_and_area,
)


# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------

@dataclass
class FSIParams:
    """
    Runtime parameters for the FSI time-stepper.

    Attributes
    ----------
    dt              : float   timestep [s].  Use estimate_dt() if unsure.
    n_steps         : int     number of timesteps to run
    eta             : float   fluid dynamic viscosity [Pa*s]  (outer fluid)
    eta_outer       : float   outer fluid viscosity [Pa*s]
    viscosity_ratio : float   inner/outer viscosity ratio (cytoplasm/plasma)
    kBT             : float   thermal energy [J].  Set 0 to disable Brownian.
    volume_correct  : bool    apply enclosed-volume correction each step
    vol_tol         : float   max fractional volume drift before correction
    save_every      : int     save snapshot every this many steps
    verbose         : bool    print step summary
    """
    dt             : float = 1e-6        # s
    n_steps        : int   = 100
    eta            : float = 1e-3        # Pa*s  (outer fluid; kept for compatibility)
    eta_outer      : float = 1e-3        # Pa*s
    viscosity_ratio: float = 1.0
    kBT            : float = 0.0         # J; set > 0 to enable Brownian (use a stepper for production)
    volume_correct : bool  = True
    vol_tol        : float = 0.0001      # kept for API compat; correction now runs every step
    save_every     : int   = 10
    verbose        : bool  = True
    compute_hydro  : bool  = False   # compute F/T via GMRES each saved step (slow)
    max_displacement_fraction: float = 0.1  # cap |u|*dt to this fraction of mesh element size
    warn_on_velocity_clamp   : bool  = True
    adaptive_dt    : bool  = False  # sub-step when external forces would trigger clamp
    force_ramp_steps: int  = 0      # linearly ramp external forces from 0→1 over this many steps
    # Accurate mode: drive the membrane elastic force through the SAME hydrodynamic
    # mobility as the flow (a consistent immersed-boundary coupling) instead of the
    # fast local "deadbeat" corrector. This captures steady tank-treading / shear
    # deformation faithfully but is stiffer, so it auto-enables sub-stepping and
    # generally needs a smaller dt. Default False keeps the fast, stable path.
    consistent_elastic_mobility: bool = False
    # Area-incompressibility projection: enforce (near-)constant total membrane
    # surface area each step via a geometric projection (alternating area-Newton +
    # radial-volume steps), analogous to the enclosed-volume correction. A real RBC
    # membrane is area-incompressible; without this the accurate coupling must hold
    # area purely dynamically through the stiff Skalak area force, which is what made
    # the accurate mode time-step sensitive (it could oscillate / blow up at larger
    # dt). Projecting area removes the stiffest mode from the dynamics, making the
    # accurate mode robust across flow strength and dt.  Default False preserves the
    # legacy fast-path behaviour; run_pipeline auto-enables it with the accurate mode.
    area_correct   : bool  = False
    area_tol       : float = 1.0e-4   # fractional area drift tolerated before projecting
    # Stiffness-aware sub-stepping floor: in accurate mode, guarantee each sub-step is
    # no larger than this factor times the residual membrane stability limit
    # (eta*h/mu_s, i.e. the shear mode — the stiff area mode is handled geometrically
    # by the area projection). This keeps the mobility-coupled elastic response stable
    # regardless of the user's dt: e.g. at the calibration point (eta=1e-3, h≈1.9 µm,
    # mu_s=4e-6 N/m) a bare dt=2e-5 s oscillates while dt≤1e-5 s is stable, so the
    # floor sub-steps any dt down to an effective dt_sub≈1e-5 s. Empirically calibrated
    # to the regularized-mobility backend; conservative (only ever *raises* n_sub).
    stiffness_substep_safety: float = 0.02
    # Implicit (backward-Euler) membrane integration — milestone 1 of the robust
    # shape solver. When True (and consistent_elastic_mobility is on), the stiff
    # membrane elastic response is advanced implicitly via a matrix-free
    # Newton--Krylov solve, which is unconditionally stable for the linear elastic
    # part: it removes the time-step-driven blow-up of the explicit accurate mode and
    # lets a stiff (near-incompressible) Skalak area modulus be used without tiny dt.
    # External/optical/acoustic forces and the background flow stay explicit (they are
    # not stiff). Default False. Experimental; best with the surface-mobility mobility
    # (each Newton--Krylov residual applies the mobility once).
    implicit_membrane      : bool  = False
    implicit_newton_tol    : float = 1.0e-3   # relative residual tolerance
    implicit_max_newton     : int  = 12       # max Newton-Krylov iterations
    # Use the exact analytic Skalak tangent stiffness for the implicit Newton
    # Jacobian (milestone 2). When False, the Jacobian is formed by
    # finite-differencing the elastic force (the legacy path). The analytic
    # tangent removes the FD noise, so GMRES can use a tighter tolerance and the
    # step is a genuine Newton step for the dominant in-plane response. Ignored
    # for membranes that do not expose a Skalak reference (multicell / rigid),
    # which transparently fall back to the finite-difference Jacobian.
    implicit_analytic_tangent: bool = True
    # Near-incompressible area law inside the implicit Newton residual (milestone 3).
    # Adds a global area penalty F = −k (A−A_ref)/A_ref ∇A to the stiff implicit
    # force and its Jacobian matvec (−k/A_ref (∇A·w) ∇A), so area is enforced during
    # the backward-Euler step instead of by the post-step geometric projection.
    # Mutually exclusive with ``area_correct`` (projection is skipped when this is on).
    # Requires ``implicit_membrane`` and ``consistent_elastic_mobility``.
    implicit_area_law: bool = False
    # Adaptive surface remeshing (milestone 4): subdivide once when triangle
    # aspect ratio exceeds ``remesh_max_aspect_ratio`` or triangles degenerate.
    adaptive_remesh: bool = False
    remesh_max_aspect_ratio: float = 10.0
    remesh_max_vertices: int = 12_000
    remesh_check_every: int = 1

    def __post_init__(self) -> None:
        self.eta = self.eta_outer


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def enclosed_volume(verts: np.ndarray, elements: np.ndarray) -> float:
    """
    Compute the enclosed volume of a closed triangulated surface using
    the divergence theorem:

        V = (1/6) * sum_triangles  v0 . (v1 x v2)

    Parameters
    ----------
    verts    : (3, n_verts)
    elements : (3, n_tri)

    Returns
    -------
    V : float  [m^3]   signed; positive for outward-pointing normals
    """
    v0 = verts[:, elements[0]]   # (3, n_tri)
    v1 = verts[:, elements[1]]
    v2 = verts[:, elements[2]]
    # Vectorised triple product: sum of v0 · (v1 × v2) over all triangles
    cross = np.cross(v1, v2, axis=0)  # (3, n_tri)
    return float(np.einsum("it,it->", v0, cross)) / 6.0


def vertex_normals(verts: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """
    Compute area-weighted average outward normals at each vertex.

    Returns
    -------
    n : (3, n_verts)  unit normals
    """
    n_verts = verts.shape[1]
    v0 = verts[:, elements[0]]   # (3, n_tri)
    v1 = verts[:, elements[1]]
    v2 = verts[:, elements[2]]
    # Area-weighted triangle normals: cross product magnitude = 2 × triangle area
    edge1 = v1 - v0
    edge2 = v2 - v0
    weighted_normals = np.cross(edge1, edge2, axis=0)  # (3, n_tri), magnitude = 2*area

    N = np.zeros((3, n_verts))
    for local_idx in range(3):
        np.add.at(N, (slice(None), elements[local_idx]), weighted_normals)

    norms = np.linalg.norm(N, axis=0)
    return np.where(norms > 1e-30, N / norms[None, :], 0.0)


def interpolate_vertex_to_centroid(
    f_vertex : np.ndarray,
    elements : np.ndarray,
) -> np.ndarray:
    """
    Interpolate a per-vertex field to triangle centroids (simple average).

    Parameters
    ----------
    f_vertex : (3, n_verts)
    elements : (3, n_tri)

    Returns
    -------
    f_centroid : (3, n_tri)
    """
    return (f_vertex[:, elements[0]] + f_vertex[:, elements[1]] + f_vertex[:, elements[2]]) / 3.0


def interpolate_centroid_to_vertex(
    f_centroid : np.ndarray,
    elements   : np.ndarray,
    n_verts    : int,
) -> np.ndarray:
    """
    Scatter centroid values back to vertices (simple count average).

    Parameters
    ----------
    f_centroid : (3, n_tri)
    elements   : (3, n_tri)
    n_verts    : int

    Returns
    -------
    f_vertex : (3, n_verts)
    """
    f_v    = np.zeros((3, n_verts))
    counts = np.zeros(n_verts)
    for local_idx in range(3):
        np.add.at(f_v, (slice(None), elements[local_idx]), f_centroid)
        np.add.at(counts, elements[local_idx], 1)
    return f_v / np.maximum(counts[None, :], 1)


# ---------------------------------------------------------------------------
# Snapshot storage
# ---------------------------------------------------------------------------

@dataclass
class Snapshot:
    """One saved state of the simulation."""
    step       : int
    time       : float
    verts      : np.ndarray     # (3, n_verts)  [m]
    F_elastic  : np.ndarray     # (3, n_verts)  [N]
    u_surface  : np.ndarray     # (3, n_verts)  [m/s]
    volume     : float          # [m^3]
    strain_energy : float       # [J]
    F_hydro    : np.ndarray     # (3,) net hydrodynamic force  [N]
    T_hydro    : np.ndarray     # (3,) net hydrodynamic torque [N*m]


# ---------------------------------------------------------------------------
# Main FSI time-stepper
# ---------------------------------------------------------------------------

class FSISolver:
    """
    Explicit first-order FSI time-stepper for a deformable cell in
    Stokes flow.

    Couples a Stokes fluid backend with Membrane (elastic solid).

    Parameters
    ----------
    grid     : bempp_cl Grid   surface mesh (shared by both modules)
    membrane : Membrane        initialised membrane object
    params   : FSIParams       simulation control parameters
    u_inf    : callable or None
               Background flow field:  u_inf(pts (3,N)) -> (3,N) [m/s]
               Examples: shear flow, Poiseuille flow, optical trap flow.
               If None, the fluid is quiescent at infinity.

    Example
    -------
    >>> grid   = make_sphere_mesh(radius=1e-6, refinement=2)
    >>> mem    = Membrane(grid.vertices, grid.elements, MembraneParams())
    >>> p      = FSIParams(dt=1e-6, n_steps=200, kBT=0)
    >>> fsi    = FSISolver(grid, mem, p)
    >>> fsi.assemble()
    >>> history = fsi.run()
    """

    def __init__(
        self,
        grid,
        membrane : Membrane,
        params   : FSIParams,
        u_inf    : Callable | None = None,
        fluid_solver = None,
        brownian_stepper = None,
        external_forces: Callable | None = None,
    ):
        self.grid     = grid
        self.membrane = membrane
        self.params   = params
        self.u_inf    = u_inf
        self.brownian_stepper = brownian_stepper
        self.external_forces = external_forces

        self._fluid = fluid_solver or SurfaceStokesMobilitySolver(
            elements=grid.elements,
            eta=params.eta,
        )
        if fluid_solver is not None and hasattr(self._fluid, "set_surface_elements"):
            self._fluid.set_surface_elements(grid.elements)
        self._assembled  = False
        self.history     : list[Snapshot] = []
        self.time        = 0.0
        self._velocity_clamp_warned = False
        self._implicit_fallback_warned = False
        # Optional callable() -> bool. When it returns True the solver aborts the
        # current step promptly by raising SolverCancelled, so a stop/pause request
        # is honoured even during a slow implicit Newton solve or sub-step loop.
        self.cancel_checker = None

        # Reference volume / area (computed at assembly)
        self._V_ref = None
        self._A_ref = 0.0

        # Exact Skalak tangent stiffness for the implicit Newton solve (built
        # lazily; None for membranes that do not expose a Skalak reference).
        self._skalak_tangent = None
        self._skalak_tangent_ready = False
        # Diagnostics from the most recent implicit membrane update (or None).
        self.last_implicit_diagnostics: dict | None = None
        self.last_remesh_diagnostics: dict | None = None

    def _cancelled(self) -> bool:
        cc = self.cancel_checker
        return bool(cc()) if cc is not None else False

    # ---- Setup --------------------------------------------------------------

    def assemble(self) -> None:
        """Prepare the fluid backend.  Call once before run()."""
        self._fluid.assemble(self.membrane.verts)
        self._V_ref = abs(enclosed_volume(
            self.membrane.verts, self.membrane.elements
        ))
        self._A_ref = self._surface_area(self.membrane.verts)
        print(f"[FSI] Reference volume = {self._V_ref:.4e} m^3")
        if self.params.area_correct:
            print(f"[FSI] Reference area   = {self._A_ref:.4e} m^2 (area-incompressibility projection ON)")
        print(f"[FSI] dt = {self.params.dt:.2e} s,  "
              f"n_steps = {self.params.n_steps}")
        self._assembled = True

    # ---- Timestep stability estimate ----------------------------------------

    @staticmethod
    def estimate_dt(
        h       : float,
        eta     : float,
        mu_s    : float,
        kappa_b : float,
        safety  : float = 0.1,
    ) -> float:
        """
        Estimate a stable explicit timestep.

            dt_shear = safety * eta * h / mu_s
            dt_bend  = safety * eta * h^3 / kappa_b
            dt       = min(dt_shear, dt_bend)

        Parameters
        ----------
        h       : float   typical mesh element size [m]
        eta     : float   viscosity [Pa*s]
        mu_s    : float   shear modulus [N/m]
        kappa_b : float   bending modulus [J]
        safety  : float   safety factor (default 0.1)

        Returns
        -------
        dt : float  [s]
        """
        dt_shear = safety * eta * h / mu_s
        dt_bend  = float("inf") if kappa_b <= 0.0 else safety * eta * h**3 / kappa_b
        dt       = min(dt_shear, dt_bend)
        print(f"[FSI] Stability estimate:")
        print(f"  dt_shear = {dt_shear:.3e} s")
        if np.isfinite(dt_bend):
            print(f"  dt_bend  = {dt_bend:.3e} s")
        else:
            print("  dt_bend  = n/a (bending disabled)")
        print(f"  Recommended dt = {dt:.3e} s")
        return dt

    # ---- Volume correction --------------------------------------------------

    def _volume_correction(self, verts: np.ndarray) -> np.ndarray:
        """
        Restore enclosed volume to V_ref using exact radial scaling.

        Every vertex is scaled radially from the mesh centroid by the
        factor (V_ref / V_cur)^(1/3).  This gives exact volume conservation
        with zero overshoot and is applied unconditionally every timestep,
        keeping drift below floating-point noise.

        This replaces the earlier normal-displacement formula which could
        overshoot by 2x at accumulated drifts above ~0.5%.

        Parameters
        ----------
        verts : (3, n_verts)  current vertex positions

        Returns
        -------
        verts_corrected : (3, n_verts)
        """
        V_cur = enclosed_volume(verts, self.membrane.elements)
        if V_cur <= 0.0 or self._V_ref <= 0.0:
            return verts
        scale    = (self._V_ref / V_cur) ** (1.0 / 3.0)
        centroid = verts.mean(axis=1, keepdims=True)
        return centroid + scale * (verts - centroid)

    # ---- Area-incompressibility projection ----------------------------------

    def _surface_area(self, verts: np.ndarray) -> float:
        """Total triangulated surface area [m^2]."""
        p = verts[:, self.membrane.elements]            # (3, 3, n_tri)
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        return 0.5 * np.linalg.norm(np.cross(a, b, axis=0), axis=0).sum()

    def _area_gradient(self, verts: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Gradient of total surface area w.r.t. every vertex, and the area itself.

        For a triangle (0,1,2) with unit normal n̂, the area gradient w.r.t. a
        vertex is ½ (n̂ × opposite_edge); summed over incident triangles.  Verified
        against finite differences to ~1e-10 relative error.
        """
        E = self.membrane.elements
        p = verts[:, E]                                  # (3, 3, n_tri)
        x0, x1, x2 = p[:, 0], p[:, 1], p[:, 2]
        cr = np.cross(x1 - x0, x2 - x0, axis=0)          # (3, n_tri)
        two_area = np.linalg.norm(cr, axis=0)
        area = 0.5 * two_area.sum()
        nhat = cr / (two_area + 1e-300)
        c0 = 0.5 * np.cross(nhat, x2 - x1, axis=0)
        c1 = 0.5 * np.cross(nhat, x0 - x2, axis=0)
        c2 = 0.5 * np.cross(nhat, x1 - x0, axis=0)
        g = np.zeros_like(verts)
        np.add.at(g.T, E[0], c0.T)
        np.add.at(g.T, E[1], c1.T)
        np.add.at(g.T, E[2], c2.T)
        return g, float(area)

    def _volume_gradient(self, verts: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Gradient of enclosed (signed) volume w.r.t. every vertex, and the volume.

        For V = (1/6) Σ v0·(v1×v2):  ∂V/∂v0 = (v1×v2)/6, and cyclically.
        """
        E = self.membrane.elements
        p = verts[:, E]
        x0, x1, x2 = p[:, 0], p[:, 1], p[:, 2]
        vol = float(np.einsum("it,it->", x0, np.cross(x1, x2, axis=0))) / 6.0
        g = np.zeros_like(verts)
        np.add.at(g.T, E[0], (np.cross(x1, x2, axis=0) / 6.0).T)
        np.add.at(g.T, E[1], (np.cross(x2, x0, axis=0) / 6.0).T)
        np.add.at(g.T, E[2], (np.cross(x0, x1, axis=0) / 6.0).T)
        return g, vol

    def _area_correction(self, verts: np.ndarray) -> np.ndarray:
        """
        Restore total surface area to A_ref *and* enclosed volume to V_ref by a
        joint Gauss--Newton projection onto both constraints simultaneously.

        A pure area step followed by a radial volume rescale would fight each other
        (the rescale re-inflates area), converging to a biased compromise.  Instead
        we move along a combination of the area gradient g_A and the volume gradient
        g_V, Δx = λ_A g_A + λ_V g_V, and solve the 2×2 system that zeroes both
        constraint residuals to first order.  A couple of iterations drive area and
        volume back to reference to well under 0.1%.  This enforces membrane
        area-incompressibility geometrically, removing the stiff area mode from the
        time integration and making the accurate coupling robust across dt.
        """
        if self._A_ref <= 0.0 or self._V_ref is None or self._V_ref <= 0.0:
            return verts
        A_ref, V_ref = self._A_ref, float(self._V_ref)
        if abs(self._surface_area(verts) / A_ref - 1.0) <= self.params.area_tol:
            return verts
        for _ in range(4):
            gA, A = self._area_gradient(verts)
            gV_signed, V_signed = self._volume_gradient(verts)
            # Work with positive volume regardless of mesh orientation.
            sgn = 1.0 if V_signed >= 0.0 else -1.0
            V = sgn * V_signed
            gV = sgn * gV_signed
            cA = A - A_ref
            cV = V - V_ref
            a11 = float(np.sum(gA * gA))
            a12 = float(np.sum(gA * gV))
            a22 = float(np.sum(gV * gV))
            det = a11 * a22 - a12 * a12
            if abs(det) <= 1e-300:
                break
            # Solve [[a11,a12],[a12,a22]] [lamA,lamV]^T = -[cA,cV]^T.
            lamA = (-cA * a22 + cV * a12) / det
            lamV = (-cV * a11 + cA * a12) / det
            verts = verts + lamA * gA + lamV * gV
            if (abs(self._surface_area(verts) / A_ref - 1.0) <= self.params.area_tol
                    and abs(sgn * self._volume_gradient(verts)[1] / V_ref - 1.0) <= 1e-4):
                break
        return verts

    # ---- Implicit global area penalty (milestone 3) -------------------------

    def _implicit_area_penalty_stiffness(self) -> float:
        """Stiffness [N/m] for the gradient-based global area penalty in the implicit solve."""
        if not self.params.implicit_area_law or self._A_ref <= 0.0:
            return 0.0
        params = getattr(self.membrane, "params", None)
        if params is None:
            return 0.0
        k = float(getattr(params, "k_area", 0.0))
        if getattr(params, "enable_area_constraint", False) and k > 0.0:
            return k
        mu_a = float(getattr(params, "mu_a", 0.0))
        if mu_a > 0.0:
            h = float(getattr(self.grid, "minimum_element_diameter", 0.0))
            return max(mu_a / max(h, 1.0e-30), 1.0e-12)
        return 0.0

    def _global_area_penalty_force(self, verts: np.ndarray) -> np.ndarray:
        """F = −k (A−A_ref)/A_ref ∇A  (consistent with the implicit-area Jacobian)."""
        k = self._implicit_area_penalty_stiffness()
        if k <= 0.0:
            return np.zeros_like(verts)
        gA, area = self._area_gradient(verts)
        deficit = (area - self._A_ref) / self._A_ref
        return -k * deficit * gA

    def _global_area_penalty_jacobian_matvec(
        self, verts: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """(∂F_area/∂y) w ≈ −k/A_ref (∇A·w) ∇A  (Gauss–Newton on the scalar area constraint)."""
        k = self._implicit_area_penalty_stiffness()
        if k <= 0.0:
            return np.zeros_like(w)
        gA, _ = self._area_gradient(verts)
        w3 = w.reshape(3, -1) if w.ndim == 1 else w
        coeff = -k / self._A_ref * float(np.sum(gA * w3))
        return (coeff * gA).ravel() if w.ndim == 1 else coeff * gA

    def _update_grid_mesh(self, verts: np.ndarray, elements: np.ndarray) -> None:
        """Sync duck-typed grid objects after topology change."""
        if hasattr(self.grid, "vertices"):
            self.grid.vertices = verts
        if hasattr(self.grid, "elements"):
            self.grid.elements = elements
        if hasattr(self.grid, "minimum_element_diameter"):
            h = float(
                np.min(
                    np.linalg.norm(
                        verts[:, elements[1]] - verts[:, elements[0]], axis=0
                    )
                )
            )
            try:
                setattr(self.grid, "minimum_element_diameter", h)
            except AttributeError:
                pass

    def _maybe_adaptive_remesh(
        self, verts: np.ndarray, elements: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.params.adaptive_remesh:
            return verts, elements
        step_idx = len(self.history)
        if self.params.remesh_check_every > 1 and step_idx % self.params.remesh_check_every != 0:
            return verts, elements

        from quadphys.numerics.adaptive_remesh import refine_surface_if_needed

        new_verts, new_elems, new_ref, info = refine_surface_if_needed(
            verts,
            elements,
            self.membrane.verts_ref,
            max_aspect_ratio=self.params.remesh_max_aspect_ratio,
            max_vertices=self.params.remesh_max_vertices,
        )
        self.last_remesh_diagnostics = info
        if not info.get("refined"):
            return verts, elements

        self.membrane.replace_topology(new_verts, new_elems, new_ref)
        self._update_grid_mesh(new_verts, new_elems)
        if hasattr(self._fluid, "set_surface_elements"):
            self._fluid.set_surface_elements(new_elems)
        self._fluid.assemble(new_verts)
        self._skalak_tangent = None
        self._skalak_tangent_ready = False
        if self.params.verbose:
            print(
                f"[FSI] adaptive remesh: {info.get('n_verts_before')} → "
                f"{info.get('n_verts_after')} vertices"
            )
        return new_verts, new_elems

    def _elastic_force_for_implicit(self, verts: np.ndarray, u_prev) -> np.ndarray:
        """Elastic force for the implicit solve, with optional gradient area penalty."""
        F = self._elastic_force_at(verts, u_prev)
        if not self.params.implicit_area_law:
            return F
        params = getattr(self.membrane, "params", None)
        if params is not None and getattr(params, "enable_area_constraint", False):
            from quadphys.core.constraints import compute_area_penalty_forces

            area_ref = getattr(self.membrane, "_area_ref", self._A_ref)
            F -= compute_area_penalty_forces(
                verts, self.membrane.elements, area_ref, params.k_area
            )
        F += self._global_area_penalty_force(verts)
        return F

    # ---- Brownian kicks -----------------------------------------------------

    def _brownian_displacement(self, verts: np.ndarray) -> np.ndarray:
        """
        Generate Brownian displacement increments for each vertex.

        Uses the simplest approximation: each vertex is treated as an
        independent sphere of effective radius h/2 (mesh element size).

        For the full treatment, the 6x6 diffusion tensor of the whole
        cell should be used (as in the Brownian dynamics module).
        This approximation is valid when kBT << elastic energy scale.

        dx_B ~ N(0,  2 * D_eff * dt)   per vertex per direction
        D_eff = kBT / (6*pi*eta*r_eff)
        """
        kBT = self.params.kBT
        if kBT == 0.0:
            return np.zeros_like(verts)

        h_eff  = self.grid.minimum_element_diameter
        r_eff  = h_eff / 2.0
        D_eff  = kBT / (6.0 * np.pi * self.params.eta * r_eff)
        sigma  = np.sqrt(2.0 * D_eff * self.params.dt)

        return np.random.normal(0.0, sigma, verts.shape)

    # ---- Single timestep ----------------------------------------------------


    def _mesh_quality(self, verts: np.ndarray) -> dict:
        """
        Compute triangle quality metrics to detect mesh distortion.

        Returns min/mean/max aspect ratio and stretch ratio.
        Aspect ratio > 10 indicates severely distorted triangles.
        """
        elements = self.membrane.elements
        n_tri    = elements.shape[1]
        aspect_ratios = np.zeros(n_tri)

        for t in range(n_tri):
            i0, i1, i2 = elements[:, t]
            v0, v1, v2 = verts[:, i0], verts[:, i1], verts[:, i2]
            # Edge lengths
            a = np.linalg.norm(v1 - v0)
            b = np.linalg.norm(v2 - v1)
            c = np.linalg.norm(v0 - v2)
            # Triangle area
            cross = np.cross(v1 - v0, v2 - v0)
            area  = 0.5 * np.linalg.norm(cross)
            # Aspect ratio: longest edge / (2 * inradius)
            # inradius = area / semi-perimeter
            s = (a + b + c) / 2.0
            inr = area / s if s > 0 else 0
            ar  = max(a, b, c) / (2.0 * inr) if inr > 0 else 999.0
            aspect_ratios[t] = ar

        return {
            'min'  : aspect_ratios.min(),
            'mean' : aspect_ratios.mean(),
            'max'  : aspect_ratios.max(),
        }

    def _vertex_forces_for_fluid_solve(
        self,
        F_elastic: np.ndarray,
        F_external: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Forces for ``fluid.solve_velocity`` and whether to add the deadbeat term.

        Accurate mode passes elastic + external through the shared mobility with
        no deadbeat.  On the fast path, external loads still go to the fluid
        backend; elastic forces are included when the backend is configured to
        respond to them (channel-FEM ``force_scale > 0`` or hybrid
        ``surface_mobility_weight > 0``).  Without that, IB spreading and the
        surface-mobility blend never see the membrane, so near-wall lift cannot
        develop even when ``forceScale`` is set in the project file.
        """
        if self.params.consistent_elastic_mobility:
            return F_external + F_elastic, False

        force_scale = float(getattr(self._fluid, "force_scale", 0.0))
        mobility_weight = float(getattr(self._fluid, "surface_mobility_weight", 0.0))
        if force_scale > 0.0 or mobility_weight > 0.0:
            return F_external + F_elastic, True
        return F_external, True

    def _advance_explicit(self, verts, elements, F_elastic, F_external, dt, u_prev):
        """Explicit membrane advance: accurate (consistent-mobility) or fast deadbeat
        corrector, with displacement- and stiffness-based adaptive sub-stepping.
        Returns (verts_new, u_total)."""
        h_mesh = self.grid.minimum_element_diameter
        disp_cap = self.params.max_displacement_fraction * h_mesh

        _mu_s = getattr(getattr(self.membrane, 'params', None), 'mu_s', None)
        if _mu_s is None:
            _mu_s = getattr(self.membrane, 'mu_s', 4.0e-6)
        _mu_s = float(_mu_s)

        F_fluid, use_deadbeat = self._vertex_forces_for_fluid_solve(F_elastic, F_external)
        u_total = self._fluid.solve_velocity(
            verts,
            F_fluid,
            u_inf_func=self.u_inf,
        )
        if use_deadbeat:
            # FAST PATH: local deadbeat elastic corrector (stable at any dt).
            u_elastic = F_elastic * (h_mesh / (_mu_s * dt))
            u_total = u_total + u_elastic

        # ── Euler position update — adaptive sub-stepping / safety clamp ────
        u_max  = np.linalg.norm(u_total, axis=0).max()

        # Sub-step count from two independent criteria:
        #  (a) displacement: keep |u|*dt_sub within the mesh displacement cap;
        #  (b) stiffness (accurate mode only): keep dt_sub below the explicit
        #      stability limit of the stiffest membrane mode (the Skalak area
        #      modulus), so the mobility-coupled elastic response is integrated
        #      stably even when the per-step displacement is tiny.
        n_sub_disp = int(np.ceil(u_max * dt / disp_cap)) if u_max * dt > disp_cap else 1
        n_sub_stiff = 1
        if self.params.consistent_elastic_mobility:
            _mp = getattr(self.membrane, "params", None)
            _mu_s_v = float(getattr(_mp, "mu_s", _mu_s)) if _mp is not None else _mu_s
            _C = float(getattr(_mp, "C", 1.0)) if _mp is not None else 1.0
            _mu_eff = _mu_s_v * max(1.0, _C)
            _kappa_b = float(getattr(_mp, "kappa_b", 0.0)) if _mp is not None else 0.0
            _eta_v = float(self.params.eta)
            _dt_elastic = _eta_v * h_mesh / max(_mu_eff, 1e-30)
            _dt_bend = np.inf if _kappa_b <= 0.0 else _eta_v * h_mesh ** 3 / max(_kappa_b, 1e-300)
            _dt_stiff = self.params.stiffness_substep_safety * min(_dt_elastic, _dt_bend)
            if _dt_stiff > 0.0:
                n_sub_stiff = int(np.ceil(dt / _dt_stiff))

        want_substep = (self.params.adaptive_dt or self.params.consistent_elastic_mobility)
        if want_substep and max(n_sub_disp, n_sub_stiff) > 1:
            n_sub = min(max(n_sub_disp, n_sub_stiff), 256)
            dt_sub = dt / n_sub
            verts_work = verts.copy()
            if self.params.warn_on_velocity_clamp and not self._velocity_clamp_warned:
                print(
                    f"[FSI] adaptive sub-stepping: {n_sub} sub-steps "
                    f"(|u|*dt={u_max * dt:.3e} m, cap={disp_cap:.3e} m)"
                )
                self._velocity_clamp_warned = True
            for _s in range(n_sub):
                if self._cancelled():
                    raise SolverCancelled()
                try:
                    F_e_sub = self.membrane.compute_forces(verts_work, u_surface=u_prev)
                except TypeError:
                    F_e_sub = self.membrane.compute_forces(verts_work)
                F_ex_sub = self._compute_external_forces(verts_work, elements)
                if self.params.force_ramp_steps > 0:
                    step_num = round(self.time / self.params.dt)
                    ramp = min(1.0, (step_num + 1) / self.params.force_ramp_steps)
                    F_ex_sub = F_ex_sub * ramp
                F_sub, use_deadbeat_sub = self._vertex_forces_for_fluid_solve(
                    F_e_sub, F_ex_sub
                )
                u_sub = self._fluid.solve_velocity(
                    verts_work, F_sub, u_inf_func=self.u_inf
                )
                if use_deadbeat_sub:
                    u_sub = u_sub + F_e_sub * (h_mesh / (_mu_s * dt_sub))
                u_sub_max = np.linalg.norm(u_sub, axis=0).max()
                if u_sub_max * dt_sub > disp_cap:
                    u_sub = u_sub * (disp_cap / (u_sub_max * dt_sub + 1e-30))
                verts_work = verts_work + u_sub * dt_sub
            verts_new = verts_work
        else:
            if u_max * dt > disp_cap:
                if self.params.warn_on_velocity_clamp and not self._velocity_clamp_warned:
                    print(
                        "[FSI] WARNING: velocity clamp activated — "
                        f"|u|*dt={u_max * dt:.3e} m exceeds "
                        f"{self.params.max_displacement_fraction:.0%} of h={h_mesh:.3e} m. "
                        "Reduce dt or inspect the setup."
                    )
                    self._velocity_clamp_warned = True
                scale = disp_cap / (u_max * dt + 1e-30)
                u_total = u_total * scale
            verts_new = verts + u_total * dt
        return verts_new, u_total

    # ---- Implicit membrane integration (robust-shape solver, milestone 1) ---

    def _elastic_force_at(self, verts: np.ndarray, u_prev) -> np.ndarray:
        """Membrane elastic force at arbitrary positions (used by the implicit solve)."""
        if hasattr(self.membrane, "compute_forces"):
            try:
                return self.membrane.compute_forces(verts, u_surface=u_prev)
            except TypeError:
                return self.membrane.compute_forces(verts)
        return self.membrane.compute_forces(verts)

    def _get_skalak_tangent(self):
        """Return the analytic Skalak tangent operator, or None if unavailable.

        Built once (mesh + moduli are fixed). Membranes that do not expose a
        Skalak reference configuration (e.g. multicell or rigid wrappers) return
        None, and the caller falls back to the finite-difference Jacobian.
        """
        if self._skalak_tangent_ready:
            return self._skalak_tangent
        self._skalak_tangent_ready = True
        m = self.membrane
        params = getattr(m, "params", None)
        verts_ref = getattr(m, "verts_ref", None)
        elements = getattr(m, "elements", None)
        mu_s = getattr(params, "mu_s", None)
        mu_a = getattr(params, "mu_a", None)
        if verts_ref is None or elements is None or mu_s is None or mu_a is None:
            self._skalak_tangent = None
            return None
        try:
            from quadphys.core.membrane_tangent import SkalakTangent

            self._skalak_tangent = SkalakTangent(
                np.asarray(verts_ref, dtype=float),
                np.asarray(elements),
                float(mu_s),
                float(mu_a),
            )
        except Exception:
            self._skalak_tangent = None
        return self._skalak_tangent

    def _implicit_membrane_update(
        self,
        verts: np.ndarray,
        F_external: np.ndarray,
        dt: float,
        u_prev,
    ) -> np.ndarray:
        """
        Advance the membrane one step with backward Euler on the elastic force.

        Solves the nonlinear system for the new positions ``y``::

            R(y) = y - x_n - dt * ( u_expl + M_n @ F_elastic(y) ) = 0

        where ``u_expl = u_inf(x_n) + M_n @ F_external`` collects the (non-stiff)
        background-flow and external-force contributions treated explicitly, and
        ``M_n @ (.)`` is the hydrodynamic mobility frozen at the current positions
        ``x_n`` (its state-dependence is weak and not the stiff part).  The stiff
        elastic term is implicit, so the scheme is unconditionally stable for the
        linear elastic response — this is what removes the explicit accurate mode's
        time-step-driven blow-up.  Solved matrix-free with Newton iterations, each
        using GMRES on the finite-difference Jacobian--vector product.
        """
        N = verts.shape[1]
        x_n = verts.copy()
        x_flat = x_n.ravel()

        def mob(F: np.ndarray) -> np.ndarray:
            # Mobility frozen at x_n: M_n @ F  (no background flow).
            return self._fluid.solve_velocity(x_n, F, u_inf_func=None)

        u_expl = mob(F_external)
        if self.u_inf is not None:
            u_expl = u_expl + self.u_inf(x_n)

        def residual(y_flat: np.ndarray) -> np.ndarray:
            y = y_flat.reshape(3, N)
            Fy = self._elastic_force_for_implicit(y, u_prev)
            R = y - x_n - dt * (u_expl + mob(Fy))
            return R.ravel()

        # Analytic Skalak tangent (exact Jacobian of the dominant stiff term).
        use_area_jacobian = bool(
            self.params.implicit_area_law and self._implicit_area_penalty_stiffness() > 0.0
        )
        tangent = self._get_skalak_tangent() if self.params.implicit_analytic_tangent else None
        # With the exact tangent the Jacobian is noise-free, so GMRES can be
        # driven harder; the FD path keeps the loose tolerance it was tuned for.
        gmres_rtol = 1.0e-3 if tangent is not None else 0.1

        y_flat = x_flat.copy()
        R = residual(y_flat)
        r0 = float(np.linalg.norm(R)) + 1e-300
        # Relative tolerance on the initial residual only.  Do not scale by
        # ||x|| — that dominates for µm-scale meshes and accepts R ≈ −dt·u_inf
        # (pure advection) as "converged" without updating vertex positions.
        tol_abs = self.params.implicit_newton_tol * r0
        n_newton = 0
        for _newton in range(self.params.implicit_max_newton):
            if self._cancelled():
                raise SolverCancelled()
            if float(np.linalg.norm(R)) <= tol_abs:
                break
            n_newton += 1
            y_cur = y_flat.copy()

            if tangent is not None:
                # Exact Newton on the stiff in-plane response:
                #   J v = v − dt · M_n · (∂F_skalak/∂y) v = v + dt · M_n · (K v)
                y3 = y_cur.reshape(3, N)
                tangent.linearize(y3)

                def Jv(v: np.ndarray) -> np.ndarray:
                    if self._cancelled():
                        raise SolverCancelled()
                    w = v.reshape(3, N)
                    dF = tangent.force_jacobian_matvec(w)  # (∂F/∂y) v  (= −K v)
                    if use_area_jacobian:
                        dF = dF + self._global_area_penalty_jacobian_matvec(y3, w)
                    return v - dt * mob(dF).ravel()
            else:
                Fy_cur = self._elastic_force_for_implicit(y_cur.reshape(3, N), u_prev)

                def Jv(v: np.ndarray) -> np.ndarray:
                    if self._cancelled():
                        raise SolverCancelled()
                    nv = float(np.linalg.norm(v))
                    if nv == 0.0:
                        return v
                    eps = 1.0e-7 * (np.linalg.norm(y_cur) / nv + 1.0)
                    Fp = self._elastic_force_for_implicit(
                        (y_cur + eps * v).reshape(3, N), u_prev
                    )
                    dF = (Fp - Fy_cur) / eps
                    return v - dt * mob(dF).ravel()

            Jop = spla.LinearOperator((3 * N, 3 * N), matvec=Jv)
            # Bounded, inexact linear solve: the outer Newton tolerates a loose GMRES,
            # so cap the iteration budget. This keeps a single step's cost bounded even
            # when the Jacobian is ill-conditioned (a poor step then triggers the outer
            # explicit fallback rather than grinding through thousands of matvecs).
            _restart = int(min(30, 3 * N))
            try:
                dy, _info = spla.gmres(Jop, -R, rtol=gmres_rtol, atol=0.0, maxiter=8, restart=_restart)
            except TypeError:
                # older scipy uses ``tol`` instead of ``rtol``
                dy, _info = spla.gmres(Jop, -R, tol=gmres_rtol, atol=0.0, maxiter=8, restart=_restart)
            if not np.all(np.isfinite(dy)):
                break
            y_flat = y_flat + dy
            R = residual(y_flat)

        # Lightweight diagnostics for validation/tests: how hard the last
        # implicit step worked and whether the analytic tangent was used.
        self.last_implicit_diagnostics = {
            "newton_iters": int(n_newton),
            "residual_ratio": float(np.linalg.norm(R)) / r0,
            "analytic_tangent": tangent is not None,
            "implicit_area_law": use_area_jacobian,
        }
        return y_flat.reshape(3, N)

    def step(self) -> Snapshot:
        """
        Advance the simulation by one timestep and return a Snapshot.

        Algorithm
        ---------
        1. Compute elastic forces on current geometry
        2. Convert elastic forces to surface velocities via BEM mobility
        3. Add background flow contribution
        4. Update vertex positions (Euler step)
        5. Add Brownian kicks
        6. Volume correction
        7. Update BEM centre-of-mass
        """
        verts    = self.membrane.verts
        elements = self.membrane.elements
        dt       = self.params.dt

        # ── 1. Elastic forces ─────────────────────────────────────────────
        u_prev = None
        if hasattr(self.membrane, "get_surface_velocity"):
            u_prev = self.membrane.get_surface_velocity()
        elif hasattr(self.membrane, "_u_surface_prev"):
            u_prev = self.membrane._u_surface_prev

        if hasattr(self.membrane, "compute_forces"):
            try:
                F_elastic = self.membrane.compute_forces(verts, u_surface=u_prev)
            except TypeError:
                F_elastic = self.membrane.compute_forces(verts)
        else:
            F_elastic = self.membrane.compute_forces(verts)

        # ── 2. Optional external surface forces, e.g. optical forcing ────
        F_external = self._compute_external_forces(verts, elements)

        # Force ramp: linearly scale external forces 0→1 over force_ramp_steps
        if self.params.force_ramp_steps > 0:
            step_num = round(self.time / self.params.dt)  # 0-indexed current step
            ramp = min(1.0, (step_num + 1) / self.params.force_ramp_steps)
            F_external = F_external * ramp

        F_drive = F_elastic + F_external  # kept for diagnostics / hydrodynamic_resultants

        # ── 3. Driving forces → surface velocity ─────────────────────────
        # ELASTIC DEADBEAT CORRECTOR — replaces the unstable Stokeslet path.
        #
        # Root cause of shape blow-up: the Stokeslet self-mobility
        # G_self = 1/(4πηε) ≈ 3×10⁸ m/(N·s) makes explicit Euler wildly
        # unstable for the elastic term — stability requires dt < 0.69 ns,
        # but we use dt = 50 µs.  No clamping strategy resolves this: a
        # per-component cap bounds oscillation amplitude but the oscillations
        # are asymmetric (growing at the Poiseuille rate), and adding the
        # elastic Stokeslet (≥2330 µm/s) to the background flow still
        # triggers the global safety clamp which starves translation.
        #
        # Correct fix: replace the elastic Stokeslet with a LOCAL deadbeat
        # corrector that does not use the mobility matrix:
        #
        #   u_elastic_i = F_elastic_i · h_mesh / (µ_s · dt)
        #
        # For the linearised Skalak model, F ≈ k·δ with k = µ_s/h_mesh, so
        #
        #   u_elastic · dt = F·h/µ_s = (µ_s/h)·δ·h/µ_s = δ
        #
        # Each vertex moves by exactly its deformation in one step → shape
        # decays to reference in one step (deadbeat / critically-damped).
        # Stability parameter: G_eff·k·dt = (h/µ_s·dt)·(µ_s/h)·dt = 1 ✓.
        # Max elastic velocity at steady-state ≈ 35 pm / 50 µs ≈ 0.7 µm/s —
        # never triggers the global safety clamp.
        # Advance the membrane. Implicit backward-Euler on the stiff elastic force
        # (opt-in, robust-shape milestone) or the explicit deadbeat / accurate path.
        use_implicit = bool(
            self.params.implicit_membrane and self.params.consistent_elastic_mobility
        )
        if use_implicit:
            # The matrix-free Newton solve can diverge on a coarse mesh at very high
            # shear (a bad trial state gives a non-finite linear system). Rather than
            # crash the run, fall back to the sub-stepped explicit advance for that
            # step, which is unconditionally stable; the next step retries implicitly.
            try:
                verts_new = self._implicit_membrane_update(verts, F_external, dt, u_prev)
                if not np.all(np.isfinite(verts_new)):
                    raise FloatingPointError("implicit membrane update produced non-finite state")
                u_total = (verts_new - verts) / dt
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                if self.params.warn_on_velocity_clamp and not self._implicit_fallback_warned:
                    print("[FSI] implicit Newton did not converge this step; "
                          "falling back to explicit sub-stepping (refine the mesh or "
                          "lower the flow speed to keep the implicit solve robust).")
                    self._implicit_fallback_warned = True
                verts_new, u_total = self._advance_explicit(
                    verts, elements, F_elastic, F_external, dt, u_prev
                )
        else:
            verts_new, u_total = self._advance_explicit(
                verts, elements, F_elastic, F_external, dt, u_prev
            )

        # ── 5. Brownian kicks ─────────────────────────────────────────────
        if self.brownian_stepper is not None:
            verts_new = self.brownian_stepper.apply(
                verts_new,
                self.membrane,
                dt,
                self.time + dt,
            )
        else:
            verts_new += self._brownian_displacement(verts_new)

        # ── 6. Volume correction ──────────────────────────────────────────
        if self.params.volume_correct:
            if hasattr(self.membrane, "correct_volumes"):
                verts_new = self.membrane.correct_volumes(verts_new)
            else:
                verts_new = self._volume_correction(verts_new)

        # ── 6b. Area-incompressibility projection ─────────────────────────
        # Geometric post-step projection (legacy). Skipped when the area law is
        # handled implicitly inside the Newton residual (milestone 3).
        if self.params.area_correct and not self.params.implicit_area_law:
            verts_new = self._area_correction(verts_new)

        verts_new, elements = self._maybe_adaptive_remesh(verts_new, elements)

        # ── 7. Update state ───────────────────────────────────────────────
        self.membrane.verts = verts_new
        if hasattr(self.membrane, "set_surface_velocity"):
            self.membrane.set_surface_velocity(u_total)
        elif hasattr(self.membrane, "_u_surface_prev"):
            self.membrane._u_surface_prev = u_total.copy()
        self.time          += dt

        # Net hydrodynamic force/torque from backends that expose IB diagnostics.
        F_hydro = np.zeros(3)
        T_hydro = np.zeros(3)
        if hasattr(self._fluid, "hydrodynamic_resultants"):
            F_hydro, T_hydro = self._fluid.hydrodynamic_resultants(verts, F_drive)

        # ── Strain energy ─────────────────────────────────────────────────
        energy = self.membrane.strain_energy()

        # ── Volume ────────────────────────────────────────────────────────
        V_cur = abs(enclosed_volume(verts_new, elements))

        snap = Snapshot(
            step         = len(self.history),
            time         = self.time,
            verts        = verts_new.copy(),
            F_elastic    = F_elastic.copy(),
            u_surface    = u_total.copy(),
            volume       = V_cur,
            strain_energy= energy["total_skalak"],
            F_hydro      = F_hydro,
            T_hydro      = T_hydro,
        )
        return snap

    def _compute_external_forces(
        self,
        verts: np.ndarray,
        elements: np.ndarray,
    ) -> np.ndarray:
        if self.external_forces is None:
            return np.zeros_like(verts)
        if hasattr(self.external_forces, "surface_forces"):
            forces = self.external_forces.surface_forces(verts, elements, self.time)
        else:
            forces = self.external_forces(verts, elements, self.time)
        forces = np.asarray(forces, dtype=float)
        if forces.shape != verts.shape:
            raise ValueError(
                "external_forces must return an array with shape "
                f"{verts.shape}, got {forces.shape}"
            )
        return forces

    # ---- Run loop -----------------------------------------------------------

    def run(self) -> list[Snapshot]:
        """
        Run the full simulation for params.n_steps timesteps.

        Returns
        -------
        history : list[Snapshot]  saved every params.save_every steps
        """
        if not self._assembled:
            raise RuntimeError("Call assemble() before run().")

        print(f"\n[FSI] Starting simulation: {self.params.n_steps} steps "
              f"x dt={self.params.dt:.2e} s")
        print(f"[FSI] Total time: "
              f"{self.params.n_steps * self.params.dt:.3e} s\n")

        V_ref = self._V_ref

        snap = None
        for s in range(self.params.n_steps):
            snap = self.step()

            save_this = (s % self.params.save_every == 0) or (s == self.params.n_steps - 1)
            if save_this:
                self.history.append(snap)
                V_drift = (snap.volume - V_ref) / V_ref * 100.0

                if self.params.verbose:
                    u_max = np.linalg.norm(snap.u_surface, axis=0).max()
                    f_max = np.linalg.norm(snap.F_elastic, axis=0).max()
                    print(
                        f"  step {s:5d}  "
                        f"t={snap.time:.3e} s  "
                        f"|u|_max={u_max:.2e} m/s  "
                        f"|F_e|_max={f_max:.2e} N  "
                        f"V_drift={V_drift:+.3f}%  "
                        f"E_s={snap.strain_energy:.2e} J"
                    )

        print(f"\n[FSI] Done.  {len(self.history)} snapshots saved.")
        return self.history


# ---------------------------------------------------------------------------
# Convenience: pre-defined background flows
# ---------------------------------------------------------------------------

def shear_flow(
    shear_rate : float,
    direction  : np.ndarray = np.array([1.0, 0.0, 0.0]),
    gradient   : np.ndarray = np.array([0.0, 1.0, 0.0]),
) -> Callable:
    """
    Simple linear shear flow:  u(x) = shear_rate * (x . gradient) * direction

    Parameters
    ----------
    shear_rate : float    [1/s]
    direction  : (3,)     flow direction (unit vector)
    gradient   : (3,)     velocity gradient direction (unit vector)

    Returns
    -------
    callable(pts (3,N)) -> (3,N)
    """
    def _flow(pts: np.ndarray) -> np.ndarray:
        # pts: (3, N)
        g_component = gradient @ pts   # (N,)
        return shear_rate * np.outer(direction, g_component)
    return _flow


def poiseuille_flow(
    U_max   : float,
    R_tube  : float,
    axis    : int = 2,
) -> Callable:
    """
    Poiseuille (parabolic) flow in a cylinder of radius R_tube.

        u_axis(r) = U_max * (1 - (r/R_tube)^2)

    where r is the radial distance from the tube axis.

    Parameters
    ----------
    U_max  : float   centreline velocity  [m/s]
    R_tube : float   tube radius          [m]
    axis   : int     flow axis (0=x, 1=y, 2=z)

    Returns
    -------
    callable(pts (3,N)) -> (3,N)
    """
    radial_axes = [i for i in range(3) if i != axis]

    def _flow(pts: np.ndarray) -> np.ndarray:
        r2 = sum(pts[i]**2 for i in radial_axes)
        r2_norm = np.minimum(r2 / R_tube**2, 1.0)   # clip outside tube
        u_axis  = U_max * (1.0 - r2_norm)
        u       = np.zeros_like(pts)
        u[axis] = u_axis
        return u
    return _flow


# ---------------------------------------------------------------------------
# Validation: sphere relaxation test
# ---------------------------------------------------------------------------

def validate_sphere_relaxation(
    radius     : float = 1e-6,
    refinement : int   = 2,
    n_steps    : int   = 50,
    perturbation: float = 0.05,
) -> dict:
    """
    Validate the FSI solver by perturbing a sphere and verifying that
    the membrane strain energy decreases.

    A sphere is the stress-free reference shape, so any perturbation
    creates elastic restoring forces that should drive the membrane
    back toward spherical.

    Test:
        1. Start with a sphere mesh
        2. Squeeze it slightly in z (oblate perturbation)
        3. Run FSI for n_steps
        4. Verify that Skalak strain energy decreases

    Parameters
    ----------
    radius      : float   sphere radius  [m]
    refinement  : int     mesh density
    n_steps     : int     number of FSI steps
    perturbation: float   fractional z-compression (0.05 = 5%)

    Returns
    -------
    dict with asphericity history and pass/fail
    """
    sep = "=" * 60
    print(sep)
    print("FSI sphere relaxation test")
    print(f"  radius      = {radius*1e6:.2f} um")
    print(f"  perturbation = {perturbation*100:.1f}% z-compression")
    print(f"  n_steps     = {n_steps}")
    print(sep)

    # Build reference sphere mesh
    grid  = make_sphere_mesh(radius=radius, refinement=refinement)
    verts_ref = grid.vertices.copy()
    elems     = grid.elements

    # Perturb: squeeze in z, expand in x-y to conserve volume approx
    # New semi-axes: a = radius*(1+eps), c = radius*(1-perturbation)
    # Volume conservation: a^2 * c = radius^3  =>  a = radius/sqrt(1-p)
    p = perturbation
    scale_xy = 1.0 / np.sqrt(1.0 - p)
    scale_z  = 1.0 - p

    verts_perturbed = verts_ref.copy()
    verts_perturbed[0] *= scale_xy
    verts_perturbed[1] *= scale_xy
    verts_perturbed[2] *= scale_z

    # Membrane and FSI setup
    params_mem = MembraneParams(mu_s=4e-6, C=10.0, kappa_b=2e-19)
    mem        = Membrane(verts_ref, elems, params_mem)
    mem.verts  = verts_perturbed.copy()

    h_mesh = grid.minimum_element_diameter
    dt     = FSISolver.estimate_dt(
        h_mesh, 1e-3, params_mem.mu_s, params_mem.kappa_b, safety=0.05
    )
    dt = min(dt, 1e-5)   # cap for this test

    p_fsi = FSIParams(
        dt            = dt,
        n_steps       = n_steps,
        eta           = 1e-3,
        kBT           = 0.0,      # no Brownian for this test
        volume_correct= True,
        save_every    = 5,
        verbose       = True,
    )

    fsi = FSISolver(grid, mem, p_fsi)
    fsi.assemble()

    def asphericity(v):
        """Fractional deviation from sphere: std(|r|) / mean(|r|)"""
        r = np.linalg.norm(v, axis=0)
        return r.std() / r.mean()

    asp_init = asphericity(verts_perturbed)
    energy_init = mem.strain_energy()["total_skalak"]
    print(f"\nInitial asphericity: {asp_init:.6f}")
    print(f"Initial strain energy: {energy_init:.6e} J")

    history    = fsi.run()
    asp_history = [asphericity(s.verts) for s in history]
    energy_history = [s.strain_energy for s in history]

    asp_final = asp_history[-1]
    energy_final = energy_history[-1]
    energy_decreased = energy_final < energy_init
    energy_trend = np.polyfit(range(len(energy_history)), energy_history, 1)[0]
    asp_trend = np.polyfit(range(len(asp_history)), asp_history, 1)[0]

    print(f"\nFinal asphericity:   {asp_final:.6f}")
    print(f"Asphericity trend:   {asp_trend:.3e}")
    print(f"Final strain energy: {energy_final:.6e} J")
    print(f"Energy trend:        {energy_trend:.3e} J/snapshot")
    print(f"\n{'PASSED' if (energy_decreased or energy_trend < 0) else 'CHECK RESULTS'}")
    print(sep)

    return {
        "asp_initial"  : asp_init,
        "asp_final"    : asp_final,
        "asp_history"  : asp_history,
        "asp_trend"    : asp_trend,
        "energy_initial": energy_init,
        "energy_final" : energy_final,
        "energy_history": energy_history,
        "energy_trend" : energy_trend,
        "passed"       : energy_decreased or energy_trend < 0,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = validate_sphere_relaxation(
        radius      = 1e-6,
        refinement  = 2,
        n_steps     = 20,       # short test — increase for production
        perturbation= 0.05,
    )
