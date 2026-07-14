"""
Analytic Skalak in-plane force and tangent stiffness.

Motivation
----------
The implicit membrane integrator (``FSISolver._implicit_membrane_update``)
previously formed its Newton Jacobian by finite-differencing the elastic force,
which was itself finite-differenced from the strain-energy density
(``compute_skalak_forces_fast``).  Two nested finite differences make the Jacobian
noisy and force a loose GMRES tolerance, so the "true Newton" step is really a
damped Picard iteration.

This module provides the *exact* Skalak force and the *exact* tangent-stiffness
matrix-vector product, so the implicit solve becomes a genuine Newton method for
the dominant (stiff) in-plane response.

Derivation
----------
For one triangle with reference tangent basis ``(t1, t2)`` the in-plane 2×2
deformation gradient ``F = [[f11, f12], [f21, f22]]`` is a *linear* function of the
three current vertex positions ``x = (x0, x1, x2)``:

    F_flat = B x,      B ∈ ℝ^{4×9}   (constant per triangle)

The Skalak strain-energy density depends on ``F`` only through the two invariants
of the right Cauchy–Green tensor ``C = FᵀF``:

    I_C  = tr C = f11² + f12² + f21² + f22²   (= λ₁² + λ₂²)
    II_C = det C = J²,   J = det F = f11 f22 − f12 f21   (= (λ₁λ₂)²)

    I1 = I_C − 2,   I2 = II_C − 1
    W  = (μ_s/4)(I1² + 2 I1 − 2 I2) + (μ_a/4) I2²

Because ``B`` is constant, the chain rule gives closed forms for both the nodal
force and the tangent stiffness:

    energy(triangle) = A_ref · W(F)
    force            = −A_ref · Bᵀ (∂W/∂F)
    K (Hessian)      =  A_ref · Bᵀ (∂²W/∂F²) B
    ∂force/∂x        = −K

The nodal force equals ``compute_skalak_forces_fast`` to finite-difference
precision, and ``K`` equals the finite-difference derivative of that force — both
are checked in ``tests/regression/test_membrane_tangent.py``.

Only the in-plane Skalak response is linearised here; it is the stiffest membrane
mode (governed by the area modulus μ_a = C μ_s) and therefore the term that makes
the explicit update conditionally stable.  Bending and soft volume/area penalties
are far less stiff and are left to the residual, giving an *inexact* Newton whose
fixed point is still the exact implicit solution.
"""

from __future__ import annotations

import numpy as np

__all__ = ["SkalakTangent"]


# Constant Hessian of J = f11 f22 − f12 f21 w.r.t. (f11, f12, f21, f22).
_H_J = np.array(
    [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
)


class SkalakTangent:
    """Exact Skalak force and tangent-stiffness operator for a fixed mesh.

    Parameters
    ----------
    verts_ref : (3, n_verts)
        Reference (stress-free) vertex positions.
    elements : (3, n_tri)
        Triangle connectivity.
    mu_s, mu_a : float
        Shear and area-dilation moduli [N/m].
    """

    def __init__(
        self,
        verts_ref: np.ndarray,
        elements: np.ndarray,
        mu_s: float,
        mu_a: float,
    ) -> None:
        self.elements = np.asarray(elements)
        self.n_verts = int(verts_ref.shape[1])
        self.n_tri = int(self.elements.shape[1])
        self.mu_s = float(mu_s)
        self.mu_a = float(mu_a)

        self._e0 = self.elements[0]
        self._e1 = self.elements[1]
        self._e2 = self.elements[2]

        self._build_reference(np.asarray(verts_ref, dtype=float))

        # Per-linearization cache (set by ``linearize``).
        self._d2Wdf2: np.ndarray | None = None

    # ── reference geometry: build the constant B matrices ────────────────────
    def _build_reference(self, verts_ref: np.ndarray) -> None:
        e0, e1, e2 = self._e0, self._e1, self._e2
        e1r = verts_ref[:, e1] - verts_ref[:, e0]
        e2r = verts_ref[:, e2] - verts_ref[:, e0]

        t1 = e1r / (np.linalg.norm(e1r, axis=0, keepdims=True) + 1e-30)
        t2_raw = e2r - np.sum(e2r * t1, axis=0, keepdims=True) * t1
        t2 = t2_raw / (np.linalg.norm(t2_raw, axis=0, keepdims=True) + 1e-30)

        r1x = np.sum(e1r * t1, axis=0)
        r1y = np.sum(e1r * t2, axis=0)
        r2x = np.sum(e2r * t1, axis=0)
        r2y = np.sum(e2r * t2, axis=0)
        det_ref = r1x * r2y - r1y * r2x
        # Degenerate triangles get a zero B (no force / stiffness contribution).
        inv_det = np.where(np.abs(det_ref) > 1e-300, 1.0 / det_ref, 0.0)

        self.area_ref = 0.5 * np.linalg.norm(np.cross(e1r.T, e2r.T).T, axis=0)

        n_tri = self.n_tri
        # Gradients of the local current coordinates w.r.t. the 9 triangle DOFs.
        # Ordering of DOFs: [x0(xyz), x1(xyz), x2(xyz)].
        dc1x = np.zeros((n_tri, 9))
        dc1y = np.zeros((n_tri, 9))
        dc2x = np.zeros((n_tri, 9))
        dc2y = np.zeros((n_tri, 9))
        for k in range(3):
            dc1x[:, 0 + k] = -t1[k]
            dc1x[:, 3 + k] = t1[k]
            dc1y[:, 0 + k] = -t2[k]
            dc1y[:, 3 + k] = t2[k]
            dc2x[:, 0 + k] = -t1[k]
            dc2x[:, 6 + k] = t1[k]
            dc2y[:, 0 + k] = -t2[k]
            dc2y[:, 6 + k] = t2[k]

        B = np.zeros((n_tri, 4, 9))
        idet = inv_det[:, None]
        B[:, 0, :] = (r2y[:, None] * dc1x - r1y[:, None] * dc2x) * idet  # f11
        B[:, 1, :] = (r1x[:, None] * dc2x - r2x[:, None] * dc1x) * idet  # f12
        B[:, 2, :] = (r2y[:, None] * dc1y - r1y[:, None] * dc2y) * idet  # f21
        B[:, 3, :] = (r1x[:, None] * dc2y - r2x[:, None] * dc1y) * idet  # f22
        self._B = B

    # ── gather / scatter helpers ─────────────────────────────────────────────
    def _gather(self, verts: np.ndarray) -> np.ndarray:
        """(3, N) → (n_tri, 9) triangle-local DOF vectors."""
        vtri = np.empty((self.n_tri, 9))
        vtri[:, 0:3] = verts[:, self._e0].T
        vtri[:, 3:6] = verts[:, self._e1].T
        vtri[:, 6:9] = verts[:, self._e2].T
        return vtri

    def _scatter(self, out_tri: np.ndarray) -> np.ndarray:
        """(n_tri, 9) → (3, N) accumulate triangle contributions to vertices."""
        acc = np.zeros((self.n_verts, 3))
        np.add.at(acc, self._e0, out_tri[:, 0:3])
        np.add.at(acc, self._e1, out_tri[:, 3:6])
        np.add.at(acc, self._e2, out_tri[:, 6:9])
        return acc.T

    def _deformation_gradient(self, verts_cur: np.ndarray) -> np.ndarray:
        """Per-triangle F_flat = B @ x_tri, shape (n_tri, 4)."""
        vtri = self._gather(verts_cur)
        return np.einsum("tij,tj->ti", self._B, vtri)

    # ── energy derivatives w.r.t. F ──────────────────────────────────────────
    def _dW_dF(self, F: np.ndarray) -> np.ndarray:
        f11, f12, f21, f22 = F[:, 0], F[:, 1], F[:, 2], F[:, 3]
        I_C = f11**2 + f12**2 + f21**2 + f22**2
        J = f11 * f22 - f12 * f21
        II_C = J * J

        dW_dIC = 0.5 * self.mu_s * (I_C - 1.0)
        dW_dIIC = -0.5 * self.mu_s + 0.5 * self.mu_a * (II_C - 1.0)

        dIC_dF = 2.0 * F
        dJ_dF = np.stack([f22, -f21, -f12, f11], axis=1)
        dIIC_dF = 2.0 * J[:, None] * dJ_dF

        return dW_dIC[:, None] * dIC_dF + dW_dIIC[:, None] * dIIC_dF

    def _d2W_dF2(self, F: np.ndarray) -> np.ndarray:
        f11, f12, f21, f22 = F[:, 0], F[:, 1], F[:, 2], F[:, 3]
        I_C = f11**2 + f12**2 + f21**2 + f22**2
        J = f11 * f22 - f12 * f21
        II_C = J * J

        dW_dIC = 0.5 * self.mu_s * (I_C - 1.0)
        dW_dIIC = -0.5 * self.mu_s + 0.5 * self.mu_a * (II_C - 1.0)
        d2W_dIC2 = 0.5 * self.mu_s
        d2W_dIIC2 = 0.5 * self.mu_a

        dIC_dF = 2.0 * F  # (n_tri, 4)
        dJ_dF = np.stack([f22, -f21, -f12, f11], axis=1)  # (n_tri, 4)
        dIIC_dF = 2.0 * J[:, None] * dJ_dF

        n_tri = F.shape[0]
        eye4 = np.eye(4)[None, :, :]

        term_IC = d2W_dIC2 * np.einsum("ti,tj->tij", dIC_dF, dIC_dF) + (
            dW_dIC[:, None, None] * 2.0 * eye4
        )
        d2IIC_dF2 = 2.0 * np.einsum("ti,tj->tij", dJ_dF, dJ_dF) + 2.0 * J[:, None, None] * _H_J[
            None, :, :
        ]
        term_IIC = d2W_dIIC2 * np.einsum("ti,tj->tij", dIIC_dF, dIIC_dF) + (
            dW_dIIC[:, None, None] * d2IIC_dF2
        )
        return (term_IC + term_IIC).reshape(n_tri, 4, 4)

    # ── public API ───────────────────────────────────────────────────────────
    def force(self, verts_cur: np.ndarray) -> np.ndarray:
        """Analytic Skalak nodal force, shape (3, n_verts) [N]."""
        F = self._deformation_gradient(verts_cur)
        dWdF = self._dW_dF(F)  # (n_tri, 4)
        # dE/dx = A_ref Bᵀ dW/dF ; force = −dE/dx
        dE = self.area_ref[:, None] * np.einsum("tij,ti->tj", self._B, dWdF)
        return -self._scatter(dE)

    def linearize(self, verts_cur: np.ndarray) -> None:
        """Freeze the tangent stiffness at ``verts_cur`` for subsequent matvecs."""
        F = self._deformation_gradient(verts_cur)
        self._d2Wdf2 = self._d2W_dF2(F)

    def stiffness_matvec(self, w: np.ndarray) -> np.ndarray:
        """Return ``K @ w`` (energy Hessian) at the frozen point.

        ``w`` and the result are (3, n_verts).  The force Jacobian is ``−K``.
        """
        if self._d2Wdf2 is None:
            raise RuntimeError("Call linearize() before stiffness_matvec().")
        w_tri = self._gather(w)  # (n_tri, 9)
        Bw = np.einsum("tij,tj->ti", self._B, w_tri)  # (n_tri, 4)
        HBw = np.einsum("tkl,tl->tk", self._d2Wdf2, Bw)  # (n_tri, 4)
        HBw = self.area_ref[:, None] * HBw
        out_tri = np.einsum("tij,ti->tj", self._B, HBw)  # (n_tri, 9)
        return self._scatter(out_tri)

    def force_jacobian_matvec(self, w: np.ndarray) -> np.ndarray:
        """Return ``(∂force/∂x) @ w = −K @ w`` at the frozen point."""
        return -self.stiffness_matvec(w)
