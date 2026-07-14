"""Membrane material laws and membrane-object factories.

The existing high-speed Skalak implementation remains the default production
path.  Custom strain-energy laws are provided as a slower but flexible
prototyping interface: pass an energy-density function of the two principal
surface stretches and the adapter computes forces by central differences on
each triangle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from quadphys.core.membrane import (
    Membrane,
    MembraneParams,
    compute_helfrich_forces,
    triangle_deformation_gradient,
)


EnergyDensity = Callable[[float, float], float]


@dataclass(frozen=True)
class SkalakMaterial:
    """Skalak in-plane membrane with optional Helfrich bending."""

    mu_s: float = 4.0e-6
    C: float = 10.0
    kappa_b: float = 0.0
    C0: float = 0.0
    k_area: float = 0.0
    k_volume: float = 0.0
    eta_surface: float = 0.0
    enable_area_constraint: bool = False
    enable_volume_penalty: bool = False
    enable_surface_viscosity: bool = False
    name: str = "skalak"

    @property
    def mu_a(self) -> float:
        return self.C * self.mu_s

    @property
    def characteristic_shear_modulus(self) -> float:
        return self.mu_s

    @property
    def bending_modulus(self) -> float:
        return self.kappa_b

    def to_membrane_params(self) -> MembraneParams:
        return MembraneParams(
            mu_s=self.mu_s,
            C=self.C,
            kappa_b=self.kappa_b,
            C0=self.C0,
            k_area=self.k_area,
            k_volume=self.k_volume,
            eta_surface=self.eta_surface,
            enable_area_constraint=self.enable_area_constraint,
            enable_volume_penalty=self.enable_volume_penalty,
            enable_surface_viscosity=self.enable_surface_viscosity,
        )


@dataclass(frozen=True)
class CustomStrainEnergyMaterial:
    """Custom in-plane strain-energy density per reference area.

    ``energy_density(lambda1, lambda2)`` must return J/m^2.  This is meant for
    research/prototyping constitutive laws.  It is intentionally slower than
    the built-in vectorized Skalak path.
    """

    energy_density: EnergyDensity
    characteristic_shear_modulus: float = 4.0e-6
    kappa_b: float = 0.0
    C0: float = 0.0
    finite_difference_eps: float = 1.0e-10
    name: str = "custom"

    @property
    def bending_modulus(self) -> float:
        return self.kappa_b

    def bending_params(self) -> MembraneParams:
        return MembraneParams(
            mu_s=self.characteristic_shear_modulus,
            C=1.0,
            kappa_b=self.kappa_b,
            C0=self.C0,
        )


MaterialConfig = SkalakMaterial | CustomStrainEnergyMaterial


def create_membrane(
    verts_ref: np.ndarray,
    elements: np.ndarray | MaterialConfig | None = None,
    material: MaterialConfig | None = None,
):
    """Create a membrane object compatible with ``FSISolver``.

    This accepts either ``create_membrane(vertices, elements, material)`` or
    ``create_membrane(surface_mesh, material)`` for notebook ergonomics.
    """

    if hasattr(verts_ref, "vertices") and hasattr(verts_ref, "elements"):
        mesh = verts_ref
        if material is None and isinstance(elements, (SkalakMaterial, CustomStrainEnergyMaterial)):
            material = elements
        verts_ref = mesh.vertices
        elements = mesh.elements

    if elements is None or isinstance(elements, (SkalakMaterial, CustomStrainEnergyMaterial)):
        raise TypeError(
            "create_membrane expects either (vertices, elements, material) "
            "or (surface_mesh, material)."
        )

    material = material or SkalakMaterial()
    if isinstance(material, SkalakMaterial):
        return Membrane(verts_ref, elements, material.to_membrane_params())
    if isinstance(material, CustomStrainEnergyMaterial):
        return CustomEnergyMembrane(verts_ref, elements, material)
    raise TypeError(f"Unsupported material config: {type(material)!r}")


class CustomEnergyMembrane:
    """Membrane adapter for custom triangle strain-energy densities."""

    def __init__(
        self,
        verts_ref: np.ndarray,
        elements: np.ndarray,
        material: CustomStrainEnergyMaterial,
    ):
        self.verts_ref = np.asarray(verts_ref, dtype=float).copy()
        self.elements = np.asarray(elements, dtype=int).copy()
        self.material = material
        self.params = material.bending_params()
        self.n_verts = self.verts_ref.shape[1]
        self.n_tri = self.elements.shape[1]
        self.verts = self.verts_ref.copy()

        print(f"[Membrane] Initialised custom material: {self.n_verts} vertices, "
              f"{self.n_tri} triangles")
        print(f"  law      = {self.material.name}")
        print(f"  mu_char  = {self.material.characteristic_shear_modulus:.2e} N/m")
        print(f"  kappa_b  = {self.material.kappa_b:.2e} J")

    def compute_forces(
        self,
        verts_cur: np.ndarray | None = None,
        include_inplane: bool = True,
        include_helfrich: bool = True,
    ) -> np.ndarray:
        if verts_cur is not None:
            self.verts = verts_cur

        forces = np.zeros((3, self.n_verts))
        if include_inplane:
            forces += self._compute_custom_inplane_forces()
        if include_helfrich and self.material.kappa_b != 0.0:
            forces += compute_helfrich_forces(self.verts, self.elements, self.params)
        return forces

    def strain_energy(self, verts_cur: np.ndarray | None = None) -> dict:
        if verts_cur is not None:
            self.verts = verts_cur

        tri_energy = self._triangle_energies(self.verts)
        total_inplane = float(tri_energy.sum())
        return {
            "total_skalak": total_inplane,
            "total_custom": total_inplane,
            "mean_custom": float(tri_energy.mean()) if tri_energy.size else 0.0,
            "max_custom": float(tri_energy.max()) if tri_energy.size else 0.0,
        }

    def surface_area(self, verts_cur: np.ndarray | None = None) -> float:
        if verts_cur is not None:
            self.verts = verts_cur
        v0 = self.verts[:, self.elements[0]]
        v1 = self.verts[:, self.elements[1]]
        v2 = self.verts[:, self.elements[2]]
        return float(0.5 * np.linalg.norm(np.cross((v1 - v0).T, (v2 - v0).T), axis=1).sum())

    def _triangle_energies(self, verts_cur: np.ndarray) -> np.ndarray:
        energies = np.zeros(self.n_tri)
        for t in range(self.n_tri):
            i0, i1, i2 = self.elements[:, t]
            _, lam, area_ref, _ = triangle_deformation_gradient(
                self.verts_ref[:, i0],
                self.verts_ref[:, i1],
                self.verts_ref[:, i2],
                verts_cur[:, i0],
                verts_cur[:, i1],
                verts_cur[:, i2],
            )
            energies[t] = self.material.energy_density(float(lam[0]), float(lam[1])) * area_ref
        return energies

    def _triangle_energy_from_vertices(
        self,
        ref_vertices: list[np.ndarray],
        cur_vertices: list[np.ndarray],
    ) -> float:
        _, lam, area_ref, _ = triangle_deformation_gradient(
            ref_vertices[0],
            ref_vertices[1],
            ref_vertices[2],
            cur_vertices[0],
            cur_vertices[1],
            cur_vertices[2],
        )
        return float(self.material.energy_density(float(lam[0]), float(lam[1])) * area_ref)

    def _compute_custom_inplane_forces(self) -> np.ndarray:
        eps = self.material.finite_difference_eps
        forces = np.zeros((3, self.n_verts))

        for t in range(self.n_tri):
            ids = self.elements[:, t]
            ref_vertices = [self.verts_ref[:, i].copy() for i in ids]
            cur_vertices = [self.verts[:, i].copy() for i in ids]

            for local_idx, vertex_id in enumerate(ids):
                for dim in range(3):
                    plus = [v.copy() for v in cur_vertices]
                    minus = [v.copy() for v in cur_vertices]
                    plus[local_idx][dim] += eps
                    minus[local_idx][dim] -= eps
                    e_plus = self._triangle_energy_from_vertices(ref_vertices, plus)
                    e_minus = self._triangle_energy_from_vertices(ref_vertices, minus)
                    forces[dim, vertex_id] += -(e_plus - e_minus) / (2.0 * eps)

        return forces
