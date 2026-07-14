"""Volume and area constraint policy for Skalak membrane + FSI runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

VolumeConstraintMode = Literal["radial_correction", "penalty_forces", "radial_and_penalty"]


@dataclass(frozen=True)
class VolumeConstraintPolicy:
    """Resolved volume/area enforcement for a deformable cell run."""

    mode: VolumeConstraintMode = "radial_correction"
    use_radial_correction: bool = True
    enable_area_penalty: bool = False
    enable_volume_penalty: bool = False
    k_area: float = 0.0
    k_volume: float = 0.0
    auto_stiffness: bool = True

    def summary(self) -> str:
        parts = [f"mode={self.mode}"]
        if self.use_radial_correction:
            parts.append("radial=on")
        if self.enable_area_penalty:
            parts.append(f"area_penalty(k={self.k_area:.3e})")
        if self.enable_volume_penalty:
            parts.append(f"volume_penalty(k={self.k_volume:.3e})")
        return ", ".join(parts)


def estimate_penalty_stiffness(
    mu_s: float,
    area_ref: float,
    volume_ref: float,
    *,
    area_scale: float = 12.0,
    volume_scale: float = 12.0,
) -> tuple[float, float]:
    """Scale global penalty moduli from Skalak shear modulus and cell size."""
    import math

    radius = max((3.0 * abs(volume_ref) / (4.0 * math.pi)) ** (1.0 / 3.0), 1.0e-9)
    k_area = max(area_scale * float(mu_s) / radius, 1.0e-12)
    k_volume = max(volume_scale * float(mu_s) / (radius * radius), 1.0e-18)
    return k_area, k_volume


def _normalize_mode(raw: Any) -> VolumeConstraintMode:
    mode = str(raw or "radial_correction").strip().lower()
    aliases = {
        "radial": "radial_correction",
        "correction": "radial_correction",
        "penalty": "penalty_forces",
        "penalties": "penalty_forces",
        "both": "radial_and_penalty",
        "radial+penalty": "radial_and_penalty",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"radial_correction", "penalty_forces", "radial_and_penalty"}:
        return "radial_correction"
    return mode  # type: ignore[return-value]


def resolve_volume_policy(
    solver: dict[str, Any] | None,
    setup: dict[str, Any] | None = None,
    *,
    mu_s: float = 4.0e-6,
    area_ref: float | None = None,
    volume_ref: float | None = None,
) -> VolumeConstraintPolicy:
    """Resolve the effective volume policy from solver + per-object setup."""
    solver = solver or {}
    setup = setup or {}
    config = solver.get("volumeConstraint") or {}

    mode = config.get("mode")
    if mode is None:
        if setup.get("enableVolumePenalty") or setup.get("enableAreaConstraint"):
            mode = "radial_and_penalty"
        else:
            mode = "radial_correction"
    mode = _normalize_mode(mode)

    auto_stiffness = bool(config.get("autoStiffness", True))
    enable_area = bool(config.get("enableAreaPenalty", setup.get("enableAreaConstraint", False)))
    enable_volume = bool(config.get("enableVolumePenalty", setup.get("enableVolumePenalty", False)))

    if mode == "radial_correction":
        use_radial = True
        # Flow-designer penalties can stack with radial scaling (GUI microcopy promise).
        enable_area = bool(setup.get("enableAreaConstraint", False))
        enable_volume = bool(setup.get("enableVolumePenalty", False))
    elif mode == "penalty_forces":
        use_radial = False
        enable_area = bool(config.get("enableAreaPenalty", enable_area or setup.get("enableAreaConstraint", False)))
        enable_volume = bool(config.get("enableVolumePenalty", enable_volume or setup.get("enableVolumePenalty", True)))
    else:
        use_radial = True
        enable_area = bool(config.get("enableAreaPenalty", enable_area or setup.get("enableAreaConstraint", False)))
        enable_volume = bool(config.get("enableVolumePenalty", enable_volume or setup.get("enableVolumePenalty", True)))

    k_area = float(config.get("kArea", setup.get("kArea", 0.0)))
    k_volume = float(config.get("kVolume", setup.get("kVolume", 0.0)))

    if (enable_area or enable_volume) and auto_stiffness and area_ref is not None and volume_ref is not None:
        auto_k_area, auto_k_volume = estimate_penalty_stiffness(mu_s, area_ref, volume_ref)
        # GUI tutorial placeholders (e.g. 1e-16 N/m) are far below physical scale — use auto.
        tiny_fraction = 1.0e-4
        if enable_area and (k_area <= 0.0 or k_area < auto_k_area * tiny_fraction):
            k_area = auto_k_area
        if enable_volume and (k_volume <= 0.0 or k_volume < auto_k_volume * tiny_fraction):
            k_volume = auto_k_volume

    return VolumeConstraintPolicy(
        mode=mode,
        use_radial_correction=use_radial,
        enable_area_penalty=enable_area,
        enable_volume_penalty=enable_volume,
        k_area=k_area,
        k_volume=k_volume,
        auto_stiffness=auto_stiffness,
    )


def apply_policy_to_skalaK_material(
    material: Any,
    policy: VolumeConstraintPolicy,
) -> Any:
    """Return a SkalakMaterial copy with penalty flags/stiffness from ``policy``."""
    from quadphys.materials import SkalakMaterial

    if not isinstance(material, SkalakMaterial):
        return material
    return SkalakMaterial(
        mu_s=material.mu_s,
        C=material.C,
        kappa_b=material.kappa_b,
        C0=material.C0,
        k_area=policy.k_area,
        k_volume=policy.k_volume,
        eta_surface=material.eta_surface,
        enable_area_constraint=policy.enable_area_penalty,
        enable_volume_penalty=policy.enable_volume_penalty,
        enable_surface_viscosity=material.enable_surface_viscosity,
        name=material.name,
    )


def max_volume_drift_fraction(
    volumes: list[float] | Any,
    reference_volume: float,
) -> float:
    """Maximum |V/V_ref - 1| over a run history."""
    import numpy as np

    if reference_volume <= 0.0:
        return 0.0
    vols = np.asarray(volumes, dtype=float)
    if vols.size == 0:
        return 0.0
    return float(np.max(np.abs(vols / reference_volume - 1.0)))
