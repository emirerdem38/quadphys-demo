"""Global membrane constraints and surface-viscosity forces."""

from __future__ import annotations

import numpy as np


def triangle_normal_and_area(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> tuple[np.ndarray, float]:
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cross)
    if area < 1.0e-30:
        return np.array([0.0, 0.0, 1.0]), 0.0
    return cross / (2.0 * area), area


def vertex_normals(verts: np.ndarray, elements: np.ndarray) -> np.ndarray:
    n_verts = verts.shape[1]
    normals = np.zeros((3, n_verts))
    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[:, t]
        nrm, area = triangle_normal_and_area(verts[:, i0], verts[:, i1], verts[:, i2])
        normals[:, i0] += nrm * area
        normals[:, i1] += nrm * area
        normals[:, i2] += nrm * area
    lengths = np.linalg.norm(normals, axis=0)
    lengths = np.maximum(lengths, 1.0e-30)
    return normals / lengths[None, :]


def enclosed_volume(verts: np.ndarray, elements: np.ndarray) -> float:
    volume = 0.0
    for t in range(elements.shape[1]):
        i0, i1, i2 = elements[:, t]
        v0, v1, v2 = verts[:, i0], verts[:, i1], verts[:, i2]
        volume += np.dot(v0, np.cross(v1, v2))
    return volume / 6.0


def triangle_areas(verts: np.ndarray, elements: np.ndarray) -> np.ndarray:
    areas = np.zeros(elements.shape[1])
    for t in range(elements.shape[1]):
        _, areas[t] = triangle_normal_and_area(
            verts[:, elements[0, t]],
            verts[:, elements[1, t]],
            verts[:, elements[2, t]],
        )
    return areas


def vertex_lumped_areas(verts: np.ndarray, elements: np.ndarray) -> np.ndarray:
    out = np.zeros(verts.shape[1])
    for t in range(elements.shape[1]):
        _, area = triangle_normal_and_area(
            verts[:, elements[0, t]],
            verts[:, elements[1, t]],
            verts[:, elements[2, t]],
        )
        share = area / 3.0
        for local in range(3):
            out[elements[local, t]] += share
    return out


def reference_surface_area(verts_ref: np.ndarray, elements: np.ndarray) -> float:
    return float(triangle_areas(verts_ref, elements).sum())


def compute_area_penalty_forces(
    verts: np.ndarray,
    elements: np.ndarray,
    area_ref: float,
    k_area: float,
) -> np.ndarray:
    """Global area penalty: F_i = -k_area * (A/A_ref - 1) * n_i * A_i."""
    if k_area <= 0.0 or area_ref <= 0.0:
        return np.zeros_like(verts)

    area_cur = float(triangle_areas(verts, elements).sum())
    deficit = area_cur / area_ref - 1.0
    normals = vertex_normals(verts, elements)
    lumped = vertex_lumped_areas(verts, elements)
    return -k_area * deficit * normals * lumped[None, :]


def compute_volume_penalty_forces(
    verts: np.ndarray,
    elements: np.ndarray,
    volume_ref: float,
    k_volume: float,
) -> np.ndarray:
    """Global volume penalty using outward nodal normals."""
    if k_volume <= 0.0 or volume_ref <= 0.0:
        return np.zeros_like(verts)

    volume_cur = enclosed_volume(verts, elements)
    deficit = volume_cur / volume_ref - 1.0
    normals = vertex_normals(verts, elements)
    lumped = vertex_lumped_areas(verts, elements)
    return -k_volume * deficit * normals * lumped[None, :]


def compute_surface_viscosity_forces(
    verts: np.ndarray,
    elements: np.ndarray,
    u_surface: np.ndarray | None,
    eta_surface: float,
) -> np.ndarray:
    """Discrete surface viscous dissipation using a cotangent Laplacian of tangential velocity."""
    if eta_surface <= 0.0 or u_surface is None:
        return np.zeros_like(verts)

    n_verts = verts.shape[1]
    normals = vertex_normals(verts, elements)
    u_n = np.sum(normals * u_surface, axis=0)
    u_t = u_surface - normals * u_n[None, :]

    lap = np.zeros_like(u_t)
    counts = np.zeros(n_verts)

    for t in range(elements.shape[1]):
        idx = elements[:, t]
        for a in range(3):
            ia = idx[a]
            ib = idx[(a + 1) % 3]
            ic = idx[(a + 2) % 3]
            va, vb, vc = verts[:, ia], verts[:, ib], verts[:, ic]
            cot_c = _cotangent(va, vb, vc)
            edge = u_t[:, ib] - u_t[:, ia]
            lap[:, ia] += cot_c * edge
            lap[:, ib] -= cot_c * edge
            counts[ia] += abs(cot_c)
            counts[ib] += abs(cot_c)

    counts = np.maximum(counts, 1.0)
    lap /= counts[None, :]
    return eta_surface * lap


def points_inside_closed_surface(
    points: np.ndarray,
    verts: np.ndarray,
    elements: np.ndarray,
) -> np.ndarray:
    """Inside test for star-shaped surfaces about the mesh centroid."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    centroid = verts.mean(axis=1)
    rel_surface = verts - centroid[:, None]
    inside = np.zeros(pts.shape[1], dtype=bool)
    for index in range(pts.shape[1]):
        direction = pts[:, index] - centroid
        radius = float(np.linalg.norm(direction))
        if radius <= 1.0e-30:
            inside[index] = True
            continue
        direction /= radius
        surface_radius = float(np.max(np.einsum("ij,ij->j", rel_surface, np.repeat(direction[:, None], rel_surface.shape[1], axis=1))))
        inside[index] = radius < 0.999 * surface_radius
    return inside


def _cotangent(va: np.ndarray, vb: np.ndarray, vc: np.ndarray) -> float:
    e1 = va - vc
    e2 = vb - vc
    cos_angle = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1.0e-30)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    sin_angle = np.sqrt(max(0.0, 1.0 - cos_angle * cos_angle))
    return cos_angle / (sin_angle + 1.0e-30)


def _ray_triangle_intersects(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> bool:
    eps = 1.0e-12
    edge1 = v1 - v0
    edge2 = v2 - v0
    pvec = np.cross(direction, edge2)
    det = np.dot(edge1, pvec)
    if abs(det) < eps:
        return False
    inv_det = 1.0 / det
    tvec = origin - v0
    u = np.dot(tvec, pvec) * inv_det
    if u < 0.0 or u > 1.0:
        return False
    qvec = np.cross(tvec, edge1)
    v = np.dot(direction, qvec) * inv_det
    if v < 0.0 or u + v > 1.0:
        return False
    t = np.dot(edge2, qvec) * inv_det
    return t > eps
