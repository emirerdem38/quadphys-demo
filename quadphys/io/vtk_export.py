"""
quadphys.io.vtk_export
======================
Export simulation snapshots to VTK format for ParaView visualisation.

Exports each snapshot as a .vtp (VTK PolyData) file containing:
  - Vertex positions  (the deformed mesh)
  - Point data:
      * elastic_force      (3-component vector at each vertex)
      * surface_velocity   (3-component vector at each vertex)
      * force_magnitude    (scalar)
      * velocity_magnitude (scalar)
  - Cell data:
      * triangle_area      (scalar)

Also writes a .pvd (ParaView Data) collection file that links all
timesteps so you can load the whole time series in one click.

Usage
-----
>>> from quadphys.io.vtk_export import VTKExporter
>>> exporter = VTKExporter(output_dir="results/shear_flow")
>>> for snap in history:
...     exporter.write_snapshot(snap, elements)
>>> exporter.write_pvd()        # call once after all steps

Then in ParaView: File > Open > results/shear_flow/simulation.pvd
Press Play to animate.

Author:  Emir Erdem
Licence: MIT
"""

import os
import numpy as np
from pathlib import Path


class VTKExporter:
    """
    Writes FSI snapshots to VTK PolyData (.vtp) files and a
    ParaView collection (.pvd) index.

    Parameters
    ----------
    output_dir : str or Path   directory for output files (created if needed)
    prefix     : str           filename prefix  (default "frame")
    """

    def __init__(self, output_dir: str = "results", prefix: str = "frame"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix     = prefix
        self._entries   : list[tuple[float, str]] = []   # (time, filename)

    def write_snapshot(self, snap, elements: np.ndarray) -> Path:
        """
        Write one snapshot to a .vtp file.

        Parameters
        ----------
        snap     : Snapshot   from FSISolver.run()
        elements : (3, n_tri) vertex connectivity

        Returns
        -------
        path : Path   path to the written file
        """
        import pyvista as pv

        verts    = snap.verts      # (3, n_verts)
        n_verts  = verts.shape[1]
        n_tri    = elements.shape[1]

        # ── Build pyvista PolyData ──────────────────────────────────────────
        # Points: pyvista expects (N, 3)
        points = verts.T.copy()   # (n_verts, 3)

        # Faces: pyvista format = [3, i0, i1, i2,  3, i0, i1, i2, ...]
        faces = np.empty(4 * n_tri, dtype=np.int64)
        faces[0::4] = 3
        faces[1::4] = elements[0]
        faces[2::4] = elements[1]
        faces[3::4] = elements[2]

        mesh = pv.PolyData(points, faces)

        # ── Point data ─────────────────────────────────────────────────────
        # Elastic force vectors
        mesh.point_data["elastic_force_N"] = snap.F_elastic.T   # (n_verts, 3)

        # Surface velocity
        mesh.point_data["surface_velocity_ms"] = snap.u_surface.T

        # Scalar magnitudes
        mesh.point_data["force_magnitude_N"] = np.linalg.norm(
            snap.F_elastic, axis=0
        )
        mesh.point_data["velocity_magnitude_ms"] = np.linalg.norm(
            snap.u_surface, axis=0
        )

        # Radial distance from centroid (useful for shape analysis)
        centroid = verts.mean(axis=1)
        r_vec    = verts - centroid[:, None]
        mesh.point_data["radius_m"] = np.linalg.norm(r_vec, axis=0)

        # ── Cell data ───────────────────────────────────────────────────────
        areas = np.zeros(n_tri)
        for t in range(n_tri):
            i0, i1, i2 = elements[:, t]
            v0, v1, v2 = verts[:, i0], verts[:, i1], verts[:, i2]
            cross       = np.cross(v1 - v0, v2 - v0)
            areas[t]    = 0.5 * np.linalg.norm(cross)
        mesh.cell_data["triangle_area_m2"] = areas

        # ── Write file ──────────────────────────────────────────────────────
        fname = self.output_dir / f"{self.prefix}_{snap.step:05d}.vtp"
        mesh.save(str(fname))

        self._entries.append((snap.time, fname.name))
        return fname

    def write_pvd(self, pvd_name: str = "simulation.pvd") -> Path:
        """
        Write a ParaView .pvd collection file linking all written frames.

        Open this single file in ParaView to get the full time series.

        Parameters
        ----------
        pvd_name : str   name of the .pvd file

        Returns
        -------
        path : Path
        """
        pvd_path = self.output_dir / pvd_name
        lines    = ['<?xml version="1.0"?>\n',
                    '<VTKFile type="Collection" version="0.1">\n',
                    '  <Collection>\n']

        for time, fname in self._entries:
            lines.append(
                f'    <DataSet timestep="{time:.6e}" '
                f'file="{fname}"/>\n'
            )

        lines += ['  </Collection>\n', '</VTKFile>\n']

        with open(pvd_path, "w") as f:
            f.writelines(lines)

        print(f"[VTK] Wrote {len(self._entries)} frames → {pvd_path}")
        print(f"      Open in ParaView: File > Open > {pvd_path}")
        return pvd_path

    def write_summary_csv(self, history: list, fname: str = "summary.csv") -> Path:
        """
        Write a CSV summary of scalar quantities over time.
        Useful for quick plotting in Python or Excel.

        Columns: step, time_s, volume_m3, strain_energy_J,
                 F_hydro_x, F_hydro_y, F_hydro_z,
                 max_elastic_force_N, max_velocity_ms, asphericity,
                 centroid coordinates, and in-plane deformation index.
        """
        import csv

        csv_path = self.output_dir / fname
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "step", "time_s", "volume_m3", "strain_energy_J",
                "F_hydro_x_N", "F_hydro_y_N", "F_hydro_z_N",
                "max_elastic_force_N", "max_velocity_ms", "asphericity",
                "centroid_x_m", "centroid_y_m", "centroid_z_m",
                "deformation_index_xy",
            ])
            for snap in history:
                centroid = snap.verts.mean(axis=1, keepdims=True)
                r    = np.linalg.norm(snap.verts - centroid, axis=0)
                asp  = r.std() / r.mean() if r.mean() > 0 else 0.0
                xy = snap.verts[:2] - centroid[:2]
                cov = xy @ xy.T / xy.shape[1]
                eig = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0.0))
                deformation = (
                    (eig[-1] - eig[0]) / (eig[-1] + eig[0] + 1e-30)
                    if eig.size == 2 else 0.0
                )
                writer.writerow([
                    snap.step,
                    f"{snap.time:.6e}",
                    f"{snap.volume:.6e}",
                    f"{snap.strain_energy:.6e}",
                    f"{snap.F_hydro[0]:.4e}",
                    f"{snap.F_hydro[1]:.4e}",
                    f"{snap.F_hydro[2]:.4e}",
                    f"{np.linalg.norm(snap.F_elastic, axis=0).max():.4e}",
                    f"{np.linalg.norm(snap.u_surface, axis=0).max():.4e}",
                    f"{asp:.6f}",
                    f"{centroid[0, 0]:.6e}",
                    f"{centroid[1, 0]:.6e}",
                    f"{centroid[2, 0]:.6e}",
                    f"{deformation:.6f}",
                ])

        print(f"[VTK] Summary CSV → {csv_path}")
        return csv_path
