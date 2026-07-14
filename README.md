# QuadPhys (Public Demo)

**QuadPhys** is a cell and soft-matter simulation framework developed during Bilkent FluidFrame Lab research (optical tweezers, RBC mechanics) and continued at RWTH. It was previously called **OptiFlow**; the codebase was renamed when the scope grew beyond optical flow alone.

This repository is a **partial public demo**, not the full production solver.

## Included in this demo

- Membrane mechanics: Skalak stretching + Helfrich bending (`quadphys/core/membrane.py`)
- FSI coupling concepts (`quadphys/core/fsi.py`)
- Surface mesh utilities and material laws
- VTK export helper (`quadphys/io/vtk_export.py`)
- Validation test + visualization notebooks

## Excluded (private full repo)

- Full Stokes/BEM/FEM solvers and channel-flow production pipelines
- OTGO optical force integration and GPU/Numba accelerators
- Cluster submission scripts and simulation result dumps
- Unpublished ICTAM/paper configurations

## Install

```bash
pip install -e .
# or: pip install numpy matplotlib pytest
```

## Demo

```bash
pytest tests/test_skalak_analytical.py -q
jupyter notebook notebooks/
```

## Notebooks

| Notebook | Description |
|----------|-------------|
| `membrane_mechanics_visualization.ipynb` | Skalak forces on a perturbed sphere mesh |
| `fsi_concepts_demo.ipynb` | Code tour of membrane + FSI modules |

## Name history

OptiFlow → QuadPhys (same project, expanded multiphysics scope).
