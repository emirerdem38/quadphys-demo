# QuadPhys public demo (partial release)

**QuadPhys** and the earlier name **OptiFlow** refer to the same codebase. This folder is the single public GitHub release for that project.

## Included

- Skalak + Helfrich membrane models on triangulated surfaces
- FSI coupling module (educational; full time-stepping needs private solver backends)
- Sphere mesh utilities, material laws (Evans-Fung), VTK export
- Membrane validation test and two demo notebooks

## Excluded

- Full multiphysics stack: Stokes/BEM/FEM solvers, channel flow, Brownian hydrodynamics production runs
- OTGO optical force integration and CUDA/Numba accelerators
- Cluster scripts, regression baselines, `quadphys_results/` and `optiflow_results/` dumps
- Unpublished competitive benchmark configurations and lab calibration data

The complete solver remains in `Projects/QuadPhys` (private). Contact the author for collaboration.
