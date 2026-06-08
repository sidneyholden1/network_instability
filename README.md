# Length-scale selection in adaptive transport networks

Network instability solver and analysis code accompanying:

> S. Holden, M. Morrell, G. Vasil, E. Katifori,
> *Length-scale selection in adaptive transport networks*,
> arXiv:2605.16130 (2026).

This repository integrates a continuum model of adaptive biological
transport-network formation (motivated by leaf venation and related systems)
in a 2D slab geometry. The model develops a finite-wavelength instability
that selects a characteristic channel spacing. The solver evolves the
gradient-flow dynamics to saturation and measures the selected length scales as
a function of the control parameter `R/Rc`; the linear-stability tools predict
the critical point and the fastest-growing mode used to seed the runs.

## Repository layout

```
.
├── README.md
├── config.py            # all run parameters (edit this to change R/Rc, mesh, etc.)
├── solver.py            # the solver: run this
├── tools.py             # critical point, dispersion relation, ICs, PSD projection (numpy-only)
├── analysis.py          # post-processing: snapshots -> channel statistics & figure arrays
├── extract_channels.py  # batch-runs analysis.py over the raw runs -> data/channel_stats.npz
├── figures.ipynb       # builds all paper figures (1, 2, 3) in one notebook
└── data/                # processed arrays + one snapshot the figures are built from
```

The files live in one directory, so the plain imports (`from config import *`,
`from tools import *`, `import analysis`) resolve under `python solver.py` or
inside the notebook — there is no package to install and nothing to put on
`PYTHONPATH`.

There are two dependency surfaces, kept deliberately separate. The **solver**
side (`solver.py`, `config.py`, `tools.py`) is numpy-only on top of Firedrake,
so it stays importable in the cluster environment. The **analysis** side
(`analysis.py`, `extract_channels.py`, `figures.ipynb`) pulls in scipy, pyvista
and matplotlib; `analysis.py` imports those lazily, inside the functions that
need them, so the two surfaces never touch.

## Requirements

*Solver* (`solver.py`):

- [Firedrake](https://www.firedrakeproject.org/) (bundles PETSc, MUMPS, PETSc4py and mpi4py)
- NumPy
- An MPI implementation (the runs used `mpirun`)
- [ParaView](https://www.paraview.org/) (optional) to view the `.pvd` field output

*Analysis and figures* (`analysis.py`, `extract_channels.py`, `figures.ipynb`):

- NumPy, SciPy, [PyVista](https://pyvista.org/) (reads the Firedrake `.vtu`/`.pvtu` output)
- Matplotlib and Jupyter (to run the notebook)

The paper's runs were carried out with Firedrake on the Flatiron Institute
*rusty* cluster. Firedrake installation is the only nontrivial step; follow the
upstream instructions. No other build is required.

## Running a simulation

1. Open `config.py` and set `C_super`, which fixes the control parameter via
   `R = C_super * Rc`. The runs in the paper use
   `C_super ∈ {100, 200, 500, 1000, 2000, 5000}`.
2. Run:

   ```bash
   mpirun -n <N> python solver.py
   ```

   where `<N>` is the number of MPI ranks (the paper's runs used 64).

Output for each run is written under `outdir`, which defaults to
`output/R<C_super>/`, so different `C_super` values land in separate
subdirectories automatically. The run is checkpointed and is safe to restart:
relaunching the same command resumes from the last checkpoint, and any output
written past it is trimmed so the final on-disk state matches a single
continuous run.

## The model and discretization

The state is the pressure `p` together with the symmetric conductivity tensor
`K = [[Kxx, Kxz], [Kxz, 1 + Kzz]]`, written in **perturbation form** about the
uniform vertical background `K₀ = [[0,0],[0,1]]` with imposed flux
`Γ₀ = (0, −1)`. The effective tensor in the flux is `M = K + κ I`.

The metabolic nonlinearity is

```
f(K) = ( (|K|² + ε) / (1 + ε) )^((γ − 2)/2),    |K|² = Kxx² + 2 Kxz² + (1 + Kzz)².
```

The `(1 + ε)` normalization is not cosmetic: it enforces `f = 1` on the uniform
background, making it an exact fixed point of the dynamics.

Spatial discretization is mixed finite elements on a periodic-in-`x`
rectangular mesh: `p` in continuous `CG1`, the three `K` components in
discontinuous `DG1` with a **symmetric interior-penalty (SIPG)** treatment of
the gradient-energy term (coefficient `η = 1/R`). Fixed boundary conditions are
imposed weakly on `Kxx` and `Kzz` in the `z`-direction. Time stepping is
backward Euler with an adaptive step size; each nonlinear solve is Newton
(PETSc SNES, `newtonls` + L2 line search) with a direct LU/MUMPS inner solve. A
PSD projection (eigenvalue surgery, floor `psd_floor`) is applied at every
Newton step to keep `K` positive semidefinite. Initial conditions are a
low-amplitude random superposition of low-wavenumber modes (`ic_amp`, `seed`).

Default physical parameters (`config.py`): `γ = 0.5`, `κ = 0.1`,
`ε = κ² = 0.01`, giving `Rc ≈ 36.39` and `kc ≈ 2.6551` at vertical wavenumber
`q = 1`. `critical_k_R` in `tools.py` recomputes `(kc, Rc)` from the dispersion
relation at import time.

## Runs in the paper

All runs share the physical parameters above (and `nc = 8`).
`R/Rc = C_super`. `Nx` is computed from `Nz` and the box aspect
ratio in `config.py` (`Nx = 6 Nz` here), so it is listed only for reference.

| C_super (R/Rc) | Nz  | Nx (derived) | T_final |
|----------------|-----|--------------|---------|
| 100            | 128 | 768          | 1000    |
| 200            | 128 | 768          | 400     |
| 500            | 192 | 1152         | 250     |
| 1000           | 192 | 1152         | 250     |
| 2000           | 256 | 1536         | 400     |
| 5000           | 384 | 2304         | 400     |

## Output files

Each run directory contains:

- `fields.pvd` (+ backing `.vtu`/`.pvtu`) — field snapshots written every
  `save_every` time units. Open `fields.pvd` in ParaView. Fields: `pressure`,
  `Kxx`, `Kxz`, `Kzz`, `K_norm`.
- `diagnostics.csv` — scalar time series with columns:
  `step, time, dt, max_K, max_p, E_total, E_transport, E_metabolic,
  E_diffusion, psd_newton, psd_post, wall_s`.
- `checkpoint.h5` — restart state (atomic write; enables crash-safe resume).

## Data availability

The raw field output and checkpoints are large and are **not** distributed with 
this repository. The full simulation data is available from the authors upon 
reasonable request; alternatively, any run can be regenerated from the configurations 
in the table above by running `solver.py`.

Figures 1 and 2 need no data files (Figure 1's panel (a)–(d) are schematics and
Figure 2 is generated from `tools.py`). The `data/` directory contains only the
small inputs the remaining panels need — Figure 3 in full, plus Figure 1's
panel (e):

- `crossings_all.npz` — crossing-count time series `N(t)` per run → Fig 3(b)
- `channel_stats.npz` — per-channel `K_ch`, `w`, `λ` per run, extracted at the
  sampling time `t = t_peak + 3 τ_coarsen` (the `t̃ = 3` snapshot) → Fig 3(c), (d)
- `snapshot_R1000_tt3.vtu` — the single `R/Rc = 1000`, `t̃ = 3` field snapshot
  → Fig 3(a) and its optional live-extraction cell, and the `‖K‖` field in Fig 1(e)

`channel_stats.npz` is produced by `extract_channels.py`, which runs the
`analysis.py` extraction over the raw snapshots of all six runs; point its
`RUNS` dict at your own output to regenerate it. Only the `R/Rc = 1000` snapshot
is shipped here — enough to reproduce panel (a) and to demonstrate the
extraction pipeline live (it regenerates the `R/Rc = 1000` point). With the raw
output for all six runs (regenerated, or obtained from the authors), the full
chain config → solver → raw fields → `analysis.py` → processed arrays → figures
is reproducible.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Holden_network_length_scale,
  title         = {Length-scale selection in adaptive transport networks},
  author        = {Holden, S. and Morrell, M. and Vasil, G. M. and Katifori, E.},
  year          = {2026},
  eprint        = {2605.16130},
  archivePrefix = {arXiv}
}
```
