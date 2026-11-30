---
license: cc-by-nc-4.0
---

# Short Description

Based on the wave equation, this dataset contains trajectories starting from intial conditions as a sum of Gaussians that are propagated by the spatially varying wave speed that is a vertically layered medium, see https://arxiv.org/abs/2405.19101.

# Dimensions

The assembled NetCDF file has **two** variables. The first is called *solution* with dimensionality
  - 10512 (number of trajectories)
  - 15 (time steps)
  - 128 (x-dim)
  - 128 (y-dim)
The second variable is called *c* with dimensionality
  - 10512 (number of trajectories)
  - 128 (x-dim)
  - 128 (y-dim)

It was simulated on the unit square up to T=1 and saved as uniformly spaced in space and time.

# Train/Val/Test-split

10212/60/240 trajectories

# Download & Assembly

The dataset can be downloaded, e.g., via `huggingface-cli download`.

After download, the chunked data can be assembled into a single NetCDF file using the provided `assemble_data.py` script.
Use it as follows:
```bash
python assemble_data.py --input_dir . --output_file Wave-Layer.nc
```

---

# Additional Datasets (Tutorials 5–7)

The tutorial scripts `solve_helmholtz_tutorial.py`, `solve_rayleigh_taylor_tutorial.py`,
and `solve_richtmyer_meshkov_tutorial.py` auto-download their datasets into this
folder at runtime. Nothing here needs to be committed to git — see `.gitignore`.

## Helmholtz.h5 (Tutorial 5 — `camlab-ethz/Helmholtz`, ~5.2 GB)

Single-file dataset with a **heterogeneous layout**: per-sample groups
`Sample_i/` each containing `a` (variable coefficient field, 128x128), `bc`
(scalar Dirichlet boundary value), and `u` (solution, 128x128). 19,675
trajectories (19,043 train / 128 val / 512 test). Steady problem, 2-channel
input `[a-1, bc]`, 1-channel output.

## GCE-RT.nc (Tutorial 6 — `camlab-ethz/GCE-RT`, ~5.4 GB in 2 chunks)

Rayleigh-Taylor instability under gravity, gravitationally-stratified
compressible Euler. Assembled from `solution_0.nc` + `solution_1.nc` via an
HDF5 Virtual Dataset. The `solution` variable has shape
(1260, times, channels, 128, 128); the loader uses channels 0:4 as
`[rho],[u,v],[p]` and channel 5 as the gravity field `g` (5-channel I/O).
1,260 trajectories (1,030 train / 100 val / 130 test).

## CE-RM.nc (Tutorial 7 — `camlab-ethz/CE-RM`, ~8.7 GB in 2 chunks)

Richtmyer-Meshkov instability (shock-driven mixing), compressible Euler.
Assembled from `solution_0.nc` + `solution_1.nc` via an HDF5 Virtual Dataset.
4-channel `[rho],[u,v],[p]` I/O. 1,260 trajectories (1,030 train / 100 val /
130 test).
