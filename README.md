# PyCavityFlow2D

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25677300.svg)](https://doi.org/10.5281/zenodo.25677300)

A small Python solver for the classic lid-driven cavity: a square box of fluid whose
top wall slides to the right. It's the standard first test for any incompressible
CFD code, and I wrote this one to check my numerics against the benchmark of
Ghia, Ghia and Shin (1982).

![Centreline velocities against Ghia et al.](images/centerlines.png)

![Streamlines](images/streamlines.png)

## How it works
- Streamfunction-vorticity form of the 2D Navier-Stokes equations
- Second-order finite differences on a uniform grid
- Fast sine-transform Poisson solver for the streamfunction
- Thom's formula for the wall vorticity
- Explicit time stepping until the flow stops changing

All of it is in [cavity/solver.py](cavity/solver.py), about 130 lines. Results are saved
in `results/`, so long runs don't need repeating.

## Results
| Re | Grid | Run time | RMS error vs Ghia, u | RMS error vs Ghia, v |
|---|---|---|---|---|
| 100 | 129 × 129 | 16 s | 0.002 | 0.004 |
| 400 | 129 × 129 | 7 s | 0.003 | 0.002 |
| 1000 | 129 × 129 | 27 s | 0.008 | 0.006 |
| 3200 | 257 × 257 | 27 min | 0.012 | 0.013 |

At Re 100 the main vortex strength is ψ = −0.1034, the same as Ghia's −0.1034.
At Re 3200 a third small vortex shows up in the top-left corner, as Ghia also found.

Two of Ghia's printed points don't fit their neighbours (v at x = 0.9063 for Re 400,
u at y = 0.4531 for Re 3200) and look like printing errors. I leave them out of
the plot and the error.

I stopped at Re 3200. Above that this explicit solver gets very slow, and later
studies found the cavity flow is no longer steady beyond Re ≈ 8000, so a steady
solution there isn't meaningful.

## Is it accurate?
The error falls about 4 times each time the grid spacing halves, which is what a
second-order method should do.

![Grid convergence](images/grid_convergence.png)

## Run it
```
pip install -r requirements.txt
python run.py                  # Re 100, 400, 1000 and 3200 (the last takes ~30 min)
python run.py --re 100 --n 65  # quick check, about a second
python convergence.py          # grid convergence at Re 100
python -m pytest               # tests
```

## Reference
U. Ghia, K. N. Ghia and C. T. Shin, "High-Re solutions for incompressible flow using
the Navier-Stokes equations and a multigrid method", *J. Comput. Phys.* 48 (1982) 387-411.

F. Auteri, N. Parolini and L. Quartapelle, "Numerical investigation on the stability of
singular driven cavity flow", *J. Comput. Phys.* 183 (2002) 1-25.

## License
MIT. Made by Abdilatif Mohamednor Mohamed.
