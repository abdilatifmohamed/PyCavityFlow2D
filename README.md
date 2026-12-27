# PyCavityFlow2D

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

All of it is in [cavity/solver.py](cavity/solver.py), about 130 lines.

## Results (129 × 129 grid)
| Re | Run time | RMS error vs Ghia, u | RMS error vs Ghia, v |
|---|---|---|---|
| 100 | 14 s | 0.002 | 0.004 |
| 400 | 15 s | 0.003 | 0.002 |
| 1000 | 48 s | 0.008 | 0.006 |

At Re 100 the main vortex strength is ψ = −0.1034, the same as Ghia's −0.1034.

One of Ghia's printed points (v at x = 0.9063, Re 400) doesn't fit its neighbours
and sits off every curve. I keep it in the plot but leave it out of the error.

## Run it
```
pip install -r requirements.txt
python run.py                  # Re 100, 400, 1000
python run.py --re 100 --n 65  # quick check, about a second
python -m pytest               # tests
```

## Reference
U. Ghia, K. N. Ghia and C. T. Shin, "High-Re solutions for incompressible flow using
the Navier-Stokes equations and a multigrid method", *J. Comput. Phys.* 48 (1982) 387-411.

## License
MIT. Made by Abdilatif Mohamednor Mohamed.
