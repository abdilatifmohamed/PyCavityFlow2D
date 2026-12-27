"""Lid-driven cavity flow with the streamfunction-vorticity method.

    d(omega)/dt + u d(omega)/dx + v d(omega)/dy = lap(omega) / Re
    lap(psi) = -omega,    u = d(psi)/dy,    v = -d(psi)/dx

Unit square, lid at y = 1 moving with u = 1, uniform grid of n x n nodes.
Arrays are indexed [j, i] = [y, x]. Second-order finite differences, a fast
sine-transform Poisson solver, Thom's wall vorticity and explicit pseudo-time
stepping to the steady state.
"""
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dstn, idstn


def poisson(omega, h):
    """Solve lap(psi) = -omega with psi = 0 on all walls (exact for the 5-point stencil)."""
    rhs = -omega[1:-1, 1:-1]
    m = rhs.shape[0]
    k = np.arange(1, m + 1)
    lam = (2 * np.cos(np.pi * k / (m + 1)) - 2) / h**2
    psi = np.zeros_like(omega)
    psi[1:-1, 1:-1] = idstn(dstn(rhs, type=1) / (lam[:, None] + lam[None, :]), type=1)
    return psi


def velocity(psi, h):
    u = np.zeros_like(psi)
    v = np.zeros_like(psi)
    u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
    v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)
    u[-1, 1:-1] = 1.0                                   # moving lid
    return u, v


def wall_vorticity(omega, psi, h):
    """Thom's second-order formula on each wall; corners take the mean of their neighbours."""
    omega[0, :] = -2 * psi[1, :] / h**2
    omega[-1, :] = -2 * psi[-2, :] / h**2 - 2 / h
    omega[:, 0] = -2 * psi[:, 1] / h**2
    omega[:, -1] = -2 * psi[:, -2] / h**2
    for j, i, dj, di in ((0, 0, 1, 1), (0, -1, 1, -1), (-1, 0, -1, 1), (-1, -1, -1, -1)):
        omega[j, i] = 0.5 * (omega[j + dj, i] + omega[j, i + di])


def laplacian(f, h):
    return (f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1] - 4 * f[1:-1, 1:-1]) / h**2


def convection(w, u, v, h, scheme):
    uc, vc, wc = u[1:-1, 1:-1], v[1:-1, 1:-1], w[1:-1, 1:-1]
    if scheme == "central":
        wx = (w[1:-1, 2:] - w[1:-1, :-2]) / (2 * h)
        wy = (w[2:, 1:-1] - w[:-2, 1:-1]) / (2 * h)
    elif scheme == "upwind":
        wx = np.where(uc > 0, wc - w[1:-1, :-2], w[1:-1, 2:] - wc) / h
        wy = np.where(vc > 0, wc - w[:-2, 1:-1], w[2:, 1:-1] - wc) / h
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return uc * wx + vc * wy


@dataclass
class Result:
    re: float
    x: np.ndarray
    psi: np.ndarray
    omega: np.ndarray
    u: np.ndarray
    v: np.ndarray
    converged: bool
    steps: int
    seconds: float
    history: list = field(default_factory=list)      # (step, residual)


def time_step(u, v, h, re, safety=0.8):
    """Explicit limits: convection, diffusion, and 2 nu / |u|^2 for central differences."""
    speed2 = float(np.max(u**2 + v**2))
    umax = float(np.max(np.abs(u)) + np.max(np.abs(v)))
    limits = [h / umax, re * h**2 / 4, 2 / (re * speed2)]
    return safety * min(limits)


def solve(re=100.0, n=129, scheme="central", tol=1e-5, max_steps=3_000_000, report=200,
          progress=None):
    """Run to steady state; converged when max |d(omega)/dt| < tol (relative to the lid vorticity scale)."""
    h = 1.0 / (n - 1)
    omega = np.zeros((n, n))
    psi = np.zeros((n, n))
    u, v = velocity(psi, h)
    history, converged, t0 = [], False, time.perf_counter()
    for step in range(1, max_steps + 1):
        wall_vorticity(omega, psi, h)
        dt = time_step(u, v, h, re)
        rate = laplacian(omega, h) / re - convection(omega, u, v, h, scheme)
        omega[1:-1, 1:-1] += dt * rate
        psi = poisson(omega, h)
        u, v = velocity(psi, h)
        if step % report == 0:
            residual = float(np.max(np.abs(rate))) * h     # scaled by the wall vorticity ~ 1/h
            history.append((step, residual))
            if progress and step % (50 * report) == 0:
                progress(step, residual)
            if not np.isfinite(residual):
                raise FloatingPointError(f"diverged at step {step}")
            if residual < tol:
                converged = True
                break
    wall_vorticity(omega, psi, h)
    x = np.linspace(0.0, 1.0, n)
    return Result(re, x, psi, omega, u, v, converged, step, time.perf_counter() - t0, history)
