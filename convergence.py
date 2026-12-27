"""Grid convergence at Re 100: error against a 257 x 257 solution should fall 4x per grid halving.

    python convergence.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import IMAGES, run_case

GRIDS = (17, 33, 65, 129)
REF = 257


def main():
    ref = run_case(100, REF, "central")
    h, err_u, err_psi = [], [], []
    for n in GRIDS:
        r = run_case(100, n, "central")
        step = (REF - 1) // (n - 1)                       # coarse nodes coincide with fine nodes
        mid = n // 2
        err_u.append(np.max(np.abs(r.u[:, mid] - ref.u[::step, REF // 2])))
        err_psi.append(abs(r.psi.min() - ref.psi.min()))
        h.append(1 / (n - 1))
    order = np.polyfit(np.log(h), np.log(err_u), 1)[0]
    for n, eu, ep in zip(GRIDS, err_u, err_psi):
        print(f"n {n:4d}: centreline u error {eu:.2e}, psi_min error {ep:.2e}")
    print(f"observed order {order:.2f}")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.loglog(h, err_u, "o-", label="centreline u (max error)")
    ax.loglog(h, err_psi, "s-", label=r"main vortex $\psi_{min}$")
    hh = np.array([h[0], h[-1]])
    ax.loglog(hh, err_u[-1] * (hh / h[-1]) ** 2, "k--", lw=1, label="slope 2")
    ax.set(xlabel="grid spacing h", ylabel="error vs 257 x 257 grid",
           title=f"Grid convergence, Re 100 (order {order:.2f})")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "grid_convergence.png", dpi=130)


if __name__ == "__main__":
    main()
