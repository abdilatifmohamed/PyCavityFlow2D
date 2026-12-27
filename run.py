"""Run the cavity at several Reynolds numbers and compare with Ghia et al. (1982).

    python run.py                    # Re 100, 400, 1000 on a 129 x 129 grid
    python run.py --re 100 --n 65    # quick run
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cavity import centerline_error, ghia, solve
from cavity.ghia import centerline

IMAGES = Path(__file__).parent / "images"


def plot(results):
    IMAGES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for k, r in enumerate(results):
        col = f"C{k}"
        x, u = centerline(r, "u")
        s, ref = ghia("u", int(r.re))
        ax[0].plot(u, x, col, label=f"Re {r.re:g}")
        ax[0].plot(ref, s, "o", mfc="none", c=col)
        x, v = centerline(r, "v")
        s, ref = ghia("v", int(r.re))
        ax[1].plot(x, v, col, label=f"Re {r.re:g}")
        ax[1].plot(s, ref, "o", mfc="none", c=col)
    ax[0].set(xlabel="u", ylabel="y", title="u along x = 0.5")
    ax[1].set(xlabel="x", ylabel="v", title="v along y = 0.5")
    ax[0].plot([], [], "ko", mfc="none", label="Ghia et al. (1982)")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES / "centerlines.png", dpi=130)

    fig, ax = plt.subplots(1, len(results), figsize=(4 * len(results), 4.3))
    for a, r in zip(fig.axes, results):
        a.contourf(r.x, r.x, r.omega, levels=np.linspace(-6, 6, 49), cmap="RdBu_r", extend="both")
        main = np.linspace(r.psi.min(), 0, 16)[:-1]                 # primary vortex
        eddies = np.geomspace(1e-7, max(r.psi.max(), 2e-7), 8)        # weak corner eddies
        a.contour(r.x, r.x, r.psi, levels=main, colors="k", linewidths=0.7, linestyles="solid")
        a.contour(r.x, r.x, r.psi, levels=eddies, colors="0.25", linewidths=0.5)
        a.set(aspect="equal", title=f"Re {r.re:g}", xticks=[], yticks=[])
    fig.suptitle("Streamlines on vorticity (red: counter-clockwise, blue: clockwise)")
    fig.tight_layout()
    fig.savefig(IMAGES / "streamlines.png", dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, nargs="+", default=[100, 400, 1000])
    ap.add_argument("--n", type=int, default=129, help="grid nodes per side (odd)")
    ap.add_argument("--scheme", default="central", choices=("central", "upwind"))
    args = ap.parse_args()
    results = []
    for re in args.re:
        r = solve(re, args.n, args.scheme)
        err = centerline_error(r)
        print(f"Re {re:6g}: {r.steps:6d} steps, {r.seconds:5.1f} s, converged {r.converged}, "
              f"RMS error vs Ghia  u {err['u']:.4f}  v {err['v']:.4f}")
        results.append(r)
    plot(results)
    print("figures in", IMAGES)


if __name__ == "__main__":
    main()
