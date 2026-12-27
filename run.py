"""Run the cavity at several Reynolds numbers and compare with Ghia et al. (1982).

    python run.py                    # Re 100, 400, 1000 (129 x 129) and 3200 (257 x 257)
    python run.py --re 100 --n 65    # quick run
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cavity import Result, centerline_error, ghia, solve
from cavity.ghia import OUTLIERS, centerline

IMAGES = Path(__file__).parent / "images"
RESULTS = Path(__file__).parent / "results"


def run_case(re, n, scheme, fresh=False):
    """Solve, or load an earlier result from results/ (long runs are kept)."""
    path = RESULTS / f"re{re:g}_n{n}_{scheme}.npz"
    if path.exists() and not fresh:
        d = np.load(path)
        return Result(re, d["x"], d["psi"], d["omega"], d["u"], d["v"], bool(d["converged"]),
                      int(d["steps"]), float(d["seconds"]))
    log = lambda step, res: print(f"  Re {re:g}: step {step}, residual {res:.2e}", flush=True)
    r = solve(re, n, scheme, progress=log)
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(path, x=r.x, psi=r.psi, omega=r.omega, u=r.u, v=r.v,
                        converged=r.converged, steps=r.steps, seconds=r.seconds)
    return r


def plot(results):
    IMAGES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for k, r in enumerate(results):
        col = f"C{k}"
        for a, c in zip(ax, ("u", "v")):
            x, val = centerline(r, c)
            s, ref = ghia(c, int(r.re))
            bad = np.isin(np.round(s, 4), OUTLIERS.get((c, int(r.re)), ()))
            pts = (ref, s) if c == "u" else (s, ref)
            line = (val, x) if c == "u" else (x, val)
            a.plot(*line, col, label=f"Re {r.re:g}")
            a.plot(pts[0][~bad], pts[1][~bad], "o", mfc="none", c=col)
            a.plot(pts[0][bad], pts[1][bad], "x", c=col, ms=8, mew=2)
    ax[0].set(xlabel="u", ylabel="y", title="u along x = 0.5")
    ax[1].set(xlabel="x", ylabel="v", title="v along y = 0.5")
    ax[0].plot([], [], "ko", mfc="none", label="Ghia et al. (1982)")
    ax[0].plot([], [], "kx", mew=2, label="Ghia misprint")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES / "centerlines.png", dpi=130)

    fig, ax = plt.subplots(1, len(results), figsize=(3.6 * len(results), 4.0))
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
    ap.add_argument("--re", type=float, nargs="+", default=[100, 400, 1000, 3200])
    ap.add_argument("--n", type=int, default=129, help="grid nodes per side (odd)")
    ap.add_argument("--scheme", default="central", choices=("central", "upwind"))
    ap.add_argument("--fresh", action="store_true", help="ignore saved results")
    ap.add_argument("--grid", type=int, nargs="*", default=[],
                    help="grid per Re, e.g. --re 100 3200 --grid 129 257")
    args = ap.parse_args()
    grids = args.grid or [257 if re > 1000 else args.n for re in args.re]   # Ghia: 257 for Re > 1000
    results = []
    for re, n in zip(args.re, grids):
        r = run_case(re, n, args.scheme, args.fresh)
        err = centerline_error(r)
        print(f"Re {re:6g} on {n}x{n}: {r.steps:7d} steps, {r.seconds:5.1f} s, converged {r.converged}, "
              f"RMS error vs Ghia  u {err['u']:.4f}  v {err['v']:.4f}")
        results.append(r)
    plot(results)
    print("figures in", IMAGES)


if __name__ == "__main__":
    main()
