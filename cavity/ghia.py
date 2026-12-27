"""Benchmark centreline velocities of Ghia, Ghia and Shin, J. Comput. Phys. 48 (1982) 387-411,
Tables I and II (u along x = 0.5, v along y = 0.5)."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
REYNOLDS = (100, 400, 1000, 3200, 5000, 7500, 10000)
# Printed values that break the trend of their neighbours, most likely printing errors:
#   v, Re 400,  x = 0.9063: -0.238 between -0.228 and -0.450
#   u, Re 3200, y = 0.4531: -0.866 between -0.043 and -0.244
# Kept in the data and marked in the plots, left out of the error by default.
OUTLIERS = {("v", 400): (0.9063,), ("u", 3200): (0.4531,)}


def ghia(component, re):
    """Return (coordinate, value) for 'u' (vs y) or 'v' (vs x)."""
    if re not in REYNOLDS:
        raise ValueError(f"Ghia et al. give Re = {REYNOLDS}")
    table = np.genfromtxt(DATA / f"ghia_{component}.csv", delimiter=",", names=True)
    return table["y" if component == "u" else "x"], table[f"Re{re}"]


def centerline(result, component):
    """Computed centreline profile on the solver grid."""
    mid = len(result.x) // 2
    return result.x, (result.u[:, mid] if component == "u" else result.v[mid, :])


def centerline_error(result, skip_outliers=True):
    """RMS difference to Ghia at their points, for u and v."""
    out = {}
    for c in ("u", "v"):
        s, ref = ghia(c, int(result.re))
        x, val = centerline(result, c)
        d = np.interp(s, x, val) - ref
        if skip_outliers:
            d = d[~np.isin(np.round(s, 4), OUTLIERS.get((c, int(result.re)), ()))]
        out[c] = float(np.sqrt(np.mean(d**2)))
    return out
