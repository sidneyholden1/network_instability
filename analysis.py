"""
analysis.py — post-processing helpers: raw snapshots -> figure-ready arrays.

This is the analysis-side counterpart to tools.py. tools.py is numpy-only and is
imported by the solver (solver.py / config.py do `from tools import *`), so it must
stay importable in the Firedrake/cluster environment. The heavier dependencies used
to turn raw output into figures — pyvista, scipy — live here instead and are imported
lazily inside the functions that need them, so `import analysis` is cheap and the
solver's dependency surface never touches pyvista.

Used by:
  - extract_channels.py — batch extraction across all runs -> data/channel_stats.npz
  - figures.ipynb       — panel (a) field + the optional live-extraction cell

Contents:
  load_snapshots, snapshot_nearest   — parse Firedrake PVD output, pick a snapshot
  two_exp, fit_two_exp, sampling_time — crossing-count coarsening fit & sampling time
  loglog_fit                          — log-log OLS slope with standard error
  K_norm_on_z_lines, per_channel_stats_row, local_spacing, channel_stats_from_mesh
                                      — per-channel statistics (K, w, w_eff, lambda)
  compute_Jz_field                    — vertical-flux field for the panel (a) snapshot

Heavier deps (pyvista, scipy) are imported lazily inside functions; numpy and the
stdlib ElementTree are the only top-level imports.
"""

import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path

# ================================================================
#  EXTRACTION DEFAULTS
# ================================================================
N_X         = 2000                          # samples per z-line
THRESH_FRAC = 0.05                          # channel detection threshold (of K_norm_max)
WIDTH_FRAC  = 0.5                           # width measured at this fraction of peak K
TILDE_T     = 3.0                           # sampling time in units of tau_coarsen past peak
Z_FRACS     = np.arange(0.10, 0.95, 0.05)   # z-lines to average channel stats over
KAPPA       = 0.1                           # background conductance (for J_z)


# ================================================================
#  SNAPSHOT I/O
# ================================================================
def load_snapshots(run_dir):
    """Parse the PVD in run_dir, return [(time, vtu_path), ...] sorted by time."""
    pvd = next(Path(run_dir).glob("*.pvd"))
    tree = ET.parse(pvd)
    out = []
    for ds in tree.getroot().iter("DataSet"):
        t  = float(ds.attrib["timestep"])
        fp = (pvd.parent / ds.attrib["file"]).resolve()
        out.append((t, fp))
    out.sort(key=lambda x: x[0])
    return out


def snapshot_nearest(run_dir, t_target):
    """Return the (time, vtu_path) snapshot in run_dir closest to t_target."""
    snaps = load_snapshots(run_dir)
    times = np.array([s[0] for s in snaps])
    return snaps[int(np.argmin(np.abs(times - t_target)))]


# ================================================================
#  CROSSINGS -> COARSENING TIME SCALE (sets the sampling time)
# ================================================================
def two_exp(t, N_inf, A, B, tau_fast, tau_coarsen, t0):
    """Fast rise then slow coarsening decay of the crossing count."""
    return N_inf + A*np.exp(-(t - t0)/tau_coarsen) - B*np.exp(-(t - t0)/tau_fast)


def fit_two_exp(t, N, clip_frac=0.5):
    """Fit two_exp to a crossing-count time series N(t); returns the parameter vector."""
    from scipy.optimize import curve_fit

    i_peak = int(np.argmax(N))
    t_peak, N_peak = t[i_peak], N[i_peak]
    N_inf_g = N[-50:].mean() if len(N) >= 50 else N[-10:].mean()
    i_start = int(np.argmax(N > clip_frac * N_peak))
    p0     = [N_inf_g, N_peak - N_inf_g, N_peak, 2.0, 50.0, 0.9*t_peak]
    bounds = ([0, 0, 0, 0.1, 10, 0], [np.inf, np.inf, np.inf, 5, 500, t_peak])
    popt, _ = curve_fit(two_exp, t[i_start:], N[i_start:],
                        p0=p0, bounds=bounds, maxfev=20000)
    return popt


def sampling_time(t_arr, c_mean, tau_coarsen, tilde_t=TILDE_T):
    """Sampling time: tilde_t coarsening times past the peak of the crossing count."""
    return t_arr[int(np.argmax(c_mean))] + tilde_t * tau_coarsen


# ================================================================
#  LOG-LOG SCALING FIT
# ================================================================
def loglog_fit(x, y):
    """log10-log10 OLS slope with standard error. Returns (slope, intercept, err)."""
    lx, ly = np.log10(x), np.log10(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    n = len(lx)
    if n > 2:
        s_yx = np.sqrt(np.sum((ly - slope*lx - intercept)**2)/(n - 2))
        s_x  = np.std(lx, ddof=1)
        err  = s_yx / (s_x * np.sqrt(n - 1))
    else:
        err = 0.0
    return slope, intercept, err


# ================================================================
#  PER-CHANNEL STATISTICS
# ================================================================
def K_norm_on_z_lines(mesh, z_fracs=Z_FRACS, n_x=N_X):
    """Sample |K| along horizontal lines at the given fractional z-heights."""
    import pyvista as pv

    pts = mesh.points
    Lx, Lz = pts[:, 0].max(), pts[:, 1].max()
    Kxx_a = np.asarray(mesh["Kxx"]); Kxz_a = np.asarray(mesh["Kxz"])
    Kzz_a = np.asarray(mesh["Kzz"])
    K_norm_max = np.sqrt(Kxx_a**2 + 2*Kxz_a**2 + (1.0 + Kzz_a)**2).max()
    slices = np.zeros((len(z_fracs), n_x))
    for ki, zf in enumerate(z_fracs):
        line = pv.Line((0, zf*Lz, 0), (Lx, zf*Lz, 0), resolution=n_x - 1)
        s = line.sample(mesh)
        a, b, c = np.asarray(s["Kxx"]), np.asarray(s["Kxz"]), np.asarray(s["Kzz"])
        slices[ki] = np.sqrt(a**2 + 2*b**2 + (1.0 + c)**2)
    return slices, Lx, K_norm_max


def _cross_x(K, i_pk, bound, L, dx, direction):
    """x where K crosses level L walking from i_pk toward `bound` (linear interp);
       direction = +1 (right) or -1 (left); clips to `bound` if no crossing."""
    i = i_pk
    while i != bound and K[i] >= L:
        i += direction
    if K[i] >= L:
        return i * dx
    j = i - direction
    frac = (K[j] - L) / (K[j] - K[i])
    return (j + direction * frac) * dx


def per_channel_stats_row(K_row, Lx, K_norm_max,
                          thresh_frac=THRESH_FRAC, width_frac=WIDTH_FRAC):
    """Per-channel peak K, width, effective width, and centre for one z-line."""
    import scipy.ndimage as ndi

    K_use = K_row[:-1]; n, dx = len(K_use), Lx / len(K_use)
    above = K_use > thresh_frac * K_norm_max
    empty = (np.array([]),) * 4
    if not above.any():
        return empty
    if above.all():
        Kp = K_use.max()
        return (np.array([Kp]), np.array([Lx]),
                np.array([K_use.sum() * dx / Kp]), np.array([Lx / 2]))
    shift = int(np.argmin(above.astype(int)))
    K_r, above_r = np.roll(K_use, -shift), np.roll(above, -shift)
    labels, n_comp = ndi.label(above_r)
    seg_idx = [np.where(labels == cc)[0] for cc in range(1, n_comp + 1)]
    peaks   = [int(idx[np.argmax(K_r[idx])]) for idx in seg_idx]
    K_out, w_out, we_out, xc_out = [], [], [], []
    for c, (idx, i_pk) in enumerate(zip(seg_idx, peaks)):
        Kp = K_r[i_pk]; L = width_frac * Kp
        lo = 0      if c == 0          else peaks[c-1] + int(np.argmin(K_r[peaks[c-1]:i_pk+1]))
        hi = (n-1)  if c == n_comp-1   else i_pk      + int(np.argmin(K_r[i_pk:peaks[c+1]+1]))
        xL = _cross_x(K_r, i_pk, lo, L, dx, -1)
        xR = _cross_x(K_r, i_pk, hi, L, dx, +1)
        K_out.append(Kp)
        w_out.append(xR - xL)
        we_out.append(K_r[idx].sum() * dx / Kp)
        xc_out.append(((idx.mean() * dx) + shift * dx) % Lx)
    return np.array(K_out), np.array(w_out), np.array(we_out), np.array(xc_out)


def local_spacing(xc, Lx):
    """Periodic local channel spacing lambda from a set of channel centres xc."""
    n = len(xc)
    if n < 2: return np.full(n, np.nan)
    order = np.argsort(xc); xs = xc[order]
    prev_x = np.concatenate(([xs[-1] - Lx], xs[:-1]))
    next_x = np.concatenate(( xs[1:],         [xs[0] + Lx]))
    lam_sorted = (next_x - prev_x) / 2
    lam = np.empty(n); lam[order] = lam_sorted
    return lam


def channel_stats_from_mesh(mesh, z_fracs=Z_FRACS, n_x=N_X,
                            thresh_frac=THRESH_FRAC, width_frac=WIDTH_FRAC):
    """Pool per-channel (K, w, w_eff, lambda) over all z-lines of one snapshot mesh.

    Returns a dict with arrays K_i, w_i, we_i, lam_i (one entry per detected channel).
    This is the per-run extraction used both by extract_channels.py and the notebook's
    live-extraction cell.
    """
    slices, Lx, K_norm_max = K_norm_on_z_lines(mesh, z_fracs, n_x)
    K_all, w_all, we_all, lam_all = [], [], [], []
    for row in slices:
        K_i, w_i, we_i, xc_i = per_channel_stats_row(row, Lx, K_norm_max,
                                                     thresh_frac, width_frac)
        if len(K_i) < 2:
            continue
        lam_i = local_spacing(xc_i, Lx)
        good  = np.isfinite(lam_i) & (w_i > 0) & (we_i > 0) & (lam_i > 0)
        K_i, w_i, we_i, lam_i = K_i[good], w_i[good], we_i[good], lam_i[good]
        if len(K_i) == 0:
            continue
        K_all.extend(K_i); w_all.extend(w_i); we_all.extend(we_i); lam_all.extend(lam_i)
    return dict(K_i=np.array(K_all), w_i=np.array(w_all),
                we_i=np.array(we_all), lam_i=np.array(lam_all))


# ================================================================
#  SNAPSHOT FIELDS FOR PLOTTING (triangulated for tripcolor)
# ================================================================
def _triangulate(mesh):
    """Node coords, triangle connectivity, and (Lx, Lz) for a snapshot mesh."""
    x_pts, z_pts = mesh.points[:, 0], mesh.points[:, 1]
    if 5 in mesh.cells_dict:                      # native triangles
        cells = mesh.cells_dict[5]
    else:                                         # split quads into triangles
        quads = mesh.cells_dict[9]
        cells = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return x_pts, z_pts, cells, float(x_pts.max()), float(z_pts.max())


def compute_Jz_field(mesh, kappa=KAPPA):
    """Vertical flux -J_z on the mesh (Figure 3 panel a).

    Returns dict(x, z, cells, Jz, Lx, Lz): node coords, triangle indices, the
    plotted field (-J_z), and the domain extents.
    """
    x_pts, z_pts, cells, Lx, Lz = _triangulate(mesh)
    gp = mesh.compute_derivative(scalars="pressure")["gradient"]
    dpx, dpz = gp[:, 0], gp[:, 1]
    Kxz = np.asarray(mesh["Kxz"]); Kzz = np.asarray(mesh["Kzz"])
    Jz  = Kxz * dpx + (1.0 + Kzz + kappa) * (dpz - 1.0)
    return dict(x=x_pts, z=z_pts, cells=cells, Jz=-Jz, Lx=Lx, Lz=Lz)


def Knorm_field(mesh):
    """Conductance magnitude |K| = sqrt(Kxx^2 + 2 Kxz^2 + (1 + Kzz)^2) at the
    mesh nodes (Figure 1 panel e), with triangle connectivity for tripcolor.

    Returns dict(x, z, cells, Knorm, Lx, Lz).
    """
    x_pts, z_pts, cells, Lx, Lz = _triangulate(mesh)
    Kxx = np.asarray(mesh["Kxx"]); Kxz = np.asarray(mesh["Kxz"])
    Kzz = np.asarray(mesh["Kzz"])
    Knorm = np.sqrt(Kxx**2 + 2*Kxz**2 + (1.0 + Kzz)**2)
    return dict(x=x_pts, z=z_pts, cells=cells, Knorm=Knorm, Lx=Lx, Lz=Lz)
