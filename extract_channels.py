"""
extract_channels.py — raw snapshots -> data/channel_stats.npz for figures.ipynb.

Run once, wherever the raw Firedrake output is available (the cluster, or runs
regenerated from config.py). For each run it:

  1. fits the crossing-count time series N(t) to find the coarsening time scale,
  2. picks the snapshot at the sampling time t = t_peak + TILDE_T * tau_coarsen,
  3. extracts per-channel statistics (peak conductance K, width w, effective
     width w_eff, local spacing lambda) on a set of z-lines, and
  4. pools them per run into data/channel_stats.npz.

Together with the already-present data/crossings_all.npz this is everything
figures.ipynb needs for panels (b), (c), (d) and the summary table. Panel (a)
and the optional live-extraction cell read the shipped R/Rc=1000 snapshot
directly, so this script no longer writes a separate panel field.

All the heavy lifting lives in analysis.py — this file is just the per-run loop
and the path configuration, which is the part you edit to point at your own runs.

Requires: numpy, scipy, pyvista (all via analysis.py).
"""

import numpy as np
from pathlib import Path

import analysis as an

# ================================================================
#  PATHS  (edit RUNS to point at your own raw output)
# ================================================================
DATA      = Path("data")
CROSSINGS = DATA / "crossings_all.npz"

# raw snapshot output — point RAW_ROOT at wherever the archived runs live
RAW_ROOT  = Path("/mnt/home/sholden/ceph/network_instability")
RUNS = {
    100:  RAW_ROOT / "run036",
    200:  RAW_ROOT / "run038",
    500:  RAW_ROOT / "run047",
    1000: RAW_ROOT / "run050",
    2000: RAW_ROOT / "run043",
    5000: RAW_ROOT / "run046",
}

# ================================================================
#  CROSSINGS -> SAMPLING TIME PER RUN
# ================================================================
import pyvista as pv

cd = np.load(CROSSINGS)
R_VALUES = [int(R) for R in cd["R_over_Rc"]]
crossings = {R: {"t": cd[f"times_{R}"], "crossings": cd[f"counts_{R}"]}
             for R in R_VALUES}

# ================================================================
#  PER-RUN CHANNEL EXTRACTION
# ================================================================
per_run = {}
print(f"{'R/Rc':>6}  {'channels':>9}  {'t_snap':>8}")
print("-" * 28)
for run in sorted(RUNS):
    t_arr  = np.array(crossings[run]["t"])
    c_mean = np.array(crossings[run]["crossings"]).mean(axis=1)
    _, _, _, _, tau_c, _ = an.fit_two_exp(t_arr, c_mean)
    t_target = an.sampling_time(t_arr, c_mean, tau_c)

    t_snap, fp = an.snapshot_nearest(RUNS[run], t_target)
    mesh = pv.read(fp)
    stats = an.channel_stats_from_mesh(mesh)
    stats["t_snap"] = t_snap
    per_run[run] = stats
    print(f"{run:>6d}  {len(stats['K_i']):>9d}  {t_snap:>8.2f}")

# ================================================================
#  SAVE
# ================================================================
DATA.mkdir(exist_ok=True)
np.savez_compressed(
    DATA / "channel_stats.npz",
    runs=np.array(sorted(per_run)),
    **{f"{k}_{r}": per_run[r][f"{k}_i"]
       for r in per_run for k in ("K", "w", "we", "lam")},
    **{f"tsnap_{r}": per_run[r]["t_snap"] for r in per_run},
)
print(f"\nwrote {DATA / 'channel_stats.npz'}")
