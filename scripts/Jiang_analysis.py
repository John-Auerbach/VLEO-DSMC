#!/usr/bin/env python3
"""Jiang flat-plate C_D troubleshooting plot.

Plots the free-molecular-flow (FMF) analytical drag coefficient of a flat plate
at alpha = 90 deg (Jiang et al. 2023, Aerospace Sci. Tech. 132, 108077, Eq. 3)
vs altitude, and overlays the time-averaged DSMC C_D from a flat_plate_cd.dat
run so the two can be compared directly.

Usage:
    python3 scripts/Jiang_analysis.py [path/to/flat_plate_cd.dat]

The DSMC run altitude is read from data/Jiang_atm.sparta (written by
tools/load_Jiang_atm.py). The FMF curve uses the same atmosphere table the sim
was built from, data/Jiang_atm.dat.
"""
import os
import re
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from scipy.special import erf

# constants / gas-surface parameters (match in.Jiang_Roar)
R_UNIV = 8.314462618                                   # J/mol/K
MW = {'N2': 28.0134e-3, 'O2': 31.9988e-3, 'O': 15.9994e-3}  # kg/mol
T_WALL = 300.0     # fixed wall temperature [K]
SIGMA = 1.0        # accommodation coefficient (fully diffuse)

script_dir = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(script_dir)
data_file = os.path.join(root, 'data', 'Jiang_atm.dat')
out_png = os.path.join(root, 'outputs', 'Jiang_analysis.png')


def fmf_flat_plate_cd(v, T_atm, chi, sigma=SIGMA, T_w=T_WALL):
    """FMF drag coefficient of a flat plate at alpha = 90 deg (Jiang Eq. 3).

    v     : free-stream velocity [m/s]
    T_atm : free-stream temperature [K]
    chi   : dict of number fractions {'N2':.., 'O2':.., 'O':..}
    """
    # number-weighted specific gas constant of the mixture
    Mmean = chi['N2'] * MW['N2'] + chi['O2'] * MW['O2'] + chi['O'] * MW['O']  # kg/mol
    R_sp = R_UNIV / Mmean
    S = v / np.sqrt(2.0 * R_sp * T_atm)     # molecular speed ratio
    S_r = v / np.sqrt(2.0 * R_sp * T_w)     # speed ratio at wall temperature
    # alpha = 90 deg  ->  sin(a)=1, cos(2a)=-1
    Cd = (1.0 / S**2) * (
        (S / np.sqrt(np.pi)) * (4.0 - 2.0 * sigma) * np.exp(-S**2)
        + (1.0 + 2.0 * S**2 + (1.0 - sigma) * (1.0 + 2.0 * S**2)) * erf(S)
        + sigma * np.sqrt(np.pi) * (S**2 / S_r)
    )
    return Cd


def fmf_at(altitude, table):
    """FMF C_D interpolated to a single altitude from the Jiang table."""
    a = table[:, 0]
    v = np.interp(altitude, a, table[:, 1])
    T = np.interp(altitude, a, table[:, 3])
    chi = {'N2': np.interp(altitude, a, table[:, 4]),
           'O2': np.interp(altitude, a, table[:, 5]),
           'O':  np.interp(altitude, a, table[:, 6])}
    return float(fmf_flat_plate_cd(v, T, chi))


def dsmc_cd_from_file(path):
    """Final (converged) running-average C_D from a flat_plate_cd.dat file."""
    arr = np.loadtxt(path)         # cols: TimeStep, c_drag, v_Cd
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return float(arr[-1, 2])


# --- FMF analytical curve over the Jiang table (smoothly interpolated) ---
d = np.loadtxt(data_file)  # cols: alt, v, nrho, T, chi_N2, chi_O2, chi_O
alt = d[:, 0]
alt_fine = np.linspace(alt.min(), alt.max(), 300)
cd_fmf_fine = np.array([fmf_at(a, d) for a in alt_fine])

# --- collect DSMC points ---
dsmc = []   # list of (altitude_km, C_D)
sweep_dirs = sorted(glob.glob(os.path.join(root, 'dumps', 'jiang', 'alt_*km')))
for dpath in sweep_dirs:
    cd_path = os.path.join(dpath, 'flat_plate_cd.dat')
    if not os.path.exists(cd_path):
        continue
    m = re.search(r'alt_(\d+)km', dpath)
    if not m:
        continue
    dsmc.append((float(m.group(1)), dsmc_cd_from_file(cd_path)))

if not dsmc:
    # single-run fallback
    cd_path = (sys.argv[1] if len(sys.argv) > 1
               else os.path.join(root, 'dumps', 'flat_plate_cd.dat'))
    alt_run = None
    atm_files = sorted(glob.glob(os.path.join(root, 'data', 'Jiang_atm_*.sparta')),
                       key=os.path.getmtime)
    if atm_files:
        m = re.search(r"for\s+([\d.]+)\s*km", open(atm_files[-1]).read())
        if m:
            alt_run = float(m.group(1))
    if os.path.exists(cd_path) and alt_run is not None:
        dsmc.append((alt_run, dsmc_cd_from_file(cd_path)))

dsmc.sort()

# --- console report ---
print(f"{'Alt[km]':>8} {'DSMC':>8} {'FMF':>8} {'diff':>8}")
for a, cd in dsmc:
    f = fmf_at(a, d)
    print(f"{a:8.0f} {cd:8.4f} {f:8.4f} {100 * (cd - f) / f:+7.1f}%")
if not dsmc:
    print("(no DSMC data found)")

# --- plot (mirrors Jiang Fig. 2a styling) ---
os.makedirs(os.path.dirname(out_png), exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(alt_fine, cd_fmf_fine, 'k-', lw=1.8, label='FMF')
if dsmc:
    da = [a for a, _ in dsmc]
    dc = [c for _, c in dsmc]
    ax.plot(da, dc, 'o', mfc='none', mec='r', mew=1.6, ms=9, label='DSMC')
ax.set_xlabel('Altitude [km]')
ax.set_ylabel(r'$C_D$ [-]')
ax.grid(True, ls=':', alpha=0.6)
ax.legend()
fig.tight_layout()
fig.savefig(out_png, dpi=150)
print(f"Saved {out_png}")
