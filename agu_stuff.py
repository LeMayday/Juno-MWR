# modules
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from JupiterMag.CoordConv import MagtoSIII
import JupiterMag as jm

# local files
from PDS_helper import load_PJ_data
from time_series import *
from global_vars import process_ch_inputs
from levin_integration import imitate_IRDR
from bfield import JupiterMagField, DipoleField, MeshInterpolator
from jmag_helper import init_jm_config

# default
import argparse
import sys


def plot_straight_polar(ax, x1, y1, x2, y2, ls, c='black'):
    r1 = np.hypot(x1, y1)
    r2 = np.hypot(x2, y2)
    th1 = np.arctan2(y1, x1)
    th2 = np.arctan2(y2, x2)
    ax.annotate(
        "",
        xy=(th2, r2),        # Arrow tip (end point)
        xytext=(th1, r1),    # Arrow tail (start point)
        arrowprops=dict(arrowstyle="->", color=c, lw=3, linestyle=ls)
    )


def viewing_geometry():
    fig, ax = plt.subplots(1, 1, figsize=[8, 6], subplot_kw={'projection': 'polar'})
    th = np.linspace(0, 2*np.pi, 200)
    r1 = np.ones_like(th)
    ax.plot(th, r1, '-k', linewidth=1)
    ax.fill_between(th, r1, color='#CDA786')
    ax.set_theta_direction(-1)
    ax.set_theta_zero_location('S')
    pj_pos = {23: [1.082, 198.2, 'o', '-', 296, 117],
              25: [1.103, 153.4, 's', '--', 229, 50]}
    for key, val in pj_pos.items():
        r = val[0]
        phi = np.deg2rad(val[1])
        x1 = r*np.cos(phi)
        y1 = r*np.sin(phi)
        ax.plot(phi, r, marker=val[2], color='black', label=f"PJ {key}")
        colors = ['blue', 'red']
        for i, v in enumerate(val[-2:]):
            phi_b = np.deg2rad(v)
            x2 = x1 + 0.4*np.cos(phi_b)
            y2 = y1 + 0.4*np.sin(phi_b)
            plot_straight_polar(ax, x1, y1, x2, y2, val[3])

    init_jm_config()
    # th = np.linspace(5*np.pi/6, 7*np.pi/6, 10)
    th = np.linspace(0, 2*np.pi, 100)
    r = np.linspace(1, 4, 10)
    X = r[None, :] * np.cos(th)[:, None]
    Y = r[None, :] * np.sin(th)[:, None]
    # x = np.linspace(-4, 4, 50)
    # y = np.linspace(-4, 4, 50)
    # X, Y = np.meshgrid(x, y, indexing='xy')
    # BF = DipoleField(config='Jupiter')
    # BF = MeshInterpolator(mesh_file="B-mesh_Mmax-10.0_N-360.npz")
    BF = JupiterMagField()
    pos = np.stack((X, Y, np.zeros_like(X)), axis=-1)
    mshell = BF.M(pos)
    R = np.hypot(X, Y)
    TH = np.atan2(Y, X)
    c = ax.contour(TH, R, mshell)
    ax.clabel(c, c.levels, fontsize=10)
    
    ax.set_rticks([1, 1.5, 2])
    # ax.set_thetamin(90)
    # ax.set_thetamax(270)
    ax.set_rmax(4)
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.legend(fontsize=14)
    fig.tight_layout()
    fig.savefig(f"MWR_agu_viewing_geometry.png", dpi=300)


def make_spin_jmag_file():
    if len(sys.argv) < 5:
        print("Pass at least four arguments (pj, dt, ch, spin)")
    pj = int(sys.argv[1])
    dt = float(sys.argv[2])
    chs = process_ch_inputs(sys.argv[3])
    spin = int(sys.argv[4])

    _, GRDR_data_pj = load_PJ_data(pj, dt, chs)
    time_start, time_end = single_spin_start_end(pj, dt, spin)

    E_range = np.geomspace(1, 100, 101)
    time_mask = (GRDR_data_pj['Time_UTC'] >= time_start) & (GRDR_data_pj['Time_UTC'] <= time_end)
    GRDR_data_spin = GRDR_data_pj[time_mask]
    IRDR_data_pj_jmag = imitate_IRDR(GRDR_data_pj=GRDR_data_spin, BF=JupiterMagField(), E_range=E_range, Ns=50)
    IRDR_data_pj_jmag.to_csv(f"IRDR_data_PJ{pj}_onespin{spin}.csv", index=False)


def main():
    if len(sys.argv) < 5:
        print("Pass at least four arguments (pj, dt, ch, spin)")
    pj = int(sys.argv[1])
    dt = float(sys.argv[2])
    chs = process_ch_inputs(sys.argv[3])
    spin = int(sys.argv[4])
    dipole_fpath = sys.argv[5]
    mesh_fpath = sys.argv[6]
    jmag_fpath = sys.argv[7]


    IRDR_data_pj_real, GRDR_data_pj = load_PJ_data(pj, dt, chs)
    IRDR_data_pj_dipole = pd.read_csv(dipole_fpath)
    IRDR_data_pj_dipole['Time_UTC'] = pd.to_datetime(IRDR_data_pj_dipole['Time_UTC'], format="%Y-%m-%d %H:%M:%S.%f")
    IRDR_data_pj_mesh = pd.read_csv(mesh_fpath)
    IRDR_data_pj_mesh['Time_UTC'] = pd.to_datetime(IRDR_data_pj_mesh['Time_UTC'], format="%Y-%m-%d %H:%M:%S.%f")

    IRDR_data_pj_jmag = pd.read_csv(jmag_fpath)
    IRDR_data_pj_jmag['Time_UTC'] = pd.to_datetime(IRDR_data_pj_jmag['Time_UTC'], format="%Y-%m-%d %H:%M:%S.%f")

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111)

    time_start, time_end = single_spin_start_end(pj, dt, spin)
    time = get_single_spin_time(IRDR_data_pj_real, time_start, time_end)

    for CH in chs:
        bkgd_lon = get_single_spin_lon(GRDR_data_pj, CH, time_start, time_end)
        time_series_real = get_single_spin_data(IRDR_data_pj_real, CH, time_start, time_end)
        time_series_dipole = get_single_spin_data(IRDR_data_pj_dipole, CH, time_start, time_end)
        time_series_dipole *= np.nanmax(time_series_real) / np.nanmax(time_series_dipole)
        time_series_mesh = get_single_spin_data(IRDR_data_pj_mesh, CH, time_start, time_end)
        time_series_mesh *= np.nanmax(time_series_real) / np.nanmax(time_series_mesh)

        time_series_jmag = get_single_spin_data(IRDR_data_pj_jmag, CH, time_start, time_end)
        time_series_jmag *= np.nanmax(time_series_real) / np.nanmax(time_series_jmag)

        ax.plot(time, time_series_real, color='black', linewidth=2, label="MWR")
        ax.plot(time, time_series_dipole, color='blue', linestyle='dashed', linewidth=2, label="Levin + Dipole")
        # ax.plot(time, time_series_mesh, color='red', linestyle='dotted', label="Levin + JRM33")

        ax.plot(time, time_series_jmag, color='red', linestyle='dotted', linewidth=2, label="Levin + JRM33")

        ax.set_xlabel("Time (s)", fontsize=14)
        ax.set_ylabel(f"{CH.name} Brightness Temp (K)", fontsize=14)
        ax.set_xlim([0, np.max(time)])
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        N = 20
        ticks = time[::N]
        longs = [f"${round(lons)}^\\circ$" for lons in bkgd_lon[::N]]
        ax2.set_xticks(ticks, labels=longs, rotation=60)
        ax2.set_xlabel("Boresight Direction (SIII W Longitude)", fontsize=14)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=14, loc='lower right')
        ax.tick_params(axis="both", which="major", labelsize=16)
        ax2.tick_params(axis="both", which="major", labelsize=16)
        fig.tight_layout()
        plt.show()
        fig.savefig(f"MWR_onerot_compare_PJ{pj}_dt{dt}_{CH.name}.png", dpi=300)


if __name__ == "__main__":
    # viewing_geometry()
    # make_spin_jmag_file()
    main()
    # 170 for pj 1, 208 for pjs 23, 25
