# modules
import numpy as np
from pandas import DataFrame
import matplotlib.pyplot as plt
import matplotlib.colors as colors

# local files
from global_vars import CHS
from mshell_map import parse_PJs, COLS_GRDR, mask_jupiter, make_Rlos
from PDS_helper import load_PJ_data, get_Juno_pos_RJ, get_boresight_dir, PDSError
from bfield import UGLI
from agu_stuff import plot_straight_polar

# default
import argparse


def compute_hits(GRDR_data: DataFrame, GRID: UGLI, CH: CHS) -> np.ndarray:
    mask = ~mask_jupiter(GRDR_data[f"PC_lon_JsB{CH+1}"].to_numpy())   # mask where not looking at jupiter
    Jn_SIII = get_Juno_pos_RJ(GRDR_data)
    boresight_SIII = get_boresight_dir(GRDR_data_pj=GRDR_data, CH=CH)
    Jn_SIII = Jn_SIII[mask, :]                      # mask positions
    boresight_SIII = boresight_SIII[mask, :]        # mask boresights
    r_los = make_Rlos(r_sc=Jn_SIII, r_b=boresight_SIII, smin=0.2, smax=7, Ns=100)
    return GRID(r_los).reshape(-1, 3)


def plot_counts(X: np.ndarray, Y: np.ndarray, zidx: int, counts: np.ndarray, pjs: str):
    counts[counts == 0] = np.nan
    fig, ax = plt.subplots(1, 1, figsize=[8, 8], subplot_kw={'projection': 'polar'})
    ax.set_theta_direction(-1)
    ax.set_theta_zero_location('S')

    TH = np.atan2(Y[..., zidx], X[..., zidx]) % (2*np.pi)
    TH = 2*np.pi - TH
    R = np.hypot(X[..., zidx], Y[..., zidx])
    c = ax.pcolormesh(TH, R, counts[..., zidx], cmap='inferno', edgecolors='face', norm=colors.PowerNorm(gamma=0.4))
    # fig.colorbar(c, ax=ax)

    th = np.linspace(0, 2*np.pi, 200)
    r1 = np.ones_like(th)
    ax.plot(th, r1, '-k', linewidth=1)
    ax.fill_between(th, r1, color='#CDA786')

    # pj_pos = {23: [1.082, 198.2, 'P', '-', 'black', 296, 117],
    #           25: [1.103, 153.4, '^', '--', 'black', 229, 50]}
    # for key, val in pj_pos.items():
    #     r = val[0]
    #     phi = np.deg2rad(val[1])
    #     x1 = r*np.cos(phi)
    #     y1 = r*np.sin(phi)
    #     ax.plot(phi, r, marker=val[2], markersize=15, color=val[4], label=f"PJ {key}")
    #     for v in val[-2:]:
    #         phi_b = np.deg2rad(v)
    #         x2 = x1 + 1*np.cos(phi_b)
    #         y2 = y1 + 1*np.sin(phi_b)
    #         plot_straight_polar(ax, x1, y1, x2, y2, val[3], val[4])

    ax.set_rmax(5)
    ax.set_yticks([2, 3, 4, 5])
    ax.set_yticklabels([])
    # ax.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315], labels=[rf"${n}^\circ$" for n in [0, 315, 270, 225, 180, 135, 90, 45]])
    ax.tick_params(axis="both", which="major", labelsize=18)
    # ax.set_thetamin(60)
    # ax.set_thetamax(300)
    # ax.legend(fontsize=18)
    fig.tight_layout()
    plt.show()
    fig.savefig(f"MWR_coverage_PJs{pjs}.png", dpi=300)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", required=True, type=float, help="Delta time around each perijove in minutes")
    parser.add_argument("--PJs", required=True, type=str, help="Perijove range (e.g. 1,2,5,6 or 1-7 or 1,3-6)")
    args = parser.parse_args()

    # input validation
    pjs = parse_PJs(args.PJs)
    for pj in pjs: assert pj in range(1, 78), "Valid perijoves numbers are 1-77"

    N = 100
    x = np.linspace(-10, 10, N + 1)
    y = np.linspace(-10, 10, N + 1)
    z = np.linspace(-6, 6, 6*N//10 + 1)
    X, Y, Z = np.meshgrid(x, y, z, indexing='xy')
    GRID = UGLI(points=(x, y, z), values=np.stack((X, Y, Z), axis=-1))

    counts = np.zeros((len(CHS.MWR_DIR_CHS()), N, N, 6*N//10))
    skipped_PJs = []
    for pj in pjs:
        print(f"Loading PJ {pj}")
        try:
            _, GRDR_data_pj = load_PJ_data(pj, args.dt, CHS.MWR_DIR_CHS(), keep_cols_GRDR=COLS_GRDR)
        except PDSError:
            print(f"Skipping PJ: {pj}")
            skipped_PJs.append(pj)
            continue
        for CH in CHS.MWR_DIR_CHS():
            hits = compute_hits(GRDR_data=GRDR_data_pj, GRID=GRID, CH=CH)
            grid, _ = np.histogramdd(hits, bins=(x, y, z))
            counts[CH, ...] += grid
    print(f"Data compilation finished. Skipped PJs: {skipped_PJs}")
    plot_counts(X, Y, 6*N//20, counts[CHS.CH1], args.PJs)


if __name__ == "__main__":
    main()
