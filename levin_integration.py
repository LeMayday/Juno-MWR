# modules
import numpy as np
from numpy.linalg import norm
import pandas as pd

# local files
from global_vars import ONE_D_NDArray, TWO_D_NDArray, THREE_D_NDArray, CHS, NU_O, process_ch_inputs, MJ, RJ_polar_ratio
from mshell_map import mshell_argparser, make_Rlos
from bessel_functions import F, F_p, approxF
from banana_slug import banana_argparser, banana_plot
from PDS_helper import load_PJ_data, get_Juno_pos_RJ, get_boresight_dir
from time_series import time_series_argparser, time_series_plot, single_spin_plot
from bfield import alpha, alpha_eq, BField, DipoleField, MeshInterpolator

# default
import argparse


E0 = 5000; EPS = 2.25   # eqn 11
C = 1.09E7              # C (erg/s/Gauss) * c^2 (cm/s)^2 / k (erg/K) / (Hz/GHz)^2 * (cm/RJ)
E_2PIMC = 2.79E-3       # GHz / Gauss
nT_to_Gauss = 1E-5
                    # n1, n2,   A_L,    B_L
TABLE_1 = np.array([[1.0, 50,   6.0,   28.0],
                    [1.0, 46,   8.5,   14.5],
                    [1.0, 40,  22.0,   10.4],
                    [1.0, 40,  44.0,   25.5],
                    [1.0, 40,  45.0,   35.7],
                    [1.0, 40,  90.0,  130.0],
                    [1.0, 40, 125.0,  450.0],
                    [1.0, 40, 120.0, 1160.0],
                    [np.nan, np.nan, np.nan, np.nan]])


def table1_lookup(L_los: TWO_D_NDArray) -> THREE_D_NDArray:
    lookup = np.full_like(L_los, -1, dtype=int)     # populate out of bounds / nonfinite values with nan
    lookup[(L_los > 1.36) & (L_los <= 1.44)] = 0
    lookup[(L_los > 1.44) & (L_los <= 1.78)] = 1
    lookup[(L_los > 1.78) & (L_los <= 2.00)] = 2
    lookup[(L_los > 2.00) & (L_los <= 2.24)] = 3
    lookup[(L_los > 2.24) & (L_los <= 2.48)] = 4
    lookup[(L_los > 2.48) & (L_los <= 2.80)] = 5
    lookup[(L_los > 2.80) & (L_los <= 3.30)] = 6
    lookup[(L_los > 3.30) & (L_los <= 3.90)] = 7
    return TABLE_1[lookup]   # should be N x M x 4


def gamma(E: np.ndarray) -> np.ndarray:
    """
    E in MeV
    """
    return E / 0.511 + 1


def truncate_rlos(r_los: THREE_D_NDArray, s_range: ONE_D_NDArray) -> tuple[THREE_D_NDArray, TWO_D_NDArray]:
    """
    Replaces Jupiter intersections and anything after with the last valid coordinate so remaining integrals are 0.
    Note r_los represents a line of sight, so distance from S/C is strictly increasing along axis 1
    """
    jupiter_mask = r_los[..., 0]**2 + r_los[..., 1]**2 + (r_los[..., 2] / RJ_polar_ratio)**2 < 1
    jupiter_occlusion_mask = np.logical_and.accumulate(~jupiter_mask, axis=1)   # everything before jupiter intersection is valid
    # fill array with increasing indices until hit jupiter, then 0
    valid_los_indices = np.where(jupiter_occlusion_mask, np.arange(r_los.shape[1])[None, :], 0)
    # propagate last valid los index along rest of los
    last_valid_index = np.maximum.accumulate(valid_los_indices, axis=1)
    return np.take_along_axis(r_los, last_valid_index[..., None], axis=1), np.take_along_axis(s_range[None, :], last_valid_index, axis=1)


def N(alpha: TWO_D_NDArray, B_Gauss: TWO_D_NDArray, Beq_Gauss: TWO_D_NDArray, E_range: ONE_D_NDArray) -> THREE_D_NDArray:
    """
    Number density (assume cm^-3) per unit energy per unit pitch angle --- eqns 8-11

    alpha: local pitch angles (radians) (num samples, num LOS pts)

    B: local B magnitude (Gauss) (num samples, num LOS pts)

    Beq: mapped equatorial B magnitude (Gauss) (num samples, num LOS pts)

    E_range: range of energies over which to integrate (MeV)
    """
    a_eq = alpha_eq(alpha, Beq_Gauss, B_Gauss)      # num samples x num LOS pts
    L = (MJ / Beq_Gauss)**(1/3)                     # eqn 9 --- num samples x num LOS pts
    mp = table1_lookup(L)                           # model params
    n_ea = mp[..., 2] * np.sin(a_eq)**(mp[..., 0]) + mp[..., 3] * np.sin(a_eq)**(mp[..., 1])        # eqn 10 --- num samples x num LOS pts
    n_eE = E0 / ( E0 + ( E_range[None, None, :] / np.sqrt(Beq_Gauss)[:, :, None] )**(EPS + 0.75) )  # eqn 11 --- num samples x num LOS pts x num E pts
    return n_ea[:, :, None] * n_eE


def I(B_Gauss: THREE_D_NDArray, cos2chi: TWO_D_NDArray, alpha: TWO_D_NDArray, n_e: THREE_D_NDArray, E_range: ONE_D_NDArray, s_range: TWO_D_NDArray, CH: CHS) -> TWO_D_NDArray:
    """
    Return stokes I/C per unit RJ

    B_vec: local B magnitude (Gauss) (num samples, num LOS pts)

    cos2chi: cos(2*chi), where chi is depends on MWR pointing geometry (num samples, num LOS pts)

    alpha: local pitch angle (radians) (num samples, num LOS pts)

    n_e: electron density (cm^-3 rad^-1 MeV^-1)

    E_range: vector of energies over which to integrate (MeV)

    s_range: vector of distances over which to integrate (RJ)

    CH: channel enum
    """
    sin_alpha = np.sin(alpha)
    nu_c = 3/2 * gamma(E_range[None, None, :])**2 * E_2PIMC * B_Gauss[:, :, None] * sin_alpha[:, :, None]   # num samples x num LOS pts x num E pts

    # num samples x num LOS pts x num E pts
    stokes_I_C = B_Gauss[:, :, None] * sin_alpha[:, :, None] * approxF(NU_O[CH] / nu_c[...]) * n_e[...]    # missing C*2pi
    stokes_Q_C = B_Gauss[:, :, None] * sin_alpha[:, :, None] *     F_p(NU_O[CH] / nu_c[...]) * n_e[...]    # missing C*2pi

    # stokes_I_C_prime = 0.5 * (stokes_I_C + stokes_Q_C * cos2chi[:, :, None])      # polarized receiver
    stokes_I_C_prime = stokes_I_C

    stokes_I_C_prime = np.trapezoid(stokes_I_C_prime, E_range, axis=-1)     # integrate over E
    stokes_I_C_prime = np.trapezoid(stokes_I_C_prime, s_range, axis=-1)     # integrate over LOS --- output should be num samples
    return stokes_I_C_prime


def T(I_C: TWO_D_NDArray, CH: CHS) -> TWO_D_NDArray:
    """
    Takes Stokes parameter as (num channels, num samples)
    """
    return C * I_C / NU_O[CH]**2


def los_integrate(r_los: THREE_D_NDArray, r_b: TWO_D_NDArray, BF: BField, E_range: ONE_D_NDArray, s_range: ONE_D_NDArray, CH: CHS) -> ONE_D_NDArray:
    r_los, s_range_2D = truncate_rlos(r_los, s_range)
    B_los = BF.B(r_los) * nT_to_Gauss
    B_los_norm = norm(B_los, axis=-1)
    Beq_los_norm = BF.Beq(r_los) * nT_to_Gauss
    Bin_los_norm = BF.Bin(r_los) * nT_to_Gauss
    Bis_los_norm = BF.Bis(r_los) * nT_to_Gauss

    alpha_los = alpha(r_b, B_los)
    sin_alpha = np.sin(alpha_los)

    B_mirror = B_los_norm / sin_alpha**2
    loss_cone_mask = B_mirror > np.minimum(Bin_los_norm, Bis_los_norm)

    n_e = N(alpha=alpha_los, B_Gauss=B_los_norm, Beq_Gauss=Beq_los_norm, E_range=E_range)
    n_e[loss_cone_mask, :] = np.nan     # num samples x num LOS pts x num E pts
    n_e[~np.isfinite(n_e)] = 0          # reset nan values to 0 for integration

    # Bx = np.einsum('ijk, ik -> ij', B_vec, x_vec)
    # By = np.einsum('ijk, ik -> ij', B_vec, y_vec)
    # cos2chi = (Bx**2 - By**2) / (Bx**2 + By**2)     # comes from tan(chi) = By / Bx

    I_C = I(B_Gauss=B_los_norm, cos2chi=np.ones_like(B_los_norm), alpha=alpha_los, n_e=n_e, E_range=E_range, s_range=s_range_2D, CH=CH)
    return T(I_C, CH=CH)


def imitate_IRDR(GRDR_data_pj: pd.DataFrame, BF: BField, E_range: ONE_D_NDArray, Ns: int) -> pd.DataFrame:
    smin=0.2; smax=7
    s_range = np.linspace(smin, smax, Ns + 1)
    Jn_SIII = get_Juno_pos_RJ(GRDR_data_pj)

    boresight_SIII_ch1 = get_boresight_dir(GRDR_data_pj=GRDR_data_pj, CH=CHS.CH1)
    boresight_SIII_ch2 = get_boresight_dir(GRDR_data_pj=GRDR_data_pj, CH=CHS.CH2)
    r_los1 = make_Rlos(Jn_SIII, boresight_SIII_ch1, smin=smin, smax=smax, Ns=Ns)
    r_los2 = make_Rlos(Jn_SIII, boresight_SIII_ch2, smin=smin, smax=smax, Ns=Ns)

    Ta_data = np.zeros((Jn_SIII.shape[0], len(CHS)))  # initialize array of brightness temps per channel
    for CH in CHS:
        if CH == CHS.CH1:
            r_los, r_b = r_los1, boresight_SIII_ch1
        else:
            r_los, r_b = r_los2, boresight_SIII_ch2
        Ta_data[:, CH] = los_integrate(r_los=r_los, r_b=r_b, BF=BF, E_range=E_range, s_range=s_range, CH=CH)

    IRDR_data_pj = pd.DataFrame(Ta_data, columns=[CH.name for CH in CHS], index=GRDR_data_pj.index)
    IRDR_data_pj.insert(0, 'Time_UTC', GRDR_data_pj['Time_UTC'].copy())
    IRDR_data_pj.insert(0, 'Time_ET', GRDR_data_pj['Time_ET'].copy())
    return IRDR_data_pj


def recreate_VLA(BF: BField, E_range: ONE_D_NDArray, Ny: int, Nz: int, Ns: int):
    smin = 0.2; smax = 9
    s_range = np.linspace(smin, smax, Ns + 1)
    y = np.linspace(-5, 5, Ny + 1)
    z = np.linspace(-5, 5, Nz + 1)
    Y, Z = np.meshgrid(y, z, indexing='xy')
    cam_pos = np.stack((np.full_like(Y, 4.5), Y, Z), axis=-1)       # points along y-z plane at x = 4.5
    cam_pos = cam_pos.reshape(-1, cam_pos.shape[-1])
    cam_dir = np.zeros_like(cam_pos)
    cam_dir[:, 0] = -1                                              # looking in -x direction
    r_los = make_Rlos(r_sc=cam_pos, r_b=cam_dir, smin=smin, smax=smax, Ns=Ns)
    Ta_VLA = los_integrate(r_los=r_los, r_b=cam_dir, BF=BF, E_range=E_range, s_range=s_range, CH=CHS.VLA1)

    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=[8,6])
    ax = fig.add_subplot(111)
    im = ax.imshow(Ta_VLA.reshape(Ny + 1, Nz + 1), cmap='inferno', aspect='auto', origin='lower', extent=[-5, 5, -5, 5])
    ax.set_xlim([-4, 4])
    ax.set_ylim([-3, 3])
    ax.set_aspect('equal', adjustable='box')
    # fig.colorbar(im, ax=ax)
    ax.set_xlabel("y")
    ax.set_ylabel("z")
    ax.set_axis_off()
    fig.tight_layout()
    plt.show()
    fig.savefig(f"Levin_integration_VLA.png", dpi=300)


def test():
    # Notes: loss cone is correct
    BF = DipoleField(config="NoTilt", m_dipole=MJ*1e5)
    th_deg = np.linspace(-90, 90, 500)
    th = np.deg2rad(th_deg)
    L = [1.5, 2.5, 3.5]
    smin = 0; smax = 0.01
    s_range = np.linspace(smin, smax, 2)
    E = 75

    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=[8, 6])
    ax1 = fig.add_subplot(111)
    for l in L:
        r = l * np.cos(th)**2
        y = r * np.cos(th)
        z = r * np.sin(th)
        cam_pos = np.stack((np.zeros_like(y), y, z), axis=-1).reshape(-1, 3)
        cam_dir = np.zeros_like(cam_pos)
        cam_dir[:, 0] = -1
        r_los = make_Rlos(r_sc=cam_pos, r_b=cam_dir, smin=smin, smax=smax, Ns=1)
        Ta_VLA = los_integrate(r_los=r_los, r_b=cam_dir, BF=BF, E_range=np.linspace(E, E + 0.01, 2), s_range=s_range, CH=CHS.VLA1)
        ax1.plot(th_deg, Ta_VLA, label=rf"$T_b \ (L = {round(l, 1)})$")

    mp = table1_lookup(2.5)
    r = 2.5 * np.cos(th)**2
    y = r * np.cos(th)
    z = r * np.sin(th)
    cam_pos = np.stack((np.zeros_like(y), y, z), axis=-1).reshape(-1, 3)

    n_ea = mp[..., 2] * np.sin(th+np.pi/2)**(mp[..., 0]) + mp[..., 3] * np.sin(th+np.pi/2)**(mp[..., 1])
    ax1.plot(th_deg, 1/3*n_ea, '--k', label=r"$n_e(\alpha_{eq}) \ (L=2.5)$")

    lat_to_aeq = lambda lat: lat + 90
    aeq_to_lat = lambda aeq: aeq - 90
    sec_ax = ax1.secondary_xaxis('top', functions=(lat_to_aeq, aeq_to_lat))
    aeq_ticks = np.arange(0, 195, 30)
    sec_ax.set_xticks(ticks=aeq_ticks, labels=[f"{n}°" for n in aeq_ticks])
    sec_ax.set_xlabel('Equatorial Pitch Angle', fontsize=16)
    ax1.set_xticks(ticks=aeq_ticks-90, labels=[f"{n-90}°" for n in aeq_ticks])
    ax1.tick_params(axis="both", which="major", labelsize=16)
    sec_ax.tick_params(axis="both", which="major", labelsize=16)

    ax1.get_yaxis().set_visible(False)
    ax1.legend(fontsize=16)
    ax1.set_xlabel("Dipole Latitude", fontsize=16)
    fig.tight_layout()
    plt.show()
    fig.savefig("Levin_model_example.png", dpi=300)


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="analysis", required=True)
    subparsers.add_parser("VLA", help="Make VLA-like plot for debugging")
    time_parser = subparsers.add_parser("time", help="Make time series plot")
    time_series_argparser(time_parser)
    banana_parser = subparsers.add_parser("banana", help="Make banana plot")
    banana_argparser(banana_parser)
    mshell_parser = subparsers.add_parser("mshell", help="Make M-shell plot")
    mshell_argparser(mshell_parser)
    parser.add_argument('-f', "--mesh-file", required=False, type=str, default=None, help="Optional: npz file containing mesh information. If not provided, defaults to dipole field")
    args = parser.parse_args()

    if args.analysis != "VLA":
        chs = process_ch_inputs(args.ch)
    if args.mesh_file is None:
        BF = DipoleField(config="Jupiter")
    else:
        BF = MeshInterpolator(args.mesh_file)
    E_range = np.geomspace(1, 100, 101)

    if args.analysis == "VLA":
        recreate_VLA(BF=BF, E_range=E_range, Ny=100, Nz=100, Ns=50)
    elif args.analysis == "time":
        _, GRDR_data_pj = load_PJ_data(args.PJ, args.dt, chs)
        try:
            IRDR_data_pj = pd.read_csv(f"IRDR_data_PJ{args.PJ}_dt{args.dt}_Ns{50}_Mesh{args.mesh_file != None}.csv")
        except FileNotFoundError:
            print("Could not find IRDR_data file. Creating one from scratch...")
            IRDR_data_pj = imitate_IRDR(GRDR_data_pj=GRDR_data_pj, BF=BF, E_range=E_range, Ns=50)
            IRDR_data_pj.to_csv(f"IRDR_data_PJ{args.PJ}_dt{args.dt}_Ns{50}_Mesh{args.mesh_file != None}.csv", index=False)
        IRDR_data_pj.infer_objects(copy=False)
        time_series_plot(IRDR_data_pj, args.PJ)
        if args.spin is not None:
            for CH in chs: single_spin_plot(IRDR_data_pj, GRDR_data_pj, CH, args.spin, args.PJ, f"PJ{args.PJ}_{CH.name}_spin{args.spin}_levin_Mesh{args.mesh_file != None}")
    elif args.analysis == "banana":
        _, GRDR_data_pj = load_PJ_data(args.PJ, args.dt, chs)
        IRDR_data_pj = imitate_IRDR(GRDR_data_pj=GRDR_data_pj, BF=BF, E_range=E_range, Ns=50)
        banana_plot(IRDR_data_pj, GRDR_data_pj, args.dspr, f"Levin_PJs{args.PJ}_CHs{args.ch}_dt{args.dt}", args.type)

    elif args.analysis == "mshell":
        pass


if __name__ == "__main__":
    main()
