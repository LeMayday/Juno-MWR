# modules
import numpy as np
from scipy.ndimage import map_coordinates
from JupiterMag.CoordConv import SIIItoMag
import JupiterMag as jm

# local files
from coordinates import lat_lonE
from global_vars import RJ, RJ_polar_ratio, MJ
from jmag_helper import B as Bjmag, batch_equator, IDX, init_jm_config

# default
from abc import ABC, abstractmethod
from typing import Literal


class UniformGridLinearInterpolator:
    # see https://docs.scipy.org/doc/scipy-1.14.1/tutorial/interpolate/ND_regular_grid.html
    def __init__(self, points, values):
        self.limits = np.array([[min(x), max(x)] for x in points])
        self.values = np.asarray(values, dtype=float)   # note this could be (..., 3) for a vector-valued function

    def __call__(self, xi):
        """
        xi here is an array-like (an array or a list) of points.

        Each "point" is an ndim-dimensional array_like, representing
        the coordinates of a point in ndim-dimensional space.
        """
        # transpose the xi array into the map_coordinates convention
        # which takes coordinates of a point along columns of a 2D array.
        xi = np.moveaxis(np.asarray(xi), -1, 0)

        if len(self.values.shape) == len(self.limits):  # if scalar function, add dummy axis
            self.values = np.expand_dims(self.values, -1)
        ns = self.values.shape[:-1]                     # dimensions of function domain
        n_values = self.values.shape[-1]                # dimensions of function value (1 if scalar, >1 if vector)
        out = np.zeros((*xi.shape[1:], n_values))       # output will be xi.shape[1:] for each value of the function
        for i in range(n_values):                       # loop through function scalar/vector components (for each dim...)
            # convert from data coordinates to pixel coordinates
            coords = [(n-1)*(val - lo) / (hi - lo) for val, n, (lo, hi) in zip(xi, ns, self.limits)]
            # interpolate
            out[..., i] = map_coordinates(self.values[..., i], coords, order=1, mode='constant', cval=np.nan)
        if out.shape[-1] == 1:   # scalar function
            return out[..., 0]
        return out

UGLI = UniformGridLinearInterpolator  # type alias


class BField(ABC):
    @abstractmethod
    def B(self, R: np.ndarray) -> np.ndarray:
        """
        R: vector of positions, with (x,y,z) along last axis

        Returns: vector of B components, similar shape as R, with (Bx,By,Bz) along last axis
        """
        pass
    @abstractmethod
    def Beq(self, R: np.ndarray) -> np.ndarray:
        """
        R: vector of positions, with (x,y,z) along last axis

        Returns: vector of B magnitudes, same shape as R
        """
        pass
    @abstractmethod
    def Bin(self, R: np.ndarray) -> np.ndarray:
        """
        R: vector of positions, with (x,y,z) along last axis

        Returns: vector of mapped B magnitudes at north ionosphere footprint, same shape as R
        """
        pass
    @abstractmethod
    def Bis(self, R: np.ndarray) -> np.ndarray:
        """
        R: vector of positions, with (x,y,z) along last axis

        Returns: vector of mapped B magnitudes at south ionosphere footprint, same shape as R
        """
        pass
    @abstractmethod
    def M(self, R: np.ndarray) -> np.ndarray:
        """
        R: vector of positions, with (x,y,z) along last axis

        Returns: vector of M-shell values, same shape as R
        """
        pass
    @abstractmethod
    def lonxy(self, R: np.ndarray) -> np.ndarray:
        """
        R: vector of positions, with (x,y,z) along last axis

        Returns: vector of magnetic longitudes as (x,y) coordinates in dipole frame, similar shape as R, with (x,y) along last axis
        """
        pass

class MeshInterpolator(BField):
    def __init__(self, mesh_file: str):
        # construct RegularGridInterpolators for each mesh value
        mesh_data = np.load(mesh_file)
        x_vec = mesh_data["x_vec"]
        y_vec = mesh_data["y_vec"]
        z_vec = mesh_data["z_vec"]
        points = (x_vec, y_vec, z_vec)
        self.__B     = UGLI(points=points, values=mesh_data["B_mesh"])
        self.__Beq   = UGLI(points=points, values=mesh_data["B_mesh_eq"])
        self.__M     = UGLI(points=points, values=mesh_data["Mshell"])
        self.__Bin   = UGLI(points=points, values=mesh_data["B_mesh_in"])
        self.__Bis   = UGLI(points=points, values=mesh_data["B_mesh_is"])
        self.__lonxy = UGLI(points=points, values=mesh_data["dipole_xy"])

    def B(self, R): return self.__B(R)

    def Beq(self, R): return self.__Beq(R)

    def Bin(self, R): return self.__Bin(R)

    def Bis(self, R): return self.__Bis(R)

    def M(self, R): return self.__M(R)

    def lonxy(self, xi):
        interp_lonxy = self.__lonxy(xi)     # interpolate xy since these are continuous
        _, interp_lon = lat_lonE(interp_lonxy[..., 0], interp_lonxy[..., 1], 0)
        return interp_lon


class JupiterMagField(BField):
    def __init__(self):
        init_jm_config()
        self.R = None

    def __jupiter_mask(self, R: np.ndarray) -> np.ndarray:
        return R[..., 0]**2 + R[..., 1]**2 + (R[..., 2] / RJ_polar_ratio)**2 < 0.75

    def __ionosphere_mask(self, R: np.ndarray) -> np.ndarray:
        h = 500/RJ
        return (R[..., 0] / (1 + h))**2 + (R[..., 1] / (1 + h))**2 + (R[..., 2] / (RJ_polar_ratio + h))**2 <= 1

    def B(self, R):
        B_out = Bjmag(R[..., 0], R[..., 1], R[..., 2])
        B_out[self.__jupiter_mask(R), :] = np.nan
        return B_out

    def __compute_once(self, R: np.ndarray):
        R_flat = np.ascontiguousarray(R.reshape(-1, 3), dtype=np.float32)
        T = jm.TraceField(R_flat[:, 0], R_flat[:, 1], R_flat[:, 2], Verbose=False, IntModel='jrm33', ExtModel='Con2020',
                          InitStep=0.01, MinStep=0.001, MaxStep=0.1, ErrMax=1e-7, MaxLen=20000, TraceDir='both', ionosphereShape="ellipsoid")
        B_trace = np.sqrt(T.Bx**2 + T.By**2 + T.Bz**2)
        idx_min = np.nanargmin(B_trace, axis=1, keepdims=True)
        self.B_eq_out = np.take_along_axis(B_trace, idx_min, axis=1).reshape(R.shape[:-1])        
        xeq3 = np.take_along_axis(T.x, idx_min, axis=1).reshape(R.shape[:-1])
        yeq3 = np.take_along_axis(T.y, idx_min, axis=1).reshape(R.shape[:-1])
        zeq3 = np.take_along_axis(T.z, idx_min, axis=1).reshape(R.shape[:-1])
        self.Mshell = np.sqrt(xeq3**2 + yeq3**2 + zeq3**2)
        xm, ym, _ = SIIItoMag(xeq3, yeq3, zeq3, xt=10.25, xp=163.62)
        self.dipole_xy = np.stack((xm, ym), axis=-1)
        self.B_in_out = np.full(T.x.shape[0], np.nan)
        self.B_is_out = np.full(T.x.shape[0], np.nan)
        for i in range(T.x.shape[0]):
            x_clean = T.x[i, ~np.isnan(T.x[i])]
            y_clean = T.y[i, ~np.isnan(T.y[i])]
            z_clean = T.z[i, ~np.isnan(T.z[i])]
            i_mask = self.__ionosphere_mask(np.stack((x_clean, y_clean, z_clean), axis=-1))
            crossing_mask = np.diff(i_mask)
            if np.sum(crossing_mask) != 2:
                continue
            interp_B = np.convolve(B_trace[i, ~np.isnan(B_trace[i])], [0.5, 0.5], mode='valid')  # should have same size as diff
            interp_z = np.convolve(z_clean, [0.5, 0.5], mode='valid')
            Bopts = interp_B[crossing_mask]
            zopts = interp_z[crossing_mask]
            self.B_in_out[i] = Bopts[np.argmax(zopts)]
            self.B_is_out[i] = Bopts[np.argmin(zopts)]
        self.B_in_out = self.B_in_out.reshape(R.shape[:-1])
        self.B_is_out = self.B_is_out.reshape(R.shape[:-1])
        # Teq = T.equator
        # Tion = T.ionosphere
        # footprint_data = batch_equator(R)
        # self.B_eq_out = np.linalg.norm(Bjmag(footprint_data[..., IDX.XEQ], footprint_data[..., IDX.YEQ], footprint_data[..., IDX.ZEQ]), axis=-1)
        # self.B_in_out = np.linalg.norm(Bjmag(footprint_data[..., IDX.XIN], footprint_data[..., IDX.YIN], footprint_data[..., IDX.ZIN]), axis=-1)
        # self.B_is_out = np.linalg.norm(Bjmag(footprint_data[..., IDX.XIS], footprint_data[..., IDX.YIS], footprint_data[..., IDX.ZIS]), axis=-1)
        # self.Mshell = footprint_data[..., IDX.MSH]
        # self.dipole_xy = np.stack((footprint_data[..., IDX.XEM], footprint_data[..., IDX.YEM]), axis=-1)
        jupiter_mask = self.__jupiter_mask(R)
        self.B_eq_out[jupiter_mask] = np.nan
        self.B_in_out[jupiter_mask] = np.nan
        self.B_is_out[jupiter_mask] = np.nan
        self.Mshell[jupiter_mask] = np.nan
        self.dipole_xy[jupiter_mask, :] = np.nan

    def Beq(self, R):
        if self.R is None or np.any(R != self.R):
            self.R = R
            self.__compute_once(R)
        return self.B_eq_out

    def Bin(self, R):
        if self.R is None or np.any(R != self.R):
            self.R = R
            self.__compute_once(R)
        return self.B_in_out

    def Bis(self, R):
        if self.R is None or np.any(R != self.R):
            self.R = R
            self.__compute_once(R)
        return self.B_is_out

    def M(self, R):
        if self.R is None or np.any(R != self.R):
            self.R = R
            self.__compute_once(R)
        return self.Mshell

    def lonxy(self, R):
        if self.R is None or np.any(R != self.R):
            self.R = R
            self.__compute_once(R)
        _, lon = lat_lonE(self.dipole_xy[..., 0], self.dipole_xy[..., 1], 0)
        return lon


class DipoleField(BField):
    def __init__(self, config: Literal["NoTilt", "Jupiter"] = "NoTilt", m_dipole: float = None):
        """
        Tilt dipole field for standard configurations
        """
        self.config = config
        if config == "NoTilt":
            if m_dipole is None:
                raise ValueError("NoTilt dipole must specify m_dipole")
            self.rot_th, self.rot_phi = 0, 0
            self.m_dipole = m_dipole
        elif config == "Jupiter":
            self.rot_th, self.rot_phi = 10.25, 163.62   # see libjupitermag/src/trace.cc lines 30-31
            self.m_dipole = MJ * 1E5                    # [nT RJ^3]

    def __transform(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.config == "NoTilt":
            return X, Y, Z
        Xm, Ym, Zm = SIIItoMag(X, Y, Z, self.rot_th, self.rot_phi)
        return Xm, Ym, Zm

    def B(self, R):
        X, Y, Z = self.__transform(R[..., 0], R[..., 1], R[..., 2])
        Bx, By, Bz = DipoleField.B_dipole(X, Y, Z, self.m_dipole)
        return np.stack((Bx, By, Bz), axis=-1)

    def Beq(self, R):
        X, Y, Z = self.__transform(R[..., 0], R[..., 1], R[..., 2])
        return DipoleField.Beq_dipole(X, Y, Z, self.m_dipole)

    def Bin(self, R):
        X, Y, Z = self.__transform(R[..., 0], R[..., 1], R[..., 2])
        return DipoleField.Bion_dipole(X, Y, Z, self.m_dipole)

    def Bis(self, R):
        return self.Bin(R)

    def M(self, R):
        X, Y, Z = self.__transform(R[..., 0], R[..., 1], R[..., 2])
        return DipoleField.__L_dipole(X, Y, Z)

    def lonxy(self, R):
        X, Y, _ = self.__transform(R[..., 0], R[..., 1], R[..., 2])
        _, lon = lat_lonE(X, Y, 0)
        return lon

    @staticmethod
    def B_dipole(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho2 = X**2 + Y**2
        r2 = rho2 + Z**2

        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.sqrt(r2)
            r5 = r2**2 * r
            Bx = 3 * m * X * Z / r5
            By = 3 * m * Y * Z / r5
            Bz = m * (3 * Z**2 - r2) / r5

        mask = X**2 + Y**2 + (Z / RJ_polar_ratio)**2 < 0.75
        Bx[mask] = np.nan
        By[mask] = np.nan
        Bz[mask] = np.nan
        return Bx, By, Bz

    @staticmethod
    def __L_dipole(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        rho2 = X**2 + Y**2
        r3 = (rho2 + Z**2)**(3/2)
        return r3 / rho2

    @staticmethod
    def Beq_dipole(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, m: float) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            L = DipoleField.__L_dipole(X, Y, Z)
            Beq = m / L**3
        return Beq

    @staticmethod
    def Bion_dipole(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, m: float) -> np.ndarray:
        # calculates footprint assuming intersection with ellipsoid of height 500 km above Jupiter
        a = 1; c = RJ_polar_ratio; h = 500 / RJ
        b = (c+h)**2 - (a+h)**2
        with np.errstate(divide="ignore", invalid="ignore"):
            L = DipoleField.__L_dipole(X, Y, Z)
            sin2th = (-b + np.sqrt(b**2 + 4 * L**2 * (c+h)**2)) / (2 * L**2)
            Bion = m / L**3 * np.sqrt(4 - 3 * sin2th) / sin2th**3
        return Bion


def alpha(r_b: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    r_b: array of boresight vectors

    B: array of B vectors at positions
    """
    r_b_norm = r_b / np.linalg.norm(r_b, axis=-1, keepdims=True)
    b = B / np.linalg.norm(B, axis=-1, keepdims=True)
    cos_alpha = np.einsum('ijk,ik->ij', b, r_b_norm)
    clip_mask = np.abs(cos_alpha) < 1.1
    cos_alpha[clip_mask] = np.clip(cos_alpha[clip_mask], a_min=-1, a_max=1)
    return np.acos(cos_alpha)    # num samples x num LOS pts


def alpha_eq(alpha: np.ndarray, Beq: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    alpha: array of local pitch angles

    Beq: array of B magnitudes at magnetic equator mapped from positions

    B: array of B magnitudes at positions
    """
    # sin^2(alpha) / B = sin^2(alpha_eq) / Beq => sin(alpha_eq) = sin(alpha) * sqrt(Beq / B)
    sin_alpha = np.sin(alpha) * np.sqrt(Beq / B)
    clip_mask = np.abs(sin_alpha) < 1.1
    sin_alpha[clip_mask] = np.clip(sin_alpha[clip_mask], a_min=-1, a_max=1)
    return np.asin(sin_alpha)
