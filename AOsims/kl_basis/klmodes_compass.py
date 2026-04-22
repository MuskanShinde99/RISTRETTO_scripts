#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 28 21:55:07 2024

@author: muskanshinde
"""

import numpy as np
from typing import Tuple

def make_radii(cobs: float, nr: int) -> np.ndarray:
    """
    Generate radii based on the central obstruction and number of rings.

    Args:
        cobs: Central obstruction.
        nr: Number of rings.

    Returns:
        np.ndarray: Array of radii.
    """
    d = (1. - cobs * cobs) / nr
    rad2 = cobs**2 + d / 16. + d * (np.arange(nr, dtype=np.float32))
    radp = np.sqrt(rad2)
    return radp


def make_kernels(cobs: float, nr: int, radp: np.ndarray, kl_type: bytes, outscl: float = 3.) -> np.ndarray:
    """
    Generate kernels used to find the Karhunen-Loève (KL) modes.

    Args:
        cobs: Central obstruction.
        nr: Number of rings.
        radp: Array of radii.
        kl_type: Type of KL spectrum ("kolmo" or "karman").
        outscl: Outer scale for Von Karman spectrum.

    Returns:
        np.ndarray: Generated kernels.
    """
    nth = 5 * nr
    kers = np.zeros((nth, nr, nr), dtype=np.float32)
    cth = np.cos((np.arange(nth, dtype=np.float32)) * (2. * np.pi / nth))
    dth = 2. * np.pi / nth
    fnorm = -1. / (2 * np.pi * (1. - cobs**2)) * 0.5

    for i in range(nr):
        for j in range(i + 1):
            te = 0.5 * np.sqrt(radp[i]**2 + radp[j]**2 - (2 * radp[i] * radp[j]) * cth)

            if kl_type == b"kolmo":
                te = 6.88 * te**(5. / 3.)
            elif kl_type == b"karman":
                te = 6.88 * te**(5. / 3.) * (1 - 1.485 * (te / outscl)**(1. / 3.) + 5.383 * (te / outscl)**(2) - 6.281 * (te / outscl)**(7. / 3.))
            else:
                raise TypeError("KL type unknown")

            f = np.fft.fft(te, axis=-1)
            kelt = fnorm * dth * np.float32(f.real)
            kers[:, i, j] = kers[:, j, i] = kelt
    return kers


def piston_orth(nr: int) -> np.ndarray:
    """
    Generate piston orthogonal matrix.

    Args:
        nr: Number of rings.

    Returns:
        np.ndarray: Piston orthogonal matrix.
    """
    s = np.zeros((nr, nr), dtype=np.float32)
    for j in range(nr - 1):
        rnm = 1. / np.sqrt(np.float32((j + 1) * (j + 2)))
        s[0:j + 1, j] = rnm
        s[j + 1, j] = -1 * (j + 1) * rnm

    rnm = 1. / np.sqrt(nr)
    s[:, nr - 1] = rnm
    return s


def make_azimuth(nord: int, npp: int) -> np.ndarray:
    """
    Generate azimuth array for polar coordinate system.

    Args:
        nord: Number of orders.
        npp: Number of points.

    Returns:
        np.ndarray: Azimuth array.
    """
    azbas = np.zeros((npp, np.int32(1 + nord)), dtype=np.float32)
    th = np.arange(npp, dtype=np.float32) * (2. * np.pi / npp)

    azbas[:, 0] = 1.0
    for i in np.arange(1, nord, 2):
        azbas[:, np.int32(i)] = np.cos((np.int32(i) // 2 + 1) * th)
    for i in np.arange(2, nord, 2):
        azbas[:, np.int32(i)] = np.sin((np.int32(i) // 2) * th)

    return azbas


def radii(nr: int, npp: int, cobs: float) -> np.ndarray:
    """
    Generate an array with radial coordinates for polar coordinate system.

    Args:
        nr: Number of rings.
        npp: Number of points.
        cobs: Central obstruction.

    Returns:
        np.ndarray: Array of radial coordinates.
    """
    r2 = cobs**2 + (np.arange(nr, dtype=np.float32) + 0.) / nr * (1.0 - cobs**2)
    rs = np.sqrt(r2)
    r = np.transpose(np.tile(rs, (npp, 1)))
    return r


def polang(r: np.ndarray) -> np.ndarray:
    """
    Generate array with azimuthal values for polar coordinate system.

    Args:
        r: Array of radial coordinates.

    Returns:
        np.ndarray: Array of azimuthal values.
    """
    s = r.shape
    nr = s[0]
    np1 = s[1]
    phi1 = np.arange(np1, dtype=np.float32) / float(np1) * 2. * np.pi
    p1, p2 = np.meshgrid(np.ones(nr), phi1)
    p = np.transpose(p2)
    return p


def setpincs(ax: np.ndarray, ay: np.ndarray, px: np.ndarray, py: np.ndarray, cobs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Determine set of squares for interpolating from cartesian to polar coordinates.

    Args:
        ax: Array of x-coordinates in cartesian grid.
        ay: Array of y-coordinates in cartesian grid.
        px: Array of x-coordinates in polar grid.
        py: Array of y-coordinates in polar grid.
        cobs: Central obstruction.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: X, Y, and weight matrices for interpolation.
    """
    s = ax.shape
    nc = s[0]
    dcar = (ax[nc - 1, 0] - ax[0, 0]) / (nc - 1)
    ofcar = ax[0, 0]
    rlx = (px - ofcar) / dcar
    rly = (py - ofcar) / dcar
    lx = np.int32(rlx)
    ly = np.int32(rly)
    shx = rlx - lx
    shy = rly - ly

    pincx = np.zeros((4, lx.shape[0], lx.shape[1]))
    pincx[[1, 2], :, :] = lx + 1
    pincx[[0, 3], :, :] = lx

    pincy = np.zeros((4, ly.shape[0], ly.shape[1]))
    pincy[[0, 1], :, :] = ly
    pincy[[2, 3], :, :] = ly + 1

    pincw = np.zeros((4, shx.shape[0], shx.shape[1]))
    pincw[0, :, :] = (1 - shx) * (1 - shy)
    pincw[1, :, :] = shx * (1 - shy)
    pincw[2, :, :] = shx * shy
    pincw[3, :, :] = (1 - shx) * shy

    axy = ax**2 + ay**2
    axyinap = np.clip(axy, cobs**2. + 1.e-3, 0.999)

    for z in range(pincw.shape[0]):
        for i in range(pincw.shape[1]):
            for j in range(pincw.shape[2]):
                pincw[z, i, j] = pincw[z, i, j] * axyinap[np.int32(pincx[z, i, j]), np.int32(pincy[z, i, j])]

    pincw = pincw * np.tile(1.0 / np.sum(pincw, axis=0), (4, 1, 1))

    return pincx, pincy, pincw


def pcgeom(nr, npp, cobs, ncp, ncmar):
    """
    Build geom_struct with appropriate initializations.

    Args:
        nr: Number of rings.
        npp: Number of points.
        cobs: Central obstruction.
        ncp: Number of control points.
        ncmar: Margin of points outside the region of interest.

    Returns:
        Tuple: ncp, ncmar, px, py, cr, cp, pincx, pincy, pincw, ap
    """
    nused = ncp - 2 * ncmar
    ff = 0.5 * nused
    hw = np.float32(ncp - 1) / 2.

    r = radii(nr, npp, cobs)
    p = polang(r)

    px0 = r * np.cos(p)
    py0 = r * np.sin(p)
    px = ff * px0 + hw
    py = ff * py0 + hw
    ax = np.reshape(np.arange(int(ncp)**2, dtype=np.float32) + 1, (int(ncp), int(ncp)), order='F')
    ax = np.float32(ax - 1) % ncp - 0.5 * (ncp - 1)
    ax = ax / (0.5 * nused)
    ay = np.transpose(ax)

    pincx, pincy, pincw = setpincs(ax, ay, px0, py0, cobs)

    dpi = 2 * np.pi
    cr2 = (ax**2 + ay**2)
    ap = np.clip(cr2, cobs**2 + 1.e-3, 0.999)
    cr = (cr2 - cobs**2) / (1 - cobs**2) * nr
    cp = (np.arctan2(ay, ax) + dpi) % dpi
    cp = (npp / dpi) * cp

    cr = np.clip(cr, 1.e-3, nr - 1.001)
    cp = np.clip(cp, 1.e-3, npp - 1.001)

    return ncp, ncmar, px, py, cr, cp, pincx, pincy, pincw, ap


def set_pctr(dim: int, nr, npp, nkl: int, cobs: float, nord, ncmar=None, ncp=None):
    """
    Call pcgeom to build geom_struct with appropriate initializations.

    Args:
        dim: Dimension.
        nr: Number of rings.
        npp: Number of points.
        nkl: Number of KL modes.
        cobs: Central obstruction.
        nord: Number of orders.
        ncmar: Margin of points outside the region of interest (optional).
        ncp: Number of control points (optional).

    Returns:
        Tuple: ncp, ncmar, px, py, cr, cp, pincx, pincy, pincw, ap
    """
    ncp = dim
    if ncmar is None:
        ncmar = 2
    if ncp is None:
        ncp = 128
    ncp, ncmar, px, py, cr, cp, pincx, pincy, pincw, ap = pcgeom(
        nr, npp, cobs, ncp, ncmar)
    return ncp, ncmar, px, py, cr, cp, pincx, pincy, pincw, ap


def gkl_fcom(kers: np.ndarray, cobs: float, nf: int):
    """
    Find eigenvalues and corresponding eigenvectors for Karhunen-Loève modes.

    Args:
        kers: Kernels.
        cobs: Central obstruction.
        nf: Number of modes.

    Returns:
        Tuple: Eigenvalues, number of orders, number of points, order indices, KL modes.
    """
    nkl = nf
    st = kers.shape
    nr = st[1]
    nt = st[0]
    nxt = 0
    fktom = (1. - cobs**2) / nr

    evs = np.zeros((nr, nt), dtype=np.float32)

    zom = kers[0, :, :]
    s = piston_orth(nr)

    ts = np.transpose(s)
    btemp = (ts.dot(zom).dot(s))[0:nr - 1, 0:nr - 1]

    v0, newev, vt = np.linalg.svd(fktom * btemp, full_matrices=True)

    v1 = np.zeros((nr, nr), dtype=np.float32)
    v1[0:nr - 1, 0:nr - 1] = v0
    v1[nr - 1, nr - 1] = 1

    vs = s.dot(v1)
    newev = np.concatenate((newev, [0]))
    evs[:, nxt] = np.float32(newev)
    kers[nxt, :, :] = np.sqrt(nr) * vs

    nxt = 1
    while True:
        vs, newev, vt = np.linalg.svd(fktom * kers[nxt, :, :], full_matrices=True)
        evs[:, nxt] = np.float32(newev)
        kers[nxt, :, :] = np.sqrt(2. * nr) * vs
        mxn = max(np.float32(newev))
        egtmxn = np.floor(evs[:, 0:nxt + 1] > mxn)
        nxt += 1
        if nxt == nf:
            break

    return evs, nr, nt, nxt, kers



# Example usage:
if __name__ == "__main__":
    cobs = 0.3
    nr = 50
    npp = 500
    nkl = 10

    # Generate radii
    radp = make_radii(cobs, nr)

    # Generate kernels
    kl_type = b"karman"  # or b"kolmo"
    kers = make_kernels(cobs, nr, radp, kl_type)

    # Generate piston orthogonal matrix
    s = piston_orth(nr)

    # Generate azimuth array
    nord = 10
    azbas = make_azimuth(nord, npp)

    # Generate polar coordinate system
    r = radii(nr, npp, cobs)
    p = polang(r)

    # Determine set of squares for interpolation
    ax = np.linspace(0, 1, 128)
    ay = np.linspace(0, 1, 128)
    px = np.linspace(0, 1, 500)
    py = np.linspace(0, 1, 500)
    pincx, pincy, pincw = setpincs(ax, ay, px, py, cobs)

    # Build geom_struct
    dim = 128
    ncp, ncmar, px, py, cr, cp, pincx, pincy, pincw, ap = set_pctr(dim, nr, npp, nkl, cobs, nord)

    # Find eigenvalues and eigenvectors
    evs, _, _, _, klmodes = gkl_fcom(kers, cobs, nkl)
    
    
   # -------------------------------------------------------------------------------------------------
    
    import numpy as np
from typing import Tuple

def generate_radii(cobs: float, nr_rings: int) -> np.ndarray:
    """
    Generate radii based on the central obstruction and number of rings.

    Args:
        cobs: Central obstruction.
        nr_rings: Number of rings.

    Returns:
        np.ndarray: Array of radii.
    """
    # Calculate the step size between radii
    step_size = (1. - cobs * cobs) / nr_rings
    # Generate radii
    radii_squared = cobs ** 2 + step_size / 16. + step_size * np.arange(nr_rings, dtype=np.float32)
    radii = np.sqrt(radii_squared)
    return radii

def generate_kernels(cobs: float, nr_rings: int, radii: np.ndarray, kl_type: bytes, outscl: float = 3.) -> np.ndarray:
    """
    Generate kernels used to find the Karhunen-Loève (KL) modes.

    Args:
        cobs: Central obstruction.
        nr_rings: Number of rings.
        radii: Array of radii.
        kl_type: Type of KL spectrum ("kolmo" or "karman").
        outscl: Outer scale for Von Karman spectrum.

    Returns:
        np.ndarray: Generated kernels.
    """
    # Number of angles
    num_angles = 5 * nr_rings
    kernels = np.zeros((num_angles, nr_rings, nr_rings), dtype=np.float32)
    cos_theta = np.cos(np.arange(num_angles, dtype=np.float32) * (2. * np.pi / num_angles))
    d_theta = 2. * np.pi / num_angles
    norm_factor = -1. / (2 * np.pi * (1. - cobs ** 2)) * 0.5

    for i in range(nr_rings):
        for j in range(i + 1):
            temp = 0.5 * np.sqrt(radii[i] ** 2 + radii[j] ** 2 - 2 * radii[i] * radii[j] * cos_theta)

            if kl_type == b"kolmo":
                temp = 6.88 * temp ** (5. / 3.)
            elif kl_type == b"karman":
                temp = 6.88 * temp ** (5. / 3.) * (1 - 1.485 * (temp / outscl) ** (1. / 3.) + 5.383 * (temp / outscl) ** (2) - 6.281 * (temp / outscl) ** (7. / 3.))
            else:
                raise TypeError("KL type unknown")

            temp_fft = np.fft.fft(temp, axis=-1)
            kernel_element = norm_factor * d_theta * np.float32(temp_fft.real)
            kernels[:, i, j] = kernels[:, j, i] = kernel_element
    return kernels

def generate_piston_orthogonal_matrix(nr_rings: int) -> np.ndarray:
    """
    Generate piston orthogonal matrix.

    Args:
        nr_rings: Number of rings.

    Returns:
        np.ndarray: Piston orthogonal matrix.
    """
    s = np.zeros((nr_rings, nr_rings), dtype=np.float32)
    for j in range(nr_rings - 1):
        rnm = 1. / np.sqrt(np.float32((j + 1) * (j + 2)))
        s[0:j + 1, j] = rnm
        s[j + 1, j] = -1 * (j + 1) * rnm

    rnm = 1. / np.sqrt(nr_rings)
    s[:, nr_rings - 1] = rnm
    return s

def generate_azimuth_array(num_orders: int, num_points: int) -> np.ndarray:
    """
    Generate azimuth array for polar coordinate system.

    Args:
        num_orders: Number of orders.
        num_points: Number of points.

    Returns:
        np.ndarray: Azimuth array.
    """
    azimuth_array = np.zeros((num_points, num_orders + 1), dtype=np.float32)
    theta = np.arange(num_points, dtype=np.float32) * (2. * np.pi / num_points)

    azimuth_array[:, 0] = 1.0
    for i in range(1, num_orders + 1):
        azimuth_array[:, i] = np.cos((i // 2 + 1) * theta) if i % 2 == 1 else np.sin((i // 2) * theta)

    return azimuth_array

def generate_polar_coordinate_system(nr_rings: int, num_points: int, cobs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate arrays with radial and azimuthal coordinates for polar coordinate system.

    Args:
        nr_rings: Number of rings.
        num_points: Number of points.
        cobs: Central obstruction.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Arrays of radial and azimuthal coordinates.
    """
    radii = generate_radii(cobs, nr_rings)
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    radial_coordinates = np.transpose(np.tile(radii, (num_points, 1)))
    azimuthal_coordinates = np.transpose(np.tile(angles, (nr_rings, 1)))
    return radial_coordinates, azimuthal_coordinates

def determine_interpolation_squares(ax: np.ndarray, ay: np.ndarray, px: np.ndarray, py: np.ndarray, cobs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Determine set of squares for interpolating from cartesian to polar coordinates.

    Args:
        ax: Array of x-coordinates in cartesian grid.
        ay: Array of y-coordinates in cartesian grid.
        px: Array of x-coordinates in polar grid.
        py: Array of y-coordinates in polar grid.
        cobs: Central obstruction.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: X, Y, and weight matrices for interpolation.
    """
    # Calculate parameters for interpolation
    s = ax.shape
    num_points = s[0]
    dcar = (ax[num_points - 1, 0] - ax[0, 0]) / (num_points - 1)
    ofcar = ax[0, 0]
    rlx = (px - ofcar) / dcar
    rly = (py - ofcar) / dcar
    lx = np.int32(rlx)
    ly = np.int32(rly)
    shx = rlx - lx
    shy = rly - ly

    # Initialize matrices
    interpolation_indices_x = np.zeros((4, lx.shape[0], lx.shape[1]))
    interpolation_indices_x[[1, 2], :, :] = lx + 1
    interpolation_indices_x[[0, 3], :, :] = lx

    interpolation_indices_y = np.zeros((4, ly.shape[0], ly.shape[1]))
    interpolation_indices_y[[0, 1], :, :] = ly
    interpolation_indices_y[[2, 3], :, :] = ly + 1

    interpolation_weights = np.zeros((4, shx.shape[0], shx.shape[1]))
    interpolation_weights[0, :, :] = (1 - shx) * (1 - shy)
    interpolation_weights[1, :, :] = shx * (1 - shy)
    interpolation_weights[2, :, :] = shx * shy
    interpolation_weights[3, :, :] = (1 - shx) * shy

    # Calculate weights for interpolation
    cartesian_distances_squared = ax ** 2 + ay ** 2
    cartesian_distances_squared_in_aperture = np.clip(cartesian_distances_squared, cobs ** 2. + 1.e-3, 0.999)

    for z in range(interpolation_weights.shape[0]):
        for i in range(interpolation_weights.shape[1]):
            for j in range(interpolation_weights.shape[2]):
                interpolation_weights[z, i, j] = interpolation_weights[z, i, j] * cartesian_distances_squared_in_aperture[np.int32(interpolation_indices_x[z, i, j]), np.int32(interpolation_indices_y[z, i, j])]

    # Normalize interpolation weights
    interpolation_weights = interpolation_weights * np.tile(1.0 / np.sum(interpolation_weights, axis=0), (4, 1, 1))

    return interpolation_indices_x, interpolation_indices_y, interpolation_weights

def build_geom_struct(nr_rings, num_points, cobs, num_control_points, margin_points):
    """
    Build geom_struct with appropriate initializations.

    Args:
        nr_rings: Number of rings.
        num_points: Number of points.
        cobs: Central obstruction.
        num_control_points: Number of control points.
        margin_points: Margin of points outside the region of interest.

    Returns:
        Tuple: num_control_points, margin_points, px, py, cr, cp, interpolation_indices_x, interpolation_indices_y, interpolation_weights, ap
    """
    nused = num_control_points - 2 * margin_points
    ff = 0.5 * nused
    hw = np.float32(num_control_points - 1) / 2.

    # Generate radial and azimuthal coordinates for polar coordinate system
    radial_coordinates, azimuthal_coordinates = generate_polar_coordinate_system(nr_rings, num_points, cobs)

    # Normalize radial coordinates
    px0 = radial_coordinates * np.cos(azimuthal_coordinates)
    py0 = radial_coordinates * np.sin(azimuthal_coordinates)
    px = ff * px0 + hw
    py = ff * py0 + hw

    # Generate x and y coordinates for control points
    ax = np.reshape(np.arange(int(num_control_points) ** 2, dtype=np.float32) + 1, (int(num_control_points), int(num_control_points)), order='F')
    ax = np.float32(ax - 1) % num_control_points - 0.5 * (num_control_points - 1)
    ax = ax / (0.5 * nused)
    ay = np.transpose(ax)

    # Determine set of squares for interpolation
    interpolation_indices_x, interpolation_indices_y, interpolation_weights = determine_interpolation_squares(ax, ay, px0, py0, cobs)

    # Calculate radial and azimuthal coordinates in polar grid
    dpi = 2 * np.pi
    cartesian_distances_squared = ax ** 2 + ay ** 2
    cartesian_distances_squared_in_aperture = np.clip(cartesian_distances_squared, cobs ** 2 + 1.e-3, 0.999)
    cr = (cartesian_distances_squared - cobs ** 2) / (1 - cobs ** 2) * nr_rings
    cp = (np.arctan2(ay, ax) + dpi) % dpi
    cp = (num_points / dpi) * cp

    # Clip values
    cr = np.clip(cr, 1.e-3, nr_rings - 1.001)
    cp = np.clip(cp, 1.e-3, num_points - 1.001)

    # Clip aperture
    ap = np.clip(cartesian_distances_squared, cobs ** 2 + 1.e-3, 0.999)

    return num_control_points, margin_points, px, py, cr, cp, interpolation_indices_x, interpolation_indices_y, interpolation_weights, ap

def make_klmodes(kernels: np.ndarray, cobs: float, num_modes: int) -> Tuple[np.ndarray, int, int, int, np.ndarray]:
    """
    Find eigenvalues and corresponding eigenvectors for Karhunen-Loève modes.

    Args:
        kernels: Kernels representing the covariance matrices.
        cobs: Central obstruction.
        num_modes: Number of modes to find.

    Returns:
        Tuple: Eigenvalues, number of rings, number of points, number of found modes, kl mode vectors.
    """
    num_kl_modes = num_modes
    st = kernels.shape
    num_points = st[0]
    num_rings = st[1]
    nxt = 0
    fktom = (1. - cobs ** 2) / num_rings

    eigenvalues = np.zeros((num_rings, num_points), dtype=np.float32)

    # Initial calculations
    zom = kernels[0, :, :]
    s = piston_orth(num_rings)
    ts = np.transpose(s)
    btemp = (ts.dot(zom).dot(s))[0:num_rings - 1, 0:num_rings - 1]

    # Singular Value Decomposition (SVD) for the first kernel
    v0, new_eigenvalues, vt = np.linalg.svd(fktom * btemp, full_matrices=True)

    # Update eigenvalues and kernels
    v1 = np.zeros((num_rings, num_rings), dtype=np.float32)
    v1[0:num_rings - 1, 0:num_rings - 1] = v0
    v1[num_rings - 1, num_rings - 1] = 1
    vs = s.dot(v1)
    new_eigenvalues = np.concatenate((new_eigenvalues, [0]))
    eigenvalues[:, nxt] = np.float32(new_eigenvalues)
    kernels[nxt, :, :] = np.sqrt(num_rings) * vs

    # initializing the number of kl modes
    nxt = 1

    # Loop to find subsequent modes
    while True:
        vs, new_eigenvalues, vt = np.linalg.svd(fktom * kernels[nxt, :, :], full_matrices=True)
        eigenvalues[:, nxt] = np.float32(new_eigenvalues)
        kernels[nxt, :, :] = np.sqrt(2. * num_rings) * vs
        mxn = max(np.float32(new_eigenvalues))
        egtmxn = np.floor(eigenvalues[:, 0:nxt + 1] > mxn)
        nxt += 1
        if nxt == num_modes:
            break

    return eigenvalues, num_rings, num_points, nxt, kernels


# Example usage:
if __name__ == "__main__":
    cobs = 0.3
    nr_rings = 50
    num_points = 500
    num_modes = 10

    # Generate radii
    radii = generate_radii(cobs, nr_rings)

    # Generate kernels
    kl_type = b"karman"  # or b"kolmo"
    kernels = generate_kernels(cobs, nr_rings, radii, kl_type)

    # Generate piston orthogonal matrix
    piston_matrix = generate_piston_orthogonal_matrix(nr_rings)

    # Generate azimuth array
    num_orders = 10
    azimuth_array = generate_azimuth_array(num_orders, num_points)

    # Generate polar coordinate system
    radial_coordinates, azimuthal_coordinates = generate_polar_coordinate_system(nr_rings, num_points, cobs)

    # Determine set of squares for interpolation
    ax = np.linspace(0, 1, 128)
    ay = np.linspace(0, 1, 128)
    px = np.linspace(0, 1, 500)
    py = np.linspace(0, 1, 500)
    interpolation_indices_x, interpolation_indices_y, interpolation_weights = determine_interpolation_squares(ax, ay, px, py, cobs)

    # Build geom_struct
    dim = 128
    num_control_points, margin_points, px, py, cr, cp, interpolation_indices_x, interpolation_indices_y, interpolation_weights, ap = build_geom_struct(nr_rings, num_points, cobs, dim, 2)

    # Find eigenvalues and eigenvectors
    eigenvalues, _, _, _, kl_modes = make_klmodes(kernels, cobs, num_modes)


    