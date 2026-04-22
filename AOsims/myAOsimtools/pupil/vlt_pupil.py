#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: muskanshinde
"""

from hcipy import *
import numpy as np
import os.path
from astropy.io import fits 


def vlt_pupil(pup=None, f_pupil='', lam=7.5e-7, npupil=240, diam_grid=8.0, diam_tel=8.0, 
              diam_obs=1.2, central_obscuration_ratio = 1.2/8.0, spi_width=0.0, 
              nspiders=4, dir_output='output_files', norm_I=True, savefits=False, 
              verbose=False, **conf):
    """Creates a pupil function. 
    The pupil is either loaded from a fits file, or created using 
    pupil parameters.

    Args:

        f_pupil: str
            path to a pupil fits file
        lam: float
            wavelength in m
        npupil: int
            number of pixels of the pupil
        diam_grid: float
            pupil image (for PROPER) in m
        diam_tel: float
            outer circular aperture in m
        diam_int: float
            central obscuration in m
        spi_width: float
            spider width in m
    
    """

    if verbose is True:
        print("Entrance pupil:", end=' ')


    # case 1: load pupil from data
    if pup is not None:
        if verbose is True:
            print("loaded from 'pup' array")
        pup = np.resize(pup, (npupil,npupil))
        pup = pup.flatten()

    # case 2: load pupil from file
    elif os.path.isfile(f_pupil):
        if verbose is True:
            print("loaded from '%s'"%os.path.basename(f_pupil))
        pup = np.resize((fits.getdata(f_pupil), (npupil,npupil)))
        pup = pup.flatten()
    
    # case 3: create a pupil
    else:
        if verbose is True:
            print("telescope_diameter=%.2f m, central_obscuration=%.2f m, spi_width=%s m"
                  %(diam_tel, diam_obs, spi_width))
        conf.update(npupil=npupil,
                    diam_grid=diam_grid, 
                    diam_tel=diam_tel, 
                    diam_obs=diam_obs,
                    central_obscuration_ratio=central_obscuration_ratio,
                    spi_width=spi_width,
                    nspiders=nspiders,
                    dir_output=dir_output)
        #generate the pupil using hcipy functions
        pupil_grid = make_pupil_grid(npupil, diam_grid)
        vlt_aperture_generator = make_obstructed_circular_aperture(diam_tel, 
            central_obscuration_ratio, nspiders, spi_width)
        pup = evaluate_supersampled(vlt_aperture_generator, pupil_grid, 4)

    # normalize the entrance pupil intensity (total flux = 1)
    if norm_I is True:
        I_pup = pup**2
        pup = np.sqrt(I_pup/np.sum(I_pup))
        
    # save pupil as fits file
    if savefits is True:
        filename = os.path.join(dir_output, 'vlt_pupil.fits')
        pup_2D = pup.reshape(int(npupil),int(npupil))
        fits.writeto(filename, np.float32(pup_2D), overwrite=True)
 
    return pup
