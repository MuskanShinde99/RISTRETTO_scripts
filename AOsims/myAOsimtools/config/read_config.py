#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: muskanshinde
"""

import numpy as np
import astropy.units as u
import time
import os


def read_config(verbose=False, **update_conf):
    """Creates a configuration dictionary with all useful parameters
    set to their default values. The user can specify different values 
    either by editing the read_config file, or by passing a dictionary 
    as argument.

    Args:
        update_conf:
            user specified values

    Returns:
        conf (dict):
            configuration dictionary for end-to-end simulation 

    """

    conf = dict(
    
    # =============================================================================
    #           File management
    # =============================================================================
    dir_current = '/Users/muskanshinde/Documents/RISTRETTO/AOsims',
    dir_input = 'input_files',
    dir_output = 'output_files',
    dir_temp = 'temp_files',
    headless = False, 

    # =============================================================================
    #           Parameters for telescope and optics
    # =============================================================================
    #pupil dimensions
    diam_tel = 8.0,                                      # telescope circular aperture in m
    diam_obs = 1.2,                                      # central obscuration in m
    central_obscuration_ratio = 1.2/8.0,
    spider_width = 0.0,                                  # spider width in m
    nspiders=4,                                          # number of spiders
    f_pupil = 'pupil/VLTpup.fits',                       # entrance pupil file

    
    
    # =============================================================================
    #           Parameters for science observations
    # =============================================================================
    
    lam = 7.5e-7,                                        # science wavelength in m
    pscale = 5.47,                                       # pixel scale in mas/pix
    oversizing_factor = 1,                               # oversizing factor for pupil grid
    npupil = 240 * 1,                                    # number of pixels in pupil grid
    diam_grid = 8.0 * 1,                                # pupil grid diameter in meters                                        # number of pixels of the wavefront array
    ndet = 240 * 1,                                      # size of the detector plane array
    add_bckg = False,                                    # true means background flux and photon noise are added 
    mag = 5,                                             # star magnitude at selected wavelength
    mag_ref = 0,                                         # reference magnitude for star and background fluxes
    flux_star = 3.9e+10,                                 # 3.9e10 photon/s for a mag 0 star
    

    # =============================================================================
    #           Parameters for wavefront
    # =============================================================================

    add_phase = True,                                    # phase screens (SCAO residuals, NCPA, petal piston)
    f_phase = 'wavefront/phase_screen.fits',
    
    # =============================================================================
    #           Parameters for wavefront sensing
    # ============================================================================
    
    lam_wfs = 8.5e-7,                                    # wavefront sensing wavelength in m
    npwfs = 40,                                          # number of pixels in pwfs grid
    nact = 20                                            # number of actuators along one diameter

    )                                                    # end of default conf dict

    # =============================================================================
    #           Perform initialization actions
    # =============================================================================
    
    # update conf dictionary
    conf.update(**update_conf)
    if verbose is True:
        print('Default config: VLT pupil, telescope_diameter=%.2f m, central_obscuration=%.2f m'\
              %(conf['diam_tel'], conf['diam_obs']))
        print('\u203e'*15)
        print('   npupil=%s, pscale=%s mas, lam=%3.4E m, lam_wfs=%3.4E m'\
            %(conf['npupil'], conf['pscale'], conf['lam'], conf['lam_wfs']))
        hfov = conf['ndet']/2*conf['pscale']/1e3
        hfov_lamD = hfov*u.arcsec.to('rad')/(conf['lam']/conf['diam_tel'])
        print('   ndet=%s (-> hfov=%s arcsec, %s lam/D)\n'%(conf['ndet'],
            round(hfov,2), round(hfov_lamD,2)))
        
    
    # create directories
    conf['dir_current'] = os.path.normpath(os.path.expandvars(conf['dir_current']))
    conf['dir_input'] = os.path.join(conf['dir_current'], conf['dir_input'], '')
    conf['dir_output'] = os.path.join(conf['dir_current'], conf['dir_output'], '')
    conf['dir_temp'] = os.path.join(conf['dir_current'], conf['dir_temp'], '')
    os.makedirs(conf['dir_input'], exist_ok=True)
    os.makedirs(conf['dir_output'], exist_ok=True)
    os.makedirs(conf['dir_temp'], exist_ok=True)
    
    # create paths to fits files
    for filename in ['f_pupil', 'f_phase']:
        conf[filename] = os.path.join(conf['dir_input'], conf[filename])
    
    
    # disable matplotlib display to run on a headless server
    if conf['headless'] is True:
        import matplotlib; matplotlib.use('agg')

    # sort alphabetically
    conf = {k: v for k, v in sorted(conf.items())}
    

    return conf

