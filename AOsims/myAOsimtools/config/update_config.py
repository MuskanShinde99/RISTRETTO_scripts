#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: muskanshinde
"""

import numpy as np
import astropy.units as u
import time
import os

def update_config(lam=7.5e-7, npupil=240, diam_tel=8.0, diam_obs=1.2, oversizing_factor = 1, 
                  pscale=5.47, lam_wfs = 8.5e-7, npwfs = 40, nact = 20, saveconf=False, 
                  verbose=False, **conf):
    """Updates some configuration parameters before running the end-to-end 
    simulation.
    
    The following parameters are updated:
        lam, pscale, flux_star, flux_bckg, npupil, diam_norm, beam_ratio, ndet,
        hfov, hfov_lamD
    
    Returns: conf (updated and sorted)

    """
    
    if verbose is True:
        print('Simulation config: VLT pupil; telescope_diameter=%.2f m, central_obscuration=%.2f m'%(diam_tel, diam_obs))
        print('\u203e'*18)

    #getting parameters from conf file
    lam = conf.get('lam', lam)
    lam_wfs = conf.get('lam_wfs', lam_wfs)
    pscale = conf.get('pscale', pscale)
    
    # recalculate central obscuration ratio (to pass to conf)
    central_obscuration_ratio = diam_obs / diam_tel
    
    # recalculate number of pixels in pupil grid
    npupil = npupil * oversizing_factor
    
    # recalculate pupil grid diameter in meters 
    diam_grid = diam_tel * oversizing_factor

    # recalculate size of the detector plane array                           
    ndet = npupil * oversizing_factor
    
    # final image size on detector
    hfov = ndet/2*pscale/1e3
    hfov_lamD = hfov*u.arcsec.to('rad')/(lam/diam_tel)
    
    # update conf with local variables (remove unnecessary)
    conf.update(locals())
    [conf.pop(key) for key in ['conf', 'saveconf', 'verbose'] if key in conf]
    
    # sort alphabetically
    conf = {k: v for k, v in sorted(conf.items())}
    
    # save conf as pickle file
    #if saveconf is True:
        #save2pkl('conf', **conf)
        
    if verbose is True:
        print('   npupil=%s, pscale=%s mas, lam=%3.4E m, lam_wfs=%3.4E m'\
            %(npupil, pscale, lam, lam_wfs))
        print('   ndet=%s (-> hfov=%s arcsec, %s lam/D)\n'%(ndet,
            round(hfov,2), round(hfov_lamD,2)))


    return conf