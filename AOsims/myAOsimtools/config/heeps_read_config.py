# -*- coding: utf-8 -*-
"""

@author: muskanshinde
"""

from heeps.util.download_from_gdrive import extract_zip
import astropy.units as u
import os
import numpy as np
import proper
proper.print_it = False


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
    #           Console and file management
    # =============================================================================
    dir_current = '$HOME/heeps_metis',
    dir_input = 'input_files',
    dir_output = 'output_files',
    dir_temp = 'temp_files',

    # =============================================================================
    #           Parameters for telescope and optics
    # =============================================================================
    focal = 658.6,                      # focal distance in m
    pupil_img_size = 39.9988,           # pupil image in m (for PROPER)
    diam_nominal = 38.542,              # nominal diameter (for LS oversizing)
    diam_ext = 36.905,                  # effective outer circular aperture in m
    diam_int = 11.213,                  # effective central obscuration in m
    diam_vpm = 16.273,                  # vortex phase mask (19/45*diam_nominal)
    diam_lom = 16.273,                  # lyot occulting mask (19/45*diam_nominal)
    f_pupil = 'pupil/ELT_fullM1.fits',  # entrance pupil file
    spi_width = 0.54,                   # spider width in m
    spi_angles = [0, 60, 120],          # spider angles in deg
    # if no valid pupil file, pupil will be created with the following params:
    seg_width = 1.45,                   # segment width in m
    seg_gap = 0.004,                    # gap between segments in m
    seg_ptv = 0,                        # ptv uniform segment intensity loss
    select_petal = None,
    npetals = 6,                        # number of petals

    # =============================================================================
    #           Parameters for science observations
    # =============================================================================
    
    lam = 3.81e-6,                      # wavelength in m
    pscale = 5.47,                      # pixel scale in mas/pix
    ngrid = 1024,                       # number of pixels of the wavefront array
    npupil = 285,                       # number of pixels of the pupil
    ndet = 365,                         # size of the detector plane array
    hfov = 1.1,                         # (optional) half FOV in arcsec (updates ndet)
    add_bckg = False,                   # true means background flux and photon noise are added 
    mag = 5,                            # star magnitude at selected band
    mag_ref = 0,                        # reference magnitude for star and background fluxes
    flux_star = 8.999e+10,              # [e-/s] HCI-L long, mag 0 (Jan 21, 2020)
   

    # =============================================================================
    #           Parameters for wavefront
    # ============================================================================
    nframes = 4,                      # number of frames to crop the input data
    nstep = 1,                          # take 1 frame every nstep (cubesize = nframes/nstep)
    nframes_avg = 2,                   # number of frames averaged for off-axis psf

    add_phase = True,                   # phase screens (SCAO residuals, NCPA, petal piston)
    f_phase = 'wavefront/COMPASS_201810_RandomWind_100screens_meters.fits',
    add_amp = False,                    # amplitude screens (Talbot effect)
    f_amp = 'wavefront/talbot_LM_rep_6_field_24.fits',
    ncpa_sta = 35.9,                    # static (nm rms)
    ncpa_qlsf = 20,                     # quasistatic low spatial freq (nm rms)
    ncpa_qhsf = 20,                     # quasistatic high spatial freq (nm rms)
    ncpa_dyn = 40,                      # dynamic (nm rms)

    add_point_err = False,              # pointing errors
    f_point_err = 'wavefront/point_all_3600s_300ms_L.fits',
    point_qsta = 0.4,                   # quasistatic (mas rms)
    point_dyn = 2,                      # dynamic (mas rms)
    zern = None,                        # constant Zernike, e.g. astigmatism 30 nm rms,
                                        # zern = [5, 30e-9]

    add_apo_drift = False,              # apodizer drift
    apo_drift = 0.02,                   # (% ptv)

    add_ls_drift = False,               # Lyot stop drift
    ls_drift = 0.02,                    # (% ptv)

    )                                   # end of default conf dict

    # =============================================================================
    #           Perform initialization actions
    # =============================================================================
    
    # update conf dictionary
    conf.update(**update_conf)
    if verbose is True:
        print('Default config: band=%s, mode=%s'%(conf['band'], conf['mode']))
        print('\u203e'*15)
        print('   npupil=%s, pscale=%s mas, lam=%3.4E m'\
            %(conf['npupil'], conf['pscale'], conf['lam']))
        hfov = conf['ndet']/2*conf['pscale']/1e3
        hfov_lamD = hfov*u.arcsec.to('rad')/(conf['lam']/conf['diam_ext'])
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
    for filename in ['f_pupil', 'f_phase', 'f_amp', 'f_point_err', 'f_lyot_stop',
            'f_oat', 'f_vc_trans', 'f_app_trans', 'f_app_amp', 'f_app_phase']:
        conf[filename] = os.path.join(conf['dir_input'], conf[filename])
    
    # downloading input files from Google Drive
    verif_file = 'wavefront/COMPASS_201810_RandomWind_100screens_meters.fits'
    if not os.path.isfile(os.path.join(conf['dir_input'], verif_file)):
        print("Downloading input files from Google Drive to \n'%s'\n"%conf['dir_input'])
        extract_zip(conf['gdrive_id'], conf['dir_input'])
    
    # disable matplotlib display to run on a headless server
    if conf['headless'] is True:
        import matplotlib; matplotlib.use('agg')

    # sort alphabetically
    conf = {k: v for k, v in sorted(conf.items())}

    return conf