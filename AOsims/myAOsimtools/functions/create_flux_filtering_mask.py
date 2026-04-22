#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 12:18:52 2025

@author: muskanshinde
"""

import numpy as np
from hcipy import *

def create_flux_filtering_mask(n_pwfs, wavelength_wfs, diam_tel, wf, camera, modulation_radius=15, num_steps=150):
    """
    Compute the average image on the camera after modulating the pyramid wavefront sensor.
    
    Parameters:
    - n_pwfs: Pyramid wavefront sensor object
    - wavelength_wfs: Wavelength of the wavefront sensor
    - diam_tel: Diameter of the telescope
    - wf: Wavefront object
    - camera: Camera object
    - modulation_radius: Radius of the modulation (default: 15)
    - num_steps: Number of modulation steps (default: 150)
    
    Returns:
    - average_image: The averaged image obtained on the camera
    """
    # Define pyramid modulation
    modulation = modulation_radius * wavelength_wfs / diam_tel
    
    # Define pyramid sensor optics
    pwfs_modulated = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=n_pwfs, 
                                                           modulation=modulation, 
                                                           num_steps=num_steps)
    
    # Propagate wavefront sensor through the modulated pyramid sensor
    wf_detector = pwfs_modulated.forward(wf)
    wf_fp = pwfs_modulated.wf_focal_plane
    
    image_detector = []
    
    # Compute and collect images at each modulation step
    for i in range(num_steps):
        camera.integrate(wf_detector[i], 1)
        image_step = camera.read_out()
        image_step /= image_step.sum()
        image_detector.append(image_step)
    
    # Compute the average image on the camera
    average_image = np.mean(image_detector, axis=0)
    return average_image
