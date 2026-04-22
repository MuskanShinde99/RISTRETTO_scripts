#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: muskanshinde
"""

from hcipy import *
import numpy as np
import os.path
from astropy.io import fits
from progressbar import progressbar

def response_matrix_function_with_phase_basis(pupil, wavelength, basis, nmodes, phase_amp, camera, image_ref, mask,
                             wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None,
                             set_wf_total_power=False, wf_total_power_value=None):
    """
    Compute the response matrix for wavefront sensing.

    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        basis (np.ndarray): A set of basis functions used for wavefront reconstruction.
        nmodes (int): The number of modes to consider.
        phase_amp (float): Amplitude of the probe aberration.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        wfs: The wavefront sensor function.
        deformable_mirror: The deformable mirror used for wavefront shaping.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront (default: None).

    Returns:
        np.ndarray: The response matrix containing phase responses for different modes and probe amplitudes.
    """
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)
    
    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize to zero if not provided

    response_matrix = []

    for mode in progressbar(range(nmodes)):
        meta_intensity = 0

        # Probe the phase response
        for amp in [-phase_amp, phase_amp]:
            # Create a wavefront with aberration and optional phase screen
            wf_abbr = Wavefront(pupil * np.exp(1j * basis[mode] * amp) * np.exp(1j * phasescreen), wavelength)
            if set_wf_total_power:
                wf_abbr.total_power = wf_total_power_value
            
            # Propagate through DM
            wf_after_dm = deformable_mirror.forward(wf_abbr)

            # Propagate through Py-WFS with or without modulation
            if not modulation:
                wf_after_wfs = wfs.forward(wf_after_dm)
                camera.integrate(wf_after_wfs, 1)
                wfs_image = camera.read_out().astype('float')
                wfs_image *= mask
                wfs_image /= np.sum(wfs_image)

            else:
                mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
                wf_after_wfs = mpwfs.forward(wf_after_dm)

                wfs_image_arr = []
                for m in range(nmod):
                    camera.integrate(wf_after_wfs[m], 1)
                    wfs_image_step = camera.read_out().astype('float')
                    wfs_image_step *= mask
                    wfs_image_step /= np.sum(wfs_image_step)
                    wfs_image_arr.append(wfs_image_step)
                wfs_image = np.mean(wfs_image_arr, axis=0)

            # Compute slopes
            diff_image = wfs_image - image_ref

            # Push-pull signal
            meta_intensity += diff_image / (2 * amp)
            
        response_matrix.append(meta_intensity)
    
    # Apply valid pixel selection and flatten images
    response_matrix = np.array([image[valid_pixels_indices] for image in response_matrix])
    response_matrix = np.array([image.ravel() for image in response_matrix])
    
    return np.asarray(response_matrix)


def response_matrix_function_with_phase_basis_2_act(pupil, wavelength, basis, nmodes, phase_amp, camera, image_ref, mask,
                             wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None,
                             set_wf_total_power=False, wf_total_power_value=None):
    """
    Compute the response matrix for wavefront sensing.

    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        basis (np.ndarray): A set of basis functions used for wavefront reconstruction.
        nmodes (int): The number of modes to consider.
        phase_amp (float): Amplitude of the probe aberration.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        wfs: The wavefront sensor function.
        deformable_mirror: The deformable mirror used for wavefront shaping.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront (default: None).

    Returns:
        np.ndarray: The response matrix containing phase responses for different modes and probe amplitudes.
    """
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)
    
    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize to zero if not provided

    wf = Wavefront(pupil, wavelength)
    if set_wf_total_power:
        wf.total_power = wf_total_power_value
    
    response_matrix = []

    for i in progressbar(range(nmodes)):
        meta_intensity = 0

        # Probe the phase response
        for amp in [-phase_amp, phase_amp]:
            deformable_mirror.flatten()
            deformable_mirror.actuators= amp * basis[i].reshape(deformable_mirror.num_actuators)
            
            # Propagate through DM
            wf_after_dm = deformable_mirror.forward(wf)

            # Propagate through Py-WFS with or without modulation
            if not modulation:
                wf_after_wfs = wfs.forward(wf_after_dm)

                # Read out WFS camera
                camera.integrate(wf_after_wfs, 1)
                wfs_image = camera.read_out().astype('float')
                wfs_image *= mask
                wfs_image /= np.sum(wfs_image)

            else:
                mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
                wf_after_wfs = mpwfs.forward(wf_after_dm)

                # Apply modulation and read out WFS camera
                wfs_image_arr = []
                for m in range(nmod):
                    camera.integrate(wf_after_wfs[m], 1)
                    wfs_image_step = camera.read_out().astype('float')
                    wfs_image_step *= mask
                    wfs_image_step /= np.sum(wfs_image_step)
                    wfs_image_arr.append(wfs_image_step)
                wfs_image = np.mean(wfs_image_arr, axis=0)

            # Compute slopes
            diff_image = wfs_image - image_ref

            # Push-pull signal
            meta_intensity += diff_image / (2 * amp)

        response_matrix.append(meta_intensity)
    
    # Apply valid pixel selection and flatten images
    response_matrix = np.array([image[valid_pixels_indices] for image in response_matrix])
    response_matrix = np.array([image.ravel() for image in response_matrix])
    
    return np.asarray(response_matrix)
                                

def response_matrix_function_with_Act(pupil, wavelength, phase_amp, nmodes_dm, camera, image_ref, mask,
                                       wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None):
    """
    Compute the response matrix for wavefront sensing: actuator to pywfs image.

    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        phase_amp (float): Amplitude of the probe aberration.
        nmodes_dm (int): The number of DM modes.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        wfs: The wavefront sensor function.
        deformable_mirror: The deformable mirror used for wavefront shaping.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront (default: None).

    Returns:
        np.ndarray: The response matrix containing phase responses for different actuators.
    """
    
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)
    
    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize to zero if not provided
    
    wf = Wavefront(pupil, wavelength)
    #wf.total_power = 1
    response_matrix = []

    for i in progressbar(range(nmodes_dm)):
        meta_intensity = 0

        # Probe the phase response
        for amp in [-phase_amp, phase_amp]:
            deformable_mirror.flatten()
            deformable_mirror.actuators[i] = amp
            
            # Propagate through DM
            wf_after_dm = deformable_mirror.forward(wf)

            # Propagate through Py-WFS with or without modulation
            if not modulation:
                wf_after_wfs = wfs.forward(wf_after_dm)

                # Read out WFS camera
                camera.integrate(wf_after_wfs, 1)
                wfs_image = camera.read_out().astype('float')
                wfs_image *= mask
                wfs_image /= np.sum(wfs_image)

            else:
                mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
                wf_after_wfs = mpwfs.forward(wf_after_dm)

                # Apply modulation and read out WFS camera
                wfs_image_arr = []
                for m in range(nmod):
                    camera.integrate(wf_after_wfs[m], 1)
                    wfs_image_step = camera.read_out().astype('float')
                    wfs_image_step *= mask
                    wfs_image_step /= np.sum(wfs_image_step)
                    wfs_image_arr.append(wfs_image_step)
                wfs_image = np.mean(wfs_image_arr, axis=0)

            # Compute slopes
            diff_image = wfs_image - image_ref

            # Push-pull signal
            meta_intensity += diff_image / (2 * amp)

        response_matrix.append(meta_intensity)
    
    # Apply valid pixel selection and flatten images
    response_matrix = np.array([image[valid_pixels_indices] for image in response_matrix])
    response_matrix = np.array([image.ravel() for image in response_matrix])
    
    return np.asarray(response_matrix)

