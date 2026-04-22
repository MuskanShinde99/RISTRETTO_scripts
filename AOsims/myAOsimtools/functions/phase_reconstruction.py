#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 27 16:05:11 2025

@author: muskanshinde
"""
from hcipy import *
import numpy as np
import os.path
from astropy.io import fits
from progressbar import progressbar
import matplotlib.pyplot as plt


def phase_reconstruction_function_with_phase_basis(pupil, wavelength, basis, nmode, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                         wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None, verbose_plot=False,
                         set_wf_total_power=False, wf_total_power_value=None):
    """
    Perform wavefront phase reconstruction.

    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        basis (np.ndarray): A set of basis functions used for wavefront reconstruction.
        nmodes (int): The number of modes to reconstruct.
        phase_amp (List[float]): An array of phase amplitudes to be tested for reconstruction.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        reconstruction_matrix (np.ndarray): A matrix used for reconstructing wavefront modes.
        wfs: The wavefront sensor function.
        deformable_mirror: The deformable mirror used for wavefront shaping.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront (default: None).
        verbose_plot (bool, optional): Whether to show plots (default: False).

    Returns:
        reconstructed_amplitudes(np.ndarray): The reconstructed amplitudes of the specified wavefront modes (1D array).
    """
    reconstructed_amplitudes = []
    
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)
    
    #Flatten the DM
    deformable_mirror.flatten()

    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize if not provided

    for amp in phase_amp:
        
        # Creating a wavefront with aberration
        wf_abbr = Wavefront(pupil * np.exp(1j*basis[nmode]*amp) * np.exp(1j*phasescreen), wavelength)
        
        if set_wf_total_power:
            wf_abbr.total_power = wf_total_power_value
        
        # Propagate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)

        # Propagate through Py-WFS
        if not modulation:
            wf_after_wfs = wfs.forward(wf_after_dm)
            camera.integrate(wf_after_wfs, 1)
            wfs_image = camera.read_out().astype(float)
            wfs_image *= mask
            wfs_image /= np.sum(wfs_image)
        else:
            mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
            wf_after_wfs = mpwfs.forward(wf_after_dm)

            wfs_image_arr = []
            for m in range(nmod):
                camera.integrate(wf_after_wfs[m], 1)
                wfs_image_step = camera.read_out().astype(float)
                wfs_image_step *= mask
                wfs_image_step /= np.sum(wfs_image_step)
                wfs_image_arr.append(wfs_image_step)
            wfs_image = np.mean(wfs_image_arr, axis=0)

        # Compute the difference between the WFS image and the reference image
        diff_image = wfs_image - image_ref
        
        if verbose_plot:
            # Create a new figure and axes for each plot to avoid overplotting
            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            
            # Plot the normalized slopes image in the first subplot
            im = ax[0].imshow(diff_image.reshape(120,120))
            fig.colorbar(im, ax=ax[0])  # Add the colorbar to the first subplot
            ax[0].set_title(f'Slopes Image (Mode {nmode}, Amp {amp})')

        # Apply valid pixels selection to the diff_image only
        diff_image = diff_image[valid_pixels_indices].flatten()

        # Compute modes
        computed_modes = diff_image @ reconstruction_matrix
        reconstructed_amplitudes.append(computed_modes[nmode] * 2) # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.
        
        if verbose_plot:
            # Plot the computed modes in the second subplot
            ax[1].plot(computed_modes)
            ax[1].set_title(f'Computed Modes (Mode {nmode}, Amp {amp})')

            # Show the plot
            plt.tight_layout()
            plt.show()

    # Return as a 1D array of reconstructed amplitudes without extra wrapping
    return np.array(reconstructed_amplitudes)

def cross_correlation_function_with_phase_basis(pupil, wavelength, basis, nmodes, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                         wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None,
                         set_wf_total_power=False, wf_total_power_value=None):
    """
    Perform wavefront phase reconstruction for all modes in the basis.

    Returns:
        np.ndarray: A 2D matrix where each entry contains the reconstructed amplitudes for all modes.
    """
    reconstructed_amplitudes_matrix = np.zeros((nmodes, basis.shape[1]))
    
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)
    
    #Flatten the DM
    deformable_mirror.flatten()

    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize if not provided

    for nmode in range(nmodes):
            
        # Creating a wavefront with aberration
        wf_abbr = Wavefront(pupil * np.exp(1j*basis[nmode]*phase_amp) * np.exp(1j*phasescreen), wavelength)
        
        if set_wf_total_power:
            wf_abbr.total_power = wf_total_power_value
        
        # Propagate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)

        # Propagate through Py-WFS
        if not modulation:
            wf_after_wfs = wfs.forward(wf_after_dm)
            camera.integrate(wf_after_wfs, 1)
            wfs_image = camera.read_out().astype(float)
            wfs_image *= mask
            wfs_image /= np.sum(wfs_image)
        else:
            mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
            wf_after_wfs = mpwfs.forward(wf_after_dm)
            
            wfs_image_arr = []
            for m in range(nmod):
                camera.integrate(wf_after_wfs[m], 1)
                wfs_image_step = camera.read_out().astype(float)
                wfs_image_step *= mask
                wfs_image_step /= np.sum(wfs_image_step)
                wfs_image_arr.append(wfs_image_step)
            wfs_image = np.mean(wfs_image_arr, axis=0)

        # Compute the difference between the WFS image and the reference image
        diff_image = wfs_image - image_ref
        diff_image = diff_image[valid_pixels_indices].flatten()

        # Compute modes
        computed_modes = diff_image @ reconstruction_matrix
        reconstructed_amplitudes_matrix[nmode, :] = computed_modes * 2 # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.

    return reconstructed_amplitudes_matrix



def phase_reconstruction_function_with_phase_basis_2_act(pupil, wavelength, basis, nmode, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                         wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None, verbose_plot=False,
                         set_wf_total_power=False, wf_total_power_value=None):
    """
    Perform wavefront phase reconstruction.
    
    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        basis (np.ndarray): A set of basis functions used for wavefront reconstruction.
        nmodes (int): The number of modes to reconstruct.
        phase_amp (List[float]): An array of phase amplitudes to be tested for reconstruction.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        reconstruction_matrix (np.ndarray): A matrix used for reconstructing wavefront modes.
        wfs: The wavefront sensor function.
        deformable_mirror: The deformable mirror used for wavefront shaping.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront (default: None).
        verbose_plot (bool, optional): Whether to show plots (default: False).

    Returns:
        np.ndarray: The reconstructed amplitudes of the specified wavefront modes (1D array).
    """
    reconstructed_amplitudes = []
    
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)

    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize if not provided

    for amp in phase_amp:
        
        # Reset and apply phase through DM
        deformable_mirror.flatten()
        deformable_mirror.actuators = amp * basis[nmode].reshape(deformable_mirror.num_actuators)

        # Create initial wavefront
        wf = Wavefront(pupil * np.exp(1j * phasescreen), wavelength)
        
        if set_wf_total_power:
            wf.total_power = wf_total_power_value

        # Propagate through DM
        wf_after_dm = deformable_mirror.forward(wf)

        # Propagate through Py-WFS
        if not modulation:
            wf_after_wfs = wfs.forward(wf_after_dm)
            camera.integrate(wf_after_wfs, 1)
            wfs_image = camera.read_out().astype(float)
            wfs_image *= mask
            wfs_image /= np.sum(wfs_image)
        else:
            mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
            wf_after_wfs = mpwfs.forward(wf_after_dm)

            wfs_image_arr = []
            for m in range(nmod):
                camera.integrate(wf_after_wfs[m], 1)
                wfs_image_step = camera.read_out().astype(float)
                wfs_image_step *= mask
                wfs_image_step /= np.sum(wfs_image_step)
                wfs_image_arr.append(wfs_image_step)
            wfs_image = np.mean(wfs_image_arr, axis=0)

        # Compute the difference between the WFS image and the reference image
        diff_image = wfs_image - image_ref
        
        if verbose_plot:
            # Create a new figure and axes for each plot to avoid overplotting
            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            
            # Plot the normalized slopes image in the first subplot
            im = ax[0].imshow(diff_image.reshape(120,120))
            fig.colorbar(im, ax=ax[0])  # Add the colorbar to the first subplot
            ax[0].set_title(f'Slopes Image (Mode {nmode}, Amp {amp})')

        # Apply valid pixels selection to the diff_image only
        diff_image = diff_image[valid_pixels_indices].flatten()

        # Compute modes
        computed_modes = diff_image @ reconstruction_matrix
        reconstructed_amplitudes.append(computed_modes[nmode] * 2) # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.
        
        if verbose_plot:
            # Plot the computed modes in the second subplot
            ax[1].plot(computed_modes/wavelength)
            ax[1].set_title(f'Computed Modes (Mode {nmode}, Amp {amp})')

            # Show the plot
            plt.tight_layout()
            plt.show()

    # Return as a 1D array of reconstructed amplitudes without extra wrapping
    return np.array(reconstructed_amplitudes)



def cross_correlation_function_with_phase_basis_2_act(pupil, wavelength, basis, nmodes, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                         wfs, deformable_mirror, modulation=False, rmod=0, nmod=0, phasescreen=None):
    """
    Perform wavefront phase reconstruction for all modes in the basis.

    Returns:
        np.ndarray: A 2D matrix where each entry contains the reconstructed amplitudes for all modes.
    """
    reconstructed_amplitudes_matrix = np.zeros((nmodes, nmodes))
    
    # Get valid pixel indices from the mask
    valid_pixels_indices = np.where(mask > 0)

    if phasescreen is None:
        phasescreen = np.zeros_like(pupil)  # Initialize if not provided

    for mode in range(nmodes):
        for i, amp in enumerate(phase_amp):
            # Reset and apply phase through DM
            deformable_mirror.flatten()
            deformable_mirror.actuators = amp * basis[mode].reshape(deformable_mirror.num_actuators)

            # Create initial wavefront
            wf = Wavefront(pupil * np.exp(1j * phasescreen), wavelength)
            
            # Propagate through DM
            wf_after_dm = deformable_mirror.forward(wf)

            # Propagate through Py-WFS
            if not modulation:
                wf_after_wfs = wfs.forward(wf_after_dm)
                camera.integrate(wf_after_wfs, 1)
                wfs_image = camera.read_out().astype(float)
                wfs_image *= mask
                wfs_image /= np.sum(wfs_image)
            else:
                mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, num_steps=nmod)
                wf_after_wfs = mpwfs.forward(wf_after_dm)
                
                wfs_image_arr = []
                for m in range(nmod):
                    camera.integrate(wf_after_wfs[m], 1)
                    wfs_image_step = camera.read_out().astype(float)
                    wfs_image_step *= mask
                    wfs_image_step /= np.sum(wfs_image_step)
                    wfs_image_arr.append(wfs_image_step)
                wfs_image = np.mean(wfs_image_arr, axis=0)

            # Compute the difference between the WFS image and the reference image
            diff_image = wfs_image - image_ref
            diff_image = diff_image[valid_pixels_indices].flatten()

            # Compute modes
            computed_modes = diff_image @ reconstruction_matrix
            reconstructed_amplitudes_matrix[mode, :] = computed_modes * 2 # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.
    
    return reconstructed_amplitudes_matrix




def phase_reconstruction(pupil, wavelength, basis, mode, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                         wfs, modulation=False, rmod=0, nmod=0, phasescreen=0):
    """
    Perform wavefront phase reconstruction.

    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        basis (np.ndarray): A set of basis functions used for wavefront reconstruction.
        mode (int): The mode (usually Zernike or similar) to be reconstructed.
        phase_amp (List[float]): An array of phase amplitudes to be tested for reconstruction.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        reconstruction_matrix (np.ndarray): A matrix used for reconstructing wavefront modes.
        wfs: The wavefront sensor function.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront.

    Returns:
        List[float]: An array containing the reconstructed amplitudes of the specified wavefront mode
                     for different phase amplitudes.
    """
    reconstructed_phase_amplitudes = []

    for amp in progressbar(phase_amp):
        # Creating a wavefront with aberration
        abbr_amp = amp
        wf_abbr = Wavefront(pupil * np.exp(1j*basis[mode]*amp) * np.exp(1j*phasescreen), wavelength)
        wf_abbr.total_power = 1
        
        # Propagate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)

        # Propagate through Py-WFS
        if modulation is False:
            # Propagate through Py-WFS
            wf_after_wfs = wfs.forward(wf_after_dm)

            # Read out WFS camera
            camera.integrate(wf_after_wfs, 1)
            wfs_image = camera.read_out().astype('float')
            wfs_image = wfs_image * mask
            wfs_image /= np.sum(wfs_image)
            
        elif modulation is True:
            # Propagate through modulated Py-WFS
            mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, 
                                                          num_steps=nmod)
            wf_after_wfs = mpwfs.forward(wf_after_dm)

            # Apply modulation and read out WFS camera
            wfs_image_arr = []
            for m in range(nmod):
                camera.integrate(wf_after_wfs[m], 1)
                wfs_image_step = camera.read_out().astype('float')
                wfs_image_step = wfs_image_step * mask
                wfs_image_step /= np.sum(wfs_image_step)
                wfs_image_arr.append(wfs_image_step)
            wfs_image = np.mean(wfs_image_arr, axis=0)

        # Computing slopes
        diff_image = wfs_image - image_ref

        # Compute modes
        computed_modes = reconstruction_matrix @ diff_image

        # Store amplitude of reconstructed mode in reconstructed_phase_amplitudes array
        reconstructed_phase_amplitudes.append(computed_modes[n_mode] * 2) # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.

    return reconstructed_phase_amplitudes

def phase_reconstruction_with_Act(pupil, wavelength, basis, mode, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                                  Act2Phs, wfs, modulation=False, rmod=0, nmod=0, phasescreen=0):
    """
    Perform wavefront phase reconstruction.

    Args:
        pupil (np.ndarray): Input pupil representing the aperture of the optical system.
        wavelength (float): Wavelength of light for wavefront sensing.
        basis (np.ndarray): A set of basis functions used for wavefront reconstruction.
        mode (int): The mode (usually Zernike or similar) to be reconstructed.
        phase_amp (List[float]): An array of phase amplitudes to be tested for reconstruction.
        camera: The detector or camera used to capture images.
        image_ref (np.ndarray): A reference image for referencing.
        mask (np.ndarray): A mask applied to the images.
        reconstruction_matrix (np.ndarray): A matrix used for reconstructing wavefront modes - stores PyWFS to actuator response.
        Act2Phs (np.ndarray): A matrix used to take actuator to phase. 
        wfs: The wavefront sensor function.
        modulation (bool, optional): Indicates whether modulation is applied (default: False).
        rmod (float, optional): The modulation radius in lambda/D (default: 0).
        nmod (int, optional): The number of modulation steps (default: 0).
        phasescreen (np.ndarray, optional): A phase screen that can be added to the wavefront.

    Returns:
        List[float]: An array containing the reconstructed amplitudes of the specified wavefront mode
                     for different phase amplitudes.
    """
    
    #Mode to Phase matrix
    Phs2Mod = np.linalg.pinv(basis)
    
    #Actuator to mode matrix
    Act2Mod = Act2Phs @ Phs2Mod
    
    reconstructed_phase_amplitudes = []

    for amp in progressbar(phase_amp):
        # Creating a wavefront with aberration
        abbr_amp = amp
        wf_abbr = Wavefront(pupil * np.exp(1j*basis[mode]*amp) * np.exp(1j*phasescreen), wavelength)
        wf_abbr.total_power = 1
        
        # Propagate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)

        # Propagate through Py-WFS
        if modulation is False:
            # Propagate through Py-WFS
            wf_after_wfs = wfs.forward(wf_after_dm)

            # Read out WFS camera
            camera.integrate(wf_after_wfs, 1)
            wfs_image = camera.read_out().astype('float')
            wfs_image = wfs_image * mask
            wfs_image /= np.sum(wfs_image)
            
        elif modulation is True:
            # Propagate through modulated Py-WFS
            mpwfs = ModulatedPyramidWavefrontSensorOptics(pyramid_wavefront_sensor=wfs, modulation=rmod, 
                                                          num_steps=nmod)
            wf_after_wfs = mpwfs.forward(wf_after_dm)

            # Apply modulation and read out WFS camera
            wfs_image_arr = []
            for m in range(nmod):
                camera.integrate(wf_after_wfs[m], 1)
                wfs_image_step = camera.read_out().astype('float')
                wfs_image_step = wfs_image_step * mask
                wfs_image_step /= np.sum(wfs_image_step)
                wfs_image_arr.append(wfs_image_step)
            wfs_image = np.mean(wfs_image_arr, axis=0)

        # Computing slopes
        diff_image = wfs_image - image_ref

        # Compute act pos
        computed_act_pos = reconstruction_matrix @ diff_image
        
        #compute modes
        computed_modes = computed_act_pos @ Act2Mod

        # Store amplitude of reconstructed mode in reconstructed_phase_amplitudes array
        reconstructed_phase_amplitudes.append(computed_modes[n_mode] * 2 /wavelength_wfs) # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.

    return reconstructed_phase_amplitudes

