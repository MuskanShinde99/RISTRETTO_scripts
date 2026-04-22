#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 26 15:47:10 2025

@author: muskanshinde
"""

from tqdm import tqdm
from hcipy import *
import numpy as np
import os.path
from astropy.io import fits
from progressbar import progressbar
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image
import io
from collections import deque

def run_ao_loop(
    num_iterations, gain, leakage, delay, data_phase_screen,
    RM_PyWFS2KL, KL2Phs, KL2Act, Phs2KL, Act2KL,
    deformable_mirror, camera, npupil, npwfs, mask,
    image_ref, vlt_aperture, wavelength_wfs, wfs, propagator,
    set_wf_total_power=False, wf_total_power_value=None
):
    """
    AO loop (compute-only): no plotting, no animation, no diagnostics stored.
    Returns:
        strehl_ratios: (num_iterations,)
        residual_phase_stds: (num_iterations,)
    """

    # Retrieve indices for valid pixels based on the mask
    valid_pixels_indices = np.where(mask > 0)

    # Initialize arrays to store Strehl ratio and total residual phase std
    strehl_ratios = np.zeros(num_iterations)
    residual_phase_stds = np.zeros(num_iterations)

    # Ensure deformable mirror starts at flat state
    deformable_mirror.flatten()

    # Check delay
    if delay < 0:
        raise ValueError("Delay must be greater than 0.")

    # Initialize queue to store past actuator commands
    max_buffer = delay + 1
    act_pos_queue = deque(
        [np.zeros(deformable_mirror.num_actuators)] * max_buffer,
        maxlen=max_buffer
    )

    # Diffraction limited PSF
    wf = Wavefront(vlt_aperture, wavelength_wfs)
    if set_wf_total_power:
        wf.total_power = wf_total_power_value

    diffraction_limited_psf = propagator.forward(wf).intensity.reshape(600, 600)

    # Start iteration
    for i in tqdm(range(num_iterations)):
        # Handle 2D or 3D `data_phase_screen`
        if data_phase_screen.ndim == 3:
            phase_screen = data_phase_screen[i, :, :].flatten()
        elif data_phase_screen.ndim == 2:
            phase_screen = data_phase_screen.flatten()
        else:
            raise ValueError("data_phase_screen must be 2D or 3D.")

        # Create wavefront
        phase_screen_λ = phase_screen / (2 * np.pi)  # rad -> waves (lambda)
        wf_abbr = Wavefront(
            vlt_aperture * np.exp(1j * phase_screen),  # phase_screen in rad
            wavelength_wfs
        )
        if set_wf_total_power:
            wf_abbr.total_power = wf_total_power_value

        # Get DM surface
        dm_surface_data_nm = (deformable_mirror.opd * vlt_aperture).reshape(npupil, npupil)  # nm
        dm_surface_data_λ = dm_surface_data_nm / wavelength_wfs                               # waves
        dm_surface_data_rad = dm_surface_data_nm * (2 * np.pi) / wavelength_wfs               # rad

        # Propagate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)

        # PSF
        psf = propagator.forward(wf_after_dm).intensity.reshape(600, 600)

        # Propagate through WFS
        wf_after_pwfs = wfs.forward(wf_after_dm)

        # Read out WFS camera
        camera.integrate(wf_after_pwfs, 1)
        wfs_image = camera.read_out().astype(float) * mask
        s = np.sum(wfs_image)
        if s != 0:
            wfs_image /= s

        # Compute modes
        diff_image = (wfs_image - image_ref)
        diff_image = diff_image.flatten()[valid_pixels_indices]
        computed_modes_nm = diff_image @ RM_PyWFS2KL
        computed_modes_λ = computed_modes_nm / wavelength_wfs

        # Residual phase
        residual_phase = phase_screen.reshape(npupil, npupil) + dm_surface_data_rad   # rad
        residual_phase_λ = phase_screen_λ.reshape(npupil, npupil) + dm_surface_data_λ # waves
        residual_modes_rad = residual_phase.flatten() @ Phs2KL
        residual_modes_λ = residual_modes_rad / (2 * np.pi)

        # Compute and store new actuator command
        act_pos_nm = computed_modes_nm @ KL2Act
        act_pos_queue.append(act_pos_nm)

        # Retrieve delayed actuator command (0 = current, 1 = 1-step delay, etc.)
        delayed_act_pos = act_pos_queue[0]

        # Apply delayed actuator command
        deformable_mirror.actuators = (1 - leakage) * deformable_mirror.actuators - gain * delayed_act_pos

        # Metrics
        strehl_ratios[i] = np.max(psf) / np.max(diffraction_limited_psf)

        vlt_aperture_2D = vlt_aperture.reshape(npupil, npupil)
        residual_phase_stds[i] = np.std(residual_phase_λ[vlt_aperture_2D == 1])

    return strehl_ratios, residual_phase_stds



def run_ao_loop_with_plot(num_iterations, gain, leakage, delay, data_phase_screen, anim_path, aim_name, anim_title,
            RM_PyWFS2KL, KL2Phs, KL2Act, Phs2KL, Act2KL,  
            deformable_mirror, camera, npupil, npwfs, mask,
            image_ref, vlt_aperture, wavelength_wfs, wfs, propagator,
            set_wf_total_power=False, wf_total_power_value=None):
    """
    Function to run dynamic plotting while iterating through wavefront correction.
    
    Parameters:
    - num_iterations: Number of iterations for the process
    - gain: Gain of the AO loop
    - leakage: Leakage term of the AO loop
    - data_phase_screen: The phase screen data in rad
    - RM_PyWFS2KL: Matrix for converting WFS data to KL modes
    - KL2Phs: Matrix for converting KL modes to phase
    - KL2Act: Matrix for converting KL modes to actuator commands
    - Phs2KL: Matrix for converting phase to KL modes
    - Act2KL: Actuator-to-KL conversion matrix
    - deformable_mirror: The deformable mirror object
    - camera: The camera object used to integrate and read out the WFS image
    - npupil: Number of pupil pixels across one direction
    - npwfs: Number of pixels across one direction in the PWFS image
    - mask: Mask for the valid pixels
    - image_ref: Reference image for wavefront sensor
    - vlt_aperture: The telescope pupil
    - wavelength_wfs: Wavelength for the wavefront sensor
    - wfs: The wavefront sensor object
    - propogator: To propogate wavefront from pupil plane to focal plane
    """
    
    # Retrieve indices for valid pixels based on the mask
    valid_pixels_indices = np.where(mask > 0)

    # Initialize array to store plots
    images = []
    
    # Initialize arrays to store Strehl ratio and total residual phase
    strehl_ratios = np.zeros(num_iterations)
    residual_phase_stds = np.zeros(num_iterations)

    residual_phase_cube_λ = np.zeros((num_iterations, npupil, npupil), dtype=np.float32)
    
    # Ensure deformable mirror starts at flat state
    deformable_mirror.flatten()
    num_actuators = deformable_mirror.num_actuators
    
    #Check delay
    if delay < 0:
        raise ValueError("Delay must be greater than 0.")
        # because delay of 0 or less is not possible in a real AO system
    
    # Initialize queue to store past actuator commands
    max_buffer = delay + 1
    act_pos_queue = deque([np.zeros(deformable_mirror.num_actuators)] * max_buffer, maxlen=max_buffer)
    
    # Diffraction limited PSF
    wf = Wavefront(vlt_aperture, wavelength_wfs)
    
    if set_wf_total_power:
        wf.total_power = wf_total_power_value

    diffraction_limited_psf = propagator.forward(wf).intensity.reshape(600, 600)
    #diffraction_limited_psf /= diffraction_limited_psf.sum()
    
    # Pre-create figure and axes
    plt.ion()
    fig, axes = plt.subplots(4, 2, figsize=(15, 10))

    # Setup plots
    im_dm = axes[0, 0].imshow(np.zeros((npupil, npupil)))
    axes[0, 0].set_title('DM Phase')
    cbar_dm = plt.colorbar(im_dm, ax=axes[0, 0])
    cbar_dm.set_label('[λ]')

    im_phase = axes[0, 1].imshow(np.zeros((npupil, npupil)))
    axes[0, 1].set_title('Phase Screen')
    cbar_phase = plt.colorbar(im_phase, ax=axes[0, 1])
    cbar_phase.set_label('[λ]')

    im_pyr = axes[1, 0].imshow(np.zeros((3*npwfs, 3*npwfs)), cmap='gray')
    axes[1, 0].set_title('Processed Pyramid Image')
    fig.colorbar(im_pyr, ax=axes[1, 0], orientation='vertical')

    im_psf = axes[1, 1].imshow(np.zeros((1000, 1000)))
    axes[1, 1].set_title('PSF')
    fig.colorbar(im_psf, ax=axes[1, 1], orientation='vertical')

    act_pos_line, = axes[3, 0].plot(np.zeros(num_actuators), label='Commands')
    axes[3, 0].set_title('Commands')
    axes[3, 0].set_xlabel('Actuator Index')
    axes[3, 0].set_ylabel('Amplitude [λ ptp]')

    computed_modes_line, = axes[3, 1].plot(np.zeros(RM_PyWFS2KL.shape[1]), label='Computed KL Modes')
    residual_modes_line, = axes[3, 1].plot(np.zeros(RM_PyWFS2KL.shape[1]), label='Residual KL Modes')
    axes[3, 1].set_title('Computed KL Modes')
    axes[3, 1].set_xlabel('KL Mode Index')
    axes[3, 1].set_ylabel('Amplitude [λ ptp]')
    axes[3, 1].legend()

    act_pos_tot_line, = axes[2, 0].plot(np.zeros(RM_PyWFS2KL.shape[1]), label='Projected Actuator Positions')
    axes[2, 0].set_title('Actuator Positions projected on KL modes')
    axes[2, 0].set_xlabel('KL Mode')
    axes[2, 0].set_ylabel('Amplitude [λ ptp]')

    im_residuals = axes[2, 1].imshow(np.zeros((npupil, npupil)))
    axes[2, 1].set_title('Phase Residuals')
    cbar_residuals = plt.colorbar(im_residuals, ax=axes[2, 1])
    cbar_residuals.set_label('[λ]')
    
    # Tight layout for better spacing
    plt.tight_layout()

    # Start iteration
    for i in tqdm(range(num_iterations)):
        # Handle 2D or 3D `data_phase_screen`
        if data_phase_screen.ndim == 3:
            phase_screen = data_phase_screen[i, :, :].flatten()
        elif data_phase_screen.ndim == 2:
            phase_screen = data_phase_screen.flatten()

        # Create wavefront
        phase_screen_λ = phase_screen / (2*np.pi)  # Convert phase from rad to λ
        wf_abbr = Wavefront(vlt_aperture * np.exp(1j * phase_screen), wavelength_wfs) # phase_screen required in rad here
        
        if set_wf_total_power:
            wf_abbr.total_power = wf_total_power_value

        #Get DM surface
        dm_surface_data_nm = (deformable_mirror.opd * vlt_aperture).reshape(npupil, npupil)# in nm
        dm_surface_data_λ = dm_surface_data_nm * 1 /wavelength_wfs # from nm to λ
        dm_surface_data = dm_surface_data_nm * (2*np.pi)  / wavelength_wfs # from nm to rad
        
        #Propogate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)
        
        #PSF
        psf = propagator.forward(wf_after_dm).intensity.reshape(600, 600)
        
        #Progogate through wfs
        wf_after_pwfs = wfs.forward(wf_after_dm)

        # Read out WFS camera
        camera.integrate(wf_after_pwfs, 1)
        wfs_image = camera.read_out().astype('float') * mask
        
        if np.sum(wfs_image) != 0:
            wfs_image /= np.sum(wfs_image)

        # Compute phase 
        diff_image = (wfs_image - image_ref)
        diff_image = diff_image.flatten()[valid_pixels_indices]
        computed_modes = diff_image @ RM_PyWFS2KL # in nm
        computed_modes_λ = computed_modes * 1 /wavelength_wfs  # Convert phase from nm to λ
        
        # Residual phase
        wfs_phase_data = (wf_after_dm.phase * vlt_aperture).reshape(npupil, npupil) #wfs_phase_data is wrapped in hcipy
        residual_phase = phase_screen.reshape(npupil, npupil) + dm_surface_data # in rad
        residual_phase_λ = phase_screen_λ.reshape(npupil, npupil) + dm_surface_data_λ # in λ
        residual_phase_cube_λ[i, :, :] = residual_phase_λ.astype(np.float32)
        residual_modes = residual_phase.flatten() @ Phs2KL # in rad
        residual_modes_λ = residual_modes / (2*np.pi)  # Convert phase from rad to λ
        
        # Compute and store new actuator command
        act_pos = computed_modes @ KL2Act  # in nm
        act_pos_λ = act_pos * 1 / wavelength_wfs  # from nm to λ
        # Append current actuator command
        act_pos_queue.append(act_pos)
        
        # Retrieve delayed actuator command (0 = current, 1 = 1-step delay, etc.)
        delayed_act_pos = act_pos_queue[-(max_buffer)]  

        # Apply delayed actuator command
        deformable_mirror.actuators = (1 - leakage) * deformable_mirror.actuators - gain * delayed_act_pos
        #deformable_mirror.actuators = (1-leakage) * deformable_mirror.actuators - gain * act_pos
        act_pos_tot = deformable_mirror.actuators @ Act2KL # in nm
        act_pos_tot_λ = act_pos_tot * 1/wavelength_wfs # Convert phase from nm to λ

        # Compute Strehl ratio
        observed_psf = psf #/ psf.sum()
        strehl_ratio = np.max(observed_psf) / np.max(diffraction_limited_psf)
        strehl_ratios[i] = strehl_ratio
        axes[1, 1].set_title(f'PSF Strehl {strehl_ratio:.4f}')
        
        # Compute std of residual phase
        vlt_aperture_2D = vlt_aperture.reshape(npupil, npupil)
        residual_phase_std = np.std(residual_phase_λ[vlt_aperture_2D==1])
        residual_phase_stds[i] = residual_phase_std
        axes[2, 1].set_title(f'Total residuals std: {residual_phase_std :.4f} λ') 

        # Update heatmaps
        im_dm.set_data(dm_surface_data_λ)
        im_dm.set_clim(np.min(dm_surface_data_λ), np.max(dm_surface_data_λ))
        
        im_phase.set_data(phase_screen_λ.reshape(npupil, npupil))
        im_phase.set_clim(np.min(phase_screen_λ), np.max(phase_screen_λ))
        
        im_pyr.set_data(wfs_image.reshape(3*npwfs, 3*npwfs))
        im_pyr.set_clim(np.min(wfs_image), np.max(wfs_image))
        
        im_psf.set_data(psf/np.max(psf))
        im_psf.set_norm(LogNorm(vmin=1e-5, vmax=1e1))
        
        im_residuals.set_data(residual_phase_λ)
        im_residuals.set_clim(np.min(residual_phase_λ), np.max(residual_phase_λ))
        
        # Update line plots
        act_pos_line.set_ydata(act_pos_λ)
        axes[3, 0].set_ylim(np.min(act_pos_λ), np.max(act_pos_λ))
        
        computed_modes_line.set_ydata(2*computed_modes_λ) # These computed modes are for actuator positions. We need to multiply by 2 for them to be for phase.
        residual_modes_line.set_ydata(residual_modes_λ)
        axes[3, 1].set_ylim(np.min(residual_modes_λ), np.max(residual_modes_λ))
        axes[3, 1].set_title(f'Total residuals: {np.sqrt(np.sum(residual_modes_λ**2)):.4f} λ')
        
        act_pos_tot_line.set_ydata(act_pos_tot_λ)
        axes[2, 0].set_ylim(np.min(act_pos_tot_λ), np.max(act_pos_tot_λ))

        # Redraw plots
        fig.subplots_adjust(top=0.9)  # Moves everything slightly down
        fig.suptitle(f'Simulations -- 3PWFS -- {anim_title} - Iteration {i + 1}')
        plt.draw()
        # plt.pause(0.1)
        
        # Capture current frame for GIF animation
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        img = Image.open(buf)
        images.append(img)

    plt.ioff()
    # plt.show()

    # Save animation
    images[0].save(os.path.join(anim_path, aim_name), save_all=True, append_images=images[1:], duration=10, loop=0)
    # images[0].save(os.path.join(anim_path, aim_name), save_all=True, append_images=images[1:], duration=300, loop=0)

    _base = os.path.splitext(os.path.basename(aim_name))[0]
    _fits_path = os.path.join(anim_path, f"residual_phase_lambda_cube_{_base}.fits")
    _hdr = fits.Header()
    _hdr["BUNIT"] = "lambda"
    _hdr["WFSWLNM"] = float(wavelength_wfs)
    fits.writeto(_fits_path, residual_phase_cube_λ, header=_hdr, overwrite=True)
    
    return strehl_ratios, residual_phase_stds



from astropy.io import fits

def run_ao_loop_perfect_wfs(num_iterations, gain, leakage, delay, data_phase_screen, anim_path, aim_name, anim_title,
            RM_PyWFS2KL, KL2Phs, KL2Act, Phs2KL, Act2KL,  
            deformable_mirror, camera, npupil, npwfs, mask,
            image_ref, vlt_aperture, wavelength_wfs, wfs, propagator):
    """
    Function to run dynamic plotting while iterating through wavefront correction.
    
    Parameters:
    - num_iterations: Number of iterations for the process
    - gain: Gain of the AO loop
    - data_phase_screen: The phase screen data in rad
    - RM_PyWFS2KL: Matrix for converting WFS data to KL modes
    - KL2Phs: Matrix for converting KL modes to phase
    - KL2Act: Matrix for converting KL modes to actuator commands
    - Phs2KL: Matrix for converting phase to KL modes
    - Act2KL: Actuator-to-KL conversion matrix
    - deformable_mirror: The deformable mirror object
    - camera: The camera object used to integrate and read out the WFS image
    - npupil: Number of pupil pixels across one direction
    - npwfs: Number of pixels across one direction in the PWFS image
    - mask: Mask for the valid pixels
    - image_ref: Reference image for wavefront sensor
    - vlt_aperture: The telescope pupil
    - wavelength_wfs: Wavelength for the wavefront sensor
    - wfs: The wavefront sensor object
    - propogator: To propogate wavefront from pupil plane to focal plane
    """
    
    # Retrieve indices for valid pixels based on the mask
    valid_pixels_indices = np.where(mask > 0)

    # Initialize array to store plots
    images = []
    
    # Initialize arrays to store Strehl ratio and total residual phase
    strehl_ratios = np.zeros(num_iterations)
    residual_phase_stds = np.zeros(num_iterations)

    residual_phase_cube_λ = np.zeros((num_iterations, npupil, npupil), dtype=np.float32)
    
    # Ensure deformable mirror starts at flat state
    deformable_mirror.flatten()
    num_actuators = deformable_mirror.num_actuators
    
    #Check delay
    if delay < 0:
        raise ValueError("Delay must be greater than 0.")
        # because delay of 0 or less is not possible in a real AO system
    
    # Initialize queue to store past actuator commands
    max_buffer = delay + 1
    act_pos_queue = deque([np.zeros(deformable_mirror.num_actuators)] * max_buffer, maxlen=max_buffer)
    
    # Diffraction limited PSF
    wf = Wavefront(vlt_aperture, wavelength_wfs)
    diffraction_limited_psf = propagator.forward(wf).intensity.reshape(600, 600)
    #diffraction_limited_psf /= diffraction_limited_psf.sum()
    
    # Pre-create figure and axes
    plt.ion()
    fig, axes = plt.subplots(4, 2, figsize=(15, 10))

    # Setup plots
    im_dm = axes[0, 0].imshow(np.zeros((npupil, npupil)))
    axes[0, 0].set_title('DM Phase')
    cbar_dm = plt.colorbar(im_dm, ax=axes[0, 0])
    cbar_dm.set_label('[λ]')

    im_phase = axes[0, 1].imshow(np.zeros((npupil, npupil)))
    axes[0, 1].set_title('Phase Screen')
    cbar_phase = plt.colorbar(im_phase, ax=axes[0, 1])
    cbar_phase.set_label('[λ]')

    im_pyr = axes[1, 0].imshow(np.zeros((npupil, npupil)), cmap='gray')
    axes[1, 0].set_title('Perfect WFS')
    fig.colorbar(im_pyr, ax=axes[1, 0], orientation='vertical')

    im_psf = axes[1, 1].imshow(np.zeros((1000, 1000)))
    axes[1, 1].set_title('PSF')
    fig.colorbar(im_psf, ax=axes[1, 1], orientation='vertical')

    act_pos_line, = axes[3, 0].plot(np.zeros(num_actuators), label='Commands')
    axes[3, 0].set_title('Commands')
    axes[3, 0].set_xlabel('Actuator Index')
    axes[3, 0].set_ylabel('Amplitude [λ ptp]')

    residual_modes_line, = axes[3, 1].plot(np.zeros(RM_PyWFS2KL.shape[1]), label='Residual KL Modes')
    axes[3, 1].set_title('Computed KL Modes')
    axes[3, 1].set_xlabel('KL Mode Index')
    axes[3, 1].set_ylabel('Amplitude [λ ptp]')
    axes[3, 1].legend()

    act_pos_tot_line, = axes[2, 0].plot(np.zeros(RM_PyWFS2KL.shape[1]), label='Projected Actuator Positions')
    axes[2, 0].set_title('Actuator Positions projected on KL modes')
    axes[2, 0].set_xlabel('KL Mode')
    axes[2, 0].set_ylabel('Amplitude [λ ptp]')

    im_residuals = axes[2, 1].imshow(np.zeros((npupil, npupil)))
    axes[2, 1].set_title('Phase Residuals')
    cbar_residuals = plt.colorbar(im_residuals, ax=axes[2, 1])
    cbar_residuals.set_label('[λ]')
    
    # Tight layout for better spacing
    plt.tight_layout()

    # Start iteration
    for i in tqdm(range(num_iterations)):
        # Handle 2D or 3D `data_phase_screen`
        if data_phase_screen.ndim == 3:
            phase_screen = data_phase_screen[i, :, :].flatten()
        elif data_phase_screen.ndim == 2:
            phase_screen = data_phase_screen.flatten()

        # Create wavefront
        phase_screen_λ = phase_screen / (2*np.pi)  # Convert phase from rad to λ
        wf_abbr = Wavefront(vlt_aperture * np.exp(1j * phase_screen), wavelength_wfs) # phase_screen required in rad here

        # Get DM surface
        dm_surface_data_nm = (deformable_mirror.opd * vlt_aperture).reshape(npupil, npupil)# in nm
        dm_surface_data_λ = dm_surface_data_nm * 1 /wavelength_wfs # from nm to λ
        dm_surface_data = dm_surface_data_nm * (2*np.pi)  / wavelength_wfs # from nm to rad
        
        # Propogate through DM
        wf_after_dm = deformable_mirror.forward(wf_abbr)
        
        # PSF
        psf = propagator.forward(wf_after_dm).intensity.reshape(600, 600)
        
        # Residual phase
        wfs_phase_data = (wf_after_dm.phase * vlt_aperture).reshape(npupil, npupil) #wfs_phase_data is wrapped in hcipy
        residual_phase = phase_screen.reshape(npupil, npupil) + dm_surface_data  # in rad 
        residual_phase_λ = phase_screen_λ.reshape(npupil, npupil) + dm_surface_data_λ # in λ
        residual_phase_cube_λ[i, :, :] = residual_phase_λ.astype(np.float32)
        residual_modes = residual_phase.flatten() @ Phs2KL # in rad
        residual_modes_λ = residual_modes / (2*np.pi)  # Convert phase from rad to λ
        residual_modes_nm = residual_modes * wavelength_wfs / (2*np.pi) # Convert phase from rad to nm
        
        # Compute and store new actuator command
        act_pos = residual_modes_nm/2 @ KL2Act # in nm #We need to divide residual_modes by 2 for these modes to be used to compute actuator positions. 
        act_pos_λ = act_pos * 1 /wavelength_wfs # from nm to λ
        act_pos_queue.append(act_pos)
        
        # Retrieve delayed actuator command (0 = current, 1 = 1-step delay, etc.)
        delayed_act_pos = act_pos_queue[-(max_buffer)] 

        # Apply delayed actuator command
        deformable_mirror.actuators = (1 - leakage) * deformable_mirror.actuators - gain * delayed_act_pos
        #deformable_mirror.actuators = (1-leakage) * deformable_mirror.actuators - gain * act_pos

        act_pos_tot = deformable_mirror.actuators @ Act2KL # in nm
        act_pos_tot_λ = act_pos_tot * 1/wavelength_wfs # Convert phase from nm to λ

        # Compute Strehl ratio
        observed_psf = psf #/ psf.sum()
        strehl_ratio = np.max(observed_psf) / np.max(diffraction_limited_psf)
        strehl_ratios[i] = strehl_ratio
        axes[1, 1].set_title(f'PSF Strehl {strehl_ratio:.4f}')
        
        # Compute std of residual phase
        vlt_aperture_2D = vlt_aperture.reshape(npupil, npupil)
        residual_phase_std = np.std(residual_phase_λ[vlt_aperture_2D==1])
        residual_phase_stds[i] = residual_phase_std
        axes[2, 1].set_title(f'Total residuals std: {residual_phase_std :.4f} λ') 

        # Update heatmaps
        im_dm.set_data(dm_surface_data_λ)
        im_dm.set_clim(np.min(dm_surface_data_λ), np.max(dm_surface_data_λ))
        
        im_phase.set_data(phase_screen_λ.reshape(npupil, npupil))
        im_phase.set_clim(np.min(phase_screen_λ), np.max(phase_screen_λ))
        
        im_pyr.set_data(residual_phase_λ)
        im_pyr.set_clim(np.min(residual_phase_λ), np.max(residual_phase_λ))
        
        im_psf.set_data(psf/np.max(psf))
        im_psf.set_norm(LogNorm(vmin=1e-5, vmax=1e1))
        
        im_residuals.set_data(residual_phase_λ)
        im_residuals.set_clim(np.min(residual_phase_λ), np.max(residual_phase_λ))
        
        # Update line plots
        act_pos_line.set_ydata(act_pos_λ)
        axes[3, 0].set_ylim(np.min(act_pos_λ), np.max(act_pos_λ))
        
        residual_modes_line.set_ydata(residual_modes_λ)
        axes[3, 1].set_ylim(np.min(residual_modes_λ), np.max(residual_modes_λ))
        axes[3, 1].set_title(f'Total residuals: {np.sqrt(np.sum(residual_modes_λ**2)):.4f} λ')
        
        act_pos_tot_line.set_ydata(act_pos_tot_λ)
        axes[2, 0].set_ylim(np.min(act_pos_tot_λ), np.max(act_pos_tot_λ))

        # Redraw plots
        fig.subplots_adjust(top=0.9)  # Moves everything slightly down
        fig.suptitle(f'Simulations -- Perfect WFS -- {anim_title} - Iteration {i + 1}')
        plt.draw()
        #plt.pause(0.1)
        
        # Capture current frame for GIF animation
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        img = Image.open(buf)
        images.append(img)

    plt.ioff()
    # plt.show()

    # Save animation
    images[0].save(os.path.join(anim_path, aim_name), save_all=True, append_images=images[1:], duration=10, loop=0)
    # images[0].save(os.path.join(anim_path, aim_name), save_all=True, append_images=images[1:], duration=300, loop=0)

    _base = os.path.splitext(os.path.basename(aim_name))[0]
    _fits_path = os.path.join(anim_path, f"residual_phase_lambda_cube_{_base}.fits")
    _hdr = fits.Header()
    _hdr["BUNIT"] = "lambda"
    _hdr["WFSWLNM"] = float(wavelength_wfs)
    fits.writeto(_fits_path, residual_phase_cube_λ, header=_hdr, overwrite=True)
    
    return strehl_ratios, residual_phase_stds