#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: muskanshinde
"""

from hcipy import *
import numpy as np
import os.path
from astropy.io import fits

 
def PyWFS_slopes(pupil_mask, image):
    
    """ This function takes as input the 'pupil_mask' which is a mask same 
    as the input pupil and 'image' which is the pupil images obtained after 
    the pyramid wavefront sensor.
    
    The function returns an array containing x and y slopes"""
    
    image = image.shaped
    sub_shape = image.grid.shape // 2

    I_a = image[:sub_shape[0], :sub_shape[1]]
    I_b = image[sub_shape[0]:(2 * sub_shape[0]), :sub_shape[1]]
    I_c = image[sub_shape[0]:(2 * sub_shape[0]), sub_shape[1]:(2 * sub_shape[1])]
    I_d = image[:sub_shape[0], sub_shape[1]:(2 * sub_shape[1])]

    norm = I_a + I_b + I_c + I_d
    inv_norm = np.zeros_like(norm)
    inv_norm[norm != 0] = 1 / norm[norm != 0] ###ToDo

    I_x = (I_a + I_b - I_c - I_d) * inv_norm
    I_y = (I_a - I_b - I_c + I_d) * inv_norm

    I_x = I_x.ravel()*pupil_mask
    #I_x = I_x[I_x>0]
    I_y = I_y.ravel()*pupil_mask
    #I_y = I_y[I_y>0]
    slope = np.concatenate((I_x, I_y))
    
    return slope



def PyWFS_phase_reconstruction_DM_push_pull(pup, lam_wfs, Act2Phs, basis, n_mode, phase_amp, deformable_mirror, 
                               pwfs, detector, image_ref, mask, reconstruction_matrix):
    
  
    #Actuator to mode matrix
    Act2Mod = Act2Phs @ np.linalg.pinv(basis)
    
    #array to store reconstructed phase ampli values
    reconstructed_phase_ampli = []
    
    for amp in phase_amp:
        
        # Creatig a wavefront at the input pupil 
        abbr_amp =  amp
        wf_abbr = Wavefront(pup * np.exp(1j*basis[n_mode]*abbr_amp), lam_wfs) #wavefront with aberration
        wf_abbr.total_power = 1

        # Propogate through deformable mirror
        deformable_mirror.flatten()
        wf_afer_dm = deformable_mirror.forward(wf_abbr)

        # Propagate through Py-WFS
        wf_after_pwfs = pwfs.forward(wf_afer_dm)

        # Read out WFS camera
        detector.integrate(wf_after_pwfs, 1)
        wfs_image = detector.read_out().astype('float')
        wfs_image = wfs_image * mask
        wfs_image /= np.sum(wfs_image)

        # Computing slopes
        diff_image = wfs_image - image_ref

        # Computed actuator positions
        comupted_act_pos = reconstruction_matrix @ diff_image
        ## compute act to modes matrix and multiply it by act positions to get the reconstructed mode phase.
        
        # Computed modes
        computed_modes = comupted_act_pos @ Act2Mod
        
        reconstructed_phase_ampli.append(computed_modes[n_mode])

        
    return(reconstructed_phase_ampli)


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
        reconstructed_phase_amplitudes.append(computed_modes[n_mode])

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
        reconstructed_phase_amplitudes.append(computed_modes[n_mode]/wavelength_wfs)

    return reconstructed_phase_amplitudes


def PyWFS_phasebasis_crosscorrelation(pupil, wavelength, basis, mode, phase_amp, camera, image_ref, mask, reconstruction_matrix,
                                      wfs, modulation=False, rmod=0, nmod=0, phasescreen=0):
    """
    Perform wavefront phase reconstruction using cross-correlation with a Py-WFS.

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
        List[np.ndarray]: A list containing the reconstructed phase amplitudes for different modes.
    """
    # Array to store reconstructed phase amplitude values
    reconstructed_phase_amplitudes = []

    # Number of modes
    num_modes = basis.shape[0]

    for n_mode in range(num_modes):
        # Creating a wavefront at the input pupil with phase aberration
        wf_abbr = Wavefront(pupil * np.exp(1j * basis[n_mode] * phase_amp)* np.exp(1j*phasescreen), wavelength)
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

        # Store amplitude of reconstructed mode in reconstructed_phase_amplitudes list
        reconstructed_phase_amplitudes.append(computed_modes[mode])

    return reconstructed_phase_amplitudes


def Nsided_pyramid_spatial_filter(N, b, size):
    """
    Compute the spatial filter H(u,v) for an N-sided prism.
    
    Formula:
    From Byron Engler et al 2018 (A Digital Prism Wavefront Sensor for Ground-based Astronomical Image Correction):
    H(u,v) = \exp\left(jb\frac{\max\{\hat{k_1} \cdot \vec{g}, \dots , \hat{k_N} \cdot \vec{g}\}}{\sin(\pi/N)}\right)
    where (u,v) are points in the focal plane;
    \hat{k_N} is a unit direction vector in the (u, v) plane;
    \vec{g} is a vector pointing from the origin of the spatial filter to a point F (u, v);
    b is the slope of the prism face.

    Parameters:
        N (int): Number of faces on the prism.
        b (float): Slope of the prism face.
        size (int): Size of the spatial filter (assumed to be square).

    Returns:
        ndarray: 2D array representing the spatial filter H(u,v).
    """
    # Initialize spatial filter array
    H = np.zeros((size, size))

    # Generate unit direction vectors for each face
    directions = []
    for i in range(N):
        if N == 3:  # Special case when N is 3
            rotation_angle = np.pi/2 #0 when one pupil is on top and two at the bottom
            theta = rotation_angle + 2 * np.pi * i / N # theta = np.pi / 2 + 2 * np.pi * i / N
            #print('rotation angle', rotation_angle)
        else:
            theta = np.pi / 4 + 2 * np.pi * i / N
        directions.append([np.cos(theta), np.sin(theta), 0]) 

    # Compute H(u,v) for each point in the spatial filter
    for u in range(size):
        for v in range(size):
            # Compute vector g from origin to point F(u,v)
            g = np.array([u - size // 2, v - size // 2, 0])

            # Compute dot products with each direction vector and take the maximum
            max_dot_product = max(np.dot(direction, g) for direction in directions)

            # Assign maximum dot product to H(u,v)
            H[u, v] = b * max_dot_product / np.sin(np.pi / N)

    return H


class NsidedPyramidWavefrontSensorOptics(WavefrontSensorOptics):
    '''The optical elements for a N-sided pyramid wavefront sensor.
    
    Parameters
    ----------
    input_grid : Grid
        The grid on which the input wavefront is defined.
    output_grid : Grid
        The grid on which the output wavefront is defined.
    separation : scalar
        The separation between the pupils. The default takes the input grid extent as separation.
    pupil_diameter : scalar
        The diameter of the aperture.
    wavelength_0 : scalar
        The reference wavelength that determines the physical scales.
    q : scalar
        The focal plane oversampling coefficient. The default uses the minimal required sampling.
    num_airy : scalar
        The radius of the focal plane spatial filter in units of lambda/D at the reference wavelength.
    refractive_index : callable
        A callable that returns the refractive index as function of wavelength.
        The default is a refractive index of 1.5.
    num_sides : int
        The number of sides of the pyramid.
    '''
    def __init__(self, input_grid, output_grid, num_sides, separation=None, pupil_diameter=None, wavelength_0=1, q=None, num_airy=None, refractive_index=lambda x: 1.5):
        if not input_grid.is_regular:
            raise ValueError('The input grid must be a regular grid.')

        self.input_grid = input_grid
        self.output_grid = output_grid

        if pupil_diameter is None:
            pupil_diameter = np.max(input_grid.delta * input_grid.shape)

        if separation is None:
            separation = pupil_diameter

        # Create the intermediate focal grid
        # Oversampling is necessary to see all frequencies in the output wavefront sensor plane
        # and we require at least 2 pixels per spatial resolution element for the default case.
        qmin = max((output_grid.delta * output_grid.dims) / (input_grid.delta * input_grid.dims))
        qmin = np.ceil(max(qmin, 2))

        if q is None:
            q = qmin
        elif q < qmin:
            raise ValueError('The requested focal plane sampling is too low to sufficiently sample the wavefront sensor output.')

        if num_airy is None:
            self.num_airy = np.max(input_grid.shape) / 4
        else:
            self.num_airy = num_airy

        num_pixels = 2 * int(self.num_airy * q)
        spatial_resolution = wavelength_0 / pupil_diameter
        self.focal_grid = make_pupil_grid(num_pixels, 2 * spatial_resolution * self.num_airy)

        # Make all the optical elements
        self.spatial_filter = Apodizer(make_circular_aperture(2 * self.num_airy * wavelength_0 / pupil_diameter)(self.focal_grid))
        #b=1.75e-08
        pyramid_surface = -separation / (2 * (refractive_index(wavelength_0) - 1)) * Nsided_pyramid_spatial_filter(N=num_sides, b=1.75e-08, size=self.focal_grid.shape[0]).flatten()
        self.pyramid = SurfaceApodizer(Field(pyramid_surface, self.focal_grid), refractive_index)

        # Make the propagators
        self.pupil_to_focal = FraunhoferPropagator(input_grid, self.focal_grid)
        self.focal_to_pupil = FraunhoferPropagator(self.focal_grid, self.output_grid)

    def forward(self, wavefront):
        '''Propagates a wavefront through the pyramid wavefront sensor.

        Parameters
        ----------
        wavefront : Wavefront
            The input wavefront that will propagate through the system.

        Returns
        -------
        wf_wfs : Wavefront
            The output wavefront.
        '''
        self.wf_focus = self.pupil_to_focal.forward(wavefront)
        wf_pyramid = self.pyramid.forward(self.spatial_filter.forward(self.wf_focus))
        wf_wfs = self.focal_to_pupil.forward(wf_pyramid)

        return wf_wfs

    def backward(self, wavefront):
        '''Propagates a wavefront backwards through the pyramid wavefront sensor.

        Parameters
        ----------
        wavefront : Wavefront
            The input wavefront that will propagate through the system.

        Returns
        -------
        wf_pupil : Wavefront
            The output wavefront.
        '''
        wf_focus = self.focal_to_pupil.backward(wavefront)
        wf_pyramid = self.pyramid.backward(self.spatial_filter.backward(wf_focus))
        wf_pupil = self.pupil_to_focal.backward(wf_pyramid)

        return wf_pupil
    
    
    
