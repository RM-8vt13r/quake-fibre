"""
An optical fibre channel model base class for dual-polarisation transmission, based on the coarse-step method.
"""
from typing import override
import logging

import numpy as np
import scipy as sp
import netCDF4 as nc

from .fibre import Fibre
from .signal import Signal

logger = logging.getLogger()

class FibreCoarseStep(Fibre):
    """
    A class representing an optical fibre.
    Currently it models only polarisation-mode dispersion, using the coarse-step method.
    This model applies differential group delay and scrambles the state of polarisation in a completely random and distributed manner.
    Chromatic dispersion, the Kerr effect, attenuation, EDFA noise, and polarisation-dependent loss are neglected, and slow PMD drift are not implemented.
    External perturbations can be modelled as a change in differential phase or major birefringence axes orientations.
    """
    @override
    def _init_birefringence_fixed(self):
        """
        Initialise fixed differential group delays for the coarse-step method.
        """
        self.differential_group_delays = np.tile(
            # self.polarisation_mode_dispersion * np.sqrt(3 * np.pi * self.step_path.lengths / 8)[:, None], # Czegledi et al. (2016): Polarization-Mode Dispersion Aware Digital Backpropagation, Prola et al. (1997): PMD Emulators and Signal Distortion in 2.48-Gb/s IM-DD Lightwave Systems
            # (1, self.realisation_count)
            self.polarisation_mode_dispersion * np.sqrt(np.pi * self.step_path.lengths / 8)[:, None], # Czegledi et al. (2016): Polarization-Mode Dispersion Aware Digital Backpropagation, Prola et al. (1997): PMD Emulators and Signal Distortion in 2.48-Gb/s IM-DD Lightwave Systems
            (1, self.realisation_count)
        )
        self._init_scramblers()

    @override
    def _init_birefringence_random(self):
        """
        Initialise random Gaussian differential group delays for the coarse-step method.
        """
        self._init_birefringence_fixed()
        self.differential_group_delays = np.random.default_rng().normal(
            loc   = self.differential_group_delays,
            scale = self.differential_group_delays / 5
        )
        self._init_scramblers()

    @override
    def _init_scramblers(self):
        """
        Initialise random scramblers between fibre steps that perform a frequency-invariant scrambling of the state of polarisation.
        """
        # random_vectors = np.random.default_rng().normal(
        #    size = (self.step_path.edge_count, self.realisation_count, 4)
        # ) # Initialise [cos(theta), a * sin(theta)], Czegledi et al. (2016): Polarization Drift Channel Model for Coherent Fibre-Optic Systems
        # random_vectors /= np.linalg.norm(random_vectors, axis = -1)[..., None]

        # rotation_angles   = np.arccos(random_vectors[..., 0])
        # rotation_axes     = random_vectors[..., 1:] / np.sin(rotation_angles)[..., None]
        # self.scramblers   = sp.linalg.expm(-1j * rotation_angles[:, :, None, None] * np.einsum('sra,apq->srpq', rotation_axes, PAULI_VECTOR))
        self.major_angles = np.random.default_rng().uniform(
            low = -np.pi / 2,
            high = np.pi / 2,
            size = (self.step_path.edge_count, self.realisation_count)
        )
        self.differential_phase_shifts = np.random.default_rng().uniform(
            low = -np.pi,
            high = np.pi,
            size = (self.step_path.edge_count, self.realisation_count)
        )

    @override
    def _prepare_birefringence(self, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        In the coarse-step model, no preparation is necessary before applying birefringence.
        """
        return signal

    @override
    def _apply_half_birefringence(self, linear_exponent, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        In the coarse-step model, only the differential group delay is applied during each step.
        """
        birefringence_exponent = 0.25j * differential_group_delay * signal.frequency_angular * 1e-12 # [R, B, 1] * [F] = [R, B, F]. 0.25 because 1) we have two polarisations and 2) we apply only half the birefringence
        linear_exponent[:, :, :, 0] += birefringence_exponent
        linear_exponent[:, :, :, 1] -= birefringence_exponent
        return linear_exponent

    @override
    def _finalise_birefringence(self, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        In the coarse-step model, randomly scramble the SOP at the carrier frequency.
        In our case, we 1) uniformly scramble the major axes, and 2) uniformly scramble the differential phase shift.
        """
        signal = self._rotate_major_axes(signal, signal.xp.moveaxis(major_rotation_matrix, -2, -1))
        exponent = 0.5j * differential_phase_shift # [R, B, 1] * [F] = [R, B, F]. 0.5 because we have two polarisations
        # signal.samples_frequency *= signal.xp.exp([exponent, -exponent])[None, None, None]
        signal.samples_frequency[:, :, :, 0] *= signal.xp.exp(exponent)
        signal.samples_frequency[:, :, :, 1] *= signal.xp.exp(-exponent)
        signal = self._rotate_major_axes(signal, major_rotation_matrix)
        return signal

    @override
    def _apply_nonlinearity(self, signal, step_length):
        signal_power = signal.xp.linalg.norm(signal.samples_time, axis = -1)[:, :, :, None] ** 2
        signal.samples_time = signal.samples_time * signal.xp.exp(1j * 8 / 9 * self.nonlinearity * step_length * signal_power)
        return signal

    @override
    @property
    def propagation_model(self):
        return PropagationModel.COARSE
        