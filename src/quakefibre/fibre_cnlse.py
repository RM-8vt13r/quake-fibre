"""
An optical fibre channel model base class for dual-polarisation transmission, based on the split-step method for the coupled nonlinear Schrödinger equation.
"""
from typing import override
import logging

import numpy as np
import netCDF4 as nc

from .fibre import Fibre
from .signal import Signal
from .perturbation import Perturbation
from .utilities import rotation_matrix
from .constants import Device

logger = logging.getLogger()

class FibreCNLSE(Fibre):
    """
    A class representing an optical fibre.
    Currently it models only polarisation-mode dispersion, using the split-step coupled nonlinear Schrödinger equation from Marcuse et al. (1997).
    This method models the rotation of the major birefringence axes over a step length much shorter than the correlation length.
    Each step, the major birefringence axes are rotated to the local preference, differential phase is added, and the SOP is rotated back to the global reference frame.
    External perturbations can be modelled as a change in birefringence or major birefringence axes orientations.
    """
    @override
    def _init_birefringence_fixed(self):
        """
        Initialise fixed birefringences and a random walk for the major birefringence angles for the split-step method, using the fixed modulus model.
        """
        self.differential_phase_shifts = np.tile(2 * np.pi / self.beat_length * self.step_path.lengths[:, None], (1, self.realisation_count))
        self.differential_group_delays = np.tile(self.polarisation_mode_dispersion / np.sqrt(2 * self.correlation_length) * self.step_path.lengths[:, None], (1, self.realisation_count))

        first_major_angle = 0
        noise = np.random.default_rng().normal(size = (self.step_path.edge_count, self.realisation_count))
        major_angle_steps = np.sqrt(self.step_path.lengths / (2 * self.correlation_length))[:, None] * noise
        self.major_angles = np.cumsum(major_angle_steps, axis = 0)
    
    @override
    def _init_birefringence_random(self):
        """
        Initialise random birefringences and major birefringence angles for the split-step method using the random modulus model (a Langevin process).
        """
        # Initialise differential phase shift and major birefringence angles jointly
        noise_x = np.random.default_rng().normal(size = (self.step_path.edge_count, self.realisation_count))
        phase_steps_x = np.sqrt(2 * np.pi ** 2 * (np.exp(2 * self.step_path.lengths / self.correlation_length) - 1) * self.step_path.lengths ** 2 / self.beat_length ** 2)[:, None] * noise_x
        phases_x = np.cumsum(phase_steps_x, axis = 0)
        phases_x[1:] = phases_x[1:] / np.exp(self.step_path.lengths[1:] / self.correlation_length)[:, None]

        noise_y = np.random.default_rng().normal(size = (self.step_path.edge_count, self.realisation_count))
        phase_steps_y = np.sqrt(2 * np.pi ** 2 * (np.exp(2 * self.step_path.lengths / self.correlation_length) - 1) * self.step_path.lengths ** 2 / self.beat_length ** 2)[:, None] * noise_y
        phases_y = np.cumsum(phase_steps_y, axis = 0)
        phases_y[1:] = phases_y[1:] / np.exp(self.step_path.lengths[1:] / self.correlation_length)[:, None]

        self.differential_phase_shifts = np.sqrt(phases_x ** 2 + phases_y ** 2)
        self.major_angles = np.arctan2(phases_y, phases_x) / 2

        # Initialise differential group delay
        noise = np.random.default_rng().normal(size = (self.step_path.edge_count, self.realisation_count))
        self.differential_group_delays = np.sqrt(self.polarisation_mode_dispersion ** 2 * self.step_path.lengths ** 3 / (2 * self.correlation_length ** 2 * (np.exp(-self.step_path.lengths / self.correlation_length) + self.step_path.lengths / self.correlation_length - 1)))[:, None] * noise

    @override
    def _prepare_birefringence(self, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        signal = self._rotate_major_axes(signal, signal.xp.moveaxis(major_rotation_matrix, -2, -1))
        return signal

    @override
    def _apply_half_birefringence(self, linear_exponent, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        birefringence_exponent = 0.25j * (differential_phase_shift + differential_group_delay * signal.frequency_angular * 1e-12) # [R, B, 1] * [F] = [R, B, F]. 0.25 because 1) we have two polarisations and 2) we apply only half the birefringence
        linear_exponent[:, :, :, 0] += birefringence_exponent
        linear_exponent[:, :, :, 1] -= birefringence_exponent
        return linear_exponent

    @override
    def _finalise_birefringence(self, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        signal = self._rotate_major_axes(signal, major_rotation_matrix)
        return signal

    @override
    def _apply_nonlinearity(self, signal, step_length):
        # logger.error("Fibre nonlinearity is an ad-hoc implementation and cannot be assumed to be correct")

        signal_power = signal.xp.linalg.norm(signal.samples_time, axis = -1)[:, :, :, None, None] ** 2

        signal_rotator = -1/3 * signal.xp.einsum(
            'rbsp,pq,rbsq->rbs',
            signal.samples_time.conjugate(),
            PAULI_3 if signal.device == Device.CPU else PAULI_3_CUDA,
            signal.samples_time,
            optimize = True
        )[:, :, :, None, None] * -(PAULI_3 if signal.device == Device.CPU else PAULI_3_CUDA) # -PAULI_3 takes the tranpose, which makes einsum more efficient later
        
        nonlinearity_operator = signal.xp.exp(1j * self.nonlinearity * (signal_power + signal_rotator) * step_length) # Eq. 2 in Marcuse et al. (1997), Eq. 5 in Menyuk et al. (1987). ??? kerr parameter is halved in Menyuk et al. but not in Marcuse et al.?
        
        signal.samples_time = signal.xp.einsum(
            'rbsqp,rbsq->rbsp',
            nonlinearity_operator, # Remember, this is already transposed
            signal.samples_time,
            optimize = True
        )

        return signal

    @override
    @property
    def propagation_model(self):
        return PropagationModel.FINE
        