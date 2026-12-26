"""
An optical fibre channel model base class for dual-polarisation transmission.
"""

from configparser import ConfigParser
import json
import logging
import sys
from abc import ABC, abstractmethod
from requests import HTTPError, ConnectionError, Timeout
import time

from tqdm import tqdm
import numpy as np
import scipy as sp
try:
    import cupy as cp
except:
    pass
import netCDF4 as nc
import obspy as op
import refractiveindex

from .constants import Device, Domain, Dimension, ModulusModel, Gain
from .utilities import dB2linear, exponential_backoff, rotation_matrix
from .signal import Signal
from .perturbation import Perturbation
from .path import Path
from .dataset import create_attributes, create_dimensions, create_groups, create_variables, write_variable, read_variable, get_dataset

logger = logging.getLogger()

class Fibre(ABC):
    """
    A base class representing an optical fibre.
    Currently it models only polarisation-mode dispersion using one of two methods:
    - the coarse-step method, which applies differential group delay and scrambles the state of polarisation in a random and distributed manner.
    - Marcuse's method, which was derived directly from the coupled nonlinear Schrödinger equation.
    Chromatic dispersion, the Kerr effect, attenuation, EDFA noise, and polarisation-dependent loss are neglected, and slow polarisation mode dispersion drift are not implemented.
    External perturbations can be modelled as a change in differential phase or major birefringence axes orientations.
    """
    def __init__(self, parameters: ConfigParser, timeout_initial = None, timeout_maximum = None):
        """
        Instantiate multiple fibre channels for simultaneous propagation.

        Required and optional entries in parameters['FIBRE']:
        - correlation_length [float]:           Correlation length in km.
        - beat_length [float]:                  Beat length in km.
        - span_length [float]:                  Fibre span length in km, after which an amplifier is added.
        - steps_per_span [int]:                 Number of split-step steps per fibre span.
        - path_coordinates [list]:              (Optional) If section_count is not defined, list of coordinates (longitude, latitude) along the fibre path.
        - span_count [int]:                     (Optional) If path_coordinates is not defined, number of fibre spans.
        - chromatic_dispersion [float]:         Chromatic dispersion parameter in ps^2/km.
        - nonlinearity [float]:                 Nonlinearity parameter in  1 / (W km).
        - attenuation [float]:                  Attenuation in dB / km.
        - noise_figure [float]:                 Amplifier noise figure in dB.
        - polarisation_mode_dispersion [float]: Average accumulated differential group delay in ps/(km ^ 0.5); If 0, turns off major axes rotations as well.
        - realisation_count [int]:              Number of fibre realisations with different distributed polarisation mode dispersion.
        - photoelasticity [float]:              Fibre photoelasticity.
        - modulus_model [str]:                  Method (FIXED or RANDOM) to generate polarisation mode dispersion realisations.
        
        Other inputs:
        - timeout_initial [float]: time in seconds to wait initially if requesting the refractive index database fails, before trying again
        - timeout_maximum [float]: maximum waiting time in seconds that can be reached by doubling timeout_initial repeatedly
        """
        logger.info("Creating fibre")

        assert 'FIBRE' in parameters, f"Parameters are missing section 'FIBRE'."
        for field in (
                'correlation_length',
                'beat_length',
                'span_length',
                'steps_per_span',
                'chromatic_dispersion',
                'nonlinearity',
                'attenuation',
                'noise_figure',
                'polarisation_mode_dispersion',
                'realisation_count',
                'photoelasticity',
                'modulus_model'
            ):
            assert field in parameters['FIBRE'], f"'{field}' is missing from parameters section 'FIBRE'."
        
        self._correlation_length           = parameters.getfloat('FIBRE', 'correlation_length')
        self._beat_length                  = parameters.getfloat('FIBRE', 'beat_length')
        self._span_length                  = parameters.getfloat('FIBRE', 'span_length')
        self._steps_per_span               = parameters.getint('FIBRE', 'steps_per_span')
        self._chromatic_dispersion         = parameters.getfloat('FIBRE', 'chromatic_dispersion')
        self._nonlinearity                 = parameters.getfloat('FIBRE', 'nonlinearity')
        self._attenuation_dB               = parameters.getfloat('FIBRE', 'attenuation')
        try:
            self._noise_figure_dB          = parameters.getfloat('FIBRE', 'noise_figure')
        except:
            assert parameters.get('FIBRE', 'noise_figure').lower() == 'none', f"noise_figure must be a float or 'None', but was {parameters.get('FIBRE', 'noise_figure')}"
            self._noise_figure_dB          = None
        self._polarisation_mode_dispersion = parameters.getfloat('FIBRE', 'polarisation_mode_dispersion')
        self._realisation_count            = int(parameters.getfloat('FIBRE', 'realisation_count'))
        self._photoelasticity              = parameters.getfloat('FIBRE', 'photoelasticity')
        self._modulus_model                = ModulusModel[parameters.get('FIBRE', 'modulus_model')]
        self._material                     = exponential_backoff(
                refractiveindex.RefractiveIndexMaterial,
                {'shelf': 'glass', 'book': 'fused_silica', 'page': 'Malitson'},
                timeout_initial,
                timeout_maximum,
                (HTTPError, ConnectionError, Timeout),
                "Refractive index database request failed; waiting {} seconds before trying again"
            )

        for field in (
                '_correlation_length',
                '_beat_length',
                '_span_length',
                '_steps_per_span',
                '_realisation_count',
            ):
            assert getattr(self, field) > 0, f"{field} must be >0, but was {field}"
            
        assert self._attenuation_dB >= 0, f"attenuation_dB must be >= 0, but was {self._attenuation_dB}"
        assert self._noise_figure_dB is None or self._noise_figure_dB >= 0, f"noise_figure_dB must be None or >= 0, but was {self._noise_figure_dB}"
        
        if 'path_coordinates' in parameters['FIBRE']:
            self._path = Path(
                    *np.array(json.loads(parameters.get('FIBRE', 'path_coordinates')), dtype = float).T
                )
            self._span_count = None

        else:
            self._path       = None
            self._span_count = parameters.getint('FIBRE', 'span_count')

        self._init_path()
        self._init_birefringence()

    def _init_path(self):
        """
        Initialise fibre- and step path information.
        """
        logger.info("Generating fibre path")
        if self._path is not None:
            self._span_path = self.path.interpolated(self._span_length)

        else:
            self._span_path = Path(lengths = np.full(
                    shape      = (self._span_count,),
                    fill_value = self._span_length,
                    dtype      = float
                ))

        step_coordinates_or_lengths = []
        step_gains_dB = []
        step_length = self._span_length / self.steps_per_span

        for span in self.span_path:
            span_step_path = span.interpolated(step_length)
            try:
                step_coordinates_or_lengths.append(span_step_path.coordinates[:-1])
            except:
                step_coordinates_or_lengths.append(span_step_path.lengths)
        
            step_gains_dB.extend([0,] * (span_step_path.edge_count - 1) + [self.attenuation_dB * span.length])

        try:
            step_coordinates_or_lengths.append(span_step_path.coordinates[-1, None])
            step_coordinates = np.concatenate(step_coordinates_or_lengths, axis = 0)
            self._step_path = Path(*step_coordinates.T)
        except:
            step_lengths = np.concatenate(step_coordinates_or_lengths, axis = 0)
            self._step_path = Path(lengths = step_lengths)
        
        self._step_gains_dB = np.array(step_gains_dB)

    def _init_birefringence(self):
        """
        Generate differential phase shifts, group delays, and major axes orientations or scramblers.
        """
        if self.polarisation_mode_dispersion != 0.:
            logger.info("Generating fibre birefringence realisations")
            match self.modulus_model:
                case ModulusModel.FIXED:  self._init_birefringence_fixed()
                case ModulusModel.RANDOM: self._init_birefringence_random()
                case _: raise AssertionError(f"modulus_model must be ModulusModel.FIXED or ModulusModel.RANDOM, but was {self.modulus_model}")

    @abstractmethod
    def _init_birefringence_fixed(self):
        """
        Initialise birefringences with equal moduli, e.g. using the fixed modulus model.
        """

    @abstractmethod
    def _init_birefringence_random(self):
        """
        Initialise birefringences with random moduli, e.g. using the random modulus model.
        """

    def __call__(self,
            signal: Signal,
            transmission_start_times: (float, np.ndarray) = 0,
            perturbations: (Perturbation, list) = [],
            step_start: int = None,
            step_stop: int = None
        ) -> Signal:
        """
        Make fibre instances callable; see propagate()
        """
        return self.propagate(signal, transmission_start_times, perturbations, step_start, step_stop)

    def propagate(self,
            signal: Signal,
            transmission_start_times: (float, np.ndarray) = 0,
            perturbations: (Perturbation, list) = [],
            step_start: int = None,
            step_stop: int = None
        ) -> Signal:
        """
        Propagate a dual-polarisation signal envelope through the (possibly perturbed) optical fibre.
        
        Inputs:
        - signal [Signal]: the signal or transposed Jones matrix to propagate through the channel, shape [R,B,S,P] with number of realisations R or R = 1, batch size B, sample count S and principal polarisations P = 2, OR shape [R, S, P, P] where the last two axes contain Jones transfer matrices.
        - transmission_start_times [float, np.ndarray]: timestamp(s) at which the signal transmission(s) begins in s, relative to the start time of a perturbation. If not a float, shape [T,].
        - perturbations [Perturbation, list]: Model these perturbations during signal transmission, in order of appearance. All birefringence scaling is applied before addition.
        - step_start [int]: Index of the first fibre step to model. If None, defaults to 0.
        - step_stop [int]: Index of the first fibre step not to model. If None, defaults to self.step_path.edge_count

        Outputs:
        - [Signal]: the output signal or transposed Jones matrix, same shape as signal
        """
        if step_start is None:
            step_start = 0
        assert isinstance(step_start, (int, np.integer)), f"step_start must be an int, but was a {type(step_start)}"
        assert step_start >= 0, f"step_start must be >= 0, but was {step_start}"
        assert step_start < self.step_path.edge_count, f"step_start must be < self.step_path.edge_count ({self.step_path.edge_count}), but was {step_start}"

        if step_stop is None:
            step_stop = self.step_path.edge_count
        assert isinstance(step_stop, (int, np.integer)), f"step_stop must be an int, but was a {type(step_stop)}"
        assert step_start is None or step_stop > step_start, f"step_stop must be > step_start ({step_start}), but was {step_stop}"
        if step_stop > self.step_path.edge_count:
            logger.warning(f"step_stop {step_stop} is larger than the number of fibre steps {self.step_path.edge_count}")

        signal                   = self._prepare_signal(signal)
        transmission_start_times = self._prepare_transmission_start_times(signal, transmission_start_times)
        perturbations            = self._prepare_perturbations(signal, perturbations)
        steps_iterable           = self._prepare_steps_iterable(signal, perturbations, step_start, step_stop)
        group_velocity           = self._prepare_group_velocity(signal)
        noise_figure_linear      = self.noise_figure_linear # Prevent recalculation at every step
        
        linear_exponent = signal.xp.zeros(shape = (self.realisation_count, max(len(transmission_start_times), signal.shape[1]), *signal.shape[2:]), dtype = complex) # [R, B, S, P]

        for step_index, (step_length, step_gain_linear, step_centre_position, differential_group_delay, differential_phase_shift, major_rotation_matrix) in enumerate(steps_iterable):
            linear_exponent[:] = 0

            if self.chromatic_dispersion != 0.:
                linear_exponent = self._apply_chromatic_dispersion(linear_exponent, signal, step_length / 2)

            if self.polarisation_mode_dispersion != 0.:
                if len(perturbations):
                    perturbations_sample_masks, perturbations_sample_indices = self._step_perturbations_indices(signal, perturbations, transmission_start_times, step_centre_position, group_velocity)
                    differential_group_delay, differential_phase_shift, major_rotation_matrix = self._perturb_birefringence_quantities(signal, step_index, perturbations, perturbations_sample_masks, perturbations_sample_indices, differential_group_delay, differential_phase_shift, major_rotation_matrix)
                
                signal = self._prepare_birefringence(signal, differential_group_delay, differential_phase_shift, major_rotation_matrix)
                linear_exponent = self._apply_half_birefringence(linear_exponent, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix)

            if self.nonlinearity != 0.:
                signal = self._apply_linear_exponent(linear_exponent, signal) # Apply half the linear effects in the frequency domain
                linear_exponent[:] = 0 # Re-initialise exponent to zeros
                signal = self._apply_nonlinearity(signal, step_length) # Apply the nonlinear effects in the time domain

            if self.attenuation_dB != 0.:               linear_exponent = self._apply_attenuation(linear_exponent, step_length)
            if self.chromatic_dispersion != 0.:         linear_exponent = self._apply_chromatic_dispersion(linear_exponent, signal, step_length / 2)
            if self.polarisation_mode_dispersion != 0.: linear_exponent = self._apply_half_birefringence(linear_exponent, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix)

            signal = self._apply_linear_exponent(linear_exponent, signal) # Apply the remaining linear effects in the frequency domain

            if self.polarisation_mode_dispersion != 0.:
                signal = self._finalise_birefringence(signal, differential_group_delay, differential_phase_shift, major_rotation_matrix)

            signal = self._apply_gain(signal, step_gain_linear, noise_figure_linear)

        return signal

    def Jones(self,
            sample_rate: float = None,
            sample_count: int = 1,
            carrier_wavelength: float = 1550.,
            device: Device = Device.CPU,
            signal: Signal = None,
            transmission_start_times: (float, np.ndarray) = 0,
            perturbations: (Perturbation, list) = [],
            step_start: int = None,
            step_stop: int = None
        ) -> np.ndarray:
        """
        Calculate the fibre Jones matrix.
        The matrix will exclude any noise or nonlinear effects.
        Internally, this function builds a frequency-dependent signal and calls propagate(), after which a frequency-dependent Jones matrix is constructed from the result.

        Inputs:
        - sample_rate [float]: sample rate in samples per second of the internally used Signal.
        - sample_count [int]: number of frequencies at which to evaluate the Jones matrix. This will result in sample_count frequencies uniformly spaced in the open interval [-sample_rate/2, sample_rate/2)
        - carrier_wavelength [float]: carrier wavelength in nm
        - device [Device]: Device on which to perform the calculations.
        - signal [Signal]: if not None, use the sample_rate, sample_count, carrier_wavelength and device from this signal instead
        - transmission_start_times [float, np.ndarray]: timestamp(s) at which the signal transmission(s) begins in s, relative to the start time of a perturbation. If not a float, shape [T,].
        - perturbations [Perturbation, list]: Model these perturbations during signal transmission, in order of appearance. All birefringence scaling is applied before addition.
        - step_start [int]: Index of the first fibre step to model. If None, defaults to 0.
        - step_stop [int]: Index of the first fibre step not to model. If None, defaults to self.step_path.edge_count
        
        Outputs:
        - [Signal]: the Jones matrices, shape [R,T,S,2,2] where R is the fibre realisation count, S the sample_count, and the last two axes contain the matrices
        """
        assert self.nonlinearity == 0., f"Jones matrices can only be calculated for linear fibres, but the nonlinearity coefficient was {self.nonlinearity} != 0."

        if signal is not None:
            sample_rate        = signal.sample_rate
            sample_count       = signal.sample_count
            carrier_wavelength = signal.carrier_wavelength
            device = signal.device

        assert sample_count == 1 or (sample_rate is not None and sample_rate > 0), f"sample_rate must be > 0, but was {sample_rate}"
        assert sample_count >= 1, f"sample_count must be >= 1, but was {sample_count}"

        # Propagate a fully x-polarised sinusoid at every frequency with amplitude 1
        probe_samples_frequency = np.full(shape = (1, 1, sample_count, 2), fill_value = [1, 0], dtype = complex)
        probe_signal = Signal(
            samples = probe_samples_frequency,
            sample_rate = sample_rate,
            domain = Domain.FREQUENCY,
            carrier_wavelength = carrier_wavelength
        )
        probe_signal.to_device(device)

        probed_signal = self.propagate(probe_signal, transmission_start_times, perturbations, step_start, step_stop)

        # Build a Jones matrix from this signal
        Jones_columns_1 = probed_signal.samples_frequency
        # Given the SU(2) structure of the Jones matrix, reconstruct the second Jones column from the first
        Jones_columns_2 = probed_signal.samples_frequency
        Jones_columns_2 = probed_signal.xp.flip(Jones_columns_2, axis = -1)
        Jones_columns_2 = probed_signal.xp.conjugate(Jones_columns_2)
        Jones_columns_2[..., 0] = -Jones_columns_2[..., 0]
        Jones_matrices = Signal(
            samples = probed_signal.xp.stack([Jones_columns_1, Jones_columns_2], axis = -1),
            sample_rate = sample_rate,
            sample_axis = -3,
            domain = Domain.FREQUENCY,
            carrier_wavelength = carrier_wavelength
        )

        return Jones_matrices

    def propagate_and_save(self,
            dataset_signals: (nc.Dataset, str, list),
            transmission_start_times: (float, np.ndarray) = 0,
            dataset_perturbations: (nc.Dataset, str, list) = [],
            groups_perturbations: (str, list, tuple) = [],
            strain_multipliers: (float, list) = 1.,
            # step_start: int = None,
            # step_stop: int = None,
            device: Device = Device.CPU,
            timeout_initial: float = None,
            timeout_maximum: float = None,
            step_batch_size: int = None,
            save_intermediate: bool = False,
            compression: str = 'zlib',
            compression_level: int = 4
        ):
        """
        Call propagate() and save the results to disk.
        Eventual perturbations must be on disk as well.
        Allows spatially batched calls, loading one piece of fibre at a time to save memory.

        Inputs:
        - dataset_signals [nc.Dataset, str]: Dataset(s) with the signal(s) to propagate through the channel, shape [D,] where D is the number of datasets, each signal has shape [R,B,S,P] with number of realisations R or R = 1, batch size B, sample count S and principal polarisations P = 2. Propagation results will overwrite this Dataset's contents.
        - transmission_start_times [float, np.ndarray]: timestamp(s) at which the signal transmission(s) begins in s, relative to the start time of a perturbation. If not a float, shape [T,].
        - dataset_perturbations [nc.Dataset, str, list]: Model these perturbations during signal transmission, in order of appearance. Shape [P,], where P is the number of Perturbations. All birefringence scaling is applied before addition. nc.Datasets are used directly, strs are paths to .nc files.
        - groups_perturbations [str, list, tuple]: For each element in dataset_perturbations, the name of the group in which the perturbation is stored, shape [P,].
        - strain_multipliers [float, list]: Multiply perturbation strains with these values. If a scalar, all perturbation strains are multiplied by this value. If a list, tuple or array of shape [D, P], each perturbation in perturbations is multiplied by the corresponding multiplier for the corresponding signal dataset.
        - device [Device]: Device on which to run the simulation (Device.CPU or Device.CUDA)
        - timeout_initial [float]: If access to a disk resource is denied, wait S seconds before trying again. S starts as timeout_initial and doubles at each denial.
        - timeout_maximum [float]: Maximum time to wait for a locked resource until trying again
        - step_batch_size [int]: How many fibre steps to load into memory at a time
        - save_intermediate [bool]: If True, save the intermediate result after every fibre piece. Each fibre piece's output overwrites the previous intermediate result.
        - compression [str]: NetCDF4 compression algorithm to use
        - compression_level [int]: NetCDF4 compression strength to use (1 = fast, large file, 9 = slow, small file)
        """
        #- step_start [int]: Index of the first fibre step to model. If None, defaults to 0.
        #- step_stop [int]: Index of the first fibre step not to model. If None, defaults to self.step_path.edge_count
        if not isinstance(dataset_signals, (list, tuple)):
            dataset_signals = [dataset_signals]
        for dataset_index, dataset_signal in enumerate(dataset_signals):
            assert isinstance(dataset_signal, (nc.Dataset, str)), f"dataset_signals must contain Datasets or strs, but contained a {type(dataset_signal)} at index {dataset_index}"

        if not isinstance(dataset_perturbations, (list, tuple)):
            dataset_perturbations = [dataset_perturbations]
        for perturbation_index, dataset_perturbation in enumerate(dataset_perturbations):
            assert isinstance(dataset_perturbation, (nc.Dataset, str)), f"Each element of dataset_perturbations must be a Dataset or str, but index {perturbation_index} contained a {type(dataset_perturbation)}"

        if not isinstance(groups_perturbations, (list, tuple)):
            groups_perturbations = [groups_perturbations]
        for perturbation_index, group_perturbation in enumerate(groups_perturbations):
            assert isinstance(group_perturbation, str), f"Each element of dataset_perturbations must be a str, but index {perturbation_index} contained a {type(group_perturbation)}"

        assert len(groups_perturbations) == len(dataset_perturbations), f"dataset_perturbations and groups_perturbations must have equal lengths, but had lengths {len(dataset_perturbations)} and {len(groups_perturbations)}"

        if not isinstance(strain_multipliers, (list, tuple, np.ndarray, cp.ndarray)):
            strain_multipliers = [strain_multipliers] * len(dataset_signals)
        assert len(strain_multipliers) == len(dataset_signals), f"strain_multipliers and dataset_signals must have the same lengths, but had lengths {len(strain_multipliers)} and {len(dataset_signals)}"
        for signal_index, signal_strain_multiplier in enumerate(strain_multipliers):
            if not isinstance(signal_strain_multiplier, (list, tuple, np.ndarray, cp.ndarray)):
                strain_multipliers[signal_index] = [signal_strain_multiplier] * len(dataset_perturbations)
                signal_strain_multiplier = strain_multipliers[signal_index]
            assert len(signal_strain_multiplier) == len(dataset_perturbations), f"All elements of strain_multipliers must have the same length as dataset_perturbations but the strain_multiplier at index {signal_index} had length {len(signal_strain_multiplier)} whereas dataset_perturbations has length {len(dataset_perturbations)}"
            for strain_multiplier_index, strain_multiplier in enumerate(signal_strain_multiplier):
                assert isinstance(strain_multiplier, (int, np.integer, float, np.floating)), f"strain_multipliers must contain floats, but index {signal_index}, {strain_multiplier_index} contained a {type(strain_multiplier)}"

        if step_batch_size is None:
            step_batch_size = self.step_path.edge_count

        logger.info("Starting signal propagation")
        
        signals = [None] * len(dataset_signals)
        start_time = time.time()

        piece_count = int(np.ceil(self.step_path.edge_count / step_batch_size))
        for piece_index in range(piece_count):
            piece_start_time = time.time()

            for signal_index, dataset_signal in enumerate(dataset_signals):
                signal = signals[signal_index]

                # Indices of the fibre steps in this piece
                piece_step_start = piece_index * step_batch_size
                piece_step_stop  = min(piece_step_start + step_batch_size, self.step_path.edge_count)

                # Check if the Signal was already propagated through this piece
                if signal is None:
                    dataset_path, dataset = get_dataset(dataset_signal, 'r', timeout_initial, timeout_maximum)
                    if 'step_stop' not in dataset.ncattrs() or ('step_stop' in dataset.ncattrs() and dataset.getncattr('step_stop') >= piece_step_start and dataset.getncattr('step_stop') < piece_step_stop):
                        if 'step_stop' in dataset.ncattrs():
                            piece_step_start = dataset.getncattr('step_stop')
                        
                        logger.info(f"Propagating signal {signal_index + 1} of {len(dataset_signals)} from fibre step {piece_step_start + 1} of {self.step_path.edge_count}")
                        logger.info(f"Loading input signal from dataset {signal_index + 1} of {len(dataset_signals)}")
                        signal = Signal.load(dataset)
                        if dataset_path:
                            dataset.close()
                    
                    else:
                        logger.info(f"Signal {signal_index + 1} of {len(dataset_signals)} was already propagated through fibre steps {piece_step_start + 1}-{piece_step_stop}, skipping..")
                        # transmission_start_times += self.step_path[piece_step_start:piece_step_stop].length / self.group_velocity(dataset.getncattr('carrier_wavelength'))
                        if dataset_path:
                            dataset.close()
                        continue

                # Path of this fibre piece
                piece_step_path  = self.step_path[piece_step_start:piece_step_stop]

                # Load and scale perturbations
                logger.info(f"Loading and interpolating perturbations for signal {signal_index + 1} of {len(dataset_signals)}")
                piece_perturbations = []
                for perturbation_index, (dataset_perturbation, group_perturbation) in enumerate(zip(dataset_perturbations, groups_perturbations)):
                    dataset_path, dataset   = get_dataset(dataset_perturbation, 'r', timeout_initial, timeout_maximum)
                    perturbation_path       = Path.load(dataset.groups[group_perturbation].groups['path'])
                    try:               perturbation_step_start = np.argwhere(perturbation_path.positions <= self.step_path.positions[piece_step_start])[-1, 0]
                    except IndexError: perturbation_step_start = 0
                    try:               perturbation_step_stop  = np.argwhere(perturbation_path.positions >  self.step_path.positions[piece_step_stop - 1])[0, 0] + 1
                    except IndexError: perturbation_step_stop  = perturbation_path.vertex_count
                    piece_perturbations.append(Perturbation.load(dataset.groups[group_perturbation], perturbation_step_start, perturbation_step_stop))
                    if dataset_path:
                        dataset.close()

                    piece_perturbations[perturbation_index] = piece_perturbations[perturbation_index].interpolated(piece_step_path)
                    if piece_perturbations[perturbation_index].strains is not None:
                        piece_perturbations[perturbation_index].strains = piece_perturbations[perturbation_index].strains * strain_multipliers[signal_index][perturbation_index]

                # Propagate through this piece
                logger.info(f"Propagating through fibre steps {piece_step_start + 1}-{piece_step_stop} of {self.step_path.edge_count}")
                signal.to_device(device)
                signal = self.propagate(signal, transmission_start_times, piece_perturbations, piece_step_start, piece_step_stop)
                signal.to_device(Device.CPU) # We have to return to CPU to save the intermediate result

                # Save stuff
                if save_intermediate or piece_index == piece_count - 1:
                    logger.info(f"Saving intermediate propagation result for signal {signal_index + 1} of {len(dataset_signals)}")
                    dataset_path, dataset = get_dataset(dataset_signal, 'a', timeout_initial, timeout_maximum)
                    signal.save(dataset, allow_attribute_overwrite = True, compression = compression, compression_level = compression_level)
                    create_attributes(dataset, 'step_stop', piece_step_stop, allow_overwrite = True)
                    if dataset_path:
                        dataset.close()
                
                signals[signal_index] = signal

            piece_end_time     = time.time()
            elapsed_time       = piece_end_time - start_time
            piece_elapsed_time = piece_end_time - piece_start_time
            # remaining_time = elapsed_time / (piece_index + 1) * (piece_count - (piece_index + 1))
            remaining_time     = piece_elapsed_time * (piece_count - (piece_index + 1))
            logger.info(f"Evaluated {piece_index + 1} of {piece_count} fibre pieces in {round(elapsed_time / 60, 1)} minutes ({round(elapsed_time / 3600, 1)} hours), an estimated {round(remaining_time / 60, 1)} minutes ({round(remaining_time / 3600, 1)} hours) remain")
        
        logger.info("Propagation finished and saved")

    def accumulate_differential_group_delays(self,
            device: Device = Device.CPU,
            transmission_start_times: (float, np.ndarray) = 0,
            perturbations: (Perturbation, list) = [],
            step_start: int = None,
            step_stop: int = None
        ) -> np.ndarray:
        """
        Accumulated differential group delay in ps, shape [R] where R is the number of fibre realisations.
        See Jones() for an explanation of the arguments.
        """
        match(device):
            case Device.CPU: xp = np
            case Device.CUDA:
                assert 'cupy' in sys.modules, f"Cannot calculate differential group delay on CUDA; no cupy installation found"
                xp = cp
                
        Jones_matrices = self.Jones(sample_rate = xp.pi / (30 * self.step_path.lengths[0]), sample_count = 2, device = device, transmission_start_times = transmission_start_times, perturbations = perturbations, step_start = step_start, step_stop = step_stop)
        Jones_matrices_derivative = xp.diff(Jones_matrices.samples_frequency, axis = 2)[:, 0] / (-2 * xp.pi * Jones_matrices.sample_rate / Jones_matrices.sample_count) #xp.diff(Jones_matrices.frequency_angular)[0]

        differential_group_delay = 2 * xp.sqrt(xp.linalg.det(Jones_matrices_derivative)) * 1e12 # Gordon et al. - PMD Fundamentals: Polarization Mode Dispersion in Optical Fibres
        differential_group_delay = differential_group_delay.real.astype(float)

        if xp != np: differential_group_delay = differential_group_delay.get()

        return differential_group_delay

    def _prepare_signal(self, signal):
        """
        Before propagating a signal, check if it has the correct format, is in the correct device's memory, and make a copy.
        """
        assert signal.sample_axis_negative == -2, f"signal must have sample axis -2, but it was {signal.sample_axis_negative}"
        assert signal.shape[-1] == 2, f"signal must have two polarisations on the last axis, but had {signal.shape[-1]}"
        assert len(signal.shape) == 4, f"signal must have shape [R,B,S,P], but had shape {signal.shape}"
        signal = signal.copy()
        signal.to_device(signal.device) # Ensure that signal resides in the currently active GPU, if any
        return signal

    def _prepare_perturbations(self, signal, perturbations):
        """
        Check if Perturbations were passed in one of the accepted forms, and cast all accepted forms to one unified form to use in propagate().
        """
        if not isinstance(perturbations, (list, tuple)):
            perturbations = (perturbations,)

        for perturbation in perturbations:
            assert isinstance(perturbation, Perturbation), f"All perturbations must have type Perturbation, but at least one had type {type(perturbation)}"
            perturbation.to_device(signal.device)

        return perturbations
        
    def _prepare_transmission_start_times(self, signal, transmission_start_times):
        """
        Check if Perturbations were passed in one of the accepted forms, and cast all accepted forms to one unified form to use in propagate().
        """
        if isinstance(transmission_start_times, (int, np.integer, float, np.floating)):
            transmission_start_times = [transmission_start_times]
        
        transmission_start_times = signal.invite_array(transmission_start_times)

        assert len(transmission_start_times.shape) == 1, f"transmission_start_times must have shape [T,], but had shape {transmission_start_times.shape}"
        if len(transmission_start_times) > 1:
            assert signal.shape[1] in (1, len(transmission_start_times)), f"If transmission_start_times has shape [T > 1,] signal must have batch size 1 or T ({len(transmission_start_times)}), but this was {signal.shape[1]}"
        
        return transmission_start_times

    def _prepare_steps_iterable(self, signal, perturbations, step_start, step_stop):
        """
        Prepare an iterable with all necessary model properties per step (e.g. step length, perturbation, birefringence, etc)
        """
        steps_iterable_arrays = self._prepare_steps_iterable_arrays(signal, step_start, step_stop)
        steps_iterable = zip(*steps_iterable_arrays)

        if step_start is not None:
            step_start = max(step_start, 0)

        if step_stop is not None:
            step_stop = min(step_stop, self.step_path.edge_count)

        desc_string = "Propagating signal "
        if step_start is not None: desc_string += f"from fibre step {step_start + 1} "
        if step_stop is not None: desc_string += f"until step {step_stop} of {self.step_path.edge_count} "
        desc_string += "("
        desc_string += "CPU" if signal.device == Device.CPU else "CUDA"
        if len(perturbations): desc_string += ", perturbed"
        desc_string += ")"
        if logger.isEnabledFor(logging.INFO):
            steps_iterable = tqdm(
                steps_iterable,
                total = (self.step_path.edge_count if step_stop is None else step_stop) - (0 if step_start is None else step_start),
                desc = desc_string
            )

        return steps_iterable

    def _prepare_group_velocity(self, signal):
        """
        Obtain the group velocity for the Signal that will be propagated, and ensure it resides in the current device's memory
        """
        return signal.invite_array(self.group_velocity(signal.carrier_wavelength))

    def _prepare_steps_iterable_arrays(self, signal, step_start, step_stop):
        """
        Prepare arrays with all necessary model properties per step (e.g. step length, perturbation, birefringence, etc), and ensure everything has the correct shape and resides in the active device's memory
        """
        step_lengths              = signal.invite_array(self.step_path.lengths[step_start:step_stop])
        step_gains_linear         = signal.invite_array(self.step_gains_linear[step_start:step_stop])
        step_centre_positions     = signal.invite_array(self.step_path.centre_positions[step_start:step_stop])
        differential_group_delays = signal.invite_array(self.differential_group_delays[step_start:step_stop, :, None, None]) # [S, R, 1, 1]
        differential_phase_shifts = signal.invite_array(self.differential_phase_shifts[step_start:step_stop, :, None, None]) # [K, R, 1, 1]
        major_rotation_matrices   = signal.invite_array(rotation_matrix(self.major_angles[step_start:step_stop, :, None])) # [K, R, 1, 2, 2]
        return step_lengths, step_gains_linear, step_centre_positions, differential_group_delays, differential_phase_shifts, major_rotation_matrices

    def _step_perturbations_indices(self, signal, perturbations, transmission_start_times, step_centre_position, group_velocity):
        """
        Build spatiotemporal masks and indexers to sample perturbations at the locations and times where the signal will propagate.
        """
        perturbations_sample_times      = transmission_start_times + step_centre_position / group_velocity # [B,]
        perturbations_sample_masks      = signal.xp.empty(shape = (len(perturbations), len(perturbations_sample_times)), dtype = bool) # [P, B]
        perturbations_sample_indices    = signal.xp.empty(shape = perturbations_sample_masks.shape, dtype = int) # [P, B]
        for index, perturbation in enumerate(perturbations):
            perturbations_sample_masks[index]   = (perturbations_sample_times >= perturbation.start_time) & (perturbations_sample_times < perturbation.start_time + perturbation.duration)
            perturbations_sample_indices[index] = signal.xp.floor((perturbations_sample_times - perturbation.start_time) * perturbation.sample_rate).astype(int)
        
        return perturbations_sample_masks, perturbations_sample_indices

    def _perturb_birefringence_quantities(self, signal, step_index, perturbations, perturbations_sample_masks, perturbations_sample_indices, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        Apply perturbations to the differential group delays and differential phase shifts, at the locations and times where the signal will propagate.
        """
        for perturbation, perturbation_sample_mask, perturbation_sample_indices in zip(perturbations, perturbations_sample_masks, perturbations_sample_indices):
            if perturbation.strains is not None:
                birefringence_components = signal.xp.stack((differential_group_delay, differential_phase_shift), axis = 0) # [2, R, 1, 1]
                differential_group_delay, differential_phase_shift = birefringence_components * signal.xp.where( # [2, R, 1, 1] * [1, 1, B, 1] = [2, R, B, 1]
                        perturbation_sample_mask,
                        1.0 + self.photoelasticity * perturbation.strains[step_index, perturbation_sample_indices],
                        1.0
                    )[None, None, :, None]

            if perturbation.twists is not None:
                perturbing_rotation_matrix = signal.xp.where(
                        perturbation_sample_mask,
                        rotation_matrix(perturbation.twists[step_index, perturbation_sample_indices]),
                        signal.xp.eye(2, dtype = float)[None]
                    )[None]

                major_rotation_matrix = signal.xp.einsum( # [R, 1, 2, 2] @ [1, B, 2, 2] = [R, B, 2, 2]
                    "rbpq,rbsq->rbsp",
                    major_rotation_matrix,
                    perturbing_rotation_matrix,
                    optimize = True
                )

        return differential_group_delay, differential_phase_shift, major_rotation_matrix

    def _apply_chromatic_dispersion(self, linear_exponent, signal, step_length):
        """
        Apply chromatic dispersion to the propagating signal.
        """
        return linear_exponent + 0.5j * self.chromatic_dispersion * signal.frequency_angular[None, None, :, None] ** 2 * step_length * 1e-24 # [R, B, S, P]

    @abstractmethod
    def _prepare_birefringence(self, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        Prepare the signal state of polarisation at the start of a fibre step. What this does exactly, varies per model.
        """

    @abstractmethod
    def _apply_half_birefringence(self, linear_exponent, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        Apply half the birefringence whilst the signal propagates during a fibre step. Only half is applied, to allow nonlinearities to be applied in-between. What this does exactly varies per model.
        """

    @abstractmethod
    def _finalise_birefringence(self, linear_exponent, signal, differential_group_delay, differential_phase_shift, major_rotation_matrix):
        """
        Finalise the signal state of polarisation at the start of a fibre step. What this does exactly, varies per model.
        """

    @abstractmethod
    def _apply_nonlinearity(self, signal, step_length):
        """
        Nonlinearity is applied only when propagating a signal (not when building a Jones matrix). Therefore, signal always has shape [R, B, S, P] here with realisations R, batch size B, time/frequency axis S and polarisations P = 2
        """
        pass

    def _apply_attenuation(self, linear_exponent, step_length):
        """
        Attenuation is applied only when propagating a signal (not when building a Jones matrix). Therefore, signal always has shape [R, B, S, P] here with realisations R, batch size B, time/frequency axis S and polarisations P = 2
        """
        return linear_exponent - self.attenuation_natural * step_length

    def _apply_linear_exponent(self, linear_exponent, signal):
        """
        Apply a linear exponent to the signal in the frequency domain. The exponent contains e.g. birefringence and chromatic dispersion
        """
        signal.samples_frequency = signal.samples_frequency * signal.xp.exp(linear_exponent)
        return signal

    def _apply_gain(self, signal, gain_linear, noise_figure_linear):
        if gain_linear != 1:
            signal.samples = signal.samples * gain_linear
            if noise_figure_linear is not None:
                noise_power_per_channel = noise_figure_linear * (gain_linear ** 2) * sp.constants.Planck * signal.carrier_frequency * signal.bandwidth / 2 / 2 # /2 to divide over polarisations, /2 to spread over perpendicular phases. Don't scale by sqrt(sample_count), because the fourier transforms used internally in Signal are orthonormal. Square gain_linear, as gain_linear is amplitude gain and we need power gain
                # noise_power_per_channel = (noise_figure_linear * gain_linear - 1) * sp.constants.Planck * signal.carrier_frequency * signal.bandwidth / 2 / 2
                
                if signal.xp == np:
                    amplified_spontaneous_emission = np.sqrt(noise_power_per_channel) * (np.random.default_rng().normal(size = signal.shape) + 1j * np.random.default_rng().normal(size = signal.shape))
                else:
                    amplified_spontaneous_emission = cp.sqrt(noise_power_per_channel) * (cp.random.normal(size = signal.shape) + 1j * cp.random.normal(size = signal.shape))
        
                signal.samples += amplified_spontaneous_emission

        return signal

    def _rotate_major_axes(self, signal, major_rotation_matrix):
        """
        Rotate the signal state of polarisation around Stokes parameter S3
        """
        signal.samples_frequency = signal.xp.einsum( # [R, 1, 2, 2] @ [R, B, S, 2] = [R, B, S, 2]
                'rbqp,rbsq->rbsp', # Note that 'qp' does a transpose
                major_rotation_matrix, # Multiply with the transposed rotation matrix, such that we effectively rotate the axes and not the signal
                signal.samples_frequency,
                optimize = True
            )
        return signal

    def group_velocity(self, carrier_wavelength: float):
        """
        Obtain the fibre group velocity for a specific signal in km/s

        Inputs:
        - carrier_wavelength [float]: the carrier wavelength at which to obtain the propagation constant

        Outputs:
        - [float] group velocity in km/s
        """
        return sp.constants.speed_of_light / self.material.get_refractive_index(carrier_wavelength) / 1000

    def save(self, dataset: nc.Dataset, step_start: int = None, realisation_start: int = None, allow_attribute_overwrite: bool = False, compression: str = 'zlib', compression_level: int = 4) -> nc.Dataset:
        """
        Save this Fibre (and its exact realisations) in a file as a netCDF4 Dataset

        Inputs:
        - dataset [nc.Dataset]: The Dataset to save in.
        - step_start [int]: If defined, treat step 0 in this Fibre as step step_start in the netCDF file. This allows e.g. the gradual saving of a large Fibre, by appending multiple smaller Fibres.
        - realisation_start [int]: If defined, treat realisation 0 in this Fibre as realisation realisation_start in the netCDF file. This allows e.g. the gradual saving of a large Fibre, by appending realisations.
        - allow_attribute_overwrite [bool]: If False, throws an error when you attempt to overwrite an existing dataset attribute with a new value.
        - compression [str]: Compression algorithm to use for saving. If None, save uncompressed data. See https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables
        - compression_level [int]: How aggressively to compress. 0 = no compression. 1 = mild compression (fast, but large file). 9 = aggressive compression (slow, but small file)

        Outputs:
        - [nc.Dataset]: The Dataset
        """
        if self._path is not None:
            create_groups(dataset, 'path')
            self.path.save(dataset.groups['path'])

        create_dimensions(dataset, (Dimension.STEPS.name, Dimension.REALISATIONS.name))
        create_variables(dataset, ('differential_group_delays', 'differential_phase_shifts', 'major_angles'), 'f4', (Dimension.STEPS.name, Dimension.REALISATIONS.name), compression, compression_level)
        write_variable(dataset, 'differential_group_delays', self.differential_group_delays, {Dimension.STEPS.name: step_start, Dimension.REALISATIONS.name: realisation_start})
        write_variable(dataset, 'differential_phase_shifts', self.differential_phase_shifts, {Dimension.STEPS.name: step_start, Dimension.REALISATIONS.name: realisation_start})
        write_variable(dataset, 'major_angles', self.major_angles, {Dimension.STEPS.name: step_start, Dimension.REALISATIONS.name: realisation_start})
        create_attributes(dataset,
            ('correlation_length', 'beat_length', 'steps_per_span', 'chromatic_dispersion', 'nonlinearity', 'attenuation', 'polarisation_mode_dispersion', 'realisation_count', 'photoelasticity', 'modulus_model', 'span_count', 'span_length'),
            (self.correlation_length, self.beat_length, self.steps_per_span, self.chromatic_dispersion, self.nonlinearity, self.attenuation_dB, self.polarisation_mode_dispersion, self.realisation_count, self.photoelasticity, self.modulus_model.name, self.span_path.edge_count, self._span_length),
            allow_attribute_overwrite
        )
        if self.noise_figure_dB is not None:
            create_attributes(dataset, ('noise_figure',), (self.noise_figure_dB,))

        dataset.sync()

        return dataset

    @classmethod
    def load(cls, dataset: nc.Dataset, step_start: int = None, step_stop: int = None, realisation_start: int = None, realisation_stop: int = None):
        """
        Load a Fibre from a netCDF4 dataset

        inputs:
        - dataset [nc.Dataset]: the Dataset to load the Fibre from
        - step_start [int]: Treat step index 0 in this Fibre as index step_start in the netCDF file. This allows the partial loading of a large Fibre.
        - step_stop [int]: Treat step index -1 in this Fibre as index step_stop - 1 in the netCDF file. This allows the partial loading of a large Fibre.
        - realisation_start [int]: Treat realisation 0 in this Fibre as realisation realisation_start in the netCDF file. This allows the partial loading of a large Fibre.
        - realisation_stop [int]: Treat realisation -1 in this Fibre as realisation realisation_stop - 1 in the netCDF file. This allows the partial loading of a large Fibre.
        
        outputs:
        - [Fibre]: the loaded Fibre
        """
        logger.info("Loading fibre from dataset")

        parameters = ConfigParser()
        parameters.add_section('FIBRE')

        for attribute_key in dataset.ncattrs():
            parameters.set('FIBRE', attribute_key, str(dataset.getncattr(attribute_key)))

        if 'noise_figure' not in parameters['FIBRE']:
            parameters.set('FIBRE', 'noise_figure', 'None')

        if 'path' in dataset.groups:
            path = Path.load(dataset.groups['path'])
            parameters.set('FIBRE', 'path_coordinates', json.dumps(path.coordinates.tolist()))
        
        fibre = cls(parameters)

        fibre.differential_group_delays = np.array(read_variable(dataset, 'differential_group_delays', {Dimension.STEPS.name: step_start, Dimension.REALISATIONS.name: realisation_start}, {Dimension.STEPS.name: step_stop, Dimension.REALISATIONS.name: realisation_stop}))
        fibre.differential_phase_shifts = np.array(read_variable(dataset, 'differential_phase_shifts', {Dimension.STEPS.name: step_start, Dimension.REALISATIONS.name: realisation_start}, {Dimension.STEPS.name: step_stop, Dimension.REALISATIONS.name: realisation_stop}))
        fibre.major_angles              = np.array(read_variable(dataset, 'major_angles', {Dimension.STEPS.name: step_start, Dimension.REALISATIONS.name: realisation_start}, {Dimension.STEPS.name: step_stop, Dimension.REALISATIONS.name: realisation_stop}))
        if 'path' in dataset.groups:
            fibre._path = path

        return fibre

    def __eq__(self, other) -> bool:
        return self._polarisation_mode_dispersion     == other._polarisation_mode_dispersion and \
            self._photoelasticity                     == other._photoelasticity              and \
            self._chromatic_dispersion                == other._chromatic_dispersion         and \
            self._nonlinearity                        == other._nonlinearity                 and \
            self._attenuation_dB                      == other._attenuation_dB               and \
            self._noise_figure_dB                     == other._noise_figure_dB              and \
            self._realisation_count                   == other._realisation_count            and \
            self._step_path                           == other._step_path                    and \
            self._span_path                           == other._span_path                    and \
            self._path                                == other._path                         and \
            np.allclose(self._step_gains_dB,             other._step_gains_dB)               and \
            np.allclose(self._differential_group_delays, other._differential_group_delays)   and \
            np.allclose(self._differential_phase_shifts, other._differential_phase_shifts)   and \
            np.allclose(self._major_angles, other._major_angles)                             and \
            self._modulus_model                       == other._modulus_model

    @property
    def path(self) -> Path:
        """
        [Path] segmented fibre path
        """
        if self._path is None:
            raise AttributeError("Path coordinates were not passed to Fibre constructor, and are therefore not available")
        return self._path

    @path.setter
    def path(self, value):
        raise AttributeError("The path cannot be changed after instantiation of the Fibre")

    @property
    def span_path(self) -> Path:
        """
        [Path] segmented fibre path, divided into spans which end with an amplifier. May or may not include earth coordinates, depending on how the fibre was created
        """
        return self._span_path

    @span_path.setter
    def span_path(self, value):
        raise AttributeError("The span path cannot be changed after instantiation of the Fibre")

    @property
    def steps_per_span(self) -> int:
        """
        [int] number of split-step simulation steps per fibre span
        """
        return self._steps_per_span

    @steps_per_span.setter
    def steps_per_span(self, value):
        raise AttributeError("The steps per span cannot be changed after instantiation of the Fibre")

    @property
    def step_path(self) -> Path:
        """
        [Path] segmented fibre path, divided into short split-step steps. May or may not include earth coordinates, depending on the fibre parameters
        """
        return self._step_path

    @step_path.setter
    def step_path(self, value):
        raise AttributeError("The step path cannot be changed after instantiation of the Fibre")

    @property
    def step_gains_dB(self) -> list:
        """
        [list] for each step in step_path, contains a gain in dB if this step has an amplifier at the end, and otherwise 0.
        """
        return self._step_gains_dB

    @step_gains_dB.setter
    def step_gains_dB(self, value):
        raise AttributeError("The gain per step cannot be changed after instantiation of the Fibre")

    @property
    def step_gains_linear(self) -> list:
        """
        [list] for each step in step_path, contains an gain scalar if this step has an amplifier at the end, and otherwise 0.
        """
        return dB2linear(self.step_gains_dB, Gain.AMPLITUDE)

    @step_gains_linear.setter
    def step_gains_linear(self, value):
        raise AttributeError("The gain per step cannot be changed after instantiation of the Fibre")

    @property
    def correlation_length(self) -> float:
        """
        [float] the fibre correlation length in km, after which the state of polarisation is uncorrelated to its initial state
        """
        return self._correlation_length

    @correlation_length.setter
    def correlation_length(self, value):
        raise AttributeError("The correlation length correlation_length cannot be changed after instantiation of the Fibre")

    @property
    def beat_length(self) -> float:
        """
        [float] the fibre beat length in km, in which the differential phase rotates 2pi radians
        """
        return self._beat_length

    @beat_length.setter
    def beat_length(self, value):
        raise AttributeError("The beat length beat_length cannot be changed after instantiation of the Fibre")

    @property
    def chromatic_dispersion(self) -> float:
        """
        [float] chromatic dispersion parameter of this Fibre in ps ^ 2 / km / rad
        """
        return float(self._chromatic_dispersion)

    @chromatic_dispersion.setter
    def chromatic_dispersion(self, value):
        raise AttributeError("The chromatic dispersion parameter chromatic_dispersion cannot be changed after instantiation of the Fibre")

    @property
    def nonlinearity(self) -> float:
        """
        [float] nonlinearity parameter of this Fibre in rad / (W km)
        """
        return float(self._nonlinearity)

    @nonlinearity.setter
    def nonlinearity(self, value):
        raise AttributeError("The nonlinearity parameter cannot be changed after instantiation of the Fibre")

    @property
    def attenuation_dB(self) -> float:
        """
        [float] attenuation of this Fibre in dB / km
        """
        return float(self._attenuation_dB)

    @attenuation_dB.setter
    def attenuation_dB(self, value):
        raise AttributeError("The attenuation parameter cannot be changed after instantiation of the Fibre")

    @property
    def attenuation_natural(self) -> float:
        """
        [float] the exponent that applies attenuation of this Fibre per km. exp(attenuation_natural * step_length) = 10 ** (-attenuation_dB * step_length / 20)
        """
        return float(self.attenuation_dB * 0.115129255) # 0.115129255 = ln(10) / 20

    @attenuation_natural.setter
    def attenuation_natural(self) -> float:
        raise AttributeError("attenuation_natural cannot be changed after instantiation of the Fibre")

    @property
    def noise_figure_dB(self):
        """
        [float] the amplifier noise figure in dB.
        """
        return self._noise_figure_dB

    @noise_figure_dB.setter
    def noise_figure_dB(self, value):
        raise AttributeError("The noise_figure parameter cannot be changed after instantiation of the Fibre")

    @property
    def noise_figure_linear(self):
        """
        [float] the amplifier noise figure in linear gain.
        """
        return dB2linear(self.noise_figure_dB, Gain.POWER) if self.noise_figure_dB is not None else None

    @noise_figure_linear.setter
    def noise_figure_linear(self):
        raise AttributeError("The noise_figure parameter cannot be changed after instantiation of the Fibre")

    @property
    def polarisation_mode_dispersion(self) -> float:
        """
        [float] polarisation mode dispersion parameter of this Fibre in ps / (km ^ 0.5)
        """
        return float(self._polarisation_mode_dispersion)

    @polarisation_mode_dispersion.setter
    def polarisation_mode_dispersion(self, value):
        raise AttributeError("The polarisation mode dispersion parameter polarisation_mode_dispersion cannot be changed after instantiation of the Fibre")

    @property
    def realisation_count(self) -> float:
        """
        [int] realisation count of this Fibre
        """
        return int(self._realisation_count)

    @realisation_count.setter
    def realisation_count(self, value):
        raise AttributeError("The realisation count realisation_count cannot be changed after instantiation of the Fibre")

    @property
    def length(self) -> float:
        """
        [float] total length of the fibre in km
        """
        return self.step_path.positions[-1]

    @length.setter
    def length(self, value):
        raise AttributeError("The fibre length cannot be set directly")

    @property
    def photoelasticity(self) -> float:
        """
        [float] fibre photoelasticity constant
        """
        return self._photoelasticity

    @photoelasticity.setter
    def photoelasticity(self, value):
        raise AttributeError("The photoelasticity constant cannot be changed after instantiation of the Fibre")

    @property
    def material(self):
        """
        [RefractiveIndexMaterial] The fibre material, used to determine group velocity from carrier wavelength.
        """
        return self._material

    @material.setter
    def material(self, value):
        raise AttributeError("The fibre material cannot be changed after instantiation")

    @property
    def differential_group_delays(self) -> np.ndarray:
        """
        [float] the differential group delay per step and realisation in ps. Shape [S, R] where S is the number of fibre steps and R the number of realisations.
        """
        return self._differential_group_delays

    @differential_group_delays.setter
    def differential_group_delays(self, value: np.ndarray):
        assert isinstance(value, np.ndarray), f"New differential_group_delays must be type np.ndarray, but was a {type(value)}"
        assert np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating), f"New differential_group_delays array must contain values of type float, but contained {value.dtype}"
        assert value.shape == (self.step_path.edge_count, self.realisation_count), f"New differential_group_delays array must have shape (self.step_path.edge_count ({self.step_path.edge_count}), self.realisation_count ({self.realisation_count})), but had shape {value.shape}"
        self._differential_group_delays = value.copy().astype(float)

    @property
    def differential_group_delay(self) -> np.ndarray:
        """
        Accumulated differential group delay in ps, shape [R] where R is the number of fibre realisations
        """
        return self.accumulate_differential_group_delays()

    @differential_group_delay.setter
    def differential_group_delay(self, value):
        raise AttributeError("The accumulated differential_group_delay cannot be set directly; set step differential_group_delays instead")

    @property
    def differential_phase_shifts(self) -> np.ndarray:
        """
        [np.ndarray], dtype [float] local differential phase shift or differential phase scrambling between the major polarisation axes per step in radians. Shape [S, R] where S is the number of fibre steps and R the number of realisations.
        """
        return self._differential_phase_shifts

    @differential_phase_shifts.setter
    def differential_phase_shifts(self, value) -> None:
        assert isinstance(value, np.ndarray), f"New differential_phase_shifts value must be type np.ndarray, but was a {type(value)}"
        assert np.issubdtype(value.dtype, np.floating) or np.issubdtype(value.dtype, np.integer), f"New differential_phase_shifts array must contain values of type float, but contained {value.dtype}"
        assert value.shape == (self.step_path.edge_count, self.realisation_count), f"New differential_phase_shifts array must have shape (self.step_path.edge_count ({self.step_path.edge_count}), self.realisation_count ({self.realisation_count})), but had shape {value.shape}"
        # assert np.all((value >= -np.pi) & (value < np.pi)), f"New differential_phase_shifts array must have values between -pi and pi"
        self._differential_phase_shifts = value.copy().astype(float)

    @property
    def major_angles(self) -> np.ndarray:
        """
        [np.ndarray], dtype [float] orientation of the major axes of birefringence per step or the scrambling thereof, in radians. Shape [S, R] where S is the number of fibre steps and R the number of realisations.
        """
        return self._major_angles

    @major_angles.setter
    def major_angles(self, value) -> None:
        assert isinstance(value, np.ndarray), f"New major_angles value must be type np.ndarray, but was a {type(value)}"
        assert np.issubdtype(value.dtype, np.floating) or np.issubdtype(value.dtype, np.integer), f"New major_angles array must contain values of type float, but contained {value.dtype}"
        assert value.shape == (self.step_path.edge_count, self.realisation_count), f"New major_angles array must have shape (self.step_path.edge_count ({self.step_path.edge_count}), self.realisation_count ({self.realisation_count})), but had shape {value.shape}"
        # assert np.all((value >= -np.pi) & (value < np.pi)), f"New step_major_angles array must have values between -pi and pi"
        self._major_angles = value.copy().astype(float)

    @property
    def modulus_model(self) -> ModulusModel:
        """
        The modulus model with which the birefringence is initialised (FIXED or RANDOM)
        """
        return self._modulus_model

    @modulus_model.setter
    def modulus_model(self, value):
        raise AttributeError("The fibre birefringence modulus model cannot be changed after instantiation")

    @property
    @abstractmethod
    def propagation_model(self):
        """
        The PropagationModel (FINE or COARSE) associated with this Fibre
        """
        pass

    @propagation_model.setter
    def propagation_model(self, value):
        raise AttributeError("The fibre propagation model cannot be changed")