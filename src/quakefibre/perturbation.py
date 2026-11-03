"""
A class describing a physical perturbation on an optical fibre, created by a physical event (see perturbation_event.py)
"""
from typing import override
import logging
logger = logging.getLogger()

import numpy as np
import scipy as sp
import netCDF4 as nc

from .constants import Domain, Device, Dimension
from .signal import Signal
from .utilities import rotation_matrix
from .path import Path
from .dataset import create_groups, create_attributes, create_dimensions, create_variables, write_variable, read_variable

class Perturbation(Signal):
    def __init__(self,
                start_time: float = 0,
                path: Path = None,
                strains: np.ndarray = None,
                twists: np.ndarray = None,
                sample_rate: float = None,
                domain: Domain = Domain.TIME
            ):
        """
        Create a new Perturbation.

        Inputs:
        - start_time [float]: Absolute time in seconds at which this perturbation starts
        - path [Path]: The path along which the perturbation was obtained, with [K + 1] vertices (see strains, twists)
        - strains [np.ndarray]: None, or material strains imposed on each fibre section over time, shape [K, T] with K fibre steps and T time samples if an ndarray, or shape [K, T, 1] if a Signal. Birefringence in fibres is scaled by 1 + photoelasticity * strains.
        - twists [np.ndarray]: None, or additive perturbations in radians to the major birefringence axes angles after each fibre step. Shape [K, T] if an ndarray, or shape [K, T, 1] if a Signal.
        - sample_rate [float]: the sample frequency in Hz. If None, strains and/or twists must be a Signal
        - domain [Domain]: domain (time or frequency) in which samples is given.
        """
        self._start_time = start_time

        assert strains is not None or twists is not None, f"At least one of strains and twists should be defined, but both were None"

        samples = np.zeros(shape = (*(strains if strains is not None else twists).shape, 2), dtype = float)

        self._strains = False
        if strains is not None:
            assert len(strains.shape) == 2, f"strains must have shape [K, T], but had shape {strains.shape}"
            samples[:, :, 0] = strains
            self._strains = True

        self._twists = False
        if twists is not None:
            assert len(twists.shape) == 2, f"twists must have shape [K, T], but had shape {twists.shape}"
            assert twists.shape == samples.shape[:-1], f"twists must have shape [K, T] ({samples.shape[:2]}), but had shape {twists.shape}"
            samples[:, :, 1]  = twists
            self._twists = True
        
        assert not path or path.edge_count == samples.shape[0], f"path must have K ({samples.shape[0]}) edges, but had {path.edge_count}"
        self._path = path

        self._strains_

        super().__init__(
                samples = samples,
                sample_rate = sample_rate,
                sample_axis = -2,
                domain = domain
            )

    def interpolated(self, path: Path):
        """
        Interpolate the Perturbation in space to fit a new path, using linear spline interpolation.
        Only considers the path vertex positions, and completely disregards coordinates.
        path vertices outside of the original path are filled with zeros.

        Inputs:
        - path [Path]: path to which to interpolate this perturbation

        Outputs:
        - [Perturbation] new Perturbation along path
        """
        assert isinstance(path, Path), f"path must be a Path, but was a {type(path)}"
        
        self.to_domain(Domain.TIME)

        new_strains = self.xp.zeros(shape = (path.edge_count, self.shape[1]), dtype = self.strains.dtype) if self.strains is not None else None
        new_twists  = self.xp.zeros(shape = (path.edge_count, self.shape[1]), dtype = self.twists.dtype)  if self.twists  is not None else None
        
        for time_index in range(self.shape[1]):
            if new_strains is not None:
                new_strains[:, time_index] = self.xp.interp(path.centre_positions, self.path.centre_positions, self.strains[:, time_index], left = 0., right = 0.)
            if new_twists is not None:
                new_twists[:, time_index]  = self.xp.interp(path.centre_positions, self.path.centre_positions, self.twists[:, time_index], left = 0., right = 0.)
        
        return Perturbation(
                self.start_time,
                path,
                new_strains,
                new_twists,
                self.sample_rate,
                self.domain
            )

    @override
    def copy(self):
        """
        [Perturbation] return a copy of this perturbation
        """
        return Perturbation(
            start_time = self.start_time,
            path = self.path.copy() if self.path else None,
            strains = self.strains.copy() if self.strains is not None else None,
            twists = self.twists.copy() if self.twists is not None else None,
            sample_rate = self.sample_rate,
            domain = self.domain
        )

    @override
    def __eq__(self, other):
        return super().__eq__(other) and self.path == other.path and self.start_time == other.start_time

    def save(self, dataset: nc.Dataset, step_start: int = None, sample_start: int = None, allow_attribute_overwrite: bool = False, compression: str = 'zlib', compression_level: int = 4) -> nc.Dataset:
        """
        Save this Perturbation in a file as a netCDF4 Dataset

        Inputs:
        - dataset [nc.Dataset]: The Dataset to save in.
        - step_start [int]: If defined, treat step 0 in this Perturbation as step step_start in the netCDF file. This allows e.g. the gradual saving of a large Perturbation, by appending multiple smaller Perturbations.
        - sample_start [int]: If defined, treat time index 0 in this Perturbation as time samples_start in the netCDF file. This allows e.g. the gradual saving of a large Perturbation, by appending multiple smaller Perturbations.
        - allow_attribute_overwrite [bool]: If False, throws an error when you attempt to overwrite an existing dataset attribute with a new value.
        - compression [str]: Compression algorithm to use for saving. If None, save uncompressed data. See https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables
        - compression_level [int]: How aggressively to compress. 0 = no compression. 1 = mild compression (fast, but large file). 9 = aggressive compression (slow, but small file)

        Outputs:
        - [nc.Dataset]: The dataset
        """
        original_device = self.device
        self.to_device(Device.CPU)

        # create_dimensions(dataset, (Dimension.STEPS.name, Dimension.SAMPLES.name))
        # if self.strains is not None:
        #     create_variables(dataset, 'strains', 'f4', (Dimension.STEPS.name, Dimension.SAMPLES.name), compression, compression_level)
        #     write_variable(dataset, 'strains', self.strains, {Dimension.STEPS.name: step_start, Dimension.SAMPLES.name: sample_start})
        # if self.twists is not None:
        #     create_variables(dataset, 'twists', 'f4', (Dimension.STEPS.name, Dimension.SAMPLES.name), compression, compression_level)
        #     write_variable(dataset, 'twists', self.twists, {Dimension.STEPS.name: step_start, Dimension.SAMPLES.name: sample_start})
        # create_attributes(dataset, ('start_time', 'sample_rate', 'domain'), (self.start_time, self.sample_rate, self.domain.name), allow_attribute_overwrite)

        step_starts = {}
        if step_start is not None:
            step_starts[Dimension.DIMENSION.name + '1'] = step_start
        if sample_start is not None:
            step_starts[Dimension.SAMPLES.name] = sample_start

        super().save(dataset, step_starts, allow_attribute_overwrite, compression, compression_level)

        create_attributes(dataset, ('start_time', 'strains', 'twists'), (self.start_time, self._strains, self._twists), allow_attribute_overwrite)

        if self.path:
            create_groups(dataset, 'path')
            self.path.save(dataset.groups['path'], step_start, compression, compression_level)

        dataset.sync()

        self.to_device(original_device)

        return dataset

    @classmethod
    def load(cls, dataset: nc.Dataset, step_start: int = None, step_stop: int = None, sample_start: int = None, sample_stop: int = None):
        """
        Load a Perturbation from a netCDF4 dataset

        inputs:
        - dataset [nc.Dataset]: the Dataset to load the Perturbation from
        - step_start [int]: Treat step index 0 in this Perturbation as index step_start in the netCDF file. This allows the partial loading of a large Perturbation.
        - step_stop [int]: Treat step index -1 in this Perturbation as index step_stop - 1 in the netCDF file. This allows the partial loading of a large Perturbation.
        - sample_start [int]: Treat time index 0 in this Perturbation as time step_start in the netCDF file. This allows the partial loading of a large Perturbation.
        - sample_stop [int]: Treat time index -1 in this Perturbation as time step_stop - 1 in the netCDF file. This allows the partial loading of a large Perturbation.
        
        outputs:
        - [Perturbation]: the loaded Perturbation
        """
        # if 'strains' in dataset.variables:
        #     strains = np.array(read_variable(dataset, 'strains', {Dimension.STEPS.name: step_start, Dimension.SAMPLES.name: sample_start}, {Dimension.STEPS.name: step_stop, Dimension.SAMPLES.name: sample_stop}))
        # else:
        #     strains = None

        # if 'twists' in dataset.variables:
        #     twists = np.array(read_variable(dataset, 'twists', {Dimension.STEPS.name: step_start, Dimension.SAMPLES.name: sample_start}, {Dimension.STEPS.name: step_stop, Dimension.SAMPLES.name: sample_stop}))
        # else:
        #     twists = None

        signal = Signal.load(dataset, {Dimension.DIMENSION.name + '1': step_start, Dimension.SAMPLES.name: sample_start}, {Dimension.DIMENSION.name + '1': step_stop, Dimension.SAMPLES.name: sample_stop})

        start_time = dataset.getncattr('start_time')

        path = None
        if 'path' in dataset.groups:
            path = Path.load(dataset.groups['path'], step_start, step_stop)

        # return Perturbation.from_signals(signal, start_time, path)
        return Perturbation(
                start_time  = start_time,
                path        = path,
                strains     = signal.samples[..., 0] if dataset.getncattr('strains') else None,
                twists      = signal.samples[..., 1] if dataset.getncattr('twists') else None,
                sample_rate = signal.sample_rate,
                domain      = signal.domain
            )

        # return Perturbation(
        #         path    = path,
        #         strains = signal.samples_time[:, :, 0],
        #         twists  = signal.samples_time[:, :, 1],
        #         **{key: dataset.getncattr(key) for key in dataset.ncattrs() if key != 'sample_axis'}
        #     )

    @classmethod
    def from_signals(cls, signals: list, start_time: float = 0., path: Path = None):
        """
        Transform a series of signals into a series of Perturbations.

        Inputs:
        - signals [list]: Signals of shape [K, T, 2], where K is the number of path edges, T the number of time samples, and the last dimension has strains, twists
        - start_time [float]: Absolute time in seconds at which the perturbations start
        - path [Path]: the path along which the perturbation was obtained, with [C] vertices (see strains, twists), or None
        """
        if isinstance(signals, Signal):
            signals = [signals]

        return Perturbation.from_strains_twists(
                start_time,
                path,
                [signal[..., 0] for signal in signals],
                [signal[..., 1] for signal in signals]
            )

    @classmethod
    def from_strains_twists(cls, start_time: float = 0., path: Path = None, strains: tuple = None, twists: tuple = None) -> tuple:
        """
        Combine a series of strains and twists into a series of Perturbations.

        Inputs:
        - start_time [float]: Absolute time in seconds at which this perturbation starts
        - path [Path]: the path along which the perturbation was obtained, with [C] vertices (see strains, twists), or None
        - strains [tuple]: the strains, each of which represented by a Signal of shape [C - 1, T, 1]
        - twists [tuple]: the twists, each of which represented by a Signal of shape [C - 1, T, 1]

        Outputs:
        - [tuple] Perturbations, one per strain/twist pair.
        """
        assert strains is None or twists is None or (len(strains) == len(twists) and np.all([(strain.shape == twist.shape) & (strain.sample_rate == twist.sample_rate) for strain, twist in zip(strains, twists)])), f"Strains and twists must have the same shape and sample rate"
        if strains is None: strains = [None] * len(twists)
        if twists is None:  twists = [None] * len(strains)

        perturbations = [
                Perturbation(
                    path        = path,
                    strains     = strain.samples_time[:, :, 0] if strain is not None else None,
                    twists      = twist.samples_time[:, :, 0] if twist is not None else None,
                    sample_rate = strain.sample_rate,
                    domain      = strain.domain
                )
                for strain, twist in zip(strains, twists)
            ]

        logger.debug("Returning perturbations")
        return perturbations

    @property
    def start_time(self):
        """
        [float] The absolute time in seconds at which this perturbation starts, corresponding to the first time sample of strains and twists.
        """
        return self._start_time

    @start_time.setter
    def start_time(self, value):
        assert isinstance(value, (float, np.floating, int, np.integer)), f"start_time must be an int or float, but was a {type(value)}"
        self._start_time = float(value)

    @property
    def path(self):
        """
        [Path] the Path along which this Perturbation was measured
        """
        return self._path

    @path.setter
    def path(self, value):
        raise AttributeError("Cannot set path directly; make a new Perturbation instead")

    @property
    def strains(self):
        """
        [np.ndarray, cp.ndarray] The perturbation-induces material strain at each fibre path edge in the time domain, or None if no strains are present. Shape [K, T] where K is the number of fibre steps and T the number of perturbation time steps.
        """
        return self.samples_time[:, :, 0].real if self._strains else None

    @strains.setter
    def strains(self, value):
        self.samples_time[:, :, 0] = value
        self._strains = True
        # raise AttributeError("Cannot set strains directly; make a new Perturbation instead")

    @property
    def twists(self):
        """
        [np.ndarray, cp.ndarray] The major angle orientation offsets of this Perturbation in radians in the time domain, shape [K, T] where K is the number of fibre steps and T the number of perturbation time steps, or None if this perturbation is not present.
        """
        return self.samples_time[:, :, 1].real if self._twists else None

    @twists.setter
    def twists(self, value):
        self.samples_time[:, :, 1] = value
        self._twists = True
        # raise AttributeError("Cannot set twists after creating the Perturbation; make a new Perturbation instead")
