"""
A class that requests synthetic seismograms, and estimates strain from various mechanical effects, by inheriting from EarthquakeSynthesiser, EarthquakeSubmarine and EarthquakeTerrestrial.
"""
from configparser import ConfigParser
from typing import override
import time

import numpy as np
import netCDF4 as nc

from .signal import Signal
from .path import Path
from .dataset import create_attributes, create_dimensions, create_groups, create_variables, write_variable, read_variable
from .constants import Dimension
from .perturbation_event import PerturbationEvent
from .earthquake_synthesiser import EarthquakeSynthesiser
from .earthquake_friction_strainer import EarthquakeFrictionStrainer
from .earthquake_pressure_strainer import EarthquakePressureStrainer

class Earthquake(
            PerturbationEvent
        ):
    def __init__(self, parameters: ConfigParser):
        """
        Initialise the Earthquake. Check documentation of EarthquakeSynthesiser, EarthquakeFrictionStrainer and EarthquakePressureStrainer for the required parameters fields.
        In parameters, if friction_strain_coefficient = 0, fibre strain from cable-floor friction is disabled and cannot be enabled later.
        Similarly if pressure_strain_coefficient = 0, fibre strain from hydrostatic pressure is disabled and cannot be enabled later.
        The total material fibre strain calculated by Earthquake.request_fibre_strains() is friction_strain_coefficient * friction_strain + pressure_strain_coefficient * pressure_strain.
        """
        super().__init__()

        self.synthesiser = EarthquakeSynthesiser(parameters)

        try:
            self._friction_strainer = EarthquakeFrictionStrainer(parameters)
            logger.info("Succesfully initialised EarthquakeFrictionStrainer")
        except:
            self._friction_strainer = None
            logger.info("Failed to initialise EarthquakeFrictionStrainer")
            
        try:
            self._pressure_strainer = EarthquakePressureStrainer(parameters)
            logger.info("Succesfully initialised EarthquakePressureStrainer")
        except:
            self._pressure_strainer = None
            logger.info("Failed to initialise EarthquakePressureStrainer")
            
        assert self.friction_strainer is not None or self.pressure_strainer is not None, f"Both EarthquakeFrictionStrainer and EarthquakePressureStrainer failed to initialise"
    
    def _get_fibre_strains_in_memory(self,
                path: Path,
                local_seismograms: Signal,
                fibre_displacements_initial: Signal
            ) -> list:
        """
        Get the optical fibre strains whilst keeping all seismograms in memory
        """
        fibre_strains = []

        if self.friction_strainer is not None:
            logger.info("Calculating friction-induced fibre strains")
            fibre_strains.append(self.friction_strainer.strains_from_local_seismograms(path, local_seismograms, fibre_displacements_initial))

        if self.pressure_strainer is not None:
            logger.info("Calculating pressure-induced fibre strains")
            fibre_strains.append(self.pressure_strainer.strains_from_local_seismograms(local_seismograms, path))

        return fibre_strains

    def _get_fibre_strains_on_disk(self,
                path: Path,
                fibre_displacements_initial: Signal,
                memory_batch_size: int,
                dataset: nc.Dataset,
                allow_attribute_overwrite: bool = False,
                compression: str = 'zlib',
                compression_level: int = 4
            ) -> list:
        """
        Get the optical fibre strains whilst keeping seismograms on disk
        """
        if self.pressure_strainer is not None:
            try:
                assert dataset.getncattr('water_depths_loaded')
                water_depths = Signal.load(dataset, 'water_depths')
            except:
                water_depths = None
        
        time_sample_count = dataset.variables['local_seismograms_real'].shape[1]
        if memory_batch_size is None:
            memory_batch_size = time_sample_count

        for time_sample_start in range(0, time_sample_count, memory_batch_size):
            time_sample_stop = min(time_sample_count, time_sample_start + memory_batch_size)

            if self.friction_strainer is not None and ('strain_friction_real' not in dataset.variables or dataset.getncattr('strain_friction_time_sample_stop') < time_sample_stop):
                try:
                    assert dataset.getncattr('fibre_displacements_time_sample_stop') >= time_sample_start
                    batch_fibre_displacements_initial = Signal.load(dataset, 'fibre_displacements', {Dimension.SAMPLES.name: max(0, time_sample_start - 2)}, {Dimension.SAMPLES.name: time_sample_start})
                except: batch_fibre_displacements_initial = None
                
                try:
                    assert dataset.getncattr('projected_seismograms_time_sample_stop') >= time_sample_stop
                    batch_projected_seismograms = Signal.load(dataset, 'projected_seismograms', {Dimension.SAMPLES.name: time_sample_start}, {Dimension.SAMPLES.name: time_sample_stop})
                except: batch_projected_seismograms = None
                
                try:
                    assert dataset.getncattr('fibre_displacements_time_sample_stop') >= time_sample_stop
                    batch_fibre_displacements = Signal.load(dataset, 'fibre_displacements', {Dimension.SAMPLES.name: time_sample_start}, {Dimension.SAMPLES.name: time_sample_stop})
                except: batch_fibre_displacements = None

                batch_return_values = list(self.friction_strainer.strains_from_local_seismograms(
                        path,
                        local_seismograms = Signal.load(dataset, 'local_seismograms', {Dimension.SAMPLES.name: time_sample_start}, {Dimension.SAMPLES.name: time_sample_stop}),
                        fibre_displacements_initial = batch_fibre_displacements_initial,
                        projected_seismograms = batch_projected_seismograms,
                        fibre_displacements = batch_fibre_displacements,
                        return_projected_seismograms = batch_projected_seismograms is None,
                        return_fibre_displacements = batch_fibre_displacements is None
                    ))

                if batch_projected_seismograms is None:
                    batch_return_values.pop(0).save(dataset, 'projected_seismograms', {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
                    dataset.setncattr('projected_seismograms_time_sample_stop', time_sample_stop)
                
                if batch_fibre_displacements is None:
                    batch_return_values.pop(0).save(dataset, 'fibre_displacements', {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
                    dataset.setncattr('fibre_displacements_time_sample_stop', time_sample_stop)
                
                batch_strain_friction = batch_return_values.pop(0)
                batch_strain_friction.save(dataset, 'strain_friction', {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
                dataset.setncattr('strain_friction_time_sample_stop', time_sample_stop)

            if self.pressure_strainer is not None and ('strain_pressure_real' not in dataset.variables or dataset.getncattr('strain_friction_time_sample_stop') < time_sample_stop):
                    try:
                        assert dataset.getncattr('normal_accelerations_time_sample_stop') >= time_sample_stop
                        batch_normal_accelerations = Signal.load(dataset, 'normal_accelerations', {Dimension.SAMPLES.name: time_sample_start}, {Dimension.SAMPLES.name: time_sample_stop})
                    except: batch_normal_accelerations = None
                    
                    try:
                        assert dataset.getncattr('differential_pressures_time_sample_stop') >= time_sample_stop
                        batch_differential_pressures = Signal.load(dataset, 'differential_pressures', {Dimension.SAMPLES.name: time_sample_start}, {Dimension.SAMPLES.name: time_sample_stop})
                    except: batch_differential_pressures = None

                    batch_return_values = list(self.pressure_strainer.strains_from_local_displacement(
                            path,
                            local_seismograms = Signal.load(dataset, 'local_seismograms', {Dimension.SAMPLES.name: time_sample_start}, {Dimension.SAMPLES.name: time_sample_stop}),
                            normal_accelerations = batch_normal_accelerations,
                            water_depths = water_depths,
                            differential_pressures = batch_differential_pressures,
                            return_normal_accelerations = batch_normal_accelerations is None,
                            return_water_depths = water_depths is None,
                            return_differential_pressures = batch_differential_pressures is None
                        ))

                    if batch_normal_accelerations is None:
                        batch_return_values.pop(0).save(dataset, 'normal_accelerations', {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
                        dataset.setncattr('normal_accelerations_time_sample_stop', time_sample_stop)
                    
                    if water_depths is None:
                        batch_return_values.pop(0).save(dataset, 'water_depths', allow_attribute_overwrite = allow_attribute_overwrite, compression = compression, compression_level = compression_level)
                    
                    if batch_differential_pressures is None:
                        batch_return_values.pop(0).save(dataset, 'differential_pressures', {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
                        dataset.setncattr('differential_pressures_time_sample_stop', time_sample_stop)
                    
                    batch_strain_pressure = batch_return_values.pop(0)
                    batch_strain_pressure.save(dataset, 'strain_pressure', {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
                    dataset.setncattr('strain_pressure_time_sample_stop', time_sample_stop)

        fibre_strains = []
        if self.friction_strainer is not None:
            fibre_strains.append(Signal.load(dataset, 'strains_friction'))
        if self.pressure_strainer is not None:
            fibre_strains.append(Signal.load(dataset, 'strains_pressure'))
        
        return fibre_strains

    @override
    def request_fibre_strains(self,
            path: Path,
            duration: float = None,
            request_batch_size: int = None,
            worker_count: int = 1,
            request_delay: float = 0.1,
            timeout_initial: float = 1,
            timeout_maximum: float = 600,
            fibre_displacements_initial: Signal = None,
            memory_batch_size: int = None,
            dataset: nc.Dataset = None,
            allow_attribute_overwrite: bool = False,
            compression: str = 'zlib',
            compression_level: int = 4
        ) -> Signal:
        """
        Request synthetic seismograms along the path from Syngine, and calculate friction- and pressure-induced fibre strain from it.
        Return the friction- and pressure-induced strains separately.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - duration [float]: duration from the earthquake origin for which to synthesize seismograms. If None, synthesize the whole event.
        - request_batch_size [int]: how many seismograms to request simultaneously; defaults to C
        - worker_count [int]: how many Syngine requests to make at most in parallel
        - request_delay [float]: minimum delay in seconds between launching two Syngine requests
        - timeout_initial [float]: timeout in seconds to wait after a failed Syngine request, before trying again. Each failed attempt, the timeout is doubled (exponential backoff).
        - timeout_maximum [float]: Upper bound on the exponential backoff timeout (see timeout_initial).
        - fibre_displacements_initial [Signal]: signal containing axial fibre displacements in m before the earthquake begins, shape [C, T', 1] with time dimension T' = 2. The last element on T' corresponds to the first time sample of the earthquake. Leave None to initialise fibre displacements with zeroes. See EarthquakeFrictionStrainer for more information.
        - memory_batch_size [int]: If None, keep all variables in memory. If not None, keep seismograms and other variables on disk, and process in batches of memory_batch_size time steps
        - dataset [nc.Dataset]: If not None, the file on disk from which to load or save local_seismograms. Loads seismograms from file instead of generating new ones, if possible. File is not erased after the function finishes.
        - allow_attribute_overwrite [bool]: If False, throws an error when you attempt to overwrite an existing dataset attribute on disk with a new value.
        - compression [str]: Compression algorithm to use for saving. If None, save uncompressed data. See https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables
        - compression_level [int]: How aggressively to compress. 0 = no compression. 1 = mild compression (fast, but large file). 9 = aggressive compression (slow, but small file)

        Outputs:
        - [Signal] signal containing friction-induced fibre strain, shape [C, T, 1], if the EarthquakeFrictionStrainer was initialised.
        - [Signal] signal containing pressure-induced fibre strain, shape [C, T, 1], if the EarthquakePressureStrainer was initialised.
        """
        if dataset is None or 'local_seismograms_real' not in dataset.variables:
            logger.info("Requesting local seismograms from Syngine")
            timeout = timeout_initial
            local_seismograms = None
            while local_seismograms is None:
                try:
                    local_seismograms = EarthquakeSynthesiser.request_local_seismograms(self, path, duration, batch_size, worker_count, request_delay)
                except (ClientHTTPException, HTTPError, ConnectionError, Timeout):
                    logger.warning(f"Local seismograms request failed; waiting {timeout} seconds before trying again")
                    time.sleep(timeout)
                    timeout = max(2 * timeout, timeout_maximum)

        if dataset is None:
            logger.info("Calculating fibre strains from local seismograms in memory")
            return self._get_fibre_strains_in_memory(path, local_seismograms, fibre_displacements_initial)

        if 'local_seismograms_real' in dataset.variables:
            assert dataset.variables['local_seismograms_real'].shape[0::2] == (path.vertex_count, 3) , f"local_seismograms saved in dataset must have shape [C ({path.vertex_count}), T, 3], but had shape {dataset.variables['local_seismograms_real'].shape}"
        else:
            logger.info(f"Saving local seismograms")
            local_seismograms.save(dataset, 'local_seismograms', allow_attribute_overwrite = allow_attribute_overwrite, compression = compression, compression_level = compression_level)

        logger.info(f"Calculating fibre strains from local seismograms on disk")
        return self._get_fibre_strains_on_disk(path, fibre_displacements_initial, memory_batch_size, dataset, allow_attribute_overwrite, compression, compression_level)

    @property
    def friction_strainer(self):
        """
        [EarthquakeFrictionStrainer] instance that obtains fibre strain from cable-floor friction.
        """
        return self._friction_strainer

    @friction_strainer.setter
    def friction_strainer(self, value):
        raise AttributeError("Cannot change friction strainer after instantiation; create a new instance instead")

    @property
    def pressure_strainer(self):
        """
        [EarthquakePressureStrainer] instance that obtains fibre strain from hydrostatic pressure changes.
        """
        return self._pressure_strainer

    @pressure_strainer.setter
    def pressure_strainer(self, value):
        raise AttributeError("Cannot change pressure strainer after instantiation; create a new instance instead")
