"""
A class that requests synthetic seismograms, and estimates strain from various mechanical effects, by inheriting from EarthquakeSynthesiser, EarthquakeSubmarine and EarthquakeTerrestrial.
"""
from configparser import ConfigParser
from typing import override
import logging

import numpy as np
import netCDF4 as nc
from obspy.clients.base import ClientHTTPException
from tqdm import tqdm

from .signal import Signal
from .path import Path
from .dataset import create_attributes, create_dimensions, create_groups, create_variables, write_variable, read_variable
from .constants import Dimension
from .perturbation_event import PerturbationEvent
from .earthquake_synthesiser import EarthquakeSynthesiser
from .earthquake_friction_strainer import EarthquakeFrictionStrainer
from .earthquake_pressure_strainer import EarthquakePressureStrainer

logger = logging.getLogger()

class Earthquake(
            PerturbationEvent,
            EarthquakeSynthesiser,
            EarthquakeFrictionStrainer,
            EarthquakePressureStrainer
        ):
    def __init__(self, parameters: ConfigParser):
        """
        Initialise the Earthquake. Check documentation of EarthquakeSynthesiser, EarthquakeFrictionStrainer and EarthquakePressureStrainer for the required parameters fields.
        In parameters, if friction_strain_coefficient = 0, fibre strain from cable-floor friction is disabled and cannot be enabled later.
        Similarly if pressure_strain_coefficient = 0, fibre strain from hydrostatic pressure is disabled and cannot be enabled later.
        The total material fibre strain calculated by Earthquake.request_fibre_strains() is friction_strain_coefficient * friction_strain + pressure_strain_coefficient * pressure_strain.
        """
        logger.info("Initialising Earthquake")

        EarthquakeSynthesiser.__init__(self, parameters)
        logger.info("Succesfully initialised EarthquakeSynthesiser")

        try:
            EarthquakeFrictionStrainer.__init__(self, parameters)
            self._friction_strainer_enabled = True
            logger.info("Succesfully initialised EarthquakeFrictionStrainer")
        except Exception as e:
            self._friction_strainer_enabled = False
            logger.info("Failed to initialise EarthquakeFrictionStrainer")
            raise e
            
        try:
            EarthquakePressureStrainer.__init__(self, parameters)
            self._pressure_strainer_enabled = True
            logger.info("Succesfully initialised EarthquakePressureStrainer")
        except Exception as e:
            self._pressure_strainer_enabled = False
            logger.info("Failed to initialise EarthquakePressureStrainer")
            raise e
            
        assert self.friction_strainer_enabled or self.pressure_strainer_enabled, f"Both EarthquakeFrictionStrainer and EarthquakePressureStrainer failed to initialise"

    @override
    def request_fibre_strains(self,
                path: Path,
                local_seismograms: Signal,
                projected_seismograms: Signal = None,
                fibre_displacements: Signal = None,
                normal_accelerations: Signal = None,
                water_depths: Signal = None,
                differential_pressures: Signal = None,
                projected_seismogram_initial: Signal = None,
                fibre_state_initial: Signal = None,
                timeout_initial: float = 1,
                timeout_maximum: float = 600,
            ):
        return self.strains_from_local_seismograms(
                    path,
                    local_seismograms,
                    projected_seismograms,
                    fibre_displacements,
                    normal_accelerations,
                    water_depths,
                    differential_pressures,
                    projected_seismogram_initial,
                    fibre_state_initial,
                    timeout_initial = timeout_initial,
                    timeout_maximum = timeout_maximum
                )

    def strains_from_local_seismograms(self,
            path: Path,
            local_seismograms: Signal,
            projected_seismograms: Signal = None,
            fibre_displacements: Signal = None,
            normal_accelerations: Signal = None,
            water_depths: Signal = None,
            differential_pressures: Signal = None,
            projected_seismogram_initial: Signal = None,
            fibre_state_initial: Signal = None,
            return_projected_seismograms: bool = False,
            return_fibre_displacements: bool = False,
            return_normal_accelerations: bool = False,
            return_water_depths: bool = False,
            return_differential_pressures: bool = False,
            return_projected_seismogram_final: bool = False,
            return_fibre_state_final: bool = False,
            timeout_initial: float = 1,
            timeout_maximum: float = 600,
        ) -> Signal:
        """
        Calculate friction- and pressure-induced fibre strain from local seismograms.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - local_seismograms [Signal, nc.Dataset]: If a Signal, preloaded local seismograms. If an empty nc.Dataset, writing target to save newly generated local seismograms. If a populated nc.Dataset, reading target to load local seismograms. If None, new seismograms are generated, and not saved.
        - projected_seismograms [Signal, nc.Dataset]: If a Signal, preloaded seismograms projected onto the fibre axial direction. If an empty nc.Dataset, writing target to save newly projected seismograms. If a populated nc.Dataset, reading source to load projected seismograms. If None, new seismograms are projected, and not saved.
        - fibre_displacements [Signal, nc.Dataset]: If a Signal, axial fibre displacements. If an empty nc.Dataset, writing target to save newly calculated displacements. If a populated nc.Dataset, reading source to load displacements. If None, new fibre displacements are calculated, and not saved.
        - normal_accelerations [Signal, nc.Dataset]: If a Signal, normal seafloor accelerations. If an empty nc.Dataset, writing target to save newly calculated accelerations. If a populated nc.Dataset, reading source to load accelerations. If None, new seafloor accelerations are calculated, and not saved.
        - water_depths [Signal, nc.Dataset]: If a Signal, bathymetric ocean depths along the fibre. If an empty nc.Dataset, writing target to save newly generated depths. If a populated nc.Dataset, reading source to load depths. If None, new ocean depths are generated, and not saved.
        - differential_pressures [Signal, nc.Dataset]: If a Signal, hydrostatic pressure changes along the fibre. If an empty nc.Dataset, writing target to save newly generated pressures. If a populated nc.Dataset, reading source to load pressures. If None, new hydrostatic pressures are generated, and not saved.
        - projected_seismogram_initial [Signal]: Signal containing the axial ground displacements in m before the Winkler simulation, shape [C, 1, 1]. Leave None to initialise with zeroes.
        - fibre_state_initial [Signal, nc.Dataset]: If a Signal, axial fibre displacements, velocities and accelerations in m, m/s and m/s^2 before the earthquake begins, shape [C - 2, 1, D = 3] as the fibre endpoint are fixed, where D indexes displacement, velocity and acceleration. Leave None to initialise fibre state with zeroes. See EarthquakeFrictionStrainer for more information.
        - return_projected_seismograms [bool]: If True, return the projected seismograms used to calculate friction-induced strain, shape [C, T, 1].
        - return_fibre_displacements [bool]: If True, return the axial fibre displacements used to calculate friction-induced strain, shape [C, T, 1].
        - return_projected_seismogram_final [bool]: If True, return the projected seismogram at the very end of the simulation, shape [C, 1, 1].
        - return_fibre_state_final [bool]: If True, return the fibre state (see EarthquakePressureStrainer) at the very end of the simulation.
        - timeout_initial [float]: timeout in seconds to wait after a failed Syngine request, before trying again. Each failed attempt, the timeout is doubled (exponential backoff).
        - timeout_maximum [float]: Upper bound on the exponential backoff timeout (see timeout_initial).
        
        Outputs:
        - [Signal] if return_projected_seismograms is True, the obtained projected seismograms in m, shape [C, T, 1].
        - [Signal] if return_fibre_displacements is True, the obtained axial fibre displacements in m, shape [C, T, 1].
        - [Signal] if return_normal_accelerations is True, the obtained normal accelerations in m/s2, shape [C-1, T, 1].
        - [Signal] if return_water_depths is True, the obtained water depths in m, shape [C-1, 1, 1].
        - [Signal] if return_differential_pressures is True, the obtained differential pressures in Pa, shape [C-1, T, 1].
        - [Signal] if return_projected_seismogram_final is True, the final projected seismogram in m, shape [C, 1, 1]
        - [Signal] if return_fibre_state_final is True, the final axial Winkler-time fibre state (displacements in m, velocity in m/s, acceleration in m/s^2), shape [C - 2, 1, D = 3].
        - [Signal] None if the EarthquakeFrictionStrainer was disabled, or signal containing friction-induced fibre strain, shape [C, T, 1].
        - [Signal] None if the EarthquakePressureStrainer was disabled, or signal containing pressure-induced fibre strain, shape [C, T, 1].
        """
        intermediate_return_values = []
        final_return_values = []
        strain_return_values = []
        if self.friction_strainer_enabled:
            return_values = list(EarthquakeFrictionStrainer.strains_from_local_seismograms(
                    self,
                    path,
                    local_seismograms                  = local_seismograms,
                    projected_seismograms              = projected_seismograms,
                    fibre_displacements                = fibre_displacements,
                    projected_seismogram_initial       = projected_seismogram_initial,
                    # fibre_displacements_initial        = batch_fibre_displacements_initial,
                    fibre_state_initial                = fibre_state_initial,
                    return_projected_seismograms       = return_projected_seismograms,
                    return_fibre_displacements         = return_fibre_displacements,
                    return_projected_seismogram_final  = return_projected_seismogram_final,
                    # return_fibre_displacements_winkler = True
                    return_fibre_state_final           = return_fibre_state_final
                ))

            for return_value in (return_projected_seismograms, return_fibre_displacements):
                if return_value:
                    intermediate_return_values.append(return_values.pop(0))
            for return_value in (return_projected_seismogram_final, return_fibre_state_final):
                if return_value:
                    final_return_values.append(return_values.pop(0))
            strain_return_values.append(return_values.pop(0))
            assert len(return_values) == 0, f"friction_strainer return_values contains {len(return_values)} more variables than expected"

        else:
            assert not return_projected_seismogram and \
                    not return_fibre_displacements and \
                    not return_projected_seismogram_final and \
                    not return_fibre_state_final, \
                    f"Earthquake friction strainer is disabled, so return_projected_seismogram, return_fibre_displacements, return_projected_seismogram_final, and return_fibre_state_final must all be False"
            strain_return_values.append(None)

        if self.pressure_strainer_enabled:
            return_values = list(EarthquakePressureStrainer.strains_from_local_seismograms(
                    self,
                    path,
                    local_seismograms             = local_seismograms,
                    normal_accelerations          = normal_accelerations,
                    water_depths                  = water_depths,
                    differential_pressures        = differential_pressures,
                    return_normal_accelerations   = return_normal_accelerations,
                    return_water_depths           = return_water_depths,
                    return_differential_pressures = return_differential_pressures
                ))

            for return_value in (return_normal_accelerations, return_water_depths, return_differential_pressures):
                if return_value:
                    intermediate_return_values.append(return_values.pop(0))
            strain_return_values.append(return_values.pop(0))
            assert len(return_values) == 0, f"pressure_strainer return_values contains {len(return_values)} more variables than expected"

        else:
            assert not return_normal_accelerations and \
                    not return_water_depths and \
                    not return_differential_pressures, \
                    f"Earthquake pressure strainer is disabled, so return_normal_accelerations, return_water_depths, and return_differential_pressures must be False"
            strain_return_values.append(None)
                
        logger.info("Returning fibre strains")
        return [*intermediate_return_values, *final_return_values, *strain_return_values]

    # @override
    # def request_fibre_strains(self,
    #         path: Path,
    #         duration: float = None,
    #         request_batch_size: int = None,
    #         worker_count: int = 1,
    #         request_delay: float = 0.1,
    #         timeout_initial: float = 1,
    #         timeout_maximum: float = 600,
    #         memory_batch_size: int = None,
    #         local_seismograms: (Signal, nc.Dataset) = None,
    #         projected_seismograms: (Signal, nc.Dataset) = None,
    #         fibre_displacements: (Signal, nc.Dataset) = None,
    #         strain_friction: (Signal, nc.Dataset) = None,
    #         normal_accelerations: (Signal, nc.Dataset) = None,
    #         water_depths: (Signal, nc.Dataset) = None,
    #         differential_pressures: (Signal, nc.Dataset) = None,
    #         strain_pressure: (Signal, nc.Dataset) = None,
    #         projected_seismogram_initial: (Signal, nc.Dataset) = None,
    #         # fibre_displacements_initial: (Signal, nc.Dataset) = None,
    #         fibre_state_initial: (Signal, nc.Dataset) = None,
    #         allow_attribute_overwrite: bool = False,
    #         compression: str = 'zlib',
    #         compression_level: int = 4
    #     ) -> Signal:
    #     """
    #     Request synthetic seismograms along the path from Syngine, and calculate friction- and pressure-induced fibre strain from it.
    #     Return the friction- and pressure-induced strains separately.

    #     Inputs:
    #     - path [Path]: Fibre path with C vertices
    #     - duration [float]: duration from the earthquake origin for which to synthesize seismograms. If None, synthesize the whole event.
    #     - request_batch_size [int]: how many seismograms to request simultaneously; defaults to C
    #     - worker_count [int]: how many Syngine requests to make at most in parallel
    #     - request_delay [float]: minimum delay in seconds between launching two Syngine requests
    #     - timeout_initial [float]: timeout in seconds to wait after a failed Syngine request, before trying again. Each failed attempt, the timeout is doubled (exponential backoff).
    #     - timeout_maximum [float]: Upper bound on the exponential backoff timeout (see timeout_initial).
    #     - memory_batch_size [int]: If None, keep all variables in memory. If not None, keep seismograms and other variables on disk, and process in batches of memory_batch_size time steps
    #     - local_seismograms [Signal, nc.Dataset]: If a Signal, preloaded local seismograms. If an empty nc.Dataset, writing target to save newly generated local seismograms. If a populated nc.Dataset, reading target to load local seismograms. If None, new seismograms are generated, and not saved.
    #     - projected_seismograms [Signal, nc.Dataset]: If a Signal, preloaded seismograms projected onto the fibre axial direction. If an empty nc.Dataset, writing target to save newly projected seismograms. If a populated nc.Dataset, reading source to load projected seismograms. If None, new seismograms are projected, and not saved.
    #     - fibre_displacements [Signal, nc.Dataset]: If a Signal, axial fibre displacements. If an empty nc.Dataset, writing target to save newly calculated displacements. If a populated nc.Dataset, reading source to load displacements. If None, new fibre displacements are calculated, and not saved.
    #     - strain_friction [Signal, nc.Dataset]: If a Signal, fibre strain from cable-floor friction. If an empty nc.Dataset, writing target to save newly calculated strains. If a populated nc.Dataset, reading source to load strains. If None, new fibre strains are calculated, and not saved.
    #     - normal_accelerations [Signal, nc.Dataset]: If a Signal, normal seafloor accelerations. If an empty nc.Dataset, writing target to save newly calculated accelerations. If a populated nc.Dataset, reading source to load accelerations. If None, new seafloor accelerations are calculated, and not saved.
    #     - water_depths [Signal, nc.Dataset]: If a Signal, bathymetric ocean depths along the fibre. If an empty nc.Dataset, writing target to save newly generated depths. If a populated nc.Dataset, reading source to load depths. If None, new ocean depths are generated, and not saved.
    #     - differential_pressures [Signal, nc.Dataset]: If a Signal, hydrostatic pressure changes along the fibre. If an empty nc.Dataset, writing target to save newly generated pressures. If a populated nc.Dataset, reading source to load pressures. If None, new hydrostatic pressures are generated, and not saved.
    #     - strain_pressure [Signal, nc.Dataset]: If a Signal, fibre strain from hydrostatic pressure. If an empty nc.Dataset, writing target to save newly calculated strains. If a populated nc.Dataset, reading source to load strains. If None, new fibre strains are calculated, and not saved.
    #     - projected_seismogram_initial [Signal]: Signal containing the axial ground displacements in m before the Winkler simulation, shape [C, B, 1] where B is the number of memory batches. Leave None to initialise with zeroes.
    #     # - fibre_displacements_initial [Signal, nc.Dataset]: If a Signal, axial fibre displacements in m before the earthquake begins, shape [C, T', 1] with time dimension T' <= 2. The last element on T' corresponds to the first time sample of the earthquake. Leave None to initialise fibre displacements with zeroes. See EarthquakeFrictionStrainer for more information.
    #     - fibre_state_initial [Signal, nc.Dataset]: If a Signal, axial fibre displacements, velocities and accelerations in m, m/s and m/s^2 before the earthquake begins, shape [C - 2, B, D = 3] as the fibre endpoint are fixed, where B is the number of memory batches, and D indexes displacement, velocity and acceleration. Leave None to initialise fibre state with zeroes. See EarthquakeFrictionStrainer for more information.
    #     - allow_attribute_overwrite [bool]: If False, throws an error when you attempt to overwrite an existing dataset attribute on disk with a new value.
    #     - compression [str]: Compression algorithm to use for saving. If None, save uncompressed data. See https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables
    #     - compression_level [int]: How aggressively to compress. 0 = no compression. 1 = mild compression (fast, but large file). 9 = aggressive compression (slow, but small file)

    #     Outputs:
    #     - [Signal] signal containing friction-induced fibre strain, shape [C, T, 1], if the EarthquakeFrictionStrainer was initialised.
    #     - [Signal] signal containing pressure-induced fibre strain, shape [C, T, 1], if the EarthquakePressureStrainer was initialised.
    #     """
    #     local_seismograms                        = self._prepare_local_seismograms(path, duration, request_batch_size, worker_count, request_delay, timeout_initial, timeout_maximum, local_seismograms, allow_attribute_overwrite, compression, compression_level)
    #     water_depths_loaded, water_depths_signal = self._prepare_water_depths(water_depths)
    #     time_sample_count, memory_batch_size, strains_friction, strains_pressure = self._prepare_strain_postprocessing(local_seismograms, strain_friction, strain_pressure, memory_batch_size)

    #     # batch_fibre_displacements_initial = self._get_signal(fibre_displacements_initial, allow_none = True)
    #     batch_projected_seismogram_final = None
    #     batch_fibre_state_final = None
    #     for batch_index, time_sample_start in enumerate(range(0, time_sample_count, memory_batch_size)):
    #         print(f"Calculating fibre strains from seismograms (memory batch {batch_index} of {int(np.ceil(time_sample_count / memory_batch_size))})")
    #         time_sample_stop = min(time_sample_count, time_sample_start + memory_batch_size)

    #         if self.friction_strainer_enabled and not self._variable_loaded(strain_friction, time_sample_stop):
    #             batch_projected_seismogram_initial = self._get_signal(projected_seismogram_initial, batch_index,       batch_index + 1,  allow_none = True)
    #             if batch_projected_seismogram_initial is None:
    #                 batch_projected_seismogram_initial = batch_projected_seismogram_final
                
    #             batch_fibre_state_initial          = self._get_signal(fibre_state_initial,          batch_index,       batch_index + 1,  allow_none = True)
    #             if batch_fibre_state_initial is None:
    #                 batch_fibre_state_initial = batch_fibre_state_final
                
    #             batch_projected_seismograms        = self._get_signal(projected_seismograms,        time_sample_start, time_sample_stop, allow_none = True)
    #             batch_fibre_displacements          = self._get_signal(fibre_displacements,          time_sample_start, time_sample_stop, allow_none = True)
        
    #             batch_return_values = list(EarthquakeFrictionStrainer.strains_from_local_seismograms(
    #                     self,
    #                     path,
    #                     local_seismograms                  = self._get_signal(local_seismograms, time_sample_start, time_sample_stop),
    #                     projected_seismograms              = batch_projected_seismograms,
    #                     fibre_displacements                = batch_fibre_displacements,
    #                     projected_seismogram_initial       = batch_projected_seismogram_initial,
    #                     # fibre_displacements_initial        = batch_fibre_displacements_initial,
    #                     fibre_state_initial                = batch_fibre_state_initial,
    #                     return_projected_seismograms       = batch_projected_seismograms is None and isinstance(projected_seismograms, nc.Dataset),
    #                     return_fibre_displacements         = batch_fibre_displacements is None and isinstance(fibre_displacements, nc.Dataset),
    #                     return_projected_seismogram_final  = True,
    #                     # return_fibre_displacements_winkler = True
    #                     return_fibre_state_final           = True
    #                 ))

    #             batch_projected_seismogram_final = batch_return_values[-3]
    #             batch_fibre_state_final = batch_return_values[-2]
    #             self._save_friction_strainer_batch_results(batch_return_values, batch_index, time_sample_start, projected_seismograms, fibre_displacements, projected_seismogram_initial, fibre_state_initial, strain_friction, strains_friction, batch_projected_seismograms, batch_fibre_displacements, batch_projected_seismogram_final, batch_fibre_state_final, allow_attribute_overwrite, compression, compression_level)

    #         if self.pressure_strainer_enabled and not self._variable_loaded(strain_pressure, time_sample_stop):
    #             batch_normal_accelerations   = self._get_signal(normal_accelerations, time_sample_start, time_sample_stop, allow_none = True)
    #             batch_differential_pressures = self._get_signal(differential_pressures, time_sample_start, time_sample_stop, allow_none = True)
                
    #             batch_return_values = list(EarthquakePressureStrainer.strains_from_local_seismograms(
    #                     self,
    #                     path,
    #                     local_seismograms             = self._get_signal(local_seismograms, time_sample_start, time_sample_stop),
    #                     normal_accelerations          = batch_normal_accelerations,
    #                     water_depths                  = water_depths_signal,
    #                     differential_pressures        = batch_differential_pressures,
    #                     return_normal_accelerations   = batch_normal_accelerations is None and isinstance(normal_accelerations, nc.Dataset),
    #                     return_water_depths           = not water_depths_loaded,
    #                     return_differential_pressures = batch_differential_pressures is None and isinstance(differential_pressures, nc.Dataset)
    #                 ))


    #             water_depths_loaded = self._save_pressure_strainer_batch_results(batch_return_values, time_sample_start, normal_accelerations, water_depths, differential_pressures, batch_normal_accelerations, water_depths_loaded, batch_differential_pressures, strain_pressure, strains_pressure, allow_attribute_overwrite, compression, compression_level)
        
    #     fibre_strains = self._accumulate_fibre_strains(strain_friction, strains_friction, strain_pressure, strains_pressure)
        
    #     logger.info("Returning fibre strains")
    #     return fibre_strains

    # def _prepare_local_seismograms(self, path, duration, request_batch_size, worker_count, request_delay, timeout_initial, timeout_maximum, local_seismograms, allow_attribute_overwrite, compression, compression_level):
    #     if not self._variable_loaded(local_seismograms):
    #         logger.info("Requesting local seismograms from Syngine")
    #         # local_seismograms_signal = self._request_exponential_backoff(path, duration, request_batch_size, worker_count, request_delay, timeout_initial, timeout_maximum)
    #         local_seismograms_signal = self.request_local_seismograms(path, duration, request_batch_size, worker_count, request_delay, timeout_initial, timeout_maximum)

    #         if local_seismograms is None:
    #             local_seismograms = local_seismograms_signal
    #         else:
    #             logger.info(f"Saving local seismograms")
    #             local_seismograms_signal.save(local_seismograms, allow_attribute_overwrite = allow_attribute_overwrite, compression = compression, compression_level = compression_level)
    #             del local_seismograms_signal
    #     else:
    #         local_seismograms_shape = self._variable_shape(local_seismograms)
    #         assert local_seismograms_shape[0::2] == (path.vertex_count, 3), f"local_seismograms saved in dataset must have shape [C ({path.vertex_count}), T, 3], but had shape {local_seismograms_shape}"
        
    #     logger.info(f"Using local seismograms {"from disk" if isinstance(local_seismograms, nc.Dataset) else "in memory"}")

    #     return local_seismograms

    # def _prepare_water_depths(self, water_depths):
    #     water_depths_signal = None
    #     water_depths_loaded = False
    #     if self.pressure_strainer_enabled and self._variable_loaded(water_depths):
    #         water_depths_signal = self._get_signal(water_depths)
    #         water_depths_loaded = True

    #     return water_depths_loaded, water_depths_signal

    # def _prepare_strain_postprocessing(self, local_seismograms, strain_friction, strain_pressure, memory_batch_size):
    #     time_sample_count = self._variable_shape(local_seismograms)[1]
        
    #     if memory_batch_size is None:
    #         memory_batch_size = time_sample_count

    #     strains = [None, None]
    #     for index, (strain, strainer_enabled) in enumerate(zip((strain_friction, strain_pressure), (self.friction_strainer_enabled, self.pressure_strainer_enabled))):
    #         if strainer_enabled:
    #             if strain is None:
    #                 strains[index] = []
    #             elif isinstance(strain, Signal):
    #                 assert self._variable_loaded(strain_friction, time_sample_count), f"Precomputed strain_friction Signal was passed but didn't match seismogram time steps"
        
    #     return time_sample_count, memory_batch_size, *strains
        
    # # def _prepare_batch_fibre_displacements_initial(self, time_sample_start, memory_batch_size, fibre_displacements_initial, fibre_displacements):
    # #     if self._variable_loaded(fibre_displacements_initial) and time_sample_start > 0:
    # #         batch_fibre_displacements_initial = self._get_signal(fibre_displacements, max(0, time_sample_start - 2), time_sample_start)
    # #     elif self._variable_loaded(fibre_displacements_initial):
    # #         assert memory_batch_size >= 2, f"memory_batch_size must be >= 2" # If memory_batch_size = 1, we'd need to take one time sample from fibre_displacements_initial and one from fibre_displacements, which I'm too lazy to program
    # #         batch_fibre_displacements_initial = self._get_signal(fibre_displacements_initial, -2)
    # #     else:
    # #         batch_fibre_displacements_initial = None
        
    # #     return batch_fibre_displacements_initial

    # # def _save_friction_strainer_batch_results(self, batch_return_values, time_sample_start, projected_seismograms, fibre_displacements_initial, fibre_displacements, batch_projected_seismograms, batch_fibre_displacements_initial, batch_fibre_displacements, strain_friction, strains_friction, allow_attribute_overwrite, compression, compression_level):
    # def _save_friction_strainer_batch_results(self, batch_return_values, batch_index, time_sample_start, projected_seismograms, fibre_displacements, projected_seismogram_initial, fibre_state_initial, strain_friction, strains_friction, batch_projected_seismograms, batch_fibre_displacements, batch_projected_seismogram_final, batch_fibre_state_final, allow_attribute_overwrite, compression, compression_level):
    #     for signal, signal_name, batch_initial_value in zip((projected_seismograms, fibre_displacements), ("projected seismograms", "fibre displacements"), (batch_projected_seismograms, batch_fibre_displacements)):
    #         if batch_initial_value is None and isinstance(signal, nc.Dataset):
    #             logger.info(f"Saving {signal_name}")
    #             batch_return_values.pop(0).save(signal, {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)

    #     for signal, signal_name, batch_initial_value in zip((projected_seismogram_initial, fibre_state_initial), ("final projected seismogram", "final fibre state"), (batch_projected_seismogram_final, batch_fibre_state_final)):
    #         logger.info(f"Saving {signal_name}")
    #         signal_to_save = batch_return_values.pop(0)
    #         if signal_to_save is not None:
    #             signal_to_save.save(signal, {Dimension.SAMPLES.name: batch_index + 1}, allow_attribute_overwrite, compression, compression_level)

    #     batch_strain_friction = batch_return_values.pop(0)
    #     if strain_friction is None:
    #         logger.info("Accumulating friction-induced strain in memory")
    #         strains_friction.append(batch_strain_friction)
    #     else:
    #         logger.info("Saving friction-induced strain")
    #         batch_strain_friction.save(strain_friction, {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
    
    # def _save_pressure_strainer_batch_results(self, batch_return_values, time_sample_start, normal_accelerations, water_depths, differential_pressures, batch_normal_accelerations, water_depths_loaded, batch_differential_pressures, strain_pressure, strains_pressure, allow_attribute_overwrite, compression, compression_level):
    #     if not water_depths_loaded:
    #         water_depths_signal = batch_return_values.pop(1 if batch_normal_accelerations is None and isinstance(normal_accelerations, nc.Dataset) else 0)
    #         water_depths_loaded = True
    #         if isinstance(water_depths, nc.Dataset):
    #             logger.info("Saving water depths")
    #             water_depths_signal.save(water_depths, allow_attribute_overwrite = allow_attribute_overwrite, compression = compression, compression_level = compression_level)
        
    #     for signal, signal_name, batch_initial_value in zip((normal_accelerations, differential_pressures), ("normal accelerations", "differential pressures"), (batch_normal_accelerations, batch_differential_pressures)):
    #         if batch_initial_value is None and isinstance(signal, nc.Dataset):
    #             logger.info(f"Saving {signal_name}")
    #             batch_return_values.pop(0).save(signal, {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)
        
    #     batch_strain_pressure = batch_return_values.pop(0)
    #     if strain_pressure is None:
    #         logger.info("Accumulating pressure-induced strain in memory")
    #         strains_pressure.append(batch_strain_pressure)
    #     else:
    #         logger.info("Saving pressure-induced strain")
    #         batch_strain_pressure.save(strain_pressure, {Dimension.SAMPLES.name: time_sample_start}, allow_attribute_overwrite, compression, compression_level)

    #     return water_depths_loaded

    # def _accumulate_fibre_strains(self, strain_friction, strains_friction, strain_pressure, strains_pressure):
    #     fibre_strains = []
    #     for strainer_enabled, strains, strain_source in zip((self.friction_strainer_enabled, self.pressure_strainer_enabled), (strains_friction, strains_pressure), (strain_friction, strain_pressure)):
    #         if strainer_enabled:
    #             if strain_source is None:
    #                 fibre_strains.append(Signal(
    #                         np.concatenate([strain.samples_time for strain in strains], axis = strains[-1].sample_axis),
    #                         strains[-1].sample_rate,
    #                     ))
    #             else:
    #                 fibre_strains.append(self._get_signal(strain_source))

    #     return fibre_strains

    # def _variable_loaded(self, signal: (Signal, nc.Dataset), time_index_stop: int = None):
    #     """
    #     Return True if a variable is present in the Signal/nc.Dataset, or False otherwise.
    #     """
    #     if signal is None:
    #         return False

    #     if isinstance(signal, Signal):
    #         return signal.shape[signal.samples_axis] >= time_index_stop

    #     if 'samples_real' not in signal.variables:
    #         return False

    #     if time_index_stop is None:
    #         return True
            
    #     return signal.variables['samples_real'].shape[signal.getncattr('sample_axis')] >= time_index_stop

    # def _get_signal(self, signal: (Signal, nc.Dataset), start_sample = None, stop_sample = None, allow_none: bool = False):
    #     """
    #     Always returns a Signal. If allow_none is False, assumes _variable_loaded(signal, stop_sample) returned True
    #     """
    #     if isinstance(signal, Signal) and (stop_sample is None or signal.shape[signal.sample_axis] >= stop_sample):
    #         return signal[start_sample:stop_sample]

    #     if isinstance(signal, nc.Dataset) and 'samples_real' in signal.variables and (stop_sample is None or signal.variables['samples_real'].shape[signal.getncattr('sample_axis')] >= stop_sample):
    #         return Signal.load(signal, {Dimension.SAMPLES.name: start_sample} if start_sample is not None else {}, {Dimension.SAMPLES.name: stop_sample} if stop_sample is not None else {})
        
    #     assert allow_none, f"_get_signal didn't return a value, and allow_none was set to False"
    #     return None
    
    # def _variable_shape(self, signal: (Signal, nc.Dataset)):
    #     """
    #     Assumes that _variable_loaded(signal) returned True
    #     """
    #     if isinstance(signal, Signal):
    #         return signal.shape
        
    #     else:
    #         return signal.variables['samples_real'].shape

    # def _variable_attribute(self, signal: (Signal, nc.Dataset), attribute):
    #     """
    #     Assumes that _variable_loaded(signal) returned True
    #     """
    #     if isinstance(signal, Signal):
    #         return getattr(signal, attribute)
        
    #     return signal.getncattr(attribute)

    @property
    def friction_strainer_enabled(self):
        """
        [bool] whether the EarthquakePressureStrainer of this Earthquake, which obtains fibre strain from cable-floor friction, was initialised sucessfully.
        """
        return self._friction_strainer_enabled

    @friction_strainer_enabled.setter
    def friction_strainer_enabled(self, value):
        raise AttributeError("Cannot enable or disable friction strainer after instantiation; create a new instance instead")

    @property
    def pressure_strainer_enabled(self):
        """
        [bool] whether the EarthquakePressureStrainer of this Earthquake, which obtains fibre strain from hydrostatic pressure changes, was initialised sucessfully.
        """
        return self._pressure_strainer_enabled

    @pressure_strainer_enabled.setter
    def pressure_strainer_enabled(self, value):
        raise AttributeError("Cannot enable or disable pressure strainer after instantiation; create a new instance instead")
