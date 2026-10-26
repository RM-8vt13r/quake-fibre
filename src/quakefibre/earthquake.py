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

    # def strains_from_local_seismograms(self,
    #         path: Path,
    #         local_seismograms: Signal,
    #         projected_seismograms: Signal = None,
    #         fibre_displacements: Signal = None,
    #         normal_accelerations: Signal = None,
    #         water_depths: Signal = None,
    #         differential_pressures: Signal = None,
    #         projected_seismogram_initial: Signal = None,
    #         fibre_state_initial: Signal = None,
    #         return_projected_seismograms: bool = False,
    #         return_fibre_displacements: bool = False,
    #         return_normal_accelerations: bool = False,
    #         return_water_depths: bool = False,
    #         return_differential_pressures: bool = False,
    #         return_projected_seismogram_final: bool = False,
    #         return_fibre_state_final: bool = False
    #     ) -> Signal:
    #     """
    #     Calculate friction- and pressure-induced fibre strain from local seismograms.

    #     Inputs:
    #     - path [Path]: Fibre path with C vertices
    #     - local_seismograms [Signal, nc.Dataset]: If a Signal, preloaded local seismograms. If an empty nc.Dataset, writing target to save newly generated local seismograms. If a populated nc.Dataset, reading target to load local seismograms. If None, new seismograms are generated, and not saved.
    #     - projected_seismograms [Signal, nc.Dataset]: If a Signal, preloaded seismograms projected onto the fibre axial direction. If an empty nc.Dataset, writing target to save newly projected seismograms. If a populated nc.Dataset, reading source to load projected seismograms. If None, new seismograms are projected, and not saved.
    #     - fibre_displacements [Signal, nc.Dataset]: If a Signal, axial fibre displacements. If an empty nc.Dataset, writing target to save newly calculated displacements. If a populated nc.Dataset, reading source to load displacements. If None, new fibre displacements are calculated, and not saved.
    #     - normal_accelerations [Signal, nc.Dataset]: If a Signal, normal seafloor accelerations. If an empty nc.Dataset, writing target to save newly calculated accelerations. If a populated nc.Dataset, reading source to load accelerations. If None, new seafloor accelerations are calculated, and not saved.
    #     - water_depths [Signal, nc.Dataset]: If a Signal, bathymetric ocean depths along the fibre. If an empty nc.Dataset, writing target to save newly generated depths. If a populated nc.Dataset, reading source to load depths. If None, new ocean depths are generated, and not saved.
    #     - differential_pressures [Signal, nc.Dataset]: If a Signal, hydrostatic pressure changes along the fibre. If an empty nc.Dataset, writing target to save newly generated pressures. If a populated nc.Dataset, reading source to load pressures. If None, new hydrostatic pressures are generated, and not saved.
    #     - projected_seismogram_initial [Signal]: Signal containing the axial ground displacements in m before the Winkler simulation, shape [C, 1, 1]. Leave None to initialise with zeroes.
    #     - fibre_state_initial [Signal, nc.Dataset]: If a Signal, axial fibre displacements, velocities and accelerations in m, m/s and m/s^2 before the earthquake begins, shape [C - 2, 1, D = 3] as the fibre endpoint are fixed, where D indexes displacement, velocity and acceleration. Leave None to initialise fibre state with zeroes. See EarthquakeFrictionStrainer for more information.
    #     - return_projected_seismograms [bool]: If True, return the projected seismograms used to calculate friction-induced strain, shape [C, T, 1].
    #     - return_fibre_displacements [bool]: If True, return the axial fibre displacements used to calculate friction-induced strain, shape [C, T, 1].
    #     - return_projected_seismogram_final [bool]: If True, return the projected seismogram at the very end of the simulation, shape [C, 1, 1].
    #     - return_fibre_state_final [bool]: If True, return the fibre state (see EarthquakePressureStrainer) at the very end of the simulation.
        
    #     Outputs:
    #     - [Signal] if return_projected_seismograms is True, the obtained projected seismograms in m, shape [C, T, 1].
    #     - [Signal] if return_fibre_displacements is True, the obtained axial fibre displacements in m, shape [C, T, 1].
    #     - [Signal] if return_normal_accelerations is True, the obtained normal accelerations in m/s2, shape [C-1, T, 1].
    #     - [Signal] if return_water_depths is True, the obtained water depths in m, shape [C-1, 1, 1].
    #     - [Signal] if return_differential_pressures is True, the obtained differential pressures in Pa, shape [C-1, T, 1].
    #     - [Signal] if return_projected_seismogram_final is True, the final projected seismogram in m, shape [C, 1, 1]
    #     - [Signal] if return_fibre_state_final is True, the final axial Winkler-time fibre state (displacements in m, velocity in m/s, acceleration in m/s^2), shape [C - 2, 1, D = 3].
    #     - [Signal] None if the EarthquakeFrictionStrainer was disabled, or signal containing friction-induced fibre strain, shape [C, T, 1].
    #     - [Signal] None if the EarthquakePressureStrainer was disabled, or signal containing pressure-induced fibre strain, shape [C, T, 1].
    #     """
    #     intermediate_return_values = []
    #     final_return_values = []
    #     strain_return_values = []
    #     if self.friction_strainer_enabled:
    #         return_values = list(EarthquakeFrictionStrainer.strains_from_local_seismograms(
    #                 self,
    #                 path,
    #                 local_seismograms                  = local_seismograms,
    #                 projected_seismograms              = projected_seismograms,
    #                 fibre_displacements                = fibre_displacements,
    #                 projected_seismogram_initial       = projected_seismogram_initial,
    #                 # fibre_displacements_initial        = batch_fibre_displacements_initial,
    #                 fibre_state_initial                = fibre_state_initial,
    #                 return_projected_seismograms       = return_projected_seismograms,
    #                 return_fibre_displacements         = return_fibre_displacements,
    #                 return_projected_seismogram_final  = return_projected_seismogram_final,
    #                 # return_fibre_displacements_winkler = True
    #                 return_fibre_state_final           = return_fibre_state_final
    #             ))

    #         for return_value in (return_projected_seismograms, return_fibre_displacements):
    #             if return_value:
    #                 intermediate_return_values.append(return_values.pop(0))
    #         for return_value in (return_projected_seismogram_final, return_fibre_state_final):
    #             if return_value:
    #                 final_return_values.append(return_values.pop(0))
    #         strain_return_values.append(return_values.pop(0))
    #         assert len(return_values) == 0, f"friction_strainer return_values contains {len(return_values)} more variables than expected"

    #     else:
    #         assert not return_projected_seismogram and \
    #                 not return_fibre_displacements and \
    #                 not return_projected_seismogram_final and \
    #                 not return_fibre_state_final, \
    #                 f"Earthquake friction strainer is disabled, so return_projected_seismogram, return_fibre_displacements, return_projected_seismogram_final, and return_fibre_state_final must all be False"
    #         strain_return_values.append(None)

    #     if self.pressure_strainer_enabled:
    #         return_values = list(EarthquakePressureStrainer.strains_from_local_seismograms(
    #                 self,
    #                 path,
    #                 local_seismograms             = local_seismograms,
    #                 normal_accelerations          = normal_accelerations,
    #                 water_depths                  = water_depths,
    #                 differential_pressures        = differential_pressures,
    #                 return_normal_accelerations   = return_normal_accelerations,
    #                 return_water_depths           = return_water_depths,
    #                 return_differential_pressures = return_differential_pressures
    #             ))

    #         for return_value in (return_normal_accelerations, return_water_depths, return_differential_pressures):
    #             if return_value:
    #                 intermediate_return_values.append(return_values.pop(0))
    #         strain_return_values.append(return_values.pop(0))
    #         assert len(return_values) == 0, f"pressure_strainer return_values contains {len(return_values)} more variables than expected"

    #     else:
    #         assert not return_normal_accelerations and \
    #                 not return_water_depths and \
    #                 not return_differential_pressures, \
    #                 f"Earthquake pressure strainer is disabled, so return_normal_accelerations, return_water_depths, and return_differential_pressures must be False"
    #         strain_return_values.append(None)
                
    #     logger.info("Returning fibre strains")
    #     return [*intermediate_return_values, *final_return_values, *strain_return_values]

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
            timeout_initial: float = None,
            timeout_maximum: float = None
        ) -> Signal:
        """
        Calculate friction- and pressure-induced fibre strain from local seismograms.

        Inputs:
        - path [Path]: Fibre path with C vertices.
        - local_seismograms [Signal]: Local seismograms to calculate strains from.
        - projected_seismograms [Signal]: Seismograms projected onto the fibre axial direction. Leave None to project new seismograms.
        - fibre_displacements [Signal]: Axial fibre displacements. Leave None to calculate new fibre displacements.
        - normal_accelerations [Signal]: Normal seafloor accelerations. Leave None to calculate new seafloor accelerations.
        - water_depths [Signal]: Bathymetric ocean depths along the fibre. Leave None to request new ocean depths.
        - differential_pressures [Signal]: Hydrostatic pressure changes along the fibre. Leave None to generate new hydrostatic pressures.
        - projected_seismogram_initial [Signal]: The axial ground displacements in m before the Winkler simulation, shape [C, 1, 1]. Leave None to initialise with zeroes.
        - fibre_state_initial [Signal]: If a Signal, axial fibre displacements, velocities and accelerations in m, m/s and m/s^2 before the earthquake begins, shape [C - 2, 1, D = 3] as the fibre endpoint are fixed, where D indexes displacement, velocity and acceleration. Leave None to initialise fibre state with zeroes. See EarthquakeFrictionStrainer for more information.
        - return_projected_seismograms [bool]: If True, return the projected seismograms used to calculate friction-induced strain, shape [C, T, 1].
        - return_fibre_displacements [bool]: If True, return the axial fibre displacements used to calculate friction-induced strain, shape [C, T, 1].
        - return_projected_seismogram_final [bool]: If True, return the projected seismogram at the very end of the simulation, shape [C, 1, 1].
        - return_fibre_state_final [bool]: If True, return the fibre state (see EarthquakePressureStrainer) at the very end of the simulation.
        - timeout_initial [float]: time in seconds to wait initially if the bathymetric map request fails, before trying again. See EarthquakePressureStrainer.strains_from_local_seismograms()
        - timeout_maximum [float]: maximum waiting time in seconds that can be reached by doubling the waiting time repeatedly. See EarthquakePressureStrainer.strains_from_local_seismograms()
        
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
                    return_differential_pressures = return_differential_pressures,
                    timeout_initial               = timeout_initial,
                    timeout_maximum               = timeout_maximum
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

    def save_strains_from_local_seismograms(self,
            dataset_local_seismograms: nc.Dataset,
            dataset_strains_friction: nc.Dataset,
            dataset_strains_pressure: nc.Dataset,
            path: Path,
            projected_seismogram_initial: Signal = None,
            fibre_state_initial: Signal = None,
            timeout_initial: float = None,
            timeout_maximum: float = None,
            spatial_batch_size: int = None,
            temporal_batch_size: int = None,
            compression: str = 'zlib',
            compression_level: int = 4
        ):
        """
        Call strains_from_local_seismograms() and save the result to disk.
        The local seismograms must be on disk as well.
        Allows batched calls to limit memory usage.
        Pressure-induced strain is calculated in spatial batches and friction-induced strain in temporal batches.

        Inputs:
        - dataset_local_seismograms [nc.Dataset]: the Dataset to load local seismograms from, generated by an EarthquakeSynthesiser
        - dataset_strains_friction [nc.Dataset]: the Dataset to save friction-induced strains and intermediate results to
        - dataset_strains_pressure [nc.Dataset]: the Dataset to save pressure-induced strains and intermediate results to
        - path, projected_seismogram_initial, fibre_state_initial: See strains_from_local_seismograms()
        - timeout_initial [float]: time in seconds to wait initially if the bathymetric map request fails, before trying again. See EarthquakePressureStrainer.save_strains_from_local_seismograms()
        - timeout_maximum [float]: maximum waiting time in seconds that can be reached by doubling the waiting time repeatedly. See EarthquakePressureStrainer.save_strains_from_local_seismograms()
        - spatial_batch_size [int]: how many path vertices to process in memory at a time. Larger numbers are faster but use more memory. None to process all vertices at once. See EarthquakePressureStrainer.save_strains_from_local_seismograms()
        - temporal_batch_size [int]: how many time samples to process in memory at a time. Larger numbers are faster but use more memory. None to process all time samples at once. See EarthquakeFrictionStrainer.save_strains_from_local_seismograms()
        - compression, compression_level: see Signal.save()
        """
        if self.friction_strainer_enabled:
            logger.info("Calculating and saving friction strains")
            EarthquakeFrictionStrainer.save_strains_from_local_seismograms(
                    self,
                    dataset_local_seismograms,
                    dataset_strains_friction,
                    path,
                    projected_seismogram_initial,
                    fibre_state_initial,
                    temporal_batch_size,
                    compression,
                    compression_level
                )
        else:
            logger.info("Skipping friction strains, as earthquake friction strainer is disabled")

        if self.pressure_strainer_enabled:
            logger.info("Calculating and saving pressure strains")
            EarthquakePressureStrainer.save_strains_from_local_seismograms(
                    self,
                    dataset_local_seismograms,
                    dataset_strains_pressure,
                    path,
                    timeout_initial,
                    timeout_maximum,
                    spatial_batch_size,
                    compression,
                    compression_level,
                )
        else:
            logger.info("Skipping pressure strains, as earthquake pressure strainer is disabled")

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
