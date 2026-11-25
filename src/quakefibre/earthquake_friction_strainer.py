"""
Class that estimates fibre strain from friction between the cable and earthquake-induced ground displacement.
"""
from configparser import ConfigParser
import logging
import json
from tqdm import tqdm

import numpy as np
import scipy as sp
import netCDF4 as nc

from .signal import Signal
from .path import Path
from .constants import Dimension
from .dataset import create_groups, get_dataset
from .earthquake_parameters import EarthquakeParameters
from .utilities import deg2rad
from .perturbation import Perturbation

logger = logging.getLogger()

class EarthquakeFrictionStrainer(EarthquakeParameters):
    def __init__(self, parameters: ConfigParser):
        """
        Initialise the earthquake ground friction to strain transfer

        Required entries in parameters['EARTHQUAKE']:
        - bond_stiffness [float]: Distributed stiffness per unit length of the bond between the fibre cable and ground in Pa
        - bond_adhesion_cohesion [float]: product of the adhesion between the cable and seafloor, and cohesion of the seafloor, in N / m2
        - winkler_time_step [float]: The resolution with which to model the interaction between the cable and floor, in s
        - cable_areas [list<float>]: Cross-section area of each cable layer in m^2
        - cable_youngs_moduli [list<float>]: Young's modulus for each cable layer in Pa
        - cable_densities [float]: Density for each cable layer in kg / m3
        """
        logger.info("Creating EarthquakeFrictionStrainer")

        super().__init__(parameters)

        assert 'EARTHQUAKE'             in parameters, "Parameters are missing section 'EARTHQUAKE'"
        assert 'bond_stiffness'         in parameters['EARTHQUAKE'], "'bond_stiffness' is missing from parameters section 'EARTHQUAKE'."
        assert 'bond_adhesion_cohesion' in parameters['EARTHQUAKE'], "'bond_adhesion_cohesion' is missing from parameters section 'EARTHQUAKE'."
        assert 'winkler_time_step'      in parameters['EARTHQUAKE'], "'winkler_time_step' is missing from parameters section 'EARTHQUAKE'."
        assert 'cable_areas'            in parameters['EARTHQUAKE'], "'cable_areas' is missing from parameters section 'EARTHQUAKE'."
        assert 'cable_youngs_moduli'    in parameters['EARTHQUAKE'], "'cable_youngs_moduli' is missing from parameters section 'EARTHQUAKE'."
        assert 'cable_densities'        in parameters['EARTHQUAKE'], "'cable_densities' is missing from parameters section 'EARTHQUAKE'"
        
        self._bond_stiffness         = parameters.getfloat('EARTHQUAKE', 'bond_stiffness')
        self._bond_adhesion_cohesion = parameters.getfloat('EARTHQUAKE', 'bond_adhesion_cohesion')
        self._winkler_time_step      = parameters.getfloat('EARTHQUAKE', 'winkler_time_step')
        self._cable_areas            = np.array(json.loads(parameters.get('EARTHQUAKE', 'cable_areas')))
        self._cable_youngs_moduli    = np.array(json.loads(parameters.get('EARTHQUAKE', 'cable_youngs_moduli')))
        self._cable_densities        = np.array(json.loads(parameters.get('EARTHQUAKE', 'cable_densities')))

        assert np.all(self.cable_areas > 0), f"All cable layers must have an area >0"
        assert np.all(self.cable_youngs_moduli > 0), f"All cable layers must have a Young's modulus >0"
        assert np.all(self.cable_densities > 0), f"All cable layers must have a density >0"

    def get_projected_seismograms(self,
                path: Path,
                local_seismograms: Signal
            ) -> Signal:
        """
        Interpreting longitudes and latitudes as chronological path coordinates, project seismograms at each coordinate onto the path direction.
 
        Inputs:
        - path [Path]: Fibre path with C vertices
        - local_seismograms [Signal]: signal containing all three displacement components in m, relative to local coordinates, shape [C, T, D] were C is the vertex, D indexes longitudinal, latitudinal, and normal components in that order

        Outputs:
        - [Signal] signal containing ground displacement in m projected onto the path, shape [C, T, 1].
        """
        # # Precompute trigonometric functions
        # sin_long = np.sin(deg2rad(path.longitudes))
        # sin_lat  = np.sin(deg2rad(path.latitudes))
        # sin_long_diff = np.sin(np.diff(deg2rad(path.longitudes)))
        # cos_long = np.cos(deg2rad(path.longitudes))
        # cos_lat  = np.cos(deg2rad(path.latitudes))
        # cos_long_diff = np.cos(np.diff(deg2rad(path.longitudes)))

        # # At each vertex V, express the cable direction in the local longitude, latitude basis, averaging the directions to its neighbours
        # vertex_directions = np.zeros(shape = (path.vertex_count, 2)) # [C (vertices), 2 (long/lat)]
        # vertex_directions[1:, 0] += cos_lat[:-1] * sin_long_diff # Add longitudinal component of edge from V - 1 to V in V's basis
        # vertex_directions[1:, 1] += -(sin_lat[:-1] * cos_lat[1:] - cos_lat[:-1] * sin_lat[1:] * cos_long_diff) # Add latitudinal component of edge from V - 1 to V in V's basis
        # vertex_directions[:-1, 0] += cos_lat[1:] * sin_long_diff # Add longitudinal component of edge from V to V + 1 in V's basis
        # vertex_directions[:-1, 1] += (sin_lat[1:] * cos_lat[:-1] - cos_lat[1:] * sin_lat[:-1] * cos_long_diff) # Add latitudinal component of edge from V to V + 1 in V's basis

        # At each vertex V, express the cable direction in the local longitude, latitude basis, averaging the directions to its neighbours
        vertex_directions = np.zeros(shape = (path.vertex_count, 2)) # [C (vertices), 2 (long/lat)]
        longitudes = np.unwrap(deg2rad(path.longitudes))
        latitudes  = deg2rad(path.latitudes)
        vertex_directions[1:-1, 0] = (longitudes[2:] - longitudes[:-2]) * np.cos(latitudes[1:-1])
        vertex_directions[   0, 0] = (longitudes[1]  - longitudes[0])   * np.cos(latitudes[0])
        vertex_directions[  -1, 0] = (longitudes[-1] - longitudes[-2])  * np.cos(latitudes[-1])
        vertex_directions[1:-1, 1] = (latitudes[2:]  - latitudes[:-2])
        vertex_directions[   0, 1] = (latitudes[1]   - latitudes[0])
        vertex_directions[  -1, 1] = (latitudes[-1]  - latitudes[-2])

        # Normalise direction vectors
        vertex_directions /= np.linalg.norm(vertex_directions, axis = -1)[:, None]

        # At each vertex, project local ground displacements onto the local path direction
        projected_seismograms_samples = np.einsum(
                'ctd,cd->ct',
                local_seismograms.samples_time[:, :, :2],
                vertex_directions,
                optimize = True
            )[:, :, None]

        projected_seismograms = Signal(
                samples = projected_seismograms_samples,
                sample_rate = local_seismograms.sample_rate
            )

        logger.debug("Returning projected seismograms")
        return projected_seismograms

    def get_fibre_displacements(self,
                path: Path,
                projected_seismograms: Signal,
                projected_seismogram_initial: Signal = None,
                # fibre_displacements_initial: Signal = None
                fibre_state_initial: Signal = None
            ) -> Signal:
        """
        Given the axial ground displacements (projected seismograms) and fibre displacements at the current step, and fibre displacements at the previous step, compute the fibre displacements at the next step.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - projected_seismograms [Signal]: Signal containing axial ground displacements in m projected onto the fibre path, shape [C, T, 1].
        - projected_seismogram_initial [Signal]: Signal containing the axial ground displacements in m before the Winkler simulation, shape [C, 1, 1]. Leave None to initialise with zeroes.
        - fibre_state_initial [np.ndarray]: the axial fibre displacements in m, velocities in m/s and accelerations in m/s^2 at the start of the Winkler simulation, shape [C, 1, D = 4] where D contains total displacement, plastic displacement, velocity and acceleration. Leave None to initialise fibre state with zeroes.

        Outputs:
        - [Signal] fibre displacements at every time step in projected_seismograms, shape [C, T, 2], where the last dimension indexes total (0) and plastic (1) displacements. The first time step has zeroes if fibre_displacements_initial was None, and otherwise it has the last fibre_displacements_initial row element in T'.
        - [np.ndarray] fibre displacements after the Winkler simulation in m, to be used as fibre_displacements_initial for a subsequent call to this method.
        - [np.ndarray] fibre velocities after the Winkler simulation in m/s, to be used as fibre_velocities_initial for a subsequent call to this method.
        - [np.ndarray] fibre accelerations after the Winkler simulation in m/s^2, to be used as fibre_accelerations_initial for a subsequent call to this method.
        """
        assert self.winkler_time_step <= projected_seismograms.sample_time, f"self.winkler_time_step ({self.winkler_time_step}) must be smaller than seismograms sample time ({projected_seismograms.sample_time})"
        assert np.any(np.isclose(projected_seismograms.sample_time % self.winkler_time_step, (0, self.winkler_time_step))), f"projected_seismograms.sample_time ({projected_seismograms.sample_time}) must be divisible by winkler_time_step ({self.winkler_time_step})"

        fibre_state_winkler = Signal(
                samples = np.zeros(shape = (path.vertex_count, 2, 4), dtype = float), # [C (vertex), T (past/present), D (total displacement/plastic displacement/velocity/acceleration)]
                sample_rate = projected_seismograms.sample_rate # Sample rate doesn't affect calculations
            )

        fibre_displacements = Signal(
                samples = np.zeros(shape = (*projected_seismograms.shape[:-1], 2), dtype = float), # [C, T, 2]
                sample_rate = projected_seismograms.sample_rate,
            )

        if projected_seismogram_initial is not None:
            assert np.isclose(projected_seismogram_initial.sample_rate, projected_seismograms.sample_rate), f"projected_seismogram_initial and projected_seismograms must have the same sampling rate, but they were {projected_seismogram_initial.sample_rate} and {projected_seismograms.sample_rate}"
            assert projected_seismogram_initial.shape == (path.vertex_count, 1, 1), f"projected_seismogram_initial must have shape [C ({path.vertex_count}), 1, 1], but had shape {projected_seismogram_initial.shape}"
        else:
            projected_seismogram_initial = Signal(samples = np.zeros(shape = (path.vertex_count, 1, 1), dtype = float), sample_rate = projected_seismograms.sample_rate)

        projected_seismograms = projected_seismograms.copy()
        projected_seismograms.samples_time = np.concatenate([projected_seismogram_initial.samples_time, projected_seismograms.samples_time], axis = projected_seismograms.sample_axis) # Prepend one sample to allow interpolating the seismograms during their entire duration

        if fibre_state_initial is not None:
            assert np.isclose(fibre_state_initial.sample_rate, projected_seismograms.sample_rate), f"fibre_state_initial and projected_seismograms must have the same sampling rate, but they were {fibre_state_initial.sample_rate} and {projected_seismograms.sample_rate}"
            assert fibre_state_initial.shape == (path.vertex_count, 1, 4), f"fibre_state_initial must have shape [C ({path.vertex_count}), 1, D (4)], but had shape {fibre_state_initial.shape}"
            fibre_state_winkler.samples_time[:, 1] = fibre_state_initial.samples_time[:, 0]

        area_times_density = np.dot(self.cable_areas, self.cable_densities) # m2 * kg / m3 = kg / m
        area_times_youngs_modulus = np.dot(self.cable_areas, self.cable_youngs_moduli) # m2 * Pa = N
        
        winkler_oversampling = int(round(projected_seismograms.sample_time / self.winkler_time_step))
        
        # The maximum bond force before plastic displacement
        cable_diameter = np.sqrt(4 * np.sum(self.cable_areas) / np.pi) # m
        bond_force_maximum = np.pi * cable_diameter * self.bond_adhesion_cohesion # m * Pa = N / m

        # Build a matrix which calculates the acceleration vector from a displacement vector
        accelerator_diagonals = np.zeros(shape = (3, path.vertex_count - 2), dtype = float)
        accelerator_diagonals[:, :]  =  2 / (path.lengths[:-1] + path.lengths[1:]) / 1e3 # [3, C - 2], 1 / m
        accelerator_diagonals[0, :] /=  path.lengths[:-1] * 1e3 # 1 / m / m = 1 / m2
        accelerator_diagonals[1, :] *= -1 / (path.lengths[:-1] * 1e3) - 1 / (path.lengths[1:] * 1e3) # 1 / m / m = 1 / m2
        accelerator_diagonals[2, :] /=  path.lengths[1:] * 1e3 # 1 / m / m = 1 / m2

        # Initialise seismogram variables
        projected_seismogram = None
        projected_seismogram_next = projected_seismograms.samples_time[:, 0, 0]
        
        for seismogram_sample_index in tqdm(range(fibre_displacements.sample_count), desc = "Simulating axial pull from cable-floor interactions"):
            for seismogram_subsample_index in range(winkler_oversampling): # sample_count - 1 because one sample was prepended earlier for interpolation purposes.
                # update the seismogram for the current subsample
                projected_seismogram = projected_seismogram_next

                # The present of the previous step is the past of the current step
                fibre_state_winkler.samples_time[:, 0] = fibre_state_winkler.samples_time[:, 1]

                # Obtain the projected seismogram at the next subsample
                alpha = (seismogram_subsample_index + 1) / winkler_oversampling
                projected_seismogram_next = np.dot(
                        projected_seismograms.samples_time[:, seismogram_sample_index:seismogram_sample_index + 2, 0],
                        [(1 - alpha), alpha]
                    )

                # Calculate the new total cable displacements
                fibre_state_winkler.samples_time[1:-1, 1, 0] = fibre_state_winkler.samples_time[1:-1, 0, 0] + self.winkler_time_step * fibre_state_winkler.samples_time[1:-1, 0, 2] + self.winkler_time_step ** 2 / 2 * fibre_state_winkler.samples_time[1:-1, 0, 3]
                fibre_state_winkler.samples_time[   0, 1, 0] = projected_seismogram_next[ 0]
                fibre_state_winkler.samples_time[  -1, 1, 0] = projected_seismogram_next[-1]

                # Time derivative of the seismogram
                projected_seismogram_derivative = (projected_seismogram_next - projected_seismogram) / self.winkler_time_step
                
                # # Calculate the new plastic cable displacements
                # bond_forces = self.bond_stiffness * (projected_seismogram[1:-1] + fibre_state_winkler.samples_time[1:-1, 0, 1] - fibre_state_winkler.samples_time[1:-1, 0, 0]) # Pa * m = N / m
                # fibre_state_winkler.samples_time[1:-1, 1, 1] = fibre_state_winkler.samples_time[1:-1, 0, 1] + self.winkler_time_step * (fibre_state_winkler.samples_time[1:-1, 0, 2] - projected_seismogram_derivative[1:-1]) * np.heaviside(np.abs(bond_forces) - bond_force_maximum, 1)
                
                # The hypothetical bond forces if the bond was fully elastic
                bond_forces = self.bond_stiffness * (projected_seismogram_next[1:-1] - fibre_state_winkler.samples_time[1:-1, 1, 0] + fibre_state_winkler.samples_time[1:-1, 0, 1]) # Pa * m = N / m, using the current-step ground- and total fibre displacement, but last-step plastic displacement (which would be the same as the current-step plastic displacement if this step is fully elastic)
                yield_condition = np.abs(bond_forces) > bond_force_maximum
                fibre_state_winkler.samples_time[1:-1, 1, 1][yield_condition] = np.sign(bond_forces[yield_condition]) * bond_force_maximum / self.bond_stiffness + fibre_state_winkler.samples_time[1:-1, 1, 0][yield_condition] - projected_seismogram_next[1:-1][yield_condition]
                bond_forces[np.abs(bond_forces) > bond_force_maximum] = np.sign(bond_forces[yield_condition]) * bond_force_maximum

                # Calculate the new cable accelerations
                # fibre_state_winkler.samples_time[1:-1, 1, 3]  = self.bond_stiffness * (projected_seismogram_next[1:-1] + fibre_state_winkler.samples_time[1:-1, 1, 1] - fibre_state_winkler.samples_time[1:-1, 1, 0]) # Pa * m = N / m
                fibre_state_winkler.samples_time[1:-1, 1, 3]  = bond_forces # Pa * m = N / m
                fibre_state_winkler.samples_time[1:-1, 1, 3] += area_times_youngs_modulus * (accelerator_diagonals[0] * fibre_state_winkler.samples_time[:-2, 1, 0] + accelerator_diagonals[1] * fibre_state_winkler.samples_time[1:-1, 1, 0] + accelerator_diagonals[2] * fibre_state_winkler.samples_time[2:, 1, 0]) # N / m
                fibre_state_winkler.samples_time[1:-1, 1, 3] /= area_times_density # m / s2

                # Calculate the new cable velocities
                fibre_state_winkler.samples_time[:, 1, 2] = fibre_state_winkler.samples_time[:, 0, 2] + self.winkler_time_step / 2 * np.sum(fibre_state_winkler.samples_time[:, :, 3], axis = 1) # m / s

                # Check stability
                assert not np.any(np.isinf(fibre_state_winkler.samples_time[:, 1])), f"Winkler foundation was unstable; try decreasing the configured Winkler time step. If you saved any results based on this current simulation, delete them; they are inaccurate."

            # Save the fibre displacement
            fibre_displacements.samples_time[:, seismogram_sample_index, 0] = fibre_state_winkler.samples_time[:, 1, 0]
            fibre_displacements.samples_time[:, seismogram_sample_index, 1] = fibre_state_winkler.samples_time[:, 1, 1]

        logger.debug("Returning fibre displacements")
        return fibre_displacements, fibre_state_winkler[-1:]

    def get_fibre_strains_friction(self,
                path: Path,
                fibre_displacements: Signal
            ) -> Signal:
        """
        Interpreting longitudes and latitudes as chronological path coordinates, request the longitudinal material strain on each path section by differentiating the projected seismograms in space.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - fibre_displacements [Signal]: signal containing axial fibre displacement in m projected onto the path, shape [C, T, 2] with elastic and plastic displacements on the last axis.

        Outputs:
        - [Signal] signal containing fibre strain, shape [C-1, T, 1].
        """
        fibre_strains = Signal(
            samples = np.diff(fibre_displacements.samples_time[..., 0, None], axis = 0) / (path.lengths[:, None, None] * 1e3),
            sample_rate = fibre_displacements.sample_rate
        )

        logger.debug("Returning friction-induced fibre strains")
        return fibre_strains

    def strains_from_local_seismograms(self,
                path: Path,
                local_seismograms: Signal,
                projected_seismograms: Signal = None,
                fibre_displacements: Signal = None,
                projected_seismogram_initial: Signal = None,
                # fibre_displacements_initial: Signal = None,
                fibre_state_initial: Signal = None,
                return_projected_seismograms: bool = False,
                return_fibre_displacements: bool = False,
                return_projected_seismogram_final: bool = False,
                # return_fibre_displacements_winkler: bool = False,
                return_fibre_state_final: bool = False,
            ) -> list:
        """
        Calculate friction-induced fibre strain from local seismograms along a path.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - local_seismograms [Signal]: signal containing all three displacement components in m, relative to local coordinates, shape [C, T, D] were C is the vertex, D indexes longitudinal, latitudinal, and normal components in that order
        - projected_seismograms [Signal]: signal containing axial ground displacements in m projected onto the fibre path, shape [C, T, 1]. If None, this will be calculated from local_seismograms.
        - fibre_displacements [Signal]: signal containing axial fibre displacement in m projected onto the path, shape [C, T, 1]. If None, this will be calculated from projected_seismograms.
        - projected_seismogram_initial [Signal]: Signal containing the axial ground displacements in m before the Winkler simulation, shape [C, 1, 1]. Leave None to initialise with zeroes.
        # - fibre_displacements_initial [Signal]: signal containing the previous axial fibre displacements in m, shape [C, T', 1] with time dimension T' <= 2. The last element on T' corresponds to the first element on T. Leave None to initialise fibre displacements with zeroes.
        - fibre_state_initial [np.ndarray]: the axial fibre displacements in m, velocities in m/s, and accelerations in m/s^2 at the start of the Winkler simulation, shape [C - 2, 1, D = 3] as the first and last vertices are fixed, and D contains displacement, velocity, acceleration. Leave None to initialise fibre state with zeroes.
        - return_projected_seismograms [bool]: if True, return the obtained projected seismograms in m.
        - return_fibre_displacements [bool]: if True, return the obtained axial fibre displacements in m.
        - return_projected_seismogram_final [bool]: if True, return the final obtained seismogram projected onto the fibre's axial direction in m.
        # - return_fibre_displacements_winkler [bool]: if True, return the obtained final Winkler-time state of the fibre displacements in m.
        - return_fibre_state_final [bool]: if True, return the obtained final Winkler-time state of the fibre displacements, velocities and accelerations in m, m/s and m/s^2.

        Outputs:
        - [Signal] if return_projected_seismograms is True, the obtained projected seismograms in m, shape [C, T, 1].
        - [Signal] if return_fibre_displacements is True, the obtained axial fibre displacements in m, shape [C, T, 1].
        - [Signal] if return_projected_seismogram_final is True, the final projected seismogram in m, shape [C, 1, 1]
        - [Signal] if return_fibre_state_final is True, the final axial Winkler-time fibre state (displacements in m, velocity in m/s, acceleration in m/s^2), shape [C, 1, D = 3].
        - [Perturbation] the obtained fibre strains, shape [C-1, T, 1].
        """
        return_list = []

        if projected_seismograms is None:
            projected_seismograms = self.get_projected_seismograms(path, local_seismograms)
        projected_seismogram_final = projected_seismograms[-1:] if return_projected_seismogram_final else None

        if fibre_displacements is None:
            # fibre_displacements, fibre_displacements_winkler = self.get_fibre_displacements(path, projected_seismograms, fibre_displacements_initial)
            fibre_displacements, fibre_state_final = self.get_fibre_displacements(path, projected_seismograms, projected_seismogram_initial, fibre_state_initial)
        else:
            fibre_state_final = None
        if return_projected_seismograms:
            return_list.append(projected_seismograms)
        else:
            del projected_seismograms

        fibre_strains = self.get_fibre_strains_friction(path, fibre_displacements)

        for return_value, return_bool in zip((fibre_displacements, projected_seismogram_final, fibre_state_final), (return_fibre_displacements, return_projected_seismogram_final, return_fibre_state_final)):
            if return_bool:
                return_list.append(return_value)
            else:
                del return_value

        return_list.append(
            Perturbation(
                path = path,
                strains = fibre_strains.samples[:, :, 0],
                sample_rate = fibre_strains.sample_rate,
                domain = fibre_strains.domain
            ))

        return return_list

    def save_strains_from_local_seismograms(self,
                dataset_local_seismograms: (nc.Dataset, str),
                dataset_strains: (nc.Dataset, str),
                path: Path,
                projected_seismogram_initial: Signal = None,
                fibre_state_initial: Signal = None,
                timeout_initial: float = None,
                timeout_maximum: float = None,
                temporal_batch_size: int = None,
                compression: str = 'zlib',
                compression_level: int = 4
            ):
        """
        Call strains_from_local_seismograms() and save the result to disk.
        The local seismograms must be on disk as well.
        Allows temporally batched calls to limit memory usage.

        Inputs:
        - dataset_local_seismograms [nc.Dataset, str]: the Dataset to load local seismograms from, generated by an EarthquakeSynthesiser, or the path to this Dataset (in the latter case, the file will only be locked when needed)
        - dataset_strains [nc.Dataset, str]: the Dataset to save friction-induced strains and intermediate results to, or the path to this Dataset (in the latter case, the file will only be locked when needed)
        - path, projected_seismogram_initial, fibre_state_initial: See strains_from_local_seismograms()
        - timeout_initial [float]: timeout in seconds to wait after a failed Dataset access request, before trying again. Each failed attempt, the timeout is doubled (exponential backoff).
        - timeout_maximum [float]: Upper bound on the exponential backoff timeout (see timeout_initial).
        - temporal_batch_size [int]: how many time samples to process in memory at a time. Larger numbers are faster but use more memory. None to process all time samples at once.
        - compression, compression_level: see Signal.save()
        """
        # Check local seismograms dataset and read some properties
        dataset_path, dataset = get_dataset(dataset_local_seismograms, 'r', timeout_initial, timeout_maximum)
        assert dataset.variables['samples_real'].shape[-3] == path.vertex_count, f"local_seismograms must have one sample per path vertex {path.vertex_count}, but had {dataset.variables['samples_real'].shape[-3]}"
        if temporal_batch_size is None: temporal_batch_size = dataset.variables['samples_real'].shape[dataset.getncattr('sample_axis')]
        assert isinstance(temporal_batch_size, (int, np.integer)), f"temporal_batch_size must be int, but was {type(temporal_batch_size)}"
        assert temporal_batch_size >= 1, f"temporal_batch_size must be at least 1, but was {temporal_batch_size}"
        sample_count = dataset.variables['samples_real'].shape[dataset.getncattr('sample_axis')]
        
        if dataset_path:
            dataset.close()

        # Prepare strains dataset
        variable_names = ('projected_seismograms', 'fibre_displacements', 'projected_seismograms_final', 'fibre_state_final', 'strains_friction')
        
        dataset_path, dataset = get_dataset(dataset_strains, 'a', timeout_initial, timeout_maximum)
        create_groups(dataset, variable_names)
        if dataset_path:
            dataset.close()

        # Calculate and save strains
        for batch_index, batch_start in enumerate(range(0, sample_count, temporal_batch_size)):
            batch_stop = min(batch_start + temporal_batch_size, sample_count)

            # Check if this batch was already calculated and saved before
            dataset_path, dataset = get_dataset(dataset_strains, 'r', timeout_initial, timeout_maximum)

            if 'samples_real' in dataset.groups['strains_friction'].variables and \
                    dataset.groups['strains_friction'].variables['samples_real'].shape[1] >= batch_stop:
                logger.info(f"Friction strains batch {batch_index + 1} of {int(np.ceil(sample_count / temporal_batch_size))} already on disk, skipping this calculation")
                projected_seismogram_initial = Signal.load(dataset.groups['projected_seismograms_final'])
                fibre_state_initial          = Signal.load(dataset.groups['fibre_state_final'])

                if dataset_path:
                    dataset.close()
    
                continue

            if dataset_path:
                dataset.close()

            # Calculate the strains for this batch
            logger.info(f"Calculating friction strains at samples {batch_start + 1}-{batch_stop} (batch {batch_index + 1} of {int(np.ceil(sample_count / temporal_batch_size))})")

            dataset_path, dataset = get_dataset(dataset_local_seismograms, 'r', timeout_initial, timeout_maximum)
            local_seismograms_batch = Signal.load(dataset, {Dimension.SAMPLES.name: batch_start}, {Dimension.SAMPLES.name: batch_stop})
            if dataset_path:
                dataset.close()

            variables_batch = self.strains_from_local_seismograms(
                    path,
                    local_seismograms_batch,
                    projected_seismogram_initial = projected_seismogram_initial,
                    fibre_state_initial = fibre_state_initial,
                    return_projected_seismograms = True,
                    return_fibre_displacements = True,
                    return_projected_seismogram_final = True,
                    return_fibre_state_final = True
                )

            # Save results
            logger.info(f"Saving friction strains at samples {batch_start + 1}-{batch_stop} (batch {batch_index + 1} of {int(np.ceil(sample_count / temporal_batch_size))}) to disk")
            
            dataset_path, dataset = get_dataset(dataset_strains, 'a', timeout_initial, timeout_maximum)

            for variable_batch, variable_name in zip(variables_batch, variable_names):
                if variable_name == 'projected_seismograms_final':
                    variable_batch.save(
                            dataset.groups[variable_name],
                            compression = compression,
                            compression_level = compression_level
                        )
                    projected_seismogram_initial = variable_batch
                    continue

                if variable_name == 'fibre_state_final':
                    variable_batch.save(
                            dataset.groups[variable_name],
                            compression = compression,
                            compression_level = compression_level
                        )
                    fibre_state_initial = variable_batch
                    continue
                
                if isinstance(variable_batch, Perturbation):
                    variable_batch.save(
                            dataset.groups[variable_name],
                            sample_start = batch_start,
                            compression = compression,
                            compression_level = compression_level
                        )

                elif isinstance(variable_batch, Signal):
                    variable_batch.save(
                            dataset.groups[variable_name],
                            {Dimension.SAMPLES.name: batch_start},
                            compression = compression,
                            compression_level = compression_level
                        )
            
            if dataset_path:
                dataset.close()

    @property
    def cable_areas(self):
        """
        [np.ndarray] Cross-section areas of the different cable layers in m2
        """
        return self._cable_areas

    @cable_areas.setter
    def cable_areas(self, value):
        raise AttributeError("Cannot change cable areas after instantiation; create a new instance instead")

    @property
    def cable_densities(self):
        """
        [np.ndarray] Volume densities of the different cable layers in kg / m3
        """
        return self._cable_densities

    @cable_densities.setter
    def cable_densities(self, value):
        raise AttributeError("Cannot change cable densities after instantiation; create a new instance instead")

    @property
    def cable_youngs_moduli(self):
        """
        [np.ndarray] Young's moduli of the different cable layers in Pa
        """
        return self._cable_youngs_moduli

    @cable_youngs_moduli.setter
    def cable_youngs_moduli(self, value):
        raise AttributeError("Cannot change cable Young's moduli after instantiation; create a new instance instead")

    @property
    def bond_stiffness(self):
        """
        [float] Stiffness of the bond between the cable and floor in Pa, modelled as a spring in the axial direction.
        """
        return self._bond_stiffness

    @bond_stiffness.setter
    def bond_stiffness(self, value):
        raise AttributeError("Cannot change cable-floor bond stiffness after instantiation; create a new instance instead")

    @property
    def bond_adhesion_cohesion(self):
        """
        [float] The adhesion between the ground and cable, multiplied by the cohesion in the ground, in Pa.
        """
        return self._bond_adhesion_cohesion

    @bond_adhesion_cohesion.setter
    def bond_adhesion_cohesion(self, value):
        raise AttributeError("Cannot change cable-floor bond adhesion/cohesion after instantiation; create a new instance instead")

    @property
    def winkler_time_step(self):
        """
        [float] Time resolution with which to model the cable-floor interaction in ms.
        """
        return self._winkler_time_step

    @winkler_time_step.setter
    def winkler_time_step(self, value):
        raise AttributeError("Cannot change Winkler time step after instantiation; create a new instance instead")
