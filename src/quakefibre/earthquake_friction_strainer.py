"""
Class that estimates fibre strain from friction between the cable and earthquake-induced ground displacement.
"""
from configparser import ConfigParser
import logging
import json

import numpy as np

from .signal import Signal
from .path import Path

logger = logging.getLogger()

class EarthquakeFrictionStrainer:
    def __init__(self, parameters: ConfigParser):
        """
        Initialise the earthquake ground friction to strain transfer

        Required entries in parameters['EARTHQUAKE']:
        - bond_stiffness [float]: Distributed stiffness per unit length of the bond between the fibre cable and ground in Pa
        - cable_areas [list<float>]: Cross-section area of each cable layer in m^2
        - cable_youngs_moduli [list<float>]: Young's modulus for each cable layer in Pa
        - cable_densities [float]: Density for each cable layer in kg / m3
        """
        super().__init__()

        assert 'EARTHQUAKE'          in parameters, "Parameters are missing section 'EARTHQUAKE'"
        assert 'bond_stiffness'      in parameters['EARTHQUAKE'], "'bond_stiffness' is missing from parameters section 'EARTHQUAKE'."
        assert 'cable_areas'         in parameters['EARTHQUAKE'], "'cable_areas' is missing from parameters section 'EARTHQUAKE'."
        assert 'cable_youngs_moduli' in parameters['EARTHQUAKE'], "'cable_youngs_moduli' is missing from parameters section 'EARTHQUAKE'."
        assert 'cable_densities'     in parameters['EARTHQUAKE'], "'cable_densities' is missing from parameters section 'EARTHQUAKE'"
        
        self._bond_stiffness = parameters.getfloat('EARTHQUAKE', 'bond_stiffness')
        
        self._cable_areas = np.array(json.loads(parameters.get('EARTHQUAKE', 'cable_areas')))
        self._cable_youngs_moduli = np.array(json.loads(parameters.get('EARTHQUAKE', 'cable_youngs_moduli')))
        self._cable_densities = np.array(json.loads(parameters.get('EARTHQUAKE', 'cable_densities')))

        assert np.all(cable_areas > 0), f"All cable layers must have an area >0"
        assert np.all(cable_youngs_moduli > 0), f"All cable layers must have a Young's modulus >0"
        assert np.all(cable_densities > 0), f"All cable layers must have a density >0"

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
        # Precompute trigonometric functions
        sin_long = np.sin(path.longitudes)
        sin_lat  = np.sin(path.latitudes)
        sin_long_diff = np.sin(np.diff(path.longitudes))
        cos_long = np.cos(path.longitudes)
        cos_lat  = np.cos(path.latitudes)
        cos_long_diff = np.cos(np.diff(path.longitudes))

        # At each vertex V, express the cable direction in the local longitude, latitude basis, averaging the directions to its neighbours
        vertex_directions = np.zeros(shape = (path.vertex_count, 2)) # [C (vertices), 2 (long/lat)]
        vertex_directions[1:, 0] += cos_lat[:-1] * sin_long_diff # Add longitudinal component of edge from V - 1 to V in V's basis
        vertex_directions[1:, 1] += -(sin_lat[:-1] * cos_lat[1:] - cos_lat[:-1] * sin_lat[1:] * cos_long_diff) # Add latitudinal component of edge from V - 1 to V in V's basis
        vertex_directions[:-1, 0] += cos_lat[1:] * sin_long_diff # Add longitudinal component of edge from V to V + 1 in V's basis
        vertex_directions[:-1, 1] += (sin_lat[1:] * cos_lat[:-1] - cos_lat[:-1] * sin_lat[1:] * cos_long_diff) # Add latitudinal component of edge from V to V + 1 in V's basis

        # Normalise direction vectors
        vertex_directions /= np.linalg.norm(vertex_directions, axis = -1)[:, None]

        # At each vertex, project local ground displacements onto the local path direction
        projected_seismograms = np.einsum(
                'ctd,cd->ct',
                local_seismograms.samples_time[:, :, :2],
                edge_directions,
                optimize = True
            )[:, :, None]

        logger.debug("Returning projected seismograms")
        return projected_seismograms

    def get_fibre_displacements(self,
                path: Path,
                projected_seismograms: Signal,
                fibre_displacements_initial: Signal = None
            ) -> Signal:
        """
        Given the axial ground displacements (projected seismograms) and fibre displacements at the current step, and fibre displacements at the previous step, compute the fibre displacements at the next step.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - projected_seismograms [Signal]: signal containing axial ground displacements in m projected onto the fibre path, shape [C, T, 1].
        - fibre_displacements_initial [Signal]: signal containing the previous axial fibre displacements in m, shape [C, T', 1] with time dimension T' = 2. The last element on T' corresponds to the first element on T. Leave None to initialise fibre displacements with zeroes.

        Outputs:
        - [Signal] fibre displacements at every time step in projected_seismograms, shape [C, T, 1]. The first time step has zeroes if fibre_displacements_initial was None, and otherwise it has the last fibre_displacements_initial row element in T'.
        """
        fibre_displacement_initial = np.zeros(shape = (projected_seismograms.shape[0], 1), dtype = float)
        fibre_displacements = Signal(
                samples = np.zeros(shape = projected_seismograms.shape, dtype = float),
                sample_rate = projected_seismograms.sample_rate,
            )

        if fibre_displacements_initial is not None:
            assert np.isclose(fibre_displacements_initial.sample_rate, projected_seismograms.sample_rate), f"fibre_displacements_initial and projected_seismograms must have the same sampling rates, but had sampling rates {fibre_displacements_initial.sample_rate} and {projected_seismograms.sample_rate}"
            assert fibre_displacements_initial.shape == (projected_seismograms.shape[0], 2, 1), f"fibre_displacements_initial must have shape [C ({projected_seismograms.shape[0]}), T' (2), 1], but had shape {fibre_displacements_initial.shape}"
            fibre_displacement_initial[:] = fibre_displacements_initial.samples_time[:, 0]
            fibre_displacements.samples_time[:, 0] = fibre_displacements_initial.samples_time[:, 1]

        area_times_density = np.dot(self.cable_areas, self.cable_densities)
        area_times_youngs_modulus = np.dot(self.cable_areas, self.cable_youngs_moduli)        
        
        spatial_acceleration = np.zeros(shape = (projected_seismograms.shape[0], 1), dtype = float) # [C]
        for time_index in range(fibre_displacements.shape[1] - 1):
            bonds_forces = self.bond_stiffness * (projected_seismograms[:, time_index] - fibre_displacements.samples_time[:, time_index]) # [C, 1]

            spatial_acceleration[:] = -2 * fibre_displacements.samples_time[:, time_index]
            spatial_acceleration[:-1] += fibre_displacements.samples_time[1:, time_index]
            spatial_acceleration[1:]  += fibre_displacements.samples_time[:-1, time_index]
            spatial_acceleration[0, 0] /= path.lengths[0] ** 2
            spatial_acceleration[-1, 0] /= path.lengths[-1] ** 2
            spatial_acceleration[1:-1, 0] /= path.lengths[:-1] * path.lengths[1:]

            fibre_displacements.samples_time[:, time_index + 1] = \
                fibre_displacements.sample_time ** 2 / area_times_density * \
                (area_times_youngs_modulus * spatial_acceleration + bonds_force) + \
                2 * fibre_displacements.samples_time[:, time_index] - (fibre_displacements.samples_time[:, time_index - 1] if time_index > 0 else fibre_displacement_initial)

        logger.debug("Returning fibre displacements")
        return fibre_displacements

    def get_fibre_strains(self,
                path: Path,
                fibre_displacements: Signal
            ) -> Signal:
        """
        Interpreting longitudes and latitudes as chronological path coordinates, request the longitudinal material strain on each path section by differentiating the projected seismograms in space.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - fibre_displacements [Signal]: signal containing axial fibre displacement in m projected onto the path, shape [C, T, 1].

        Outputs:
        - [Signal] signal containing fibre strain, shape [C-1, T, 1].
        """
        fibre_strains = Signal(
            samples = np.diff(fibre_displacements.samples_time, axis = 0) / path.lengths[:, None, None],
            sample_rate = fibre_displacements.sample_rate
        )

        logger.debug("Returning friction-induced fibre strains")
        return fibre_strains

    def strains_from_local_seismograms(self,
                path: Path,
                local_seismograms: Signal,
                fibre_displacements_initial: Signal = None,
                projected_seismograms: Signal = None,
                fibre_displacements: Signal = None,
                return_projected_seismograms: bool = False,
                return_fibre_displacements: bool = False
            ) -> list:
        """
        Calculate friction-induced fibre strain from local seismograms along a path.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - local_seismograms [Signal]: signal containing all three displacement components in m, relative to local coordinates, shape [C, T, D] were C is the vertex, D indexes longitudinal, latitudinal, and normal components in that order
        - fibre_displacements_initial [Signal]: signal containing the previous axial fibre displacements in m, shape [C, T', 1] with time dimension T' <= 2. The last element on T' corresponds to the first element on T. Leave None to initialise fibre displacements with zeroes.
        - projected_seismograms [Signal]: signal containing axial ground displacements in m projected onto the fibre path, shape [C, T, 1]. If None, this will be calculated from local_seismograms.
        - fibre_displacements [Signal]: signal containing axial fibre displacement in m projected onto the path, shape [C, T, 1]. If None, this will be calculated from projected_seismograms.
        - return_projected_seismograms [bool]: if True, return the obtained projected seismograms in m.
        - return_fibre_displacements [bool]: if True, return the obtained axial fibre displacements in m.

        Outputs:
        - [list] List of returned Signals in the following order:
          1. [Signal] if return_projected_seismograms is True, the obtained projected seismograms in m, shape [C, T, 1].
          2. [Signal] if return_fibre_displacements is True, the obtained axial fibre displacements in m, shape [C, T, 1].
          3. [Signal] the obtained fibre strains, shape [C-1, T, 1].
        """
        return_list = []

        if projected_seismograms is None:
            projected_seismograms = self.get_projected_seismograms(path, local_seismograms)

        if fibre_displacements is None:
            fibre_displacements = self.get_fibre_displacements(path, projected_seismograms, fibre_displacements_initial)
        if return_projected_seismograms:
            return_list.append(projected_seismograms)
        else:
            del projected_seismograms

        fibre_strains = self.get_fibre_strains(path, fibre_displacements)
        if return_fibre_displacements:
            return_list.append(fibre_displacements)
        else:
            del fibre_displacements

        return_list.append(fibre_strains)

        return return_list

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