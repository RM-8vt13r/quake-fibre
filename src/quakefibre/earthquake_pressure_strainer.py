"""
Class that estimates fibre strain from compression of the cable from earthquake-induced hydrostatic pressure.
"""
from configparser import ConfigParser
import logging

import numpy as np
import netCDF4 as nc
import obspy as op
import obspy.taup
# import obspy.geodetics.base

from .signal import Signal
from .path import Path
from .utilities import mod2domain, exponential_backoff
from .constants import Dimension
from .dataset import create_groups

logger = logging.getLogger()

class EarthquakePressureStrainer:
    RAY_ANGLES = None
    RAY_PARAMETERS = None

    def __init__(self, parameters: ConfigParser):
        """
        Initialise the submarine earthquake pressure to strain transfer

        Required entries in parameters['EARTHQUAKE']:
        - water_sound_velocity [float]: Speed of sound through water at the ocean floor in m / s
        - water_density [float]: Water density at the seafloor in kg / m3
        - water_depth [float]: Depth of the sea in m, OR, DAP URL to a bathymetric map
        - bathymetry_resolution [float]: Only required/used if water_depth is a DAP URL; resolution in km at which to request the bathymetric map, which is bilinearly interpolated to the fibre path
        - water_compressible [float]: Whether the water column is assumed compressible or not
        - pressure_strain_coefficient [float]: Coupling coefficient from pressure to strain in 1 / Pa
        - ray_resolution [float]: EarthquakePressureStrainer generates a lookup table upon creation; ray_resolution is the angle step size for this table in degrees
        """
        logger.info("Creating EarthquakePressureStrainer")

        assert 'EARTHQUAKE'                  in parameters, "Parameters are missing section 'EARTHQUAKE'"
        assert 'water_sound_velocity'        in parameters['EARTHQUAKE'], "'water_sound_velocity' is missing from parameters section 'EARTHQUAKE'."
        assert 'water_density'               in parameters['EARTHQUAKE'], "'water_density' is missing from parameters section 'EARTHQUAKE'."
        assert 'water_depth'                 in parameters['EARTHQUAKE'], "'water_depth' is missing from parameters section 'EARTHQUAKE'."
        assert 'water_compressible'          in parameters['EARTHQUAKE'], "'water_compressible' is missing from parameters section 'EARTHQUAKE'"
        assert 'pressure_strain_coefficient' in parameters['EARTHQUAKE'], "'pressure_strain_coefficient' is missing from parameters section 'EARTHQUAKE'."
        assert 'ray_resolution'              in parameters['EARTHQUAKE'], "'ray_resolution' is missing from parameters section 'EARTHQUAKE'"
        assert 'water_damping'               in parameters['EARTHQUAKE'], "'water_damping' is missing from parameters section 'EARTHQUAKE'"
        assert 'model'                       in parameters['EARTHQUAKE'], "'model' is missing from parameters section 'EARTHQUAKE'."

        self._water_sound_velocity = parameters.getfloat('EARTHQUAKE', 'water_sound_velocity') # Speed of sound through water at the ocean floor in m / s
        self._water_density        = parameters.getfloat('EARTHQUAKE', 'water_density') # Water density at the seafloor in kg / m3
        try:
            self._water_depth      = parameters.getfloat('EARTHQUAKE', 'water_depth')   # Depth of the sea in m
        except:
            self._water_depth      = parameters.get('EARTHQUAKE', 'water_depth') # DAP link to bathymetric map
            assert 'bathymetry_resolution' in parameters['EARTHQUAKE'], "If water_depth is a DAP link to a bathymetric map, parameter bathymetry_resolution must be defined"
            self._bathymetry_resolution   = parameters.getfloat('EARTHQUAKE', 'bathymetry_resolution')
        self._water_compressible          = parameters.getboolean('EARTHQUAKE', 'water_compressible') # Whether the water column is compressible or not
        self._pressure_strain_coefficient = parameters.getfloat('EARTHQUAKE', 'pressure_strain_coefficient') # Strain coefficient in 1 / Pa
        self._ray_resolution              = parameters.getfloat('EARTHQUAKE', 'ray_resolution') # Step size in degrees to generate the ray parameter lookup table with
        self._water_damping               = parameters.getfloat('EARTHQUAKE', 'water_damping') # Correction factor to introduce losses in the water column

        self.datacentre                   = parameters.get('EARTHQUAKE', 'datacentre')
        self.catalog                      = parameters.get('EARTHQUAKE', 'catalog')
        self._event                       = parameters.get('EARTHQUAKE', 'event')
        self._model                       = parameters.get('EARTHQUAKE', 'model')

        self._init_event()

        for field in (
                '_water_sound_velocity',
                '_water_density'
            ):
            assert getattr(self, field) > 0, f"{field} must be >0, but was {field}"
        assert isinstance(self.water_depth, str) or self.water_depth > 0, f"water_depth must be >0, but was {self.water_depth}"
        assert self._ray_resolution > 0 and self._ray_resolution <= 180, f"ray_resolution must be between 0 and 180, but was {self._ray_resolution}"
        assert self._water_damping >= 0, f"water_damping must be at least 0, but was {self._water_damping}"

    def _init_event(self):
        """
        Retrieve event information from FDSN as part of the Earthquake construction.
        This function was only tested for the GCMT catalog so far.
        """
        client = op.clients.fdsn.client.Client(self.datacentre)
        self._event = client.get_events(eventid = self.event, catalog = self.catalog)[0]

    def _build_ray_parameter_table(self):
        if (EarthquakePressureStrainer.RAY_PARAMETERS is None or EarthquakePressureStrainer.RAY_PARAMETERS[1] - EarthquakePressureStrainer.RAY_PARAMETERS[0] > self._ray_resolution) and self.water_compressible:
            logger.info(f"Initialising ray parameters table with resolution {self._ray_resolution} degrees")

            EarthquakePressureStrainer.RAY_ANGLES = np.append(np.arange(0, 180, self._ray_resolution), 180)
            
            model = self.model.split('_')[0].lower()
            taup_model = op.taup.TauPyModel(model = model if model != 'ak135f' else 'ak135')
            EarthquakePressureStrainer.RAY_PARAMETERS = []
            for angle in EarthquakePressureStrainer.RAY_ANGLES:
                travel_times = taup_model.get_travel_times(
                        source_depth_in_km = self.event.preferred_origin().depth / 1000,
                        distance_in_degree = angle,
                    )
                travel_time = min(travel_times, key = lambda x: x.time)
                ray_parameter = travel_time.ray_param_sec_degree / op.geodetics.degrees2kilometers(1000) # s / m
                EarthquakePressureStrainer.RAY_PARAMETERS.append(ray_parameter)

            EarthquakePressureStrainer.RAY_PARAMETERS = np.array(EarthquakePressureStrainer.RAY_PARAMETERS)

    def get_normal_accelerations(self,
                path: Path,
                local_seismograms: Signal
            ) -> Signal:
        """
        Request seismograms from Syngine at fibre section centres, and transform them to normal seafloor acceleration at each coordinate.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - local_seismograms [Signal]: signal containing all three displacement components in m, relative to local coordinates, shape [C, T, D] where D indexes longitudinal, latitudinal, and normal components in that order
        
        Outputs:
        - [Signal] signal containing normal seafloor acceleration per path edge in m / s2, shape [C-1, T, 1].
        """
        normal_displacements = np.zeros(shape = (path.edge_count, local_seismograms.shape[1] + 2, 1))
        normal_displacements[:, 1:-1] = (local_seismograms.samples_time[:-1, :, 2, None] + local_seismograms.samples_time[1:, :, 2, None]) / 2
        normal_accelerations = Signal(
            samples = (normal_displacements[:, :-2] - 2 * normal_displacements[:, 1:-1] + normal_displacements[:, 2:]) * local_seismograms.sample_rate ** 2,
            sample_rate = local_seismograms.sample_rate
        )

        logger.debug("Returning normal accelerations")
        return normal_accelerations

    def _water_depth_from_bathymetry(self, path):
        with nc.Dataset(self.water_depth, 'r') as bathymetric_map:
            longitude_step  = int(np.floor(self.bathymetry_resolution_degrees / bathymetric_map.getncattr('geospatial_lon_resolution')))
            longitude_start = int(np.floor((np.min(path.longitudes) - bathymetric_map.getncattr('geospatial_lon_min')) / bathymetric_map.getncattr('geospatial_lon_resolution')))
            longitude_stop  = int(np.ceil((np.max(path.longitudes)  - bathymetric_map.getncattr('geospatial_lon_min')) / bathymetric_map.getncattr('geospatial_lon_resolution'))) + longitude_step
            latitude_step   = int(np.floor(self.bathymetry_resolution_degrees / bathymetric_map.getncattr('geospatial_lat_resolution')))
            latitude_start  = int(np.floor((np.min(path.latitudes) - bathymetric_map.getncattr('geospatial_lat_min')) / bathymetric_map.getncattr('geospatial_lat_resolution')))
            latitude_stop   = int(np.ceil((np.max(path.latitudes)  - bathymetric_map.getncattr('geospatial_lat_min')) / bathymetric_map.getncattr('geospatial_lat_resolution'))) + latitude_step
            
            grid_longitudes = range(longitude_start, longitude_stop, longitude_step) * bathymetric_map.getncattr('geospatial_lon_resolution') + bathymetric_map.getncattr('geospatial_lon_min')
            grid_latitudes  = range(latitude_start, latitude_stop, latitude_step) * bathymetric_map.getncattr('geospatial_lat_resolution') + bathymetric_map.getncattr('geospatial_lat_min')
            grid = bathymetric_map.variables['elevation'][latitude_start:latitude_stop:latitude_step, longitude_start:longitude_stop:longitude_step]

            # Bilinear interpolation in two steps
            water_depths = np.array([np.interp(path.centre_longitudes, grid_longitudes, grid[grid_latitude_index]) for grid_latitude_index in range(len(grid_latitudes))]) # [grid lat, grid lon] -> [grid lat, path lon]
            water_depths = np.array([np.interp(path.centre_latitudes[edge_index], grid_latitudes, water_depths[:, edge_index]) for edge_index in range(path.edge_count)]) # [grid lat, path lon] -> [path lat, path lon]

        return Signal(water_depths[:, None, None], 1)

    def request_water_depths(self,
                path: Path,
                timeout_initial: float = None,
                timeout_maximum: float = None
            ) -> Signal:
        """
        Interpreting longitudes and latitudes as chronological path coordinates, obtain seafloor depths at each edge center of this path.
        The depth is either constant along the path if water_depth was defined, or loaded from a bathymetric map otherwise.

        Inputs:
        - path [Path]: Fibre path with C vertices
        
        Outputs:
        - [Signal] seafloor depths in m, shape [C-1, 1, 1].
        """
        if not isinstance(self.water_depth, str):
            return Signal(np.full((*path.lengths.shape, 1, 1), self.water_depth), 1)

        return exponential_backoff(
                self._water_depth_from_bathymetry,
                (path,),
                timeout_initial,
                timeout_maximum,
                (OSError,),
                "Bathymetric map request failed; waiting {} seconds before trying again"
            )

    def get_differential_pressures(self,
                path: Path,
                normal_accelerations: Signal,
                water_depths: Signal
            ) -> Signal:
        """
        Interpreting longitudes and latitudes as chronological path coordinates, obtain differential seafloor water pressure at each edge center of this path.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - normal_accelerations [Signal]: signal containing normal seafloor acceleration in m / s2, shape [C-1, T, 1]
        - water_depths [Signal]: depth of each path edge, shape [C-1, 1, 1]
        
        Outputs:
        - [Signal] signal containing differential water pressure at the seafloor Pa, shape [C-1, T, 1].
        """
        differential_pressures = Signal(
            samples = self.water_density * water_depths.samples_time * normal_accelerations.samples_time, # kg / m / s2 = Pa, [C-1, T, 1]
            sample_rate = normal_accelerations.sample_rate
        )

        if self.water_compressible:
            if EarthquakePressureStrainer.RAY_ANGLES is None or EarthquakePressureStrainer.RAY_PARAMETERS is None or EarthquakePressureStrainer.RAY_PARAMETERS[1] - EarthquakePressureStrainer.RAY_PARAMETERS[0] > self._ray_resolution:
                self._build_ray_parameter_table()

            distance_angles = op.geodetics.base.locations2degrees(path.centre_latitudes, path.centre_longitudes, self.event.preferred_origin().latitude, self.event.preferred_origin().longitude) # [C-1]
            ray_parameters  = np.interp(distance_angles, EarthquakePressureStrainer.RAY_ANGLES, EarthquakePressureStrainer.RAY_PARAMETERS) # [C-1]

            constants = normal_accelerations.frequency_angular[None, :, None] * water_depths.samples_time * np.sqrt(1 - ray_parameters ** 2 * self.water_sound_velocity ** 2)[:, None, None] / self.water_sound_velocity # 1, [C-1, 1, 1]
            correction_factors = constants / np.tan(constants)
            np.divide( # Pa * rad * m / s / (rad / s * m) = Pa, 
                differential_pressures.samples_frequency, # Pa * m / s * tan(rad / s * m * 1 / (m / s)) = Pa * rad * m / s, [C-1, T, 1] * [1] * tan([1, T, 1] * [C-1, 1, 1] * [C-1, 1, 1] / [1])
                np.sqrt(correction_factors ** 2 + self.water_damping ** 2), # rad / s * m, [1, T, 1] * [C-1, 1, 1] * [C-1, 1, 1]
                out = differential_pressures.samples_frequency,
                where = normal_accelerations.frequency_angular[None, :, None] != 0
            )

        differential_pressures.samples[water_depths.samples_time[:, 0, 0] <= 0, :, :] = 0. # There is no water pressure where there is no water
        
        logger.debug("Returning differential pressures")
        return differential_pressures

    def get_fibre_strains_pressure(self,
                differential_pressures: Signal
            ) -> Signal:
        """
        Calculate longitudinal material strain by scaling the water pressure differences.

        Inputs:
        - differential_pressures: [Signal] signal containing differential water pressure at the seafloor Pa, shape [C-1, T, 1].

        Outputs:
        - [Signal] signal containing fibre strain, shape [C-1, T, 1].
        """
        fibre_strains = Signal(
            samples = self.pressure_strain_coefficient * differential_pressures.samples_time,
            sample_rate = differential_pressures.sample_rate
        )

        logger.debug("Returning pressure-induced fibre strains")
        return fibre_strains

    def strains_from_local_seismograms(self,
                path: Path,
                local_seismograms: Signal,
                normal_accelerations: Signal = None,
                water_depths: Signal = None,
                differential_pressures: Signal = None,
                return_normal_accelerations: bool = False,
                return_water_depths: bool = False,
                return_differential_pressures: bool = False,
                timeout_initial: float = None,
                timeout_maximum: float = None
            ) -> list:
        """
        Calculate pressure-induced fibre strain from local seismograms along a path.

        Inputs:
        - path [Path]: Fibre path with C vertices
        - local_seismograms [Signal]: signal containing all three displacement components in m, relative to local coordinates, shape [C, T, D] were C is the vertex, D indexes longitudinal, latitudinal, and normal components in that order
        - normal_accelerations [Signal]: signal containing normal seafloor acceleration in m / s2, shape [C-1, T, 1]. If None, this will be calculated from local_seismograms.
        - water_depths [Signal]: depth of each path edge, shape [C-1, 1, 1]. If None, this will be requested from a bathymetric map.
        - differential_pressures [Signal]: signal containing differential water pressure at the seafloor Pa, shape [C-1, T, 1]. If None, this will be calculated from normal_accelerations and water_depths.
        - return_normal_accelerations [bool]: if True, return the obtained normal accelerations in m/s2.
        - return_water_depths [bool]: if True, return the obtained water depths in m.
        - return_differential_pressures [bool]: if True, return the obtained differential pressures in Pa.
        - timeout_initial [float]: time in seconds to wait initially if the bathymetric map request fails, before trying again
        - timeout_maximum [float]: maximum waiting time in seconds that can be reached by doubling the waiting time repeatedly
    
        Outputs:
        - [Signal] if return_normal_accelerations is True, the obtained normal accelerations in m/s2, shape [C-1, T, 1].
        - [Signal] if return_water_depths is True, the obtained water depths in m, shape [C-1, 1, 1].
        - [Signal] if return_differential_pressures is True, the obtained differential pressures in Pa, shape [C-1, T, 1].
        - [Signal] the obtained fibre strains, shape [C-1, T, 1].
        """
        return_list = []

        if normal_accelerations is None:
            normal_accelerations = self.get_normal_accelerations(path, local_seismograms)

        if water_depths is None:
            water_depths = self.request_water_depths(path, timeout_initial, timeout_maximum)
        
        if differential_pressures is None:
            differential_pressures = self.get_differential_pressures(path, normal_accelerations, water_depths)
        if return_normal_accelerations:
            return_list.append(normal_accelerations)
        else:
            del normal_accelerations
        if return_water_depths:
            return_list.append(water_depths)
        else:
            del water_depths

        fibre_strains = self.get_fibre_strains_pressure(differential_pressures)
        if return_differential_pressures:
            return_list.append(differential_pressures)
        else:
            del differential_pressures
        
        return_list.append(fibre_strains)

        return return_list

    def save_strains_from_local_seismograms(self,
                dataset_local_seismograms: nc.Dataset,
                dataset_strains: nc.Dataset,
                path: Path,
                timeout_initial: float = None,
                timeout_maximum: float = None,
                spatial_batch_size: int = None,
                compression: str = 'zlib',
                compression_level: int = 4
            ):
        """
        Call strains_from_local_seismograms() and save the result to disk.
        The local seismograms must be on disk as well.
        Allows spatially batched calls to limit memory usage.

        Inputs:
        - dataset_local_seismograms [nc.Dataset, str]: the Dataset to load local seismograms from, generated by an EarthquakeSynthesiser, or the path to this Dataset (in the latter case, the file will only be locked when needed)
        - dataset_strains [nc.Dataset, str]: the Dataset to save pressure-induced strains and intermediate results to, or the path to this Dataset (in the latter case, the file will only be locked when needed)
        - path, timeout_initial, timeout_maximum: See strains_from_local_seismograms()
        - spatial_batch_size [int]: how many path vertices to process in memory at a time. Larger numbers are faster but use more memory. None to process all vertices at once.
        - compression, compression_level: see Signal.save()
        """
        def get_dataset_local_seismograms(mode: str = 'r'):
            if dataset_local_seismograms_path:
                return exponential_backoff(nc.Dataset, (dataset_local_seismograms_path, mode), timeout_initial, timeout_maximum, (OSError,), "EarthquakePressureStrainer: Couldn't open local seismograms dataset in " + ('read' if mode == 'r' else 'append') + " mode; waiting {} seconds before trying again")
            return dataset_local_seismograms

        def get_dataset_strains(mode: str = 'r'):
            if dataset_strains_path:
                return exponential_backoff(nc.Dataset, (dataset_strains_path, mode), timeout_initial, timeout_maximum, (OSError,), "EarthquakePressureStrainer: Couldn't open strains dataset in " + ('read' if mode == 'r' else 'append') + " mode; waiting {} seconds before trying again")
            return dataset_strains

        # Check local seismograms dataset and read some properties
        dataset_local_seismograms_path = None
        if isinstance(dataset_local_seismograms, str):
            dataset_local_seismograms_path = dataset_local_seismograms

        dataset_local_seismograms = get_dataset_local_seismograms('r')
        assert dataset_local_seismograms.variables['samples_real'].shape[-3] == path.vertex_count, f"local_seismograms must have one sample per path vertex {path.vertex_count}, but had {dataset_local_seismograms.variables['samples_real'].shape[-3]}"
        dataset_local_seismograms.close()

        if spatial_batch_size is None: spatial_batch_size = path.edge_count
        assert isinstance(spatial_batch_size, (int, np.integer)), f"spatial_batch_size must be int, but was {type(spatial_batch_size)}"
        assert spatial_batch_size >= 1, f"spatial_batch_size must be at least 1, but was {spatial_batch_size}"

        # Prepare strains dataset
        variable_names = ('normal_accelerations', 'water_depths', 'differential_pressures', 'strains_pressure')

        dataset_strains_path = None
        if isinstance(dataset_strains, str):
            dataset_strains_path = dataset_strains
        
        dataset_strains = get_dataset_strains('a')
        create_groups(dataset_strains, variable_names)

        if dataset_strains_path:
            dataset_strains.close()

        # Calculate and save strains
        for batch_index, batch_edge_start in enumerate(range(0, path.edge_count, spatial_batch_size)):
            batch_edge_stop = min(batch_edge_start + spatial_batch_size, path.edge_count)

            dataset_strains = get_dataset_strains('r')
            if 'samples_real' in dataset_strains.groups['strains_pressure'].variables and \
                    dataset_strains.groups['strains_pressure'].variables['samples_real'].shape[0] >= batch_edge_stop:
                logger.info(f"Pressure strains batch {batch_index + 1} of {int(np.ceil(path.edge_count / spatial_batch_size))} already on disk, skipping this calculation")
                
                if dataset_strains_path:
                    dataset_strains.close()

                continue

            if dataset_strains_path:
                dataset_strains.close()

            # Calculate the strains for this batch
            logger.info(f"Calculating pressure strains at coordinates {batch_edge_start + 1}-{batch_edge_stop} (batch {batch_index + 1} of {int(np.ceil(path.edge_count / spatial_batch_size))})")

            dataset_local_seismograms = get_dataset_local_seismograms('r')
            local_seismograms_batch = Signal.load(dataset_local_seismograms, {Dimension.DIMENSION.name + str(1): batch_edge_start}, {Dimension.DIMENSION.name + str(1): batch_edge_stop + 1})
            if dataset_local_seismograms_path:
                dataset_local_seismograms.close()

            variables_batch = self.strains_from_local_seismograms(
                    path[batch_edge_start:batch_edge_stop],
                    local_seismograms_batch,
                    return_normal_accelerations = True,
                    return_water_depths = True,
                    return_differential_pressures = True,
                    timeout_initial = timeout_initial,
                    timeout_maximum = timeout_maximum
                )

            # Save results
            logger.info(f"Saving pressure strains at coordinates {batch_edge_start + 1}-{batch_edge_stop} (batch {batch_index + 1} of {int(np.ceil(path.edge_count / spatial_batch_size))}) to disk")

            dataset_strains = get_dataset_strains('a')

            for variable_batch, variable_name in zip(variables_batch, variable_names):
                variable_batch.save(
                        dataset_strains.groups[variable_name],
                        {Dimension.DIMENSION.name + str(1): batch_edge_start},
                        compression = compression,
                        compression_level = compression_level
                    )

            if dataset_strains_path:
                dataset_strains.close()

    @property
    def water_sound_velocity(self):
        """
        [float] The speed of sound in water at the seafloor, in m / s
        """
        return self._water_sound_velocity

    @water_sound_velocity.setter
    def water_sound_velocity(self, value):
        raise AttributeError("Cannot change water sound velocity after instantiation; create a new instance instead")

    @property
    def water_depth(self):
        """
        [float] The depth of the sea in m, assumed constant, OR, [str] the DAP link to a bathymetric map.
        """
        return self._water_depth

    @water_depth.setter
    def water_depth(self, value):
        raise AttributeError("Cannot change water depth after instantiation; create a new instance instead")

    @property
    def bathymetry_resolution(self):
        """
        [float] The resolution in km at which to load the bathymetric map, if self.water_depth is a DAP link. Else, None
        """
        return self._bathymetry_resolution if isinstance(self.water_depth, str) else None

    @bathymetry_resolution.setter
    def bathymetry_resolution(self, value):
        raise AttributeError("Cannot change bathymetry resolution after instantiation; create a new instance instead")

    @property
    def bathymetry_resolution_degrees(self):
        """
        [float] The resolution in degrees at which to load the bathymetric map, if self.water_depth is a DAP link. Else, None
        """
        return op.geodetics.base.kilometers2degrees(self._bathymetry_resolution) if self.bathymetry_resolution is not None else None

    @bathymetry_resolution_degrees.setter
    def bathymetry_resolution_degrees(self, value):
        raise AttributeError("Cannot change bathymetry resolution after instantiation; create a new instance instead")

    @property
    def water_density(self):
        """
        [float] The density of water at the seafloor, in kg / m3
        """
        return self._water_density

    @water_density.setter
    def water_density(self, value):
        raise AttributeError("Cannot change water density after instantiation; create a new instance instead")

    @property
    def water_compressible(self):
        """
        [float] Whether the water column is vertically compressible
        """
        return self._water_compressible

    @water_compressible.setter
    def water_compressible(self, value):
        raise AttributeError("Cannot change water compressibility after instantiation; create a new instance instead")

    @property
    def pressure_strain_coefficient(self):
        """
        [float] The coefficient to translate from differential water pressure to fibre strain, in 1 / Pa
        """
        return self._pressure_strain_coefficient

    @pressure_strain_coefficient.setter
    def pressure_strain_coefficient(self, value):
        raise AttributeError("Cannot change strain coefficient after instantiation; create a new instance instead")

    @property
    def water_damping(self):
        """
        [float] Correction factor to introduce losses in the water column
        """
        return self._water_damping

    @water_damping.setter
    def water_damping(self, value):
        raise AttributeError("Cannot change water damping after instantiation; create a new instance instead")

    @property
    def event(self):
        """
        [str] The event identifier of this earthquake.
        """
        return self._event

    @event.setter
    def event(self, value):
        raise AttributeError("Cannot change earthquake event ID after instantiation; create a new instance instead")

    @property
    def model(self):
        """
        [str] The earth model used by Syngine to synthesise seismograms.
        """
        return self._model

    @model.setter
    def model(self, value):
        raise AttributeError("Cannot change earth model after instantiation; create a new instance instead")