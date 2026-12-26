"""
Test correctness of earthquake.py
"""
from configparser import ConfigParser
import json
import tempfile

import numpy as np
import netCDF4 as nc

from quakefibre import Earthquake, Path, Perturbation

path_coordinates = [
    [102.57171090634661, 5.791616724837154],
    [102.72290646910318, 5.906566563564761],
    [102.75470997931428, 5.902883822383411]
]

parameters_synthesiser = {'EARTHQUAKE': {
    'event': 'us6000ah9t',            # A historic earthquake event identifier (e.g. from https://www.globalcmt.org/)
    'catalog': 'us',                  # The catalog from which to retrieve this event
    'datacentre': 'USGS',             # The datacentre from which to access the earthquake metadata (see list at https://docs.obspy.org/packages/obspy.clients.fdsn.html)
    'model': 'ak135f_5s',             # Earth model for Syngine to use from https://ds.iris.edu/ds/products/syngine/#earth
    'step_length_sparse': '1',        # Distances at which to request seismograms in km; these seismograms are interpolated to all fibre section 
    'step_length_dense': '0.1',       # Distances at which to request seismograms in km; these seismograms are interpolated to all fibre section 
    'batch_size_sparse': '6',         # The number of seismograms to request at most simultaneously
    'batch_size_dense': '50',         # The number of seismograms to request at most simultaneously
    'worker_count': '5',              # Number of threads to request seismograms from Syngine simultaneously, high numbers (>20) might yield a temporary block
    'request_delay': '0.1'            # Minimum delay between filing concurrent seismogram requests (guidelines at https://ds.iris.edu/ds/nodes/dmc/services/usage/)
}}

parameters_friction = {'EARTHQUAKE': {
    'bond_stiffness': '112.7e6',      # Stiffness of the cable-seafloor bond in Pa
    'bond_adhesion_cohesion': '6000', # product of the adhesion between the cable and seafloor, and cohesion of the seafloor, in Pa
    'winkler_time_step': '0.001',     # Winkler foundation modelling time step in s
    'cable_areas': '[380.15e-6, 1995.7e-6, 932.3e-6, 707.0e-6, 1847.8e-6, 1834.7e-6, 1805.6e-6]', # Cross-section area per cable layer in m2
    'cable_youngs_moduli': '[116.9e9, 0.88e9, 9.78e9, 0.3025e9, 0.322e9, 197e9, 1.55e9]',         # Young's modulus per cable layer in Pa
    'cable_densities': '[8900, 930, 11360, 950, 950, 7800, 1000]',                                # Volume density per cable layer in kg / m3
    'temporal_batch_size': '3000'     # How many time samples to calculate friction 
}}

parameters_pressure_analytical = {'EARTHQUAKE': {
    'water_density': '1045',          # Water density at the seafloor in kg / m3
    'water_depth': 'http://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc', # OpenDAP URL to the bathymetric map to obtain water depth from, or a constant ocean depth value in m
    'bathymetry_resolution': '1',     # Resolution in km at which to request the bathymetric map, which is bilinearly interpolated to the fibre path
    'water_sound_velocity': '1500',   # Speed of sound through water at the ocean floor in m / s
    'water_compressible': 'true',     # Whether the water column is vertically compressible
    'water_damping': '0.3',           # Correction factor to introduce losses in the water column
    'ray_resolution': '0.5',          # Step size of ray parameter lookup table in degrees
    'pressure_strain_coefficient': '3.5e-9', # Coupling coefficient from pressure to strain in 1 / Pa
    'spatial_batch_size': '3000'      # How many coordinates to calculate pressure strain at simultaneously, or None to process all coordinates at once; larger numbers are faster but use more memory and save less often
}}

parameters_pressure_analytical_flat = {'EARTHQUAKE': {
    'water_density': '1045',        # Water density at the seafloor in kg / m3
    'water_depth': '4000',          # OpenDAP URL to the bathymetric map to obtain water depth from, or a constant ocean depth value in m
    'bathymetry_resolution': '1',   # Resolution in km at which to request the bathymetric map, which is bilinearly interpolated to the fibre path
    'water_sound_velocity': '1500', # Speed of sound through water at the ocean floor in m / s
    'water_compressible': 'true',   # Whether the water column is vertically compressible
    'water_damping': '0.3',         # Correction factor to introduce losses in the water column
    'ray_resolution': '0.5',        # Step size of ray parameter lookup table in degrees
    'pressure_strain_coefficient': '3.5e-9', # Coupling coefficient from pressure to strain in 1 / Pa
    'spatial_batch_size': '3000'    # How many coordinates to calculate pressure strain at simultaneously, or None to process all coordinates at once; larger numbers are faster but use more memory and save less often
}}

parameters_pressure_measured = {'EARTHQUAKE': {
    'water_density': '1045',          # Water density at the seafloor in kg / m3
    'water_depth': 'http://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc', # OpenDAP URL to the bathymetric map to obtain water depth from, or a constant ocean depth value in m
    'bathymetry_resolution': '1',     # Resolution in km at which to request the bathymetric map, which is bilinearly interpolated to the fibre path
    'water_compressible': 'false',    # Whether the water column is vertically compressible
    'filter_path': 'config/pacific_response.csv', # If not None (no filter), the path to a local .csv file containing taps to filter the hydrodynamic pressure with
    'pressure_strain_coefficient': '3.5e-9', # Coupling coefficient from pressure to strain in 1 / Pa
    'spatial_batch_size': '3000'      # How many coordinates to calculate pressure strain at simultaneously, or None to process all coordinates at once; larger numbers are faster but use more memory and save less often
}}

bathymetry_url = 'http://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc'
            
def test_earthquakes():
    path = Path(*zip(*path_coordinates))
    
    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    parameters.read_dict(parameters_pressure_analytical)
    earthquake = Earthquake(parameters)

    local_seismograms                  = earthquake.request_local_seismograms(path, None, parameters.getint('EARTHQUAKE', 'batch_size_sparse'), parameters.getint('EARTHQUAKE', 'worker_count'), parameters.getfloat('EARTHQUAKE', 'request_delay'), 1, 300)
    projected_seismograms              = earthquake.friction_strainer.get_projected_seismograms(path, local_seismograms)
    fibre_displacements, fibre_state   = earthquake.friction_strainer.get_fibre_displacements(path, projected_seismograms)
    strains_friction                   = earthquake.friction_strainer.get_fibre_strains_friction(path, fibre_displacements)
    assert local_seismograms.shape[0]  == path.vertex_count, f"path vertex count should match the first dimension of local_seismograms, but these were {path.vertex_count} and {local_seismograms.shape[0]}"
    assert local_seismograms.shape[2]  == 3, f"local_seismograms should have three channels (normal, longitude, latitude), but had {local_seismograms.shape[2]}"
    assert projected_seismograms.shape == (*local_seismograms.shape[:2], 1), f"projected_seismograms and local_seismograms should have shapes [C, T, 1] and [C, T, 3], but had shapes {projected_seismograms.shape} and {local_seismograms.shape}"
    assert fibre_displacements.shape   == (*local_seismograms.shape[:2], 2), f"fibre_displacements and local_seismograms should have shape [C, T, 2] and [C, T, 3], but had shapes {fibre_displacements.shape} and {local_seismograms.shape}"
    assert fibre_state.shape           == (local_seismograms.shape[0], 1, 4), f"fibre_state and local_seismograms should have shapes [C, 1, 4] and [C, T, 3], but had shapes {fibre_state.shape} and {local_seismograms.shape}"
    assert strains_friction.shape      == (local_seismograms.shape[0] - 1, local_seismograms.shape[1], 1), f"strains_friction and local_seismograms should have shapes [C - 1, T, 1] and [C, T, 2], but had shapes {strains_friction.shape} and {local_seismograms.shape}"

    normal_accelerations                = earthquake.pressure_strainer.get_normal_accelerations(path, local_seismograms)
    water_depths                        = earthquake.pressure_strainer.request_water_depths(path, 1, 300)
    differential_pressures              = earthquake.pressure_strainer.get_differential_pressures(path, normal_accelerations, water_depths)
    strains_pressure                    = earthquake.pressure_strainer.get_fibre_strains_pressure(differential_pressures)
    assert normal_accelerations.shape   == (local_seismograms.shape[0] - 1, local_seismograms.shape[1], 1), f"normal_accelerations and local_seismograms should have shapes [C - 1, T, 1] and [C, T, 3], but had shapes {normal_accelerations.shape} and {local_seismograms.shape}"
    assert water_depths.shape           == (local_seismograms.shape[0] - 1, 1, 1), f"water_depths and local_seismograms should have shapes [C - 1, 1, 1] and [C, T, 3], but had shapes {water_depths.shape} and {local_seismograms.shape}"
    assert differential_pressures.shape == normal_accelerations.shape, f"differential_pressures and normal_accelerations should have the same shapes, but had shapes {differential_pressures.shape} and {normal_accelerations.shape}"
    assert strains_pressure.shape       == differential_pressures.shape, f"strains_pressure and differential_pressures should have the same shapes, but had shapes {strains_pressure.shape} and {differential_pressures.shape}"
    assert not np.allclose(strains_pressure.samples_time, strains_friction.samples_time, atol = np.max(strains_pressure.samples_time)), f"Strains from pressure and friction fibres were the same for the same earthquake, but should be different."

    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    parameters.read_dict(parameters_pressure_analytical_flat)
    earthquake = Earthquake(parameters)
    water_depths                        = earthquake.pressure_strainer.request_water_depths(path, 1, 300)
    differential_pressures              = earthquake.pressure_strainer.get_differential_pressures(path, normal_accelerations, water_depths)
    strains_pressure_flat               = earthquake.pressure_strainer.get_fibre_strains_pressure(differential_pressures)
    assert not np.allclose(strains_pressure.samples_time, strains_pressure_flat.samples_time, atol = np.max(strains_pressure.samples_time)), f"Pressure strains using bathymetric and constant depth were the same for the same earthquake, but should be different."

    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    parameters.read_dict(parameters_pressure_measured)
    earthquake = Earthquake(parameters)
    water_depths              = earthquake.pressure_strainer.request_water_depths(path, 1, 300)
    differential_pressures    = earthquake.pressure_strainer.get_differential_pressures(path, normal_accelerations, water_depths)
    strains_pressure_measured = earthquake.pressure_strainer.get_fibre_strains_pressure(differential_pressures)
    assert not np.allclose(strains_pressure.samples_time, strains_pressure_measured.samples_time, atol = np.max(strains_pressure.samples_time)), f"Pressure strains using analytical and measured ocean filters were the same for the same earthquake, but should be different."

def test_concurrency():
    path = Path(*zip(*path_coordinates))
    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    earthquake = Earthquake(parameters)

    local_seismograms_sequential = earthquake.request_local_seismograms(path, None, parameters.getint('EARTHQUAKE', 'batch_size_sparse'), 1, 0)
    local_seismograms_concurrent = earthquake.request_local_seismograms(path, None,  1, parameters.getint('EARTHQUAKE', 'worker_count'), parameters.getint('EARTHQUAKE', 'worker_count'), parameters.getfloat('EARTHQUAKE', 'request_delay'))
    
    assert np.allclose(local_seismograms_sequential.samples_time, local_seismograms_concurrent.samples_time), f"Seismograms must match when requested sequentially or concurrently, but didn't"

def test_interpolation():
    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    earthquake = Earthquake(parameters)

    path_sparse = Path(*zip(*path_coordinates)).interpolated(parameters.getfloat('EARTHQUAKE', 'step_length_sparse'))
    path_dense  = Path(*zip(*path_coordinates)).interpolated(parameters.getfloat('EARTHQUAKE', 'step_length_dense'))

    local_seismograms_sparse = earthquake.request_local_seismograms(
            path_sparse,
            None,
            parameters.getint('EARTHQUAKE', 'batch_size_sparse'),
            parameters.getint('EARTHQUAKE', 'worker_count'),
            parameters.getfloat('EARTHQUAKE', 'request_delay'),
            1, 300
        )
    strains_friction_sparse = earthquake.request_fibre_strains(
            path_sparse,
            local_seismograms_sparse,
            timeout_initial = 1, timeout_maximum = 300
        )[-2]
    strains_friction_interpolated = strains_friction_sparse.interpolated(path_dense)

    local_seismograms_dense = earthquake.request_local_seismograms(
            path_dense,
            None,
            parameters.getint('EARTHQUAKE', 'batch_size_dense'),
            parameters.getint('EARTHQUAKE', 'worker_count'),
            parameters.getfloat('EARTHQUAKE', 'request_delay'),
            1, 300
        )
    strains_friction_raw = earthquake.request_fibre_strains(
            path_dense,
            local_seismograms_dense,
            timeout_initial = 1, timeout_maximum = 300
        )[-2]

    assert strains_friction_interpolated.shape == strains_friction_raw.shape, f"Synthesised and interpolated friction strains must have the same shapes, but these were {strains_friction_raw.shape} and {strains_friction_interpolated.shape}"
    # assert np.allclose(
    #         strains_friction_raw.strains,
    #         strains_friction_interpolated.strains,
    #         atol = 1e-6, rtol = 1
    #     ), "Synthesised and interpolated friction strains must be close, but weren't"
    
    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_pressure_analytical)
    earthquake = Earthquake(parameters)
    strains_pressure_interpolated = earthquake.request_fibre_strains(
            path_sparse,
            local_seismograms_sparse,
            1, 300
        )[-1].interpolated(path_dense)

    strains_pressure_raw = earthquake.request_fibre_strains(
            path_dense,
            local_seismograms_dense,
            timeout_initial = 1, timeout_maximum = 300
        )[-1]

    assert strains_pressure_interpolated.shape == strains_pressure_raw.shape, f"Synthesised and interpolated pressure strains must have the same shapes, but these were {strains_pressure_raw.shape} and {strains_pressure_interpolated.shape}"
    # assert np.allclose(
    #         strains_pressure_raw.strains,
    #         strains_pressure_interpolated.strains,
    #         atol = 1e-6, rtol = 1
    #     ), "Synthesised and interpolated pressure strains must be close, but weren't"

def test_intervals():
    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    earthquake = Earthquake(parameters)
    
    path = Path(*zip(*path_coordinates)).interpolated(parameters.getfloat('EARTHQUAKE', 'step_length_dense'))

    local_seismograms = earthquake.request_local_seismograms(
            path,
            1,
            parameters.getint('EARTHQUAKE', 'batch_size_dense'),
            parameters.getint('EARTHQUAKE', 'worker_count'),
            parameters.getfloat('EARTHQUAKE', 'request_delay'),
            1, 300
        )

    assert local_seismograms.duration == 1, f"Requested seismogram for 1 second, but it lasted {local_seismograms.duration}"
    # assert local_seismograms.start_time == 0, f"Seismogram should start at 0s, but started at {local_seismograms.start_time} s"

def test_saving():
    parameters = ConfigParser()
    parameters.read_dict(parameters_synthesiser)
    parameters.read_dict(parameters_friction)
    earthquake = Earthquake(parameters)
    
    path = Path(*zip(*path_coordinates)).interpolated(parameters.getfloat('EARTHQUAKE', 'step_length_dense'))

    local_seismograms = earthquake.request_local_seismograms(
            path,
            1,
            parameters.getint('EARTHQUAKE', 'batch_size_dense'),
            parameters.getint('EARTHQUAKE', 'worker_count'),
            parameters.getfloat('EARTHQUAKE', 'request_delay'),
            1, 300
        )
    
    strains_friction = earthquake.request_fibre_strains(
            path,
            local_seismograms,
            timeout_initial = 1, timeout_maximum = 300
        )[-2]

    file = tempfile.NamedTemporaryFile(suffix = '.nc')
    perturbation_dataset = nc.Dataset(file.name, 'w')
    strains_friction.save(perturbation_dataset, step_start = 2, sample_start = 1)
    perturbation_dataset_loaded = nc.Dataset(file.name, 'r')
    strains_friction_loaded = Perturbation.load(perturbation_dataset_loaded, step_start = 2, sample_start = 1)
    strains_friction_loaded_partial = Perturbation.load(perturbation_dataset_loaded, step_start = 1 + 2, sample_start = 0 + 1, step_stop = 14 + 2, sample_stop = 3 + 1)
    file.close()

    assert strains_friction == strains_friction_loaded, f"Perturbation changed after conversion to- and from a Dataset"
    assert strains_friction.xp.allclose(
        strains_friction.strains[1 + 2:14 + 2, 0 + 1:3 + 1], # loaded step_stop - saved step_start
        strains_friction_loaded_partial.strains # saved step_start - loaded step_start
    ), f"Partial Perturbation changed after conversion to- and from a Dataset"