"""
A script demonstrating the entire end-to-end chain, propagating a continuous wave through a fibre during an earthquake.
"""

# Imports
from configparser import ConfigParser
import argparse
import os
import sys
import time
import logging

from quakefibre import FibreCNLSE, Earthquake, Transceiver, Device, Perturbation, Signal, Dimension, create_groups

import numpy as np
try:
    import cupy as cp
except:
    pass
import netCDF4 as nc

def read_and_process_input_arguments():
    parser = argparse.ArgumentParser(
        prog = 'python scripts/demo_end_to_end.py',
        formatter_class = argparse.ArgumentDefaultsHelpFormatter,
        description = "Transmit a continuous-wave signal through an optical fibre during an earthquake. Save the input- and output signals in Jones space. Requires the testing version of quakefibre to be installed (see README.md).",
        argument_default = argparse.SUPPRESS
    )
    group_configuration = parser.add_argument_group("Configuration")
    group_configuration.add_argument("--configs", help = "Paths from the current working directory to all configuration files to load, detailing information on the fibre, earthquake, and signal to transmit. The configuration file(s together) must contain sections FIBRE, EARTHQUAKE, TRANSCEIVER and SIGNAL.", type = str, nargs = '+', required = True)
    group_configuration.add_argument("--alpha-friction", help = "Extra parameter with which to scale the fibre strain from cable-floor friction. Must have equally many values as alpha-pressure.", type = float, nargs = '+', default = [1,], required = False)
    group_configuration.add_argument("--alpha-pressure", help = "Extra parameter with which to scale the fibre strain from hydrostatic pressure. Must have equally many values as alpha-friction.", type = float, nargs = '+', default = [1,], required = False)
    group_results = parser.add_argument_group("Saving results")
    group_results.add_argument("--out", help = "Directory path from the current working directory where to save all results.", type = str, required = True)
    group_results.add_argument("--make-out", help = "If --out doesn't exist, and the --make-out flag is passed, create a new directory at --out.", action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms = parser.add_argument_group("Saving and loading raw and processed synthetic seismograms")
    group_seismograms.add_argument("--seismograms", help = "File path from the current working directory where to save/load earthquake seismograms obtained from Syngine (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk.", type = str, required = False)
    group_seismograms.add_argument("--make-seismograms", help = "If the directory to --seismograms doesn't exist, and the --make-seismograms flag is passed, create a new directory to --seismograms if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--overwrite-seismograms", help = "If --seismograms exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--timeout-initial", help = "First timeout to use, in seconds, during exponential backoff when seismogram request fails", type = float, default = 1., required = False)
    group_seismograms.add_argument("--timeout-maximum", help = "Maximum timeout to use, in seconds, during exponential backoff when seismogram request fails", type = float, default = 600., required = False)
    group_seismograms.add_argument("--seismogram-process-batch", help = "If saving seismograms to disk, this is the number of time steps in which to load them into memory for further processing. Larger = less memory usage, but slower.", type = int, required = False)
    group_fibre = parser.add_argument_group("Saving and loading the optical fibre")
    group_fibre.add_argument("--fibre", help = "File path from the current working directory where to save/load fibre realisations (ending with .nc extension). If not defined, don't save or load fibre realisations from disk.", type = str, required = False)
    group_fibre.add_argument("--make-fibre", help = "If the directory to --fibre doesn't exist, and the --make-fibre flag is passed, create a new directory to --fibre if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_fibre.add_argument("--overwrite-fibre", help = "If --fibre exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_computation = parser.add_argument_group("Computation, saving and logging")
    group_computation.add_argument("--GPU", help = "Index of the CUDA-enabled GPU to use. Leave out to run on CPU. Requires the CUDA version of quakefibre to be installed (see README.md).", type = int, choices = [] if 'cupy' not in sys.modules else list(range(cp.cuda.runtime.getDeviceCount())), required = False)
    group_computation.add_argument("--compression", help = "Compression algorithm to use when saving results, the fibre, and/or perturbations; see https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables.", type = str, default = 'zlib', required = False)
    group_computation.add_argument("--compression-level", help = "The level of compression from 0 (no compression, fast read/write, large file) to 9 (maximum compression, slow read/write, small file).", type = int, choices = list(range(10)), default = 4, required = False)
    group_computation.add_argument("--logging-level", help = "At which level to print logging messages.", type = str, choices = ["NOTSET", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default = "NOTSET", required = False)
    arguments = parser.parse_args()

    logging.basicConfig(level = getattr(logging, arguments.logging_level), format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger()

    logger.info("Reading arguments")
    # Verify validity of passed flags
    for config in arguments.configs:
        assert config.endswith('.ini'), f"Config path must end with .ini, but was \"{config}\""
        assert os.path.isfile(config), f"Config \"{config}\" doesn't exist or is not a file"

    if 'GPU' in arguments:
        try:
            assert 'cupy' in sys.modules
            a = cp.array([1, 2, 3])
            a + a
        except:
            raise AssertionError("--GPU was specified, but cupy is not operational. Make sure you have a CUDA-enabled GPU, and installed the [cuda..x] or [cuda..x-local] version of quakefibre (see README.md)")

        cp.cuda.Device(arguments.GPU).use()

    if not os.path.exists(arguments.out) and arguments.make_out:
        logger.info(f"Output path \"{arguments.out}\" doesn't exist, creating new directory")
        os.makedirs(arguments.out)

    assert os.path.isdir(arguments.out), f"Output path \"{arguments.out}\" doesn't exist or is not a directory"

    for flag in 'fibre', 'seismograms':
        if flag in arguments:
            flag_directory, _ = os.path.split(getattr(arguments, flag))
            
            if len(flag_directory) == 0:
                flag_directory = '.'
            
            if not os.path.exists(flag_directory) and getattr(arguments, f'make_{flag}'):
                logger.info(f"{flag.capitalize()} directory \"{flag_directory}\" doesn't exist, creating new directory")
                os.makedirs(flag_directory)

            if os.path.exists(getattr(arguments, flag)) and getattr(arguments, f'overwrite_{flag}'):
                os.remove(getattr(arguments, flag))

            assert os.path.isdir(flag_directory), f"{flag.capitalize()} directory \"{flag_directory}\" doesn't exist or is not a directory"

        else:
            if getattr(arguments, f'make_{flag}'):
                logger.warning(f"Flag --make-{flag} was passed, but doesn't do anything as --{flag} wasn't passed")
            if getattr(arguments, f'overwrite_{flag}'):
                logger.warning(f"Flag --overwrite-{flag} was passed, but doesn't do anything as --{flag} wasn't passed")

    if 'seismograms' in arguments:
        with nc.Dataset(arguments.seismograms, 'a') as dataset:
            # create_groups(dataset, ('local_seismograms', 'projected_seismograms', 'fibre_displacements_initial', 'fibre_displacements', 'strain_friction', 'normal_accelerations', 'water_depths', 'differential_pressures', 'strain_pressure'))
            create_groups(dataset, ('local_seismograms', 'projected_seismograms', 'fibre_displacements', 'strains_friction', 'normal_accelerations', 'water_depths', 'differential_pressures', 'strains_pressure', 'projected_seismogram_initial', 'fibre_state_initial'))

    if 'seismogram_process_batch' not in arguments:
        arguments.seismogram_process_batch = None
    else:
        assert arguments.seismogram_process_batch > 0, f"--seismogram-process-batch must be at least 1, but was {arguments.seismogram_process_batch}"

    # Load system parameters
    parameters = ConfigParser(inline_comment_prefixes = '#')
    parameters.read(arguments.configs)

    return [arguments, parameters, logger]

def create_simulator(configuration):
    arguments, parameters, logger = configuration

    logger.info("Initialising simulation")

    transceiver = Transceiver(parameters)
    
    write_fibre = 'fibre' in arguments and (arguments.overwrite_fibre or not os.path.isfile(arguments.fibre))
    if 'fibre' in arguments and not write_fibre:
        with nc.Dataset(arguments.fibre, 'r') as fibre_dataset:
            fibre = FibreCNLSE.load(fibre_dataset)
    else:
        fibre = FibreCNLSE(parameters, arguments.timeout_initial, arguments.timeout_maximum)
        if write_fibre:
            logger.info("Saving fibre")
            with nc.Dataset(arguments.fibre, 'w') as fibre_dataset:
                fibre.save(fibre_dataset, compression = arguments.compression, compression_level = arguments.compression_level)
    
    earthquake = Earthquake(parameters)
    assert earthquake.friction_strainer_enabled and earthquake.pressure_strainer_enabled, f"Script only supports cases where both friction and pressure strain are applied"
    earthquake_path = fibre.path.interpolated(parameters.getfloat('EARTHQUAKE', 'step_length'))
    
    # Transmit a continuous-wave signal
    logger.info("Transmitting signal")
    transmitted_signal = transceiver.transmit_continuous(
            symbol = [1, 0],
            symbol_count = parameters.getint('SIGNAL', 'symbol_count'),
            carrier_wavelength = parameters.getfloat('SIGNAL', 'carrier')
        )

    # Save transmitted signal
    with nc.Dataset(os.path.join(arguments.out, 'transmitted_signal.nc'), 'w') as signal_dataset:
        transmitted_signal.save(signal_dataset, compression = arguments.compression, compression_level = arguments.compression_level)

    return [fibre, earthquake, earthquake_path, transmitted_signal]

def obtain_local_seismograms(model, configuration):
    arguments, parameters, logger = configuration
    fibre, earthquake, earthquake_path, transmitted_signal = model

    if 'seismograms' in arguments:
        seismograms_dataset = nc.Dataset(arguments.seismograms, 'a')
        local_seismograms_dataset = seismograms_dataset.groups['local_seismograms']
        if 'samples_real' in local_seismograms_dataset.variables:
            return [seismograms_dataset, None, local_seismograms_dataset.variables['samples_real'].shape[local_seismograms_dataset.getncattr('sample_axis')]]

    logger.info("Obtaining fibre strains")
    local_seismograms = earthquake.request_local_seismograms(
            path            = earthquake_path,
            duration        = parameters.getfloat('EARTHQUAKE', 'duration'),
            batch_size      = parameters.getint('EARTHQUAKE', 'request_batch_size'),
            worker_count    = parameters.getint('EARTHQUAKE', 'worker_count'),
            request_delay   = parameters.getfloat('EARTHQUAKE', 'request_delay'),
            timeout_initial = arguments.timeout_initial,
            timeout_maximum = arguments.timeout_maximum
        )
    local_seismograms_sample_count = local_seismograms.sample_count

    if 'seismograms' in arguments:
        local_seismograms.save(seismograms_dataset.groups['local_seismograms'], compression = arguments.compression, compression_level = arguments.compression_level)
        del local_seismograms
        return [seismograms_dataset, None, local_seismograms_sample_count]

    return [None, local_seismograms, local_seismograms_sample_count]

def batch_inputs_from_disk(seismograms_dataset, time_start_index, time_stop_index, input_names, state_names, strain_names):
    iteration_processed = True
    for strain_name in strain_names:
        if 'strains' not in seismograms_dataset.groups[strain_name].variables or \
                seismograms_dataset.groups[strain_name].variables['strains'].shape[-1] < time_stop_index:
            iteration_processed = False
            break
    
    if iteration_processed:
        return None, None # This iteration was already processed and saved on a previous run

    batch_inputs = {}
    batch_inputs['local_seismograms'] = Signal.load(seismograms_dataset.groups['local_seismograms'], {Dimension.SAMPLES.name: time_start_index}, {Dimension.SAMPLES.name: time_stop_index})

    for input_name in input_names:
        try:    batch_inputs[input_name] = Signal.load(seismograms_dataset.groups[input_name], {Dimension.SAMPLES.name: time_start_index}, {Dimension.SAMPLES.name: time_stop_index})
        except: batch_inputs[input_name] = None

    try:    batch_inputs['water_depths'] = Signal.load(seismograms_dataset.groups['water_depths'])
    except: batch_inputs['water_depths'] = None

    for input_name in state_names:
        try:    batch_inputs[input_name] = Signal.load(seismograms_dataset.groups[input_name], {Dimension.SAMPLES.name: batch_index}, {Dimension.SAMPLES.name: batch_index + 1})
        except: batch_inputs[input_name] = None

    batch_return_outputs = {'return_' + name: True for name in input_names + ['water_depths']} | {'return_' + name.replace('initial', 'final'): True for name in state_names}

    return batch_inputs, batch_return_outputs

def return_values_to_disk(earthquake, batch_index, time_start_index, batch_inputs, batch_return_outputs, return_values, seismograms_dataset, input_names, state_names, strain_names, arguments):
    for input_name in input_names[:3] + ['water_depths'] + input_names[3:] + state_names:
        if not batch_return_outputs['return_' + input_name.replace('initial', 'final')]:
            continue

        return_value = return_values.pop(0)
        if return_value is None:
            continue

        if input_name in state_names or batch_inputs[input_name] is None or return_value != batch_inputs[input_name]:
            return_value.save(
                    seismograms_dataset.groups[input_name],
                    {} if input_name == 'water_depths' else {Dimension.SAMPLES.name: time_start_index if input_name in input_names else batch_index + 1},
                    compression = arguments.compression,
                    compression_level = arguments.compression_level
                )

        del return_value

    for strain_name in strain_names:
        return_value = return_values.pop(0)
        if return_value is None: continue
        perturbation = earthquake.strains_twists_to_perturbations((return_value,))[0]
        perturbation.save(seismograms_dataset.groups[strain_name], sample_start = time_start_index, compression = arguments.compression, compression_level = arguments.compression_level)

def obtain_fibre_strains(seismograms, model, configuration):
    arguments, _, logger = configuration
    _, earthquake, earthquake_path, _ = model
    seismograms_dataset, local_seismograms, local_seismograms_sample_count = seismograms

    if 'seismogram_process_batch' not in arguments:
        arguments.seismogram_process_batch = local_seismograms_sample_count

    if 'seismograms' not in arguments:
        strains_friction = Signal(
                samples = np.zeros((earthquake_path.edge_count, local_seismograms_sample_count, 1), dtype = float),
                sample_rate = local_seismograms.sample_rate
            )
        strains_pressure = strains_friction.copy()

    batch_count = int(np.ceil(local_seismograms_sample_count / arguments.seismogram_process_batch))

    input_names  = ['projected_seismograms', 'fibre_displacements', 'normal_accelerations', 'differential_pressures']
    state_names  = ['projected_seismogram_initial', 'fibre_state_initial']
    strain_names = ['strains_friction', 'strains_pressure']
    projected_seismogram_initial = None
    fibre_state_initial = None
    for batch_index, time_start_index in enumerate(range(0, local_seismograms_sample_count, arguments.seismogram_process_batch)):
        logger.info(f"Calculating fibre strains in time batch {batch_index + 1} of {batch_count}")
        time_stop_index = min(time_start_index + arguments.seismogram_process_batch, local_seismograms_sample_count)

        # Prepare inputs
        if 'seismograms' in arguments:
            batch_inputs, batch_return_outputs = batch_inputs_from_disk(seismograms_dataset, time_start_index, time_stop_index, input_names, state_names, strain_names)
            if batch_inputs is None and batch_return_outputs is None:
                logger.info(f"Strains from this batch were already saved; continuing to the next batch")
                continue

        else:
            batch_inputs = {
                    'local_seismograms': local_seismograms[time_start_index:time_stop_index],
                    'projected_seismograms_initial': projected_seismogram_initial,
                    'fibre_state_initial': fibre_state_initial
                }
            batch_return_outputs = {'return_' + name: False for name in input_names + ['water_depths']} | {'return_' + name.replace('initial', 'final'): True for name in state_names}

        # Calculate strains
        return_values = earthquake.strains_from_local_seismograms(
                earthquake_path,
                **batch_inputs,
                **batch_return_outputs,
                timeout_initial = arguments.timeout_initial,
                timeout_maximum = arguments.timeout_maximum
            )

        # Save results
        projected_seismogram_initial = return_values[-4]
        fibre_state_initial = return_values[-3]

        if 'seismograms' in arguments:
            return_values_to_disk(earthquake, batch_index, time_start_index, batch_inputs, batch_return_outputs, return_values, seismograms_dataset, input_names, state_names, strain_names, arguments)

        else:
            if strains_friction is not None:
                if return_values[-2] is not None:
                    strains_friction.append(return_values[-2])
                else:
                    logger.warning("Earthquake returned None for friction-induced strain; disabling friction strain for whole simulation")
                    strains_friction = None

            if strains_pressure is not None:
                if return_values[-1] is not None:
                    strains_pressure.append(return_values[-1])
                else:
                    logger.warning("Earthquake returned None for pressure-induced strain; disabling pressure strain for whole simulation")
                    strains_pressure = None

    if 'seismograms' in arguments:
        return None

    strains = []
    if strains_friction is not None: strains.append(strains_friction)
    if strains_pressure is not None: strains.append(strains_pressure)
    perturbations = earthquake.strains_twists_to_perturbations(strains)

    return perturbations

def propagate_signal(perturbations, seismograms, model, configuration):
    seismograms_dataset, _, _ = seismograms
    fibre, _, earthquake_path, transmitted_signal = model
    arguments, parameters, logger = configuration

    logger.info(f"Starting signal propagation")

    # At what times to start transmitting the signal, to 'catch' the earthquake at different moments
    transmission_start_times = np.arange(parameters.getfloat('SIGNAL', 'transmission_start'), parameters.getfloat('SIGNAL', 'transmission_stop'), parameters.getfloat('SIGNAL', 'transmission_step')) # Zhan et al. measured 20 samples / second; transmit a short signal every 1 / 20 seconds
    propagated_signals = []
    for _ in zip(arguments.alpha_friction, arguments.alpha_pressure):
        propagated_signals.append(transmitted_signal.copy())
        if 'GPU' in arguments:
            propagated_signals[-1].to_device(Device.CUDA)

    # Consider one piece of the fibre at a time, to limit memory usage
    steps_per_piece = parameters.getint('FIBRE', 'steps_per_piece')
    step_starts = np.arange(0, fibre.step_path.edge_count, steps_per_piece)

    earthquake_step_start = 0
    earthquake_step_stop  = earthquake_path.edge_count
    start_time = time.time()
    for piece_index, step_start in enumerate(step_starts):
        logger.info(f"Evaluating fibre piece {piece_index + 1} of {len(step_starts)}")

        step_stop = min(step_start + steps_per_piece, fibre.step_path.edge_count)
        piece_step_path = fibre.step_path[step_start:step_stop]

        # Interpolate the perturbation from the sparse earthquake path to the dense fibre path
        if 'seismograms' in arguments:
            # earthquake_step_start = max(np.argwhere(earthquake_path.positions[:-1] > fibre.step_path.positions[step_start])[0, 0] - 1, 0)
            # earthquake_step_stop  = min(np.argwhere(earthquake_path.positions[1:]  < fibre.step_path.positions[step_stop + 1])[-1, 0] + 1, earthquake_path.edge_count)

            # earthquake_step_start_candidates = np.argwhere(earthquake_path.positions[1:]  <= fibre.step_path.positions[step_start])
            # earthquake_step_start = earthquake_step_start_candidates[-1, 0]  if len(earthquake_step_start_candidates) > 0 else 0
            # earthquake_step_end_candidates   = np.argwhere(earthquake_path.positions[:-1] >= fibre.step_path.positions[step_stop])
            # earthquake_step_stop  = earthquake_step_end_candidates[0, 0] + 1 if len(earthquake_step_end_candidates)   > 0 else earthquake_path.edge_count

            earthquake_step_start_candidates = np.argwhere(earthquake_path.centre_positions  <= fibre.step_path.centre_positions[step_start])
            earthquake_step_start = earthquake_step_start_candidates[-1, 0] if len(earthquake_step_start_candidates) > 0 else 0
            earthquake_step_end_candidates   = np.argwhere(earthquake_path.centre_positions >= fibre.step_path.centre_positions[step_stop - 1])
            earthquake_step_end   = earthquake_step_end_candidates[0, 0]    if len(earthquake_step_end_candidates)   > 0 else earthquake_path.edge_count - 1
            earthquake_step_stop  = earthquake_step_end + 1
            perturbations = []
            for strain_name in ['strains_friction', 'strains_pressure']:
                if seismograms_dataset.groups[strain_name].variables['strains'].shape[-1] >= earthquake_step_stop:
                    perturbations.append(Perturbation.load(seismograms_dataset.groups[strain_name], earthquake_step_start, earthquake_step_stop))
            assert len(perturbations) > 0, f"Tried to load perturbations, but none were available"

        logger.info("Interpolating perturbations")
        piece_perturbations = []
        for perturbation in perturbations:
            piece_perturbations.append(perturbation.interpolated(
                    original_positions = earthquake_path.centre_positions[earthquake_step_start:earthquake_step_stop],
                    new_positions = fibre.step_path.centre_positions[step_start] + piece_step_path.centre_positions
                ))

        # Propagate signal through fibre for all values of alpha
        for alpha_index, alphas in enumerate(zip(arguments.alpha_friction, arguments.alpha_pressure)):
            logger.info(f"Propagating for alpha value {alpha_index + 1} of {len(arguments.alpha_friction)} ({alphas[0]} friction, {alphas[1]} pressure)")
            # piece_perturbations_alpha = [
            #         Perturbation(
            #             start_time = piece_perturbation.start_time,
            #             strains = alpha * piece_perturbation.strains,
            #             twists = piece_perturbation.twists,
            #             sample_rate = piece_perturbation.sample_rate,
            #             domain = piece_perturbation.domain
            #         ) for alpha, piece_perturbation in zip(alphas, piece_perturbations)
            #     ]
            piece_perturbation_alphas = Perturbation(
                    start_time = piece_perturbations[0].start_time,
                    strains = alphas[0] * piece_perturbations[0].strains + alphas[1] * piece_perturbations[1].strains,
                    twists = None,
                    sample_rate = piece_perturbations[0].sample_rate,
                    domain = piece_perturbations[0].domain
                )

            propagated_signals[alpha_index] = fibre(
                    signal = propagated_signals[alpha_index],
                    transmission_start_times = transmission_start_times,
                    perturbations = piece_perturbation_alphas,
                    step_start = step_start,
                    step_stop = step_stop
                )
            # del piece_perturbations_alpha
            del piece_perturbation_alphas
        del piece_perturbations

        elapsed_time = time.time() - start_time
        remaining_time = elapsed_time / (piece_index + 1) * (len(step_starts) - (piece_index + 1))
        logger.info(f"Evaluated {piece_index + 1} of {len(step_starts)} fibre pieces in {round(elapsed_time / 60, 1)} minutes ({round(elapsed_time / 3600, 1)} hours), an estimated {round(remaining_time / 60, 1)} minutes ({round(remaining_time / 3600, 1)} hours) remain")

    if 'seismograms' in arguments:
        seismograms_dataset.close()

    if 'GPU' in arguments:
        for propagated_signal in propagated_signals:
            propagated_signal.to_device(Device.CPU)
        
    return propagated_signals

def save_results(propagated_signals, configuration):
    arguments, _, logger = configuration

    logger.info(f"Saving results")
    for propagated_signal, alpha_friction, alpha_pressure in zip(propagated_signals, arguments.alpha_friction, arguments.alpha_pressure):
        with nc.Dataset(os.path.join(arguments.out, f'propagated_signal_alpha-friction={alpha_friction}_alpha-pressure={alpha_pressure}.nc'), 'w') as propagated_signal_dataset:
            propagated_signal.save(propagated_signal_dataset, compression = arguments.compression, compression_level = arguments.compression_level)

if __name__ == '__main__':
    configuration      = read_and_process_input_arguments()
    model              = create_simulator(configuration)
    seismograms        = obtain_local_seismograms(model, configuration)
    perturbations      = obtain_fibre_strains(seismograms, model, configuration)

    seismograms[1:] = [None, None]
    model[1] = None
    propagated_signals = propagate_signal(perturbations, seismograms, model, configuration)

    del model
    del seismograms
    del perturbations
    save_results(propagated_signals, configuration)