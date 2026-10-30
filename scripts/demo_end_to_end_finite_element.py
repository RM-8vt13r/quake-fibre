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

from quakefibre import FibreCNLSE, Earthquake, Transceiver, Device, Perturbation, Signal, Dimension, get_dataset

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
    group_configuration.add_argument("--alpha-friction", help = "Extra parameter with which to scale the fibre strain from cable-floor friction. Must have equally many values as alpha-pressure.", type = float, nargs = '+', required = False)
    group_configuration.add_argument("--alpha-pressure", help = "Extra parameter with which to scale the fibre strain from hydrostatic pressure. Must have equally many values as alpha-friction.", type = float, nargs = '+', required = False)
    
    group_results = parser.add_argument_group("Saving results")
    group_results.add_argument("--out", help = "Directory path from the current working directory where to save all results.", type = str, required = True)
    group_results.add_argument("--make-out", help = "If --out doesn't exist, and the --make-out flag is passed, create a new directory at --out.", action = argparse.BooleanOptionalAction, default = False, required = False)
    
    group_seismograms = parser.add_argument_group("Saving and loading raw and processed synthetic seismograms")
    group_seismograms.add_argument("--seismograms", help = "File path from the current working directory where to save/load earthquake seismograms obtained from Syngine (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk. If defined, --strains-friction and --strains-pressure must be defined if their respective alpha is nonzero.", type = str, required = False)
    group_seismograms.add_argument("--make-seismograms", help = "If the directory to --seismograms doesn't exist, and the --make-seismograms flag is passed, create a new directory to --seismograms if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--overwrite-seismograms", help = "If --seismograms exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--strains-friction", help = "File path from the current working directory where to save/load friction-induced fibre strains (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk. If defined and --alpha-friction is nonzero, --seismograms must be defined as well.", type = str, required = False)
    group_seismograms.add_argument("--make-strains-friction", help = "If the directory to --strains-friction doesn't exist, and the --make-strains-friction flag is passed, create a new directory to --strains-friction if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--overwrite-strains-friction", help = "If --strains-friction exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--strains-pressure", help = "File path from the current working directory where to save/load pressure-induced fibre strains (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk. If defined and --alpha-pressure is nonzero, --seismograms must be defined as well.", type = str, required = False)
    group_seismograms.add_argument("--make-strains-pressure", help = "If the directory to --strains-pressure doesn't exist, and the --make-strains-pressure flag is passed, create a new directory to --strains-pressure if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--overwrite-strains-pressure", help = "If --strains-pressure exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--timeout-initial", help = "First timeout to use, in seconds, during exponential backoff when seismogram request fails", type = float, default = 1., required = False)
    group_seismograms.add_argument("--timeout-maximum", help = "Maximum timeout to use, in seconds, during exponential backoff when seismogram request fails", type = float, default = 600., required = False)
    
    group_fibre = parser.add_argument_group("Saving and loading the optical fibre")
    group_fibre.add_argument("--fibre", help = "File path from the current working directory where to save/load fibre realisations (ending with .nc extension). If not defined, don't save or load fibre realisations from disk.", type = str, required = False)
    group_fibre.add_argument("--make-fibre", help = "If the directory to --fibre doesn't exist, and the --make-fibre flag is passed, create a new directory to --fibre if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_fibre.add_argument("--overwrite-fibre", help = "If --fibre exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    
    group_computation = parser.add_argument_group("Computation, saving and logging")
    group_computation.add_argument("--GPU", help = "Index of the CUDA-enabled GPU to use. Leave out to run on CPU. Requires the CUDA version of quakefibre to be installed (see README.md).", type = int, choices = [] if 'cupy' not in sys.modules else list(range(cp.cuda.runtime.getDeviceCount())), required = False)
    group_computation.add_argument("--compression", help = "Compression algorithm to use when saving results, the fibre, and/or perturbations; see https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables.", type = str, default = 'zlib', required = False)
    group_computation.add_argument("--compression-level", help = "The level of compression from 0 (no compression, fast read/write, large file) to 9 (maximum compression, slow read/write, small file).", type = int, choices = list(range(10)), default = 4, required = False)
    group_computation.add_argument("--logging-level", help = "At which level to print logging messages.", type = str, choices = ["NOTSET", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default = "NOTSET", required = False)
    group_computation.add_argument("--logging-file", help = "File to save logging messages to.", type = str, default = None, required = False)
    
    arguments = parser.parse_args()

    logging_parameters = {
            'level': getattr(logging, arguments.logging_level),
            'format': '%(asctime)s %(levelname)s %(message)s'
        }
    if arguments.logging_file is not None:
        assert not os.path.exists(arguments.logging_file), f"--logging-file points to an existing file; remove it or specify a different file"
        logging_parameters = logging_parameters | {'handlers' : [logging.FileHandler(arguments.logging_file)]}

    logging.basicConfig(**logging_parameters)
    logger = logging.getLogger()

    logger.info("Reading arguments")
    # Verify validity of passed flags
    for config in arguments.configs:
        assert config.endswith('.ini'), f"Config path must end with .ini, but was \"{config}\""
        assert os.path.isfile(config), f"Config \"{config}\" doesn't exist or is not a file"

    if 'GPU' in arguments:
        try:
            assert 'cupy' in sys.modules
            cp.cuda.Device(arguments.GPU).use()
            a = cp.array([1, 2, 3])
            a + a
            del a
        except:
            raise AssertionError("--GPU was specified, but cupy is not operational. Make sure you have a CUDA-enabled GPU, and installed the [cuda..x] or [cuda..x-local] version of quakefibre (see README.md)")

    if not os.path.exists(arguments.out) and arguments.make_out:
        logger.info(f"Output path \"{arguments.out}\" doesn't exist, creating new directory")
        os.makedirs(arguments.out)

    assert os.path.isdir(arguments.out), f"Output path \"{arguments.out}\" doesn't exist or is not a directory"

    if 'alpha_friction' in arguments and not np.any(arguments.alpha_friction):
        logger.info("--alpha-friction contained only zeroes; disabling friction strain simulation")
        del arguments.alpha_friction
    if 'alpha_pressure' in arguments and not np.any(arguments.alpha_pressure):
        logger.info("--alpha-pressure contained only zeroes; disabling pressure strain simulation")
        del arguments.alpha_pressure
    assert 'alpha_friction' in arguments or 'alpha_pressure' in arguments, f"Either --alpha-friction or --alpha-pressure (or both) must be defined and nonzero"
    if 'alpha_friction' in arguments and 'alpha_pressure' in arguments:
        assert len(arguments.alpha_friction) == len(arguments.alpha_pressure), f"--alpha-friction and --alpha-pressure must have the same length, but had lengths {len(arguments.alpha_friction)} and {len(arguments.alpha_pressure)}"

    if 'alpha_friction' not in arguments and 'strains_friction' in arguments:
        logger.info("--alpha-friction not defined; ignoring --strains-friction")
        del arguments.strains_friction
    if 'alpha_pressure' not in arguments and 'strains_pressure' in arguments:
        logger.info("--alpha-pressure not defined; ignoring --strains-pressure")
        del arguments.strains_pressure

    if 'strains_friction' in arguments or 'strains_pressure' in arguments:
        assert 'seismograms' in arguments, f"If --strains-friction and/or --strains-pressure are defined, --seismograms must be defined"
    if 'seismograms' in arguments:
        assert 'strains_friction' in arguments or 'strains_pressure' in arguments, f"If --seismograms is defined, --strains-friction and/or --strains-pressure must be defined"

    for flag in 'fibre', 'seismograms', 'strains_friction', 'strains_pressure':
        if flag in arguments:
            flag_directory, _ = os.path.split(getattr(arguments, flag))
            
            if len(flag_directory) == 0:
                flag_directory = '.'
            
            if not os.path.exists(flag_directory) and getattr(arguments, f'make_{flag}'):
                logger.info(f"{flag.capitalize()} directory \"{flag_directory}\" doesn't exist, creating new directory")
                os.makedirs(flag_directory)

            if os.path.exists(getattr(arguments, flag)) and getattr(arguments, f'overwrite_{flag}'):
                logger.info(f"Deleting existing {flag.replace('_', '-')} file, as overwrite-{flag.replace('_', '-')} was passed")
                os.remove(getattr(arguments, flag))

            assert os.path.isdir(flag_directory), f"{flag.capitalize()} directory \"{flag_directory}\" doesn't exist or is not a directory"

        else:
            if getattr(arguments, f'make_{flag}'):
                logger.warning(f"Flag --make-{flag.replace('_', '-')} was passed, but doesn't do anything as --{flag.replace('_', '-')} wasn't passed")
            if getattr(arguments, f'overwrite_{flag}'):
                logger.warning(f"Flag --overwrite-{flag.replace('_', '-')} was passed, but doesn't do anything as --{flag.replace('_', '-')} wasn't passed")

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
    
    earthquake = Earthquake(parameters, strain_friction = 'alpha_friction' in arguments, strain_pressure = 'alpha_pressure' in arguments)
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

    logger.info("Requesting seismograms")
    if 'seismograms' in arguments:
        earthquake.save_request_local_seismograms(
                dataset            = arguments.seismograms,
                path               = earthquake_path,
                duration           = parameters.getfloat('EARTHQUAKE', 'duration'),
                batch_size         = parameters.getint('EARTHQUAKE', 'request_batch_size'),
                worker_count       = parameters.getint('EARTHQUAKE', 'worker_count'),
                request_delay      = parameters.getfloat('EARTHQUAKE', 'request_delay'),
                timeout_initial    = arguments.timeout_initial,
                timeout_maximum    = arguments.timeout_maximum,
                spatial_batch_size = parameters.getint('EARTHQUAKE', 'spatial_batch_size', fallback = None),
                compression        = arguments.compression,
                compression_level  = arguments.compression_level
            )
        return arguments.seismograms

    return earthquake.request_local_seismograms(
            path            = earthquake_path,
            duration        = parameters.getfloat('EARTHQUAKE', 'duration'),
            batch_size      = parameters.getint('EARTHQUAKE', 'request_batch_size'),
            worker_count    = parameters.getint('EARTHQUAKE', 'worker_count'),
            request_delay   = parameters.getfloat('EARTHQUAKE', 'request_delay'),
            timeout_initial = arguments.timeout_initial,
            timeout_maximum = arguments.timeout_maximum
        )

def obtain_fibre_strains(local_seismograms, model, configuration):
    arguments, parameters, logger = configuration
    _, earthquake, earthquake_path, _ = model

    logger.info("Calculating strains")
    if 'strains_friction' in arguments or 'strains_pressure' in arguments:
        strains_friction = arguments.strains_friction if 'strains_friction' in arguments else None
        strains_pressure = arguments.strains_pressure if 'strains_pressure' in arguments else None
        earthquake.save_strains_from_local_seismograms(
                dataset_local_seismograms = local_seismograms,
                dataset_strains_friction  = strains_friction,
                dataset_strains_pressure  = strains_pressure,
                path                      = earthquake_path,
                timeout_initial           = arguments.timeout_initial,
                timeout_maximum           = arguments.timeout_maximum,
                spatial_batch_size        = parameters.getint('EARTHQUAKE', 'spatial_batch_size', fallback = None),
                temporal_batch_size       = parameters.getint('EARTHQUAKE', 'temporal_batch_size', fallback = None),
                compression               = arguments.compression,
                compression_level         = arguments.compression_level
            )
        return [strains for strains in (strains_friction, strains_pressure) if strains is not None]

    return earthquake.strains_from_local_seismograms(
            path = path,
            local_seismograms = local_seismograms
        )

def propagate_signal(strains, model, configuration):
    fibre, _, earthquake_path, transmitted_signal = model
    arguments, parameters, logger = configuration
    alphas       = [getattr(arguments, f'alpha_{name}') for name in ('friction', 'pressure') if f'alpha_{name}' in arguments]
    strain_names = [f'strains_{name}' for name in ('friction', 'pressure') if f'alpha_{name}' in arguments]
    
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

    # If strains are not saved on disk, transform them to a perturbation along the whole fibre already
    if 'seismograms' not in arguments:
        perturbations = Perturbation.from_strains_twists(strains)

    earthquake_step_start = 0
    earthquake_step_stop  = earthquake_path.edge_count
    start_time = time.time()
    for piece_index, step_start in enumerate(step_starts):
        logger.info(f"Evaluating fibre piece {piece_index + 1} of {len(step_starts)}")

        step_stop = min(step_start + steps_per_piece, fibre.step_path.edge_count)
        piece_step_path = fibre.step_path[step_start:step_stop]

        # Interpolate the perturbation from the sparse earthquake path to the dense fibre path
        if 'seismograms' in arguments:
            earthquake_step_start_candidates = np.argwhere(earthquake_path.centre_positions  <= fibre.step_path.centre_positions[step_start])
            earthquake_step_start = earthquake_step_start_candidates[-1, 0] if len(earthquake_step_start_candidates) > 0 else 0
            earthquake_step_end_candidates   = np.argwhere(earthquake_path.centre_positions >= fibre.step_path.centre_positions[step_stop - 1])
            earthquake_step_end   = earthquake_step_end_candidates[0, 0]    if len(earthquake_step_end_candidates)   > 0 else earthquake_path.edge_count - 1
            earthquake_step_stop  = earthquake_step_end + 1
            loaded_strains = []
            for dataset_path, strain_name in zip(strains, strain_names):
                _, dataset = get_dataset(dataset_path, 'r', arguments.timeout_initial, arguments.timeout_maximum)
                if dataset.groups[strain_name].variables['samples_real'].shape[dataset.groups[strain_name].getncattr('sample_axis')] >= earthquake_step_stop:
                    loaded_strains.append(Signal.load(dataset.groups[strain_name], {Dimension.DIMENSION.name + str(1): earthquake_step_start}, {Dimension.DIMENSION.name + str(1): earthquake_step_stop}))
                dataset.close()

            perturbations = Perturbation.from_strains_twists(loaded_strains)

        logger.info("Interpolating perturbations")
        piece_perturbations = []
        for perturbation in perturbations:
            piece_perturbations.append(perturbation.interpolated(
                    original_positions = earthquake_path.centre_positions[earthquake_step_start:earthquake_step_stop],
                    new_positions = fibre.step_path.centre_positions[step_start] + piece_step_path.centre_positions
                ))

        # Propagate signal through fibre for all values of alpha
        for alpha_index in range(len(alphas[0])):
            logger.info(f"Propagating for alpha value {alpha_index + 1} of {len(alphas[0])} ({', '.join([str(alphas[index][alpha_index]) + ' ' + strain_names[index].split('_')[1] for index in range(len(alphas))])})")
            piece_perturbations_alphas = [
                    Perturbation(
                        start_time = piece_perturbations[0].start_time,
                        strains = alphas[index][alpha_index] * piece_perturbations[index].strains,
                        twists = None,
                        sample_rate = piece_perturbations[0].sample_rate,
                        domain = piece_perturbations[0].domain
                    )
                    for index in range(len(alphas))
                ]

            propagated_signals[alpha_index] = fibre(
                    signal = propagated_signals[alpha_index],
                    transmission_start_times = transmission_start_times,
                    perturbations = piece_perturbations_alphas,
                    step_start = step_start,
                    step_stop = step_stop
                )
            del piece_perturbations_alphas
        del piece_perturbations

        elapsed_time = time.time() - start_time
        remaining_time = elapsed_time / (piece_index + 1) * (len(step_starts) - (piece_index + 1))
        logger.info(f"Evaluated {piece_index + 1} of {len(step_starts)} fibre pieces in {round(elapsed_time / 60, 1)} minutes ({round(elapsed_time / 3600, 1)} hours), an estimated {round(remaining_time / 60, 1)} minutes ({round(remaining_time / 3600, 1)} hours) remain")

    if 'GPU' in arguments:
        for propagated_signal in propagated_signals:
            propagated_signal.to_device(Device.CPU)
        
    return propagated_signals

def save_results(propagated_signals, configuration):
    arguments, _, logger = configuration
    alphas       = [getattr(arguments, f'alpha_{name}') for name in ('friction', 'pressure') if f'alpha_{name}' in arguments]
    strain_names = [name for name in ('friction', 'pressure') if f'alpha_{name}' in arguments]

    logger.info(f"Saving results")
    for alpha_index in range(len(alphas[0])):
        propagated_signal = propagated_signals[alpha_index]
        with nc.Dataset(os.path.join(arguments.out, f'propagated_signal_' + '_'.join([strain_name + '=' + str(alpha[alpha_index]) for strain_name, alpha in zip(strain_names, alphas)]) + '.nc'), 'w') as propagated_signal_dataset:
            propagated_signal.save(propagated_signal_dataset, compression = arguments.compression, compression_level = arguments.compression_level)

if __name__ == '__main__':
    configuration      = read_and_process_input_arguments()
    model              = create_simulator(configuration)
    local_seismograms  = obtain_local_seismograms(model, configuration)
    strains            = obtain_fibre_strains(local_seismograms, model, configuration)

    del local_seismograms
    model[1] = None
    propagated_signals = propagate_signal(strains, model, configuration)

    del model
    del strains
    save_results(propagated_signals, configuration)