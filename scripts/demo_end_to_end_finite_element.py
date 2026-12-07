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

from quakefibre import FibreCNLSE, FibreCoarseStep, Earthquake, Transceiver, Device, Perturbation, Signal, Dimension, get_dataset, PropagationModel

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
    group_configuration.add_argument("--friction-multiplier", help = "Extra parameter with which to scale the fibre strain from cable-floor friction. Must have equally many values as pressure-multiplier.", type = float, nargs = '+', required = False)
    group_configuration.add_argument("--pressure-multiplier", help = "Extra parameter with which to scale the fibre strain from hydrostatic pressure. Must have equally many values as friction-multiplier.", type = float, nargs = '+', required = False)
    
    group_results = parser.add_argument_group("Saving results")
    group_results.add_argument("--out", help = "Directory path from the current working directory where to save all results.", type = str, required = True)
    group_results.add_argument("--make-out", help = "If --out doesn't exist, and the --make-out flag is passed, create a new directory at --out.", action = argparse.BooleanOptionalAction, default = False, required = False)
    group_results.add_argument("--overwrite-out", help = "If --out exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_results.add_argument("--save-intermediate", help = "If --save-intermediate is passed, intermediate propagation results are saved to --out. If the simulation is interrupted and restarted, it will continue from the last saved intermediate result", action = argparse.BooleanOptionalAction, default = False, required = False)
    
    group_seismograms = parser.add_argument_group("Saving and loading raw and processed synthetic seismograms")
    group_seismograms.add_argument("--seismograms", help = "File path from the current working directory where to save/load earthquake seismograms obtained from Syngine (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk. If defined, --strains-friction and --strains-pressure must be defined if their respective multiplier is nonzero.", type = str, required = False)
    group_seismograms.add_argument("--make-seismograms", help = "If the directory to --seismograms doesn't exist, and the --make-seismograms flag is passed, create a new directory to --seismograms if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--overwrite-seismograms", help = "If --seismograms exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--strains-friction", help = "File path from the current working directory where to save/load friction-induced fibre strains (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk. If defined and --friction-multiplier is nonzero, --seismograms must be defined as well.", type = str, required = False)
    group_seismograms.add_argument("--make-strains-friction", help = "If the directory to --strains-friction doesn't exist, and the --make-strains-friction flag is passed, create a new directory to --strains-friction if necessary.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--overwrite-strains-friction", help = "If --strains-friction exists, delete it and rebuild it from scratch.", type = bool, action = argparse.BooleanOptionalAction, default = False, required = False)
    group_seismograms.add_argument("--strains-pressure", help = "File path from the current working directory where to save/load pressure-induced fibre strains (ending with .nc extension). If not defined, don't save or load earthquake seismograms from disk. If defined and --pressure-multiplier is nonzero, --seismograms must be defined as well.", type = str, required = False)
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
    group_computation.add_argument("--compression", help = "Compression algorithm to use when saving results, the fibre, and/or strains; see https://unidata.github.io/netcdf4-python/#efficient-compression-of-netcdf-variables.", type = str, default = 'zlib', required = False)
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

    assert 'friction_multiplier' in arguments or 'pressure_multiplier' in arguments, f"Either --friction-multiplier or --pressure-multiplier (or both) must be defined"
    if 'friction_multiplier' in arguments and 'pressure_multiplier' in arguments:
        assert len(arguments.friction_multiplier) == len(arguments.pressure_multiplier), f"--friction-multiplier and --pressure-multiplier must have the same length, but had lengths {len(arguments.friction_multiplier)} and {len(arguments.pressure_multiplier)}"
    elif 'friction_multiplier' in arguments:
        arguments.pressure_multiplier = [0] * len(arguments.friction_multiplier)
    else:
        arguments.friction_multiplier = [0] * len(arguments.pressure_multiplier)

    arguments.friction_multiplier = np.array(arguments.friction_multiplier, dtype = float)
    arguments.pressure_multiplier = np.array(arguments.pressure_multiplier, dtype = float)

    if not np.any(arguments.friction_multiplier) and 'strains_friction' in arguments:
        logger.info("--friction-multiplier is 0; ignoring --strains-friction")
        del arguments.strains_friction
    if not np.any(arguments.pressure_multiplier) and 'strains_pressure' in arguments:
        logger.info("--pressure-multiplier is 0; ignoring --strains-pressure")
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
                logger.info(f"Deleting existing {flag.replace('_', '-')} file, as --overwrite-{flag.replace('_', '-')} was passed")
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
    
    propagation_model = PropagationModel[parameters.get('FIBRE', 'propagation_model')]
    write_fibre = 'fibre' in arguments and (arguments.overwrite_fibre or not os.path.isfile(arguments.fibre))
    if 'fibre' in arguments and not write_fibre:
        with nc.Dataset(arguments.fibre, 'r') as fibre_dataset:
            match propagation_model:
                case PropagationModel.FINE:   fibre = FibreCNLSE.load(fibre_dataset)
                case PropagationModel.COARSE: fibre = FibreCoarseStep.load(fibre_dataset)
    else:
        match propagation_model:
            case PropagationModel.FINE:   fibre = FibreCNLSE(parameters, arguments.timeout_initial, arguments.timeout_maximum)
            case PropagationModel.COARSE: fibre = FibreCoarseStep(parameters, arguments.timeout_initial, arguments.timeout_maximum)
        if write_fibre:
            logger.info("Saving fibre")
            with nc.Dataset(arguments.fibre, 'w') as fibre_dataset:
                fibre.save(fibre_dataset, compression = arguments.compression, compression_level = arguments.compression_level)
    
    earthquake = Earthquake(parameters, strain_friction = np.any(arguments.friction_multiplier), strain_pressure = np.any(arguments.pressure_multiplier))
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
        return [strains_friction, strains_pressure]

    return earthquake.strains_from_local_seismograms(
            path = path,
            local_seismograms = local_seismograms
        )

def propagate_signal(strains, model, configuration):
    fibre, _, _, transmitted_signal = model
    arguments, parameters, logger = configuration
    # multipliers  = [getattr(arguments, f'{name}_multiplier') for name in ('friction', 'pressure') if f'{name}_multiplier' in arguments]
    # strain_names = [f'strains_{name}' for name in ('friction', 'pressure') if f'{name}_multiplier' in arguments]
    
    # At what times to start transmitting the signal, to 'catch' the earthquake at different moments
    transmission_start_times = np.arange(parameters.getfloat('SIGNAL', 'transmission_start'), parameters.getfloat('SIGNAL', 'transmission_stop'), parameters.getfloat('SIGNAL', 'transmission_step')) # Zhan et al. measured 20 samples / second; transmit a short signal every 1 / 20 seconds
            
    if 'strains_friction' in arguments or 'strains_pressure' in arguments:
        logger.info(f"Initialising signal propagation")
        dataset_paths = []
        for friction_multiplier, pressure_multiplier in zip(arguments.friction_multiplier, arguments.pressure_multiplier):
            dataset_path = os.path.join(arguments.out, f'propagated_signal_friction={friction_multiplier}_pressure={pressure_multiplier}.nc')
            if os.path.isfile(dataset_path) and arguments.overwrite_out:
                logger.info(f"--overwrite-out specified; deleting existing file at \"{dataset_path}\"")
                os.remove(dataset_path)
            
            if not os.path.isfile(dataset_path) or arguments.overwrite_out:
                dataset_path, dataset = get_dataset(dataset_path, 'a', arguments.timeout_initial, arguments.timeout_maximum)
                transmitted_signal.save(dataset, allow_attribute_overwrite = True, compression = arguments.compression, compression_level = arguments.compression_level)
                dataset.close()
            
            dataset_paths.append(dataset_path)

        fibre.propagate_and_save(
                dataset_paths,
                transmission_start_times,
                [strain for strain in strains if strain is not None],
                [strain_name for strain_name, strain in zip(('strains_friction', 'strains_pressure'), strains) if strain is not None],
                list(zip(*[multipliers.tolist() for multipliers, strain in zip((arguments.friction_multiplier, arguments.pressure_multiplier), strains) if strain is not None])),
                device = Device.CUDA if 'GPU' in arguments else Device.CPU,
                timeout_initial   = arguments.timeout_initial,
                timeout_maximum   = arguments.timeout_maximum,
                step_batch_size   = parameters.getint('FIBRE', 'steps_per_piece'),
                save_intermediate = arguments.save_intermediate,
                compression       = arguments.compression,
                compression_level = arguments.compression_level
            )

        return

    for multiplier_index, (friction_multiplier, pressure_multiplier) in enumerate(zip(friction_multipliers, pressure_multipliers)):
        logger.info(f"Propagating signal for multiplier values {multiplier_index + 1} of {len(multipliers[0])} (friction = {friction_multiplier}, pressure = {pressure_multiplier})")

        propagated_signal = transmitted_signal.copy()
        if 'GPU' in arguments:
            propagated_signal.to_device(Device.CUDA)

        perturbations_multiplied = []
        for strain_multiplier, perturbation in zip((friction_multiplier, pressure_multiplier), strains):
            if perturbation is None or strain_multiplier == 0: continue
            perturbations_multiplied.append(perturbation.interpolated(fibre.step_path))
            perturbations_multiplied[-1].strains = perturbations_multiplied[-1].strains * strain_multiplier

        propagated_signal = fibre.propagate(
                propagated_signal,
                transmission_start_times,
                perturbations_multiplied,
            )

        logger.info("Saving propagated signal")
        propagated_signal.to_device(Device.CPU)
        dataset_path, dataset = get_dataset(os.path.join(arguments.out, f'propagated_signal_friction={friction_multiplier}_pressure={pressure_multiplier}.nc'), 'a', arguments.timeout_initial, arguments.timeout_maximum)
        propagated_signal.save(dataset, allow_attribute_overwrite = True, compression = compression, compression_level = compression_level)
        if dataset_path:
            dataset.close()

if __name__ == '__main__':
    configuration      = read_and_process_input_arguments()
    model              = create_simulator(configuration)
    local_seismograms  = obtain_local_seismograms(model, configuration)
    strains            = obtain_fibre_strains(local_seismograms, model, configuration)

    del local_seismograms
    model[1] = None
    model[2] = None
    propagate_signal(strains, model, configuration)