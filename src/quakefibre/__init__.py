"""
Initialise the tremor-waveplate-toolbox module by specifying its properties and importing all its functionality.
"""
def _setup_cuda_local_path():
    import os
    import ctypes

    try:
        import nvidia
        nvidia_local_path = nvidia.__path__[0]
    
        # Link local CUDA libraries
        targets = {'libcudart.so.': False, 'libnvrtc.so.': False, 'libcublas.so': False, 'libcufft.so': False, 'libcusolver.so.': False, 'libcusparse.so.': False, 'libcurand.so.': False}
        for dirpath, _, filenames in os.walk(nvidia_local_path):
            for filename in filenames:
                for target in targets:
                    if target in filename:
                        dll_path = os.path.join(dirpath, filename)
                        ctypes.CDLL(dll_path)
                        targets[target] = True
                        break

    except:
        pass

_setup_cuda_local_path()
del _setup_cuda_local_path

from .constants import Domain, Device, Dimension, Gain, PropagationModel, PAULI_1, PAULI_2, PAULI_3, PAULI_VECTOR
try:
    from .constants import PAULI_1_CUDA, PAULI_2_CUDA, PAULI_3_CUDA, PAULI_VECTOR_CUDA
except:
    pass
from .constellation import Constellation, BPSK, QPSK, PSK8, QAM4, QAM16, QAM64
from .dataset import create_attributes, create_dimensions, create_groups, create_variables, write_variable, read_variable, get_dataset
from .drift import Drift
from .earthquake import Earthquake
from .earthquake_friction_strainer import EarthquakeFrictionStrainer
from .earthquake_parameters import EarthquakeParameters
from .earthquake_pressure_strainer import EarthquakePressureStrainer
from .earthquake_synthesiser import EarthquakeSynthesiser
from .fibre_coarse_step import FibreCoarseStep
from .fibre_cnlse import FibreCNLSE
from .fibre import Fibre
from .filter import Filter
from .path import Path
from .perturbation_event import PerturbationEvent
from .perturbation import Perturbation
from .pulse import Pulse, Sinc, SINC, RootRaisedCosine, RRCOS, Square, SQUARE
from .scramblers import Scramblers
from .signal import Signal
from .transceiver import Transceiver
from .utilities import rotation_matrix, phase_matrix, dB2linear, linear2dB, deg2rad, rad2deg, exponential_backoff