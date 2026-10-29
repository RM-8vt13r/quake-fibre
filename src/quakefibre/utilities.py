"""
Utilities for use in optical fibre modelling.
"""
import time
import logging

import numpy as np
try:
    import cupy as cp
except:
    pass

from .constants import PAULI_3, Gain
try:
    from .constants import PAULI_3_CUDA
except:
    pass

logger = logging.getLogger()

def rotation_matrix(angle: (float, np.ndarray)) -> np.ndarray:
    """
    Create a rotation matrix or matrices from a (set of) angle(s)

    Inputs:
    - angle [float, np.narray]: the angles to transform into a matrix, shape [...] in case of a np.ndarray.

    Outputs:
    - np.ndarray: dtype float, matrix or matrices, shape [..., 2, 2] if angle is a np.ndarray, and [2, 2] if it's a float
    """
    xp = np if isinstance(angle, (np.ndarray, int, np.integer, float, np.floating)) else cp

    angle = xp.array(angle)
    assert np.issubdtype(angle.dtype, np.integer) or np.issubdtype(angle.dtype, np.floating), f"Angle must have type float, but had type {angle.dtype}"
    angle = angle.astype(float)[..., None, None]

    return (xp.cos(angle) * xp.eye(2) - 1j * xp.sin(angle) * (PAULI_3 if xp == np else PAULI_3_CUDA)).real

def phase_matrix(phase: (float, np.ndarray)) -> np.ndarray:
    """
    Create a diagonal differential phase matrix or matrices from a (set of) phase(s)

    Inputs;
    - phase: [float, np.ndarray]: the phases to transform into a matrix, shape [...] in case of a np.ndarray

    Outputs:
    - np.ndarray: dtype float, matrix or matrices, shape [..., 2, 2] if phase is a np.ndarray, and [2, 2] if it's a float
    """
    xp = np if isinstance(phase, (np.ndarray, int, np.integer, float, np.floating)) else cp

    phase = xp.array(phase)
    assert np.issubdtype(phase.dtype, np.integer) or np.issubdtype(phase.dtype, np.floating), f"Phase must have type float, but had type {phase.dtype}"
    phase = phase.astype(float)[..., None, None]

    phasor = xp.exp(-0.5j * phase)
    matrix = xp.zeros(shape = (*phasor.shape, 2, 2), dtype = complex)
    matrix[..., 0, 0] = phasor
    matrix[..., 1, 1] = phasor.conjugate()
    return matrix

def dB2linear(value_dB: (float, np.ndarray), gain: Gain = Gain.AMPLITUDE):
    """
    Calculate a linear gain from a dB gain.

    Inputs:
    - value_dB [float]: the value to convert from dB to linear gain
    - gain [Gain]: the type of gain; amplitude gain or power gain

    Outputs:
    - [float]: the linear gain
    """
    return 10 ** (value_dB / (20 if gain == Gain.AMPLITUDE else 10))

def linear2dB(value: (float, np.ndarray), gain: Gain = Gain.AMPLITUDE):
    """
    Calculate a gain in dB from a linear gain.

    Inputs:
    - value [float]: the value to convert from linear gain to dB
    - gain [Gain]: the type of gain; amplitude gain or power gain

    Outputs:
    - [float]: the gain in dB
    """
    xp = np if isinstance(value, (np.ndarray, int, np.integer, float, np.floating)) else cp
    return (20 if gain == Gain.AMPLITUDE else 10) * xp.log10(value)

def rad2deg(angle: (float, np.ndarray)):
    """
    Convert from radians to degrees.

    Inputs:
    - angle [float, np.ndarray]: angle(s) in degrees

    Outputs:
    - [float, np.ndarray]: angle(s) in radians
    """
    return angle * 0.017453293 # 2pi / 360 = 0.017453293

def deg2rad(angle: (float, np.ndarray)):
    """
    Convert from degrees to radians.

    Inputs:
    - angle [float, np.ndarray]: angle(s) in radians

    Outputs:
    - [float, np.ndarray]: angle(s) in degrees
    """
    return angle * 57.295779513 # 360 / 2pi = 57.295779513

def mod2domain(value: (float, np.ndarray), minimum: float, maximum: float, divisor: (float, np.ndarray) = None):
    """
    Add or subtract a divisor to/from value until it falls in the range between minimum and maximum.

    Inputs:
    - value [float]: The value to add to or subtract from
    - minimum [float]: Start of the range to end up in
    - maximum [float]: End of the range to end up in
    - divisor [float]: How much to add or subtract per step. Leave None to default to maximum - minimum

    Outputs:
    - [float] value with divisor added or subtracted until it feel in the minimum/maximum range
    """
    assert minimum < maximum, f"minimum must be < maximum, but they were {minimum} and {maximum}"
    if divisor is None:
        divisor = maximum - minimum
    return (value - minimum) % divisor + minimum

def exponential_backoff(function, parameters: (tuple, dict), timeout_initial: float, timeout_maximum: float, allowed_exceptions: tuple = (Exception,), timeout_message: str = None):
    """
    Try to execute a function. If it raises an exception, wait some time and try again. Each time this happens, double the waiting time until some maximum.

    Inputs:
    - function: the function handle to execute
    - parameters [tuple]: parameters to pass to the function
    - timeout_initial [float]: time in seconds to wait initially if the function fails, before trying again
    - timeout_maximum [float]: maximum waiting time in seconds that can be reached by doubling the waiting time repeatedly
    - allowed_exceptions [tuple]: If function raises an Exception type from this tuple, double the timeout and try again. If it raises another Exception type, don't try again but raise this error
    - timeout_message [str]: Message to print when waiting before trying again. Should have an field ("{}") to be filled with the waiting time. For example: "Function failed, waiting {} seconds before trying again"

    Outputs:
    - The result of function(parameters)
    """
    assert isinstance(parameters, (list, tuple, dict)), f"parameters must be list, tuple or dict, but was {type(parameters)}"
    
    timeout = timeout_initial
    while True:
        try:
            if isinstance(parameters, (list, tuple)):
                return function(*parameters)
            else:
                return function(**parameters)
        except allowed_exceptions as e:
            if timeout_initial is None or timeout_maximum is None:
                raise e
            if timeout_message is not None:
                logger.warning(timeout_message.format(timeout))
            time.sleep(timeout)
            timeout = min(2 * timeout, timeout_maximum)