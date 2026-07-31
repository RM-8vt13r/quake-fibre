"""
A class describing a physical event which imposes a perturbation on an optical fibre (see perturbation.py and fibre_marcuse.py)
"""
from abc import ABC, abstractmethod
import logging

import numpy as np

from .perturbation import Perturbation
from .path import Path
from .signal import Signal

logger = logging.getLogger()

class PerturbationEvent(ABC):
    def __init__(self):
        super().__init__()

    def __call__(self, path: Path, *args, **kwargs):
        return self.request_perturbations(path, *args, **kwargs)

    def request_fibre_strains(self, path: Path, *args, **kwargs) -> tuple:
        """
        Request the material strain on each path section.

        Inputs:
        - path [Path]: Fibre path with C edges
        
        Outputs:
        - [tuple] tuple containing multiple Signals of shape [C, T, 1], representing fibre strains from one or more sources.
        """
        return None

    def request_fibre_twists(self, path: Path, *args, **kwargs) -> tuple:
        """
        Request the material twists on each path section.

        Inputs:
        - path [Path]: Fibre path with C edges
        
        Outputs:
        - [tuple] multiple or one Signal(s) of shape [C, T, 1], representing fibre twists from one or more sources.
        """
        return None

    def request_perturbations(self, path: Path, *args, **kwargs) -> tuple:
        """
        Obtain the perturbations over time along a given path.

        Inputs:
        - path [Path]: the path along which to obtain perturbations.
        - args: any positional arguments to a subclassing event's implementation of this function
        - kwargs: any keyword-indexed arguments to a subclassing event's implementation of this function

        Outputs:
        - [tuple] the Perturbations along the path over time, resulting from this event. Shape [K, T], where K is the number of path segments and T the number of time samples.
        """
        strains = self.request_fibre_strains(path, *args, **kwargs)
        twists  = self.request_fibre_twists(path, *args, **kwargs)

        assert strains is None or twists is None or (len(strains) == len(twists) and np.all([(strain.shape == twist.shape) & (strain.sample_rate == twist.sample_rate) for strain, twist in enumerate(strains, twists)])), f"Strains and twists must have the same shape and sample rate"
        if strains is None: strains = [None] * len(twists)
        if twists is None:  twists = [None] * len(strains)

        perturbations = [Perturbation(
                strains     = strain.samples_time[:, :, 0] if strain is not None else None,
                twists      = twist.samples_time[:, :, 0] if twist is not None else None,
                sample_rate = strain.sample_rate,
                domain      = strain.domain
            ) for strain, twist in enumerate(strains, twists)]

        logger.debug("Returning perturbations")
        return perturbations