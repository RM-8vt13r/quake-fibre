# quakefibre

## Description
A toolbox to simulate submarine optical fibre propagation using the earthquake-perturbed coupled Schrödinger equation.
Earthquake seismograms are obtained through HTTP request to the [Syngine](https://ds.iris.edu/ds/products/syngine/) web service [\[1\]](#1).
Resulting fibre strain is modelled as a change in the birefringence, like in [\[2,](#2)[3\]](#3).
This repository is the implementation of [\[4\]](#4).
For the implementation of [\[5\]](#5), switch to the `ECOC` branch.


## Directory structure
- `src`: the toolbox source files.
- `scripts`: scripts that reproduce the results from [\[4\]](#4).
- `config`: model parameters to pass to the scripts. The currently included configs reproduce the situation from [\[6\]](#6).
- `tests`: unittests that were used to test correctness of the toolbox.


## Installation
1. Install [Python](https://www.python.org) or [Anaconda](https://www.anaconda.com).  
2. (Recommended) create a new virtual environment  
   - with [venv](https://docs.python.org/3/library/venv.html):  
     `python -m venv env`, `python3 -m venv env`, or `py -3 -m venv env` (depending on your system).  
     `call env/Scripts/activate` (Windows), or `source env/bin/activate` (Linux/MacOSX).
   - with [Anaconda](https://www.anaconda.com/download):  
     `conda create -n quakefibre`.  
     `conda activate quakefibre`.
6. Install quakefibre:  
      ```bat
      pip install "quakefibre @ git+https://github.com/RM-8vt13r/quake-fibre.git"
      ```
      On a system with a compatible [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) installation: `quakefibre[cuda..x]`, replacing `..` with `11`, `12` or `13`.  
      On a system without a compatible CUDA installation, but with a CUDA-enabled GPU: `quakefibre[cuda..x-local]`.  
      If you intend to run the scripts in `scripts` or unittests in `tests`: `quakefibre[testing]`.  
      Note that tags can be combined, e.g., `quakefibre[testing,cuda..x-local]`.  


## Testing and scripts
To run the included scripts and unittests, first clone the repository to your local machine.
Then, open a terminal in the repository root.
Make sure you have installed the `testing` version of the toolbox (see [Installation](#installation)).

To reproduce the results from Figures 3b, 3c, 3d, 3e and 4b from [\[4\]](#4) on CPU (simulating the situation from [\[6\]](#6)):  
```bat
python scripts/demo_end_to_end.py --configs config/earthquake_oaxaca_measured_pressure.ini config/fibre_curie_fine.ini config/signal_continuous.ini config/transceiver_curie.ini --out results/Fig3b --make-out --seismograms results/seismograms.nc --make-seismograms --strains-pressure results/Fig3b/strains_pressure.nc --make-strains-pressure --pressure-multiplier 1.5
```
```bat
python scripts/demo_end_to_end.py --configs config/earthquake_oaxaca_analytical_pressure.ini config/fibre_curie_fine.ini config/signal_continuous.ini config/transceiver_curie.ini --out results/Fig3c --make-out --seismograms results/seismograms.nc --make-seismograms --strains-pressure results/Fig3c/strains_pressure.nc --make-strains-pressure --pressure-multiplier 0.25
```
```bat
python scripts/demo_end_to_end.py --configs config/earthquake_oaxaca_pulling.ini config/fibre_curie_fine.ini config/signal_continuous.ini config/transceiver_curie.ini --out results/Fig3d --make-out --seismograms results/seismograms.nc --make-seismograms --strains-friction results/Fig3d/strains_friction.nc --make-strains-friction --friction-multiplier 470
```
```bat
python scripts/demo_end_to_end.py --configs config/earthquake_oaxaca_analytical_pressure_pulling.ini config/fibre_curie_fine.ini config/signal_continuous.ini config/transceiver_curie.ini --out results/Fig3e --make-out --seismograms results/seismograms.nc --make-seismograms --strains-pressure results/Fig3e/strains_pressure.nc --make-strains-pressure --strains-friction results/Fig3e/strains_friction.nc --make-strains-friction --friction-multiplier 360 --pressure-multiplier 0.25
```
```bat
python scripts/demo_end_to_end.py --configs config/earthquake_oaxaca_analytical_pressure_pulling.ini config/fibre_curie_coarse.ini config/signal_continuous.ini config/transceiver_curie.ini --out results/Fig4b --make-out --seismograms results/seismograms.nc --make-seismograms --strains-pressure results/Fig3e/strains_pressure.nc --make-strains-pressure --strains-friction results/Fig3e/strains_friction.nc --make-strains-friction --friction-multiplier 2880 --pressure-multiplier 2
```
If you want to run on GPU instead, add the `--GPU {GPU index}` flag, replacing `{GPU index}` with the index of the CUDA-enabled GPU you want to use.
Note that this only works if you installed the CUDA-enabled version of QuakeFibre (see [Installation](#installation)).
For a description of all flags, run `python scripts/demo_end_to_end.py --help`. This includes options for e.g. saving fibre realisations to disk, logging, and compression.

Running any of the above commands generates a NetCDF4 (.nc) file with the fibre output signal in Jones space.
These results can be visualised as a spectrogram and compared to the result from [\[6\]](#6) using the `scripts/demo_end_to_end_visualisation.ipynb` notebook.

Finally, if you want to run the unittests:  
```bat
pytest tests
```

## Usage
Take a look at `scripts/demo_end_to_end.py` for a demonstration.
Or, check out this simple example (Note that this example is slow and heavy on system RAM; write your own `config`s or check out the mentioned script for optimised examples):
```python
from configparser import ConfigParser
from quakefibre import FibreCNLSE, Transceiver, Earthquake

# Load predefined parameters describing a fibre, earthquake, and transceiver
parameters = ConfigParser()
parameters.read([
        'config/earthquake_oaxaca_measured_pressure.ini',
        'config/fibre_curie_fine.ini',
        'config/signal_continuous.ini',
        'config/transceiver_curie.ini'
    ])

# Create a transceiver and transmit a continuous wave
transceiver = Transceiver(parameters)
transmitted_signal = transceiver.transmit_continuous(
        symbol = [1, 0],
        symbol_count = parameters.getint('SIGNAL', 'symbol_count'),
        carrier_wavelength = parameters.getfloat('SIGNAL', 'carrier')
    )

# Create an optical fibre model and earthquake
fibre = FibreCNLSE(parameters)
earthquake = Earthquake(parameters, False, True)

# Obtain fibre strain and propagate the signal
seismograms = earthquake.request_local_seismograms(
        fibre.step_path,
        parameters.getint('EARTHQUAKE', 'duration'),
        parameters.getint('EARTHQUAKE', 'request_batch_size'),
        parameters.getint('EARTHQUAKE', 'worker_count'),
        parameters.getfloat('EARTHQUAKE', 'request_delay')
    )

perturbation = earthquake.request_perturbation(fibre.step_path, local_seismograms = seismograms)

received_signal = fibre.propagate(transmitted_signal, perturbations = perturbation)
```


## Citation
If you use this work, please cite [\[4\]](#4) and [\[5\]](#5):
```bibtex
@article{Butler:submitted:modeling_earthquake_fibers,
    author={Butler, Rick Maarten and N\'u\~nez-Kasaneva, Jos\'e and Liga, Gabriele and Karlsson, Magnus and Alvarado, Alex and H\"ager, Christian},
    title={End-to-End Modeling of Earthquake-Induced Polarization Perturbations in Submarine Optical Fibers},
    journal={},
    volume={},
    number={},
    year={Submitted},
    month={},
    pages={},
    publisher={},
    doi={}
}

@inproceedings{Butler:Sep26:modelling_earthquake_fibres,
    author={Butler, Rick Maarten and N\'u\~nez-Kasaneva, Jos\'e and Liga, Gabriele and Karlsson, Magnus and Alvarado, Alex and H\"ager, Christian},
    title={End-to-End Modelling of Earthquake-Induced Polarisation Perturbations in Submarine Optical Fibres},
    booktitle={European Conference on Optical Communication},
    year={2026},
    month={09},
    pages={Tu1\_I1},
    publisher={Optica Publishing Group},
    doi={10.1364/ECEOC.2026.Tu1_I1}
}
```


## References
<a name="1">\[1\]</a>
L. Krischer, A. R. Hutko, M. van Driel, *et al.*,
"On-demand custom broad-band synthetic seismograms,"
*Seismological Research Letters*,
vol. 88, no. 4, pp. 1127&ndash;1140,
Jul. 2017.
DOI: [10.1785/0220160210](https://doi.org/10.1785/0220160210)

<a name="2">\[2\]</a>
A. Mecozzi, M. Cantono, J. C. Castellanos, *et al.*,
"Polarization Sensing using Submarine Optical Cables,"
*Optica*,
vol. 8, no. 6, pp. 788&ndash;795,
Jun. 2021.
DOI: [10.1364/OPTICA.424307](https://doi.org/10.1364/OPTICA.424307)

<a name="3">\[3\]</a>
H. Awad, F. Usmani, E. Virgillito, *et al.*,
"Environmental surveillance through machine learning-empowered utilization of optical networks,"
*Sensors*,
vol. 24, no. 10, pp. 3041,
May 2024.
DOI: [10.3390/s24103041](https://doi.org/10.3390/s24103041)

<a name="4">\[4\]</a>
R. M. Butler, J. Núñez-Kasaneva, *et al.*,
"End-to-End Modeling of Earthquake-Induced Polarization Perturbations in Submarine Optical Fibers,"
*Submitted*.

<a name="5">\[5\]</a>
R. M. Butler, J. Núñez-Kasaneva, *et al.*,
"End-to-End Modelling of Earthquake-Induced Polarisation Perturbations in Submarine Optical Fibres,"
*European Conference on Optical Communication*,
pp. Tu1_I1,
Sep. 2026.
DOI: [10.1364/ECEOC.2026.Tu1_I1](https://doi.org/10.1364/ECEOC.2026.Tu1_I1)

<a name="6">\[6\]</a>
Z. Zhan, M. Cantono *et al.*,
"Optical polarization-based seismic and water wave sensing on transoceanic cables,"
*Science*,
vol. 371, no. 6532, pp. 931&ndash;936,
Feb. 2021.
DOI: [10.1126/science.abe6648](https://doi.org/10.1126/science.abe6648)
