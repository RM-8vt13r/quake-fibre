"""
A class that requests synthetic earthquake-induced ground displacements along a path on the earth using Syngine.
"""
from configparser import ConfigParser
from requests import HTTPError, ConnectionError, Timeout
import logging

import numpy as np
import netCDF4 as nc
import obspy as op
import obspy.clients.syngine
import obspy.clients.fdsn
from obspy.clients.base import ClientHTTPException

from .signal import Signal
from .path import Path
from .thread_pool_executor import ThreadPoolExecutor
from .utilities import exponential_backoff
from .constants import Dimension
from .dataset import create_groups

logger = logging.getLogger()

class EarthquakeSynthesiser:
    def __init__(self, parameters: ConfigParser):
        """
        Initialise the EarthquakeRequester

        Required entries in parameters['EARTHQUAKE']:
        - event [str]: Identifier of a historic earthquake event from https://www.globalcmt.org/, https://earthquake.usgs.gov/earthquakes/search/ or another database. Example: 'C201002270634A' in combination with catalog 'GCMT' refers to the event at https://ds.iris.edu/spud/momenttensor/987510
        - catalog [str]: Identifier of the catalog to find the event in; available catalogs vary per datacentre
        - datacentre [str]: Identifier of the datacentre from which to download the event; see https://docs.obspy.org/packages/obspy.clients.fdsn.html
        - model [str]: Earth model for Syngine to use from https://ds.iris.edu/ds/products/syngine/#earth. The model dictates at what depth seismograms are synthesised (usually the ocean floor or surface)
        """
        logger.info("Creating EarthquakeSynthesiser")

        assert 'EARTHQUAKE' in parameters, "Parameters are missing section 'EARTHQUAKE'"
        assert 'event' in parameters['EARTHQUAKE'], "'event' is missing from parameters section 'EARTHQUAKE'."
        assert 'catalog' in parameters['EARTHQUAKE'], "'catalog' is missing from parameters section 'EARTHQUAKE'."
        assert 'datacentre' in parameters['EARTHQUAKE'], "'datacentre' is missing from parameters section 'EARTHQUAKE'"
        assert 'model' in parameters['EARTHQUAKE'], "'model' is missing from parameters section 'EARTHQUAKE'."

        self.datacentre = parameters.get('EARTHQUAKE', 'datacentre')
        self.catalog    = parameters.get('EARTHQUAKE', 'catalog')
        self._event = parameters.get('EARTHQUAKE', 'event')
        self._model = parameters.get('EARTHQUAKE', 'model')

        self._init_event()
        self._init_syngine()

    def _init_event(self):
        """
        Retrieve event information from FDSN as part of the Earthquake construction.
        This function was only tested for the GCMT catalog so far.
        """
        client = op.clients.fdsn.client.Client(self.datacentre)
        self._event = client.get_events(eventid = self.event, catalog = self.catalog)[0]

    def _init_syngine(self):
        """
        Create the Syngine client and do a test run.
        """
        self._syngine_client = op.clients.syngine.Client() # Client to request seismograms from the Syngine webservice
        self._interpolation_order = 1

        try:
            logger.info("Initial Syngine test run:")
            self.request_local_seismograms(Path([0, 1], [0, 1]))
        except ClientHTTPException as e:
            if 'HTTP code 400' in str(e):
                raise ValueError(f"Earth model {self.model} is not known by Syngine; look at https://ds.iris.edu/ds/products/syngine/#earth for available models")
            elif 'HTTP code 204' in str(e):
                raise ValueError(f"Earthquake event {self.event} is not known by Syngine; look at https://ds.iris.edu/spud/momenttensor for available events")
            else:
                raise e

    def _local_seismograms_send_requests_worker(self,
                coordinates: (list, tuple),
                duration: float,
                batch_coordinate_start: int,
                batch_coordinate_stop: int,
                batch_index: int,
                batch_count: int
            ) -> op.Stream:
        """
        Worker function for the parallelisation of _local_seismograms_send_requests(). Requests seismograms for a single batch of coordinates.

        Inputs (arguments):
        - coordinates [list]: list of longitude, latitude coordinates where to request earthquakes, shape [L, 2]
        - duration [float]: duration from the earthquake origin for which to synthesize seismograms. If None, synthesize the whole event.
        - batch_coordinate_start [int]: start index of the coordinates in this batch starting at 0
        - batch_coordinate_stop [int]: stop index of the coordinates in this batch starting at 0
        - batch_index [int]: index of this batch starting at 0
        - batch_count [int]: total number of batches that are being requested

        Outputs:
        - [op.Stream] seismograms for the requested batch
        """
        logger.info(f"Requesting seismograms at coordinates {batch_coordinate_start + 1}-{batch_coordinate_stop} (batch {batch_index + 1} of {batch_count}).")

        origin = self.event.preferred_origin()
        tensor = self.event.preferred_focal_mechanism().moment_tensor.tensor
        kwargs = {
            'model': self.model,
            'bulk': [{
                'longitude': coordinate[0],
                'latitude': coordinate[1]
            } for coordinate in coordinates],
            'sourcelatitude': origin.latitude,
            'sourcelongitude': origin.longitude,
            'sourcedepthinmeters': origin.depth,
            'sourcemomenttensor': [tensor.m_rr, tensor.m_tt, tensor.m_pp, tensor.m_rt, tensor.m_rp, tensor.m_tp],
            'origintime': origin.time
        }

        if duration is not None:
            kwargs = kwargs | {
                'endtime': duration - 0.0001 # -0.0001 such that the temporal endpoint is not included.
            }

        try:
            return self._syngine_client.get_waveforms_bulk(**kwargs)
        except ClientHTTPException as e:
            if 'HTTP code 204' in str(e):
                error_string = "Sygine could not synthesise "
                if duration is not None:
                    error_string += f"{round(duration, 1)}-second "
                error_string += f"seismograms at coordinates {batch_coordinate_start + 1}-{batch_coordinate_stop} (batch {batch_index + 1} of {batch_count}): " + str(e)
                raise ClientHTTPException(error_string)

    def _local_seismograms_preprocess(self,
            path: Path,
            duration: float,
            batch_size: int,
            worker_count: int,
            request_delay: float
        ) -> (Path, int):
        """
        Part of request_local_seismograms() that verifies and prepares the parameters before sending requests to Syngine.
        """
        if batch_size is None:
            batch_size = path.vertex_count

        assert isinstance(batch_size, (int, np.integer)), f"batch_size must be an int, but was a {type(batch_size)}"
        assert isinstance(worker_count, (int, np.integer)), f"worker_count must be an int, but was a {type(worker_count)}"
        assert worker_count >= 1, f"worker_count must be >= 1, but was {worker_count}"
        assert request_delay >= 0, f"request_delay must be >= 0, but was {request_delay}"
        if duration is not None:
            assert isinstance(duration, (int, np.integer, float, np.floating)), f"duration should have type float, but was a {type(duration)}"
            assert duration > 0, f"duration must be positive, but wasn't"
            
        return batch_size

    def _local_seismograms_build_batches(self,
                path: np.ndarray,
                batch_size: int
            ) -> (int, list[np.ndarray], np.ndarray, np.ndarray):
        """
        Part of request_local_seismograms() that builds batches of HTTP requests to send to Syngine

        Inputs:
        - path [np.ndarray]: The path at which to obtain seismograms, with C vertices.
        - batch_size [int]: The number of seismograms to request at once per HTTP request.

        Outputs:
        - [int] The number of batches B
        - [list] The coordinates at which to request seismograms per batch, shape [B, batch_size, 2], where the last dimension has longitude, latitude.
        - [list] The index of the first coordinate per batch, shape [B]
        - [list] The index of the last coordinate per batch, shape [B]
        """
        # Number of coordinate batches
        batch_count = int(np.ceil(path.vertex_count / batch_size))
        
        # Seismogram coordinates per batch (excluding the last batch, which is added later), with corresponding coordinate indices for logging (including the last batch already)
        batch_coordinates = np.reshape(path.coordinates[:(batch_count - 1) * batch_size, :], (batch_count - 1, batch_size, 2))
        batch_coordinate_starts = np.arange(batch_count) * batch_size
        batch_coordinate_stops  = np.minimum(batch_coordinate_starts + batch_size, path.vertex_count)

        # Convert to list so we can add the last batch, which may contain fewer coordinates than the others
        batch_coordinates = batch_coordinates.tolist()

        # Add the last batch. No need to update the coordinate indices, as these were already generated for this batch.
        batch_coordinates.append(path.coordinates[(batch_count - 1) * batch_size:])

        return batch_count, batch_coordinates, batch_coordinate_starts, batch_coordinate_stops

    def _local_seismograms_send_requests(self,
                duration: float,
                batch_count: int,
                batch_coordinates: np.ndarray,
                batch_coordinate_starts: np.ndarray,
                batch_coordinate_stops: np.ndarray,
                worker_count: int,
                request_delay: float
            ) -> list[op.Stream]:
        """
        Part of request_local_seismograms() that requests seismograms from Syngine by HTTP request.
        """
        log_string = "Requesting "
        if duration is not None:
            log_string += f"{round(duration, 1)}-second "
        log_string += f"seismograms from Syngine at {batch_coordinate_stops[-1]} coordinate(s) using {worker_count} worker(s)"
        logger.info(log_string)

        try:
            # Create a new Syngine stream
            syngine_stream = op.core.stream.Stream()
            
            # Start threads to request seismograms concurrently
            with ThreadPoolExecutor(max_workers = worker_count) as pool:
                batch_streams = pool.map(
                        self._local_seismograms_send_requests_worker,
                        batch_coordinates,
                        [duration] * batch_count,
                        batch_coordinate_starts,
                        batch_coordinate_stops,
                        np.arange(batch_count),
                        [batch_count] * batch_count,
                        timeout = None,
                        buffersize = 3 * worker_count,
                        jobdelay = request_delay
                    )

                for batch_stream in batch_streams:
                    syngine_stream += batch_stream

        except ClientHTTPException as e:
            if 'HTTP code 404' in str(e):
                raise ValueError(f"Syngine cannot be reached, try again later. You were possibly blocked temporarily, if your worker_count or request_delay violate the guidelines at https://ds.iris.edu/ds/nodes/dmc/services/usage/.")
            else:
                raise e
        except ConnectionError as e:
            raise ConnectionError("Syngine cannot be be reached, check your internet connection")

        log_string = ""
        if duration is not None:
            log_string += f"{round(duration, 1)}-second "
        log_string = "seismograms obtained"
        logger.info(log_string)

        return syngine_stream

    def _local_seismograms_postprocess(self, path: Path, syngine_stream: list):
        """
        Part of request_local_seismograms() that verifies and structures the data obtained from Syngine.
        """
        displacements = []
        sample_time = np.mean(np.diff(syngine_stream[0].times()))
        
        times = syngine_stream[0].times()
        assert np.allclose(np.diff(times), sample_time), f"Syngine returned a non-uniform times array"

        displacements = np.zeros(shape = (path.vertex_count, len(times), 3), dtype = float)
        for receiver_index in range(path.vertex_count):
            assert syngine_stream[3 * receiver_index + 2].id.endswith('MXE'), f"syngine_stream receiver {receiver_index + 1} trace 2 must represent west-east displacement, but doesn't"
            assert syngine_stream[3 * receiver_index + 2].times().shape == times.shape and np.all(syngine_stream[3 * receiver_index + 2].times() == times), f"Receiver {receiver_index + 1} west-east trace times must be the same as receiver 1 normal trace times, but weren't"
            displacements[receiver_index, :, 0] = syngine_stream[3 * receiver_index + 2].data

            assert syngine_stream[3 * receiver_index + 1].id.endswith('MXN'), f"syngine_stream receiver {receiver_index + 1} trace 1 must represent south-north displacement, but doesn't"
            assert syngine_stream[3 * receiver_index + 1].times().shape == times.shape and np.all(syngine_stream[3 * receiver_index + 1].times() == times), f"Receiver {receiver_index + 1} south-north trace times must be the same as receiver 1 normal trace times, but weren't"
            displacements[receiver_index, :, 1] = syngine_stream[3 * receiver_index + 1].data

            assert syngine_stream[3 * receiver_index].id.endswith('MXZ'), f"syngine_stream receiver {receiver_index + 1} trace 0 must represent normal displacement, but doesn't"
            assert syngine_stream[3 * receiver_index].times().shape == times.shape and np.all(syngine_stream[3 * receiver_index].times() == times), f"Receiver {receiver_index + 1} normal trace times must be the same as receiver 1 normal trace times, but weren't"
            displacements[receiver_index, :, 2] = syngine_stream[3 * receiver_index].data

        logger.info("Seismograms postprocessed")

        return displacements, sample_time

    def request_local_seismograms(self,
                path: Path,
                duration: float = None,
                batch_size: int = None,
                worker_count: int = 1,
                request_delay: float = 0.1,
                timeout_initial: float = None,
                timeout_maximum: float = None
            ) -> Signal:
        """
        Request seismograms from Syngine at specified coordinates, on the local (longitude, latitude, normal) axes at each coordinate.

        Inputs:
        - path [Path]: coordinates, length C
        - duration [float]: duration from the earthquake origin for which to synthesize seismograms. If None, synthesize the whole event.
        - batch_size [int]: how many seismograms to request simultaneously from Syngine; defaults to C. Larger numbers are faster but yield longer wait times per request.
        - worker_count [int]: how many Syngine requests to make at most in parallel
        - request_delay [float]: minimum delay in seconds between launching two Syngine requests
        - timeout_initial [float]: timeout in seconds to wait after a failed Syngine request, before trying again. Each failed attempt, the timeout is doubled (exponential backoff).
        - timeout_maximum [float]: Upper bound on the exponential backoff timeout (see timeout_initial).
        
        Outputs:
        - [Signal] signal containing all three displacement components in m, shape [C, T, D] where D indexes longitudinal, latitudinal, and normal components in that order.
        """
        batch_size = self._local_seismograms_preprocess(path, duration, batch_size, worker_count, request_delay)
        coordinate_batch_count, batch_coordinates, batch_coordinate_starts, batch_coordinate_stops = self._local_seismograms_build_batches(path, batch_size)
        
        syngine_stream = exponential_backoff(
                self._local_seismograms_send_requests,
                (duration, coordinate_batch_count, batch_coordinates, batch_coordinate_starts, batch_coordinate_stops, worker_count, request_delay),
                timeout_initial,
                timeout_maximum,
                (ClientHTTPException, HTTPError, ConnectionError, Timeout),
                "Local seismograms request failed; waiting {} seconds before trying again"
            )

        displacements, sample_time = self._local_seismograms_postprocess(path, syngine_stream)
        
        local_seismograms = Signal(
                samples = displacements,
                sample_rate = 1 / sample_time
            )

        logger.debug("Returning local seismograms")
        return local_seismograms

    def save_request_local_seismograms(self,
                dataset: (nc.Dataset, str),
                path: Path,
                duration: float = None,
                batch_size: int = None,
                worker_count: int = 1,
                request_delay: float = 0.1,
                timeout_initial: float = None,
                timeout_maximum: float = None,
                spatial_batch_size: int = None,
                compression: str = 'zlib',
                compression_level: int = 4
            ):
        """
        Call request_local_seismograms() and save the result to disk.
        Allows spatially batched calls to limit memory usage.

        Inputs:
        - dataset_local_seismograms [nc.Dataset, str]: the Dataset to save results to, or the path to this Dataset (in the latter case, the file will only be locked when needed)
        - path, duration, batch_size, worker_count, request_delay, timeout_initial, timeout_maximum: See request_local_seismograms()
        - spatial_batch_size [int]: how many path vertices to process in memory at a time. Larger numbers are faster but use more memory. None to process all vertices at once.
        - compression, compression_level: see Signal.save()
        """
        if spatial_batch_size is None: spatial_batch_size = path.vertex_count
        assert isinstance(spatial_batch_size, (int, np.integer)), f"spatial_batch_size must be int, but was {type(spatial_batch_size)}"
        assert spatial_batch_size >= 2, f"spatial_batch_size must be at least 2, but was {spatial_batch_size}"

        def get_dataset(mode: str = 'r'):
            if dataset_path:
                return exponential_backoff(nc.Dataset, (dataset_path, mode), timeout_initial, timeout_maximum, (OSError,), "EarthquakeSynthesiser: Couldn't open dataset in " + ('read' if mode == 'r' else 'append') + " mode; waiting {} seconds before trying again")
            return dataset

        dataset_path = None
        if isinstance(dataset, str):
            dataset_path = dataset

        for batch_index, batch_vertex_start in enumerate(range(0, path.vertex_count, spatial_batch_size)):
            batch_vertex_stop = min(batch_vertex_start + spatial_batch_size, path.vertex_count)

            dataset = get_dataset('r')

            if 'samples_real' in dataset.variables and \
                    dataset.variables['samples_real'].shape[0] >= batch_vertex_stop:
                logger.info(f"Local seismogram batch {batch_index + 1} of {int(np.ceil(path.vertex_count / spatial_batch_size))} already on disk, skipping this request")
                continue

            if dataset_path:
                dataset.close()

            logger.info(f"Requesting local seismograms at coordinates {batch_vertex_start + 1}-{batch_vertex_stop} (batch {batch_index + 1} of {int(np.ceil(path.vertex_count / spatial_batch_size))})")
            local_seismograms_batch = self.request_local_seismograms(
                    path[batch_vertex_start:batch_vertex_stop - 1],
                    duration,
                    batch_size,
                    worker_count,
                    request_delay,
                    timeout_initial,
                    timeout_maximum
                )

            logger.info(f"Saving local seismograms at coordinates {batch_vertex_start + 1}-{batch_vertex_stop} (batch {batch_index + 1} of {int(np.ceil(path.vertex_count / spatial_batch_size))}) to disk")
            
            dataset = get_dataset('a')

            local_seismograms_batch.save(
                    dataset,
                    {Dimension.DIMENSION.name + str(1): batch_vertex_start},
                    compression = compression,
                    compression_level = compression_level
                )
            
            if dataset_path:
                dataset.close()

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
    def catalog(self):
        """
        [str] The catalog from which to retrieve this event.
        """
        return self._catalog

    @catalog.setter
    def catalog(self, value):
        assert isinstance(value, str), f"catalog must be a str, but was a {type(value)}"
        self._catalog = value

    @property
    def datacentre(self):
        """
        [str] The datacentre identifier from which to fetch earthquake metadata; see https://docs.obspy.org/packages/obspy.clients.fdsn.html for a list.
        """
        return self._datacentre

    @datacentre.setter
    def datacentre(self, value):
        assert isinstance(value, str), f"datacentre must be a str, but was a {type(value)}"
        assert value.upper() in obspy.clients.fdsn.header.URL_MAPPINGS.keys(), f"datacentre '{value}' not available in obspy (see https://docs.obspy.org/packages/obspy.clients.fdsn.html for a list)"
        self._datacentre = value
    
    @property
    def event(self):
        """
        [str] The earthquake event.
        """
        return self._event

    @event.setter
    def event(self, value):
        raise AttributeError("Cannot change earthquake event after instantiation; create a new instance instead")

    @property
    def model(self):
        """
        [str] The earth model used by Syngine to synthesise seismograms.
        """
        return self._model

    @model.setter
    def model(self, value):
        raise AttributeError("Cannot change earth model after instantiation; create a new instance instead")