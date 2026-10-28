"""
A base class for all Earthquake-related classes, containing information on the origins, database, earth model etc.
"""
from configparser import ConfigParser

import obspy as op
import obspy.clients.fdsn

class EarthquakeParameters():
    def __init__(self, parameters: ConfigParser):
        """
        Initialise the EarthquakeParameters.

        Required entries in parameters['EARTHQUAKE']:
        - event [str]: Identifier of a historic earthquake event from https://www.globalcmt.org/, https://earthquake.usgs.gov/earthquakes/search/ or another database. Example: 'C201002270634A' in combination with catalog 'GCMT' refers to the event at https://ds.iris.edu/spud/momenttensor/987510
        - catalog [str]: Identifier of the catalog to find the event in; available catalogs vary per datacentre
        - datacentre [str]: Identifier of the datacentre from which to download the event; see https://docs.obspy.org/packages/obspy.clients.fdsn.html
        - model [str]: Earth model for Syngine to use from https://ds.iris.edu/ds/products/syngine/#earth. The model dictates at what depth seismograms are synthesised (usually the ocean floor or surface)
        """
        assert 'EARTHQUAKE' in parameters, "Parameters are missing section 'EARTHQUAKE'"
        assert 'event'      in parameters['EARTHQUAKE'], "'event' is missing from parameters section 'EARTHQUAKE'."
        assert 'catalog'    in parameters['EARTHQUAKE'], "'catalog' is missing from parameters section 'EARTHQUAKE'."
        assert 'datacentre' in parameters['EARTHQUAKE'], "'datacentre' is missing from parameters section 'EARTHQUAKE'"
        assert 'model'      in parameters['EARTHQUAKE'], "'model' is missing from parameters section 'EARTHQUAKE'."

        self._datacentre       = parameters.get('EARTHQUAKE', 'datacentre')
        self._catalog          = parameters.get('EARTHQUAKE', 'catalog')
        self._event_identifier = parameters.get('EARTHQUAKE', 'event')
        self._model            = parameters.get('EARTHQUAKE', 'model')
        
        client = op.clients.fdsn.client.Client(self.datacentre)
        self._event = client.get_events(eventid = self.event_identifier, catalog = self.catalog)[0]

    @property
    def event_identifier(self):
        """
        [str] The event identifier of this earthquake.
        """
        return self._event_identifier

    @event_identifier.setter
    def event_identifier(self, value):
        raise AttributeError("Cannot change earthquake event ID after instantiation; create a new instance instead")

    @property
    def event(self):
        """
        [str] The event instance of this earthquake, containing information about e.g. the origins.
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