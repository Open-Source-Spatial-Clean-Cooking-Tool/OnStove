"""This module contains the model classes of OnStove."""

import os
from typing import Optional, Union, Callable
from warnings import warn

import dill
import matplotlib
import math
from scipy import sparse as sp
import csv
from pyproj import CRS
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import psycopg2
import scipy.spatial
from copy import copy
from csv import DictReader
from time import time
from matplotlib import cm
from matplotlib.colors import to_rgb
from matplotlib.offsetbox import (TextArea, AnnotationBbox, VPacker, HPacker)
from rasterio import features
from rasterio.fill import fillnodata
from rasterio.warp import transform_bounds
from scipy.interpolate import griddata
from scipy.optimize import linprog

from plotnine import (
    ggplot,
    element_text,
    aes,
    geom_col,
    geom_text,
    element_rect,
    ylim,
    scale_x_discrete,
    scale_fill_manual,
    scale_color_manual,
    coord_flip,
    theme_minimal,
    theme_classic,
    theme,
    labs,
    after_stat,
    facet_wrap,
    geom_histogram,
    geom_density,
    facet_grid, element_blank,
    guide_legend, guides,
    geom_vline
)
from plotnine.stats.stat_boxplot import weighted_percentile

from onstove.layer import VectorLayer, RasterLayer
from ._share_lp import solve_share_lp, ShareLPResult
from onstove.technology import Technology, LPG, Biomass, Electricity, Biogas, Charcoal, MiniGrids
from onstove.raster import sample_raster
from onstove._utils import Processes, deep_update
from onstove._layer_utils import raster_setter


def timeit(func):
    # This function shows the execution time of
    # the function object passed
    def wrap_func(*args, **kwargs):
        t1 = time()
        result = func(*args, **kwargs)
        t2 = time()
        print(f'Function {func.__name__!r} executed in {(t2 - t1):.4f}s')
        return result

    return wrap_func


class DataProcessor:
    """Class containing the methods to process the GIS datasets required for the :class:`MCA` and the :class:`OnStove`
    models.

    Parameters
    ----------
    project_crs: pyproj.CRS or int, default 3395
        The coordinate system of the project. The value can be anything accepted by
        :doc:`geopandas:docs/reference/api/geopandas.GeoDataFrame.to_crs`, such as an authority string (eg “EPSG:4326”),
        a WKT string or an EPSG int. If defined all datasets added to the ``DataProcessor`` will be reprojected to
        this crs when calling the :meth:`reproject_layers` method. If not defined then the ``crs`` of the
        :attr:`base_layer` will be used.
    cell_size: tuple of float (width, height), default (1000, 1000)
        The desired cell size of the raster layers. It should be defined in the units of the used ``crs``. If defined,
        it will be used to rescale all datasets when calling the :meth:`align` method. If not defined, the
        ``cell_size`` of the :attr:`base_layer` will be used.
    output_directory: str, default 'output'
        A folder path where to save the output datasets.

    Attributes
    ----------
    layers: dict[str, dict[str, 'RasterLayer']]
        All layers added to the ``DataProcessor`` using the :meth:`add_layer` method.
    mask_layer: VectorLayer
        Layer used to mask all datasets when calling the :meth:`mask_layers` method. It is set with the
        :meth:`add_mask_layer` method.
    conn: psycopg2.connect
        Connection to a PostgreSQL database, set with the :meth:`set_postgres` method.
    base_layer:
        RasterLayer to use as template for all raster based data processes. For example, the :meth:`align_layers` uses
        the grid cell of this raster to align all other rasters.
    """

    def __init__(self, project_crs: Optional[Union['pyproj.CRS', int]] = 3395,
                 cell_size: tuple[float] = (1000,1000), output_directory: str = '.'):
        """
        Initializes the class and sets an empty layers dictionaries.
        """
        unit_test = CRS.from_user_input(project_crs)
        unit_name = unit_test.axis_info[0].unit_name

        if unit_name != 'metre':
            warn("The unit of the selected coordinate system is " + unit_name + '. OnStove requires the unit to be in '
                'metres. Check https://epsg.io/ for potential coordinate systems to use. Using 3395 as default.',
                 Warning, stacklevel=2)
            project_crs = 3395
        if cell_size != (1000, 1000):
            warn("The cell size selected is " + str(cell_size) + '. The current version of OnStove requires 1 sq. km '
                                                            'resolution. Your cell size has been updated', Warning, stacklevel=2)
            cell_size = (1000, 1000)

        self.layers = {}
        self.project_crs = project_crs
        self.cell_size = cell_size
        self.output_directory = output_directory
        self.mask_layer = None
        self.conn = None
        self.base_layer = None

    def __setitem__(self, idx, value):
        self.__dict__[idx] = value

    def __getitem__(self, idx):
        return self.__dict__[idx]

    def _get_layers(self, layers: dict[str, list[str]]) -> dict[str, dict[str, 'RasterLayer']]:
        """Gets the ``dict(category: dict(name: layer))`` dictionary from the :attr:`layers` attribute.

        Parameters
        ----------
        layers: dict
            Dictionary of ``category``-``list of layer names`` pairs to extract from the :attr:`layers` attribute.

        Returns
        -------
        dict[str, dict[str, 'RasterLayer']]
            Dictionary with the ``category``, ``name``, ``layer`` pairs.
        """
        if layers == 'all':
            _layers = self.layers
        elif isinstance(layers, dict):
            if isinstance(list(layers.values())[0], list):
                _layers = {}
                for category, names in layers.items():
                    _layers[category] = {}
                    for name in names:
                        _layers[category][name] = self.layers[category][name]
            else:
                _layers = layers
        return _layers

    def set_postgres(self, dbname: str, user: str, password: str):
        """
        Wrapper function to set a connection to a PostgreSQL database using the :doc:`psycopg2.connect<psycopg2:module>`
        class.

        It stores the connection into the :attr:`conn` attribute, which can be used to read layers directly from the
        database.

        .. warning::
           The PostgreSQL database connection is only functional for vector layers. Compatibility with raster layers
           will be available in future releases.

        Parameters
        ----------
        dbname: str
            name of the database.
        user: str
            User name of the postgres connection.
        password: str
            Password to authenticate the user.
        """
        self.conn = psycopg2.connect(dbname=dbname,
                                     user=user,
                                     password=password)

    def add_layer(self, path: str, layer_type: str, category: str = 'Other', name: str = None, query: str = None,
                  postgres: bool = False, base_layer: bool = False, resample: str = 'nearest',
                  normalization: str = 'MinMax', inverse: bool = False, distance_method: Optional[str] = None,
                  distance_limit: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                  window: Optional[bool] = False, rescale: bool = False):
        """Adds a new layer (type VectorLayer or RasterLayer) to the DataProcessor class

        Parameters
        ----------
        category: str
            Category of the layer. This parameter is useful to group the data into logical categories such as
            "Demographics", "Resources" and "Infrastructure" or "Demand", "Supply" and "Others". These categories are
            particularly relevant for the ``MCA`` analysis.
        name: str
            Name of the dataset.
        path: str
            Path to the layer.
        layer_type: str
            Layer type, `vector` or `raster`.
        query: str, optional
            A query string to filter the data. For more information refer to
            :doc:`pandas:reference/api/pandas.DataFrame.query`.

            .. note::
               Only applicable for the `vector` ``layer_type``.

        postgres: bool, default False
            Whether to use a PostgreSQL database connection to read the layer. The connection has to already exist
            and be stored in the :attr:`conn` attribute using the :meth:`set_postgres` method.
        base_layer: bool, default False
            Whether the layer should be used as a :attr:`base_layer` for the data processing.
        resample: str, default 'nearest'
            Sets the default method to use when resampling the dataset. Resampling occurs when changing the grid cell size
            of the raster, thus the values of the cells need to be readjusted to reflect the new cell size. Several
            sampling methods can be used, and which one to use is dependent on the nature of the data. For a list of the
            accepted methods refer to :doc:`rasterio.enums.Resampling<rasterio:api/rasterio.enums>`.

            .. seealso::
               :class:`RasterLayer`

        normalization: str, 'MinMax'
            Sets the default normalization method to use when calling the :meth:`RasterLayer.normalize`. Currently, the
            only available option is `'MinMax'`. This is relevant to calculate the
            :attr:`demand_index<onstove.MCA.demand_index>`,
            :attr:`supply_index<onstove.MCA.supply_index>`,
            :attr:`clean_cooking_index<onstove.MCA.clean_cooking_index>` and
            :attr:`assistance_need_index<onstove.MCA.assistance_need_index>` of the ``MCA`` model.

            .. note::
               If the ``layer_type`` is `vector`, this parameters will be passed to any raster dataset created from
               the vector layer, for example see :attr:`VectorLayer.distance_raster`.

        inverse: bool, default False
            Sets the default mode for the normalization algorithm (see :meth:`RasterLayer.normalize`). If `False`, then
            the raster will be normalized (if :meth:`normalize_rasters` is called) setting 1 as the high value and 0 as
            the low. If `True`, then the raster will be normalized setting the high value as 0 and the low values as 1.

            .. note::
               If the ``layer_type`` is `vector`, this parameters will be passed to any raster dataset created from
               the vector layer, for example see :attr:`VectorLayer.distance_raster`.

        distance_method: str, optional
            Sets the default distance algorithm to use when calling the :meth:`get_distance_raster` method for the
            layer, see :class:`VectorLayer` and :class:`RasterLayer`.
        distance_limit: Callable object (function or lambda function) with a numpy array as input, optional
            Defines a distance limit or range to consider when calculating the distance raster, see
            :class:`VectorLayer` and :class:`RasterLayer`.
        window: rasterio.windows.Window or gpd.GeoDataFrame
            A window or bounding box to read in the data if ``layer_type`` is `raster` or `vector` respectively.
            See the ``window`` parameter of :class:`RasterLayer` and the ``bbox`` parameter of :class:`VectorLayer`.
        rescale: bool, default False
            Sets the default value for the ``rescale`` attribute. This attribute is used in the :meth:`align` method to
            rescale the values of a cell proportionally to the change in size of the cell. This is useful when aligning
            rasters that have different cell sizes and their values can be scaled proportionally. See the ``rescale``
            parameter of :class:`RasterLayer`.

        See also
        ----------
        set_postgres
        get_distance_raster
        VectorLayer
        RasterLayer
        """
        if name is None:
            name = os.path.splitext(os.path.basename(path))[0]

        if layer_type == 'vector':
            if base_layer == True:
                warn("A vector layer has been given as base_layer. The base_layer can only be of type raster. base_layer"
                     "for this layer has been set to False.", Warning, stacklevel=2)
            if postgres:
                layer = VectorLayer(category, name, path, conn=self.conn,
                                    normalization=normalization,
                                    distance_method=distance_method,
                                    distance_limit=distance_limit,
                                    inverse=inverse, query=query)
            else:
                if window:
                    window = self.mask_layer.data
                else:
                    window = None
                layer = VectorLayer(category, name, path,
                                    normalization=normalization,
                                    distance_method=distance_method,
                                    distance_limit=distance_limit,
                                    inverse=inverse, query=query, bbox=window)

        elif layer_type == 'raster':
            if resample not in rasterio.enums.Resampling.__members__.keys():
                warn("Invalid resampling method selected. Check the rasterio documention for available options: "
                     "https://rasterio.readthedocs.io/en/latest/api/rasterio.enums.html#rasterio.enums.Resampling", Warning, stacklevel=2)
            if window:
                with rasterio.open(path) as src:
                    src_crs = src.meta['crs']
                if src_crs != self.mask_layer.data.crs:
                    bounds = transform_bounds(self.mask_layer.data.crs, src_crs, *self.mask_layer.bounds)
                else:
                    bounds = self.mask_layer.bounds
                window = bounds
            else:
                window = None
            layer = RasterLayer(category, name, path,
                                normalization=normalization, inverse=inverse,
                                distance_method=distance_method, resample=resample,
                                window=window, rescale=rescale)

            if base_layer:
                if not self.cell_size:
                    self.cell_size = (layer.meta['transform'][0],
                                      abs(layer.meta['transform'][4]))
                if not self.project_crs:
                    self.project_crs = layer.meta['crs']

                cell_size_diff = abs(self.cell_size[0] - layer.meta['transform'][0]) / \
                                 layer.meta['transform'][0]

                if (layer.meta['crs'] != self.project_crs) or (cell_size_diff > 0.01):
                    output_path = os.path.join(self.output_directory, category, name)
                    layer.reproject(self.project_crs,
                                    output_path=output_path,
                                    cell_width=self.cell_size[0],
                                    cell_height=self.cell_size[1])

                if isinstance(self.mask_layer, VectorLayer):
                    layer.mask(self.mask_layer)

                self.base_layer = layer

        if category in self.layers.keys():
            self.layers[category][name] = layer
        else:
            self.layers[category] = {name: layer}

    def add_mask_layer(self, path: str, category: str = 'Other', name: str = None,
                       query: str = None, postgres: bool = False, save_layer: bool = False):
        """Adds a vector layer to self.mask_layer.

        This layer is used to mask all other layers.

        Parameters
        ----------
        category: str
            Category the dataset.
        name: str
            Name of the dataset.
        path: str
            The relative path of the datafile. This file can be of any type that is accepted by
            :doc:`geopandas:docs/reference/api/geopandas.read_file`.
        query: str, optional
            A query string to filter the data. For more information refer to
            :doc:`pandas:reference/api/pandas.DataFrame.query`.
        postgres: bool, default False
            Whether to use a PostgreSQL database connection to read the layer from. The connection needs be already
            created and stored in the :attr:`conn` attribute using the :meth:`set_postgres` method.
        save_layer: bool default False
            Whether to save the dataset to disc or not

        See also
        ----------
        mask_layer
        """
        if name is None:
            name = os.path.splitext(os.path.basename(path))[0]
        try:
            if postgres:
                self.mask_layer = VectorLayer(category, name, path, self.conn, query)
            else:
                self.mask_layer = VectorLayer(category, name, path, query=query)

            if self.mask_layer.data.crs != self.project_crs:
                # output_path = os.path.join(self.output_directory, category, name)
                self.mask_layer.reproject(self.project_crs)
            if save_layer:
                self.mask_layer.save(os.path.join(self.output_directory, self.mask_layer.category, self.mask_layer.name))

        except Exception:
            warn("The mask layer has to be vector polygon layer.", Warning, stacklevel=2)
    def _save_layers(self, save: bool, category: str, name: str):
        if save:
            output_path = os.path.join(self.output_directory,
                                       category, name)
            os.makedirs(output_path, exist_ok=True)
        else:
            output_path = None
        return output_path

    def mask_layers(self, datasets: dict[str, list[str]] = 'all', crop: bool = True, save_layers: bool = False):
        """Uses the mask layer in ``self.mask_layer`` to mask layers to its boundaries.

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to clip.

            .. code-block::
                :caption: Example

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        crop: boolean, default True
            Determines whether to crop the masked layers extent to the mask layers extent.
        save_layers: boolean, default False
            Determines whether to save the reprojected layer to disc or not.

        See also
        ----------
        add_mask_layer
        """
        if not isinstance(self.mask_layer, VectorLayer):
            raise Exception('The `mask_layer` attribute is empty, please first ' + \
                            'add a mask layer using the `.add_mask_layer` method.')
        datasets = self._get_layers(datasets)
        for category, layers in datasets.items():
            for name, layer in layers.items():
                output_path = self._save_layers(save=save_layers, category=category, name=name)
                if name != self.base_layer.name:
                    all_touched = False
                else:
                    all_touched = False
                if isinstance(layer, RasterLayer):
                    layer.mask(self.mask_layer, output_path, all_touched=all_touched, crop=crop)
                elif isinstance(layer, VectorLayer):
                    layer.mask(self.mask_layer, output_path)

                if isinstance(layer.friction, RasterLayer):
                    layer.friction.mask(self.mask_layer, output_path, crop=crop)
                if isinstance(layer.distance_raster, RasterLayer):
                    layer.distance_raster.mask(self.mask_layer, output_path, crop=crop)

    def align_layers(self, datasets: dict[str, list[str]] = 'all', save_layers=False):
        """Ensures that the coordinate system and resolution of the raster is the same as the base layer

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to align.

            .. code-block::
               :caption: Example

               datasets={'category_1': ['layer_1', 'layer_2'],
                         'category_2': [...]}

        save_layers: boolean, default False
            Determines whether to save the reprojected layer to disc or not.

        See also
        ----------
        RasterLayer.align
        """

        datasets = self._get_layers(datasets)
        for category, layers in datasets.items():
            for name, layer in layers.items():
                output_path = self._save_layers(save=save_layers, category=category, name=name)
                if isinstance(layer, VectorLayer):
                    if isinstance(layer.friction, RasterLayer):
                        layer.friction.align(base_layer=self.base_layer, output_path=output_path)
                else:
                    if name != self.base_layer.name:
                        layer.align(base_layer=self.base_layer, output_path=output_path)
                    if isinstance(layer.friction, RasterLayer):
                        layer.friction.align(base_layer=self.base_layer, output_path=output_path)

    def reproject_layers(self, datasets: dict[str, list[str]] = 'all', save_layers=False):
        """Reprojects all layers entered.

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to reproject.

            .. code-block::
                :caption: Example

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        save_layers: boolean, default False
            Determines whether to save the reprojected layer to disc or not.

        See also
        --------
        RasterLayer.reproject
        VectorLayer.reproject
        """
        datasets = self._get_layers(datasets)
        for category, layers in datasets.items():
            for name, layer in layers.items():
                output_path = self._save_layers(save=save_layers, category=category, name=name)
                layer.reproject(self.project_crs, output_path)
                if isinstance(layer.friction, RasterLayer):
                    layer.friction.reproject(self.project_crs, output_path)

    def get_distance_rasters(self, datasets: Union[str, dict] = "all", save_layers: bool =False):
        """Calls the `.distance_raster` method of all the layers entered.

        The function calculates the distance either as proximity or as traveltime see `RasterLayer.get_distance_raster`
        or `VectorLayer.get_distance_raster`

        Parameters
        ----------
        datasets: str or dict, default "all"
            Defines the datasets to be normalized. Can be entered as either a string or a dictionary.

            .. code-block::
                :caption: Example

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        save_layer: bool, default False
            Determines whether to save the distance raster to disc or not.

        See also
        --------
        RasterLayer.get_distance_raster
        VectorLayer.get_distance_raster
        """
        datasets = self._get_layers(datasets)
        for category, layers in datasets.items():
            for name, layer in layers.items():
                output_path = self._save_layers(save=save_layers, category=category, name=name)
                if isinstance(layer, VectorLayer):
                    layer.get_distance_raster(raster=self.base_layer,
                                              output_path=output_path)
                if isinstance(layer, RasterLayer):
                    layer.get_distance_raster(output_path=output_path, mask_layer=self.mask_layer)


    def normalize_rasters(self, datasets: Union[str, dict] = "all", buffer: bool =False, save_layers: bool =False):
        """Calls the `.normalize` method of all the layers entered.

        Normlaizes all input rasters using a ´MinMax´ normalization.

        Parameters
        ----------
        datasets: str or dict, default "all"
            Defines the datasets to be normalized. Can be entered as either a string or a dictionary.

            .. code-block::
                :caption: Example

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        buffer: bool, default False
            Whether to exclude the areas outside the ``distance_limit`` attribute and make them `np.nan`. The ``distance_limit``
            is an attribute of the datasets
        save_layer: bool, default False
            Determines whether to save the normalized dataset to disc or not.

        See also
        --------
        RasterLayer.normalize
        RasterLayer.mask
        """
        datasets = self._get_layers(datasets)
        for category, layers in datasets.items():
            for name, layer in layers.items():
                output_path = self._save_layers(save=save_layers, category=category, name=name)
                layer.mask(self.mask_layer, crop=False, all_touched=False)
                layer.normalize(output_path, buffer=buffer, inverse=layer.inverse)

    def save_datasets(self, datasets: Union[str, dict] = "all"):
        """Saves layers.

        Saves any layer that is given as input in parameter ``datasets``

        Parameters
        ----------
        datasets: str or dict, default "all"
            Defines the datasets to be saved. Can be entered as either a string or a dictionary.

            .. code-block::
                :caption: Example

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        """
        datasets = self._get_layers(datasets)
        if self.mask_layer.category not in datasets.keys():
            datasets[self.mask_layer.category] = {}
        datasets[self.mask_layer.category][self.mask_layer.name] = self.mask_layer
        if self.base_layer.category not in datasets.keys():
            datasets[self.base_layer.category] = {}
        datasets[self.base_layer.category][self.base_layer.name] = self.base_layer
        for category, layers in datasets.items():
            for name, layer in layers.items():
                output_path = os.path.join(self.output_directory,
                                           category, name)
                os.makedirs(output_path, exist_ok=True)
                layer.save(output_path)
                for raster in ['distance_raster', 'normalized']:
                    if layer[raster] is not None:
                        output_path = os.path.join(self.output_directory,
                                                   category, name)
                        os.makedirs(output_path, exist_ok=True)
                        layer[raster].save(output_path)

    def to_pickle(self, name):
        """Saves the model as a pickle."""
        self.conn = None
        os.makedirs(self.output_directory, exist_ok=True)
        with open(os.path.join(self.output_directory, name), "wb") as f:
            dill.dump(self, f)

    @classmethod
    def read_model(cls, path):
        """Reads a model from a pickle

        Returns
        -------
        OnStove instance
        """
        with open(path, "rb") as f:
            model = dill.load(f)
        return model


class MCA(DataProcessor):
    """The ``MCA`` class is used to conduct a spatial Multicriteria Analysis in order to prioritize areas of action for
    clean cooking access.

    The MCA model is based in the methods of the `Energy Access Explorer (EAE) <https://www.energyaccessexplorer.org/>`_
    and the `Clean Cooking Explorer (CCE) <https://cleancookingexplorer.org/>`_. It
    focuses on identifying potential areas where clean cooking can be quickly adopted, areas where markets for
    clean cooking technologies can be expanded or areas in need of financial assistance or lack of infrastructure.
    In brief, it identifies priority areas of action from the user perspective.

    .. note::
       The :class:`MCA` class inherits all functionalities from the :class:`DataProcessor` class.

    Parameters
    ----------
    **kwargs: dictionary of parameters
        Parameters from the :class:`DataProcessor` parent class.

    Attributes
    ----------
    demand_index
    supply_index
    clean_cooking_index
    assistance_need_index
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.demand_index = None
        self.supply_index = None
        self.clean_cooking_index = None
        self.assistance_need_index = None

    @property
    def demand_index(self) -> RasterLayer:
        """The Demand Index highlights the potential demand for clean cooking in different parts of the study area. It
        shows where demand is comparatively higher or lower.

        The demand index is generated by calling the :meth:`set_demand_index` method, which normalizes and weights all
        relevant demand datasets and combines them.

        See also
        --------
        set_demand_index
        supply_index
        set_supply_index
        clean_cooking_index
        set_clean_cooking_index
        assistance_need_index
        set_assistance_need_index
        """
        if self._demand_index is None:
            raise ValueError('No `demand_index` was found, please calculate a demand index by calling the '
                             '`set_demand_index()` method with the relevant list of `datasets`.')
        return self._demand_index

    @demand_index.setter
    def demand_index(self, raster):
        if isinstance(raster, RasterLayer):
            self._demand_index = raster
        elif raster is None:
            self._demand_index = None
        else:
            raise ValueError('The demand index needs to be of class `RasterLayer`, but {type(raster)} was provided.')

    @property
    def supply_index(self) -> RasterLayer:
        """The Supply Index highlights the potential for clean cooking supply in different parts of the study area. It
        shows where supply is comparatively better or worst.

        This index is generated by calling the :meth:`set_supply_index` method, which normalizes and weights all
        relevant demand datasets and combines them. The supply index can show where the supply potential is better
        for different types of stoves, e.g. biogas, LPG or electricity and Improved Cook Stoves (ICS), or where supply
        is more easily accessible.

        See also
        --------
        set_supply_index
        demand_index
        set_demand_index
        clean_cooking_index
        set_clean_cooking_index
        assistance_need_index
        set_assistance_need_index
        """
        if self._supply_index is None:
            raise ValueError('No `supply_index` was found, please calculate a supply index by calling the '
                             '`set_supply_index()` method with the relevant list of `datasets`.')
        return self._supply_index

    @supply_index.setter
    def supply_index(self, raster):
        if isinstance(raster, RasterLayer):
            self._supply_index = raster
        elif raster is None:
            self._supply_index = None
        else:
            raise ValueError(f'The supply index needs to be of class `RasterLayer`, but {type(raster)} was provided.')

    @property
    def clean_cooking_index(self) -> RasterLayer:
        """The Clean Cooking Index measures where demand and supply are simultaneously higher.

        This index is generated by calling the :meth:`set_clean_cooking_index` method, which produces an aggregated
        measure of the :attr:`demand_index` and the :attr:`supply_index`. Areas with high demand and high supply get
        a higher clean cooking index.

        See also
        --------
        set_clean_cooking_index
        demand_index
        set_demand_index
        supply_index
        set_supply_index
        assistance_need_index
        set_assistance_need_index
        """
        if self._clean_cooking_index is None:
            raise ValueError('No `clean_cooking_index` was found, please calculate a clean cooking index by calling '
                             'the `set_clean_cooking_index()` method with the relevant list of `datasets`.')
        return self._clean_cooking_index

    @clean_cooking_index.setter
    def clean_cooking_index(self, raster):
        if isinstance(raster, RasterLayer):
            self._clean_cooking_index = raster
        elif raster is None:
            self._clean_cooking_index = None
        else:
            raise ValueError('The clean cooking index needs to be of class `RasterLayer`, but {type(raster)} was '
                             'provided.')

    @property
    def assistance_need_index(self) -> RasterLayer:
        """The Assistance Need Index measures where demand and supply are simultaneously higher.

        This index is generated by calling the :meth:`set_assistance_need_index` method, which produces an aggregated
        measure selected demand and supply datasets. The index identifies areas where market assistance is needed the
        most, where the demand is high, but the ability to pay and access to supply may be low.

        See also
        --------
        set_clean_cooking_index
        demand_index
        set_demand_index
        supply_index
        set_supply_index
        assistance_need_index
        set_assistance_need_index
        """
        if self._assistance_need_index is None:
            raise ValueError('No `assistance_need_index` was found, please calculate an assistance need index by '
                             'calling the `get_assistance_need_index()` method with the relevant list of `datasets`.')
        return self._assistance_need_index

    @assistance_need_index.setter
    def assistance_need_index(self, raster):
        if isinstance(raster, RasterLayer):
            self._assistance_need_index = raster
        elif raster is None:
            self._assistance_need_index = None
        else:
            raise ValueError('The assistance need index needs to be of class `RasterLayer`.')

    @staticmethod
    def index(layers: dict[dict[str, Union[VectorLayer, RasterLayer]]]) -> np.ndarray:
        """Computes a standard index based on the ``layers`` provided.

        Parameters
        ----------
        layers: dictionary of dictionaries
            Dictionary containing the categories and their respective dictionaries of dataset names and
            :class:`VectorLayer` or :class:`RasterLayer` layers.

        Returns
        -------
        np.ndarray
            The weighted average of the :attr:`RasterLayer.normalized` datasets based on their
            defined :attr:`RasterLayer.weight`"""
        data = {}
        for k, i in layers.items():
            data.update(i)
        weights = []
        rasters = []
        for name, layer in data.items():
            rasters.append(layer.weight * layer.normalized.data)
            weights.append(layer.weight)

        return sum(rasters) / sum(weights)

    def _update_layers(self, datasets):
        datasets = self._get_layers(datasets)
        new_datasets = {}
        for key, items in datasets.items():
            new_datasets[key] = {}
            for name, item in items.items():
                layer = RasterLayer()
                layer.data = item.distance_raster.data.copy()
                layer.name = item.distance_raster.name
                layer.category = item.distance_raster.category
                layer.weight = item.weight
                layer.inverse = item.inverse
                layer.distance_limit = item.distance_limit
                layer.meta = dict(item.distance_raster.meta)
                new_datasets[key][name] = layer
        return new_datasets

    def get_index(self, datasets: dict[str, list[str]] = 'all',
                  buffer: bool = False, name: Optional[str] = None):
        """Computes a standard index based on the ``datasets`` provided.

        It calls the general :meth:`index` method with the provided ``datasets``, normalizes the results including or
        excluding areas defined by the buffer and returns a :class:`RasterLayer` with the computed data and the
        :attr:`base_layer` :class:`RasterLayer.meta` information.

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to use to compute the index.

            .. code-block::
                :caption: ``datasets`` example:

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        buffer: str, default ``False``
            Whether to buffer the areas outside the :attr:`RasterLayer.distance_limit`.
        name: str, optional
            Name used to create the :class:`RasterLayer`

        Returns
        -------
        :class:`RasterLayer`
            The weighted average of the :attr:`RasterLayer.normalized` datasets based on their
            defined :attr:`RasterLayer.weight`

        Examples
        --------
        Clean cooking potential index for Biomass ICS created for Nepal:

        >>> nepal.layers['Electricity']['Existing infra'].inverse = False
        >>> nepal.layers['OnStove']['LPG_cost_mean'].inverse = False
        >>> nepal.layers['Biomass']['Traveltime'].inverse = True
        >>> nepal.layers['Demographics']['Wealth'].inverse = True
        >>> nepal.layers['Demographics']['Population'].inverse = False
        >>> nepal.layers['OnStove']['maximum_net_benefit_per_household'].inverse = False
        >>> nepal.layers['OnStove']['available_biogas_mean'].inverse = True
        ...
        >>> nepal.layers['Electricity']['Existing infra'].distance_limit = None
        >>> nepal.layers['OnStove']['LPG_cost_mean'].distance_limit = None
        >>> nepal.layers['Biomass']['Traveltime'].distance_limit = None
        >>> nepal.layers['Demographics']['Wealth'].distance_limit = None
        >>> nepal.layers['Demographics']['Population'].distance_limit = None
        >>> nepal.layers['OnStove']['maximum_net_benefit_per_household'].distance_limit = None
        >>> nepal.layers['OnStove']['available_biogas_mean'].distance_limit = None
        ...
        >>> nepal.layers['Electricity']['Existing infra'].weight = 2.7
        >>> nepal.layers['OnStove']['LPG_cost_mean'].weight = 3.3
        >>> nepal.layers['Biomass']['Traveltime'].weight = 4.3
        >>> nepal.layers['Demographics']['Wealth'].weight = 4.6
        >>> nepal.layers['Demographics']['Population'].weight = 2
        >>> nepal.layers['OnStove']['maximum_net_benefit_per_household'].weight = 4.1
        >>> nepal.layers['OnStove']['available_biogas_mean'].weight = 3.3
        ...
        >>> biomass_ics_index = nepal.get_index(datasets={'Demographics': ['Population', 'Wealth'],
        ...                                               'Electricity': ['Existing infra'],
        ...                                               'Biomass': ['Traveltime'],
        ...                                               'OnStove': ['LPG_cost_mean',
        ...                                                           'maximum_net_benefit_per_household',
        ...                                                           'available_biogas_mean']},
        ...                                     buffer=True, name='Biomass ICS T3')

        Plotting this index produces the following output:

        **Biomass ICS clean cooking potential index created with OnStove**

        .. figure:: ../images/clean_cooking_index.png
           :width: 700
           :alt: Clean cooking potential index created with OnStove
           :align: center
        """
        datasets = self._update_layers(datasets)
        self.normalize_rasters(datasets=datasets, buffer=buffer)
        layer = RasterLayer(normalization='MinMax')
        layer.data = self.index(datasets)
        layer.meta = self.base_layer.meta
        layer.normalize(buffer=buffer)
        layer.normalized.name = name
        return layer.normalized

    def set_demand_index(self, datasets: dict[str, list[str]] = 'all', buffer: bool = False):
        """Computes the :attr:`demand_index` based on the ``datasets`` provided.

        It calls the :meth:`get_index` method with the provided ``datasets``, which normalizes the results including or
        excluding areas defined by the buffer and returns a :class:`RasterLayer` with the computed data and the
        :attr:`base_layer` :class:`RasterLayer.meta` information. The output :class:`RasterLayer` is saved in the
        :attr:`demand_index`attribute.

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to use to compute the index.

            .. code-block::
                :caption: ``datasets`` example:

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        buffer: str, default ``False``
            Whether to buffer the areas outside the :attr:`RasterLayer.distance_limit`.
        """
        self.demand_index = self.get_index(datasets=datasets, buffer=buffer, name='Demand Index')

    def set_supply_index(self, datasets: dict[str, list[str]] = 'all', buffer: bool = False):
        """Computes the :attr:`supply_index` based on the ``datasets`` provided.

        It calls the :meth:`get_index` method with the provided ``datasets``, which normalizes the results including or
        excluding areas defined by the buffer and returns a :class:`RasterLayer` with the computed data and the
        :attr:`base_layer` :class:`RasterLayer.meta` information. The output :class:`RasterLayer` is saved in the
        :attr:`supply_index`attribute.

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to use to compute the index.

            .. code-block::
                :caption: ``datasets`` example:

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        buffer: str, default ``False``
            Whether to buffer the areas outside the :attr:`RasterLayer.distance_limit`."""
        self.supply_index = self.get_index(datasets=datasets, buffer=buffer, name='Supply Index')

    def set_clean_cooking_index(self, demand_weight: float = 1, supply_weight: float = 1, buffer: bool = False):
        """Computes the :attr:`clean_cooking_index` using the :attr:`demand_index` and the :attr:`supply_index`.

        It computes the weighted average of the :attr:`demand_index` and the :attr:`supply_index` based on the
        provided ``demand_weight`` and ``supply_weight``.

        Parameters
        ----------
        demand_weight: float, default 1
            Value used to weigh the :attr:`demand_index` dataset.
        supply_weight: float, default 1
            Value used to weigh the :attr:`supply_index` dataset.
        buffer: str, default ``False``
            Whether to buffer the areas outside the :attr:`RasterLayer.distance_limit`."""
        layer = RasterLayer(normalization='MinMax')
        layer.data = (demand_weight * self.demand_index.data + supply_weight * self.supply_index.data) / \
                     (demand_weight + supply_weight)
        layer.meta = self.base_layer.meta
        layer.normalize(buffer=buffer)
        layer.normalized.name = 'Clean Cooking Potential Index'
        self.clean_cooking_index = layer.normalized

    def set_assistance_need_index(self, datasets: dict[str, list[str]] = 'all', buffer: bool = False):
        """Computes the :attr:`assistance_need_index` based on the ``datasets`` provided.

        It calls the :meth:`get_index` method with the provided ``datasets``, which normalizes the results including or
        excluding areas defined by the buffer and returns a :class:`RasterLayer` with the computed data and the
        :attr:`base_layer` :class:`RasterLayer.meta` information. The output :class:`RasterLayer` is saved in the
        :attr:`assistance_need_index` attribute.

        Parameters
        ----------
        datasets: dictionary of ``category``-``list of layer names`` pairs, default 'all'
            Specifies which dataset(s) to use to compute the index.

            .. code-block::
                :caption: ``datasets`` example:

                datasets={'category_1': ['layer_1', 'layer_2'],
                          'category_2': [...]}

        buffer: str, default ``False``
            Whether to buffer the areas outside the :attr:`RasterLayer.distance_limit`."""
        self.assistance_need_index = self.get_index(datasets=datasets, buffer=buffer, name='Assistance need index')

    @staticmethod
    def _autopct_format(values):
        def my_format(pct):
            total = sum(values)
            val = int(round(pct * total / 100.0))
            return '{v:d}'.format(v=val) if (val / total) > 0.01 else ''

        return my_format

    def plot_share(self, index: str ='clean cooking potential index',
                   layer: tuple[str, str] = ('demand', 'population'),
                   title: str = 'Clean Cooking Potential Index',
                   output_file: Optional[str] = None):
        """Creates a pie chart showing five different classes of the index categorized from low to high.

        Parameters
        ----------
        index: str, default ``clean cooking potential index``
            Index to plot the share for.
        layer: tuple of two str pairs, ``('demand', 'population')``
            Category and layer name for the layer to use to calculate the shares. If ``('demand', 'population')``
            then the population shares falling on each of the five categories is shown in the pie chart.
        title: str, default ``'Clean Cooking Potential Index'``
            Title of the plot.
        output_file: str, optional
            File name used to save the plot into the :attr:`output_directory`. If ``None``, then the plot is not saved,
            only returned

        Returns
        -------
        matplotlib.axes.Axes
            The axes of the figure.
        """
        levels = []
        if index.lower() in 'clean cooking potential index':
            data = self.clean_cooking_index.data
        elif index.lower() in 'assistance need index':
            data = self.assistance_need_index.data
        elif index.lower() in 'supply index':
            data = self.supply_index.data

        for level in [0.2, 0.4, 0.6, 0.8, 1]:
            levels.append(np.where(
                (data >= (level - 0.2)) & (data < level)))

        share = []
        for level in levels:
            value = np.nansum(self.layers[layer[0]][layer[1]].data[level])
            if np.isnan(value):
                value = 0
            share.append(value)
        share.reverse()

        cmap = cm.get_cmap('magma_r', 5)

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(share,
               autopct=self._autopct_format(np.array(share) / 1000),
               pctdistance=1.2, textprops={'fontsize': 16},
               startangle=140,
               colors=cmap.colors)
        ax.legend(title='',
                  title_fontsize=16,
                  labels=['High', '', 'Medium', '', 'Low'],
                  bbox_to_anchor=(1.05, 0.8), borderaxespad=0.,
                  prop={'size': 16})
        ax.set_title(f'{title}\n(thousands)', loc='left', fontsize=18)

        if output_file:
            plt.savefig(os.path.join(self.output_directory, output_file),
                        dpi=150, bbox_inches='tight')
        return ax


class OnStove(DataProcessor):
    """The ``OnStove`` class is used to perform a geospatial cost-benefit analysis on clean cooking access.

    OnStove determines the net-benefits of cooking with different stoves across an area with regards to capital, fuel,
    and operation and maintenance costs, as well as benefits from reduced morbidity, reduced mortality, time saved and
    emissions avoided. The model identifies the stove that can provide cooking in each settlement achieving the highest
    net-benefit.

    .. note::
       The ``OnStove`` class inherits all functionalities from the :class:`DataProcessor` class.

    Parameters
    ----------
    project_crs: pyproj.CRS or int, optional
        See the :class:`DataProcessor` class for details.
    cell_size: float, optional
        See the :class:`DataProcessor` class for details.
    output_directory: str, default 'output'
        A folder path where to save the output datasets.

    Attributes
    ----------
    gdf: gpd.GeoDataFrame
        GeoDataFrame containing the georeferenced information for every populated square kilometer of the study area.
        This attribute gets created when calling the :meth:`population_to_dataframe` method.
    rows: np.ndarray
        Array containing the row indexes of each row of the :attr:`gdf` in relation to the spatial grid of the data.
        Indicates the horizontal position of each data point.
    cols: np.ndarray
        Array containing the column indexes of each row of the :attr:`gdf` in relation to spatial grid of the data.
        Indicates the vertical position of each data point.
    specs: dict
        Dictionary containing the socio-economic information of the study area. It gets created when reading the
        `scenario file <https://onstove-documentation.readthedocs.io/en/latest/onstove_tool.html#socio-economic-data>`_
        using the :meth:`read_scenario_data` method.
    techs: dict of dict
        Dictionary containing the technology names and classes. It gets created when reading the
        `technology file <https://onstove-documentation.readthedocs.io/en/latest/onstove_tool.html#techno-economic-data>`_
        using the :meth:`read_tech_data` method.
    base_fuel: Technology
        :class:`Technology` class containing information on the current technologies used in the study area. It gets
        created using information from the :attr:`techs` and when the :meth:`set_base_fuel` method gets called.
    energy_per_meal: float
        Average energy required for cooking a standard meal (MJ).
    gwp: dict
        Dictionary containing values of Global Warming Potential (GWP) of relevant pollutants. Default values are for
        100 year potential: ``{'co2': 1, 'ch4': 25, 'n2o': 298, 'co': 2, 'bc': 900, 'oc': -46}``.
    clean_cooking_access_u: float
        Percentage of clean cooking acces in urban settlements.
    clean_cooking_access_r: float
        Percentage of clean cooking acces in rural settlements.
    """

    normalize = Processes.normalize

    def __init__(self, project_crs: Optional[Union['pyproj.CRS', int]] = 3395,
                 cell_size: float = (1000,1000), output_directory: str = '.'):
        """
        Initializes the class and sets an empty layers dictionaries.
        """
        super().__init__(project_crs, cell_size, output_directory)
        self.rows = None
        self.cols = None
        self.techs = {}
        self.base_fuel = None
        self.base_fuel_pool_only = None
        self.base_fuel_pool = []
        self.base_fuel_weights = None
        self.i = {}
        self.energy_per_meal = 3.64  # MJ
        self.gwp = {'co2': 1, 'ch4': 25, 'n2o': 298, 'co': 2, 'bc': 900, 'oc': -46}
        self.clean_cooking_access_u = None
        self.clean_cooking_access_r = None
        self.electrified_weight = None
        self.tech_separator = 'and'

        self.specs = {'startyear': 2020, 'endyear': 2020,
                      'endyeartarget': 1.0, 'mealsperday': 3.0, 'infraweight': 1.0,
                      'ntlweight': 1.0, 'popweight': 1.0,'discountrate': 0.03,
                      'healthspilloversparameter': 0.112,
                      'wcosts': 1.0, 'wenvironment': 1.0, 'whealth': 1.0,
                      'wspillovers': 1.0, 'wtime': 1.0}

        self.gdf = gpd.GeoDataFrame()

    def read_scenario_data(self, path_to_config: str, delimiter=','):
        """Reads the scenario data into a dictionary.

        The scenario data (specifically the `Param` and `Value` columns)
        are saved in a :attr:`specs` attribute of the OnStove class which is called with `model.specs` (model is substituted
        for the name that you gave the model instance). The attribute is in the form of a dictionary where the keys are
        the names given in the `Param` and the value is taken from the `Value`. See
        `example <https://onstove-documentation.readthedocs.io/en/latest/onstove_tool.html#socio-economic-data>`_.
        """
        config = {}
        with open(path_to_config, 'r') as csvfile:
            reader = DictReader(csvfile, delimiter=delimiter)
            config_file = list(reader)
            for row in config_file:
                if row['Value'] is not None:
                    param = row['Param'].replace('_', '').replace(' ', '').lower()
                    if row['data_type'] == 'int':
                        config[param] = int(row['Value'])
                    elif row['data_type'] == 'float':
                        config[param] = float(row['Value'])
                    elif row['data_type'] == 'string':
                        config[param] = str(row['Value'])
                    elif row['data_type'] == 'bool':
                        config[param] = str(row['Value']).lower() in ['true', 't', 'yes', 'y', '1']
                    else:
                        raise ValueError("Config file data type not recognised.")

        self.specs.update(config)
        self._check_scenario_data()

    def _check_scenario_data(self):
        """This function checks goes through all rows without default values needed in the socio-economic specification
        file to check whether they are included or not. If they are included nothing happens, otherwise a ValueError will
        be raised.
        """

        self._replace_dict = {
            'startyear': 'start_year',
            'endyear': 'end_year',
            'endyeartarget': 'end_year_target',
            'mealsperday': 'meals_per_day',
            'infraweight': 'infra_weight',
            'ntlweight': 'ntl_weight',
            'popweight': 'pop_weight',
            'discountrate': 'discount_rate',
            'healthspilloversparameter': 'health_spillovers_parameter',
            'wcosts': 'w_costs',
            'wenvironment': 'w_environment',
            'whealth': 'w_health',
            'wspillovers': 'w_spillovers',
            'wtime': 'w_time',
            'countryname': 'country_name',
            'countrycode': 'country_code',
            'populationstartyear': 'population_start_year',
            'populationendyear': 'population_end_year',
            'urbanstart': 'urban_start',
            'urbanend': 'urban_end',
            'elecrate': 'elec_rate',
            'ruralelecrate': 'rural_elec_rate',
            'urbanelecrate': 'urban_elec_rate',
            'mortcopd': 'mort_copd',
            'mortihd': 'mort_ihd',
            'mortlc': 'mort_lc',
            'mortalri': 'mort_alri',
            'morbcopd': 'morb_copd',
            'morbihd': 'morb_ihd',
            'morblc': 'morb_lc',
            'morbalri': 'morb_alri',
            'ruralhhsize': 'rural_hh_size',
            'urbanhhsize': 'urban_hh_size',
            'mortstroke': 'mort_stroke',
            'morbstroke': 'morb_stroke',
            'coialri': 'coi_alri',
            'coicopd': 'coi_copd',
            'coiihd': 'coi_ihd',
            'coilc': 'coi_lc',
            'coistroke': 'coi_stroke',
            'fnrbrural': 'fnrb_rural',
            'fnrburban': 'fnrb_urban',
            'vsl': 'vsl',
            'costofcarbonemissions': 'cost_of_carbon_emissions',
            'minimumwage': 'minimum_wage'}

        self.specs = {self._replace_dict.get(k, k): v for k, v in self.specs.copy().items()}

    def _techshare_sumtoone(self, share_type):
        """
        Checks if the sum of shares in the technology dictionary is 1.0. 
        If it is not, it will adjust the shares to make the sum 1.0.

        The function uses the dictionary of technology classes to do this. 

        Returns
        -------
        If the sum of technology shares in rural and / or urban areas is not equal to 1, then 
        the function prints a message to the user and the adjusted technology shares.
        """

        rural_attr = f"{share_type}_share_rural"
        urban_attr = f"{share_type}_share_urban"

        sharesumrural = sum(getattr(item, rural_attr, 0) for item in self.techs.values())

        if sharesumrural != 1:
            for item in self.techs.values():
                setattr(item, rural_attr, getattr(item, rural_attr, 0) / sharesumrural)
            print("")
            print("The sum of rural technology shares you provided in the tech specs does not equal 1.0.\n"
                  "The shares have been adjusted to make the sum 1.0 as follows.\n"
                  "If you are not satisfied then please adjust the shares to your liking manually in the tech specs file:")
            for name,tech in self.techs.items():
                if getattr(tech, rural_attr) > 0:
                    print('     ', '-', name, f"{getattr(tech, rural_attr) * 100:,.3f}", "%")
            print("")

        sharesumurban = sum(getattr(item, urban_attr, 0) for item in self.techs.values())

        if sharesumurban != 1:
            for item in self.techs.values():
                setattr(item, urban_attr, getattr(item, urban_attr, 0) / sharesumurban)
            print("")
            print("The sum of urban technology shares you provided in the tech specs does not equal 1.0.\n"
                  "The shares have been adjusted to make the sum 1.0 as follows.\n"
                  "If you are not satisfied then please adjust the shares to your liking manually in the tech specs file:")
            for name, tech in self.techs.items():
                if getattr(tech, urban_attr) > 0:
                    print('     ', '-', name, f"{getattr(tech, urban_attr) * 100:,.3f}", "%")
            print("")

    def _ecooking_adjustment(self, share_type):
        """
        Checks whether the share of the population cooking with electricity
        is higher than the electrification rate in either rural and/or urban areas. If it is higher in rural 
        and / or urban areas, then the share of the population cooking with electricity is made equal 
        to the electrification rate. The leftover share of population is then reallocated across dirty fuels
        proportionally. 

        The function uses the social specs and dictionary of technology classes to do this.

        Returns
        -------
        If the share of the population cooking with electricity is higher than the electrification rate
        in either rural or urban areas, then the function prints a message to user and the adjusted technology shares
        """

        rural_attr = f"{share_type}_share_rural"
        urban_attr = f"{share_type}_share_urban"

        urban = self.gdf['IsUrban'] > 20
        rural_access = self.gdf.loc[~urban, 'Elec_pop_calib'].sum() / self.gdf.loc[~urban, 'Calibrated_pop'].sum()

        if rural_access < getattr(self.techs["Electricity"], rural_attr):
            rural_difference = getattr(self.techs["Electricity"], rural_attr) - rural_access
            setattr(self.techs["Electricity"], rural_attr, rural_access)

            ruralsum_shares = 0
            for name, tech in self.techs.items():
                if share_type == 'current' and not tech.is_clean:
                    ruralsum_shares += getattr(tech, rural_attr)
                elif share_type == 'future' and getattr(tech, rural_attr, 0) > 0:
                    ruralsum_shares += getattr(tech, rural_attr)

            for name, tech in self.techs.items():
                if share_type == 'current' and not tech.is_clean:
                    new_share = (getattr(tech, rural_attr) / ruralsum_shares) * rural_difference
                    setattr(tech, rural_attr, getattr(tech, rural_attr) + new_share)
                elif share_type == 'future' and getattr(tech, rural_attr, 0) > 0:
                    new_share = (getattr(tech, rural_attr) / ruralsum_shares) * rural_difference
                    setattr(tech, rural_attr, getattr(tech, rural_attr) + new_share)
            
            print("The rural electrification rate you provided in the tech specs is less \
                \nthan the share of the population cooking with electricity. \
                \nThe share of the population cooking with electricity has been made equal to the rural electrification rate. \
                \nThe remaining population share has been reallocated proportionally to dirty fuels.\
                \nIf you are not satisfied then please adjust the rural electrification rate or tech shares accordingly in the specs.")

            for name, tech in self.techs.items():
                print(name, getattr(tech, rural_attr))

        urban_access = self.gdf.loc[urban, 'Elec_pop_calib'].sum() / self.gdf.loc[urban, 'Calibrated_pop'].sum()

        if urban_access < getattr(self.techs["Electricity"], urban_attr):
            urban_difference = getattr(self.techs["Electricity"], urban_attr) - urban_access
            setattr(self.techs["Electricity"], urban_attr, urban_access)

            urbansum_shares = 0
            for name, tech in self.techs.items():
                if share_type == 'current' and not tech.is_clean:
                    urbansum_shares += getattr(tech, urban_attr)
                elif share_type == 'future' and getattr(tech, urban_attr, 0) > 0:
                    urbansum_shares += getattr(tech, urban_attr)

            for name, tech in self.techs.items():
                if share_type == 'current' and not tech.is_clean:
                    new_share = (getattr(tech, urban_attr) / urbansum_shares) * urban_difference
                    setattr(tech, urban_attr, getattr(tech, urban_attr) + new_share)
                elif share_type == 'future' and getattr(tech, urban_attr, 0) > 0:
                    new_share = (getattr(tech, urban_attr) / urbansum_shares) * urban_difference
                    setattr(tech, urban_attr, getattr(tech, urban_attr) + new_share)

            print("The urban electrification rate you provided in the tech specs is less \
                \nthan the share of the population cooking with electricity. \
                \nThe share of the population cooking with electricity has been made equal to the urban electrification rate. \
                \nThe remaining population share has been reallocated proportionally to dirty fuels.\
                \nIf you are not satisfied then please adjust the rural electrificaiton rate or tech shares accordingly in the specs.")

            for name, tech in self.techs.items():
                print(name, getattr(tech, urban_attr))

    def _biogas_adjustment(self, share_type):
        """
        Checks whether the share of the population cooking with biogas entered in the tech specs
        is higher than what OnStove predicts is feasible given biogas availability. If it is higher, then the share of the population cooking 
        with biogas is made equal to the predicted feasible share. The leftover share of population is then 
        reallocated across dirty fuels proportionally. 
        
        The function uses the social specs and dictionary of technology classes to do this.
        
        Returns
        -------
        If the share of the population cooking with biogas is higher than the feasible share predicted by
        OnStove, then the function prints a message to user and the adjusted technology shares    
        """

        biogas_calcshare = sum((self.techs["Biogas"].households * self.specs["rural_hh_size"]))/((1-self.specs["urban_start"]) * self.specs["population_start_year"])

        rural_attr = f"{share_type}_share_rural"

        if getattr(self.techs["Biogas"], rural_attr,0) > biogas_calcshare:
            difference = getattr(self.techs["Biogas"], rural_attr,0) - biogas_calcshare
            setattr(self.techs["Biogas"], rural_attr, biogas_calcshare)

            ruralsum_shares = 0
            for name, tech in self.techs.items():
                if share_type == 'current' and not tech.is_clean:
                    ruralsum_shares += getattr(tech, rural_attr,0)
                elif share_type == 'future' and getattr(tech, rural_attr,0) > 0:
                    ruralsum_shares += getattr(tech, rural_attr,0)

            for name, tech in self.techs.items():
                if share_type == 'current' and not tech.is_clean:
                    new_share = (getattr(tech, rural_attr,0) / ruralsum_shares) * difference
                    setattr(tech, rural_attr, getattr(tech, rural_attr,0) + new_share)
                elif share_type == 'future' and getattr(tech, rural_attr, 0) > 0:
                    new_share = (getattr(tech, rural_attr,0) / ruralsum_shares) * difference
                    setattr(tech, rural_attr, getattr(tech, rural_attr,0) + new_share)

            print("The calculated share of the population that can cook with biogas based upon the biogas availability GIS data is smaller than \
                \nthe share of the population cooking with biogas you entered. \
                \nThe share of the population cooking with biogas has been made equal to the calculated share based upon biogas availability. \
                \nThe remaining population share has been reallocated proportionally to dirty fuels.\
                \nIf you are not satisfied then please adjust the GIS data or tech shares accordingly in the tech specs.")

            for name, tech in self.techs.items():
                print('     ', '-', name, f"{getattr(tech, rural_attr, 0) * 100:,.3f}", "%")

    def _pop_tech(self):
        """
        Calculates the number of people cooking with each fuel in rural and urban areas
        based upon the technology shares and population in rural and urban areas. These values are then added
        as an attributed to each cooking technology in the dictionary of cooking technology classes. 

        The function uses the social specs and dictionary of technology classes to do this.   
        """
        isurban = self.gdf["IsUrban"] > 20
        for name, tech in self.techs.items():
            tech.population_cooking_rural = tech.current_share_rural * self.gdf.loc[~isurban, 'Calibrated_pop'].sum()
            tech.population_cooking_urban = tech.current_share_urban * self.gdf.loc[isurban, 'Calibrated_pop'].sum()
    
    def _techshare_allocation(self, tech_dict):
        """
        Calculates the baseline population cooking with each technology in each urban and rural square kilometer.
        The function takes a stepwise approach to allocating population to each cooking technology:
    
        1. Allocates the population cooking with electricity in each cell based upon the population with access
        to electricity. 
        2. Allocates the population cooking with biogas in each rural cell based upon whether or not there is
        biogas potential. 
        3. Allocates the remaining population proprotionally to other cooking technologies in rural & urban cells.
        
        The number of people cooking with each technology in each urban and rural square km is added as an attribute to 
        each technology class.

        Parameters
        ---------
        tech_dict: Dictionary
        The dictionary of technology classses

        The function uses the dictionary of technology classes, including biogas collection time, and main GeoDataFrame to do this.
        """
        #allocate population in each urban cell to electricity
        isurban = self.gdf["IsUrban"] > 20
        urban_factor = tech_dict["Electricity"].population_cooking_urban / sum(isurban * self.gdf["Elec_pop_calib"])
        tech_dict["Electricity"].pop_sqkm = (isurban) * (self.gdf["Elec_pop_calib"] * urban_factor)

        # allocate population in each rural cell to electricity
        rural_factor = np.divide(tech_dict["Electricity"].population_cooking_rural,
                                 sum(~isurban * self.gdf["Elec_pop_calib"]),
                                 out=np.zeros_like(tech_dict["Electricity"].population_cooking_rural),
                                 where=sum(~isurban * self.gdf["Elec_pop_calib"]) != 0)
        # rural_factor = tech_dict["Electricity"].population_cooking_rural / sum(~isurban * self.gdf["Elec_pop_calib"])
        tech_dict["Electricity"].pop_sqkm.loc[~isurban] = (self.gdf["Elec_pop_calib"] * rural_factor)

        #create series for biogas same size as dataframe with zeros 
        tech_dict["Biogas"].pop_sqkm = pd.Series(np.zeros(self.gdf.shape[0]))

        #allocate remaining population to biogas in rural areas where there's potential
        biogas_factor = tech_dict["Biogas"].population_cooking_rural / (self.gdf["Calibrated_pop"].loc[~np.isnan(tech_dict["Biogas"].time_of_collection) & ~isurban].sum())
        tech_dict["Biogas"].pop_sqkm.loc[(~isurban) & (~np.isnan(tech_dict["Biogas"].time_of_collection))] = self.gdf["Calibrated_pop"] * biogas_factor
        pop_diff = (tech_dict["Biogas"].pop_sqkm + tech_dict["Electricity"].pop_sqkm) > self.gdf["Calibrated_pop"]
        tech_dict["Biogas"].pop_sqkm.loc[pop_diff] = self.gdf["Calibrated_pop"] - tech_dict["Electricity"].pop_sqkm

        #allocate remaining population proportionally to techs other than biogas and electricity 
        remaining_share = 0
        for name, tech in tech_dict.items():
            if (name != "Biogas") & (name != "Electricity"):
                remaining_share += tech.current_share_rural
        remaining_pop = self.gdf.loc[~isurban, "Calibrated_pop"] - (tech_dict["Biogas"].pop_sqkm.loc[~isurban] + tech_dict["Electricity"].pop_sqkm.loc[~isurban])
        for name, tech in tech_dict.items():
            if (name != "Biogas") & (name != "Electricity"):
                tech.pop_sqkm = pd.Series(np.zeros(self.gdf.shape[0]))
                tech.pop_sqkm.loc[~isurban] = remaining_pop * tech.current_share_rural / remaining_share  # move excess population cooking with technologies other than electricity and biogas to biogas
        adjust_cells = np.ones(self.gdf.shape[0], dtype=int)
        for name, tech in tech_dict.items():
            if name != "Electricity":
                adjust_cells &= (tech.pop_sqkm > 0)
        for name, tech in tech_dict.items():
            if (name != "Electricity") & (name != "Biogas"):
                tech_remainingpop = sum(tech.pop_sqkm.loc[~isurban]) - tech.population_cooking_rural
                if (tech_remainingpop > 0) & (adjust_cells.sum() > 0):
                    tech.tech_remainingpop = tech_remainingpop
                    remove_pop = sum(tech.pop_sqkm.loc[(~isurban) & (adjust_cells)])
                    share_allocate = tech_remainingpop / remove_pop
                    tech_dict["Biogas"].pop_sqkm.loc[(~isurban) & (adjust_cells)] += tech.pop_sqkm.loc[(~isurban) & (adjust_cells)] * share_allocate
                    tech.pop_sqkm.loc[(~isurban) & (adjust_cells)] *= (1 - share_allocate)
        #allocate urban population to technologies 
        for name, tech in tech_dict.items():
            if (name != "Biogas") & (name != "Electricity"):
                tech.pop_sqkm.loc[isurban] = 0 
        remaining_urbshare = 0
        for name, tech in tech_dict.items():
            if (name != "Biogas") & (name != "Electricity"):
                remaining_urbshare += tech.current_share_urban
        remaining_urbpop = self.gdf["Calibrated_pop"].loc[isurban] - tech_dict["Electricity"].pop_sqkm.loc[isurban]
        for name, tech in tech_dict.items():
            if (name != "Biogas") & (name != "Electricity"):
                tech.pop_sqkm.loc[isurban] = remaining_urbpop * tech.current_share_urban / remaining_urbshare
            tech.pop_sqkm = tech.pop_sqkm / self.gdf["Calibrated_pop"]
        
    _BASE_YEAR_SHARE_SOURCES = ('auto', 'rasters', 'tech_specs')

    @classmethod
    def _check_base_year_shares(cls, source: str):
        """Rejects an unusable ``base_year_shares`` value before any work is done on its behalf.

        Called at the top of :meth:`run` and :meth:`set_base_fuel` as well as in
        :meth:`_allocate_base_year_shares`, so that a misspelled value costs nothing rather than the whole
        base year preamble, and is not silently accepted on the single base fuel branch that never reaches
        the allocation.
        """
        if source not in cls._BASE_YEAR_SHARE_SOURCES:
            raise ValueError(f"base_year_shares must be one of {cls._BASE_YEAR_SHARE_SOURCES}, "
                             f"got {source!r}.")

    def _allocate_base_year_shares(self, base_fuels: dict, source: str = 'auto') -> str:
        """Decides where the base year stove shares come from and puts them in place.

        Base year adoption per settlement lives in the ``pop_sqkm`` attribute of each technology. It is
        either set by the caller before the run, from spatially explicit data such as survey derived
        rasters, or derived from the ``current_share_urban`` and ``current_share_rural`` values of the
        tech specs by :meth:`_techshare_allocation`. The two cannot be mixed: :meth:`_techshare_allocation`
        rewrites ``pop_sqkm`` on every stove so that the shares still sum to one in every settlement.

        Parameters
        ----------
        base_fuels: dict
            The base year stoves, keyed by :attr:`Technology.name`.
        source: str, default 'auto'
            ``'rasters'`` to use the ``pop_sqkm`` values already set, ``'tech_specs'`` to derive them from
            the tech specs, or ``'auto'`` to use the pre-set values when every stove has them and the tech
            specs otherwise.

        Returns
        -------
        The source actually used, either ``'rasters'`` or ``'tech_specs'``.

        Raises
        ------
        ValueError
            If ``source`` is not one of the three accepted values; if ``'rasters'`` is asked for and any
            stove lacks ``pop_sqkm``; or if the tech specs are to be used and ``base_fuels`` does not hold
            both ``'Biogas'`` and ``'Electricity'``, which :meth:`_techshare_allocation` requires.

        See also
        --------
        set_base_fuel
        _techshare_allocation
        """
        self._check_base_year_shares(source)

        missing = sorted(name for name, tech in base_fuels.items()
                         if getattr(tech, 'pop_sqkm', None) is None)

        if source == 'rasters':
            if missing:
                raise ValueError(
                    "base_year_shares='rasters' needs pop_sqkm set on every base year stove, but it is "
                    "missing on: " + ", ".join(missing) + ". Set it before the run, or use "
                    "base_year_shares='tech_specs' to derive the shares from the tech specs.")
            used = 'rasters'
        elif source == 'tech_specs':
            used = 'tech_specs'
        else:
            used = 'tech_specs' if missing else 'rasters'
            # A partial state is almost always a mistake, and filling in only the gaps would leave the
            # shares not summing to one, so the tech specs take over for every stove rather than some.
            if missing and len(missing) < len(base_fuels):
                print(f'[{self.specs["country_name"]}] pop_sqkm is set on only '
                      f'{len(base_fuels) - len(missing)} of {len(base_fuels)} base year stoves '
                      f'({", ".join(missing)} missing), so the shares are taken from the tech specs for '
                      f'every stove and the pre-set values are discarded.')

        if used == 'tech_specs':
            # _techshare_allocation indexes these two by name before anything else, so a model without
            # them fails here with a readable message rather than with a KeyError deep inside it.
            required = [name for name in ('Biogas', 'Electricity') if name not in base_fuels]
            if required:
                raise ValueError(
                    "Deriving the base year shares from the tech specs needs " + " and ".join(required) +
                    " among the base year stoves, because _techshare_allocation allocates to them first. "
                    "Add them, or set pop_sqkm on every stove and use base_year_shares='rasters'.")
            self._techshare_allocation(base_fuels)

        print(f'[{self.specs["country_name"]}] Base year stove shares taken from '
              + ('the tech specs' if used == 'tech_specs' else 'the pop_sqkm values already set'))
        return used

    def set_base_fuel(self, techs: list = None, displaceable_only: bool = True,
                      displaceable: list = None, base_year_shares: str = 'auto'):
        """Defines the base fuel properties according to the technologies currently used in the study area.

        The user can either set `is_base = True` to a subclass of the technology class (e.g. biogas or LPG).
        This would then assume that everyone in the study area use said technology currently. If no `is_base = True` is
        given the base fuel stoves are calculated using the `current_share_urban` and `current_share_rural` attributes
        of each subclass.

        Once the current share of each technology in the base year is determined, the current situation is determined
        in regard to costs, carbon emissions and health related emissions.

        Every benefit and cost is measured against this composite, so it decides what a household is assumed to
        have come from. Weighting it by every base year stove answers "how does this stove compare with the
        settlement average", but the people who actually move are not drawn from the settlement average necessarily.

        With ``displaceable_only`` the composite is built from the displaceable stoves alone and renormalised,
        so the reference is what the people who move were really cooking with. Settlements with no displaceable
        population fall back to the all-stove weighting, since nothing can switch there in any case.

        :meth:`_retain_current_shares` floors each in-target stove at its base year share, so nobody is ever
        moved off electricity, LPG, solar or biogas. A household can only have come from a stove the
        optimization is able to empty.

        Parameters
        ----------
        techs: list, optional
            Technologies to consider as the base year mix. Defaults to all of :attr:`techs`.
        displaceable_only: bool, default True
            Whether to build the composite from the displaceable stoves alone. Pass ``False`` to weight it by
            every base year stove, which is the behaviour of earlier versions.
        displaceable: list, optional
            Names of the stoves the optimization is able to empty. Defaults to the base year stoves carrying
            ``in_target = False``. Stoves left out of the run entirely must be named here (or given
            ``in_target = False``), otherwise they are treated as retained and pollute the reference.
        base_year_shares: str, default 'auto'
            Where the base year adoption of each stove comes from. ``'rasters'`` uses the ``pop_sqkm``
            values already set on the technologies, ``'tech_specs'`` derives them from
            ``current_share_urban`` and ``current_share_rural``, and ``'auto'`` uses the pre-set values
            when every stove has them and the tech specs otherwise. See
            :meth:`_allocate_base_year_shares`. It has no effect when there is exactly one base year
            stove, because that case needs no allocation and returns before the shares are read.

        Notes
        -----
        :meth:`_switching_share` is paired with this choice and reads
        :attr:`base_fuel_pool_only` to match it. The two have to move together: the all-stove composite
        is diluted by each stove's own base year share and needs dividing back out, while the displaceable
        composite is not and does not. Applying one without the other double counts or under counts the
        benefit of every switch.

        See also
        --------
        Technology.discounted_inv
        LPG.transportation_cost
        Technology.total_time
        Biogas.required_energy_hh
        Technology.health_parameters
        Technology.discount_fuel_cost
        _switching_share
        """
        self._check_base_year_shares(base_year_shares)
        if techs is None:
            techs = list(self.techs.values())
        base_fuels = {}
        for tech in techs:
            share = tech.current_share_rural + tech.current_share_urban
            if (share >= 0) or tech.is_base:
                tech.is_base = True
                base_fuels[tech.name] = tech
        if len(base_fuels) == 1:
            # basefuel composite is the same as the only stove included
            self.base_fuel_pool_only = pd.Series(False, index=self.gdf.index)
            self.base_fuel = copy(list(base_fuels.values())[0])
            self.base_fuel.carb(self)
            self.base_fuel.total_time(self)
            self.base_fuel.required_energy(self)
            self.base_fuel.adjusted_pm25()
            self.base_fuel.health_parameters(self)
            if isinstance(self.base_fuel, LPG):
                self.base_fuel.transportation_cost(self)
            self.base_fuel.inv_cost = pd.Series([self.base_fuel.inv_cost] * self.gdf.shape[0],
                                                index=self.gdf.index)
            self.base_fuel.om_cost = pd.Series([self.base_fuel.om_cost] * self.gdf.shape[0],
                                               index=self.gdf.index)
        else:
            if len(base_fuels) == 0:
                base_fuels = self.techs
            base_fuel = Technology(name='Base fuel')
            base_fuel.carbon = 0
            base_fuel.total_time_yr = 0

            self._techshare_sumtoone("current")
            self._ecooking_adjustment("current")
            base_fuels["Biogas"].total_time(self)
            required_energy_hh = base_fuels["Biogas"].required_energy_hh(self)
            factor = self.gdf['biogas_energy'] / (required_energy_hh * self.gdf['Households'])
            factor[factor > 1] = 1
            base_fuels["Biogas"].factor = factor
            base_fuels["Biogas"].households = self.gdf['Households'] * factor
            self._biogas_adjustment("current")
            self._pop_tech()
            self._allocate_base_year_shares(base_fuels, base_year_shares)

            self.get_clean_cooking_access(base_fuels=base_fuels)

            # What each stove contributes to the composite. The base year adoption unless the reference is
            # narrowed to the displaceable stoves, in which case the retained ones drop out and the rest are
            # renormalised over the pool that is actually able to empty.

            # Dict of all stoves in with their pop_sqkm as lists
            weights = {name: self._tech_series(getattr(tech, 'pop_sqkm', None), self.gdf.index, default=0.0)
                       for name, tech in base_fuels.items()}


            if displaceable is None:
                pool = [name for name, tech in base_fuels.items() if not getattr(tech, 'in_target', True)]
            else:
                pool = [name for name in displaceable if name in base_fuels]
            self.base_fuel_pool_only = pd.Series(False, index=self.gdf.index)

            if displaceable_only and pool:
                pool_share = sum(weights[name] for name in pool)
                has_pool = pool_share > 0
                no_switchers = pd.Series(0.0, index=self.gdf.index)
                for name in list(weights):
                    share = weights[name] if name in pool else no_switchers
                    # Settlements with nothing to displace keep the all-stove weighting to keep out zero division
                    weights[name] = share.divide(pool_share.where(has_pool, 1.0)).where(has_pool,
                                                                                        weights[name])
                self.base_fuel_pool_only = has_pool

            # Kept so switching_matrix can attribute to the same mix the benefits were priced
            # against
            self.base_fuel_pool = pool if displaceable_only else []
            self.base_fuel_weights = weights

            for name, tech in base_fuels.items():
                weight = weights[name]

                tech.carb(self)
                if name != "Biogas":
                    tech.total_time(self)
                tech.required_energy(self)

                if isinstance(tech, LPG):
                    tech.transportation_cost(self)

                tech.discounted_inv(self, relative=False)
                base_fuel.tech_life += tech.tech_life * weight
                base_fuel.discounted_investments += tech.discounted_investments * weight

                tech.adjusted_pm25()
                tech.health_parameters(self)

                base_fuel.carbon += tech.carbon * weight
                base_fuel.total_time_yr += (tech.total_time_yr * weight).fillna(0)
                base_fuel.inv_cost += tech.inv_cost * weight
                base_fuel.om_cost += tech.om_cost * weight

                tech.discount_fuel_cost(self, relative=False)
                base_fuel.discounted_fuel_cost += tech.discounted_fuel_cost * weight

                for paf in ['paf_alri', 'paf_copd', 'paf_ihd', 'paf_lc', 'paf_stroke']:
                    base_fuel[paf] += tech[paf] * weight
            self.base_fuel = base_fuel

    def read_tech_data(self, path_to_config: str, delimiter=','):
        """Reads the technology data from a csv file into a dictionary of dictionaries.

        The techno-economic data (specifically the `Fuel`, `Param` and `Value` columns)
        are saved in a :attr:`techs` attribute of the OnStove class which is called with `model.techs` (model is substituted
        for the name that you gave the model instance). The attribute is in the form of a dictionary of dictionaries
        where the first level is defined by the data in the `Fuel` columns (e.g. Biogas, called with
        `model.techs['Biogas']`). Each sub-dictionary in turns has keys and values from the `Param` and `Value` columns
        (e.g. `model.techs['Biogas'].inv_cost`). See
        `example <https://onstove-documentation.readthedocs.io/en/latest/onstove_tool.html#techno-economic-data>`_
        """
        techs = {}
        with open(path_to_config, 'r') as csvfile:
            reader = DictReader(csvfile, delimiter=delimiter)
            config_file = list(reader)
            for row in config_file:
                if row['Value'] is not None:
                    if row['Fuel'] not in techs:
                        if 'lpg' in row['Fuel'].lower():
                            techs[row['Fuel']] = LPG()
                        elif 'biomass' in row['Fuel'].lower():
                            techs[row['Fuel']] = Biomass()
                        elif 'pellets' in row['Fuel'].lower():
                            techs[row['Fuel']] = Biomass()
                        elif 'charcoal' in row['Fuel'].lower():
                            techs[row['Fuel']] = Charcoal()
                        elif 'biogas' in row['Fuel'].lower():
                            techs[row['Fuel']] = Biogas()
                        elif 'electricity' in row['Fuel'].lower():
                            techs[row['Fuel']] = Electricity()
                        elif 'mini_grids' in row['Fuel'].lower():
                            techs[row['Fuel']] = MiniGrids()
                        else:
                            techs[row['Fuel']] = Technology()
                    if row['data_type'] == 'int':
                        techs[row['Fuel']][row['Param']] = int(row['Value'])
                    elif row['data_type'] == 'float':
                        techs[row['Fuel']][row['Param']] = float(row['Value'])
                    elif row['data_type'] == 'string':
                        techs[row['Fuel']][row['Param']] = str(row['Value'])
                    elif row['data_type'] == 'bool':
                        techs[row['Fuel']][row['Param']] = str(row['Value']).lower() in ['true', 't', 'yes', 'y', '1']
                    else:
                        raise ValueError("Config file data type not recognised.")

        self.techs = techs

    def get_clean_cooking_access(self, base_fuels: dict):
        """Calculates the clean cooking access in rural and urban settlements.

        It uses the :attr:`Technology.current_share_urban` and :attr:`Technology.current_share_rural` attributes,
        from each technology class, in combination with the :attr:`Technology.is_clean` attribute to get the current
        clean cooking access as a percentage.

        Parameters
        ----------
        base_fuels: dictionary
            Dictionary of technologies constituting the baseline.

        Returns
        -------
        clean_cooking_access_u: float
            Stores the clean cooking access percentage in urban settlements in the :attr:`clean_cooking_access_u`
            attribute.
        clean_cooking_access_r: float
            Stores the clean cooking access percentage in rural settlements in the :attr:`clean_cooking_access_r`
            attribute.
        """
        pop_sqkm = 0
        self.clean_cooking_access = pd.Series(0, index=self.gdf.index)

        for tech in base_fuels.values():
            if tech.is_clean:
                pop_sqkm += tech.pop_sqkm

        self.clean_cooking_access += pop_sqkm
        self.sfu = 1 - self.clean_cooking_access

    @property
    def electrified_weight(self):
        """Spatial weighted average factor used to calibrate the current electrified population.

        It uses the night time lights, population count and distance to electricity infrastructure (this can be either
        transformers, medium voltage lines or high voltage lines in that order of preference) in combination with
        user-defined weights to calculate the factor. This factor serves to provide a "probability" for each settlement
        to be electrified, which will be used in the calibration of electrified population.

        See also
        --------
        current_elec
        final_elec
        """
        if self._electrified_weight is None:
            if "Transformers_dist" in self.gdf.columns:
                self.gdf["Elec_dist"] = self.gdf["Transformers_dist"]
            elif "MV_lines_dist" in self.gdf.columns:
                self.gdf["Elec_dist"] = self.gdf["MV_lines_dist"]
            else:
                self.gdf["Elec_dist"] = self.gdf["HV_lines_dist"]

            elec_dist = self.normalize(column="Elec_dist", inverse=True)
            ntl = self.normalize(column="Night_lights")
            pop = self.normalize(column="Calibrated_pop")

            weight_sum = elec_dist * self.specs["infra_weight"] + pop * self.specs["pop_weight"] + \
                         ntl * self.specs["ntl_weight"]
            weights = self.specs["infra_weight"] + self.specs["pop_weight"] + self.specs["ntl_weight"]

            self.electrified_weight = weight_sum / weights
        return self._electrified_weight

    @electrified_weight.setter
    def electrified_weight(self, value):
        self._electrified_weight = value

    def current_elec(self):
        """Calculates a binary variable that defines which settlements are at least partially electrified.

        It uses the electrification rate provided by the user in the :attr:`specs` file (named as ``Elec_rate``) and
        the :attr:`electrified_weight` to make the calibration. The binary variable is saved as a column of the
        GeoDataFrame :attr:`gdf` with the name of ``Current_elec``.

        See also
        --------
        electrified_weight
        final_elec
        read_scenario_data
        specs
        """
        elec_rate = self.specs["elec_rate"]

        self.gdf["Current_elec"] = 0

        i = 1
        elec_pop = 0
        total_pop = self.gdf["Calibrated_pop"].sum()

        while elec_pop <= total_pop * elec_rate:
            bool = (self.electrified_weight >= i)
            elec_pop = self.gdf.loc[bool, "Calibrated_pop"].sum()

            self.gdf.loc[bool, "Current_elec"] = 1
            i = i - 0.01

        self.i = i

    def final_elec(self):
        """Calibrates the electrified population within each cell.

        This is a "fine-tuning" of the electrified population. It uses the ``Current_elec`` column of the :attr:`gdf`
        GeoDataFrame (calculated using the :meth:`current_elec` method) and the ``Calibrated_pop`` column (calculated
        using the :meth:`calibrate_current_pop` method) to get the population that is electrified within each
        electrified settlement, according to the ``Elec_rate`` provided by the user (stored in :attr:`specs`).

        See also
        --------
        electrified_weight
        current_elec
        read_scenario_data
        specs
        """
        elec_rate = self.specs["elec_rate"]

        self.gdf["Elec_pop_calib"] = self.gdf["Calibrated_pop"]

        i = self.i + 0.01
        total_pop = self.gdf["Calibrated_pop"].sum()
        elec_pop = self.gdf.loc[self.gdf["Current_elec"] == 1, "Calibrated_pop"].sum()
        diff = elec_pop - (total_pop * elec_rate)
        factor = diff / self.gdf["Current_elec"].count()

        while elec_pop > total_pop * elec_rate:

            new_bool = (self.i <= self.electrified_weight) & (self.electrified_weight <= i)

            self.gdf.loc[new_bool, "Elec_pop_calib"] -= factor
            self.gdf.loc[self.gdf["Elec_pop_calib"] < 0, "Elec_pop_calib"] = 0
            self.gdf.loc[self.gdf["Elec_pop_calib"] == 0, "Current_elec"] = 0
            bool = self.gdf["Current_elec"] == 1

            elec_pop = self.gdf.loc[bool, "Elec_pop_calib"].sum()

            new_bool = bool & new_bool
            if new_bool.sum() == 0:
                i = i + 0.01

        self.gdf.loc[self.gdf["Current_elec"] == 0, "Elec_pop_calib"] = 0

    def calibrate_current_pop(self):
        """Calibrates the spatial population in each cell according to the user defined population in the start year
        (``Population_start_year`` in the :attr:`specs` dictionary).

        The function does not return anything but the resulting calibration is saved in a column of the
        main GeoDataFrame (:attr:`gdf`) (``Calibrated_pop``).

        See also
        --------
        read_scenario_data
        specs
        gdf
        """
        isurban = self.gdf["IsUrban"] > 20
        total_rural_pop = self.gdf.loc[~isurban, "Pop"].sum()
        total_urban_pop = self.gdf["Pop"].sum() - total_rural_pop

        calibration_factor_u = (self.specs["population_start_year"] * self.specs["urban_start"])/total_urban_pop
        calibration_factor_r = (self.specs["population_start_year"] * (1-self.specs["urban_start"]))/total_rural_pop

        self.gdf["Calibrated_pop"] = 0.0
        self.gdf.loc[~isurban, "Calibrated_pop"] = self.gdf.loc[~isurban,"Pop"] * calibration_factor_r
        self.gdf.loc[isurban, "Calibrated_pop"] = self.gdf.loc[isurban, "Pop"] * calibration_factor_u

    def distance_to_electricity(self, hv_lines: VectorLayer = None, mv_lines: VectorLayer = None,
                                transformers: VectorLayer = None):
        """ Calculates the distance to electricity infrastructure.

        It calls the :meth:`VectorLayer.get_distance_raster` method for the high voltage, medium voltage and
        transformers datasets (if available) and converts the output to a column in the main GeoDataFrame (:attr:`gdf`).

        .. warning::
           The ``name`` attribute of the input datasets must be `HV_lines`, `MV_lines` and `Transformers`. This
           naming convention may change in future releases.

        Parameters
        ----------
        hv_lines: VectorLayer
            High voltage lines dataset.
        mv_lines: VectorLayer
            Medium voltage lines dataset.
        transformers: VectorLayer
            Transformers dataset.
        """
        if (not hv_lines) and (not mv_lines) and (not transformers):
            raise ValueError("You MUST provide at least one of the following datasets: hv_lines, mv_lines or "
                             "transformers.")

        for layer in [hv_lines, mv_lines, transformers]:
            if layer:
                layer.get_distance_raster(raster=self.base_layer)
                layer.distance_raster.data /= 1000  # to convert from meters to km
                self.raster_to_dataframe(layer.distance_raster,
                                         name=layer.name + '_dist',
                                         method='read')

    def population_to_dataframe(self, layer: Optional[RasterLayer] = None):
        """
        Takes a population `RasterLayer` as input and extracts the populated points to the main GeoDataFrame saved in
        the :attr:`gdf` attribute.

        Parameters
        ----------
        layer: RasterLayer
            The raster layer containing the population count data. If not defined, then the :attr:`base_layer` dataset
            will be used. If ``layer`` is not provided and :attr:`base_layer` is None, then an error will be raised.
        """
        layer = raster_setter(layer, category='Demographics', name='Population')
        if isinstance(layer, RasterLayer):
            data = layer.data.copy()
            meta = layer.meta
            self.base_layer = layer
        else:
            if self.base_layer:
                data = self.base_layer.data.copy()
                meta = self.base_layer.meta
            else:
                raise ValueError("No population layer was provided as input to the method or in the model base_layer")

        data[data == meta['nodata']] = np.nan
        data[data == 0] = np.nan
        data[data < 1] = np.nan
        self.rows, self.cols = np.where(~np.isnan(data))
        x, y = rasterio.transform.xy(meta['transform'],
                                     self.rows, self.cols,
                                     offset='center')

        self.gdf = gpd.GeoDataFrame({'geometry': gpd.points_from_xy(x, y),
                                     'Pop': data[self.rows, self.cols]})
        self.gdf.crs = self.project_crs

    def raster_to_dataframe(self, layer: Union[RasterLayer, str], name: Optional[str] = None, method: str = 'sample',
                            fill_nodata_method: Optional[str] = None,
                            fill_default_value: Union[float, int] = 0):
        """
        Takes a :class:`RasterLayer` and a method (``sample`` or ``read``) and extracts the values from the raster
        layer to the main GeoDataFrame (:attr:`gdf`).

        It uses the coordinates of the population points (previously extracted with the :meth:`population_to_dataframe`
        method) to either sample the values from the dataset (if ``sample`` is used) or read the :attr:`rows` and
        :attr:`cols` from the array (if ``read`` is used). The latter requires that the raster dataset is aligned with
        the used population layer.

        Parameters
        ----------
        layer: RasterLayer or path to the raster
            Raster layer to extract values from. If the method ``sample`` is used, this must be provided as the
            path to the raster file.
        name: str, optional
            Name to use for the column of the extracted data in the :attr:`gdf`. If name is not given the raster data
            will be returned as a numpy array.
        method: str, default 'sample'
            Method to use when extracting the data. If ``sample``, the values will be sampled using the coordinates of
            the point of the GeoDataFrame (:attr:`gdf`), which have been previously defined by the population layer.If
            ``read``, the values are extracted using the :attr:`rows` and :attr:`cols` attributes, which have been
            previously extracted using the population layer.
        fill_nodata_method: str, optional
            Method to use to fill the no data cells. Current options are ``interpolate`` and ``nearest``. ``nearest`` is
            best suited for discrete data where values between the discrete classes are not allowed.
        fill_default_value: float or int, default 0
            Default value to use to fill in the no data. This will be used for cells that fall outside the search
            radius (currently 100) if the ``interpolate`` method is selected, ignored if ``nearest`` is selected
            and for all the nodata values if ``None`` is used as method.
        """
        data = None
        if method == 'sample':
            with rasterio.open(layer) as src:
                if src.meta['crs'] != self.gdf.crs:
                    data = sample_raster(layer, self.gdf.to_crs(src.meta['crs']))
                else:
                    data = sample_raster(layer, self.gdf)
        elif method == 'read':
            layer = raster_setter(layer)
            if 'nodata' in layer.meta.keys():
                nodata = layer.meta['nodata']
            else:
                nodata = np.nan
            layer = layer.data.copy().astype(float)
            if fill_nodata_method is not None:
                layer[layer == nodata] = np.nan
                if np.isnan(layer[self.rows, self.cols]).sum() > 0:
                    if fill_nodata_method == 'interpolate':
                        mask = ~np.isnan(layer)
                        layer = fillnodata(layer, mask=mask, max_search_distance=100)
                        layer[(~mask) & (np.isnan(layer))] = fill_default_value
                    elif fill_nodata_method == 'nearest':
                        nodata_mask = np.isnan(layer)
                        x, y = np.meshgrid(np.arange(layer.shape[1]), np.arange(layer.shape[0]))
                        x_flat = x.flatten()
                        y_flat = y.flatten()
                        data_flat = layer.flatten()
                        x_interpolate = x_flat[~nodata_mask.flatten()]
                        y_interpolate = y_flat[~nodata_mask.flatten()]
                        data_interpolate = data_flat[~nodata_mask.flatten()]
                        data_interpolated = griddata((x_interpolate, y_interpolate),
                                                     data_interpolate,
                                                     (x, y),
                                                     method='nearest')
                        layer = np.where(nodata_mask, data_interpolated, layer)
                    else:
                        raise NotImplementedError('fill_nodata can only be None, "interpolate" or "nearest"')

            data = layer[self.rows, self.cols]
        if name:
            self.gdf[name] = data
        else:
            return data

    def calibrate_urban_rural_split(self, GHS_path: str):
        """Calibrates the urban rural split using spatial data from the
        `GHS SMOD dataset <https://ghsl.jrc.ec.europa.eu/download.php?ds=smod>`_.

        The GHS dataset is used to determine which settlements are urban and which are rural in the analysis. Areas
        that have coding of either 30, 23 or 22 are considered urban, while the rest are rural. It saves the
        values of the dataset in the ``IsUrban`` column of the main GeoDataFrame (:attr:`gdf`). The urban - rural
        calibration is important when determining current stove uses as well as whe calibrating population.

        Parameters
        ----------
        GHS_path: str
            Path to the GHS dataset

        See also
        --------
        calibrate_current_pop
        number_of_households
        """
        self.raster_to_dataframe(GHS_path, name="IsUrban", method='read', fill_nodata_method='nearest')

        self.calibrate_current_pop()

        if self.specs["end_year"] > self.specs["start_year"]:
            population_current = self.specs["population_start_year"]
            urban_current = self.specs["urban_start"] * population_current
            rural_current = population_current - urban_current

            population_future = self.specs["population_end_year"]
            urban_future = self.specs["urban_end"] * population_future
            rural_future = population_future - urban_future

            rural_growth = (rural_future - rural_current) / (self.specs["end_year"] - self.specs["start_year"])
            urban_growth = (urban_future - urban_current) / (self.specs["end_year"] - self.specs["start_year"])

            self.gdf.loc[self.gdf['IsUrban'] > 20, 'Pop_future'] = self.gdf["Calibrated_pop"] * urban_growth
            self.gdf.loc[self.gdf['IsUrban'] < 20, 'Pop_future'] = self.gdf["Calibrated_pop"] * rural_growth

        self.number_of_households()

    def _calibrate_urban_manual(self):
        """Calibrates the urban rural split based on population density.

        It uses the ``Calibrated_pop`` column of the main GeoDataFrame (:attr:`gdf`) and the current national urban
        split defined in :attr:`specs`, to classify the settlements until the total urban population sum matches the
        defined split.
        """
        urban_modelled = 2
        factor = 1
        pop_tot = self.specs["population_start_year"]
        urban_current = self.specs["urban_start"]

        i = 0
        while abs(urban_modelled - urban_current) > 0.01:

            self.gdf["IsUrban"] = 0
            self.gdf.loc[(self.gdf["Calibrated_pop"] > 5000 * factor) & (
                    self.gdf["Calibrated_pop"] / (self.cell_size[0] ** 2 / 1000000) > 350 * factor), "IsUrban"] = 1
            self.gdf.loc[(self.gdf["Calibrated_pop"] > 50000 * factor) & (
                    self.gdf["Calibrated_pop"] / (self.cell_size[0] ** 2 / 1000000) > 1500 * factor), "IsUrban"] = 2

            pop_urb = self.gdf.loc[self.gdf["IsUrban"] > 1, "Calibrated_pop"].sum()

            urban_modelled = pop_urb / pop_tot

            if urban_modelled > urban_current:
                factor *= 1.1
            else:
                factor *= 0.9
            i = i + 1
            if i > 500:
                break

    def number_of_households(self):
        """Calculates the number of households withing each cell based on their urban/rural classification and a
        defined household size.

        It uses the ``IsUrban`` and ``Calibrated_pop`` columns of the main GeoDataFrame (:attr:`gdf`) and the
        ``rural_hh_size`` and ``urban_hh_size`` values from the :attr:`specs` dictionary.

        See also
        --------
        calibrate_urban_rural_split
        calibrate_current_pop
        read_scenario_data
        """
        self.gdf.loc[self.gdf["IsUrban"] < 20, 'Households'] = self.gdf.loc[
                                                                   self.gdf["IsUrban"] < 20, 'Calibrated_pop'] / \
                                                               self.specs["rural_hh_size"]
        self.gdf.loc[self.gdf["IsUrban"] > 20, 'Households'] = self.gdf.loc[
                                                                   self.gdf["IsUrban"] > 20, 'Calibrated_pop'] / \
                                                               self.specs["urban_hh_size"]

    def get_value_of_time(self):
        """
        Calculates the value of time based on the minimum wage ($/h) and a spatial representation of wealth.

        Time is monetized using the minimum wage in the study area, defined in the :attr:`specs` dictionary, and a
        geospatial representation of wealth, which can be either a relative wealth index or a poverty layer (see the
        :meth:`extract_wealth_index` method). The minimum wage value is then distributed spatially using an upper limit
        of 0.5 times the minimung wage in the wealthier regions and a lower limit of 0.2 in the poorest regions.
        """
        min_value = np.nanmin(self.gdf['relative_wealth'])
        max_value = np.nanmax(self.gdf['relative_wealth'])
        if 'wage_range' not in self.specs.keys():
            self.specs['wage_range'] = (0.2, 0.5)
        wage_range = (self.specs['wage_range'][1] - self.specs['wage_range'][0])
        norm_layer = (self.gdf['relative_wealth'] - min_value) / (max_value - min_value) * wage_range + \
                     self.specs['wage_range'][0]
        self.gdf['value_of_time'] = norm_layer * self.specs[
            'minimum_wage'] / 30 / 8  # convert $/months to $/h (8 working hours per day)

    def run(self, technologies: Union[list[str], str] = 'all', tol: float = 0.001,  restriction: bool = True,
            optimization: bool = False, solver: str = 'decomposition',
            base_year_shares: str = 'auto'):
        """Runs the model using the defined ``technologies`` as options to cook with.

        It loops through the ``technologies`` and calculates all costs, benefit and the net-benefit of cooking with
        each technology relative to the current situation in every grid cell of the study area (the base line).
        Then, it calls the :meth:`maximum_net_benefit` method to get the technology with highest net-benefit in each
        cell (and saves it in the ``max_benefit_tech`` column of the :attr:`gdf`). Finally, it extracts indicators such
        as lives saved, time saved, avoided emissions, health costs saved, opportunity cost gained, investment costs,
        fuel costs, and O&M costs.

        Parameters
        ----------
        technologies: str or list of str, default 'all'
            List of technologies to use for the analysis. If 'all' all technologies inside the :attr:`techs` attribute
            would be used. If a list of technology names is passed, then those technologies only will be used.

            .. Note::
               All technology names passed need to match the names of technologies in the :attr:`techs` dictionary.
               Note that it is not enough to only add the technology names in the techno-economic specs, they have to
               be added here as well. There is also no requirement to have all of the stoves in techno-economic file
               included in the run (some may only be relevant for the base line)

        restriction: bool, default True
            Whether to have the restriction of only selecting technologies producing a positive benefit compared to the
            baseline. This avoids selecting stoves simply due to them being cheaper.
        optimization: bool, default True
            Whether the analysis will do a conditional optimization where net-benefits are maximized while reaching
            shares given in `future_share_urban` and `future_share_rural` or just maximize the net-benefits.
        solver: str, default 'decomposition'
            Solver for the conditional optimization, passed to both :meth:`conditional_opt` calls. See that method
            for the options; ``'highs-ipm'`` reproduces the earlier HiGHS-only behaviour.
        base_year_shares: str, default 'auto'
            Where the base year adoption of each stove comes from, forwarded to :meth:`set_base_fuel`.
            ``'rasters'`` uses the ``pop_sqkm`` values already set on the technologies, ``'tech_specs'``
            derives them from ``current_share_urban`` and ``current_share_rural``, and ``'auto'`` uses the
            pre-set values when every stove has them and the tech specs otherwise.

            .. Note::
               The base fuel is built once and then kept, so passing anything other than ``'auto'`` on a
               model whose :attr:`base_fuel` is already set raises rather than being silently ignored. Set
               ``base_fuel = None``, or reload the model, to run the other source.

        See also
        --------
        set_base_fuel
        conditional_opt
        maximum_net_benefit
        extract_lives_saved
        extract_health_costs_saved
        extract_time_saved
        extract_opportunity_cost
        extract_reduced_emissions
        extract_emissions_costs_saved
        extract_investment_costs
        extract_fuel_costs
        extract_om_costs
        extract_salvage
        """
        self._check_base_year_shares(base_year_shares)
        for row in self._replace_dict.values():
            if row not in self.specs:
                raise ValueError("The socio-economic data has to include the " + row + " field. " + \
                                 "See the read_scenario_data method for more information.")
        print(f'[{self.specs["country_name"]}] Calculating clean cooking access')
        # Based on wealth index, minimum wage and a lower an upper range for cost of opportunity
        print(f'[{self.specs["country_name"]}] Getting value of time')
        self.get_value_of_time()
        # The base fuel is built once and kept, so an explicit source asked for here would otherwise be
        # accepted and never acted on.
        if base_year_shares != 'auto' and self.base_fuel is not None:
            raise ValueError(
                f"base_year_shares={base_year_shares!r} was given but the base fuel is already built, so "
                "set_base_fuel will not run and the request would be ignored. Set <model>.base_fuel = "
                "None, or reload the model, before running again.")
        if self.base_fuel is None:
            print(f'[{self.specs["country_name"]}] Calculating base fuel properties')
            self.set_base_fuel(list(self.techs.values()), base_year_shares=base_year_shares)
        if (technologies == 'all') & (optimization == True):
            techs = [tech for tech in self.techs.values() if (getattr(tech, "future_share_urban", 0) > 0
                                                              and getattr(tech, "future_share_rural", 0) > 0)]
        elif technologies == 'all':
            techs = [tech for tech in self.techs.values()]
        elif isinstance(technologies, list):
            techs = [self.techs[name] for name in technologies]
        else:
            raise ValueError("technologies must be 'all' or a list of strings with the technology names to run.")

        # Loop through each technology and calculate all benefits and costs
        for tech in techs:
            print(f'Calculating health benefits for {tech.name}...')
            if not tech.is_base:
                tech.adjusted_pm25()
            tech.morbidity(self)
            tech.mortality(self)
            print(f'Calculating carbon emissions benefits for {tech.name}...')
            tech.carbon_emissions(self)
            print(f'Calculating time saved benefits for {tech.name}...')
            tech.time_saved(self)
            print(f'Calculating costs for {tech.name}...')
            tech.required_energy(self)
            tech.discounted_om(self)
            tech.discounted_inv(self)
            tech.discount_fuel_cost(self)
            tech.salvage(self)
            print(f'Calculating net benefit for {tech.name}...\n')
            tech.net_benefit(self, self.specs['w_health'], self.specs['w_spillovers'],
                             self.specs['w_environment'], self.specs['w_time'], self.specs['w_costs'])

        print('Getting maximum net benefit technologies...')
        if optimization:
            self.conditional_opt(False, tol=tol, solver=solver)
            self.conditional_opt(True, tol=tol, solver=solver)
            self.prio()
        else:
            self.maximum_net_benefit(techs, restriction=restriction)
        print('Extracting indicators...')
        print('    - Lives saved')
        self.extract_lives_saved()
        print('    - Health costs')
        self.extract_health_costs_saved()
        print('    - Time saved')
        self.extract_time_saved()
        print('    - Opportunity cost')
        self.extract_opportunity_cost()
        print('    - Avoided emissions')
        self.extract_reduced_emissions()
        print('    - Avoided emissions costs')
        self.extract_emissions_costs_saved()
        print('    - Investment costs')
        self.extract_investment_costs()
        print('    - Fuel costs')
        self.extract_fuel_costs()
        print('    - OM costs')
        self.extract_om_costs()
        print('    - Salvage value')
        self.extract_salvage()
        print('Done')

    # TODO: check if this function is still needed
    def _get_column_functs(self):
        columns_dict = {column: 'first' for column in self.gdf.columns}
        for column in self.gdf.columns[self.gdf.columns.str.contains('cost|benefit|pop|Pop|Households')]:
            columns_dict[column] = 'sum'
        columns_dict['max_benefit_tech'] = 'first'
        return columns_dict

    def maximum_net_benefit(self, techs: list['Technology'], restriction: bool = True):
        """Extracts the technology or technology combinations producing the highest net-benefit in each cell.

        It saves the technology with highest net-benefit in the ``max_benefi_tech`` column of the :attr:`gdf`
        GeoDataframe. This also dictates the benefits and costs extracted in the extract functions.

        Parameters
        ----------
        techs: list of Technology like objects
            Technologies to compare and select the one, or combination of two, that produces the highest net-benefit in
            each cell.
        restriction: bool, default True
            Whether to have the restriction of only selecting technologies producing a positive benefit compared to the
            baseline. This avoids selecting stoves simply due to them being cheaper.

        See also
        --------
        run
        extract_lives_saved
        extract_health_costs_saved
        extract_time_saved
        extract_opportunity_cost
        extract_reduced_emissions
        extract_emissions_costs_saved
        extract_investment_costs
        extract_fuel_costs
        extract_om_costs
        extract_salvage
        """
        net_benefit_cols = [col for col in self.gdf.columns if 'net_benefit_' in col]
        benefits_cols = [col for col in self.gdf.columns if 'benefits_' in col]

        for benefit, net in zip(benefits_cols, net_benefit_cols):
            self.gdf[net + '_temp'] = self.gdf[net]
            if restriction in [True, 'yes', 'y', 'Y', 'Yes', 'PositiveBenefits', 'Positive_Benefits']:
                self.gdf.loc[self.gdf[benefit] < 0, net + '_temp'] = np.nan

        temps = [col for col in self.gdf.columns if '_temp' in col]

        best_tech = self.gdf[temps].idxmax(axis=1)
        best_tech = best_tech.str.replace("net_benefit_", "").str.replace("_temp", "")
        self.gdf["max_benefit_tech"] = best_tech

        tech_names = [tech.name for tech in techs]
        for t_name in tech_names:
            if t_name not in self.gdf.columns:
                self.gdf[t_name] = 0.0

        remaining_share = pd.Series(1.0, index=self.gdf.index)

        for tech in techs:
            is_primary = (self.gdf["max_benefit_tech"] == tech.name)
            if not is_primary.any():
                continue

            allowed_share = pd.Series(1.0, index=self.gdf[is_primary].index)

            # FIX: Add .loc[is_primary] to tech.households so the indices match perfectly
            hh_constraint = tech.households.loc[is_primary] < self.gdf.loc[is_primary, 'Households']

            # Apply the capacity factor where the constraint triggers
            if isinstance(tech.factor, pd.Series):
                allowed_share.loc[hh_constraint] = tech.factor.loc[is_primary][hh_constraint]
            else:
                allowed_share.loc[hh_constraint] = tech.factor

            #Assign the calculated share and deduct it from the remaining pool
            self.gdf.loc[is_primary, tech.name] = allowed_share
            remaining_share.loc[is_primary] -= allowed_share

        has_leftovers = remaining_share > 0
        if has_leftovers.any():
            # Mask the primary choice's benefits to force the idxmax to find the second best
            for tech in techs:
                mask = has_leftovers & (self.gdf["max_benefit_tech"] == tech.name)
                if mask.any():
                    self.gdf.loc[mask, f'net_benefit_{tech.name}_temp'] = np.nan

            second_best = self.gdf.loc[has_leftovers, temps].idxmax(axis=1)
            second_best = second_best.str.replace("net_benefit_", "").str.replace("_temp", "").fillna("None")

            #Assign whatever share is left to the second best technology
            for t_name in tech_names:
                mask = has_leftovers & (second_best == t_name)
                if mask.any():
                    self.gdf.loc[mask, t_name] = remaining_share.loc[mask]

        # Only the population that actually switches onto a stove gains its net-benefit; those
        # already cooking with it are baked into the base fuel it is measured against.
        share_matrix = np.column_stack([self._switching_share(t_name).to_numpy() for t_name in tech_names])

        benefit_matrix = np.column_stack([
            self.gdf.get(f'net_benefit_{t_name}', pd.Series(0, index=self.gdf.index)).fillna(0)
            for t_name in tech_names
        ])
        self.gdf['maximum_net_benefit'] = (share_matrix * benefit_matrix).sum(axis=1)

        #Update 'max_benefit_tech' label to display all adopted tech names combined (e.g. "Biogas and Wood")
        relevant_df = self.gdf[tech_names].gt(0)
        bool_matrix = relevant_df.to_numpy(dtype=bool)
        tech_names_arr = np.array(relevant_df.columns)

        # In case there are no valid positive benefits, label as 'None'
        self.gdf['max_benefit_tech'] = [
            ' and '.join(tech_names_arr[mask]) if mask.any() else 'None'
            for mask in bool_matrix
        ]
        self.gdf.drop(columns=temps, inplace=True)


    # TODO: check if we need this method
    def _add_admin_names(self, admin, column_name):
        if isinstance(admin, str):
            admin = gpd.read_file(admin)

        admin.to_crs(self.gdf.crs, inplace=True)

        self.gdf = gpd.sjoin(self.gdf, admin[[column_name, 'geometry']], how="inner", op='intersects')
        self.gdf.drop('index_right', axis=1, inplace=True)
        self.gdf.sort_index(inplace=True)

    def extract_lives_saved(self):
        self.gdf['deaths_avoided'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')
        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "deaths_avoided"] += (self.techs[tech].deaths_avoided[index] *
                                                        switching[index])

    def extract_health_costs_saved(self):
        self.gdf['health_costs_avoided'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')
        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech,'health_costs_avoided'] += (
                    self.techs[tech].distributed_morbidity[index] +
                    self.techs[tech].distributed_mortality[index] +
                    self.techs[tech].distributed_spillovers_morb[index] +
                    self.techs[tech].distributed_spillovers_mort[index]
                                                    ) * switching[index]

    def extract_time_saved(self):
        self.gdf['time_saved'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')
        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "time_saved"] += (self.techs[tech].total_time_saved.fillna(0)[index] *
                                                        switching[index])

    def extract_opportunity_cost(self):
        self.gdf['opportunity_cost_gained'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')
        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "opportunity_cost_gained"] += (self.techs[tech].time_value.fillna(0)[index] *
                                                        switching[index])

    def extract_reduced_emissions(self):
        self.gdf['reduced_emissions'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')
        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "reduced_emissions"] += (self.techs[tech].decreased_carbon_emissions[index] *
                                                        switching[index])

    def extract_investment_costs(self):
        self.gdf['investment_costs'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')
        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "investment_costs"] += (self.techs[tech].discounted_investments[index] *
                                                        switching[index])

    def extract_om_costs(self):
        self.gdf['om_costs'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')

        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "om_costs"] += (self.techs[tech].discounted_om_costs[index] *
                                                        switching[index])

    def extract_fuel_costs(self):
        self.gdf['fuel_costs'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')

        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "fuel_costs"] += (self.techs[tech].discounted_fuel_cost[index] *
                                                        switching[index])

    def extract_salvage(self):
        self.gdf['salvage_value'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')

        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "salvage_value"] += (self.techs[tech].discounted_salvage_cost[index] *
                                                        switching[index])

    def extract_emissions_costs_saved(self):
        self.gdf['emission_costs_avoided'] = 0.0

        tech_lists = self.gdf['max_benefit_tech'].replace('None', '').str.split(' and ')

        unique_techs = set(tech for sublist in tech_lists for tech in sublist if tech)

        for tech in unique_techs:
            # Population left without a stove gains nothing, so it contributes no benefit or cost.
            if tech == "Unassigned":
                continue
            is_tech = self.gdf[tech] > 0
            index = self.gdf.loc[is_tech].index
            switching = self._switching_share(tech)
            self.gdf.loc[is_tech, "emission_costs_avoided"] += (self.techs[tech].decreased_carbon_costs[index] *
                                                        switching[index])

    def extract_wealth_index(self, wealth_index: str, file_type: str = "csv", x_column: str =  "longitude",
                             y_column: str = "latitude", wealth_column: str = "rwi"):

        """Extracts the relative wealth index to a column called relative wealth in the :attr:`gdf`.

        The relative wealth index is used to determine the value of time and the value of time saved in subsequent
        calculations.

        Parameters
        ----------
        wealth_index: str
            The path to the wealth index data used
        file_type: str, default "csv"
            The file_type of the wealth index. The allowed file types are `csv`. `point`, `polygon` or `raster`
        x_column: str, default "longitude"
            The name of the column containing x-coordinates, only relevant when `file_type = csv`
        y_column: str, default "latitude"
            The name of the column containing y-coordinates, only relevant when `file_type = csv`
        wealth_column: str, default "latitude"
            The name of the column containing the wealth index, only relevant when file type is either `csv`, `point`
            or `polygon`

        See also
        --------
        get_value_of_time
        """

        if file_type == "csv":
            df = pd.read_csv(wealth_index)

            gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[x_column], df[y_column]))
            gdf.crs = 4326
            gdf.to_crs(self.gdf.crs, inplace=True)

            s1_arr = np.column_stack((self.gdf.centroid.x, self.gdf.centroid.y))
            s2_arr = np.column_stack((gdf.centroid.x, gdf.centroid.y))

            def do_kdtree(combined_x_y_arrays, points):
                mytree = scipy.spatial.cKDTree(combined_x_y_arrays)
                dist, indexes = mytree.query(points)
                return dist, indexes

            results1, results2 = do_kdtree(s2_arr, s1_arr)
            self.gdf["relative_wealth"] = gdf.loc[results2][wealth_column].values

        elif file_type == "point":
            gdf = gpd.read_file(wealth_index)
            gdf.to_crs(self.gdf.crs, inplace=True)

            s1_arr = np.column_stack((self.gdf.centroid.x, self.gdf.centroid.y))
            s2_arr = np.column_stack((gdf.centroid.x, gdf.centroid.y))

            def do_kdtree(combined_x_y_arrays, points):
                mytree = scipy.spatial.cKDTree(combined_x_y_arrays)
                dist, indexes = mytree.query(points)
                return dist, indexes

            results1, results2 = do_kdtree(s2_arr, s1_arr)
            self.gdf["relative_wealth"] = gdf.loc[results2].reset_index()[wealth_column]

        elif file_type == "polygon":
            gdf = gpd.read_file(wealth_index)
            gdf.to_crs(self.gdf.crs, inplace=True)

            gdf.rename(columns={wealth_column: "relative_wealth"}, inplace=True)

            self.gdf = gpd.sjoin(self.gdf, gdf[["relative_wealth", "geometry"]], how="left")
        elif file_type == "raster":
            layer = RasterLayer('Demographics', 'Wealth', path=wealth_index, resample='average')

            layer.align(self.base_layer.path)

            self.raster_to_dataframe(layer, name="relative_wealth", method='read',
                                     fill_nodata_method='interpolate')
        else:
            raise ValueError("file_type needs to be either csv, raster, polygon or point.")

    @staticmethod
    def _re_name(df, labels, variable):
        if labels is not None:
            df[variable] = df[variable].str.replace('_', ' ')
            for value, label in labels.items():
                df.loc[df[variable] == value.replace('_', ' '), variable] = label
            return df

    def _points_to_raster(self, dff, variable, cell_width=1000, cell_height=1000,
                          dtype=rasterio.uint8, nodata=0):
        bounds = self.mask_layer.bounds
        height, width = RasterLayer.shape_from_cell(bounds, cell_height, cell_width)
        transform = rasterio.transform.from_bounds(*bounds, width, height)
        rasterized = features.rasterize(
            ((g, v) for v, g in zip(dff[variable].values, dff['geometry'].values)),
            out_shape=(height, width),
            transform=transform,
            all_touched=True,
            fill=nodata,
            dtype=dtype)
        meta = dict(driver='GTiff',
                    dtype=dtype,
                    count=1,
                    crs=self.mask_layer.data.crs,
                    width=width,
                    height=height,
                    transform=transform,
                    nodata=nodata,
                    compress='DEFLATE')
        return rasterized, meta

    @staticmethod
    def _empty_raster_from_shape(crs, transform, height, width):
        array = np.empty((height, width))
        array[:] = np.nan
        raster = RasterLayer()
        raster.data = array
        raster.meta = dict(crs=crs,
                           dtype=float,
                           width=width,
                           height=height,
                           nodata=np.nan,
                           transform=transform)
        return raster

    def _base_layer_from_bounds(self, bounds, cell_height, cell_width):
        if 'index' not in self.gdf.columns:
            dff = self.gdf.copy().reset_index(drop=False)
        else:
            dff = self.gdf
        height, width = RasterLayer.shape_from_cell(bounds, cell_height, cell_width)
        transform = rasterio.transform.from_bounds(*bounds, width, height)
        geometry = dff["geometry"].apply(lambda geom: geom.wkb)
        gdf = dff.loc[geometry.drop_duplicates().index]
        rows, cols = rasterio.transform.rowcol(transform, gdf['geometry'].x, gdf['geometry'].y)
        self.rows = np.array(rows)
        self.cols = np.array(cols)
        self.base_layer = self._empty_raster_from_shape(self.gdf.crs, transform, height, width)

    def create_layer(self, variable: str, name: Optional[str] = None,
                     labels: Optional[dict[str, str]] = None, cmap: Optional[dict[str, str]] = None,
                     metric: str = 'mean', 
                     nodata: Optional[Union[float, int]] = None) -> tuple[RasterLayer, dict[int, str], dict[int, str]]:
        """Creates a :class:`RasterLayer` from a column of the main GeoDataFrame (:attr:`gdf`).

        If the data is categorical, then a rasterized version of the data is created, using integers in asscending
        order for the diffenrent unique categories found. A ``codes`` and a ``cmap`` dictionaries will be returned
        containing the names and color equivalent of the numbered categories.

        If the data is non-categorical, the source data will be rasterized into the :class:`RasterLayer` using one of
        the available ``metrics``.

        Parameters
        ----------
        variable: str
            The column name from the :attr:`gdf` to use.
        name: str, optional
            The name to give to the :class:`RasterLayer`.
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the data categories. It is only used for categorical data.

            .. code-block:: python
               :caption: Example of labels dictionary

               >>> labels = {'Biogas and Electricity': 'Electricity and Biogas',
               ...           'Collected Traditional Biomass': 'Biomass',
               ...           'Collected Improved Biomass': 'Biomass ICS (ND)',
               ...           'Traditional Charcoal': 'Charcoal',
               ...           'Biomass Forced Draft': 'Biomass ICS (FD)',
               ...           'Pellets Forced Draft': 'Pellets ICS (FD)'}

        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for each data category. It is only used for categorical data.

            .. code-block:: python
               :caption: Example of cmap dictionary

               >>> cmap = {'Biomass ICS (ND)': '#6F4070',
               ...         'LPG': '#66C5CC',
               ...         'Biomass': '#FFB6C1',
               ...         'Biomass ICS (FD)': '#af04b3',
               ...         'Pellets ICS (FD)': '#ef02f5',
               ...         'Charcoal': '#364135',
               ...         'Charcoal ICS': '#d4bdc5',
               ...         'Biogas': '#73AF48',
               ...         'Biogas and Biomass ICS (ND)': '#F6029E',
               ...         'Biogas and Biomass ICS (FD)': '#F6029E',
               ...         'Biogas and Pellets ICS (FD)': '#F6029E',
               ...         'Biogas and LPG': '#0F8554',
               ...         'Biogas and Biomass': '#266AA6',
               ...         'Biogas and Charcoal': '#3B05DF',
               ...         'Biogas and Charcoal ICS': '#3B59DF',
               ...         'Electricity': '#CC503E',
               ...         'Electricity and Biomass ICS (ND)': '#B497E7',
               ...         'Electricity and Biomass ICS (FD)': '#B497E7',
               ...         'Electricity and Pellets ICS (FD)': '#B497E7',
               ...         'Electricity and LPG': '#E17C05',
               ...         'Electricity and Biomass': '#FFC107',
               ...         'Electricity and Charcoal ICS': '#660000',
               ...         'Electricity and Biogas': '#f97b72',
               ...         'Electricity and Charcoal': '#FF0000'}

        metric: str, default 'mean'
            Metric to use to aggregate data. It is only used for non-categorical data. Available metrics:

            * ``mean``: average value between technologies used in the same cell.
            * ``total``: the total value of the data accounting for all households in the cell.
            * ``per_100k``: the values are calculated per 100 thousand population withing each cell.
            * ``per_household``: average value per househol in each cell.
        nodata: float or int
            Defines nodata values to be ignored by the function.

        Returns
        -------
        raster: RasterLayer
            The :class:RasterLayer object.
        codes: dictionary of int-str pairs
            Contains the name equivalent to therasterized data (used if the data is categorical).
        cmap: dictionary of int-str pairs
            A modified cmap containing the color s equivalent to the rasterized data (used if the data is categorical).
        """
        codes = None
        if self.base_layer is not None:
            layer = np.empty(self.base_layer.data.shape)
            dff = self.gdf.copy().reset_index(drop=False)
        else:
            layer = None
            dff = self.gdf.copy()

        if isinstance(self.gdf[variable].iloc[0], str):
            dff = dff.groupby('index').agg({variable: 'first', 'geometry': 'first'})

            if isinstance(labels, dict):
                dff = self._re_name(dff, labels, variable)

            dff.loc[dff[variable].isin(['None and None']), variable] = 'None'

            if isinstance(cmap, dict):
                # Categories are ranked by their position in ``cmap`` so that the legend follows the order the
                # colors were declared in, and any category missing from ``cmap`` is appended after the known
                # ones and takes the fallback grey. Both groups are numbered off a single counter: drawing the
                # codes from two independent counters let a known and an unknown category land on the same
                # value, which merged them into one class in the raster and painted one in the other's color.
                ranking = {tech: i for i, tech in enumerate(cmap.keys())}
                # Sorting is stable, so categories absent from ``cmap`` keep the order they appear in the data.
                techs = sorted(dff[variable].unique(),
                               key=lambda tech: (tech not in ranking, ranking.get(tech, 0)))
                # Codes start at 1 because 0 is used as the nodata value when rasterizing below.
                codes = {tech: i + 1 for i, tech in enumerate(techs)}
                cmap = {codes[tech]: cmap.get(tech, '#999999') for tech in techs}
            else:
                # Also numbered from 1, as a category coded 0 would be read back as nodata and dropped.
                codes = {tech: i + 1 for i, tech in enumerate(dff[variable].unique())}

            if self.rows is not None:
                if nodata is None:
                    nodata = 0
                    dtype = 'uint16'
                else:
                    dtype = 'float32'
                layer[:] = nodata
                layer[self.rows, self.cols] = [codes[tech] for tech in dff[variable]]
                meta = self.base_layer.meta
                meta.update(nodata=nodata, dtype=dtype)
            else:
                dff['codes'] = [codes[tech] for tech in dff[variable]]
                layer, meta = self._points_to_raster(dff, 'codes', dtype='uint16', nodata=nodata)
        else:
            if metric == 'total':
                dff[variable] = dff[variable] * dff['Households']
                dff = dff.groupby('index').agg({variable: 'sum', 'geometry': 'first'})
            elif metric == 'per_100k':
                dff[variable] = dff[variable] * dff['Households']
                dff = dff.groupby('index').agg({variable: 'sum', 'Calibrated_pop': 'sum',
                                                'geometry': 'first'})
                dff[variable] = dff[variable] * 100000 / dff['Calibrated_pop']
            elif metric == 'per_household':
                dff[variable] = dff[variable] * dff['Households']
                dff = dff.groupby('index').agg({variable: 'sum', 'Households': 'sum',
                                                'geometry': 'first'})
                dff[variable] = dff[variable] / dff['Households']
                if variable == 'time_saved':
                    dff[variable] /= 365                  
            else:
                dff = dff.groupby('index').agg({variable: metric, 'geometry': 'first'})
            if self.rows is not None:
                if nodata is None:
                    nodata = 0
                layer[:] = nodata
                layer[self.rows, self.cols] = dff[variable]
                meta = self.base_layer.meta
                meta.update(nodata=nodata, dtype='float32')
            else:
                layer, meta = self._points_to_raster(dff, variable, dtype='float32',
                                                     nodata=np.nan)
            variable = variable + '_' + metric
        if name is not None:
            variable = name
        raster = RasterLayer('Output', variable)
        raster.data = layer
        raster.meta = meta

        return raster, codes, cmap

    def to_raster(self, variable: str,
                  labels: Optional[dict[str, str]] = None,
                  cmap: Optional[dict[str, str]] = None,
                  metric: str = 'mean',
                  nodata: Optional[Union[float, int]] = None,
                  mask: bool = False,
                  mask_nodata: Optional[Union[float, int]] = None):
        """Creates a RasterLayer and saves it as a ``.tif`` file and a ``.clr`` colormap.

        Parameters
        ----------
        variable: str
            The column name from the :attr:`gdf` to use.
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the data categories. It is only used for categorical data---
            see :meth:`create_layer`.
        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for each data category. It is only used for categorical data---see
            :meth:`create_layer`.
        metric: str, default 'mean'
            Metric to use to aggregate data. It is only used for non-categorical data. For available metrics see
            :meth:`create_layer`.
        nodata: float or int
            Defines nodata values to be ignored by the function.
        """
        raster, codes, cmap = self.create_layer(variable, labels=labels, cmap=cmap, metric=metric, nodata=nodata)
        if mask:
            raster.meta['nodata'] = mask_nodata
            raster.mask(self.mask_layer)
        raster.save(os.path.join(self.output_directory, 'Rasters'))
        print(f'Layer saved in {os.path.join(self.output_directory, "Rasters", raster.name + ".tif")}\n')
        if codes and cmap:
            with open(os.path.join(self.output_directory, 'Rasters', f'{variable}ColorMap.clr'), 'w') as f:
                for label, code in codes.items():
                    r = int(to_rgb(cmap[code])[0] * 255)
                    g = int(to_rgb(cmap[code])[1] * 255)
                    b = int(to_rgb(cmap[code])[2] * 255)
                    f.write(f'{code} {r} {g} {b} 255 {label}\n')

            fields = ['KEY', 'VALUE']

            csv_file = os.path.join(self.output_directory, 'Rasters', "Categories.csv")
            # Open the CSV file with write permission
            with open(csv_file, "w", newline="") as csvfile:
                # Create a CSV writer using the field/column names
                writer = csv.DictWriter(csvfile, fieldnames=fields)

                # Write the header row (column names)
                writer.writeheader()

                # Write the data
                writer.writerow({'KEY': 0, 'VALUE': '0: None'})
                for value, key in codes.items():
                    writer.writerow({'KEY': key, 'VALUE': f'{key}: {value}'})

    def _tech_series(self, value, index, default: float = 1.0) -> pd.Series:
        """Normalises a per-settlement technology attribute into a Series aligned on ``index``.

        Attributes such as ``factor`` and ``pop_sqkm`` are set in different places and end up as different things
        e.g., a Series, a numpy array etc. This normalizes all of these cases to the caller's index.

        Parameters
        ----------
        value: Series, array-like, scalar or None
            The attribute to normalise. ``None`` yields ``default`` everywhere.
        index: Index
            Index to align the result on.
        default: float, default 1.0
            Value used where the attribute is missing.

        Returns
        -------
        Series aligned on ``index``.
        """
        if value is None:
            return pd.Series(default, index=index, dtype=float)
        if np.isscalar(value):
            return pd.Series(float(value), index=index, dtype=float)

        if isinstance(value, pd.Series):
            series = value
            if not series.index.equals(self.gdf.index) and len(series) == len(self.gdf):
                series = pd.Series(series.to_numpy(), index=self.gdf.index)
        else:
            array = np.asarray(value, dtype=float).ravel()
            if len(array) != len(self.gdf):
                raise ValueError(f"Expected a per-settlement value of length {len(self.gdf)}, "
                                 f"got {len(array)}.")
            series = pd.Series(array, index=self.gdf.index)

        return series.reindex(index).astype(float).fillna(default)

    def _tech_capacity(self, name: str, index) -> pd.Series:
        """Share of a settlement's population that a stove can serve at most (between 0 and 1).

        This is the technology's ``factor`` attribute, which :meth:`Technology.net_benefit` sets to
        1 for unrestricted stoves and which the capacity limited stoves overried.

        See also
        --------
        _retain_current_shares
        conditional_opt
        """
        factor = self._tech_series(getattr(self.techs[name], 'factor', None), index, default=1.0)
        return factor.clip(lower=0.0, upper=1.0)

    def _tech_current_share(self, name: str, index) -> pd.Series:
        """Share of a settlement's population already cooking with a stove (between 0 and 1).

        See also
        --------
        _retain_current_shares
        """
        current = self._tech_series(getattr(self.techs[name], 'pop_sqkm', None), index, default=0.0)
        return current.clip(lower=0.0, upper=1.0)

    _METRIC_ATTRS = {
        'deaths_avoided': ('deaths_avoided',),
        'health_costs_avoided': ('distributed_morbidity', 'distributed_mortality',
                                 'distributed_spillovers_morb', 'distributed_spillovers_mort'),
        'time_saved': ('total_time_saved',),
        'opportunity_cost_gained': ('time_value',),
        'reduced_emissions': ('decreased_carbon_emissions',),
        'emission_costs_avoided': ('decreased_carbon_costs',),
        'investment_costs': ('discounted_investments',),
        'fuel_costs': ('discounted_fuel_cost',),
        'om_costs': ('discounted_om_costs',),
        'salvage_value': ('discounted_salvage_cost',),
    }

    def _tech_metric(self, name: str, metric: str, index) -> np.ndarray:
        """Value of one metric per household for one stove, for a settlement moving entirely onto it.

        Parameters
        ----------
        name: str
            Name of the stove.
        metric: str
            Name of the summary metric, as keyed in :attr:`_METRIC_ATTRS`, or ``maximum_net_benefit``.
        index: Index
            Rows to return the value for. May contain repeats.

        Returns
        -------
        Array of per household values lined up with ``index``.

        See also
        --------
        summary
        _switching_share
        """
        if metric == 'maximum_net_benefit':
            column = f'net_benefit_{name}'
            source = self.gdf[column] if column in self.gdf.columns else pd.Series(0.0, index=self.gdf.index)
            return source.reindex(index).fillna(0.0).to_numpy(dtype=float)

        total = None
        for attr in self._METRIC_ATTRS.get(metric, ()):
            value = getattr(self.techs[name], attr, None)
            if value is None:
                continue
            series = self._tech_series(value, self.gdf.index, default=0.0)
            total = series if total is None else total + series
        if total is None:
            return np.zeros(len(index))
        return total.reindex(index).fillna(0.0).to_numpy(dtype=float)

    def _switching_share(self, name: str) -> pd.Series:
        """Share of a settlement that moves onto a stove, as opposed to already cooking with it.

        Every benefit and cost of a stove is measured against :attr:`base_fuel`, which is the mix of
        what people cook with today weighted by each stove's ``pop_sqkm``. A stove that already has
        adopters in a settlement therefore carries a net-benefit that is diluted by exactly the
        share already on it, because switching those people to what they already use gains nothing.
        Multiplying that diluted net-benefit by the *whole* assigned share credits the existing
        adopters with a switch they never made, which overstates every benefit and cost that
        follows from it.

        What is needed instead is the share of the people who could still switch that actually did,
        which is the assigned share less what was already there, over everyone not already on it.
        Applying that to the diluted net-benefit recovers the benefit of the switches that really
        happen. Settlements where the stove lost ground contribute nothing rather than a negative,
        since the model has no mechanism for moving people back onto their old stove.

        That dilution is a property of the all-stove composite, which carries the stove's own base year
        share. When :meth:`set_base_fuel` narrows the reference to the displaceable stoves the composite
        holds none of it, and the net-benefit it produces is already the gain of one switch rather than a
        diluted one. Dividing by everyone not already on the stove would then inflate it a second time, so
        the plain difference between the assigned and the base year share, which is simply the share that
        moved, is what applies. :attr:`base_fuel_pool_only` records which of the two the reference
        was built as, settlement by settlement, so the pairing cannot fall out of step.

        Parameters
        ----------
        name: str
            Name of the stove.

        Returns
        -------
        Series over :attr:`gdf` holding the share of each settlement that switches onto the stove.

        See also
        --------
        prio
        maximum_net_benefit
        _tech_current_share
        """
        if name in self.gdf.columns:
            assigned = self.gdf[name].fillna(0.0).to_numpy(dtype=float)
        else:
            assigned = np.zeros(len(self.gdf))

        if name in self.techs:
            current = self._tech_current_share(name, self.gdf.index).to_numpy(dtype=float)
        else:
            current = np.zeros(len(self.gdf))

        # Everyone not already cooking with the stove, which is who the switch is drawn from. Where
        # the whole settlement already has it there is nobody left to convert.
        available = 1.0 - current
        switching = np.divide(assigned - current, available,
                              out=np.zeros(len(self.gdf)), where=available > 0)

        # Where the reference holds only the displaceable stoves it is undiluted, so the share that
        # moved applies as it stands.
        pool_only = getattr(self, 'base_fuel_pool_only', None)
        if pool_only is not None:
            pool_only = pd.Series(pool_only, index=self.gdf.index).fillna(False).to_numpy(dtype=bool)
            switching = np.where(pool_only, assigned - current, switching)

        return pd.Series(switching, index=self.gdf.index).clip(lower=0.0, upper=1.0)

    def switching_matrix(self, groupby: str = None, quantity: str = 'Calibrated_pop') -> pd.DataFrame:
        """How many people leave each base year stove for each stove they are assigned.

        The optimization never records this. It scores a stove against :attr:`base_fuel`, one composite per
        settlement, so a switcher carries no memory of what it came off and any split of the switchers across
        the stoves they left is equally optimal. The marginals alone leave that split wide open.

        What closes it is the composite itself. When :meth:`set_base_fuel` narrows the reference to the
        displaceable stoves it weights them by their share of that pool, so the benefit every switcher was
        credited with is the benefit of leaving that mix. Drawing the switchers from the same mix is the only
        split under which the reported benefits are the ones actually earned; any other split would credit
        people with a saving the model did not price. So this is an attribution rather than a measurement, but
        it is the attribution the scoring already assumes.

        Parameters
        ----------
        groupby: str, optional
            Column of :attr:`gdf` to break the matrix down by, for example ``'Name'`` or ``'IsUrban'``.
            Defaults to a single national matrix.
        quantity: str, default 'Calibrated_pop'
            Column of :attr:`gdf` to count in. Pass ``'Households'`` to count households instead.

        Returns
        -------
        Frame of the stoves left down the rows and the stoves moved onto across the columns, carrying the
        ``groupby`` value as a further row level when one is given.

        See also
        --------
        set_base_fuel
        _switching_share
        """
        pool = getattr(self, 'base_fuel_pool', None)
        weights = getattr(self, 'base_fuel_weights', None)
        if not pool or weights is None:
            raise ValueError("No displaceable pool recorded. Run set_base_fuel(displaceable_only=True) "
                             "before asking where switchers came from.")

        # Stoves the optimization can move people onto, which is everything it assigns that is not itself
        # part of the pool being emptied.

        destinations = [name for name, tech in self.techs.items()
                        if name in self.gdf.columns and tech.name not in pool]
        counted = self.gdf[quantity]

        flows = {}
        for target in destinations:
            assigned = self.gdf[target].fillna(0.0)
            current = self._tech_current_share(target, self.gdf.index)
            moved = (assigned - current).clip(lower=0.0) * counted
            for source in pool:
                flows[(source, target)] = moved * weights[source]

        frame = pd.DataFrame(flows)
        if groupby is not None:
            frame = frame.groupby(self.gdf[groupby]).sum()
            frame = frame.stack(level=0, future_stack=True)
            frame.index.names = [groupby, 'left']
            return frame.sort_index()
        totals = frame.sum()
        totals.index.names = ['left', 'moved onto']
        return totals.unstack(level=1)

    def _retain_current_shares(self, gdf, techs: list) -> pd.DataFrame:
        """Determines the share of each stove that is already in use and should be kept in place.

        Future shares describe where each stove should end up, not how many new adopters it needs.
        Without this step the optimization reaches those shares from scratch, which lets it move
        people off a stove they already cook with in order to give the same share to a different
        settlement.

        Parameters
        ----------
        gdf: GeoDataFrame
            The urban or rural settlements currently being assessed in :meth:`conditional_opt`.
        techs: list of str
            Stove names under consideration, including the ``dummy`` placeholder.

        Returns
        -------
        DataFrame indexed like ``gdf`` with one column per stove in ``techs``, holding the share of
        each settlement's population to keep on that stove.

        See also
        --------
        conditional_opt
        _check_tech
        _tech_capacity
        _tech_current_share
        """
        retained = pd.DataFrame(0.0, index=gdf.index, columns=techs)
        total_pop = gdf['Calibrated_pop'].sum()

        for t in techs:
            if t == 'dummy':
                continue

            if not getattr(self.techs[t], 'in_target', False):
                continue

            current = self._tech_current_share(t, gdf.index)
            if not (current > 0).any():
                continue

            feasible = gdf[f'net_benefit_{t}'].notna()
            current = current.where(feasible, 0.0)

            # pop_sqkm is read from the base year rasters while the capacity factor is derived by
            # the model, so the two can disagree
            retained[t] = np.minimum(current, self._tech_capacity(t, gdf.index))

        # A settlement cannot have more than all of its population already served.
        row_total = retained.sum(axis=1)
        over_row = row_total > 1.0
        if over_row.any():
            retained.loc[over_row] = retained.loc[over_row].div(row_total[over_row], axis=0)
            print((f"Scaled back retained shares in {int(over_row.sum()):,} settlements where the current "
                   f"shares summed to more than 100%.").replace(',', ' '))

        kept_pop = float(retained.mul(gdf['Calibrated_pop'], axis=0).to_numpy().sum())
        if kept_pop > 0:
            print((f"\nRetaining current adoption for {kept_pop:,.0f} people "
                   f"({kept_pop / total_pop * 100:.1f}% of the area).").replace(',', ' '))

        return retained

    def conditional_opt(self, urban: bool = True, tol: float =0.001, solver: str = 'decomposition',
                        per_switcher: bool = True):
        """Does a linear optimization with stoves given by the user, using the certified decomposition by default (HiGHS as fallback or alternative).

        Determines where people should be adopting each stove to achieve shares given by `future_share_urban` or
        `future_share_rural`. This is done using a linear optimization where the objective function is to maximize
        net-benefits (by default with the certified price decomposition, falling back to HiGHS when it cannot
        certify the result; a HiGHS method can also be selected through `solver`). This function also calls the :meth:`_check_tech` method to ensure that each stove has a future
        share that is possible. The function adds columns for each stove with values between 0 and 1 in each row, 0
        being 0% of the population having a stove and 1 being that 100% have the stove in the settlement. The function
        has to be run for urban and rural areas separately.

        Parameters
        ----------
        urban: bool, default True
            Determines if the urban or rural settlements are assessed. Default is True (Urban)
        tol: float, default 0.001
            The tolerance given to shares in the linear optmization determining how much each share can differ from
            what the user entered into the future_share_urban` or `future_share_rural`
        solver: str, default 'decomposition'
            ``'decomposition'`` solves the share LP by price decomposition (:func:`onstove._share_lp.solve_share_lp`),
            which only accepts a result it can certify as optimal against a dual bound. When it cannot certify one,
            that tolerance is solved with HiGHS (``'highs-ipm'``) instead. Any other value is passed as the method to
            :func:`scipy.optimize.linprog`; ``'highs-ipm'`` reproduces the earlier HiGHS-only behaviour.
        per_switcher: bool, default True
            Whether to value a stove by what the households moving onto it gain, rather than by what the average
            household in the settlement gains.

        See also
        --------
        run
        _check_tech
        prio
        _switching_share
        """
        tech = []
        share = []

        # Add a dummy technology with a very small share. This stops the optimization to fail, but it is too small to be
        # seen in results
        self.gdf['net_benefit_dummy'] = 0.0
        self.gdf["dummy"] = -1e-12
        tech.append("dummy")
        share.append(1e-12)

        # Run twice in code, urban and rural shares.
        if urban:
            print("\n---URBAN---")
            mask = self.gdf['IsUrban'] > 20
            total_pop = self.gdf.loc[mask[mask].index, "Calibrated_pop"].sum()
            for name, tech_obj in self.techs.items():
                if tech_obj.future_share_urban > 0:
                    share.append(tech_obj.future_share_urban)
                    tech.append(name)
                    if name not in self.gdf.columns:
                        self.gdf[name] = 0.0
        else:
            print("\n---RURAL---")
            mask = self.gdf['IsUrban'] < 20
            total_pop = self.gdf.loc[mask[mask].index, "Calibrated_pop"].sum()
            for name, tech_obj in self.techs.items():
                if tech_obj.future_share_rural > 0:
                    share.append(tech_obj.future_share_rural)
                    tech.append(name)
                    if name not in self.gdf.columns:
                        self.gdf[name] = 0.0

        # Filter data
        res = self.gdf[mask].copy()

        # Determine what people already cook with, so the shares below are reached on top of the
        # base year adoption instead of being redistributed from scratch.
        retained = self._retain_current_shares(res, tech)

        # Ensure shares work
        res, tech, share = self._check_tech(res, tech, share, retained=retained)

        # Filtering out traditional stoves
        tech_filtered = []
        share_filtered = []

        for t, s in zip(tech, share):
            if t == 'dummy' or self.techs[t].in_target:
                tech_filtered.append(t)
                share_filtered.append(s)

        tech = tech_filtered
        share = share_filtered
        retained = retained[tech]

        # Count number of options per row and determine which rows only have one option and which ones do not
        nb_cols = [f'net_benefit_{t}' for t in tech]
        net_benefit_mat = res[nb_cols].to_numpy()
        feasible_mask = ~np.isnan(net_benefit_mat)
        feasible_counts = feasible_mask.sum(axis=1)

        # Settlements where the dummy is the only feasible column have no modern stove available at all (every
        # real net_benefit_{tech} is NaN there). They can never contribute to any target share.
        no_option_mask = feasible_counts <= 1
        if no_option_mask.any():
            no_option_rows = res.index[no_option_mask]
            res = res.loc[~no_option_mask]
            retained = retained.loc[res.index]
            feasible_mask = feasible_mask[~no_option_mask]
            feasible_counts = feasible_counts[~no_option_mask]

        single_option_mask = feasible_counts == 2  # 2 due to dummy
        preassigned_rows = res.index[single_option_mask]
        multioption_rows = res.index[feasible_counts > 2]

        # Share of each settlement that every stove is able to serve
        capacity = pd.DataFrame({t: (self._tech_capacity(t, res.index) if t in self.techs
                                     else pd.Series(1.0, index=res.index)) for t in tech},
                                index=res.index)

        # Determine which stove to pre-assign
        stove_indices = feasible_mask[single_option_mask][:,1:].argmax(axis=1) + 1  # First stove is the dummy
        tech_array = np.array(tech)
        stove_names = tech_array[stove_indices]

        # A single-option settlement is given the share its one feasible stove can actually serve
        # rather than a flat 100%
        preassigned_capacity = capacity.to_numpy()[single_option_mask][np.arange(len(stove_indices)),
                                                                       stove_indices]

        # Update the unfiltered dataframe with preassigned stoves
        row_idx = self.gdf.index.get_indexer(preassigned_rows)
        col_idx_map = {name: i for i, name in enumerate(tech)}
        col_idx = np.array([col_idx_map[t] for t in stove_names], dtype=int)
        gdf_array = self.gdf[tech].to_numpy(copy=True)
        gdf_array[row_idx, col_idx] = preassigned_capacity
        self.gdf[tech] = gdf_array

        # Track population assigned through pre-assignments
        pop_preassigned = res.loc[preassigned_rows, 'Calibrated_pop'].to_numpy()
        achieved_share = np.zeros(len(tech))
        for j, stove in enumerate(tech):
            assigned_to_j = stove_indices == j
            achieved_share[j] = (pop_preassigned[assigned_to_j] * preassigned_capacity[assigned_to_j]).sum()
        total_preassigned = pop_preassigned.sum()

        # TODO: Automatically pre-assign stoves that reach their max_share to all rows they can be used at

        # Only keep the multioption_rows which have not been given a stove yet
        res = res.loc[multioption_rows.intersection(res.index)]
        retained = retained.loc[res.index]
        capacity = capacity.loc[res.index]

        # Numpy arrays needed later for maximization
        populations = res['Calibrated_pop'].to_numpy()
        households = res['Households'].to_numpy()
        remaining_pop = populations.sum()

        # Nothing is left to choose between, for instance when a single stove is targeted and every
        # settlement was therefore pre-assigned above. Report what the pre-assignment reached and
        # stop.
        if len(res) == 0 or remaining_pop <= 0:
            print("Every settlement had a single option and was pre-assigned, so there is nothing left "
                  "to optimize.")
            pop = self.gdf.loc[mask, 'Calibrated_pop'].to_numpy()
            for tech_name, target in zip(tech, share):
                if tech_name == "dummy":
                    continue
                achieved = np.sum(self.gdf.loc[mask, tech_name].to_numpy() * pop) / total_pop
                print(f"{tech_name}: Target = {target:.3f}, Achieved = {achieved:.3f}")
            print("   ")
            del self.gdf["dummy"]
            del self.gdf["net_benefit_dummy"]
            return

        # Recalculate shares of all stoves after pre-assignments have been done
        new_share = [max(0, share[j] * (remaining_pop + total_preassigned) - achieved_share[j]) / remaining_pop
                     if remaining_pop > 0 else 0.0 for j in range(len(tech))]

        # reconciled bounds before solving.
        if remaining_pop > 0:
            new_share = np.asarray(new_share, dtype=float)
            # Most each stove could serve if it took every settlement it is able to reach.
            lp_capacity = capacity.mul(populations, axis=0).sum().to_numpy() / remaining_pop
            # Least each stove must hold, being what its current users already occupy.
            retained_floor = retained.mul(populations, axis=0).sum().to_numpy() / remaining_pop

            out_of_reach = new_share > lp_capacity + tol
            if out_of_reach.any():
                print("\nThe following shares cannot be reached by the settlements left after "
                      "pre-assignment and have been lowered to what those settlements can serve:")
                for j in np.flatnonzero(out_of_reach):
                    if tech[j] != 'dummy':
                        print(f" - {tech[j]}: {new_share[j] * 100:.1f}% -> {lp_capacity[j] * 100:.1f}%")

            new_share = np.maximum(np.minimum(new_share, lp_capacity), retained_floor)

            # Every settlement can only be given away once, so the bands cannot ask for more than
            # the whole remaining population between them. Anything over is taken back off the
            # part of each band that sits above its retained floor.
            if new_share.sum() > 1:
                slack = new_share - retained_floor
                pool = slack.sum()
                if pool > 0:
                    new_share = retained_floor + slack * max(0.0, (1.0 - retained_floor.sum()) / pool)
            new_share = list(new_share)

        # Build optimization vectors using household count
        net_benefit_mat = res[nb_cols].to_numpy() * households[:, None]

        if per_switcher:
            current = np.column_stack([self._tech_current_share(t, res.index).to_numpy() if t in self.techs
                                       else np.zeros(len(res)) for t in tech])

            # Where the reference holds only the displaceable stoves the net-benefit is already the gain of one
            # switch, so dividing would inflate it a second time. Same pairing as _switching_share.
            pool_only = getattr(self, 'base_fuel_pool_only', None)
            if pool_only is not None:
                pool_only = pd.Series(pool_only, index=self.gdf.index).reindex(res.index)
                current[pool_only.fillna(False).to_numpy(dtype=bool)] = 0.0

            net_benefit_mat = net_benefit_mat / np.clip(1.0 - current, 1e-6, None)
            print("Valuing each stove by what the households switching onto it gain, not the settlement average.")

        # Print problem size
        print(f"Settlements: {len(res)}, Stoves: {len(tech) - 1}, "
              f"Variables: {int(np.count_nonzero(~np.isnan(net_benefit_mat))) - len(res)}")

        # The HiGHS matrices are only built when HiGHS runs (the solver asked for, or a fallback
        # from the decomposition), once, and reused for every tolerance.
        highs_lp = None
        highs_method = 'highs-ipm' if solver == 'decomposition' else solver

        if solver == 'decomposition':
            # The dummy column only keeps HiGHS from failing; the decomposition does not need it.
            assert tech[0] == 'dummy'
            dec_cost = -net_benefit_mat[:, 1:] / 1e6
            dec_lower = retained.to_numpy()[:, 1:]
            dec_upper = np.maximum(capacity.to_numpy()[:, 1:], dec_lower)
            dec_share = np.asarray(new_share, dtype=float)[1:]

        # A_ub and b_ub are inequality constraints: the first block ensures the sum of techs in each row is at most
        # 1 (any remainder implicitly stays on the current/traditional stove), the second and third blocks ensure
        # each stove reaches its urban/rural targets +- a tolerance. bounds = limits for each stove on each row
        max_tol = 0.1
        retry_factor = 2
        tol_current = tol

        while True:
            X = None
            run_highs = solver != 'decomposition'
            is_basic = is_infeasible = False

            if solver == 'decomposition':
                start = time()
                dec = solve_share_lp(dec_cost, dec_lower, dec_upper, populations,
                                     (dec_share - tol_current) * remaining_pop,
                                     (dec_share + tol_current) * remaining_pop)
                seconds = time() - start
                if dec.status == 'optimal':
                    print(f"Status: Optimal (decomposition: {dec.iterations} price rounds, {dec.n_tied} tied "
                          f"settlements, gap {dec.objective - dec.bound:.1e}, {seconds:.0f} s)")
                    X = np.column_stack([np.zeros(len(res)), dec.x])
                elif dec.status == 'infeasible':
                    is_infeasible = True
                else:
                    print(f"Decomposition could not certify the result ({dec.message}); "
                          "solving with HiGHS instead.")
                    run_highs = True

            if run_highs:
                if highs_lp is None:
                    highs_lp = self._build_highs_lp(net_benefit_mat, retained, capacity, populations,
                                                    new_share, remaining_pop, tol)
                c_vals, A_ub, b_row_ub, bounds, row_idx_lp, col_idx_lp = highs_lp
                b_ub = np.concatenate([
                    b_row_ub,
                    np.array(
                        [(s + tol_current) * remaining_pop for s in new_share] +
                        [-(s - tol_current) * remaining_pop for s in new_share], dtype=np.float64
                    )
                ])

                solver_options = {
                    "threads": 0
                }

                result = linprog(c=c_vals,
                                 A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                                 method=highs_method, options=solver_options)

                print("Status:", result.message)
                is_basic = ("basic" in result.message.lower())
                # Stoves compete for the same settlements, so bands that are each reachable on their
                # own can still be out of reach together. Widening the tolerance loosens how closely
                # every share has to be met and is the same lever used for a basic solution.
                is_infeasible = ("infeasible" in result.message.lower())

                if result.success:
                    X = np.zeros((len(res), len(tech)))
                    X[row_idx_lp, col_idx_lp] = result.x

            if X is not None:
                # Successful solve: apply results
                self._write_allocation(res.index, tech, X)
                pop = self.gdf.loc[mask, 'Calibrated_pop'].to_numpy()
                for tech_name, target in zip(tech, share):
                    if tech_name == "dummy":
                        continue
                    assign = self.gdf.loc[mask, tech_name].to_numpy()
                    achieved = np.sum(assign * pop) / total_pop
                    print(f"{tech_name}: Target = {target:.3f}, Achieved = {achieved:.3f}")

                print("   ")
                break

            elif is_basic or is_infeasible:
                tol_current *= retry_factor
                reason = "a basic solution" if is_basic else "an infeasible problem"
                print(f"Solver returned {reason}. Increasing tolerance to {tol_current:.5f} and retrying.")

                if tol_current > max_tol:
                    raise ValueError(
                        f"Tolerance exceeded maximum ({max_tol}). Optimization failed. The shares asked for "
                        "cannot be met together by the settlements available, even after loosening how "
                        "closely each one has to be reached. Either lower the future shares of the "
                        "restricted stoves, or add stoves that can serve the same settlements.")

            else:
                raise ValueError(f"Optimization failed: {result.message}")

        del self.gdf["dummy"]
        del self.gdf["net_benefit_dummy"]

    def _build_highs_lp(self, net_benefit_mat, retained, capacity, populations, new_share, remaining_pop, tol):
        """Builds the sparse share LP that :meth:`conditional_opt` hands to :func:`scipy.optimize.linprog`.

        One variable per available (settlement, stove) pair, including the dummy stove. The share
        bands depend on the tolerance, so the caller builds ``b_ub`` from ``b_row_ub``, ``new_share``
        and ``remaining_pop`` at every tolerance it tries; ``tol`` does not change the matrices.

        Returns
        -------
        ``(c_vals, A_ub, b_row_ub, bounds, row_idx_lp, col_idx_lp)``, where ``row_idx_lp`` and
        ``col_idx_lp`` give the settlement and stove position of each variable.

        See also
        --------
        conditional_opt
        """
        valid_mask = ~np.isnan(net_benefit_mat)
        row_idx_lp, col_idx_lp = np.where(valid_mask)
        c_vals = -net_benefit_mat[valid_mask] / 1e6
        var_counter = len(c_vals)
        n_rows = len(populations)
        n_tech = len(new_share)

        # Variable-specific bounds.
        # The lower bound is the share already cooking with the stove, which keeps those people in
        # place instead of letting the optimization move them onto something else to hand the same
        # share to a different settlement. The upper bound is the share the stove is able to serve
        # there: the potential for electricity and biogas, and everyone for the rest.
        lower_bounds = retained.to_numpy()[row_idx_lp, col_idx_lp]
        upper_bounds = capacity.to_numpy()[row_idx_lp, col_idx_lp]
        # Retained adoption is clipped to capacity in _retain_current_shares, so this only guards
        # against floating point noise leaving a lower bound a hair above its upper bound.
        upper_bounds = np.maximum(upper_bounds, lower_bounds)
        bounds = list(zip(lower_bounds, upper_bounds))

        # Builds a sparse matrix (not sure if this messes up accuracy, but makes things much faster).
        # The sparse matrix removes all NaNs, revelant if no biogas or electricity in the settlement
        #
        # Row-level constraint: with in_target == False technologies (e.g. traditional biomass/charcoal) removed
        # from `tech`, any population not assigned to one of the remaining (targeted) technologies implicitly stays
        # on its current/traditional stove.
        data_row = np.ones_like(c_vals)
        A_row_ub = sp.coo_matrix((data_row, (row_idx_lp, np.arange(var_counter))), shape=(n_rows, var_counter)).tocsr()
        b_row_ub = np.ones(n_rows)

        # Determine the inequality constraints
        # Total shares ± tolerance
        data_share = populations[row_idx_lp]
        A_share = sp.coo_matrix((data_share, (col_idx_lp, np.arange(var_counter))), shape=(n_tech, var_counter))
        # Compressing to gain speed
        A_ub = sp.vstack([A_row_ub, A_share, -A_share]).tocsr()

        return c_vals, A_ub, b_row_ub, bounds, row_idx_lp, col_idx_lp

    def _write_allocation(self, rows: pd.Index, tech: list[str], X: np.ndarray) -> None:
        """Writes the solved shares ``X`` (one row per settlement in ``rows``, one column per stove in
        ``tech``, 0 where a stove is unavailable) into :attr:`gdf` in a single assignment.

        See also
        --------
        conditional_opt
        """
        row_pos = self.gdf.index.get_indexer(rows)
        values = self.gdf[tech].to_numpy(dtype=float, copy=True)
        values[row_pos] = X
        self.gdf[tech] = values

    def prio(self, unassigned_threshold: float = 0.5, min_share: float = 0.05):
        """Extracts the technology or technology combinations producing the highest net-benefit in each cell.

        It saves the technology with highest net-benefit in the ``max_benefit_tech`` column of the :attr:`gdf`
        GeoDataframe. This also dictates the benefits and costs extracted in the extract functions. This function is
        only used in cases when :meth:`conditional_opt` method is used.

        The stoves rarely reach everyone in a settlement, either because the shares asked for do not add up to the
        whole population or because a stove runs out of the capacity to serve more of it. The share left over is
        saved in the ``Unassigned`` column, and settlements where it is large enough get ``Unassigned`` added to
        their entry in ``max_benefit_tech`` so that the population still without access is visible in the summary
        and on the maps instead of being dropped.

        Two labels are written. ``max_benefit_tech`` names every stove a settlement holds any share of at all, which
        is what the extract methods and :meth:`summary` read, so that no population goes unaccounted for. The
        optimization often leaves a trace of several stoves in the same settlement, though, which makes that label
        long and turns a map of it into hundreds of near identical categories. ``main_benefit_tech`` therefore names
        at most the two largest stoves holding a meaningful share, and prefixes them with "Mainly" where a
        meaningful part of the settlement is left without a stove, so that "Electricity and Unassigned" reads as
        "Mainly Electricity". It is meant for plotting. Do not summarise on it: the shares it leaves out belong to
        real people who would then be counted nowhere.

        Parameters
        ----------
        unassigned_threshold: float, default 0.5
            How much of a settlement has to be left without a stove before ``Unassigned`` is added to its entry in
            ``max_benefit_tech``. The default only flags settlements where most of the population is still without
            access, which keeps the number of categories on a map down. Use 0 to account for every settlement that
            falls short of full access, or 1 to never flag any.
        min_share: float, default 0.05
            How much of a settlement a stove has to hold before it is named in ``main_benefit_tech``. Applies to the
            unassigned share as well. Raising it gives a map with fewer, broader categories.

        See also
        --------
        conditional_opt
        maximum_net_benefit
        summary
        """
        filtered_techs = [key for key, value in self.techs.items() if getattr(value, "future_share_urban", 0) > 0 or
                          getattr(value, "future_share_rural", 0) > 0]

        relevant_df = self.gdf[filtered_techs].gt(0)
        bool_matrix = relevant_df.to_numpy(dtype=bool)
        tech_names = np.array(relevant_df.columns)
        # Clipped because of potential rounding errors, which would otherwise show up as a
        # negative population without access.
        self.gdf['Unassigned'] = (1 - self.gdf[filtered_techs].sum(axis=1)).clip(lower=0)

        short_of_access = (self.gdf['Unassigned'] > unassigned_threshold).to_numpy()
        self.gdf['max_benefit_tech'] = [
            ' and '.join(list(tech_names[mask]) + (['Unassigned'] if short else [])) if mask.any() else 'Unassigned'
            for mask, short in zip(bool_matrix, short_of_access)]

        # The plotting label
        stove_shares = self.gdf[filtered_techs].fillna(0).to_numpy()
        ranked = np.argsort(-stove_shares, axis=1, kind='stable')[:, :1]
        # Sorted back into column order
        ranked.sort(axis=1)
        top_shares = np.take_along_axis(stove_shares, ranked, axis=1)
        worth_naming = top_shares > min_share
        short_on_map = (self.gdf['Unassigned'] > min_share).to_numpy()
        # Only reachable if min_share is set high enough that nothing at all can clear it; name the settlement
        # after its largest share rather than leaving it blank.
        largest = stove_shares.argmax(axis=1)

        labels = []
        for cols, named, short, big in zip(ranked, worth_naming, short_on_map, largest):
            stoves = [tech_names[c] for c, ok in zip(cols, named) if ok]
            if stoves:
                labels.append(('Mainly ' if short else '') + ' and '.join(stoves))
            elif short:
                labels.append('Unassigned')
            else:
                labels.append(tech_names[big])
        self.gdf['main_benefit_tech'] = labels

        net_benefit_cols = [col for col in self.gdf.columns
                            if 'net_benefit_' in col and not col.endswith('_temp')]
        for col in net_benefit_cols:
            self.gdf[col + '_temp'] = self.gdf[col]

        tech_cols = [col for col in filtered_techs if col in self.gdf.columns]

        # Only the population that actually switches onto a stove gains its net-benefit; those
        # already cooking with it are baked into the base fuel it is measured against.
        share_matrix = np.column_stack([self._switching_share(tech).to_numpy() for tech in tech_cols])

        benefit_matrix = np.column_stack([
            self.gdf.get(f'net_benefit_{tech}_temp', pd.Series(0, index=self.gdf.index)).fillna(0)
            for tech in tech_cols])

        self.gdf['maximum_net_benefit'] = (share_matrix * benefit_matrix).sum(axis=1)

        self.gdf.drop(columns=[col + '_temp' for col in net_benefit_cols], inplace=True, errors='ignore')

    def _check_tech(self, gdf, techs: list, shares: list, retained=None):
        """Checks and modifies the shares given by the user in `future_share_urban` or `future_share_rural` for the
        conditional optimizaton.

        Function does four things: 1) ensures that the share is 100%, if the share is lower the shares of each stove
        will be increased, otherwise decreased, 2) ensures that the entered stoves can reach a total of 100%, 3) ensures
        that restricted stoves that can not reach the entire population have feasible shares, 4) ensures that no stove
        is asked to end up below the share it already holds in the base year. The function reads in a
        geodataframe with the rows currently assessed in :meth:`conditional_opt` method, a list with the stove with
        future shares and a list with the shares of each stove. The function returns new lists, one with the stove names
        and one with the new adjusted shares.

        Parameters
        ----------
        gdf: GeoDataFrame
            Geodataframe created from the main input file including only the rows that correspond to either urban or
            rural areas depending on what the user is running in the :meth:`conditional_opt` method.
        techs: list of Technology
            List of stoves included in the analysis. These stoves are those with either `future_share_urban` or
            `future_share_rural`
        shares:
            Shares of each stove read from `future_share_urban` or `future_share_rural`.
        retained: DataFrame, optional
            Per settlement shares that are already in use and will be kept in place, as built by
            :meth:`_retain_current_shares`. Used as a floor so a stove is never asked to shrink
            below what it already holds. If ``None`` no floor is applied.

        Returns
        -------
        updated_techs
            List stove names
        updated_shares
            List of updated shares

        See also
        --------
        conditional_opt
        """
        # Total Population
        total_pop = gdf['Calibrated_pop'].sum()

        # Population each stove is able to serve in every settlement
        capacity_pop = pd.DataFrame(index=gdf.index)
        for t in techs:
            factor = self._tech_capacity(t, gdf.index) if t in self.techs else 1.0
            capacity_pop[t] = (gdf['Calibrated_pop'] * factor).where(gdf[f"net_benefit_{t}"].notna(), other=0)

        tech_dict = dict(zip(techs, shares))

        # Shares to 100%
        current_sum = sum(tech_dict.values())
        if abs(current_sum - 1) > 1e-9:
            tech_dict = {k: v / current_sum for k, v in tech_dict.items()}
            print("\nThe total share is not 100%, the shares have been updated to ensure the sum is equal to "
                  "100%.")

        max_dict = {t: capacity_pop[t].sum() / total_pop for t in techs}

        # Determine which stoves are restricted and where they are available
        restricted = [t for t in techs if gdf[f"net_benefit_{t}"].isna().any()]

        # Determine population for the restricted stoves per row
        nb_cols = [f"net_benefit_{t}" for t in restricted]

        available_pop = capacity_pop[restricted]

        # Union population, to determine what the max share of the sum of restricted stoves can be
        max_pop_per_row = available_pop.max(axis=1)
        max_total = max_pop_per_row.sum() / total_pop
        max_total = math.floor(max_total * 1000) / 1000

        user_total = sum(max_dict[t] for t in restricted)
        difference = user_total - max_total

        # If we have more population assigned than we can and more than 1 restricted stove
        if difference > 0 and len(restricted) > 1 and sum(tech_dict[t] for t in restricted) > max_total:
            # Get net-benefits for all rows for restricted stoves
            nbs = gdf[nb_cols].values.copy()

            # Replace NaNs with -inf so they are ranked last and ignored during argsort
            nbs[np.isnan(nbs)] = -np.inf

            # Extract share limits for each restricted stove
            limits = np.column_stack([capacity_pop[t].fillna(0).values for t in restricted])

            # Track remaining pop per row
            rem_pop = gdf["Calibrated_pop"].fillna(0).values.copy()

            # Array to store the allocated populations for the restricted stoves
            alloc = np.zeros_like(nbs)

            # Rank stoves from highest to lowest net benefit for each row (descending)
            sorted_idx = np.argsort(-nbs, axis=1)

            # allocation loop
            for choice in range(len(restricted)):
                # Get the column index of the stove ranked at 'choice' for each row
                current_stove_idx = sorted_idx[:, choice]

                # Check if this choice actually has a valid net benefit (not -inf)
                valid_mask = nbs[np.arange(len(gdf)), current_stove_idx] != -np.inf

                # The population limit for the chosen stove in that row
                limit = limits[np.arange(len(gdf)), current_stove_idx]

                # Allocate the minimum of what's remaining vs the stove's capacity limit
                to_allocate = np.minimum(rem_pop, limit)

                # Only allocate if the stove is mathematically valid for that row
                to_allocate[~valid_mask] = 0

                # Add to the stove's total allocation and subtract from remaining population
                alloc[np.arange(len(gdf)), current_stove_idx] += to_allocate
                rem_pop -= to_allocate

            # Update max_dict with the final cascaded shares
            for idx, t in enumerate(restricted):
                max_dict[t] = alloc[:, idx].sum() / total_pop

        # Share of the area each stove already holds in the base year and will keep. This is the
        # floor the shares are held above below, so that reaching a future share means adding to
        # today's adopters rather than replacing them.
        if retained is not None:
            retained_pop = retained.mul(gdf['Calibrated_pop'], axis=0).sum()
            min_dict = {t: float(retained_pop.get(t, 0.0)) / total_pop for t in techs}
        else:
            min_dict = {t: 0.0 for t in techs}

        # Print max capacities, do not include dummy
        print("\nThe max possible shares for each included stove is:")
        for k, v in max_dict.items():
            if k != "dummy":
                current = min_dict[k]
                line = f" - {k}: {v * 100:.1f}%  (Population: {int(round(v * total_pop)):,})"
                if current > 0:
                    line += f", of which {current * 100:.1f}% is already in use"
                print(line.replace(',', ' '))

        max_dict["dummy"] = 0
        min_dict["dummy"] = 0

        # Ensure at least 100% is achievable
        if sum(max_dict.values()) < 1:
            raise ValueError("Impossible to reach a total share of 100%. The stoves have too many restrictions."
                             " Either add additional stoves, or remove some restrictions")

        # Existing adoption cannot be undone, so if it already adds up to more than everyone there
        # is no set of shares that can be reached.
        if sum(min_dict.values()) > 1 + 1e-9:
            raise ValueError(f"The stoves already in use cover {sum(min_dict.values()) * 100:.1f}% of the "
                             "population, which is more than 100%. Check the pop_sqkm of each stove.")

        # A stove can never end up below what it already holds, nor above what it can reach, so
        # clamp every share into that band and then move the difference from 100% around until it
        # closes. Handing a share out (the total came in under 100%) is limited by how much room
        # each stove has left below its maximum, and taking one back (the total came in over) by
        # how far each stove sits above the share it already holds.
        for k in tech_dict:
            tech_dict[k] = min(max(tech_dict[k], min_dict[k]), max_dict[k])

        tol = 1e-9
        for _ in range(100):
            difference = 1.0 - sum(tech_dict.values())
            if abs(difference) <= tol:
                break
            if difference > 0:
                room = {k: max_dict[k] - tech_dict[k] for k in tech_dict if max_dict[k] - tech_dict[k] > tol}
            else:
                room = {k: tech_dict[k] - min_dict[k] for k in tech_dict if tech_dict[k] - min_dict[k] > tol}
            room_sum = sum(room.values())
            if room_sum <= tol:
                raise ValueError("Impossible to reach a total share of 100%. The stoves have too many restrictions."
                                 " Either add additional stoves, or remove some restrictions")
            for k, available in room.items():
                move = min(available, abs(difference) * (available / room_sum))
                tech_dict[k] += move if difference > 0 else -move

        # Print the results
        updated_techs = list(tech_dict.keys())
        updated_shares = list(tech_dict.values())

        if np.allclose(updated_shares, shares, atol=1e-9):
            print("\nThe entered stove shares are:")
        else:
            print("\nThe stove shares have been updated to ensure feasibility:")

        for key in updated_techs:
            if key != "dummy":
                print(f" - {key}: {tech_dict[key] * 100:.1f}% (Population: {int(round(tech_dict[key] * total_pop)):,})"
                      .replace(',', ' '))
        print("\n")

        return gdf, updated_techs, updated_shares

    def get_labels_and_cmap(self, variable: str = 'max_benefit_tech',
                            base_colors: Optional[dict] = None,
                            clean_names: Optional[dict] = None,
                            tech_cols: Optional[list] = None):
        """
        Generates labels and a blended colormap based on the data in the GDF.

        Parameters
        ----------
        variable: str, default 'max_benefit_tech'
            The column in the GDF to analyze.
        base_colors: dict, optional
            Dictionary mapping cleaned names to hex colors.
        clean_names: dict, optional
            Dictionary mapping raw tech names to pretty names.
        tech_cols: list, optional
            List of column names in the GDF representing the technology shares.
        """

        if base_colors is None:
            base_colors = {
                "Biomass": '#E6194B', "Biomass ICS (ND)": '#911EB4', "Biomass ICS (FD)": '#F58231',
                "Pellets ICS (FD)": '#F032E6', "Charcoal": '#00C2C7', "Charcoal ICS": '#AAB900',
                "Biogas": '#3CB44B', "LPG": '#4363D8', "Electricity": '#FFB300'
            }

        if clean_names is None:
            clean_names = {
                'Collected_Traditional_Biomass': 'Biomass',
                'Collected_Improved_Biomass': 'Biomass ICS (ND)',
                'Traditional_Charcoal': 'Charcoal',
                'Biomass Forced Draft': 'Biomass ICS (FD)',
                'Pellets Forced Draft': 'Pellets ICS (FD)'
            }

        if tech_cols is None:
            tech_cols = [
                'Biogas', 'Charcoal ICS', 'Electricity', 'LPG',
                'Pellets Forced Draft', 'Biomass Forced Draft',
                'Collected_Improved_Biomass', 'Collected_Traditional_Biomass', "Charcoal"
            ]

        def blend_colors(c1, c2):
            return mc.to_hex((np.array(mc.to_rgb(c1)) + np.array(mc.to_rgb(c2))) / 2)

        def lighten_color(c, amount: float = 0.45):
            """Mixes a colour towards white, used to mark a settlement that is only partly served."""
            rgb = np.array(mc.to_rgb(c))
            return mc.to_hex(rgb + (1.0 - rgb) * amount)

        available_tech_cols = [col for col in tech_cols if col in self.gdf.columns]

        labels = {}
        cmap = {}
        unique_cats = self.gdf[variable].dropna().unique()

        for cat in unique_cats:
            # Clean the raw category string immediately
            cat_str = str(cat).strip()

            # prio's plotting label marks a settlement that is only partly served with a "Mainly" prefix. Keep it
            # out of the way while the stove names are worked out, then put it back, so that "Mainly X" stays
            # distinct from "X" instead of collapsing onto it.
            partly_served = cat_str.startswith('Mainly ')
            body = cat_str[len('Mainly '):] if partly_served else cat_str

            parts = [p.strip() for p in body.split(" and ")]
            if len(parts) > 2:
                # A label naming more than two stoves is too long for a legend, so it is cut down to the two
                # holding the most population across the settlements in this category.
                subset = self.gdf[self.gdf[variable] == cat]
                ranked = [c for c in available_tech_cols if c in parts] or available_tech_cols
                parts = sorted(subset[ranked].sum().nlargest(2).index.tolist())

            new_label = " and ".join(clean_names.get(p, p) for p in parts)
            if partly_served:
                new_label = f'Mainly {new_label}'

            labels[cat] = new_label

            # "Mainly X" from prio's plotting label is X with part of the settlement still without a stove. The
            # colour is looked up under the stove's own name and then lightened, so a partly served settlement
            # reads as a paler shade of the same colour instead of falling through to grey.
            partly_served = new_label.startswith('Mainly ')
            lookup = new_label[len('Mainly '):] if partly_served else new_label

            if " and " in lookup:
                parts = lookup.split(" and ")
                t1 = parts[0].strip()
                t2 = parts[1].strip()

                c1 = base_colors.get(t1)
                c2 = base_colors.get(t2)

                if c1 and c2:
                    color = blend_colors(c1, c2)
                else:
                    color = "#999999"  # Fallback if a base color is missing
            else:
                color = base_colors.get(lookup.strip(), "#999999")

            if partly_served and color != "#999999":
                color = lighten_color(color)

            cmap[cat] = color
            cmap[new_label] = color

        return labels, cmap

    def plot(self, variable: str, metric='mean',
             labels: Optional[dict[str, str]] = None,
             cmap: Union[dict[str, str], str] = 'viridis',
             cumulative_count: Optional[tuple[float, float]] = None,
             quantiles: Optional[tuple[float]] = None,
             nodata: Union[float, int] = np.nan,
             admin_layer: Optional[Union[gpd.GeoDataFrame, VectorLayer]] = None,
             title: Optional[str] = None,
             legend: bool = True, legend_title: str = '', legend_cols: int = 1,
             legend_position: tuple[float, float] = (1.02, 0.6),
             legend_prop: Optional[dict] = None,
             stats: bool = False,
             stats_kwargs: Optional[dict] = None,
             scale_bar: Optional[dict] = None, north_arrow: Optional[dict] = None,
             ax: Optional['matplotlib.axes.Axes'] = None,
             figsize: tuple[float, float] = (6.4, 4.8),
             rasterized: bool = True,
             dpi: float = 150, save_as: Optional[str] = None,
             save_style: bool = False, style_classes: int = 5) -> matplotlib.axes.Axes:
        """Plots a map from a desired column ``variable`` from the :attr:`gdf`.

        The map can be for categorical or continuous data. If categorical, a legend will be created with the colors
        of the categories. If continuous, a color bar will be created with the range of the data. For continuous data a
        ``metric`` parameter can be passed indicating the desired statistic to be visualized. Moreover, continuous
        data can be presented using ``cumulative_count`` or ``quantiles``.

        Parameters
        ----------
        variable: str
            The column name from the :attr:`gdf` to plot.
        metric: str, default 'mean'
            Metric to use to aggregate data. It is only used for continuous data. For available metrics see
            :meth:`create_layer`.
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the data categories. It is only used for categorical data---
            see :meth:`create_layer`.
        cmap: dictionary of str key-value pairs or str, default 'viridis'
            Dictionary with the colors to use for each data category if the data is categorical---see
            :meth:`create_layer`. If the data is continuous, then a name of a color scale accepted by
            :doc:`matplotlib<matplotlib:tutorials/colors/colormaps>` should be passed.
        cumulative_count: array-like of float, optional
            List of lower and upper limits to consider for the cumulative count. If defined the map will be displayed
            with the cumulative count representation of the data.

            .. seealso::
               :meth:`RasterLayer.cumulative_count`

        quantiles: array-like of float, optional
            Quantile or sequence of quantiles to compute, which must be between 0 and 1 inclusive
            (``quantiles=(0.25, 0.5, 0.75, 1)``). If defined the map will be displayed with the quantiles
            representation of the data.

            .. seealso::
               :meth:`RasterLayer.quantiles`

        nodata: float or int, default ```np.nan`
            Defines nodata values to be ignored when plotting.
        admin_layer: gpd.GeoDataFrame or VectorLayer, optional
            The administrative boundaries to plot as background. If no ``admin_layer`` is provided then the
            :attr:``mask_layer`` will be used if available, if not then no boundaries will be plotted.
        title: str, optional
            The title of the plot.
        legend: bool, default False
            Whether to display a legend---only applicable for categorical data.
        legend_title: str, default ''
            Title of the legend.
        legend_cols: int, default 1
            Number of columns to divide the rows of the legend.
        legend_position: array-like of float, default (1.05, 1)
            Position of the upper-left corner of the legend measured in fraction of `x` and `y` axis.
        legend_prop: dict
            Dictionary with the font properties of the legend. It can contain any property accepted by the ``prop``
            parameter from :doc:`matplotlib.pyplot.legend<matplotlib:api/_as_gen/matplotlib.pyplot.legend>`. It
            defaults to ``{'title': {'size': 12, 'weight': 'bold'}, 'size': 12}``.
        stats: bool, default False
            Whether to display the statistics of the analysis in the map.
        stats_kwargs: dictionary, optional
            Dictionary of arguments to control the position and style of the statistics box.

            .. code-block::
                :caption: ``stats_kwargs`` default arguments

                {'extra_stats': None, 'stats_position': (1.02, 0.9),
                 'pad': 0, 'sep': 6, 'fontsize': 10,
                'fontcolor': 'black', 'fontweight': 'normal',
                'box_props': dict(boxstyle='round',
                                  facecolor='#f1f1f1ff',
                                  edgecolor='lightgray')}

            .. code-block::
                :caption: ``stats_kwargs`` other options

                {'extra_stats': dict('StatA': value),
                'fontsize': 10, 'stats_position': (1, 0.9),
                'pad': 2, 'sep': 0, 'fontcolor': 'black',
                'fontweight': 'normal',
                'box_props': dict(facecolor='lightyellow',
                                  edgecolor='black',
                                  alpha=1,
                                  boxstyle="sawtooth")}

        scale_bar: dict, optional
            Dictionary with the parameters needed to create a :class:`ScaleBar`. If not defined, no scale bar will be
            displayed.

            .. code-block::
               :caption: Scale bar dictionary example

               dict(size=1000000, style='double',
                    textprops=dict(size=8), location=(1, 0),
                    linekw=dict(lw=1, color='black'),
                    extent=0.01)

            .. Note::
               See :func:`onstove.scale_bar` for more details

        north_arrow: dict, optional
            Dictionary with the parameters needed to create a north arrow icon in the map. If not defined, the north
            icon wont be displayed.

            .. code-block::
               :caption: North arrow dictionary example

               dict(size=30, location=(0.92, 0.92), linewidth=0.5)

            .. Note::
               See :func:`onstove.north_arrow` for more details

        ax: matplotlib.axes.Axes, optional
            A matplotlib axes instance can be passed in order to overlay layers in the same axes.
        figsize: tuple of floats, default (6.4, 4.8)
            The size of the figure in inches.
        rasterized: bool, default True
            Whether to rasterize the output.It converts vector graphics into a raster image (pixels). It can speed up
            rendering and produce smaller files for large data sets---see more at
            :doc:`matplotlib:gallery/misc/rasterization_demo`.
        dpi: int, default 150
            The resolution of the figure in dots per inch.
        save_as: str, optional
            If a string is passed, then the map will be saved with that name and extension file in
            the:attr:`output_directory` as ``name.pdf``, ``name.png``, ``name.svg``, etc.
        save_style: bool, default False
            Whether to save the style of the plot as a ``.sld`` file---see :meth:`onstove.RasterLayer.save_style`.
        style_classes: int, default 5
            number of classes to include in the ``.sld`` style.

        Returns
        -------
        matplotlib.axes.Axes
            The axes of the figure.

        Examples
        --------
        >>> africa = OnStove('results.pkl')
        ...
        >>> cmap = {'Biomass ICS (ND)': '#6F4070',
        ...         'LPG': '#66C5CC',
        ...         'Biomass': '#FFB6C1',
        ...         'Biomass ICS (FD)': '#af04b3',
        ...         'Pellets ICS (FD)': '#ef02f5',
        ...         'Charcoal': '#364135',
        ...         'Charcoal ICS': '#d4bdc5',
        ...         'Biogas': '#73AF48',
        ...         'Biogas and Biomass ICS (ND)': '#F6029E',
        ...         'Biogas and Biomass ICS (FD)': '#F6029E',
        ...         'Biogas and Pellets ICS (FD)': '#F6029E',
        ...         'Biogas and LPG': '#0F8554',
        ...         'Biogas and Biomass': '#266AA6',
        ...         'Biogas and Charcoal': '#3B05DF',
        ...         'Biogas and Charcoal ICS': '#3B59DF',
        ...         'Electricity': '#CC503E',
        ...         'Electricity and Biomass ICS (ND)': '#B497E7',
        ...         'Electricity and Biomass ICS (FD)': '#B497E7',
        ...         'Electricity and Pellets ICS (FD)': '#B497E7',
        ...         'Electricity and LPG': '#E17C05',
        ...         'Electricity and Biomass': '#FFC107',
        ...         'Electricity and Charcoal ICS': '#660000',
        ...         'Electricity and Biogas': '#f97b72',
        ...         'Electricity and Charcoal': '#FF0000'}
        ...
        >>>   labels = {'Biogas and Electricity': 'Electricity and Biogas',
        ...             'Collected Traditional Biomass': 'Biomass',
        ...             'Collected Improved Biomass': 'Biomass ICS (ND)',
        ...             'Traditional Charcoal': 'Charcoal',
        ...             'Biomass Forced Draft': 'Biomass ICS (FD)',
        ...             'Pellets Forced Draft': 'Pellets ICS (FD)'}
        ...
        >>> scale_bar_prop = dict(size=1000000, style='double', textprops=dict(size=8),
        ...                       linekw=dict(lw=1, color='black'), extent=0.01)
        >>> north_arow_prop = dict(size=30, location=(0.92, 0.92), linewidth=0.5)
        ...
        >>> africa.plot('max_benefit_tech', labels=labels, cmap=cmap,
        ...             stats=True,
        ...             legend=True, legend_position=(0.03, 0.47),
        ...             legend_title='Maximum benefit cooking technology',
        ...             legend_prop={'title': {'size': 10, 'weight': 'bold'}, 'size': 10},
        ...             scale_bar=scale_bar_prop, north_arrow=north_arow_prop,
        ...             figsize=(16, 9), dpi=300, rasterized=True)

        .. figure:: ../images/max_benefit_tech.png
           :width: 700
           :alt: max benefit cooking technology over SSA created with OnStove
           :align: center

        See also
        --------
        create_layer
        to_image
        to_raster
        RasterLayer.plot
        VectorLayer.plot
        """
        raster, codes, cmap = self.create_layer(variable, labels=labels, cmap=cmap,
                                                metric=metric, nodata=nodata)
        if isinstance(admin_layer, gpd.GeoDataFrame):
            admin_layer = admin_layer
        elif isinstance(self.mask_layer, VectorLayer):
            admin_layer = self.mask_layer.data
        else:
            admin_layer = None

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize)

        if stats:
            self._add_statistics(ax, variable=variable, kwargs=stats_kwargs)

        ax = raster.plot(cmap=cmap, cumulative_count=cumulative_count,
                         quantiles=quantiles,
                         categories=codes, legend_position=legend_position,
                         admin_layer=admin_layer, title=title, legend=legend,
                         legend_title=legend_title, legend_cols=legend_cols, rasterized=rasterized,
                         ax=ax, legend_prop=legend_prop, scale_bar=scale_bar, north_arrow=north_arrow)

        if save_style:
            if codes:
                categories = {v: f"{v} = {k}" for k, v in codes.items()}
                quantiles = None
            else:
                categories = False
            raster.save_style(os.path.join(self.output_directory, 'Output'),
                              cmap=cmap, quantiles=quantiles, categories=categories,
                              classes=style_classes)

        if isinstance(save_as, str):
            plt.savefig(os.path.join(self.output_directory, save_as), dpi=dpi, bbox_inches='tight', transparent=True)

        return ax

    def _add_statistics(self, ax, variable='max_benefit_tech', kwargs: Optional[dict] = None):
        _kwargs = {'extra_stats': None, 'stats_position': (1.02, 0.9), 'pad': 0, 'sep': 6,
                   'fontsize': 10, 'fontcolor': 'black', 'fontweight': 'normal', 'variable': None,
                   'box_props': dict(boxstyle='round', facecolor='#f1f1f1ff', edgecolor='lightgray')}
        if kwargs is not None:
            _kwargs = deep_update(_kwargs, kwargs)

        font_props = dict(fontsize=_kwargs['fontsize'], color=_kwargs['fontcolor'], weight=_kwargs['fontweight'])

        extra_text = []
        extra_values = []
        if isinstance(_kwargs['extra_stats'], dict):
            for name, stat in _kwargs['extra_stats'].items():
                extra_text.append(TextArea(name, textprops=font_props))
                extra_values.append(TextArea(stat, textprops=font_props))

        stats_variable = _kwargs.get('variable')
        if stats_variable is None:
            stats_variable = 'max_benefit_tech' if 'max_benefit_tech' in self.gdf.columns else variable
        summary = self.summary(total=True, pretty=False, variable=stats_variable, remove_none=True)
        deaths = TextArea("Deaths avoided", textprops=font_props)
        health = TextArea("Health costs avoided", textprops=font_props)
        emissions = TextArea("Emissions avoided", textprops=font_props)
        time = TextArea("Time saved", textprops=font_props)
        # costs = TextArea("Total system cost", textprops=font_props)

        texts_vbox = VPacker(children=[deaths, health, emissions, time, *extra_text], pad=0, sep=6)

        deaths_avoided = summary.loc['total', 'deaths_avoided']
        health_costs_avoided = summary.loc['total', 'health_costs_avoided'] / 1000
        reduced_emissions = summary.loc['total', 'reduced_emissions']
        time_saved = summary.loc['total', 'time_saved']
        # total_costs = (summary.loc['total', 'investment_costs'] + summary.loc['total', 'fuel_costs'] +
                       # summary.loc['total', 'om_costs'] - summary.loc['total', 'salvage_value'])

        deaths = TextArea(f"{deaths_avoided:,.0f} pp/yr", textprops=font_props)
        health = TextArea(f"{health_costs_avoided:,.2f} BUS$", textprops=font_props)
        emissions = TextArea(f"{reduced_emissions:,.2f} Mton", textprops=font_props)
        time = TextArea(f"{time_saved:,.2f} h/hh.day", textprops=font_props)
        # costs = TextArea(f"{total_costs:,.2f} MUS$", textprops=font_props)

        values_vbox = VPacker(children=[deaths, health, emissions, time, *extra_values], pad=0, sep=6, align='right')

        hvox = HPacker(children=[texts_vbox, values_vbox], pad=_kwargs['pad'], sep=_kwargs['sep'])

        ab = AnnotationBbox(hvox, _kwargs['stats_position'],
                            xycoords='axes fraction',
                            box_alignment=(0, 1),
                            pad=0.0,
                            bboxprops=_kwargs['box_props'])

        ax.add_artist(ab)

    def to_image(self, variable: str, name: str, metric='mean',
             labels: Optional[dict[str, str]] = None,
             cmap: Union[dict[str, str], str] = 'viridis',
             cumulative_count: Optional[tuple[float, float]] = None,
             quantiles: Optional[tuple[float]] = None,
             nodata: Union[float, int] = np.nan,
             admin_layer: Optional[Union[gpd.GeoDataFrame, VectorLayer]] = None,
             title: Optional[str] = None,
             legend: bool = True, legend_title: str = '', legend_cols: int = 1,
             legend_position: tuple[float, float] = (1.02, 0.6),
             legend_prop: dict = {'title': {'size': 12, 'weight': 'bold'}, 'size': 12},
             stats: bool = False,
             stats_kwargs: Optional[dict] = None,
             scale_bar: Optional[dict] = None, north_arrow: Optional[dict] = None,
             figsize: tuple[float, float] = (6.4, 4.8),
             rasterized: bool = True,
             dpi: float = 150):
        """Saves a map from a desired column ``variable`` from the :attr:`gdf` into an image file.

        The map can be for categorical or continuous data. If categorical, a legend will be created with the colors
        of the categories. If continuous, a color bar will be created with the range of the data. For continuous data a
        ``metric`` parameter can be passed indicating the desired statistic to be visualized. Moreover, continuous
        data can be presented using ``cumulative_count`` or ``quantiles``.

        Parameters
        ----------
        variable: str
            The column name from the :attr:`gdf` to plot.
        name: str
            The map will be saved with that name and extension file in
            the:attr:`output_directory` as ``name.pdf``, ``name.png``, ``name.svg``, etc.
        metric: str, default 'mean'
            Metric to use to aggregate data. It is only used for continuous data. For available metrics see
            :meth:`create_layer`.
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the data categories. It is only used for categorical data---
            see :meth:`create_layer`.
        cmap: dictionary of str key-value pairs or str, default 'viridis'
            Dictionary with the colors to use for each data category if the data is categorical---see
            :meth:`create_layer`. If the data is continuous, then a name of a color scale accepted by
            :doc:`matplotlib<matplotlib:tutorials/colors/colormaps>` should be passed.
        cumulative_count: array-like of float, optional
            List of lower and upper limits to consider for the cumulative count. If defined the map will be displayed
            with the cumulative count representation of the data.

            .. seealso::
               :meth:`RasterLayer.cumulative_count`

        quantiles: array-like of float, optional
            Quantile or sequence of quantiles to compute, which must be between 0 and 1 inclusive
            (``quantiles=(0.25, 0.5, 0.75, 1)``). If defined the map will be displayed with the quantiles
            representation of the data.

            .. seealso::
               :meth:`RasterLayer.quantiles`

        nodata: float or int, default ```np.nan`
            Defines nodata values to be ignored when plotting.
        admin_layer: gpd.GeoDataFrame or VectorLayer, optional
            The administrative boundaries to plot as background. If no ``admin_layer`` is provided then the
            :attr:``mask_layer`` will be used if available, if not then no boundaries will be plotted.
        title: str, optional
            The title of the plot.
        legend: bool, default False
            Whether to display a legend---only applicable for categorical data.
        legend_title: str, default ''
            Title of the legend.
        legend_cols: int, default 1
            Number of columns to divide the rows of the legend.
        legend_position: array-like of float, default (1.05, 1)
            Position of the upper-left corner of the legend measured in fraction of `x` and `y` axis.
        legend_prop: dict
            Dictionary with the font properties of the legend. It can contain any property accepted by the ``prop``
            parameter from :doc:`matplotlib.pyplot.legend<matplotlib:api/_as_gen/matplotlib.pyplot.legend>`. It
            defaults to ``{'title': {'size': 12, 'weight': 'bold'}, 'size': 12}``.
        stats: bool, default False
            Whether to display the statistics of the analysis in the map.
            .. code-block::
                :caption: ``stats_kwargs`` default arguments

                {'extra_stats': None, 'stats_position': (1.02, 0.9),
                 'pad': 0, 'sep': 6, 'fontsize': 10,
                'fontcolor': 'black', 'fontweight': 'normal',
                'box_props': dict(boxstyle='round',
                                  facecolor='#f1f1f1ff',
                                  edgecolor='lightgray')}

            .. code-block::
                :caption: ``stats_kwargs`` other options

                {'extra_stats': dict('StatA': value),
                'fontsize': 10, 'stats_position': (1, 0.9),
                'pad': 2, 'sep': 0, 'fontcolor': 'black',
                'fontweight': 'normal',
                'box_props': dict(facecolor='lightyellow',
                                  edgecolor='black',
                                  alpha=1,
                                  boxstyle="sawtooth")}

        scale_bar: dict, optional
            Dictionary with the parameters needed to create a :class:`ScaleBar`. If not defined, no scale bar will be
            displayed.

            .. code-block::
               :caption: Scale bar dictionary example

               dict(size=1000000, style='double',
                    textprops=dict(size=8), location=(1, 0),
                    linekw=dict(lw=1, color='black'),
                    extent=0.01)

            .. Note::
               See :func:`onstove.scale_bar` for more details

        north_arrow: dict, optional
            Dictionary with the parameters needed to create a north arrow icon in the map. If not defined, the north
            icon won't be displayed.

            .. code-block::
               :caption: North arrow dictionary example

               dict(size=30, location=(0.92, 0.92), linewidth=0.5)

            .. Note::
               See :func:`onstove.north_arrow` for more details

        figsize: tuple of floats, default (6.4, 4.8)
            The size of the figure in inches.
        rasterized: bool, default True
            Whether to rasterize the output.It converts vector graphics into a raster image (pixels). It can speed up
            rendering and produce smaller files for large data sets---see more at
            :doc:`matplotlib:gallery/misc/rasterization_demo`.
        dpi: int, default 150
            The resolution of the figure in dots per inch.
        """
        raster, codes, cmap = self.create_layer(variable, name=name, labels=labels, cmap=cmap, metric=metric,
                                                nodata=nodata)
        if isinstance(admin_layer, gpd.GeoDataFrame):
            admin_layer = admin_layer
        elif not admin_layer:
            admin_layer = self.mask_layer.data

        fig, ax = plt.subplots(1, 1, figsize=figsize)
        if stats:
            self._add_statistics(ax, variable=variable, kwargs=stats_kwargs)
        name = os.path.join(self.output_directory, name)
        raster.save_image(name=name, cmap=cmap, cumulative_count=cumulative_count,
                          quantiles=quantiles, categories=codes, legend_position=legend_position,
                          admin_layer=admin_layer, title=title, ax=ax, dpi=dpi,
                          legend=legend, legend_title=legend_title, legend_cols=legend_cols, rasterized=rasterized,
                          scale_bar=scale_bar, north_arrow=north_arrow, legend_prop=legend_prop)

    def summary(self, total: bool = True, pretty: bool = True, labels: Optional[dict] = None,
                variable: str = 'max_benefit_tech', remove_none: bool = False) -> pd.DataFrame:
        """Creates a summary of the results grouped by the selected categorical `variable`.

        The method uses the categorical `variable` provided to group selected results of the :attr:`gdf` dataframe. It
        produces summary values for the 'Calibrated_pop', 'Households', 'maximum_net_benefit', 'deaths_avoided',
        'health_costs_avoided', 'time_saved', 'opportunity_cost_gained', 'reduced_emissions', 'emissions_costs_saved',
        'investment_costs', 'fuel_costs', 'om_costs' and 'salvage_value' columns of the :attr:`gdf`.

        Parameters
        ----------
        total: boolean, default `True`
            If `True` it will include a 'Total' row in the summary dataframe, with totals for all parameters.
        pretty: boolean, default `True`
            If `True` the names of the columns in hte summary will be presented with enhanced names. Tha names will be:
            'Max benefit technology', 'Population (Million)', 'Households (Millions)', 'Total net benefit (MUSD)',
            'Total deaths avoided (pp/yr)', 'Health costs avoided (MUSD)', 'hours/hh.day',
            'Opportunity cost avoided (MUSD)', 'Reduced emissions (Mton CO2eq)', 'Emissions costs saved (MUSD)',
            'Investment costs (MUSD)', 'Fuel costs (MUSD)', 'O&M costs (MUSD)'and 'Salvage value (MUSD)'.
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the data categories.

            .. code-block:: python
               :caption: Example of ``labels`` dictionary

               {'Collected Traditional Biomass': 'Biomass',
               'Collected Improved Biomass': 'Biomass ICS (ND)',
               'Traditional Charcoal': 'Charcoal',
               'Biomass Forced Draft': 'Biomass ICS (FD)',
               'Pellets Forced Draft': 'Pellets ICS (FD)'}

        variable: str, defalut 'max_benefit_tech'
            Categorical variable used to group and summarize the data.
        remove_none: boolean, default `False`
            If `True` ```na`` and ``None`` values are ignored.

        Returns
        -------
        pd.DataFrame
            A dataframe containing the summary information grouped by the selected `variable`.
        """
        dff = self.gdf.copy()

        if labels is not None:
            dff = self._re_name(dff, labels, variable)
            dff.rename(columns=labels, inplace=True)

        # Split combined stoves into separate rows
        dff[variable] = dff[variable].astype(str)
        dff['split_cats'] = dff[variable].str.split(' and ')
        dff = dff.explode('split_cats').rename(columns={'split_cats': 'category'})

        # Get share values from columns matching stove names
        share_values = dff.to_numpy()
        cat_cols = list(dff.columns)
        category_idx = [cat_cols.index(cat) if cat in cat_cols else None for cat in dff['category']]
        shares = np.array([row[idx] if idx is not None else 0 for row, idx in zip(share_values, category_idx)])
        dff['share'] = shares

        households_raw = dff['Households'].copy()

        scale_cols = ['Calibrated_pop', 'Households', 'maximum_net_benefit', 'deaths_avoided',
                      'health_costs_avoided', 'time_saved', 'opportunity_cost_gained',
                      'reduced_emissions', 'emission_costs_avoided', 'investment_costs',
                      'fuel_costs', 'om_costs', 'salvage_value']
        benefit_cols = [c for c in scale_cols if c not in ('Calibrated_pop', 'Households')]

        # Population and households do split between the stoves of a settlement in proportion to their shares.
        dff[['Calibrated_pop', 'Households']] = dff[['Calibrated_pop', 'Households']].multiply(dff['share'], axis=0)

        # Benefits and costs do not. Each stove carries its own attributes, holding the value per household of a
        # full transition onto it, and those differ widely between stoves. Splitting a settlement's combined total
        # in proportion to the shares would credit every stove with the others' performance, and would apply the
        # share a second time on top of the one the extract methods already applied, which understates the totals
        # wherever a settlement is not fully served. Each stove's contribution is therefore rebuilt from its own
        # attributes here. Categories that are not stoves, ``Unassigned`` above all, keep a contribution of zero.
        category_of = {name: (labels.get(name, name.replace('_', ' ')) if labels is not None else name)
                       for name in self.techs}
        category_arr = dff['category'].to_numpy()
        rebuilt = {col: np.zeros(len(dff)) for col in benefit_cols}
        for name in self.techs:
            rows = category_arr == category_of[name]
            if not rows.any():
                continue
            index = dff.index[rows]
            switching = self._switching_share(name).reindex(index).fillna(0.0).to_numpy()
            for col in benefit_cols:
                rebuilt[col][rows] = self._tech_metric(name, col, index) * switching
        for col in benefit_cols:
            dff[col] = rebuilt[col]

        # Update grouping variable
        dff[variable] = dff['category']
        dff.drop(columns=['category', 'share'], inplace=True)

        for col in ['maximum_net_benefit', 'deaths_avoided', 'health_costs_avoided', 'time_saved',
                    'opportunity_cost_gained', 'reduced_emissions', 'emission_costs_avoided',
                    'investment_costs', 'fuel_costs', 'om_costs', 'salvage_value']:
            dff[col] *= households_raw

        agg_map = {
            'Calibrated_pop': lambda x: np.nansum(x) / 1000000,
            'Households': lambda x: np.nansum(x) / 1000000,
            'maximum_net_benefit': lambda x: np.nansum(x) / 1000000,
            'deaths_avoided': 'sum',
            'health_costs_avoided': lambda x: np.nansum(x) / 1000000,
            'time_saved': 'sum',
            'opportunity_cost_gained': lambda x: np.nansum(x) / 1000000,
            'reduced_emissions': lambda x: np.nansum(x) / 1000000000,
            'emission_costs_avoided': lambda x: np.nansum(x) / 1000000,
            'investment_costs': lambda x: np.nansum(x) / 1000000,
            'fuel_costs': lambda x: np.nansum(x) / 1000000,
            'om_costs': lambda x: np.nansum(x) / 1000000,
            'salvage_value': lambda x: np.nansum(x) / 1000000,
        }

        summary = dff.groupby(variable).agg(agg_map)

        # Report the population without access across every settlement, not only the ones that passed the
        # threshold to be labelled Unassigned on the maps, so that the population in the summary adds up to the
        # whole study area. Note this was previously written through a chained assignment
        # (``summary.loc[row][col] = ...``), which silently does nothing on current pandas.
        if 'Unassigned' in self.gdf.columns:
            no_access_pop = float((self.gdf['Calibrated_pop'] * self.gdf['Unassigned']).sum()) / 1000000
            no_access_hh = float((self.gdf['Households'] * self.gdf['Unassigned']).sum()) / 1000000
            if no_access_pop > 0:
                if 'Unassigned' not in summary.index:
                    summary.loc['Unassigned'] = 0.0
                summary.loc['Unassigned', 'Calibrated_pop'] = no_access_pop
                summary.loc['Unassigned', 'Households'] = no_access_hh

        if remove_none:
            summary.drop('Unassigned', errors='ignore', inplace=True)
        summary.reset_index(inplace=True)
        if total:
            total_row = summary[summary.columns[1:]].sum().rename('total')
            total_row[variable] = 'total'
            summary = pd.concat([summary, total_row.to_frame().T], ignore_index=False)

        summary['time_saved'] /= (summary['Households'] * 1000000 * 365)
        if pretty:
            summary.rename(columns={
                variable: 'Max benefit technology',
                'Calibrated_pop': 'Population (Million)',
                'Households': 'Households (Millions)',
                'maximum_net_benefit': 'Total net benefit (MUSD)',
                'deaths_avoided': 'Total deaths avoided (pp/yr)',
                'health_costs_avoided': 'Health costs avoided (MUSD)',
                'time_saved': 'hours/hh.day',
                'opportunity_cost_gained': 'Opportunity cost avoided (MUSD)',
                'reduced_emissions': 'Reduced emissions (Mton CO2eq)',
                'emission_costs_avoided': 'Emission costs avoided (MUSD)',
                'investment_costs': 'Investment costs (MUSD)',
                'fuel_costs': 'Fuel costs (MUSD)',
                'om_costs': 'O&M costs (MUSD)',
                'salvage_value': 'Salvage value (MUSD)'
            }, inplace=True)

        return summary

    def plot_split(self, labels: Optional[dict[str, str]] = None,
                   cmap: Optional[dict[str, str]] = None,
                   x_variable: str = 'Calibrated_pop',
                   fill: str = 'max_benefit_tech',
                   ascending: bool = True,
                   orientation: str = 'horizontal',
                   font_args: Optional[dict] = None,
                   annotation_kwargs: Optional[dict] = None,
                   labs_kwargs: Optional[dict] = None,
                   legend_kwargs: Optional[dict] = None,
                   theme_name: str = 'minimal',
                   height: float = 1.5, width: float = 2.5,
                   save_as: Optional[str] = None,
                   dpi: int = 150) -> 'matplotlib.Figure':
        """Displays a bar plot with the population or households share using the technologies with highest net-benefits
        over the study area.

        Parameters
        ----------
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the data categories.

            .. code-block:: python
               :caption: Example of ``labels`` dictionary

               {'Collected Traditional Biomass': 'Biomass',
               'Collected Improved Biomass': 'Biomass ICS (ND)',
               'Traditional Charcoal': 'Charcoal',
               'Biomass Forced Draft': 'Biomass ICS (FD)',
               'Pellets Forced Draft': 'Pellets ICS (FD)'}

        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for each technology.

            .. code-block:: python
               :caption: Example of ``cmap`` dictionary

               {'Biomass ICS (ND)': '#6F4070',
               'LPG': '#66C5CC',
               'Biomass': '#FFB6C1',
               'Biomass ICS (FD)': '#af04b3',
               'Pellets ICS (FD)': '#ef02f5',
               'Charcoal': '#364135',
               'Charcoal ICS': '#d4bdc5',
               'Biogas': '#73AF48'}

        x_variable: str, default 'Calibrated_pop'
            The variable to use in the x axis. Two options are available ``Calibrated_pop`` and ``Households``.
        fill: str, default 'max_benefit_tech'
            Categorical variable used to color and group the bars.
        ascending: boolean, default `True`
            If `True` it will order the bars in ascending order from left to right.
        orientation: str, default 'horizontal'
            It defines the orientation of the bar plot, takes as options 'horizontal' or 'vertical'.
        font_args: dict, optional
            Dictionary with arguments for the general text of the plot such as text size. It defaults to
            ``font_args=dict(size=10)``.
        annotation_kwargs: dict, optional
            Dictionary with arguments for the annotations text of the plot such as text size, color, vertical and
            horizontal alignment. It defaults to
            ``annotation_kwargs=dict(color='black', size=10, va='center', ha='left')``.
        labs_kwargs: dict, optional
            Dictionary with arguments for the x, y and fill labels. It defaults to
            ``labs_kwargs=dict(x='Stove share', y='Population (Millions)', fill='Cooking technology')``.
        legend_kwargs: dict, optional
            Dictionary with arguments for the legend such as the legend position. It defaults to
            ``legend_kwargs=dict(legend_position='none')``.
        theme_name: str, default 'minimal'
            Theme to use for the plot. Available options are 'minimal' and 'classic' from the
            :doc:`plotnine:generated/plotnine.themes` package.
        height: float, default 1.5
            The heihg of the figure in inches.
        width: float, default 2.5
            The width of the figure in inches.
        save_as: str, optional
            If a string is passed, then the plot will be saved with that name and extension file in
            the:attr:`output_directory` as ``name.pdf``, ``name.png``, ``name.svg``, etc.
        dpi: int, default 150
            The resolution of the figure in dots per inch.

        Returns
        -------
        matplotlib.Figure
            Figure object used to plot the technology split.
        """
        df = self.summary(total=False, pretty=False, labels=labels, variable=fill)
        df['labels'] = df[x_variable] / df[x_variable].sum()
        df = df.loc[(df[fill]!='None')]

        variables = {'Calibrated_pop': 'Population (Millions)', 'Households': 'Households (Millions)'}

        tech_list = df.sort_values(x_variable, ascending=ascending)[fill].tolist()

        if orientation in ['Horizontal', 'horizontal', 'H', 'h']:
            if annotation_kwargs is None:
                annotation_kwargs = dict(color='black', size=10, va='center', ha='left')
        elif orientation in ['Vertical', 'vertical', 'V', 'v']:
            if annotation_kwargs is None:
                annotation_kwargs = dict(color='black', size=10, va='bottom', ha='center')
        else:
            raise ValueError('The value provided to the orientation parameter is not valid. Please choose between '
                             '"horizontal" and "vertical"')

        _font_args = dict(size=10)
        if font_args is not None:
            _font_args = deep_update(_font_args, font_args)

        if labs_kwargs is None:
            labs_kwargs = dict(x='Stove share', y=variables[x_variable], fill='Cooking technology')
        else:
            _labs_kwargs = dict(x='Stove share', y=variables[x_variable], fill='Cooking technology')
            _labs_kwargs.update(labs_kwargs)
            labs_kwargs = _labs_kwargs

        if legend_kwargs is None:
            legend_kwargs = dict(legend_position='none')
            
        if theme_name == 'minimal':
            theme_name = theme_minimal()
        elif theme_name == 'classic':
            theme_name = theme_classic()

        p = (ggplot(df)
             + geom_col(aes(x=fill, y=x_variable, fill=fill))
             + geom_text(aes(y=df[x_variable], x=fill,
                             label=df['labels']),
                         format_string='{:.0%}',
                         **annotation_kwargs)
             + ylim(0, df[x_variable].max() * 1.15)
             + scale_x_discrete(limits=tech_list)
             + theme_name
             + theme(**legend_kwargs, text=element_text(**_font_args),
                     panel_background = element_rect(fill=(0,0,0,0)),
                     plot_background = element_rect(fill=(0,0,0,0), color=(0,0,0,0)))
             + labs(**labs_kwargs)
             )

        if orientation in ['Horizontal', 'horizontal', 'H', 'h']:
            p += coord_flip()

        if cmap is not None:
            p += scale_fill_manual(cmap)

        p = p.draw()
        plt.close()

        p.set_size_inches(width, height)
        # p.set_dpi(dpi)

        if save_as is not None:
            file = os.path.join(self.output_directory, f'{save_as}')
            p.savefig(file, bbox_inches='tight', transparent=True, dpi=dpi)
        return p

    def plot_costs_benefits(self, variable: str = 'max_benefit_tech',
                            labels: Optional[dict[str, str]] = None,
                            cmap: Optional[dict[str, str]] = None,
                            font_args: Optional[dict] = None,
                            legend_args: Optional[dict] = None,
                            height: float = 1.5, width: float = 2.5,
                            save_as: Optional[str] = None,
                            dpi: int = 150) -> 'matplotlib.Figure':
        """Displays a stacked bar plot with the aggregated total costs and benefits for the technologies with the
        highest net-benefits over the study area.

        Parameters
        ----------
        variable: str, default 'max_benefit_tech'
            Categorical variable to use to calculate the costs and benefits for (one stacked bar for each technology).
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for the technology categories.

            .. code-block:: python
               :caption: Example of ``labels`` dictionary

               {'Collected Traditional Biomass': 'Biomass',
               'Collected Improved Biomass': 'Biomass ICS (ND)',
               'Traditional Charcoal': 'Charcoal',
               'Biomass Forced Draft': 'Biomass ICS (FD)',
               'Pellets Forced Draft': 'Pellets ICS (FD)'}

        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for each cost/benefit category.

            .. code-block:: python
               :caption: Example of cmap dictionary

               >>> cmap = {'Health costs avoided': '#542788',
               ...         'Investment costs': '#b35806',
               ...         'Fuel costs': '#f1a340',
               ...         'Emission costs avoided': '#998ec3',
               ...         'Om costs': '#fee0b6',
               ...         'Opportunity cost gained': '#d8daeb'}

        font_args: dictionary, optional
            A dictionary with font arguments. Default to ``font_args=dict(size=10, color='black')``.
        legend_args: dictionary, optional
            A dictionary with legend arguments. Default to ``legend_args=dict(legend_direction='vertical', ncol=1)``,
            but you can give options as ``legend_args=dict(legend_position=(0.5, -0.6), legend_direction='horizontal',
            ncol=2)``.
        height: float, default 1.5
            The heihg of the figure in inches.
        width: float, default 2.5
            The width of the figure in inches.
        save_as: str, optional
            If a string is passed, then the plot will be saved with that name and extension file in
            the:attr:`output_directory` as ``name.pdf``, ``name.png``, ``name.svg``, etc.
        dpi: int, default 150
            The resolution of the figure in dots per inch.

        Returns
        -------
        matplotlib.Figure
            Figure object used to plot the cost and benefits.
        """
        df = self.summary(total=False, pretty=False, labels=labels, variable=variable, remove_none=True)
        df['investment_costs'] -= df['salvage_value']
        df['fuel_costs'] *= -1
        df['investment_costs'] *= -1
        df['om_costs'] *= -1

        value_vars = ['investment_costs', 'fuel_costs', 'om_costs',
                      'health_costs_avoided', 'emission_costs_avoided', 'opportunity_cost_gained']

        dff = df.melt(id_vars=[variable], value_vars=value_vars)

        dff['variable'] = dff['variable'].str.replace('_', ' ').str.capitalize()

        if cmap is None:
            cmap = {'Health costs avoided': '#542788', 'Investment costs': '#b35806',
                    'Fuel costs': '#f1a340', 'Emission costs avoided': '#998ec3',
                    'Om costs': '#fee0b6', 'Opportunity cost gained': '#d8daeb'}

        _font_args = dict(size=10)
        if font_args is not None:
            _font_args = deep_update(_font_args, font_args)

        _legend_args = dict(legend_direction='vertical', ncol=1)
        if legend_args is not None:
            _legend_args = deep_update(_legend_args, legend_args)

        tech_list = df.sort_values('Calibrated_pop')[variable].tolist()
        cat_order = ['Health costs avoided',
                     'Emission costs avoided',
                     'Opportunity cost gained',
                     'Investment costs',
                     'Fuel costs',
                     'Om costs']

        dff['variable'] = pd.Categorical(dff['variable'], categories=cat_order, ordered=True)

        p = (ggplot(dff)
             + geom_col(aes(x=variable, y='value/1000', fill='variable'))
             + scale_x_discrete(limits=tech_list)
             + scale_fill_manual(cmap)
             + coord_flip()
             + theme_minimal()
             + labs(x='', y='Billion USD', fill='Cost / Benefit')
             + guides(fill=guide_legend(ncol=_legend_args.pop('ncol')))
             + theme(text=element_text(**_font_args), **_legend_args)
             )

        p = p.draw()
        plt.close()

        p.set_size_inches(width, height)
        # p.set_dpi(dpi)

        if save_as is not None:
            file = os.path.join(self.output_directory, f'{save_as}')
            p.savefig(file, bbox_inches='tight', transparent=True, dpi=dpi)

        return p

    @staticmethod
    def _reindex_df(df, weight_col):
        """expand the dataframe to prepare for resampling
        result is 1 row per count per sample"""
        df = df.reset_index()
        df = df.reindex(df.index.repeat(df[weight_col]))
        df.reset_index(drop=True, inplace=True)
        return df

    @staticmethod
    def _histogram(df: pd.DataFrame, cat: str, x: str, wrap: Union[facet_wrap, facet_grid] = None,
                   cmap: Optional[dict[str, str]] = None, x_title: str = '', y_title: str = '',
                   kwargs: Optional[dict] = None, font_args: Optional[dict] = None,
                   theme_name: str = 'minimal') -> 'matplotlib.Figure':
        """Function to plot a histogram of a selected variable divided in facets for each technology.

        Parameters
        ----------
        df: pd.DataFrame
            Dataframe subset containing the variable of interest ``x`` and the technology categories ``cat``.
        cat: str
            Column name of the technology categories.
        x: str
            Column name of the variable of interest.
        wrap: facet_wrap or facet_grid
            Object used for facetting the plot.
        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for technology.
        x_title: str, optional
            Title of the x axis. If `None` is provided, then a default of ``Net benefit per household (USD/yr)`` or
            ``Costs per household (USD/yr)`` will be used depending on the evaluated variable.
        y_title: str, default 'Households'
            Title of the y axis.
        kwargs: dict, optional.
            Dictionary of style arguments passed to the plotting function. For ``histrogram`` the default values used
            are ``dict(binwidth=binwidth, alpha=0.5, size=0.3)``, where ``banwidth`` is calculated as 5% of the range of
            the data.
        font_args: dict, optional.
            Dictionary of font arguments passed to the plotting function. If ``None`` is provided, default values of
            ``dict(size=6)``. For available options see the :doc:`plotnine:generated/plotnine.themes.element_text`
            object.

        Returns
        -------
        matplotlib.Figure
            Figure object used to plot the distribution.
        """
        max_val = df[x].max()
        min_val = df[x].min()
        binwidth = (max_val - min_val) * 0.05
        _kwargs = dict(binwidth=binwidth, alpha=0.8, size=0.3, color='white')
        if kwargs is not None:
            _kwargs = deep_update(_kwargs, kwargs)

        _font_args = dict(size=10)
        if font_args is not None:
            _font_args = deep_update(_font_args, font_args)
            
        if theme_name == 'minimal':
            theme_name = theme_minimal()
        elif theme_name == 'classic':
            theme_name = theme_classic()    
        
        p = (ggplot(df)
             + geom_histogram(aes(x=x,
                                  y=after_stat('count'),
                                  fill=cat,
                                  weight='Households',
                                  ),
                              **_kwargs
                              )
             + scale_fill_manual(cmap)
             + scale_color_manual(cmap, guide=None)
             + theme_name
             + theme(text=element_text(**_font_args))
             + wrap
             + labs(x=x_title, y=y_title, fill='Cooking technology')
             )
        return p
    
    @staticmethod
    def _density(df: pd.DataFrame, cat: str, x: str, 
                 cmap: Optional[dict[str, str]] = None, x_title: str = '', y_title: str = '',
                 kwargs: Optional[dict] = None, font_args: Optional[dict] = None) -> 'matplotlib.Figure':
        """Function to plot a density curve of a selected variable divided in facets for each technology.

        Parameters
        ----------
        df: pd.DataFrame
            Dataframe subset containing the variable of interest ``x`` and the technology categories ``cat``.
        cat: str
            Column name of the technology categories.
        x: str
            Column name of the variable of interest.
        wrap: facet_wrap or facet_grid
            Object used for facetting the plot.
        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for technology.
        x_title: str, optional
            Title of the x axis. If `None` is provided, then a default of ``Net benefit per household (USD/yr)`` or
            ``Costs per household (USD/yr)`` will be used depending on the evaluated variable.
        y_title: str, default 'Households'
            Title of the y axis.
        kwargs: dict, optional.
            Dictionary of style arguments passed to the plotting function. For ``histrogram`` the default values used
            are ``dict(binwidth=binwidth, alpha=0.5, size=0.3)``, where ``banwidth`` is calculated as 5% of the range of
            the data.
        font_args: dict, optional.
            Dictionary of font arguments passed to the plotting function. If ``None`` is provided, default values of
            ``dict(size=6)``. For available options see the :doc:`plotnine:generated/plotnine.themes.element_text`
            object.

        Returns
        -------
        matplotlib.Figure
            Figure object used to plot the distribution.
        """
        if kwargs is None:
            max_val = df[x].max()
            min_val = df[x].min()
            binwidth = (max_val - min_val) * 0.05
            kwargs = dict(alpha=0.1, size=0.8)
        if font_args is None:
            font_args = dict(size=6)
        p = (ggplot(df)
             + geom_density(aes(x=x,
                                  y=after_stat('count'),
                                  fill=cat,
                                  color=cat,
                                  # weight='Households',
                                  ),
                              **kwargs
                              )
             + scale_fill_manual(cmap)
             + scale_color_manual(cmap, guide=None)
             + theme_minimal()
             + theme(text=element_text(**font_args))
             + labs(x=x_title, y=y_title, fill='Cooking technology')
             )
        return p

    def _plot_quantiles(self, hist, x_variable: str = 'relative_wealth', y_variable: str = 'Households'):
        """Plots vertical lines in quantiles 1 and 3 of the histogram distribution"""
        # Add quantile lines
        q1, q3 = weighted_percentile(a=self.gdf[x_variable].values, q=(25, 75),
                                     weights=self.gdf[y_variable].values)
        line1 = geom_vline(xintercept=q1, color="#4D4D4D", size=0.8, linetype="dashed")
        line3 = geom_vline(xintercept=q3, color="#4D4D4D", size=0.8, linetype="dashed")

        hist = hist + line1 + line3

        # get figure to annotate
        fig = hist.draw()  # get the matplotlib figure object
        plt.close()
        ax = fig.axes[0]  # get the matplotlib axes (more than one if faceted)

        # annotate quantiles
        trans = ax.get_xaxis_transform()
        ax.annotate('Q1', xy=(q1, 1.05), xycoords=trans,
                    horizontalalignment='center',
                    color='#4D4D4D', weight="bold")
        ax.annotate('Q3', xy=(q3, 1.05), xycoords=trans,
                    horizontalalignment='center',
                    color='#4D4D4D', weight="bold")
        return fig

    def plot_distribution(self, type: str = 'histogram', fill: str = 'max_benefit_tech',
                          groupby: str = 'None', variable: str = 'wealth',
                          best_mix: bool = True, hh_divider: int = 1, var_divider: int = 1,
                          labels: Optional[dict[str, str]] = None,
                          cmap: Optional[dict[str, str]] = None,
                          x_title: Optional[str] = None, y_title: str = 'Households',
                          groupby_kwargs: Optional[dict] = None,
                          quantiles: bool = False,
                          kwargs: Optional[dict] = None,
                          font_args: Optional[dict] = None, theme_name: str = 'minimal',
                          height: float = 1.5, width: float = 2.5,
                          save_as: Optional[str] = None,
                          dpi: int = 150) -> 'matplotlib.Figure':
        """Displays a distribution plot of the stove mix in relation to a variable.

        The distribution plot will show the count of househols using each stove-type in relation to the net-benefits,
        benefits, costs or wealth over the study area.

        Parameters
        ----------
        type: str, default 'histrogram'
            The type of distribution plot to use. Available options are ``histrogram``.

            .. warning::
                The ``box`` plot option is deprecated from version 0.1.3 to favor accurate representation of data.
                Use ``histrogram`` instead.

        fill: str, default 'max_benefit_tech'
            The categorical variable to use for the color of the histogram bars. It is normally 'max_benefit_tech' as
            we want to show the distribution of the optimal mix of stoves selected under the cost-benefit analisys.
        groupby: str, default 'None'
            Groups the results by urban/rural split. Available options are ``None``, ``isurban`` and ``urban-rural``.
        variable: str, default 'wealth'
            Variable to use for the distribution. Available options are ``net_benefit``, ``benefits``, ``costs`` and
            ``wealth``.
        best_mix: bool, default True
            Whether to plot only results for the highest net-benefit technologies, or all technologies evaluated.
        hh_divider: int, default 1
            Value used to scale the number of households. For example, if ``1000000`` is used, then the households will
            be shown as millions (remember to change the `y_title` parameters in order to reflect this as
            `y_title='Households (millions)'`).
        var_divider: int, default 1
            Value used to scale the analysed value. For example, if ``1000`` is used, then the variable will be divided
            by ``1000``, this is useful to denote units in thousands (remember to change the `x_title` parameters in
            order to reflect this as `x_title='Costs (thousands)'`).
        labels: dictionary of str key-value pairs, optional
            Dictionary with the keys-value pairs to use for each technology.

            .. code-block:: python
               :caption: Example of ``labels`` dictionary

               {'Collected Traditional Biomass': 'Biomass',
               'Collected Improved Biomass': 'Biomass ICS (ND)',
               'Traditional Charcoal': 'Charcoal',
               'Biomass Forced Draft': 'Biomass ICS (FD)',
               'Pellets Forced Draft': 'Pellets ICS (FD)'}

        cmap: dictionary of str key-value pairs, optional
            Dictionary with the colors to use for technology.

            .. code-block:: python
               :caption: Example of ``cmap`` dictionary

               {'Biomass ICS (ND)': '#6F4070',
               'LPG': '#66C5CC',
               'Biomass': '#FFB6C1',
               'Biomass ICS (FD)': '#af04b3',
               'Pellets ICS (FD)': '#ef02f5',
               'Charcoal': '#364135',
               'Charcoal ICS': '#d4bdc5',
               'Biogas': '#73AF48'}

        x_title: str, optional
            Title of the x axis. If `None` is provided, then a default of ``Net benefit per household (USD/yr)``,
            ``Costs per household (USD/yr)`` and ``Relative wealth index (-)`` will be used depending on the evaluated
            variable.
        y_title: str, default 'Households'
            Title of the y axis.
        groupby_kwargs: dict, optional.
            Dictionary of properties of the groups. You can adjust the `scales` making them fixed or free and, if `None`
            is used as `groupby`, the number of colums to split the results per category (`fill`). It defaults to
            ``groupby_kwargs=dict(ncol=1, scales='fixed')``.
        quantiles: boolean, default `False`.
            Boolean to indicate wheter to plot the quantile lines (for Q1 and Q3 only).
        kwargs: dict, optional.
            Dictionary of style arguments passed to the plotting function. The default values used are
            ``dict(binwidth=binwidth, alpha=0.8, size=0.3)``, where ``binwidth`` is calculated as 5% of the range of
            the data.
        font_args: dict, optional.
            Dictionary of font arguments passed to the plotting function. If ``None`` is provided, defaults to
            ``dict(size=6)``. For available options see the :doc:`plotnine:generated/plotnine.themes.element_text`
            object.
        theme_name: str, default 'minimal'
            Theme to use for the plot. Available options are 'minimal' and 'classic' from the
            :doc:`plotnine:generated/plotnine.themes` package.
        height: float, default 1.5
            The heihg of the figure in inches.
        width: float, default 2.5
            The width of the figure in inches.
        save_as: str, optional
            If a string is passed, then the plot will be saved with that name and extension file in
            the:attr:`output_directory` as ``name.pdf``, ``name.png``, ``name.svg``, etc.
        dpi: int, default 150
            The resolution of the figure in dots per inch.

        Returns
        -------
        matplotlib.Figure
            Figure object used to plot the distribution
        """
        if best_mix:
            # 1. Start with a copy of the full GDF to access share columns
            df = self.gdf.copy()

            # Apply labels to the rows and the column headers
            df = self._re_name(df, labels, fill)
            if labels is not None:
                df.rename(columns=labels, inplace=True)

            cat = fill

            # 2. Explode blended technologies into separate rows
            df[cat] = df[cat].astype(str)
            df['split_cats'] = df[cat].str.split(' and ')
            df = df.explode('split_cats').rename(columns={'split_cats': 'category'})

            # 3. Look up shares for each technology per row
            share_values = df.to_numpy()
            cat_cols = list(df.columns)
            category_idx = [cat_cols.index(c) if c in cat_cols else None for c in df['category']]
            shares = np.array([row[idx] if idx is not None else 0 for row, idx in zip(share_values, category_idx)])

            # 4. Proportional scaling of households and population
            df['Households'] = df['Households'] * shares
            df['Calibrated_pop'] = df['Calibrated_pop'] * shares

            # Overwrite the category column with exploded base techs
            df[cat] = df['category']

            # Sort tech_list for consistent ordering
            tech_list = df.groupby(cat)[['Calibrated_pop']].sum()
            tech_list = tech_list.reset_index().sort_values('Calibrated_pop')[fill].tolist()
            if variable == 'net_benefits':
                df.rename({'maximum_net_benefit': 'net_benefits'}, inplace=True, axis=1)
            elif variable == 'costs':
                df['costs'] = df['investment_costs'] - df['salvage_value'] + df['fuel_costs'] + df['om_costs']
            elif variable == 'affordability':
                df['costs'] = df['investment_costs'] - df['salvage_value'] + df['fuel_costs'] + df['om_costs']
                df['affordability'] = df['costs'] / self.specs['minimum_wage']
        else:
            tech_list = []
            for name, tech in self.techs.items():
                if tech.net_benefits is not None:
                    tech_list.append(name)
            cat = 'tech'
            if variable == 'net_benefits':
                x = 'net_benefits'
            elif variable == 'costs':
                x = 'costs'

            df = pd.DataFrame({cat: [], x: []})
            for tech in tech_list:
                df = pd.concat([df, pd.DataFrame({cat: [tech] * self.techs[tech][x].shape[0],
                                                  x: self.techs[tech][x],
                                                  'Households': self.techs[tech].households})], axis=0)
            df = self._re_name(df, labels, cat)
            tech_list = df.groupby(cat)[[x]].mean()
            tech_list = tech_list.reset_index().sort_values(x)[cat].tolist()

        _groupby_kwargs = dict(ncol=1, scales='fixed')
        if groupby_kwargs is not None:
            _groupby_kwargs = deep_update(_groupby_kwargs, groupby_kwargs)

        if (groupby in self.gdf.columns) or (groupby.lower() in ['urban-rural', 'rural-urban']):
            if groupby.lower() == 'urban-rural':
                groupby = 'Urban'
                df[groupby] = self.gdf[~self.gdf.index.duplicated()].loc[df.index, 'IsUrban']
                df[groupby] = df[groupby] > 20
                df[groupby].replace({True: 'Urban', False: 'Rural'}, inplace=True)
            else:
                df[groupby] = self.gdf[~self.gdf.index.duplicated()].loc[df.index, groupby]
            _groupby_kwargs.pop('ncol')
            wrap = facet_grid(f'{cat} ~ {groupby}', **_groupby_kwargs)
        elif _groupby_kwargs['ncol'] > 1:
            wrap = facet_wrap(cat, **_groupby_kwargs)
        else:
            wrap = None

        if variable == 'net_benefits':
            x = 'net_benefits'
            if x_title is None:
                x_title = 'Net benefit per household (USD/yr)'
        elif variable == 'costs':
            x = 'costs'
            if x_title is None:
                x_title = 'Costs per household (USD/yr)'
        elif variable in ['relative_wealth', 'wealth']:
            x = 'relative_wealth'
            if x_title is None:
                x_title = 'Relative wealth index (-)'
        elif variable in ['value_of_time', 'time_value']:
            x = 'value_of_time'
            if x_title is None:
                x_title = 'Shadow value of time (US$/h)'
        elif variable in ['affordability']:
            x = 'affordability'
            if x_title is None:
                x_title = 'Total costs over minimum wage (%)'

        df['Households'] /= hh_divider
        df[x] /= var_divider
        df[cat] = df[cat].astype("category").cat.reorder_categories(tech_list[::-1])

        if type.lower() == 'box':
            warn("The box-plot type was deprecated in order to favor accurate representation "
                 "of the data, using 'histogram' instead.", DeprecationWarning, stacklevel=2)
            p = self._histogram(df, cat, x, wrap, cmap, x_title, y_title, kwargs, font_args, theme_name)
        elif type.lower() == 'histogram':
            p = self._histogram(df, cat, x, wrap, cmap, x_title, y_title, kwargs, font_args, theme_name)
        elif type.lower() == 'density':
            raise NotImplementedError('Violin plots are not yet implemented')
        elif type.lower() == 'violin':
            raise NotImplementedError('Violin plots are not yet implemented')

        if groupby.lower() == 'urbanrural':
            p += labs(x='Settlement')
        else:
            p += theme(legend_position='right')

        if cmap is not None:
            base_techs = [tech for tech in cmap.keys() if " and " not in str(tech)]
            p += scale_fill_manual(values=cmap, breaks=base_techs)

        if quantiles:
            p = self._plot_quantiles(p, x_variable=x, y_variable='Households')
        else:
            p = p.draw()
            plt.close()

        p.set_size_inches(width, height)
        # p.set_dpi(dpi)

        if save_as is not None:
            file = os.path.join(self.output_directory, f'{save_as}')
            p.savefig(file, bbox_inches='tight', transparent=True, dpi=dpi)

        return p

    def to_csv(self, name: str):
        """Saves the main GeoDataFrame :attr:`gdf` as a ``.csv`` file into the :attr:`output_directory`.

        Parameters
        ----------
        name: str
            Name of the file.
        """
        name = os.path.join(self.output_directory, name + '.csv')

        pt = self.gdf.copy()

        pt["X"] = pt["geometry"].x
        pt["Y"] = pt["geometry"].y

        df = pd.DataFrame(pt.drop(columns='geometry'))
        df.to_csv(name, index=False)
