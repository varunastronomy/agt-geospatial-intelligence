"""Spatial grids, data lineage and portable output formats shared by the benchmarks."""

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.array as da
import numpy as np
import rasterio as rio
from rasterio.warp import transform_bounds
import xarray as xr
from rasterio.crs import CRS
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.windows import Window, from_bounds


@dataclass(frozen=True)
class Grid:
    crs: CRS
    transform: Affine
    height: int
    width: int

    @classmethod
    def from_raster(cls, dataset):
        if not dataset.crs or dataset.transform.b != 0 or dataset.transform.d != 0:
            raise ValueError("Expected a north-up grid with an explicit CRS")
        if dataset.transform.a <= 0 or dataset.transform.e >= 0:
            raise ValueError("Expected positive x spacing and descending y coordinates")
        return cls(dataset.crs, dataset.transform, dataset.height, dataset.width)

    @property
    def shape(self):
        return self.height, self.width

    def coordinates(self):
        return (
            self.transform.c + self.transform.a * (np.arange(self.width) + 0.5),
            self.transform.f + self.transform.e * (np.arange(self.height) + 0.5),
        )

    def mask(self, geometry):
        return geometry_mask([geometry], self.shape, self.transform, invert=True)


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest(paths):
    return [{"file": str(path), "sha256": fingerprint(path), "bytes": path.stat().st_size} for path in paths]


def spatial_window(dataset, bbox, crs="EPSG:4326"):
    bounds = transform_bounds(crs, dataset.crs, *bbox, densify_pts=21)
    raw = from_bounds(*bounds, dataset.transform)
    left, top = math.floor(raw.col_off), math.floor(raw.row_off)
    right = math.ceil(raw.col_off + raw.width)
    bottom = math.ceil(raw.row_off + raw.height)
    if min(left, top) < 0 or right > dataset.width or bottom > dataset.height:
        raise ValueError("The study area crosses the source tile boundary")
    return Window(left, top, right - left, bottom - top)


def read_grid(path):
    with rio.open(path) as raster:
        grid = Grid.from_raster(raster)
        data = raster.read(1, masked=True).astype(np.float32).filled(np.nan)
    return grid, data


def write_raster(path, values, grid, **tags):
    if values.shape != grid.shape:
        raise ValueError("Raster values must match the declared grid")
    with rio.open(
        path, "w", driver="GTiff", dtype="float32", count=1, width=grid.width, height=grid.height,
        crs=grid.crs, transform=grid.transform, nodata=np.nan, compress="deflate", tiled=True,
    ) as raster:
        raster.write(values.astype(np.float32), 1)
        raster.update_tags(**tags)


def cube(values, grid, dimension, coordinates, variable, units):
    x, y = grid.coordinates()
    stack = da.from_array(values.astype(np.float32, copy=False), chunks=(min(8, len(values)), 128, 128))
    data = xr.Dataset(
        {variable: ((dimension, "y", "x"), stack, {"units": units, "grid_mapping": "spatial_ref"})},
        coords={dimension: coordinates, "y": y, "x": x},
    )
    data["spatial_ref"] = xr.DataArray(0, attrs={
        "spatial_ref": grid.crs.to_wkt(), "GeoTransform": " ".join(map(str, grid.transform.to_gdal())),
    })
    return data


@contextmanager
def output_directory(target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent, prefix=".agt-") as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        yield stage
        stage.rename(target)


def report(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def write_zarr(dataset, path):
    """Write a consolidated Zarr v2 cube with xarray dimension metadata."""
    import zarr

    group = zarr.open_group(str(path), mode="w-")
    group.attrs.update(dataset.attrs)
    for name, variable in dataset.variables.items():
        data = variable.data
        chunks = data.chunksize if isinstance(data, da.Array) else None
        target = group.create_dataset(name, shape=data.shape, dtype=data.dtype, chunks=chunks, fill_value=None)
        target.attrs.update(dict(variable.attrs) | {"_ARRAY_DIMENSIONS": list(variable.dims)})
        if isinstance(data, da.Array):
            da.store(data, target, lock=False, scheduler="synchronous")
        else:
            target[...] = data
    zarr.consolidate_metadata(str(path))
