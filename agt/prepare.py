"""Window public rasters and standardize the archived climate responses."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import rasterio as rio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

from agt.geo import Grid, fingerprint, output_directory, report, spatial_window, write_raster
from agt.urban import EPOCHS

URBAN_BOUNDS = (77.20, 12.65, 77.95, 13.35)
ERA_ROWS = (0, 1, 2)
GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"


def copy_crop(archive, output, bbox):
    with ZipFile(archive) as source:
        rasters = [item for item in source.namelist() if item.endswith(".tif")]
        if len(rasters) != 1:
            raise ValueError(f"Expected exactly one raster in {archive}")
    with rio.open(f"zip://{archive.resolve()}!{rasters[0]}") as raster:
        window = spatial_window(raster, bbox)
        crop = raster.read(1, window=window, masked=True).astype(np.float32).filled(np.nan)
        grid = Grid(raster.crs, raster.window_transform(window), *crop.shape)
    write_raster(output, crop, grid, upstream_sha256=fingerprint(archive), upstream_file=rasters[0])


def districts(source, output, bbox):
    frame = gpd.read_file(source).rename(columns={"shapeName": "district"})
    extent = box(*bbox)
    clipped = frame.loc[frame.intersects(extent), ["district", "geometry"]].clip(extent, keep_geom_type=True)
    if len(clipped) == 0 or not clipped.geometry.is_valid.all():
        raise ValueError("Missing or invalid district geometry in the study region")
    clipped.to_file(output, driver="GeoJSON", index=False)


def _source_item(path, url):
    return {"file": path.name, "sha256": fingerprint(path), "bytes": path.stat().st_size, "url": url}


def setup_urban(raw, output):
    with output_directory(output) as stage:
        items = []
        for year in EPOCHS:
            archive = raw / f"built-{year}.zip"
            copy_crop(archive, stage / f"built-{year}.tif", URBAN_BOUNDS)
            name = f"GHS_BUILT_S_E{year}_GLOBE_R2023A_54009_100"
            items.append(_source_item(archive, f"{GHSL}GHS_BUILT_S_GLOBE_R2023A/{name}/V1-0/tiles/{name}_V1_0_R8_C26.zip"))
        bound = raw / "india-districts.geojson"
        districts(bound, stage / "districts.geojson", URBAN_BOUNDS)
        meta = json.loads((raw / "boundary.html").read_text())
        items.append(_source_item(bound, meta["simplifiedGeometryGeoJSON"]))
        report(stage / "provenance.json", {
            "bbox_epsg4326": URBAN_BOUNDS, "source": items, "boundary_license": meta["boundaryLicense"],
            "boundary_year": meta["boundaryYearRepresented"],
        })


def era_grid(raw):
    records = [record for row in ERA_ROWS for record in json.loads((raw / f"era-{row}.json").read_text())]
    periods = np.asarray(records[0]["daily"]["time"], dtype="datetime64[D]")
    lats = sorted({round(item["latitude"], 1) for item in records}, reverse=True)
    lons = sorted({round(item["longitude"], 1) for item in records})
    if len(lats) * len(lons) != len(records) or len(lats) < 2 or len(lons) < 2:
        raise ValueError("Climate responses do not form a complete grid")
    dlat, dlon = lats[0] - lats[1], lons[1] - lons[0]
    if not np.allclose(-np.diff(lats), dlat) or not np.allclose(np.diff(lons), dlon):
        raise ValueError("Expected regularly spaced climate sample points")
    values = np.full((len(periods), len(lats), len(lons)), np.nan, dtype=np.float32)
    for item in records:
        daily = item["daily"]
        if not np.array_equal(np.asarray(daily["time"], dtype="datetime64[D]"), periods):
            raise ValueError("Weather observations do not share one daily time axis")
        if item["daily_units"]["temperature_2m_max"] != "°C":
            raise ValueError("Expected Celsius")
        row, col = lats.index(round(item["latitude"], 1)), lons.index(round(item["longitude"], 1))
        values[:, row, col] = np.asarray(daily["temperature_2m_max"], dtype=float)
    transform = from_origin(lons[0] - dlon / 2, lats[0] + dlat / 2, dlon, dlat)
    return Grid(CRS.from_epsg(4326), transform, len(lats), len(lons)), periods, values


def setup_climate(raw, output):
    from agt.geo import cube

    grid, dates, values = era_grid(raw)
    extent = rio.transform.array_bounds(*grid.shape, grid.transform)
    with output_directory(output) as stage:
        population = raw / "pop-2020.zip"
        copy_crop(population, stage / "population-2020.tif", extent)
        boundaries = raw / "india-districts.geojson"
        districts(boundaries, stage / "districts.geojson", extent)
        dataset = cube(values, grid, "time", dates, "daily_tmax", "degree_Celsius")
        dataset.attrs.update(data_source="Open-Meteo ERA5-Land", crs="EPSG:4326", sampling_degrees=0.2)
        dataset.to_netcdf(stage / "era5-land-tmax.nc", engine="h5netcdf",
                          encoding={"daily_tmax": {"zlib": True, "complevel": 4}})
        name = "GHS_POP_E2020_GLOBE_R2023A_54009_1000"
        meta = json.loads((raw / "boundary.html").read_text())
        report(stage / "provenance.json", {
            "bbox_epsg4326": extent,
            "weather": [_source_item(raw / f"era-{row}.json", "https://archive-api.open-meteo.com/v1/archive")
                        for row in ERA_ROWS],
            "population": _source_item(population, f"{GHSL}GHS_POP_GLOBE_R2023A/{name}/V1-0/tiles/{name}_V1_0_R8_C26.zip"),
            "boundaries": _source_item(boundaries, meta["simplifiedGeometryGeoJSON"]),
            "boundary_license": meta["boundaryLicense"], "boundary_year": meta["boundaryYearRepresented"],
        })


def setup_insar(raw, output):
    from agt.insar import BBOX, FRAME, PORTAL, crop_inputs, network, split_edges

    selected = json.loads((raw / "selection.json").read_text())
    pairs = [pair for pair in selected if all((raw / f"{pair}.geo.{kind}.tif").exists()
                                             for kind in ("unw", "cc"))]
    _, years, design = network(pairs)
    split_edges(design, years)
    grid, phase, coherence, paths = crop_inputs(raw, pairs)
    with output_directory(output) as stage:
        report(stage / "selection.json", pairs)
        for index, pair in enumerate(pairs):
            write_raster(stage / f"{pair}.geo.unw.tif", phase[index], grid, units="radians")
            write_raster(stage / f"{pair}.geo.cc.tif", coherence[index], grid, units="unitless")
        report(stage / "provenance.json", {
            "frame": FRAME, "bbox_epsg4326": BBOX,
            "source": [_source_item(path, f"{PORTAL}/{path.name.split('.')[0]}/{path.name}") for path in paths],
            "omitted_catalog_pairs": sorted(set(selected) - set(pairs)),
            "selection": "Connected subgraph of downloaded short-baseline archive pairs",
        })



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("urban", "insar", "climate"))
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    {"urban": setup_urban, "insar": setup_insar, "climate": setup_climate}[args.mode](args.raw, args.out)
