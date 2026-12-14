"""Historical warm-season heat exposure with year-block uncertainty."""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import transform

from agt.geo import Grid, cube, manifest, output_directory, read_grid, report, write_raster, write_zarr

BASELINE = (2000, 2019)
RECENT = (2020, 2025)
HEAT_C = 35.0
WARM_MONTHS = (3, 4, 5)


def annual_heat(values, dates):
    days = pd.DatetimeIndex(dates)
    if not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Daily observations must have unique increasing dates")
    season = np.isin(days.month, WARM_MONTHS)
    year = days.year.to_numpy()
    base = season & (year >= BASELINE[0]) & (year <= BASELINE[1])
    finite = np.isfinite(values)
    if not np.all(finite[season]):
        raise ValueError("This benchmark requires complete warm seasons at all climate sample points")
    threshold = np.quantile(values[base], 0.90, axis=0)
    years = np.arange(BASELINE[0], RECENT[1] + 1)
    relative, absolute = [], []
    for current in years:
        pick = (year == current) & season
        if int(pick.sum()) != 92:
            raise ValueError(f"Missing warm-season days in {current}")
        relative.append((values[pick] > threshold).sum(axis=0))
        absolute.append((values[pick] >= HEAT_C).sum(axis=0))
    return years, np.stack(relative), np.stack(absolute), threshold


def index_population(people, pop_grid, climate_grid):
    """Assign each population cell to one climate cell without duplicating counts."""
    x, y = pop_grid.coordinates()
    xx, yy = np.meshgrid(x, y)
    longitude, latitude = transform(pop_grid.crs, climate_grid.crs, xx.ravel().tolist(), yy.ravel().tolist())
    col, row = (~climate_grid.transform) @ (np.asarray(longitude), np.asarray(latitude))
    col, row = np.floor(col).astype(int), np.floor(row).astype(int)
    valid = (row >= 0) & (row < climate_grid.height) & (col >= 0) & (col < climate_grid.width)
    indices = np.where(valid, row * climate_grid.width + col, -1).reshape(people.shape)
    return np.where(np.isfinite(people) & (people >= 0), indices, -1)


def thermal_exposure(annual, weights):
    if not weights.sum() > 0:
        raise ValueError("Population weights must contain positive mass")
    return np.asarray(annual).reshape(len(annual), -1) @ weights / weights.sum()


def _block_sample(size, draws, rng):
    starts = rng.integers(0, size, (draws, (size + 1) // 2))
    return (starts[:, :, None] + np.arange(2)).reshape(draws, -1)[:, :size] % size


def summarize(years, annual):
    base = annual[(years >= BASELINE[0]) & (years <= BASELINE[1])]
    recent = annual[(years >= RECENT[0]) & (years <= RECENT[1])]
    rng = np.random.default_rng(904)
    samples = recent[_block_sample(len(recent), 1000, rng)].mean(axis=1)
    samples -= base[_block_sample(len(base), 1000, rng)].mean(axis=1)
    return float(base.mean()), float(recent.mean()), np.quantile(samples, [.025, .975]).tolist()


def district_exposure(districts, population, pop_grid, climate_grid, years, relative, absolute):
    assignment = index_population(population, pop_grid, climate_grid)
    results, annual_rows = [], []
    for geom in districts.to_crs(pop_grid.crs).itertuples(index=False):
        inside = pop_grid.mask(geom.geometry)
        usable = inside & (assignment >= 0)
        if not usable.any() or population[usable].sum() <= 0:
            continue
        weights = np.bincount(assignment[usable], weights=population[usable].astype(float),
                              minlength=climate_grid.width * climate_grid.height)
        relative_days = thermal_exposure(relative, weights)
        absolute_days = thermal_exposure(absolute, weights)
        base, recent, interval = summarize(years, relative_days)
        base35, recent35, _ = summarize(years, absolute_days)
        results.append({
            "district": geom.district, "population_2020_modelled": float(weights.sum()),
            "climate_cells": int((weights > 0).sum()), "pop_pixels": int(usable.sum()),
            "mean_hot_days_per_person_baseline": base, "mean_hot_days_per_person_recent": recent,
            "difference_hot_days": recent - base, "interval_low": interval[0], "interval_high": interval[1],
            "baseline_days_at_least_35c": base35, "recent_days_at_least_35c": recent35,
            "geometry": geom.geometry,
        })
        annual_rows.extend({
            "district": geom.district, "year": int(year), "relative_hot_days_per_person": float(rel),
            "days_at_least_35c_per_person": float(abs_days),
            "relative_hot_person_days": float(rel * weights.sum()),
        } for year, rel, abs_days in zip(years, relative_days, absolute_days, strict=True))
    if not results:
        raise ValueError("The district polygons do not intersect usable population and climate cells")
    return gpd.GeoDataFrame(results, crs=pop_grid.crs).to_crs(4326), pd.DataFrame(annual_rows)


def render(path, differences, grid, district):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    xmin, ymin, xmax, ymax = (grid.transform.c, grid.transform.f + grid.transform.e * grid.height,
                             grid.transform.c + grid.transform.a * grid.width, grid.transform.f)
    maximum = max(1.0, np.max(np.abs(differences)))
    im = axes[0].imshow(differences, extent=(xmin, xmax, ymin, ymax), cmap="RdBu_r", vmin=-maximum, vmax=maximum)
    district.boundary.plot(ax=axes[0], color="#303030", lw=.7)
    axes[0].set_title("Change in hot days per warm season")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    fig.colorbar(im, ax=axes[0], shrink=.77, label="Days")
    view = district.sort_values("difference_hot_days")
    axes[1].scatter(view.difference_hot_days, view.district, color="#237f8d", zorder=3)
    axes[1].hlines(view.district, view.interval_low, view.interval_high, color="#237f8d", lw=2)
    axes[1].axvline(0, color="#555555", lw=1)
    axes[1].set_xlabel("Population-weighted change (days, 95% CI)")
    axes[1].set_title("Exposure across district portions")
    fig.suptitle("Bengaluru region · ERA5-Land and GHS-POP")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(data, output):
    temp_path = data / "era5-land-tmax.nc"
    pop_path = data / "population-2020.tif"
    boundary_path = data / "districts.geojson"
    with xr.open_dataset(temp_path, engine="h5netcdf", chunks={}) as temp:
        transform_vals = temp["spatial_ref"].attrs["GeoTransform"].split()
        climate_grid = Grid(CRS.from_epsg(4326), Affine.from_gdal(*map(float, transform_vals)),
                            temp.sizes["y"], temp.sizes["x"])
        years, relative, absolute, threshold = annual_heat(temp.daily_tmax.to_numpy(), temp.time.to_numpy())
    pop_grid, population = read_grid(pop_path)
    districts, annual = district_exposure(gpd.read_file(boundary_path), population, pop_grid, climate_grid,
                                         years, relative, absolute)
    differences = relative[years >= RECENT[0]].mean(axis=0) - relative[years <= BASELINE[1]].mean(axis=0)
    with output_directory(output) as stage:
        write_zarr(cube(relative, climate_grid, "year", years, "hot_days", "days per warm season"),
                   stage / "hot-days.zarr")
        write_raster(stage / "warm-season-delta.tif", differences, climate_grid, units="days")
        write_raster(stage / "local-p90-tmax.tif", threshold, climate_grid, units="degree_Celsius")
        districts.to_parquet(stage / "district-heat-exposure.parquet", index=False)
        annual.to_parquet(stage / "annual-exposure.parquet", index=False)
        render(stage / "heat-exposure.png", differences, climate_grid, districts)
        report(stage / "report.json", {
            "schema_version": 1, "source": manifest([temp_path, pop_path, boundary_path]),
            "baseline_years": BASELINE, "recent_years": RECENT, "months": WARM_MONTHS,
            "alternative_absolute_threshold_c": HEAT_C, "climate_sample_points": int(np.prod(climate_grid.shape)),
            "n_days": int(92 * len(years)), "sampling_spacing_degrees": 0.2,
            "population_reference_year": 2020, "districts": districts.drop(columns="geometry").to_dict("records"),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)
