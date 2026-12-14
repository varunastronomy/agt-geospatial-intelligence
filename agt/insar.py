"""Invert a local Sentinel-1 interferogram network into relative LOS estimates."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rio
from rasterio.warp import Resampling, reproject

from agt.geo import Grid, cube, manifest, output_directory, report, spatial_window, write_raster, write_zarr

FRAME = "124D_04854_171313"
BBOX = (14.03, 40.74, 14.35, 40.95)
WAVELENGTH_M = 0.05546576
MIN_COHERENCE = .20
MEAN_COHERENCE = .55
PORTAL = f"https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products.public/124/{FRAME}/interferograms"


def network(pairs):
    dates = sorted({day for edge in pairs for day in edge.split("_")})
    times = np.array([np.datetime64(datetime.strptime(day, "%Y%m%d"), "D") for day in dates])
    ids = {day: i for i, day in enumerate(dates)}
    a, b = np.array([(ids[start], ids[end]) for start, end in (pair.split("_") for pair in pairs)]).T
    if np.any(a >= b) or len(set(pairs)) != len(pairs):
        raise ValueError("Interferograms need unique forward-ordered pairs")
    matrix = np.zeros((len(pairs), len(dates)))
    matrix[np.arange(len(pairs)), a] = -1
    matrix[np.arange(len(pairs)), b] = 1
    mat = matrix[:, 1:]
    years = ((times - times[0]).astype(float) / 365.25).astype(float)
    return times, years, mat


def split_edges(design, years):
    duration = design @ years[1:]
    tree, extra = [], []
    for row in np.argsort(duration, kind="stable"):
        extended = tree + [int(row)]
        if np.linalg.matrix_rank(design[extended]) > len(tree):
            tree.append(int(row))
        else:
            extra.append(int(row))
    if len(tree) != design.shape[1] or len(extra) < 3:
        raise ValueError("A connected graph with at least three redundant edges is required")
    rng = np.random.default_rng(190)
    test = rng.choice(extra, max(3, round(len(extra) * 0.4)), replace=False)
    train = np.setdiff1d(np.arange(len(design)), test)
    return train, np.sort(test)


def crop_inputs(directory, pairs):
    arrays, confidence, paths = [], [], []
    grid = None
    for pair in pairs:
        edge = []
        for kind in ("unw", "cc"):
            path = directory / f"{pair}.geo.{kind}.tif"
            paths.append(path)
            with rio.open(path) as ds:
                window = spatial_window(ds, BBOX)
                values = ds.read(1, window=window, masked=True).astype(np.float32).filled(np.nan)
                current = Grid(ds.crs, ds.window_transform(window), *values.shape)
                if grid is None:
                    grid = current
                if current != grid:
                    aligned = np.full(grid.shape, np.nan, dtype=np.float32)
                    reproject(
                        values, aligned, src_transform=current.transform, src_crs=current.crs,
                        src_nodata=np.nan, dst_transform=grid.transform, dst_crs=grid.crs,
                        dst_nodata=np.nan, resampling=Resampling.nearest,
                    )
                    values = aligned
                if kind == "cc":
                    if ds.dtypes[0] == "uint8":
                        values /= 255
                    if np.any((values < 0) | (values > 1)):
                        raise ValueError("Coherence outside its expected unit interval")
                edge.append(values)
        arrays.append(edge[0])
        confidence.append(edge[1])
    return grid, np.stack(arrays), np.stack(confidence), paths


def reference_patch(phase, cc, train):
    """Choose a coherent eastern reference using training interferograms only."""
    valid = (cc[train] >= .30) & np.isfinite(phase[train])
    persistent = valid.all(axis=0)
    quality = np.where(persistent, np.mean(cc[train], axis=0), 0)
    h, w = persistent.shape
    size = 14
    blocks = []
    for row in range(0, h - size + 1, size):
        for col in range(w * 2 // 3, w - size + 1, size):
            rx, cx = slice(row, row + size), slice(col, col + size)
            if persistent[rx, cx].sum() >= size * size // 3:
                blocks.append((float(quality[rx, cx].mean()), row, col))
    if not blocks:
        raise ValueError("No eastern reference patch has persistent support on the training network")
    _, row, col = max(blocks)
    patch = np.zeros_like(persistent)
    patch[row:row + size, col:col + size] = persistent[row:row + size, col:col + size]
    return patch


def relative_los(phase, coherence, patch):
    reference = []
    for i in range(len(phase)):
        values = phase[i][patch & (coherence[i] >= .30) & np.isfinite(phase[i])]
        if len(values) < 10:
            raise ValueError("An interferogram lacks ten valid reference pixels")
        reference.append(np.median(values))
    mm_per_rad = -1000 * WAVELENGTH_M / (4 * np.pi)
    return ((phase - np.asarray(reference)[:, None, None]) * mm_per_rad).astype(np.float32)


def invert(design, observations, weight):
    """Solve weighted epoch displacements with the first epoch fixed at zero."""
    matrix = np.einsum("et,ep,eu->ptu", design, weight, design, optimize=True)
    rhs = np.einsum("et,ep,ep->pt", design, weight, observations, optimize=True)
    solved = np.linalg.solve(matrix, rhs[..., None])[..., 0].T
    return np.vstack((np.zeros(observations.shape[1]), solved))


def evaluate(mm, cc, patch, design, years, train, test):
    usable = np.all(np.isfinite(mm[train]) & (cc[train] >= MIN_COHERENCE), axis=0)
    usable &= np.mean(cc[train], axis=0) >= MEAN_COHERENCE
    usable &= ~patch
    indexes = np.flatnonzero(usable)
    if not len(indexes):
        raise ValueError("No pixels meet the multi-epoch coherent support rule")
    timeseries = np.full((len(years), usable.size), np.nan, dtype=np.float32)
    velocity = np.full(usable.size, np.nan, dtype=np.float32)
    fit_errors = {"constant_los_velocity": [], "weighted_epoch_inversion": []}
    design_t = design[train]
    duration = design @ years[1:]
    centered_time = years - years.mean()
    for start in range(0, len(indexes), 1024):
        ids = indexes[start:start + 1024]
        weight = cc[train].reshape(len(train), -1)[:, ids].astype(float)**2
        observed = mm[train].reshape(len(train), -1)[:, ids].astype(float)
        result = invert(design_t, observed, weight)
        timeseries[:, ids] = result
        velocity[ids] = (centered_time @ result) / (centered_time @ centered_time)
        linear = ((duration[train, None] * observed) * weight).sum(axis=0)
        linear /= ((duration[train, None] ** 2) * weight).sum(axis=0)
        held = mm[test].reshape(len(test), -1)[:, ids]
        mask = np.isfinite(held) & (cc[test].reshape(len(test), -1)[:, ids] >= MIN_COHERENCE)
        if mask.any():
            for name, estimated in (("constant_los_velocity", duration[test, None] * linear[None, :]),
                                    ("weighted_epoch_inversion", design[test] @ result[1:])):
                fit_errors[name].append((estimated - held)[mask])
    error = {name: error_summary(np.concatenate(values)) for name, values in fit_errors.items() if values}
    if len(error) != 2:
        raise ValueError("No valid held-out edge pixels were available")
    return timeseries.reshape((len(years), *usable.shape)), velocity.reshape(usable.shape), usable, error


def error_summary(values):
    return {
        "edge_pixel_samples": len(values), "mae_mm": float(np.mean(np.abs(values))),
        "rmse_mm": float(np.sqrt(np.mean(values**2))), "median_abs_mm": float(np.median(np.abs(values))),
    }


def render(path, velocity, cc, patch, grid, dates):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
    cap = max(1, float(np.nanquantile(np.abs(velocity), .95)))
    extent = rio.transform.array_bounds(*grid.shape, grid.transform)
    bounds = (extent[0], extent[2], extent[1], extent[3])
    m = axes[0].imshow(velocity, cmap="RdBu_r", vmin=-cap, vmax=cap, extent=bounds)
    fig.colorbar(m, ax=axes[0], shrink=.72, label="Relative LOS slope (mm/year)")
    m = axes[1].imshow(cc, cmap="viridis", vmin=0, vmax=1, extent=bounds)
    fig.colorbar(m, ax=axes[1], shrink=.72, label="Training mean coherence")
    x, y = grid.coordinates()
    for ax in axes:
        row, col = np.where(patch)
        ax.scatter(float(np.mean(x[col])), float(np.mean(y[row])), marker="+", c="black", s=65)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    axes[0].set_title("Coherent terrain pixels")
    axes[1].set_title("Reference patch marked with +")
    fig.suptitle(f"Campi Flegrei · relative Sentinel-1 displacement, {dates[0]} to {dates[-1]}")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(data, output):
    listed = json.loads((data / "selection.json").read_text())
    if any(not isinstance(pair, str) or len(pair) != 17 or not pair[:8].isdigit() or not pair[-8:].isdigit()
           or pair[8] != "_" for pair in listed):
        raise ValueError("Invalid interferogram IDs")
    pairs = [pair for pair in listed if all((data / f"{pair}.geo.{kind}.tif").exists() for kind in ("unw", "cc"))]
    grid, phase, cc, paths = crop_inputs(data, pairs)
    counts = (np.isfinite(phase) & (cc >= MIN_COHERENCE)).sum(axis=(1, 2))
    keep = counts >= max(100, int(np.ceil(.02 * grid.height * grid.width)))
    rejected = [pair for pair, good in zip(pairs, keep, strict=True) if not good]
    pairs = [pair for pair, good in zip(pairs, keep, strict=True) if good]
    phase, cc = phase[keep], cc[keep]
    times, years, design = network(pairs)
    train, test = split_edges(design, years)
    patch = reference_patch(phase, cc, train)
    los = relative_los(phase, cc, patch)
    stack, velocity, usable, evaluation = evaluate(los, cc, patch, design, years, train, test)
    x, y = grid.coordinates()
    row, col = np.where(usable)
    coherence = np.mean(cc[train], axis=0)
    points = gpd.GeoDataFrame(
        {"los_mm_per_year": velocity[usable], "mean_coherence": coherence[usable]},
        geometry=gpd.points_from_xy(x[col], y[row], crs=grid.crs),
    )
    with output_directory(output) as target:
        write_zarr(cube(stack, grid, "epoch", times, "relative_los", "mm"),
                   target / "los-displacement.zarr")
        write_raster(target / "relative-los-slope.tif", velocity, grid, units="mm/year relative LOS")
        write_raster(target / "mean-coherence.tif", coherence, grid, units="unitless")
        points.to_parquet(target / "coherent-points.parquet", index=False)
        render(target / "deformation.png", velocity, coherence, patch, grid, times)
        report(target / "report.json", {
            "schema_version": 1, "frame": FRAME, "bounding_box_epsg4326": BBOX, "archive": PORTAL,
            "source": manifest(paths), "missing_selected_pairs": sorted(set(listed)-set(pairs)-set(rejected)),
            "excluded_for_unusable_aoi_coverage": rejected,
            "acquisitions": times.astype(str).tolist(),
            "train_edges": [pairs[i] for i in train], "test_edges": [pairs[i] for i in test],
            "reference_pixels": int(patch.sum()), "coherent_candidate_pixels": len(points),
            "minimum_edge_coherence": MIN_COHERENCE, "minimum_mean_coherence": MEAN_COHERENCE,
            "heldout_edge_errors": evaluation,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)
