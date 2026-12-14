from pathlib import Path

import numpy as np
import pytest
import zarr
from rasterio.crs import CRS
from rasterio.transform import from_origin

from agt.climate import index_population, thermal_exposure
from agt.geo import Grid, cube, write_zarr
from agt.insar import invert, network, split_edges
from agt.urban import residual_moran, spatial_partitions


def test_spatial_training_cores_do_not_share_blocks_or_patch_pixels():
    blocks, split = spatial_partitions((224, 256))
    groups = [set(blocks[split == i]) for i in range(3)]
    assert all(groups)
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    assert (split[30:34] == -1).all()


def test_moran_detects_spatially_clustered_residuals():
    values = np.zeros((12, 12))
    values[:, 6:] = 1
    assert residual_moran(values) > 0.8


def test_network_inversion_retains_rank_and_reconstructs_epoch_signal():
    dates = [f"202301{x:02d}" for x in range(1, 7)]
    pairs = [f"{left}_{right}" for i, left in enumerate(dates) for right in dates[i + 1:]]
    _, years, design = network(pairs)
    train, test = split_edges(design, years)
    assert np.linalg.matrix_rank(design[train]) == len(dates) - 1
    assert not set(train) & set(test)
    true = np.arange(len(dates))[:, None] ** 2 * np.array([[1.0, 1.5]])
    observed = design @ true[1:]
    actual = invert(design[train], observed[train], np.ones_like(observed[train]))
    np.testing.assert_allclose(actual, true, atol=1e-10)


def test_population_weights_preserve_counts_and_respect_missing_cells():
    crs = CRS.from_epsg(4326)
    population = np.array([[2.0, 2.0, 6.0, np.nan]])
    fine = Grid(crs, from_origin(0, 1, 0.25, 1), 1, 4)
    coarse = Grid(crs, from_origin(0, 1, 0.5, 1), 1, 2)
    ids = index_population(population, fine, coarse)
    assert ids.tolist() == [[0, 0, 1, -1]]
    weights = np.bincount(ids[ids >= 0], weights=population[ids >= 0], minlength=2)
    assert weights.sum() == 10
    np.testing.assert_allclose(thermal_exposure(np.array([[[2, 7]]]), weights), [5.0])


def test_zarr_preserves_spatial_coordinates_and_missing_cells(tmp_path: Path):
    grid = Grid(CRS.from_epsg(4326), from_origin(14, 41, 0.01, 0.01), 2, 2)
    values = np.array([[[1, 2], [3, np.nan]]])
    target = tmp_path / "stack.zarr"
    write_zarr(cube(values, grid, "epoch", [2020], "value", "mm"), target)
    reopened = zarr.open_consolidated(str(target), mode="r")
    assert reopened["value"].attrs["_ARRAY_DIMENSIONS"] == ["epoch", "y", "x"]
    np.testing.assert_allclose(reopened["value"][:], values, equal_nan=True)
    assert reopened["spatial_ref"].attrs["spatial_ref"]
    with pytest.raises(zarr.errors.ContainsGroupError):
        write_zarr(cube(values, grid, "epoch", [2020], "value", "mm"), target)
