"""Blocked, temporally held-out urban growth screening on GHSL raster stacks."""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from torch import nn

from agt.geo import cube, manifest, output_directory, read_grid, report, write_raster, write_zarr

EPOCHS = (2000, 2005, 2010, 2015, 2020)
RADIUS = 2
THRESHOLD = 300  # Square metres of new built surface in a 100 m cell.
SEED = 472


def spatial_partitions(shape, block_size=32, radius=RADIUS):
    row, col = np.indices(shape)
    block_columns = (shape[1] + block_size - 1) // block_size
    blocks = (row // block_size) * block_columns + col // block_size
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(np.unique(blocks))
    if len(ids) < 10:
        raise ValueError("The study area needs at least 10 disjoint spatial blocks")
    first, second = int(len(ids) * .60), int(len(ids) * .80)
    assignment = np.zeros(len(ids), dtype=np.int8)
    assignment[ids[first:second]], assignment[ids[second:]] = 1, 2
    core = (
        (row % block_size >= radius) & (row % block_size < block_size - radius) &
        (col % block_size >= radius) & (col % block_size < block_size - radius) &
        (row >= radius) & (col >= radius) & (row < shape[0] - radius) & (col < shape[1] - radius)
    )
    return blocks, np.where(core, assignment[blocks], -1)


def patches(stack, indexes):
    view = sliding_window_view(stack, (2 * RADIUS + 1, 2 * RADIUS + 1), axis=(1, 2))
    rows, cols = indexes
    out = view[:, rows - RADIUS, cols - RADIUS].transpose(1, 0, 2, 3)
    return np.ascontiguousarray(out, dtype=np.float32) / 10000


class GrowthCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(2, 12, kernel_size=3), nn.ReLU(),
            nn.Conv2d(12, 12, kernel_size=3), nn.ReLU(), nn.Flatten(), nn.Linear(12, 1),
        )

    def forward(self, x):
        return self.model(x).flatten()


def estimate(model, lag, indices):
    pairs = np.column_stack(indices)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 1024):
            rows = pairs[start:start + 1024]
            scores.append(torch.sigmoid(model(torch.from_numpy(patches(lag, rows.T)))).numpy())
    return np.concatenate(scores)


def neighborhood_features(windows):
    older, newer = windows[:, 0], windows[:, 1]
    delta = newer - older
    center = (slice(None), RADIUS, RADIUS)
    spatial = (1, 2)
    return np.column_stack((
        older[center], newer[center], delta[center], older.mean(axis=spatial),
        newer.mean(axis=spatial), delta.mean(axis=spatial), newer.std(axis=spatial),
        delta.std(axis=spatial), (newer > 0.15).mean(axis=spatial),
    ))


def boosted_scores(model, stack, mask):
    indexes = np.column_stack(np.nonzero(mask))
    results = []
    for start in range(0, len(indexes), 8192):
        examples = patches(stack, indexes[start:start + 8192].T)
        results.append(model.predict_proba(neighborhood_features(examples))[:, 1])
    return np.concatenate(results)


def train(stack, labels, mask):
    y = labels[mask]
    positives, negatives = np.flatnonzero(y), np.flatnonzero(~y)
    if not len(positives) or not len(negatives):
        raise ValueError("Training requires both growth and stable cells")
    rng = np.random.default_rng(SEED)
    ids = np.r_[rng.choice(positives, min(len(positives), 11000), replace=False),
                rng.choice(negatives, min(len(negatives), 25000), replace=False)]
    coordinates = np.column_stack(np.nonzero(mask))
    inputs = torch.from_numpy(patches(stack, coordinates[ids].T))
    outcomes = torch.tensor(y[ids], dtype=torch.float32)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = GrowthCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.BCEWithLogitsLoss(pos_weight=(1 - outcomes.mean()) / outcomes.mean())
    for _ in range(6):
        for batch in torch.randperm(len(outcomes)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss(model(inputs[batch]), outcomes[batch]).backward()
            optimizer.step()
    forest = HistGradientBoostingClassifier(
        max_iter=110, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=SEED,
    ).fit(neighborhood_features(inputs.numpy()), outcomes.numpy())
    return model.eval(), forest, len(ids)


def validation_cutoff(y, scores):
    precision, recall, values = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(values[np.argmax(f1)])


def residual_moran(values):
    """Descriptive Moran's I using directed rook edges between evaluated cells."""
    mask = np.isfinite(values)
    centered = values - np.nanmean(values)
    horizontal = mask[:, :-1] & mask[:, 1:]
    vertical = mask[:-1] & mask[1:]
    weights = horizontal.sum() + vertical.sum()
    denom = np.nansum(centered**2)
    if not weights or not denom:
        return None
    products = (centered[:, :-1] * centered[:, 1:])[horizontal].sum()
    products += (centered[:-1] * centered[1:])[vertical].sum()
    return float(mask.sum() * products / (weights * denom))


def block_f1_interval(y, classified, blocks):
    group = np.unique(blocks)
    totals = np.array([
        (np.sum(y[blocks == b] & classified[blocks == b]), np.sum(~y[blocks == b] & classified[blocks == b]),
         np.sum(y[blocks == b] & ~classified[blocks == b]))
        for b in group
    ])
    rng = np.random.default_rng(SEED)
    tp, fp, fn = totals[rng.integers(0, len(group), (500, len(group)))].sum(axis=1).T
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(tp)), where=2 * tp + fp + fn > 0)
    return np.quantile(f1, [0.025, 0.975]).tolist()


def district_table(boundaries, grid, stack):
    rows = []
    for district in boundaries.to_crs(grid.crs).itertuples(index=False):
        covered = grid.mask(district.geometry) & np.isfinite(stack).all(axis=0)
        if not covered.any():
            continue
        totals = (stack[:, covered].sum(axis=1, dtype=np.float64) / 1e6).tolist()
        rows.append({
            "district": district.district, "valid_cells": int(covered.sum()),
            **{f"built_km2_{year}": value for year, value in zip(EPOCHS, totals, strict=True)},
            "change_km2_2000_2020": totals[-1] - totals[0],
            "geometry": district.geometry,
        })
    if not rows:
        raise ValueError("No valid raster cells intersect the district geometries")
    return gpd.GeoDataFrame(rows, crs=grid.crs)


def render(path, growth, prediction, holdout):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, array, cmap, title, limit in zip(
        axes, (growth, prediction, holdout), ("magma", "viridis", ListedColormap(("#216d96", "#d4772a", "#2f9c72"))),
        ("GHSL growth, 2015–2020", "CNN score on test blocks", "Spatial split (cores only)"),
        (1500, 1, 2), strict=True,
    ):
        img = ax.imshow(array, cmap=cmap, vmin=0, vmax=limit)
        ax.set_title(title)
        ax.set_axis_off()
        if title != "Spatial split (cores only)":
            fig.colorbar(img, ax=ax, shrink=.74, label="Built m² gained" if limit == 1500 else "Uncalibrated score")
        else:
            ax.legend(handles=[Patch(color=color, label=name) for color, name in
                               zip(cmap.colors, ("Train", "Validation", "Test"), strict=True)],
                      loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False)
    fig.suptitle("Bengaluru region · 100 m built-surface benchmark")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(data, output):
    raster_paths = [data / f"built-{year}.tif" for year in EPOCHS]
    boundaries = data / "districts.geojson"
    loaded = [read_grid(path) for path in raster_paths]
    grid = loaded[0][0]
    if any(other != grid for other, _ in loaded) or not grid.crs.is_projected:
        raise ValueError("All epochs must share the same projected grid")
    stack = np.stack([values for _, values in loaded])
    if np.any((stack < 0) | (stack > 10000)):
        raise ValueError("Built surface values must range from 0–10,000 m² in the 100 m product")
    common = np.isfinite(stack).all(axis=0)
    blocks, split = spatial_partitions(grid.shape)
    valid_neighborhood = sliding_window_view(np.pad(common, RADIUS), (5, 5)).all(axis=(-1, -2))
    examples = [(stack[i:i + 2], (stack[i + 2] - stack[i + 1]) >= THRESHOLD,
                 valid_neighborhood & (split == i)) for i in range(3)]
    if any(not np.any(labels[mask]) or np.all(labels[mask]) for _, labels, mask in examples):
        raise ValueError("Each split needs both growth and stable examples")
    model, booster, fitted = train(*examples[0])
    val, test = examples[1:]
    y_val, y_test = val[1][val[2]], test[1][test[2]]
    scores = {}
    methods = {
        "recent_growth_baseline": lambda lag, mask: (lag[1] - lag[0])[mask],
        "patch_cnn": lambda lag, mask: estimate(model, lag, np.nonzero(mask)),
        "neighborhood_boosting": lambda lag, mask: boosted_scores(booster, lag, mask),
    }
    with output_directory(output) as target:
        for name, method in methods.items():
            cutoff = validation_cutoff(y_val, method(val[0], val[2]))
            evaluated = method(test[0], test[2])
            classified = evaluated >= cutoff
            residuals = np.full(grid.shape, np.nan, dtype=np.float32)
            residuals[test[2]] = y_test.astype(float) - classified.astype(float)
            scores[name] = {
                "average_precision": float(average_precision_score(y_test, evaluated)),
                "f1_at_validation_cutoff": float(f1_score(y_test, classified)),
                "f1_block_bootstrap_95": block_f1_interval(y_test, classified, blocks[test[2]]),
                "validation_cutoff": cutoff,
                "residual_rook_moran_i": residual_moran(residuals),
            }
            if name == "patch_cnn":
                map_scores = np.full(grid.shape, np.nan, dtype=np.float32)
                map_scores[test[2]] = evaluated
                write_raster(target / "heldout-score.tif", map_scores, grid, value="uncalibrated CNN score")
        np.savez_compressed(target / "cnn-weights.npz",
                            **{name: weight.numpy() for name, weight in model.state_dict().items()})
        observed_growth = stack[-1] - stack[-2]
        write_raster(target / "growth-2015-2020.tif", observed_growth, grid, units="square metres per cell")
        district_table(gpd.read_file(boundaries), grid, stack).to_parquet(target / "district-growth.parquet", index=False)
        write_zarr(cube(stack, grid, "epoch", list(EPOCHS), "built_surface", "m2 per 100 m cell"),
                   target / "built-surface.zarr")
        render(target / "urban-results.png", observed_growth, map_scores, np.where(split >= 0, split, np.nan))
        report(target / "report.json", {
            "schema_version": 1, "source": manifest([*raster_paths, boundaries]),
            "epoch_definition": "GHSL historical product reference, fixed current district boundaries",
            "grid_crs": grid.crs.to_string(), "grid_shape": list(grid.shape), "reference_growth_threshold_m2": THRESHOLD,
            "valid_cells": int(common.sum()), "cells_test": int(len(y_test)), "positive_cells_test": int(y_test.sum()),
            "test_blocks": int(len(np.unique(blocks[test[2]]))), "training_cells_sampled": fitted, "methods": scores,
            "split": {"train": [2000, 2005, 2010], "validation": [2005, 2010, 2015], "test": [2010, 2015, 2020],
                      "block_size_pixels": 32, "removed_border_pixels": RADIUS},
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.out)
