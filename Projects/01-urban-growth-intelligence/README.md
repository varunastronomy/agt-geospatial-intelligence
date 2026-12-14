# Urban Growth Intelligence

Screen 100 m cells for built-up expansion and summarize built surface within fixed district boundaries across the Bengaluru region. The study uses five GHS-BUILT-S R2023A epochs from 2000 through 2020. The growth reference is a gain of at least 300 m² of built surface per cell in a five-year interval. Built surface is measured in square metres per cell in the source Mollweide grid. [European Commission JRC GHSL](https://human-settlement.emergency.copernicus.eu/ghs_buS2023.php)

![GHSL growth reference, held-out CNN scores, and split locations](urban-results.png)

## Method

- Use 2000, 2005, and 2010 for training, 2005, 2010, and 2015 for validation, and 2010, 2015, and 2020 for testing. Train and evaluate in disjoint 32 × 32 cell blocks. Remove two border cells from each block so 5 × 5 patches cannot cross a split boundary.
- Compare recent growth with a PyTorch patch CNN and a gradient-boosted model using local density, variation, and change features. Select each threshold on validation blocks. Report test average precision, F1, and spatial-block bootstrap intervals. The model scores are uncalibrated.
- Aggregate fixed 2021 district portions by cell centre and preserve CRS, valid support, and input provenance. These are built-surface estimates from a historical reference product. They do not establish cadastral ownership, a boundary change, or independently verified conversion of individual parcels. [geoBoundaries data source](https://www.geoboundaries.org/api)

## Results

The 858 × 874 grid contains 749,892 valid cells. The test uses 112,560 cells from 152 blocks, including 6,392 growth labels.

| Method | Average precision | F1 at validation cutoff | Residual Moran’s I |
| --- | ---: | ---: | ---: |
| Recent growth | 0.150 | 0.200 | 0.348 |
| PyTorch patch CNN | 0.154 | 0.211 | 0.551 |
| Neighborhood boosting | 0.143 | 0.245 | 0.375 |

The CNN ranks cells slightly better by average precision. Boosting has the highest thresholded F1, with overlapping block-bootstrap F1 intervals against the baseline. Positive residual autocorrelation shows that errors remain spatially clustered. The result supports candidate-area screening with review. [Measured report](report.json)

## Outputs

`built-surface.zarr`, `growth-2015-2020.tif`, `heldout-score.tif`, and `district-growth.parquet` link the cube, model scores, and fixed district records. The local run also includes CNN weights.

~~~bash
python -m agt.fetch Projects/01-urban-growth-intelligence/provenance.json --out raw/urban
python -m agt.prepare urban --raw raw/urban --out data/urban
python -m agt.urban --data data/urban --out runs/urban-rerun
~~~
