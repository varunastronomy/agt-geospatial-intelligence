# Sentinel-1 Coherent Ground Motion

Estimate relative line-of-sight displacement over Campi Flegrei from public COMET LiCSAR unwrapped Sentinel-1 interferograms and coherence maps. The retained network for descending frame `124D_04854_171313` covers 11 acquisition dates from 17 June to 15 October 2023. [COMET LiCSAR portal](https://comet.nerc.ac.uk/COMET-LiCS-portal/)

![Sentinel-1 relative LOS slope and training coherence map](deformation.png)

## Method

- Align mismatched input grids to the phase template with nearest-neighbor resampling. Convert unwrapped phase to relative LOS millimetres using the Sentinel-1 wavelength and subtract a coherence-screened reference patch. Select the patch on training interferograms. Each withheld pair is referenced using its observed values in that same patch.
- Exclude pairs with usable phase and coherence over fewer than 2% of the study grid. Keep a connected training graph of 13 pairs and withhold three redundant interferograms. Fit epoch displacements by coherence-weighted least squares with the first epoch fixed at zero. Compare with constant LOS velocity on the identical held-out areas. [LiCSBAS interferogram time-series approach](https://doi.org/10.3390/rs12030424)
- Retain pixels with complete training support above 0.20 coherence and mean training coherence of at least 0.55. The published points are coherence-screened candidates. This workflow starts with processed interferograms. Raw SLC persistent scatterer extraction and independent GNSS validation are beyond its scope.

## Results

The inversion retained **15,955 candidate pixels**. Across 47,841 valid held-out edge/pixel residuals, MAE was **0.49 mm** with epoch inversion versus **9.39 mm** with constant LOS velocity. RMSE was 4.81 mm versus 14.07 mm. Held-out pairs share acquisitions with the training network, so this measures interferogram reconstruction. The annualized slope describes relative LOS movement over the observed period and cannot be read as absolute vertical displacement. [Measured report](report.json)

## Outputs

`los-displacement.zarr`, `relative-los-slope.tif`, `mean-coherence.tif`, and `coherent-points.parquet` contain the referenced epoch cube, GIS layers, and screened candidate points. Four of the downloaded pairs were excluded for insufficient area coverage. The manifest identifies the precise sources used in the local archive subset.

~~~bash
python -m agt.fetch Projects/02-sentinel1-deformation/provenance.json --out raw/insar
python -m agt.prepare insar --raw raw/insar --out data/insar
python -m agt.insar --data data/insar --out runs/insar-rerun
~~~
