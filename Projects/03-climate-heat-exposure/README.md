# Climate Heat Exposure

Estimate changes in historical warm-season heat exposure across district portions in the Bengaluru region. The benchmark uses daily maximum temperature from 2000–2025, sampled at 15 ERA5-Land grid locations spaced 0.2° apart. The dated observations are stored in NetCDF. Use the result as coarse regional screening. [ERA5-Land historical data via Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api)

![Baseline versus recent heat exposure with population weighting and uncertainty intervals](heat-exposure.png)

## Method

- Define the warm season as March–May and check that every year contains all 92 days. Evaluate days above the local 2000–2019 90th percentile. Use days at or above 35°C as a threshold sensitivity check.
- Assign each 1 km GHS-POP cell once by its centre to a climate cell and count only cells within the intersected district portions. Reuse the 2020 population surface in both periods so the difference isolates the measured hazard rather than changing population. [European Commission JRC GHS-POP](https://human-settlement.emergency.copernicus.eu/ghs_pop2023.php)
- Compare the 2000–2019 baseline with 2020–2025. Resample seasonal totals with circular two-year blocks to describe uncertainty. The sampled climate field cannot resolve street-scale conditions.

## Results

The reference benchmark covers 2,392 warm-season days and produces eight district-partition records. For the Bangalore district portion, the point estimate is **−1.03 hot days per year** from baseline to recent period, with a 95% year-block interval from **−9.38 to +9.13 days**. All eight intervals include zero, so this run provides no clear evidence of a directional change. The population figures are modelled counts on the benchmark grid, useful as exposure weights. [Measured report](report.json)

## Outputs

`hot-days.zarr`, `local-p90-tmax.tif`, `warm-season-delta.tif`, `district-heat-exposure.parquet`, and `annual-exposure.parquet` provide the seasonal cube, hazard layers, exposure records, and confidence intervals. The weather sampling footprint covers district portions and makes no claim about whole-district exposure.

~~~bash
python -m agt.fetch Projects/03-climate-heat-exposure/provenance.json --out raw/climate
python -m agt.prepare climate --raw raw/climate --out data/climate
python -m agt.climate --data data/climate --out runs/climate-rerun
~~~
