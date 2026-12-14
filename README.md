# Geospatial Intelligence Workbench

![Three geospatial benchmarks and their measured reference results](assets/cover.webp)

Three reproducible regional benchmarks for land conversion, radar deformation, and historical heat exposure. The projects work from documented public datasets and publish validation metrics, spatial outputs, and input provenance.

| Project | Evidence from the reference run |
| --- | --- |
| [Urban Growth Intelligence](Projects/01-urban-growth-intelligence) | 112,560 geographically and temporally held-out cells. The CNN reached 0.154 AP versus 0.150 for a recent-growth baseline. The feature-based model reached the highest F1 at its validation-selected threshold. |
| [Sentinel-1 Coherent Ground Motion](Projects/02-sentinel1-deformation) | 15,955 coherent candidate pixels. Weighted time-series inversion reduced held-out interferogram MAE from 9.39 to 0.49 mm relative to a constant-velocity model. |
| [Climate Heat Exposure](Projects/03-climate-heat-exposure) | 26 warm seasons at 15 ERA5-Land sample points, intersected with GHS-POP and district boundaries. The district change intervals include zero. |

These projects cover PyTorch spatial tensors, statistical modelling, spatial autocorrelation, SAR phase and coherence, population-weighted exposure, CRS alignment, raster and vector analytics, and chunked Zarr storage. Dask builds the cube arrays. GeoParquet provides governed spatial summaries, GeoTIFFs provide GIS-ready maps, and NetCDF carries the gridded climate inputs. Raw single-look complex processing and asset-level decisions are beyond these evaluation scopes.

## Run the benchmarks

Use Python 3.12 and the pinned dependencies. A CPU-only PyTorch wheel is sufficient.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
~~~

The local portfolio workspace includes prepared inputs under `data/` and complete reference outputs under `runs/`. The public source lists checksums and stable provider URLs for rebuilding the inputs. Fetch a project's public source files only when the prepared data are unavailable. Use a new output directory to run another benchmark.

~~~bash
python -m agt.urban   --data data/urban   --out runs/urban-rerun
python -m agt.insar   --data data/insar   --out runs/insar-rerun
python -m agt.climate --data data/climate --out runs/climate-rerun
~~~

For example, rebuild the urban inputs as follows. The other project pages describe their equivalent commands.

~~~bash
python -m agt.fetch Projects/01-urban-growth-intelligence/provenance.json --out raw/urban
python -m agt.prepare urban --raw raw/urban --out data/urban
~~~

Each report records input digests and validation scope. Full-frame optical and SAR downloads stay outside version control. Distribute provider data according to their source terms.
