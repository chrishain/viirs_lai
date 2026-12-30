# VIIRS LAI composites

Builds a leaf area index composite for any bounding box, date, QC choice and output
resolution, written as Cloud Optimized GeoTIFFs in EPSG:4326.

VIIRS LAI is distributed as 8-day, 500 m composites on sinusoidal tiles, not swaths. The
script uses every tile that intersects the box, for the 8-day period containing the date.

## Setup

```powershell
conda create -n viirs_lai -c conda-forge python=3.12 earthaccess rasterio h5py numpy pytest pytest-xdist matplotlib-base rio-cogeo
```

Downloads need a free [NASA Earthdata account](https://urs.earthdata.nasa.gov). Log in once;
this saves your login in plain text in a `.netrc` file in your user folder:

```powershell
conda run --no-capture-output -n viirs_lai python -c "import earthaccess; earthaccess.login(strategy='interactive', persist=True)"
```

## Run

```powershell
conda run -n viirs_lai python viirs_lai.py --bbox -92 24 -75 37 --date 2024-07-04 --res 0.005 --sensors snpp
```

| Option | Default | Meaning |
|---|---|---|
| `--sensors` | all three | `snpp`, `noaa20`, `noaa21` |
| `--scf-qc` | `0,1` | 0 best, 1 saturated, 2 empirical (geometry), 3 empirical (other) |
| `--cloud` | `0,1` | 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy |
| `--aerosol` | `0,1,2,3` | 0 climatology, 1 low, 2 average, 3 high |
| `--drop-shadow` | off | remove cloud-shadow pixels, which are kept by default |
| `--allow-cirrus`, `--allow-snow`, `--allow-dead-detector` | off | keep pixels with that condition |
| `--resampling` | `auto` | nearest near native resolution, area average from about 0.0083° |
| `--workers` | CPU threads minus 2 | blocks processed at once; lower it to use less memory |
| `--tag` | none | suffix for output names, useful when comparing QC settings |

Cloud-shadow pixels are kept because the flag is so common: in the Southeast test (Suomi NPP,
3-10 July 2024) it marked 42% of the pixels with an LAI value. Dropping them cut coverage of
those pixels from 71% to 37% and raised mean LAI from 3.03 to 3.15.

Where several sensors have data, each pixel uses the best `SCF_QC` class available and
averages the sensors that tie.

## Outputs

- `*_lai.tif`: leaf area index, float32, nodata -9999
- `*_count.tif`: number of sensors used in each pixel (0 = none)
- `*_scfqc.tif`: `SCF_QC` class of the values used, nodata 255

The period, QC settings and source files are stored in each file's tags.

## Gap filling (prototype)

`gapfill.py` fills missing pixels using past data only, for one tile (h11v05, NOAA-20):

    fill = normal(pixel, period) + alpha * rho^k * recent anomaly

`k` is the number of 8-day periods since the last good observation. The normal is a smoothed
median by period; `alpha` and `rho` are fitted by biome and season.

```powershell
conda run -n viirs_lai python gapfill.py download
conda run -n viirs_lai python gapfill.py stack
conda run -n viirs_lai python gapfill.py evaluate
conda run -n viirs_lai python gapfill.py fill --date 2025-07-04
```

The download is 3.1 GB and the working files add about 2.6 GB, all in `data/`.

Test on 34.5 million good 2025 pixels hidden using real cloud gaps from 2020 and 2022, with
the normal built from 2018-2024:

| Method | RMSE | Mean abs. error | Bias |
|---|---|---|---|
| Last value carried forward | 1.266 | 0.727 | -0.032 |
| Climatology | 0.951 | 0.525 | +0.059 |
| Climatology + fading anomaly | 0.939 | 0.517 | +0.072 |

This is one tile and one test year. `fill` writes LAI, method (0 observed, 1 climatology +
anomaly, 2 climatology only), gap length and expected error, on the native sinusoidal grid.
To fill and merge many tiles, use the pipeline below.

## Gap-filled composites on a cluster

`pipeline.py` downloads, gap-fills and merges every tile in a bounding box. `slurm/submit.sh`
runs it on Slurm; for another scheduler, run the same steps from your own job scripts.

| Step | Runs once per | Needs internet |
|---|---|---|
| `plan` | run | yes |
| `download` | tile | yes, with an Earthdata login |
| `process` (stack and climatology) | tile | no |
| `fit` | run, after every tile is processed | no |
| `fill` | tile | no |
| `merge` | date | no |

### First run

```bash
git clone https://github.com/chrishain/viirs_lai.git && cd viirs_lai
conda env create -f environment.yml && conda activate viirs_lai
python -c "import earthaccess; earthaccess.login(strategy='interactive', persist=True)"
python -m pytest -n 4 tests
```

Edit the settings at the top of `slurm/submit.sh`, or pass them in. Start with the Southeast:

```bash
RUN=$SCRATCH/lai_se BBOX="-92 24 -75 37" DATES="2025-07-04" \
SBATCH_EXTRA="--account=MYPROJECT" bash slurm/submit.sh
```

If compute nodes have no internet, add `DOWNLOAD_ON=login`, or use
`DOWNLOAD_EXTRA="--partition=NAME"` to pick a data-transfer partition. Then try the full box with
`BBOX="-180 0 0 90"` and a new `RUN` folder.

### Checking and rerunning

```bash
python pipeline.py status --run $SCRATCH/lai_se
```

This lists unfinished tiles by index; logs are in `RUN/logs`. If a job fails, Slurm leaves the
later jobs waiting: cancel them with `scancel`, fix the cause and run `submit.sh` again. Finished
downloads and processing are skipped. To add a new period, rerun with the new `DATES`; only
the new files are downloaded and stacked.

### Outputs, in `RUN/composites`

- `*_lai.tif`: observed LAI where available, otherwise filled
- `*_method.tif`: 0 observed, 1 climatology + anomaly, 2 climatology only, 3 not filled.
  At coarse resolution this is replaced by `*_pctobs.tif`, the percentage that was observed
- `*_gap.tif`: 8-day periods since the last observation (the longest, at coarse resolution)
- `*_sigma.tif`: expected error of filled values

`RUN/fit_report.md` compares errors with and without the anomaly for each latitude band.

### How it differs from the prototype

- The fading is fitted by biome, season and 10-degree latitude band across all tiles, and
  blended between bands so tile edges don't show.
- Periods more than 4 periods (`--max-interp`) from any with enough history are left empty, so
  Arctic winter is not invented.
- Several satellites can be combined: the best `SCF_QC` class wins and ties are averaged.
- For a fair near-real-time test, the dates must be later than the climatology years.

## Speed

Large boxes are processed in blocks, so memory stays modest. Measured on an 8-core i7-9700F
with 16 GB of memory, Suomi NPP only, 0.005°, 3-10 July 2024:

| Box (W S E N) | Output pixels | Tiles | Total, files cached | Peak memory |
|---|---|---|---|---|
| -92 24 -75 37 | 3,400 x 2,600 | 6 | 5 s | not measured |
| -180 0 0 90 | 36,000 x 18,000 | 74 | 75 s | 1.5 GB |

Downloading 68 tiles for the larger box added about 20 s. Every run prints its own timings.

## Checks

```powershell
conda run -n viirs_lai python -m pytest -n 4 tests
```

`check_output.py` compares a single-sensor composite with its source tiles and draws a map.
