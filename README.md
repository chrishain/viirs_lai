# VIIRS and MODIS LAI composites

Builds a leaf area index composite for any bounding box, date, QC choice and output
resolution, written as Cloud Optimized GeoTIFFs in EPSG:4326.

VIIRS LAI is distributed as 8-day, 500 m composites on sinusoidal tiles, not swaths. The
script uses every tile that intersects the box, for the 8-day period containing the date.

## Setup

```powershell
conda create -n viirs_lai -c conda-forge python=3.12 earthaccess rasterio h5py pyhdf numpy pytest pytest-xdist matplotlib-base rio-cogeo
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
| `--sensors` | the three VIIRS | VIIRS `snpp`, `noaa20`, `noaa21`, or MODIS `terra`, `aqua` |
| `--scf-qc` | `0,1` | 0 best, 1 saturated, 2 empirical (geometry), 3 empirical (other) |
| `--cloud` | VIIRS `0,1`; MODIS `0,3` | **codes differ**: see the MODIS section |
| `--aerosol` | `0,1,2,3` | VIIRS: 0 climatology, 1 low, 2 average, 3 high. MODIS: 0 none or low, 1 average or high |
| `--drop-shadow` | off | remove cloud-shadow pixels, which are kept by default |
| `--drop-internal-cloud` | off | MODIS only: remove pixels in the internal cloud mask |
| `--allow-cirrus`, `--allow-snow`, `--allow-dead-detector` | off | keep pixels with that condition |
| `--resampling` | `auto` | nearest near native resolution, area average from about 0.0083° |
| `--workers` | CPU threads minus 2 | blocks processed at once; lower it to use less memory |
| `--tag` | none | suffix for output names, useful when comparing QC settings |

Cloud-shadow pixels are kept because the flag is so common: in the Southeast test (Suomi NPP,
3-10 July 2024) it marked 42% of the pixels with an LAI value. Dropping them cut coverage of
those pixels from 71% to 37% and raised mean LAI from 3.03 to 3.15.

Where several sensors have data, each pixel averages all main-algorithm values (`SCF_QC` 0 and 1).
Backup values (2 and 3) are used only if you allow them and there is nothing better. Versions
before this rule preferred class 0 over 1 (saturated), which made combined LAI read low in dense
vegetation. Pipeline runs with several sensors restack themselves when rerun.

## Outputs

File names start with `viirs_lai` or `modis_lai`.

- `*_lai.tif`: leaf area index, float32, nodata -9999
- `*_count.tif`: number of sensors used in each pixel (0 = none)
- `*_scfqc.tif`: worst `SCF_QC` class among the values used, nodata 255

The period, QC settings and source files are stored in each file's tags.

## MODIS (Terra and Aqua)

```powershell
conda run -n viirs_lai python viirs_lai.py --bbox -92 24 -75 37 --date 2024-07-04 --sensors terra aqua
```

This uses MOD15A2H and MYD15A2H v061, on the same tiles and 8-day periods as VIIRS. On a cluster:

```bash
RUN=$SCRATCH/lai_modis_se SENSORS="terra aqua" CLIM_YEARS="2003 2024" DATES="2025-07-04" \
SBATCH_EXTRA="--account=MYPROJECT" bash slurm/submit.sh
```

- **Cloud codes differ.** MODIS: 0 clear, 1 cloudy, 2 mixed, 3 not defined, assumed clear.
  VIIRS: 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy.
- **Terra stopped collecting data on 1 December 2026**, and Aqua is due to end too. Use MODIS for
  the long record and VIIRS for ongoing near-real-time work.
- **MODIS reads low from 2023.** Differences from NOAA-20 on matched h11v05 broadleaf forest
  pixels, June-August:

  | | 2018-2022 | 2023 | 2024 | 2025 |
  |---|---|---|---|---|
  | Terra | -0.13 to -0.02 | -0.38 | -0.47 | -0.69 |
  | Aqua | -0.27 to -0.19 | -0.40 | -0.65 | -1.08 |

  Suomi NPP stayed within 0.12 of NOAA-20. Orbit drift is the likely cause, not a proven one.
  Use VIIRS from 2023, and end MODIS `--clim-years` in 2022: the last two climatology years are
  also used to fit the fill. Five other tiles show the same drift, some of them weaker: see
  [Harmonizing MODIS and VIIRS](#harmonization-tests).
- **MODIS and VIIRS can't be mixed in an ordinary run**, because offsets between them aren't
  corrected. To combine them, see [One record from MODIS and VIIRS](#one-record-from-modis-and-viirs).
- **Land cover** comes from MCD12Q1, using the newest map within the climatology years.
- **Size.** For 2003-2024 plus half of 2025, tile h11v05 has 2,068 files (16.5 GB).

Southeast test, 3-10 July 2024, 0.005 degrees, default QC. Differences use pixels both have:

| Composite | Box covered | Mean LAI | Mean difference from Suomi NPP |
|---|---|---|---|
| Terra | 27.6% | 2.85 | -0.19 |
| Aqua | 23.2% | 2.96 | -0.14 |
| Terra + Aqua | 34.8% | 2.92 | -0.18 |
| VIIRS Suomi NPP | 31.5% | 3.03 | |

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
runs it on Slurm; for another scheduler, run the same steps from your own job scripts. For one
large machine without a scheduler, see [below](#on-one-large-machine-without-slurm).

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

For the contiguous US, `tile_lists/conus.txt` names the 14 tiles with US land. The box alone would
add three with none. Set `TILE_LIST` (or `plan --tiles FILE`) to use a list:

```bash
RUN=$SCRATCH/lai_conus_snpp BBOX="-125 24 -66.5 49.5" TILE_LIST=tile_lists/conus.txt \
SENSORS=snpp CLIM_YEARS="2012 2025" DATES="2025-07-04" PLAN_EXTRA="--two-sided" \
SBATCH_EXTRA="--account=MYPROJECT" bash slurm/submit.sh
```

For a long record, add `--date-range START END` to `PLAN_EXTRA` and raise `FILL_TIME`. A two-sided
fill took about 8 to 22 minutes per tile for each year of 46 dates (estimated from two small
slices of h11v05, 4 workers), so 14 years can need over 5 hours.

### On one large machine, without Slurm

Set up as above, then use `run_local.py` instead of `submit.sh`:

```bash
python run_local.py --run /scratch/lai_se --bbox -92 24 -75 37 --sensors noaa20 \
    --clim-years 2018 2024 --dates 2025-07-04
```

It accepts every `plan` option, such as `--two-sided` and `--date-range`. Add
`--dry-run` to see how it would share the machine: this only plans the run.

| Option | Default | Meaning |
|---|---|---|
| `--cores` | all but 4 | cores to use |
| `--mem-gb` | 80% of free memory | memory to stay within, by estimate |
| `--downloads` | 4 | tiles downloaded at once |
| `--keep-raw` | off | keep downloaded files after each tile is processed |
| `--no-download` | off | use only files already downloaded |

Each tile is processed as soon as its download finishes. A worker needs about 1.4 GB, so 60
cores need about 100 GB; with less memory, fewer tiles run at once.

For long runs, use `tmux`, or `nohup` so it survives logging out:

```bash
nohup python run_local.py --run /scratch/lai_se > lai_se.log 2>&1 &
```

For the 14 contiguous-US tiles on 32 cores:

```bash
python run_local.py --run /scratch/lai_conus_snpp --cores 32 --keep-raw \
    --bbox -125 24 -66.5 49.5 --tiles tile_lists/conus.txt --sensors snpp \
    --clim-years 2012 2025 --dates 2025-07-04 --two-sided
```

With only `--run`, it carries on with a run that is already planned. After a failure or Ctrl-C,
run it again: finished work is skipped, and only what changed is filled or merged again.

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
- `*_gap.tif`: 8-day periods since the last observation, or to the nearest one on either side with
  `--two-sided` (the longest, at coarse resolution)
- `*_sigma.tif`: expected error of filled values

`RUN/fit_report.md` compares errors with and without the anomaly for each latitude band.

### Smoothed maps (optional)

Single 8-day values are noisy. For a run that is already filled, this adds `*_smooth.tif` for every
date and changes no other file:

```bash
python run_local.py --run /scratch/lai_conus_joined --cores 32 --smooth-only
```

Or add `--smooth` to a full `run_local.py` command. The dates must be consecutive 8-day periods, as
`--date-range` gives. Each value is the normal for the time of year plus the average departure from
normal over five periods (about 40 days), using observed and filled values. The highest and lowest
of the five are left out first, which removes single outliers. The first and last two dates use
fewer periods.

Tested on six tiles in 2020 by comparing Suomi NPP with NOAA-20, and by hiding real observations:

| Typical error (RMSE, LAI) | `*_lai.tif` | `*_smooth.tif` |
|---|---|---|
| Against NOAA-20, where observed | 0.86 | 0.67 |
| Against NOAA-20, where filled | 0.85 | 0.85 |
| Against hidden observations | 0.84 | 0.84 |

Use it for seasonal curves and averages. Use `*_lai.tif` for sudden events: smoothing blurs harvests
and storm damage. Window lengths compared in 2021 (the share of a sudden drop that is kept leaves out
the Amazon tile):

| Periods averaged | Error against NOAA-20 | Sudden drop kept |
|---|---|---|
| 1 (not smoothed) | 0.87 | 100% |
| 3, all used | 0.71 | 79% |
| 5, all used | 0.69 | 52% |
| **5, without highest and lowest** | **0.68** | **57%** |
| 7, without highest and lowest | 0.68 | 36% |
| 9, without highest and lowest | 0.68 | 22% |

Removing outliers before filling the gaps did not improve the filled values.

`smooth_test.py` compares Savitzky-Golay gap filling with the pipeline's fill, which matched or beat it
(to within 0.001 LAI) on every tile.

### Coarser maps

`aggregate.py` averages the smoothed maps to a coarser grid, for example 0.04°:

```bash
python aggregate.py --run /scratch/lai_conus_joined --res 0.04 --workers 32
```

For each date, `RUN/composites_0.04deg` gets:

- `*_smooth.tif`: area-weighted mean of the pixels that have LAI
- `*_smooth_pctvalid.tif`: percentage of the cell's area that had LAI. The rest is water, city or bare
  ground, or lies outside the maps

The mean describes the vegetated part of a cell. For a mean over the whole cell, counting the rest as
zero, multiply by `pctvalid / 100`. Cells with LAI on less than half their area are left empty;
`--min-valid 0` keeps them all. `--res` also takes fractions such as `1/12`, `--start` and `--end`
limit the dates, and `--layer lai` uses the unsmoothed maps. Cell edges are multiples of the
resolution from 180° W, 90° N. Rerunning skips finished dates.

On tile h11v05 the 0.04° values had a typical error of 0.03 LAI against averaging the original 500 m
pixels directly. Planning a run with `--res 0.04` gave 0.16, because GDAL averages over a box drawn
around each slanted cell, so aggregate the 0.005° maps instead.

### Time series of one pixel

```bash
python plot_pixel.py --run /scratch/lai_conus_joined --lat 35.05 --lon -80.50 \
    --start 2000-02-18 --end 2026-12-19
```

This saves a plot and a CSV of the same values in the current folder; `--out` chooses another
name. It works on any run with merged maps. Dots show observations, coloured by satellite, and
open circles show filled values with their expected error. A dark line shows the smoothed values, if
the run has them.

### Past dates: two-sided filling

By default only earlier data is used, as in near real time. For past dates, add `--two-sided` to
`plan` (`PLAN_EXTRA="--two-sided"` with Slurm) to use observations after each gap as well:

    fill = normal + a * anomaly before + b * anomaly after

`a` and `b` are fitted by biome, season, latitude band and the distance to the data on each side.
Up to 10 periods after the last date are downloaded too. Use a new `RUN` folder when switching.

`validate_fill.py` hides good pixels under another year's real gaps and fills them again. Each
year's normal leaves that year out, and weights are tested only on years they weren't fitted to:

```bash
python validate_fill.py --run RUN --index 0    # after the process step
```

Terra + Aqua, tile h11v05, 2000-2025, 14.5 million hidden values from 120,000 pixels:

| Method | RMSE | Mean abs. error | Bias |
|---|---|---|---|
| Last value | 1.063 | 0.578 | -0.057 |
| Linear interpolation | 0.900 | 0.486 | -0.009 |
| Climatology | 0.779 | 0.415 | +0.037 |
| Past only | 0.765 | 0.405 | +0.040 |
| Two-sided | 0.754 | 0.399 | +0.036 |

Two-sided had the lowest RMSE in all 26 years, but the gain over past-only is small. This is one
tile. Climatology, past-only and two-sided all use other years on both sides of the test year, so
near-real-time errors will be somewhat larger.

### How it differs from the prototype

- The fading is fitted by biome, season and 10-degree latitude band across all tiles, and
  blended between bands so tile edges don't show.
- Periods more than 4 periods (`--max-interp`) from any with enough history are left empty, so
  Arctic winter is not invented.
- Several satellites of the same family can be combined: their
  main-algorithm values are averaged.
- For a fair near-real-time test, the dates must be later than the climatology years.

## One record from MODIS and VIIRS

Suomi NPP data ended on 2 November 2026, so the joined record uses NOAA-20 as its reference:

| Years | Satellite | Adjusted |
|---|---|---|
| 2000-2011 | Terra + Aqua (Terra only until July 2002) | to Suomi NPP, then to NOAA-20 |
| 2012-2017 | Suomi NPP | to NOAA-20 |
| 2018 on | NOAA-20 | no |

First finish a separate run for each: MODIS (`--sensors terra aqua`, 2000-2022), Suomi NPP
(2012-2022 or later) and NOAA-20, all covering the same tiles. The MODIS run needs `--keep-raw`,
because each satellite is adjusted before they are averaged. One date to fill is enough for the
MODIS and Suomi NPP runs. Then, with nothing to download:

```bash
python run_local.py --run /scratch/lai_conus_joined --cores 32 \
    --join /scratch/lai_conus_modis /scratch/lai_conus_snpp /scratch/lai_conus_noaa20 \
    --date-range 2000-02-18 2026-12-19 --two-sided
```

The area comes from the NOAA-20 run unless you give `--bbox` or `--tiles`. `submit.sh` does not
support joined runs. Outputs are named `joined_lai_filled_*`, with one more layer, `*_source.tif`:
0 filled, 1 Terra, 2 Aqua, 3 both, 4 Suomi NPP, 5 NOAA-20 (the commonest, at coarse resolution).
`RUN/adjust_report.md` lists the differences left between satellites for every tile.

- **Adjustment.** Quantile matching by biome and season, fitted per tile on matched pixels: MODIS to
  Suomi NPP on 2012-2022, Suomi NPP to NOAA-20 on 2018-2021. It is blended between tile centres, so
  tile edges don't show.
- **Rounding.** LAI is stored in steps of 0.1. Adjusted values are rounded up or down at random
  (repeatably), so small adjustments survive on average; single pixels can be off by up to 0.1.
- **Trends.** Be careful: NOAA-20 slowly rises against Suomi NPP, and MODIS before 2012 can't be
  checked against VIIRS.

Tested on tile h11v05, 2000-2025. The steps come from comparing gap-filled data with a second
version in which each satellite takes over two years later, for every date in two years on 6% of
the tile:

| Join | Overall step | Worst biome-season | Over 0.1 LAI |
|---|---|---|---|
| MODIS to Suomi NPP, 2012 | +0.04 | +0.16 (broadleaf forest, June-August) | 3 of 24 |
| Suomi NPP to NOAA-20, 2018 | -0.02 | -0.09 | 0 of 24 |

## Harmonization tests

These scripts chose the method above, using Suomi NPP as the reference.

```bash
python compare_sensors.py extract --out DIR --source terra=RAW1 --source aqua=RAW1 \
    --source snpp=RAW2 --source noaa20=RAW3
python compare_sensors.py report --out DIR --biome RUN/tiles/h11v05/biome.npy
python harmonize_test.py --data DIR --biome RUN/tiles/h11v05/biome.npy
```

`RAW` folders are a run's `raw/hXXvYY`; the biome file comes from a MODIS run. Results are in
`DIR/comparison.md` and `DIR/harmonize_test.md`. `join_test.py`, with the same options as
`harmonize_test.py`, measures the step where MODIS would hand over to Suomi NPP.

**When MODIS drifts.** Suomi NPP minus MODIS in June-August, all vegetation, as the change from its
2012-2022 mean. No year up to 2022 differs from that mean by more than 0.12:

| Tile | Terra 2023 | 2024 | 2025 | Aqua 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| h11v05 Southeast | +0.08 | +0.14 | +0.28 | +0.07 | +0.17 | +0.43 |
| h12v04 Northeast | +0.01 | +0.12 | +0.43 | +0.03 | +0.16 | +0.42 |
| h11v04 Midwest | -0.06 | +0.01 | +0.13 | +0.00 | +0.06 | +0.18 |
| h09v05 Southwest | +0.00 | +0.01 | +0.05 | +0.00 | +0.01 | +0.07 |
| h12v03 eastern Canada | -0.01 | +0.02 | +0.13 | +0.02 | +0.01 | +0.16 |
| h11v08 northern Amazon | +0.08 | +0.13 | +0.30 | +0.08 | +0.28 | +0.34 |

**Which adjustment works.** Each method is fitted by biome and season and scored on years left out
of the fit. The first columns count biome-season groups whose bias is still over 0.1 LAI:

| Method | MODIS, 5 northern tiles | MODIS, Amazon | NOAA-20, 5 northern tiles | MODIS high-end gap |
|---|---|---|---|---|
| None | 88 of 409 | 13 of 79 | 36 of 210 | 0.44 |
| Mean offset | 1 of 409 | 3 of 79 | 8 of 210 | 0.36 |
| Range matching | 1 of 409 | 3 of 79 | 10 of 210 | 0.22 |
| Per-pixel offset | 1 of 409 | 3 of 79 | 8 of 210 | 0.35 |

High-end gap: worst 90th-percentile difference, averaged over the tests on the northern tiles.
All methods remove most of the average bias; range matching also fits high LAI best. None removes a
trend between satellites. In evergreen broadleaf forest in the Amazon tile, Suomi NPP and Terra
drift apart by about 0.3 LAI per decade in June-August. NOAA-20 rises against Suomi NPP on every
tile, and this can't show which of the two is changing.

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
