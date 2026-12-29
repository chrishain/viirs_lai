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
