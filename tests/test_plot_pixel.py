"""One-pixel time series from small made-up maps."""
import csv
import datetime as dt

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import plot_pixel as pp

DAYS = [dt.date(2011, 12, 27), dt.date(2012, 1, 1), dt.date(2012, 1, 9), dt.date(2018, 1, 1), dt.date(2018, 1, 9)]
ROW, COL = 3, 7
LAT, LON = 40 - 0.5 * (ROW + 0.5), -90 + 0.5 * (COL + 0.5)


def write(folder, day, layer, value, nodata, kind="joined"):
    data = np.full((10, 20), 9 if nodata == 255 else 9.9, "uint8" if nodata == 255 else "float32")
    data[ROW, COL] = value  # every other pixel is wrong on purpose
    data[0, 0] = nodata
    with rasterio.open(folder / f"{kind}_lai_filled_{day:%Y%m%d}_{layer}.tif", "w", driver="GTiff",
                       width=20, height=10, count=1, dtype=data.dtype, nodata=nodata,
                       crs="EPSG:4326", transform=from_origin(-90, 40, 0.5, 0.5)) as f:
        f.write(data, 1)
        f.update_tags(SENSORS="terra,aqua")


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "run" / "composites"
    folder.mkdir(parents=True)
    for day, lai, method, sigma, source in zip(
            DAYS, (1.0, 2.0, 2.5, -9999, 3.0), (0, 0, 1, 3, 0), (-9999, -9999, 0.4, -9999, -9999), (3, 4, 0, 0, 5)):
        for layer, value, nodata in (("lai", lai, -9999), ("method", method, 255),
                                     ("sigma", sigma, -9999), ("source", source, 255),
                                     ("gap", 2 if method == 1 else 0, 255)):
            write(folder, day, layer, value, nodata)
    return tmp_path / "run"


def go(run, out, start="2011-12-30", end="2018-12-31", lat=LAT, lon=LON):
    pp.main(["--run", str(run), "--lat", str(lat), "--lon", str(lon), "--start", start, "--end", end,
             "--out", str(out)])
    with open(out.with_suffix(".csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_joined_series(run, tmp_path, capsys):
    rows = go(run, tmp_path / "plots" / "a.png")
    # 30 December falls in the period that starts on the 27th, so that period is included
    assert [r["date"] for r in rows] == [str(d) for d in DAYS]
    assert [r["lai"] for r in rows] == ["1.00", "2.00", "2.50", "", "3.00"]
    assert [r["satellite"] for r in rows] == ["Terra + Aqua", "Suomi NPP", "", "", "NOAA-20"]
    assert rows[2]["status"] == "normal + anomaly" and rows[2]["expected_error"] == "0.40"
    assert rows[2]["gap_periods"] == "2" and rows[3]["status"] == "not filled"
    assert "3 observed, 1 filled, 1 without" in capsys.readouterr().out
    assert (tmp_path / "plots" / "a.png").stat().st_size > 10_000
    assert len(go(run, tmp_path / "b.pdf", "2012-01-01", "2012-01-09")) == 2


def test_coarse_single_family_run(tmp_path):
    for day, pct in zip(DAYS[:2], (80, 20)):
        write(tmp_path, day, "lai", 1.5, -9999, "modis")
        write(tmp_path, day, "pctobs", pct, -9999, "modis")
    rows = go(tmp_path, tmp_path / "a.png")  # a folder of maps works as well as a run
    assert [r["status"] for r in rows] == ["observed", "filled"]
    assert rows[0]["satellite"] == "Terra + Aqua" and rows[1]["percent_observed"] == "20.00"


def test_clear_errors(run, tmp_path):
    out = tmp_path / "a.png"
    with pytest.raises(SystemExit, match="outside the maps.*-90 to -80"):
        go(run, out, lon=90.0)
    with pytest.raises(SystemExit, match="No LAI at"):
        go(run, out, lat=39.9, lon=-89.9)
    with pytest.raises(SystemExit, match="No LAI maps"):
        go(run, out, "2015-01-01", "2015-12-31")
    with pytest.raises(SystemExit, match="before --start"):
        go(run, out, "2015-01-01", "2014-12-31")


def test_smoothed_line_when_there_are_smoothed_maps(run, tmp_path):
    write(run / "composites", DAYS[1], "smooth", 2.2, -9999)
    rows = go(run, tmp_path / "a.png")
    assert [r["smoothed"] for r in rows] == ["", "2.20", "", "", ""]
