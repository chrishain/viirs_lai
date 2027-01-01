"""Averaging maps to a coarser grid: values, partial cells, alignment and reruns."""
import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import aggregate as ag
import viirs_lai as vl

NAME = "joined_lai_filled_20200101_smooth.tif"


def write(path, data, west, north, res=0.005):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype="float32", crs="EPSG:4326", nodata=vl.NODATA,
                       transform=from_origin(west, north, res, res)) as f:
        f.write(data.astype("float32"), 1)
        f.update_tags(SENSORS="noaa20")


def read(path):
    with rasterio.open(path) as f:
        return f.read(1), f.transform, f.tags()


def brute_force(data, west, north, res, new):
    """Every source pixel shared out between cells, one cell at a time."""
    h, w = data.shape
    left, top = west + res * np.arange(w), north - res * np.arange(h)
    c0, r0 = int(np.floor((west + 180) / new + 1e-6)), int(np.floor((90 - north) / new + 1e-6))
    c1 = int(np.ceil((west + w * res + 180) / new - 1e-6))
    r1 = int(np.ceil((90 - north + h * res) / new - 1e-6))
    mean, share = np.full((r1 - r0, c1 - c0), np.nan), np.zeros((r1 - r0, c1 - c0))
    area = np.cos(np.radians(top - res / 2))
    for i in range(r1 - r0):
        n = 90 - (r0 + i) * new
        y = np.clip(np.minimum(top, n) - np.maximum(top - res, n - new), 0, None)
        for j in range(c1 - c0):
            l = -180 + (c0 + j) * new
            x = np.clip(np.minimum(left + res, l + new) - np.maximum(left, l), 0, None)
            weight = (y * area)[:, None] * x * (data != vl.NODATA)
            share[i, j] = weight.sum() / (new * new * np.cos(np.radians(n - new / 2)))
            if weight.sum() > 1e-12:
                mean[i, j] = (weight * data).sum() / weight.sum()
    return mean, share


@pytest.mark.parametrize("new", [0.04, 0.0125, 1 / 12, 0.005])
@pytest.mark.parametrize("north", [49.5, 36.0])  # 49.5 is not a multiple of 0.04
@pytest.mark.parametrize("chunk", [512, 16])
def test_matches_brute_force(tmp_path, monkeypatch, new, north, chunk):
    monkeypatch.setattr(ag, "CHUNK", chunk)
    rng = np.random.default_rng(1)
    data = rng.uniform(0, 7, (61, 83))
    data[rng.random(data.shape) < 0.4] = vl.NODATA
    data[20:45, 10:40] = vl.NODATA
    data = data.astype("float32")
    write(tmp_path / "x.tif", data, -125, north)
    with rasterio.open(tmp_path / "x.tif") as f:
        lai, percent, (transform, width, height) = ag.aggregate(f, new, 0)
    mean, share = brute_force(data, -125, north, 0.005, new)
    assert lai.shape == mean.shape == (height, width)
    assert np.array_equal(lai == vl.NODATA, np.isnan(mean))
    ok = np.isfinite(mean)
    assert np.allclose(lai[ok], mean[ok], atol=1e-4)
    assert np.abs(percent - 100 * share).max() <= 0.51
    for edge in ((transform.c + 180) / new, (90 - transform.f) / new):  # on the global grid
        assert abs(edge - round(edge)) < 1e-6


def test_min_valid_and_what_is_written(tmp_path):
    data = np.full((8, 24), 2.0)
    data[:, 8:13] = vl.NODATA   # second cell: 3 of 8 columns left
    data[:, 16:20] = vl.NODATA  # third cell: exactly half
    source = tmp_path / "composites" / NAME
    write(source, data, -80, 36)
    before = source.read_bytes()
    ag.main(["--run", str(tmp_path), "--res", "0.04", "--workers", "1"])
    out = tmp_path / "composites_0.04deg"
    lai, transform, tags = read(out / NAME)
    assert np.allclose(lai, [[2, vl.NODATA, 2]])
    assert (read(out / NAME.replace("smooth", "smooth_pctvalid"))[0] == [[100, 38, 50]]).all()
    assert transform.almost_equals(from_origin(-80, 36, 0.04, 0.04)) and tags["SENSORS"] == "noaa20"
    assert source.read_bytes() == before and len(list(out.iterdir())) == 2


def test_rerun_only_remakes_what_changed(tmp_path, capsys):
    for day in ("20200101", "20200109"):
        write(tmp_path / "composites" / NAME.replace("20200101", day), np.ones((8, 8)), -80, 36)
    args = ["--run", str(tmp_path), "--res", "0.04", "--workers", "1"]

    def count(*more):
        ag.main(args + list(more))
        return capsys.readouterr().out.split(" to aggregate")[0].split(", ")[1]

    assert [count(), count()] == ["2", "0"]
    assert count("--min-valid", "20") == "2"
    source = tmp_path / "composites" / NAME
    later = source.stat().st_mtime + 1000
    os.utime(source, (later, later))
    assert count("--min-valid", "20") == "1"
    assert count("--min-valid", "20", "--start", "2020-01-16", "--end", "2020-01-20") == "0"


def test_clear_errors(tmp_path, capsys):
    args = ["--run", str(tmp_path), "--workers", "1", "--res"]
    with pytest.raises(SystemExit, match="smooth-only"):
        ag.main(args + ["0.04"])
    write(tmp_path / "composites" / NAME, np.ones((8, 8)), -80, 36)
    with pytest.raises(SystemExit, match="finer"):
        ag.main(args + ["0.001"])
    (tmp_path / "composites" / NAME.replace("0101", "0109")).write_bytes(b"cut short")
    with pytest.raises(SystemExit, match="1 maps failed"):
        ag.main(args + ["0.04"])
    assert (tmp_path / "composites_0.04deg" / NAME).exists()  # the good one is still made
