"""Offline tests: synthetic tiles only, no login or network needed."""
import datetime as dt
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import rasterio
from rasterio.warp import Resampling, transform as warp_points
from rio_cogeo.cogeo import cog_validate

sys.path.insert(0, str(Path(__file__).parents[1]))
import viirs_lai as vl

SIZE = 240  # small synthetic tiles; real ones are 2400


def write_tile(folder, h, v, lai, qc=0, extra=0):
    path = folder / f"VNP15A2H.A2024185.h{h:02d}v{v:02d}.002.2024205161910.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("HDFEOS/GRIDS/X/Data Fields")
        for name, val in (("Lai", lai), ("FparLai_QC", qc), ("FparExtra_QC", extra)):
            g[name] = np.broadcast_to(np.asarray(val, "uint8"), (SIZE, SIZE))
        g["Lai"].attrs["scale_factor"] = [0.1]
    return path


@pytest.mark.parametrize("day,start,end", [
    ("2024-07-03", "2024-07-03", "2024-07-10"),
    ("2024-07-10", "2024-07-03", "2024-07-10"),
    ("2024-07-11", "2024-07-11", "2024-07-18"),
    ("2023-12-31", "2023-12-27", "2023-12-31"),
    ("2024-12-31", "2024-12-26", "2024-12-31"),
    ("2024-01-01", "2024-01-01", "2024-01-08"),
])
def test_period(day, start, end):
    d = dt.date.fromisoformat
    assert vl.period_for(d(day)) == (d(start), d(end))


def test_grid():
    t, w, h = vl.make_grid((-92, 24, -75, 37), 0.005)
    assert (w, h) == (3400, 2600)
    assert (t.c, t.f, t.a, t.e) == (-92, 37, 0.005, -0.005)


@pytest.mark.parametrize("bbox", [(-75, 24, -92, 37), (-92, 37, -75, 24), (170, 0, 190, 5)])
def test_bad_bbox(bbox):
    with pytest.raises(ValueError):
        vl.make_grid(bbox, 0.005)


@pytest.mark.parametrize("qc,extra,opts,expected", [
    (0, 0, {}, True),
    (1, 0, {}, True),
    (2, 0, {}, False),
    (2, 0, {"scf": (0, 1, 2)}, True),
    (0b01100000, 0, {}, True),                      # biome bits must not affect the result
    (0b1000, 0, {}, False),
    (0b1000, 0, {"dead_detector": True}, True),
    (0, 1, {}, True),
    (0, 2, {}, False),
    (0, 3, {"cloud": (3,)}, True),
    (0, 1 << 2, {}, True),
    (0, 1 << 2, {"shadow": False}, False),
    (0, 1 << 3, {}, False),
    (0, 1 << 3, {"cirrus": True}, True),
    (0, 3 << 4, {}, True),
    (0, 3 << 4, {"aerosol": (0, 1, 2)}, False),
    (0, 1 << 6, {}, False),
    (0, 1 << 6, {"snow": True}, True),
    (255, 0, {"scf": range(8), "dead_detector": True}, False),
])
def test_qc(qc, extra, opts, expected):
    got = vl.qc_mask(np.array([qc], "uint8"), np.array([extra], "uint8"), **opts)
    assert bool(got[0]) is expected


def test_newest_per_tile():
    a = "VNP15A2H.A2024185.h11v05.002.2024205161910.h5"
    b = "VNP15A2H.A2024185.h11v05.002.2025001000000.h5"
    c = "VNP15A2H.A2024185.h10v05.002.2024205161917.h5"
    assert vl.newest_per_tile([b, a, c]) == [c, b]


def test_fill_and_scale(tmp_path):
    lai = np.full((SIZE, SIZE), 40)
    lai[:, SIZE // 2:] = 254
    grid = vl.make_grid((-86, 31, -78, 39), 0.05)
    out, scf = vl.sensor_mosaic([write_tile(tmp_path, 11, 5, lai)], grid, {}, Resampling.nearest)
    good = out != vl.NODATA
    assert good.any() and (~good).any()
    assert np.allclose(out[good], 4.0)
    assert np.array_equal(good, scf != vl.QC_NODATA)


@pytest.mark.parametrize("method", [Resampling.nearest, Resampling.average])
def test_no_gap_between_tiles(tmp_path, method):
    paths = [write_tile(tmp_path, h, v, 30) for h in (10, 11) for v in (5, 6)]
    grid = vl.make_grid((-88, 27, -82, 33), 0.02)
    out, _ = vl.sensor_mosaic(paths, grid, {}, method)
    assert np.allclose(out, 3.0)


def test_geolocation(tmp_path):
    """Each output pixel must hold the source pixel under its centre."""
    rows, cols = np.mgrid[:SIZE, :SIZE]
    lai = (rows * 7 + cols * 3) % 101
    grid = vl.make_grid((-86, 31, -80, 39), 0.05)
    out, _ = vl.sensor_mosaic([write_tile(tmp_path, 11, 5, lai)], grid, {}, Resampling.nearest)
    r, c = np.nonzero(out != vl.NODATA)
    lon, lat = grid[0] * (c + 0.5, r + 0.5)
    x, y = warp_points("EPSG:4326", vl.SINU, lon, lat)
    sc, sr = ~vl.tile_transform(11, 5, SIZE) * (np.array(x), np.array(y))
    # ignore centres that sit on a pixel edge, where either neighbour is right
    clear = (np.abs(sc % 1 - .5) < .4) & (np.abs(sr % 1 - .5) < .4)
    inside = clear & (sc >= 0) & (sc < SIZE) & (sr >= 0) & (sr < SIZE)
    expected = lai[sr[inside].astype(int), sc[inside].astype(int)] * 0.1
    assert inside.sum() > 1000
    assert np.allclose(out[r[inside], c[inside]], expected, atol=1e-4)


def test_combine():
    n, q = vl.NODATA, vl.QC_NODATA
    # both best; best + saturated (averaged); one sensor; saturated + backup; two backups; none
    a = (np.array([[1, 2, n, 6, 3, n]], "float32"), np.array([[0, 0, q, 1, 3, q]], "uint8"))
    b = (np.array([[3, 6, 5, 2, 1, n]], "float32"), np.array([[0, 1, 1, 2, 2, q]], "uint8"))
    for layers in ([a, b], [b, a]):
        lai, count, scf = vl.combine(layers)
        assert lai.tolist() == [[2, 4, 5, 6, 1, n]]
        assert count.tolist() == [[2, 2, 1, 1, 1, 0]]
        assert scf.tolist() == [[0, 1, 1, 1, 2, q]]


def test_cog(tmp_path):
    data = np.random.default_rng(0).random((1200, 1300)).astype("float32")
    grid = vl.make_grid((-92, 31, -85.5, 37), 0.005)
    path = tmp_path / "x.tif"
    with vl.open_work_file(tmp_path / "w.tif", grid, "float32", vl.NODATA, {"A": "b"}, "d") as f:
        f.write(data[:512], 1, window=vl.Window(0, 0, 1300, 512))
    vl.to_cog(tmp_path / "w.tif", path, "float32")
    valid, errors, _ = cog_validate(path)
    assert valid, errors
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == 4326 and src.overviews(1)
        assert src.tags()["A"] == "b" and src.descriptions == ("d",)
        got = src.read(1)
        assert np.array_equal(got[:512], data[:512])
        assert (got[512:] == vl.NODATA).all()  # never-written blocks


@pytest.mark.parametrize("method", [Resampling.nearest, Resampling.average])
def test_blocks_match_whole(tmp_path, monkeypatch, method):
    """Splitting the grid must not change the result."""
    rng = np.random.default_rng(1)
    paths = [write_tile(tmp_path, h, v, rng.integers(0, 130, (SIZE, SIZE)))
             for h in (10, 11) for v in (5, 6)]
    grid = vl.make_grid((-89, 26, -80, 34), 0.03 if method == Resampling.nearest else 0.11)
    whole = vl.sensor_mosaic(paths, grid, {}, method)
    monkeypatch.setattr(vl, "BLOCK", 37)
    for w, sub in vl.blocks(grid):
        part = vl.sensor_mosaic(paths, sub, {}, method)
        for a, b in zip(whole, part):
            a = a[w.row_off:w.row_off + w.height, w.col_off:w.col_off + w.width]
            # averages may differ by float32 rounding; nearest must be exact
            assert np.allclose(a, b, rtol=0, atol=1e-5 if method == Resampling.average else 0)


def test_tile_needed():
    grid = vl.make_grid((-180, 0, 0, 90), 0.5)
    assert vl.tile_needed(17, 8, grid) and vl.tile_needed(0, 8, grid)
    assert not vl.tile_needed(18, 8, grid)   # only touches 0 longitude
    assert not vl.tile_needed(17, 9, grid)   # only touches the equator
    assert not vl.tile_needed(35, 8, grid)


def test_labels_list_only_sensors_used(tmp_path, monkeypatch):
    tile = write_tile(tmp_path, 11, 5, 30)
    monkeypatch.setattr(vl, "search", lambda product, *_: {tile.name: None} if product == "VNP15A2H" else {})
    monkeypatch.setattr(vl, "fetch", lambda granules, cache: [tile])
    out = tmp_path / "out"
    vl.main(f"--bbox -84 32 -82 34 --date 2024-07-04 --res 0.05 --sensors noaa21 snpp --out {out.as_posix()}".split())
    assert sorted(p.name for p in out.iterdir()) == [
        f"viirs_lai_20240703_snpp_{k}.tif" for k in ("count", "lai", "scfqc")]
    with rasterio.open(out / "viirs_lai_20240703_snpp_lai.tif") as src:
        assert src.tags()["SENSORS"] == "snpp"


def test_cli_rejects_bad_qc():
    with pytest.raises(SystemExit):
        vl.build_parser().parse_args("--bbox -92 24 -75 37 --date 2024-07-04 --cloud 7".split())
