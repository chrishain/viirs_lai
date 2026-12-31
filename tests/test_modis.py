"""Offline tests for Terra and Aqua support, using tiny made-up HDF4 files."""
import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyhdf.SD import SD, SDC

sys.path.insert(0, str(Path(__file__).parents[1]))
import pipeline as pl
import viirs_lai as vl

N, TILE, DATE = 40, (11, 5), dt.date(2025, 7, 4)
QC = dict(scf=[0, 1], cloud=[0, 3], aerosol=[0, 1, 2, 3], shadow=True, cirrus=False,
          snow=False, dead_detector=False, internal_cloud=True)


def write_hdf4(path, **layers):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = SD(str(path), SDC.WRITE | SDC.CREATE | SDC.TRUNC)
    for name, data in layers.items():
        x = f.create(name, SDC.UINT8, data.shape)
        x[:] = data.astype("uint8")
        if name == "Lai_500m":
            x.attr("scale_factor").set(SDC.FLOAT64, 0.1)
        x.endaccess()
    f.end()
    return path


def write_lai(path, lai, qc=0, extra=0):
    full = lambda v: np.broadcast_to(np.uint8(v), lai.shape).copy()
    return write_hdf4(path, Lai_500m=lai, FparLai_QC=full(qc), FparExtra_QC=full(extra))


@pytest.mark.parametrize("qc,extra,opts,expected", [
    (0, 0, {}, True),
    (0b10, 0, {}, True),                                # Aqua sensor bit is not a problem flag
    (0b001_00_000, 0, {}, True),                        # saturated
    (0b010_00_001, 0, {}, False),                       # backup algorithm
    (0b010_00_001, 0, {"scf": [0, 1, 2]}, True),
    (0b000_01_000, 0, {}, False),                       # cloudy
    (0b000_10_000, 0, {}, False),                       # mixed
    (0b000_11_000, 0, {}, True),                        # assumed clear
    (0b000_01_000, 0, {"cloud": [1]}, True),
    (0b100, 0, {}, False),                              # dead detector
    (0b100, 0, {"dead_detector": True}, True),
    (0, 0b11, {}, True),                                # land/sea codes are ignored
    (0, 1 << 2, {}, False), (0, 1 << 2, {"snow": True}, True),
    (0, 1 << 3, {}, True), (0, 1 << 3, {"aerosol": [0]}, False),
    (0, 1 << 4, {}, False), (0, 1 << 4, {"cirrus": True}, True),
    (0, 1 << 5, {}, True), (0, 1 << 5, {"internal_cloud": False}, False),
    (0, 1 << 6, {}, True), (0, 1 << 6, {"shadow": False}, False),
    (0, 1 << 7, {}, True),                              # biome interval flag is ignored
    (255, 0, {"scf": range(8), "cloud": range(4), "dead_detector": True}, False),
    (0, 255, {"cloud": range(4), "cirrus": True, "snow": True}, False),
])
def test_modis_qc_bits(qc, extra, opts, expected):
    a, b = vl.repack_modis_qc(np.array([qc], "uint8"), np.array([extra], "uint8"))
    assert bool(vl.qc_mask(a, b, **{**QC, **opts})[0]) is expected


def test_read_and_reject_damaged_file(tmp_path):
    lai = np.arange(N * N).reshape(N, N) % 100
    path = write_lai(tmp_path / "MOD15A2H.A2025185.h11v05.061.2030001000000.hdf", lai, 0b001_00_000)
    t = vl.read_tile(path)
    assert np.array_equal(t["lai"], lai) and t["scale"] == 0.1 and (t["qc"] == 1).all()
    assert vl.is_readable(path)
    path.write_bytes(path.read_bytes()[:300])
    assert not vl.is_readable(path)


def args(*text):
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="+")
    vl.add_qc_args(p)
    return p.parse_args(text)


def test_defaults_by_family():
    viirs, modis = (vl.qc_from_args(args("--sensors", s)) for s in ("noaa20", "aqua"))
    assert viirs["cloud"] == [0, 1] and modis["cloud"] == [0, 3]
    # an extra key would invalidate finished VIIRS runs
    assert set(viirs) == {"scf", "cloud", "aerosol", "shadow", "cirrus", "snow", "dead_detector"}
    with pytest.raises(SystemExit, match="not both"):
        vl.qc_from_args(args("--sensors", "aqua", "noaa20"))
    with pytest.raises(SystemExit, match="MODIS only"):
        vl.qc_from_args(args("--sensors", "noaa20", "--drop-internal-cloud"))


def test_names_and_versions():
    i = vl.parse_name("MYD15A2H.A2024185.h11v05.061.2024195055713.hdf")
    assert (i["product"], i["day"], i["h"], i["v"]) == ("MYD15A2H", "2024185", 11, 5)
    assert vl.version_of("MOD15A2H") == "061" and vl.version_of("VJ115A2H") == "002"


class Granule:
    def __init__(self, name):
        self.name = name

    def data_links(self, access):
        return [f"https://x/{self.name}.cmr.xml", f"https://x/{self.name}"]


def test_land_cover_never_postdates_climatology(monkeypatch, tmp_path):
    import earthaccess
    names = [f"MCD12Q1.A{y}001.h11v05.061.2030001000000.hdf" for y in (2021, 2022, 2023)]
    monkeypatch.setattr(earthaccess, "search_data", lambda **_: [Granule(n) for n in names])
    assert pl.find_land_cover(make_config(tmp_path), TILE)[0] == names[1]


def make_config(folder):
    pl.save_json(folder / "config.json", dict(
        bbox=[-86, 31, -76, 39], res=0.05, resampling="nearest", sensors=["aqua", "terra"],
        clim_years=[2018, 2022], dates=[str(DATE)], qc=QC, max_interp=4, tiles=[TILE]))
    return pl.Run(folder)


def test_modis_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "SIZE", N)
    monkeypatch.setattr(pl, "ROWS", N // 2)
    run = make_config(tmp_path / "run")
    rng, files, raw = np.random.default_rng(0), {}, run.raw(TILE)
    for y in (*range(2018, 2023), 2024, 2025):
        for p in range(pl.PERIODS):
            day = f"{y}{1 + 8 * p:03d}"
            if day > f"{DATE:%Y%j}":
                break
            for product in ("MOD15A2H", "MYD15A2H"):
                if day == "2020049" and product == "MOD15A2H":
                    continue  # one satellite missing for a period must not matter
                lai = np.rint(30 - 20 * np.cos(2 * np.pi * p / 46) + rng.normal(0, 3, (N, N)))
                lai = lai.clip(0, 70)
                lai[rng.random((N, N)) < 0.6] = 255
                name = f"{product}.A{day}.h11v05.061.2030001000000.hdf"
                write_lai(raw / name, lai)
                files.setdefault(day, []).append(name)

    cover = "MCD12Q1.A2022001.h11v05.061.2030001000000.hdf"
    classes = np.full((N, N), 6)
    classes[:5], classes[5] = 0, 255
    write_hdf4(raw / cover, LC_Type3=classes)
    monkeypatch.setattr(pl, "find_land_cover", lambda *_: (cover, None))
    monkeypatch.setattr(pl, "find_files", lambda *_: (files, {n: None for x in files.values() for n in x}))
    base = ["--run", str(run.dir), "--workers", "1"]
    pl.main(["download", *base, "--index", "0"])
    pl.main(["process", *base, "--index", "0", "--delete-raw"])
    assert not raw.exists() and pl.processed(run, TILE)
    pl.main(["download", *base, "--index", "0"])  # nothing left to fetch, so no login needed
    pl.main(["fit", *base])
    pl.main(["fill", *base, "--index", "0"])
    pl.main(["merge", *base, "--index", "0"])

    with np.load(run.filled(TILE, DATE)) as z:
        method = z["method"]
    assert set(np.unique(method[6:])) == {0, 1}      # vegetated: observed or filled
    assert set(np.unique(method[:6])) == {0, 255}    # water and unclassified: never filled
    assert 0.55 < (method[6:] == 0).mean() < 0.73    # two satellites leave 0.6 * 0.6 missing
    out = run.dir / "composites" / "modis_lai_filled_20250704_lai.tif"
    with rasterio.open(out) as src:
        assert src.tags()["SENSORS"] == "aqua,terra"


def test_changed_land_cover_rebuilds_climatology(tmp_path):
    run = make_config(tmp_path / "run")
    path = run.tile_dir(TILE) / "land_cover.json"
    pl.save_json(path, "a")
    first = run.clim_signature(TILE, {})
    pl.save_json(path, "b")
    assert run.clim_signature(TILE, {}) != first
