"""Offline end-to-end test of the tile pipeline on tiny made-up tiles."""
import datetime as dt
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import rasterio
from rio_cogeo.cogeo import cog_validate

sys.path.insert(0, str(Path(__file__).parents[1]))
import gapfill as gf
import pipeline as pl
import viirs_lai as vl

N = 40
DATE = dt.date(2025, 7, 4)
TILES = [(10, 5), (11, 5)]
QC = dict(scf=[0, 1], cloud=[0, 1], aerosol=[0, 1, 2, 3], shadow=True, cirrus=False,
          snow=False, dead_detector=False)


def write_file(path, lai, biome=6, scf=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["Lai"] = lai.astype("uint8")
        f["FparLai_QC"] = np.broadcast_to(np.uint8(biome << 4 | scf), lai.shape)
        f["FparExtra_QC"] = np.zeros(lai.shape, "uint8")
        f["Lai"].attrs["scale_factor"] = [0.1]


@pytest.fixture
def make_run(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "SIZE", N)
    monkeypatch.setattr(pl, "ROWS", N // 2)

    def make(res=0.05, resampling="nearest", tiles=TILES):
        folder = tmp_path / "run"
        pl.save_json(folder / "config.json", dict(
            bbox=[-92, 31, -76, 39], res=res, resampling=resampling, sensors=["noaa20"],
            clim_years=[2018, 2022], dates=[str(DATE)], qc=QC, max_interp=4, tiles=tiles))
        run = pl.Run(folder)
        # 2023 is left out: a missing year must not break anything
        rng = np.random.default_rng(0)
        for h, v in tiles:
            files = {}
            for y in (*range(2018, 2023), 2024, 2025):
                for p in range(pl.PERIODS):
                    day = f"{y}{1 + 8 * p:03d}"
                    if day > f"{DATE:%Y%j}":
                        break
                    name = f"VJ115A2H.A{day}.h{h:02d}v{v:02d}.002.2030001000000.h5"
                    normal = 30 - 20 * np.cos(2 * np.pi * p / 46)
                    lai = np.rint(normal + rng.normal(0, 3, (N, N))).clip(0, 70)
                    lai[rng.random((N, N)) < 0.4] = 255
                    write_file(run.raw((h, v)) / name, lai)
                    files[day] = [name]
            pl.save_json(run.tile_dir((h, v)) / "files.json", files)
        return run
    return make


def steps(run, *names):
    for name in names:
        count = 1 if name in ("fit", "merge") else len(run.tiles)
        for i in range(count):
            index = [] if name == "fit" else ["--index", str(i)]
            pl.main([name, "--run", str(run.dir), "--workers", "1", *index])


def layer(run, name):
    path = run.dir / "composites" / f"viirs_lai_filled_20250704_{name}.tif"
    assert cog_validate(path)[0]
    with rasterio.open(path) as src:
        return src.read(1)


def test_whole_pipeline(make_run, capsys):
    run = make_run()
    steps(run, "process", "fit", "fill", "merge")
    truth = {t: vl.read_tile(run.raw(t) / run.files(t)[f"{DATE:%Y%j}"][0])["lai"] for t in TILES}
    for t in TILES:
        with np.load(run.filled(t, DATE)) as z:
            seen = truth[t] <= 100
            assert np.array_equal(z["lai"][seen], truth[t][seen].astype(int) * 10)  # observations untouched
            assert (z["method"][seen] == 0).all() and (z["method"][~seen] == 1).all()
            normal = 30 - 20 * np.cos(2 * np.pi * 23 / 46)
            assert abs(z["lai"][~seen].mean() / 10 - normal) < 1.5
            assert (z["gap"][~seen] > 0).all() and (z["sigma"][~seen] > 0).all()
    lai, method, sigma = (layer(run, k) for k in ("lai", "method", "sigma"))
    assert set(np.unique(method)) == {0, 1, 255}
    assert np.array_equal(lai == vl.NODATA, method == 255)
    assert np.array_equal(sigma != vl.NODATA, method == 1)
    # no gap where the two tiles meet
    r = method.shape[0] // 2
    cols = np.nonzero(method[r] != 255)[0]
    assert (np.diff(cols) == 1).all()
    capsys.readouterr()
    pl.main(["status", "--run", str(run.dir)])
    assert "unfinished" not in capsys.readouterr().out


def test_rerun_skips_finished_work_and_survives_deleted_raw(make_run, monkeypatch):
    run = make_run(tiles=TILES[:1])
    pl.main(["process", "--run", str(run.dir), "--index", "0", "--workers", "1", "--delete-raw"])
    assert not run.raw(TILES[0]).exists() and pl.processed(run, TILES[0])

    def fail(*_):
        raise AssertionError("work was repeated")
    monkeypatch.setattr(pl, "_stack_day", fail)
    monkeypatch.setattr(pl, "_climate_strip", fail)
    steps(run, "process")


def test_invalid_sums_from_early_version_are_redone(make_run):
    run = make_run(tiles=TILES[:1])
    steps(run, "process")
    path = run.tile_dir(TILES[0]) / "sums.npy"
    good = np.load(path)
    bad = good.copy()
    bad[1, 0, 6, 2, 46] = np.nan
    np.save(path, bad)
    assert not pl.processed(run, TILES[0])
    steps(run, "process")
    assert pl.processed(run, TILES[0]) and np.array_equal(np.load(path), good)


def test_new_data_only_stacks_the_new_period(make_run):
    run = make_run(tiles=TILES[:1])
    steps(run, "process")
    files = run.files(TILES[0])
    name = "VJ115A2H.A2025193.h10v05.002.2030001000000.h5"
    write_file(run.raw(TILES[0]) / name, np.full((N, N), 42))
    pl.save_json(run.tile_dir(TILES[0]) / "files.json", {**files, "2025193": [name]})
    assert not pl.processed(run, TILES[0])
    assert list(run.to_stack(TILES[0], run.files(TILES[0]))) == ["2025193"]
    steps(run, "process")
    lai = np.load(run.tile_dir(TILES[0]) / "lai_2025.npy")
    assert (lai[24] == 42).all() and (lai[23] != gf.MISSING).any()


def test_coarse_output_reports_percent_observed(make_run):
    run = make_run(res=1.0, resampling="auto")
    steps(run, "process", "fit", "fill", "merge")
    pct = layer(run, "pctobs")
    good = pct[pct != vl.NODATA]
    assert good.min() >= 0 and good.max() <= 100 and abs(good.mean() - 60) < 10


def test_unfinished_tiles_stop_fit_and_merge(make_run):
    run = make_run()
    pl.main(["process", "--run", str(run.dir), "--index", "0", "--workers", "1"])
    with pytest.raises(SystemExit, match="not processed yet: 1"):
        pl.main(["fit", "--run", str(run.dir)])
    pl.main(["fit", "--run", str(run.dir), "--allow-missing"])
    with pytest.raises(SystemExit, match="not filled yet: 0-1"):
        pl.main(["merge", "--run", str(run.dir), "--index", "0"])


def test_sensors_average_main_algorithm_before_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "SIZE", 2)
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    write_file(a, np.array([[20, 255], [40, 255]]))
    write_file(b, np.array([[30, 50], [255, 255]]))
    assert pl._stack_day(("d", [a, b], QC))[1].tolist() == [[25, 50], [40, 255]]
    write_file(b, np.array([[30, 50], [255, 255]]), scf=1)  # saturated: counts equally
    for order in ([a, b], [b, a]):
        assert pl._stack_day(("d", order, QC))[1].tolist() == [[25, 50], [40, 255]]
    write_file(b, np.array([[30, 50], [255, 255]]), scf=2)  # backup: used only alone
    for order in ([a, b], [b, a]):
        assert pl._stack_day(("d", order, dict(QC, scf=[0, 1, 2])))[1].tolist() == [[20, 50], [40, 255]]


def test_only_multi_sensor_runs_are_restacked(make_run):
    run = make_run(tiles=TILES[:1])
    run.cfg["sensors"] = ["noaa20"]
    assert "averaged" not in run.stack_key
    run.cfg["sensors"] = ["snpp", "noaa20"]
    assert "averaged" in run.stack_key


def test_polar_winter_is_not_filled():
    dn = np.full((7, 46, 3), gf.MISSING, "uint8")
    dn[:, 19:33] = 15  # data from June to mid September only
    clim = gf.climatology(dn, min_periods=6, max_interp=4)
    assert np.isfinite(clim[14:38]).all()
    assert np.isnan(clim[:14]).all() and np.isnan(clim[38:]).all()


def test_fit_ignores_periods_without_climatology():
    rng = np.random.default_rng(3)
    lai = rng.integers(10, 50, (7, 46, 200)).astype("uint8")
    lai[rng.random(lai.shape) < 0.5] = gf.MISSING
    clim = np.full((46, 200), 3.0, "float32")
    clim[30:] = np.nan
    sums = gf.fit_sums(lai, np.full(200, 6), clim, list(range(2018, 2025)), (2023, 2024), (2019,))
    assert np.isfinite(sums).all() and sums[0].sum() > 0


def test_latitude_blend_has_no_step():
    par = dict(alpha=np.zeros((18, 9, 4)), rho=np.ones((18, 9, 4)), sigma=np.ones((18, 9, 4, 47)))
    par["alpha"][5] = 1.0  # neighbouring bands differ as much as they can
    pos = np.linspace(3.5, 6.5, 301)
    ones = np.ones(301)
    f, s = pl.predict(2 * ones, ones, ones.astype(int), ones.astype(int), 0, par, pos)
    assert np.isclose(f[150], 3) and np.isclose(f[50], 2) and np.allclose(s, 1)
    assert np.abs(np.diff(f)).max() < 0.011


def test_compact():
    assert pl.compact([5, 0, 1, 2, 9, 8]) == "0-2,5,8-9"


def test_plan_uses_only_listed_tiles(tmp_path, monkeypatch):
    monkeypatch.setattr(vl, "search", lambda *a: [
        f"VNP15A2H.A2024185.h{h:02d}v05.002.2024200000000.h5" for h in (10, 11, 12)])
    names = tmp_path / "tiles.txt"
    args = ["plan", "--run", str(tmp_path / "run"), "--bbox", "-100", "30", "-75", "40",
            "--sensors", "snpp", "--clim-years", "2018", "2024", "--dates", "2025-07-04"]
    pl.main(args)
    assert pl.Run(tmp_path / "run").tiles == [(10, 5), (11, 5), (12, 5)]
    names.write_text("# US only\nh12v05\n\nh10v05  # note\n")
    pl.main(args + ["--tiles", str(names)])
    assert pl.Run(tmp_path / "run").tiles == [(10, 5), (12, 5)]
    for text in ("h20v05", "h1v5", "# nothing"):
        names.write_text(text)
        with pytest.raises(SystemExit):
            pl.main(args + ["--tiles", str(names)])


def test_conus_list_has_14_tiles():
    tiles = pl.read_tile_list(Path(pl.__file__).parent / "tile_lists" / "conus.txt")
    assert len(tiles) == 14 and {(8, 4), (13, 4), (12, 5), (8, 6)} <= tiles
