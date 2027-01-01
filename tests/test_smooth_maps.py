"""The optional smoothed map: values, ends of the record, and leaving other files alone."""
import datetime as dt

import numpy as np
import pytest
import rasterio

import pipeline as pl
import viirs_lai as vl

N = 24
TILE = (11, 5)
DATES = [dt.date(2011, 12, 11) + dt.timedelta(8 * i) for i in range(3)] + [
    dt.date(2012, 1, 1) + dt.timedelta(8 * i) for i in range(4)]


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "SIZE", N)
    pl._smooth_tile.cache_clear()
    pl.save_json(tmp_path / "config.json", dict(
        bbox=[-88, 32, -80, 38], res=0.1, resampling="nearest", sensors=["noaa20"], qc={},
        clim_years=[2005, 2012], dates=[str(d) for d in DATES], max_interp=4, tiles=[TILE],
        two_sided=True))
    r = pl.Run(tmp_path)
    clim = np.broadcast_to(np.linspace(1, 3, pl.PERIODS)[:, None, None], (pl.PERIODS, N, N)).astype("float16").copy()
    clim[:, 3] = np.nan  # a row without a normal
    r.tile_dir(TILE).mkdir(parents=True)
    np.save(r.tile_dir(TILE) / "clim.npy", clim)
    lai = np.random.default_rng(0).integers(50, 600, (len(DATES), N, N)).astype("int16")
    lai[:, 5] = -1           # never a value
    lai[2, 7] = -1           # missing on one date only
    for d, x in zip(DATES, lai):
        r.filled(TILE, d).parent.mkdir(parents=True)
        np.savez(r.filled(TILE, d), lai=x, method=np.where(x < 0, 3, 0).astype("uint8"),
                 gap=np.zeros((N, N), "uint8"), sigma=np.full((N, N), -1, "int16"))
    return r, lai, clim


def expected(lai, clim, i):
    p = [pl.period_index(d) for d in DATES]
    near = range(max(0, i - 2), min(len(DATES), i + 3))
    x = np.where(lai < 0, np.nan, lai / 100.0)
    with np.errstate(all="ignore"):
        gone = np.sort([x[j] - clim[p[j]] for j in near], axis=0)  # NaN sorts last
        n = np.isfinite(gone).sum(axis=0)
        keep = np.arange(len(near))[:, None, None]
        gone = np.nanmean(np.where((n < 3) | ((keep > 0) & (keep < n - 1)), gone, np.nan), axis=0)
        out = np.clip(clim[p[i]] + gone, 0, np.nanmax(x[list(near)], axis=0))
    out = np.where(np.isfinite(clim[p[i]]), out, x[i])
    return np.where(np.isfinite(x[i]), out, vl.NODATA)


@pytest.mark.filterwarnings("ignore:.*(empty|NaN)")
def test_values_across_a_new_year_and_at_both_ends(run):
    r, lai, clim = run
    for i, n in ((0, 3), (1, 4), (3, 5), (len(DATES) - 1, 3)):
        near = pl.smooth_dates(r, DATES[i])
        assert len(near) == n
        job = (str(r.tile_dir(TILE) / "clim.npy"), tuple(str(r.filled(TILE, d)) for d in near),
               tuple(pl.period_index(d) for d in near), near.index(DATES[i]))
        assert np.allclose(pl._smooth_tile(job)[0], expected(lai, clim, i), atol=2e-3)


def test_size_of_an_outlier_does_not_matter(run):
    r, lai, _ = run
    d = DATES[3]
    job = (str(r.tile_dir(TILE) / "clim.npy"), tuple(str(r.filled(TILE, x)) for x in DATES[1:6]),
           tuple(pl.period_index(x) for x in DATES[1:6]), 2)
    results = []
    for spike in (650, 690):  # the highest value, then higher still
        x = np.minimum(lai[3], 600)
        x[10] = spike
        with np.load(r.filled(TILE, d)) as z:
            np.savez(r.filled(TILE, d), **{**z, "lai": x})
        pl._smooth_tile.cache_clear()
        results.append(pl._smooth_tile(job)[0][10])
    assert np.allclose(*results, atol=1e-5) and results[0].max() < 6


def test_map_is_added_and_nothing_else_changes(run, capsys):
    r, *_ = run
    pl.main(["merge", "--run", str(r.dir), "--index", "3", "--workers", "2"])
    maps = r.dir / "composites"
    before = {p.name: p.read_bytes() for p in maps.iterdir()}
    pl.main(["smooth", "--run", str(r.dir), "--index", "3", "--workers", "2"])
    after = {p.name: p.read_bytes() for p in maps.iterdir()}
    assert set(after) - set(before) == {r.composite_path(DATES[3], "smooth").name}
    assert all(after[k] == v for k, v in before.items())
    with rasterio.open(r.composite_path(DATES[3], "smooth")) as f, \
            rasterio.open(r.composite_path(DATES[3], "lai")) as g:
        a, b = f.read(1), g.read(1)
        assert f.transform == g.transform and f.tags()["SMOOTHED_FROM"] == "2011-12-19 to 2012-01-24"
    assert np.array_equal(a == vl.NODATA, b == vl.NODATA) and (a != vl.NODATA).any()
    assert a[a != vl.NODATA].std() < b[b != vl.NODATA].std()
    capsys.readouterr()
    pl.main(["status", "--run", str(r.dir)])
    assert "smooth    1/7 done" in capsys.readouterr().out


def test_needs_neighbouring_dates(run):
    r, *_ = run
    cfg = pl.load_json(r.dir / "config.json")
    for dates in (["2011-07-04"], ["2011-07-04", "2011-08-05"]):
        pl.save_json(r.dir / "config.json", {**cfg, "dates": dates})
        with pytest.raises(SystemExit, match="--date-range"):
            pl.smooth_dates(pl.Run(r.dir), dt.date(2011, 7, 4))
