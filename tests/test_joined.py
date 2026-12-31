"""Offline tests of the joined MODIS, Suomi NPP and NOAA-20 record, on tiny made-up tiles."""
import numpy as np
import pytest
import rasterio

import joined as jn
import pipeline as pl
import run_local as rl
from test_pipeline import N, QC, TILES, write_file

OFFSET = {"terra": -6, "aqua": -4, "snpp": -2, "noaa20": 0}  # counts, against NOAA-20
PRODUCT = {s: p for p, s in jn.PREFIX.items()}
DATES = ["2010-07-04", "2014-07-04", "2019-07-04"]


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "SIZE", N)
    monkeypatch.setattr(pl, "ROWS", N // 2)
    monkeypatch.setattr(jn, "ROW_STEP", 1)
    rng = np.random.default_rng(0)
    base = rng.uniform(-6, 6, (N, N))  # pixels differ, so there is a range to match

    def make(name, sensors, first, last):
        folder = tmp_path / name
        pl.save_json(folder / "config.json", dict(
            bbox=[-92, 31, -76, 39], res=0.05, resampling="nearest", sensors=sensors, qc=QC,
            clim_years=[first, last], dates=[f"{last}-07-04"], max_interp=4, tiles=TILES))
        run = pl.Run(folder)
        for t in run.tiles:
            files = {}
            for y in range(first, last + 1):
                for p in range(pl.PERIODS):
                    day = f"{y}{1 + 8 * p:03d}"
                    if "snpp" in sensors and day == "2012001":
                        continue  # Suomi NPP starts later than MODIS in 2012
                    for s in sensors:
                        if s == "aqua" and y < 2010:
                            continue
                        n = f"{PRODUCT[s]}.A{day}.h{t[0]:02d}v{t[1]:02d}.002.2030001000000.h5"
                        lai = np.rint(35 - 15 * np.cos(2 * np.pi * p / 46) + base + OFFSET[s]
                                      + rng.normal(0, 1, (N, N)))
                        lai[rng.random((N, N)) < 0.3] = 255
                        write_file(run.raw(t) / n, lai)
                        files.setdefault(day, []).append(n)
            pl.save_json(run.tile_dir(t) / "files.json", files)
            np.save(run.tile_dir(t) / "biome.npy", np.full((N, N), 6, "uint8"))
        if name != "modis":
            for i in range(len(TILES)):
                pl.main(["process", "--run", str(folder), "--workers", "1", "--index", str(i)])
        return str(folder)
    return [make("modis", ["aqua", "terra"], 2008, 2013), make("snpp", ["snpp"], 2012, 2019),
            make("noaa20", ["noaa20"], 2018, 2022)]


def go(run, *steps):
    for step in steps:
        for i in range(1 if step in ("adjust", "fit") else len(DATES) if step == "merge" else len(TILES)):
            index = [] if step in ("adjust", "fit") else ["--index", str(i)]
            pl.main([step, "--run", str(run), "--workers", "1", *index])


def test_joined_record(runs, tmp_path, capsys):
    out = tmp_path / "joined"
    pl.main(["plan", "--run", str(out), "--join", *runs, "--res", "0.05",
             "--resampling", "nearest", "--clim-years", "2008", "2022",
             "--dates", *DATES, "--two-sided"])
    go(out, "match", "adjust", "process", "fit", "fill", "merge")
    run, tile = pl.Run(out), TILES[0]
    files = run.files(tile)
    used = {d: {jn.satellite(n) for n in files[d]} for d in files}
    assert used["2009185"] == {"terra"} and used["2010185"] == {"terra", "aqua"}
    assert used["2012001"] == {"terra", "aqua"} and used["2012009"] == {"snpp"}
    assert used["2017361"] == {"snpp"} and used["2018001"] == {"noaa20"}

    # every satellite lands on the NOAA-20 level
    july = {}
    for y in (2009, 2010, 2014, 2019):
        x = np.load(run.tile_dir(tile) / f"lai_{y}.npy")[20:26].astype(float)
        july[y] = x[x != 255].mean()
    assert max(july.values()) - min(july.values()) < 0.4  # counts; the offsets were 2 to 6
    assert np.array_equal(np.load(run.tile_dir(tile) / "lai_2019.npy"),
                          np.load(pl.Run(runs[2]).tile_dir(tile) / "lai_2019.npy"))

    for date, codes in zip(DATES, ({0, 1, 2, 3, 255}, {0, 4, 255}, {0, 5, 255})):
        name = f"joined_lai_filled_{date.replace('-', '')}"
        with rasterio.open(out / "composites" / f"{name}_source.tif") as f:
            source = f.read(1)
        with rasterio.open(out / "composites" / f"{name}_method.tif") as f:
            method, tags = f.read(1), f.tags()
        assert set(np.unique(source)) == codes and tags["ADJUSTED_TO"] == "noaa20"
        assert np.array_equal(source == 0, (method > 0) & (method < 255))
    assert "0 |" in (out / "adjust_report.md").read_text()
    capsys.readouterr()
    pl.main(["status", "--run", str(out)])
    text = capsys.readouterr().out
    assert "unfinished" not in text and "match" in text and "download" not in text

    # nothing changed: nothing is matched or stacked again
    go(out, "match", "adjust", "process")
    text = capsys.readouterr().out
    assert "matched 1" not in text and "matched 2" not in text and "stacked" not in text


def test_missing_modis_downloads_are_explained(runs, tmp_path):
    out = tmp_path / "joined"
    pl.main(["plan", "--run", str(out), "--join", *runs, "--clim-years", "2008", "2022", "--dates", DATES[0]])
    next(pl.Run(runs[0]).raw(TILES[0]).glob("MOD15A2H.A2010*")).unlink()
    with pytest.raises(SystemExit, match="--keep-raw"):
        go(out, "match")


def test_runs_in_the_wrong_order_are_refused(runs, tmp_path):
    with pytest.raises(SystemExit, match="expected a run of"):
        pl.main(["plan", "--run", str(tmp_path / "j"), "--join", *runs[::-1], "--dates", DATES[0]])


def shifted(by):
    t = np.tile(jn.LAI, (3, jn.GROUPS, 1)) + by
    return t.astype("float32")


def test_no_seam_between_tiles():
    x, group = np.full((40, 40), 30, "uint8"), np.full((40, 40), 26)
    a, b = shifted(0.0), shifted(0.2)
    left = jn.apply_tables(x, group, {(0, 0): a, (1, 0): b}, "terra")
    right = jn.apply_tables(x, group, {(0, 0): b, (-1, 0): a}, "terra")
    assert abs(left[5, -1] - right[5, 0]) < 0.01 and abs(left[5, 0] - 3) < 1e-5
    row = np.r_[left[5], right[5]]
    assert np.abs(np.diff(row)).max() < 0.01 and abs(right[5, -1] - 3.2) < 1e-5


def test_no_seam_at_a_corner_with_a_missing_tile():
    x, group = np.full((40, 40), 30, "uint8"), np.full((40, 40), 26)
    t = {(0, 0): shifted(0.0), (1, 0): shifted(0.2), (0, 1): shifted(-0.2)}  # no diagonal tile
    here = jn.apply_tables(x, group, t, "aqua")
    right = jn.apply_tables(x, group, {(0, 0): t[1, 0], (-1, 0): t[0, 0], (-1, 1): t[0, 1]}, "aqua")
    assert np.abs(here[:, -1] - right[:, 0]).max() < 0.02


def test_small_adjustments_survive_storage():
    lai = np.full((500, 500), 2.03, "float32")
    lai[0] = np.nan
    n = jn.to_counts(lai, "2010185")
    assert (n[0] == 255).all() and set(np.unique(n[1:])) == {20, 21}
    assert abs(n[1:].mean() / 10 - 2.03) < 0.002
    assert np.array_equal(n, jn.to_counts(lai, "2010185"))


def test_run_local_makes_a_joined_record(runs, tmp_path, monkeypatch, capsys):
    pipe = tmp_path / "stand_in.py"  # pipeline.py on tiny tiles, as in test_run_local
    pipe.write_text(f"""
import sys
sys.path.insert(0, {str(pl.Path(pl.__file__).parent)!r})
import pipeline as pl
import joined
pl.SIZE, pl.ROWS, joined.ROW_STEP = {N}, {N // 2}, 1
if __name__ == "__main__":
    pl.main()
""")
    monkeypatch.setattr(rl, "PIPE", pipe)
    monkeypatch.setattr(rl, "share", lambda *_: (2, 1))
    rl._stopping.clear()
    out = tmp_path / "joined"
    rl.main(["--run", str(out), "--cores", "4", "--mem-gb", "100", "--join", *runs, "--res", "0.05",
             "--clim-years", "2008", "2022", "--dates", *DATES])
    assert "finished" in capsys.readouterr().out
    with rasterio.open(out / "composites" / "joined_lai_filled_20190704_source.tif") as f:
        assert f.read(1).max() == 255 and 5 in f.read(1)  # coarse output: the commonest source
    rl._stopping.clear()
    rl.main(["--run", str(out), "--cores", "4", "--mem-gb", "100"])
    text = capsys.readouterr().out
    assert "fill: 0 of 2" in text and "merge: 0 of 3" in text
