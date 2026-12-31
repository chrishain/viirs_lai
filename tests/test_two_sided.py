"""Offline tests for the two-sided fill and its validation, using made-up time series."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import gapfill as gf
import pipeline as pl
import validate_fill as vf
from test_pipeline import DATE, TILES, make_run, steps  # noqa: F401 (make_run is a fixture)

P, M = gf.PERIODS, gf.MISSING


def series(n=3000, years=8, seed=0, gone=0.45):
    """Seasonal cycle + slowly varying anomaly (0.9 per period) + noise, with lasting gaps."""
    r = np.random.default_rng(seed)
    t = years * P
    a = np.zeros((t, n))
    for i in range(1, t):
        a[i] = 0.9 * a[i - 1] + r.normal(0, 0.3, n)
    normal = 3 - 1.5 * np.cos(2 * np.pi * np.arange(t) / P)
    lai = np.clip(normal[:, None] + a + r.normal(0, 0.2, (t, n)), 0, 7)
    dn = np.rint(lai * 10).astype("uint8")
    dn[np.repeat(r.random((t // 2, n)) < gone, 2, axis=0)] = M
    return dn.reshape(years, P, n)


def test_both_sides_distances_and_values():
    obs = np.full((3 * P, 1), M, "uint8")
    obs[P + 5], obs[P + 9] = 30, 50
    clim = np.full((P, 1), 2.0, "float32")
    before, gb, vb, after, ga, va = gf.both_sides(obs, clim, (0.5,))
    assert (gb[7, 0], ga[7, 0]) == (2, 2)
    assert np.isclose(vb[7, 0], 3) and np.isclose(va[7, 0], 5)
    assert np.isclose(before[7, 0, 0], 1) and np.isclose(after[7, 0, 0], 3)
    assert (gb[5, 0], ga[5, 0]) == (0, 4)      # the period's own value is never used
    assert (gb[12, 0], ga[12, 0]) == (3, 0)    # nothing afterwards
    assert before[3, 0, 0] == 0 and after[12, 0, 0] == 0


def test_after_side_uses_the_right_season():
    """With observations equal to a varying normal, anomalies must vanish on both sides."""
    clim = (3 - 1.5 * np.cos(2 * np.pi * np.arange(P) / P)).round(1)[:, None].astype("float32")
    obs = np.rint(np.tile(clim, (3, 1)) * 10).astype("uint8")
    before, _, _, after, _, _ = gf.both_sides(obs, clim, (0.7,))
    assert np.abs(before).max() < 1e-5 and np.abs(after).max() < 1e-5


def test_weights_match_least_squares():
    r = np.random.default_rng(0)
    n = 5000
    a, b = r.normal(size=n), r.normal(size=n)
    t = 0.5 * a + 0.3 * b + r.normal(0, 0.1, n)
    s = np.zeros((7, 1, 9, 4, 8, 8))
    s[:, 0, 6, 2, 1, 1] = [n, a @ a, b @ b, a @ b, a @ t, b @ t, t @ t]
    par = gf.fit_two_sided(s)
    want = np.linalg.lstsq(np.stack([a, b], 1), t, rcond=None)[0]
    assert np.allclose(par["weights"][:, 6, 2, 1, 1], want, atol=1e-4)
    assert np.isclose(par["sigma2"][6, 2, 1, 1], 0.1, atol=0.01)
    assert (par["weights"][:, 6, 2, 7, 7] == 0).all()  # no data there: plain climatology


def test_hidden_truth_is_not_in_the_inputs():
    lai = series(50)
    years = list(range(2018, 2026))
    obs, truth = pl.hide_three(lai, years, 2025, 2020)
    assert not ((obs[P:2 * P] != M) & (truth != M)).any()
    assert (obs[2 * P:] == M).all()  # no year after the last


def test_two_sided_beats_past_only_on_known_process(tmp_path):
    lai, years = series(), list(range(2018, 2026))
    job = (lai, np.full(3000, 6), years, tmp_path, 0, 4)
    one, two = vf.fit_chunk(job)
    pars = [{**gf.fit(one[i]), **gf.fit_two_sided(two[i])} for i in (0, 1)]
    sums, extra = vf.test_chunk((*job, pars))
    n, _, sq, _ = sums.reshape(4, 5, -1).sum(axis=2)
    last, line, clim, past, both = np.sqrt(sq / n)
    assert both < past < clim and both < line < last
    assert abs(np.sqrt(extra[2] / extra[1]) / both - 1) < 0.05  # error estimate is honest
    assert 0.87 < extra[3] / extra[1] < 0.93
    vf.report(sums, extra, years, pars)


def test_two_sided_pipeline(make_run):  # noqa: F811
    run = make_run(tiles=TILES[:1])
    past_only = pl.Run(run.dir).clim_signature(TILES[0], run.files(TILES[0]))
    assert "two_sided" not in past_only  # finished past-only runs stay valid
    pl.save_json(run.dir / "config.json", {**run.cfg, "two_sided": True})
    run = pl.Run(run.dir)
    assert (run.last_day - DATE).days == 80
    steps(run, "process", "fit", "fill", "merge")
    assert "Two-sided" in (run.dir / "fit_report.md").read_text()
    with np.load(run.filled(TILES[0], DATE)) as z:
        filled = z["method"] == 1
        assert filled.any() and set(np.unique(z["method"])) == {0, 1}
        assert (z["gap"][filled] > 0).all() and (z["sigma"][filled] > 0).all()
        assert abs(z["lai"][filled].mean() / 100 - 5) < 0.2


@pytest.mark.parametrize("two_sided", [False, True])
def test_only_two_sided_uses_later_data(make_run, two_sided):  # noqa: F811
    run = make_run(tiles=TILES[:1])
    if two_sided:
        pl.save_json(run.dir / "config.json", {**run.cfg, "two_sided": True})
        run = pl.Run(run.dir)
    steps(run, "process", "fit")
    folder = run.tile_dir(TILES[0])
    results = []
    for value in (20, 60):
        lai = np.load(folder / "lai_2025.npy")
        lai[24:] = value
        np.save(folder / "lai_2025.npy", lai)
        steps(run, "fill")
        with np.load(run.filled(TILES[0], DATE)) as z:
            results.append(z["lai"][z["method"] == 1].astype(int))
    assert np.array_equal(*results) is (not two_sided)
