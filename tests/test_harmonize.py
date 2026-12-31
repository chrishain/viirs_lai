"""Offline tests of the adjustment methods on made-up satellites with known differences."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import gapfill as gf
import harmonize_test as ht

YEARS = 8
SEASON = np.tile(gf.SEASON, YEARS)


def pair(change, n=800, seed=0):
    r = np.random.default_rng(seed)
    truth = np.clip(3 + r.normal(0, 1, (YEARS * 46, n)), 0.5, 6)
    x = np.rint(np.clip(change(truth, r) + r.normal(0, 0.2, truth.shape), 0, 10) * 10).astype("uint8")
    y = np.rint(np.clip(truth + r.normal(0, 0.2, truth.shape), 0, 10) * 10).astype("uint8")
    x[r.random(x.shape) < 0.3] = gf.MISSING
    return x, y, np.full(n, 6)


def result(x, y, biome):
    folds = [(list(range(2000, 2006)), [2006, 2007])]
    (_, out, top), = ht.run_pair(x, y, biome, folds, 2000)
    s = {m: v.sum(axis=(1, 2)) for m, v in out.items()}
    return {m: (v[1] / v[0], np.sqrt(v[2] / v[0]), np.nanmax(np.abs(top[m]))) for m, v in s.items()}


def test_constant_offset_is_removed_by_every_method():
    r = result(*pair(lambda t, _: t - 0.4))
    assert abs(r["none"][0] + 0.4) < 0.02
    assert all(abs(r[m][0]) < 0.02 for m in ("offset", "range", "pixel"))


def test_only_range_matching_fixes_compressed_values():
    r = result(*pair(lambda t, _: 3 + 0.6 * (t - 3)))
    assert r["offset"][2] > 0.3 and r["range"][2] < 0.12
    assert r["range"][1] < r["offset"][1]


def test_pixel_method_wins_only_when_pixels_differ():
    r = result(*pair(lambda t, g: t + g.normal(0, 0.5, t.shape[1])))
    assert r["pixel"][1] < 0.75 * r["offset"][1]
    r = result(*pair(lambda t, _: t - 0.2))
    assert r["pixel"][1] < 1.01 * r["offset"][1]  # shrinks away when there is nothing to learn


def test_false_trend_is_measured():
    x, y, biome = pair(lambda t, _: t - 0.02 * np.repeat(np.arange(YEARS), 46)[:, None])
    found = ht.run_pair(x, y, biome, ht.block_folds(range(2000, 2008), 2), 2000)
    s = np.concatenate([f[1]["none"] for f in found], axis=1)
    assert abs(ht.trend(np.arange(2000, 2008), s[1].sum(1) / s[0].sum(1)) + 0.2) < 0.03


def test_pixels_without_data_in_a_nearly_empty_group_use_the_group_offset():
    x, y, biome = pair(lambda t, _: t - 0.4)
    biome[:20] = 5
    x[:, 1:20] = gf.MISSING  # one pixel of this biome, seen once a season
    x[np.arange(len(x)) >= 46, 0] = gf.MISSING
    season = np.tile(gf.SEASON, YEARS)
    for s in range(4):
        x[np.nonzero(season[:46] == s)[0][1:], 0] = gf.MISSING
    fit = ht.Fit(x, y, biome, season)
    assert np.isfinite(fit.pixel).all()
    assert np.allclose(fit.pixel[4:80], np.tile(fit.offset[20:24], 19))
