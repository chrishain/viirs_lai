"""Offline tests for the gap-fill prototype, using made-up time series."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import gapfill as gf

M = gf.MISSING


def test_climatology_is_windowed_median():
    rng = np.random.default_rng(0)
    dn = rng.integers(0, 70, (7, 46, 20)).astype("uint8")
    dn[rng.random(dn.shape) < 0.4] = M
    data = np.where(dn == M, np.nan, dn * 0.1)
    raw = np.array([np.nanmedian(data[:, [(p - 1) % 46, p, (p + 1) % 46]].reshape(-1, 20), axis=0)
                    for p in range(46)])
    want = (np.roll(raw, 1, 0) + 2 * raw + np.roll(raw, -1, 0)) / 4
    assert np.allclose(gf.climatology(dn), want, atol=1e-4)


def test_climatology_needs_enough_data():
    dn = np.full((7, 46, 1), M, "uint8")
    dn[:, :5] = 30
    assert np.isnan(gf.climatology(dn)).all()


def test_circular_fill_wraps_the_year():
    a = np.full((8, 1), np.nan, "float32")
    a[1], a[7] = 2.0, 4.0
    out = gf.circular_fill(a)[:, 0]
    assert np.allclose(out, [3, 2, 2 + 1 / 3, 2 + 2 / 3, 3, 3 + 1 / 3, 3 + 2 / 3, 4])


def test_walk_gap_last_and_anomaly():
    obs = np.array([[M], [30], [M], [M], [50], [M]], "uint8")
    clim = np.full((46, 1), 2.0, "float32")
    steps = list(gf.walk(obs, clim, (0.5,)))
    assert [int(s[2][0]) for s in steps] == [0, 0, 1, 2, 3, 1]
    assert np.isnan(steps[1][3][0]) and np.isclose(steps[4][3][0], 3.0)
    assert np.isclose(steps[4][1][0, 0], 1.0)
    # anomalies 1.0 (weight 1/8) and 3.0 (weight 1)
    assert np.isclose(steps[5][1][0, 0], (1 * 0.125 + 3) / 1.125)


def test_walk_survives_two_year_gap():
    obs = np.full((92, 1), M, "uint8")
    obs[0] = 30
    clim = np.full((46, 1), 2.0, "float32")
    *_, (_, recent, gap, _) = gf.walk(obs, clim, gf.LAMBDAS)
    assert gap[0] == gf.MAX_GAP and np.allclose(recent[:, 0], 1.0)


def test_walk_never_uses_current_or_future_data():
    rng = np.random.default_rng(1)
    obs = rng.integers(0, 70, (92, 50)).astype("uint8")
    clim = np.full((46, 50), 3.0, "float32")
    changed = obs.copy()
    changed[60:] = rng.integers(0, 70, (32, 50))
    for x, y in zip(gf.walk(obs, clim, (0.7,)), gf.walk(changed, clim, (0.7,))):
        if x[0] > 60:
            break
        for i in (1, 2, 3):
            assert np.array_equal(x[i], y[i], equal_nan=True)


def test_hide_keeps_truth_out_of_the_inputs():
    rng = np.random.default_rng(2)
    lai = rng.integers(0, 70, (8, 46, 30)).astype("uint8")
    lai[rng.random(lai.shape) < 0.5] = M
    used, truth = gf.hide(lai, 2025, 2020)
    now = used[46:]
    assert not ((now != M) & (truth != M)).any()
    assert np.array_equal(np.minimum(now, truth), lai[7])  # each pixel is used or hidden


def test_fit_decay_recovers_known_values():
    k = np.arange(1, gf.MAX_GAP + 1)
    square = np.linspace(100, 1, k.size)
    alpha, rho, _ = gf.fit_decay(0.7 * 0.9 ** k * square, square)
    assert np.isclose(alpha, 0.7) and np.isclose(rho, 0.9)


def test_seasons():
    assert [gf.SEASONS[gf.season_of(p)] for p in (0, 11, 23, 34, 45)] == ["DJF", "MAM", "JJA", "SON", "DJF"]
