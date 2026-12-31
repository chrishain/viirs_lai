"""Offline tests for the join test, on made-up satellites with a known step."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import gapfill as gf
import join_test as jt

YEARS, N = 6, 600


def world(terra, aqua):
    r = np.random.default_rng(0)
    truth = np.clip(3 + r.normal(0, 1, (YEARS * 46, N)), 1, 6)
    year = np.repeat(np.arange(YEARS), 46)[:, None]

    def see(change):
        x = np.rint((truth + change(year) + r.normal(0, 0.1, truth.shape)) * 10).astype("uint8")
        x[r.random(x.shape) < 0.3] = gf.MISSING
        return x
    return [see(terra), see(aqua)], see(lambda y: 0 * y), np.full(N, 6)


def steps(modis, ref, biome):
    out = jt.measure(modis, ref, biome, 2006, list(range(2000, 2006)), 2000)
    return {m: jt.summary(*v, 100) for m, v in out.items()}


def test_constant_offsets_leave_no_step_after_adjustment():
    r = steps(*world(lambda y: -0.4, lambda y: -0.2))
    assert abs(r["none"]["all"] - 0.3) < 0.03 and r["none"]["over"] == 4
    assert all(abs(r[m]["worst"]) < 0.05 and r[m]["over"] == 0 for m in ("offset", "range"))


def test_late_drift_still_shows_as_a_step():
    drift = lambda y: np.where(y >= 4, -0.6, 0)  # only the two years before the join
    r = steps(*world(drift, drift))
    assert abs(r["offset"]["all"] - 0.4) < 0.05  # two thirds of the drift is left
    assert r["range"]["over"] == 4


def test_average_uses_whichever_satellite_has_data():
    a, b = np.array([[1, np.nan, np.nan]]), np.array([[3, 2, np.nan]])
    assert np.array_equal(jt.average([a, b]), [[2, 2, np.nan]], equal_nan=True)


def test_seeing_different_dates_is_not_a_step_once_compared_with_the_normal(monkeypatch):
    modis, ref, biome = world(lambda y: 0 * y, lambda y: 0 * y)
    high = np.arange(N) < N // 2
    for x in modis + [ref]:
        x[:, high] = np.where(x[:, high] == gf.MISSING, gf.MISSING, x[:, high] + 30)
    for x in modis:  # MODIS rarely sees the dense half
        x[np.random.default_rng(1).random(x.shape) < 0.8 * high] = gf.MISSING
    r = steps(modis, ref, biome)["offset"]
    assert abs(r["worst"]) < 0.05 and r["plain_worst"] > 0.4 and abs(r["anomaly_worst"]) < 0.05
