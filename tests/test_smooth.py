"""Savitzky-Golay helpers used by smooth_test.py."""
import numpy as np

import smooth_test as st


def test_local_fit_matches_savitzky_golay_and_skips_missing():
    t = np.arange(60)
    curve = (0.002 * (t - 30.0) ** 2 + 1)[:, None].astype("float32")
    gappy = curve.copy()
    gappy[[28, 30, 31]] = np.nan
    at, pix = np.array([30]), np.array([0])
    assert abs(st.local_fit(gappy, at, pix, 4, 2)[0] - 1) < 1e-4  # a quadratic is recovered exactly
    noisy = np.random.default_rng(0).normal(2, 1, (60, 1)).astype("float32")
    a = st.local_fit(noisy, at, pix, 3, 2, centre=True)[0]
    b = st.classic(noisy, at, pix, 3, 2)[0]
    known = np.dot([-2, 3, 6, 7, 6, 3, -2], noisy[27:34, 0]) / 21  # published 7-point weights
    assert abs(a - known) < 1e-4 and abs(b - known) < 1e-4
    # the value being predicted is not used unless asked for
    moved = noisy.copy()
    moved[30] = 99
    assert st.local_fit(moved, at, pix, 3, 2)[0] == st.local_fit(noisy, at, pix, 3, 2)[0]


def test_window_widens_and_gives_up():
    v = np.full((60, 1), np.nan, "float32")
    at, pix = np.array([30]), np.array([0])
    v[[24, 25, 35, 36]] = 3
    assert abs(st.local_fit(v, at, pix, 3, 1)[0] - 3) < 1e-4
    v[35:] = np.nan
    assert np.isnan(st.local_fit(v, at, pix, 3, 1)[0])


def test_interpolate():
    v = np.array([[np.nan], [1], [np.nan], [np.nan], [4], [np.nan]], "float32")
    assert np.allclose(st.interpolate(v)[:, 0], [1, 1, 2, 3, 4, 4])
