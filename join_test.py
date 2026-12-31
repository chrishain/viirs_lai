"""Test for a step where adjusted MODIS hands over to VIIRS (Suomi NPP), for one tile.

    python join_test.py --data DIR --biome TILE/biome.npy     # DIR from compare_sensors.py

The joined record is Terra and Aqua, each adjusted to Suomi NPP and then averaged, up to the
join, and Suomi NPP after it. So the step at the join is Suomi NPP minus adjusted MODIS just
before it. Besides the real join (January 2023), earlier years are used as pretend joins, each
fitted only on the overlap before it, to show how much the step varies.

The step is given three ways: on pixels and dates both have; from everything each has; and from
everything each has, as the difference from the pixel's own normal. The last one removes the
effect of the satellites seeing different places and dates, much as gap filling does.
"""
import argparse
from pathlib import Path

import numpy as np

import gapfill as gf
import harmonize_test as ht

MISSING, P, GROUPS = gf.MISSING, gf.PERIODS, ht.GROUPS
METHODS = ("none", "offset", "range")
BEFORE = 2           # years before the join in which the step is measured
RECENT = 4           # years in the short fit
SEASON_OF = np.arange(GROUPS) % 4


def adjusted(fit, method, x, biome, season):
    """LAI after adjustment, NaN where missing."""
    out = np.full(x.shape, np.nan, "float32")
    t, k = np.nonzero(x != MISSING)
    out[t, k] = fit.apply(method, x[t, k], k, biome[k] * 4 + season[t], season[t])
    return out


def average(layers):
    """Mean of the satellites that have data, as the pipeline merges them."""
    n = sum(np.isfinite(x).astype("float32") for x in layers)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sum(np.nan_to_num(x) for x in layers) / np.where(n > 0, n, np.nan)


def by_group(values, biome, season):
    """(count, sum) of the finite values in each biome and season."""
    t, k = np.nonzero(np.isfinite(values))
    g = biome[k] * 4 + season[t]
    return np.bincount(g, minlength=GROUPS), np.bincount(g, values[t, k], GROUPS)


def measure(modis, ref, biome, join, fit_years, first):
    """{method: (matched count, matched step sum, plain step, step from normal)} by group."""
    year = first + np.arange(ref.shape[0]) // P
    season = np.tile(gf.SEASON, ref.shape[0] // P)
    f, t = np.isin(year, fit_years), (year >= join - BEFORE) & (year < join)
    fits = [ht.Fit(x[f], ref[f], biome, season[f]) for x in modis]
    truth = np.where(ref[t] == MISSING, np.nan, ref[t] * np.float32(gf.SCALE))
    normal = gf.climatology(ref[f].reshape(-1, P, ref.shape[1]), min_periods=6, max_interp=4)
    normal = np.tile(np.asarray(normal, "float32"), (BEFORE, 1))

    def step_of(a, b):
        (n_a, s_a), (n_b, s_b) = (by_group(x, biome, season[t]) for x in (a, b))
        return np.where((n_a > 0) & (n_b > 0), s_a / np.maximum(n_a, 1) - s_b / np.maximum(n_b, 1), np.nan)

    out = {}
    for m in METHODS:
        joined = average([adjusted(fit, m, x[t], biome, season[t]) for fit, x in zip(fits, modis)])
        n, s = by_group(truth - joined, biome, season[t])
        # periods in which either has no data at all (outages) say nothing about the join
        both = (np.isfinite(truth).any(1) & np.isfinite(joined).any(1))[:, None]
        a, b = np.where(both, truth, np.nan), np.where(both, joined, np.nan)
        out[m] = n, s, step_of(a, b), step_of(a - normal, b - normal)
    return out


def summary(n, s, plain, anomaly, min_pairs):
    """Overall step, June-August step, worst group and number of groups over 0.1."""
    use = n >= min_pairs
    step = s[use] / n[use]
    i = np.argmax(np.abs(step))
    group = np.nonzero(use)[0][i]
    jja = SEASON_OF == gf.SEASONS.index("JJA")
    return dict(all=s.sum() / n.sum(), jja=s[jja].sum() / n[jja].sum(), worst=step[i],
                where=f"{gf.BIOMES[group // 4]}, {gf.SEASONS[group % 4]}",
                over=int((np.abs(step) > 0.1).sum()), groups=int(use.sum()),
                plain_over=int((np.abs(plain[use]) > 0.1).sum()),
                plain_worst=plain[use][np.argmax(np.abs(plain[use]))],
                anomaly_over=int((np.abs(anomaly[use]) > 0.1).sum()),
                anomaly_worst=anomaly[use][np.argmax(np.abs(anomaly[use]))])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--biome", type=Path, required=True)
    p.add_argument("--pixels", type=int, default=50_000)
    a = p.parse_args(argv)
    from compare_sensors import STEP
    biome = np.load(a.biome)[STEP // 2::STEP].ravel().astype(int)
    land = np.nonzero(np.isin(biome, list(gf.BIOMES)))[0]
    pick = np.sort(np.random.default_rng(0).choice(land, min(a.pixels, land.size), replace=False))
    biome = biome[pick]
    start = 2012

    def load(s):
        with np.load(a.data / f"{s}.npz") as z:
            skip = (start - int(z["years"][0])) * P
            return z["lai"].reshape(z["lai"].shape[0], -1)[skip:, pick]

    ref, modis = load("snpp"), [load("terra"), load("aqua")]
    lines = ["# Step where adjusted MODIS meets Suomi NPP", "",
             f"{pick.size:,} random vegetated pixels. Step = Suomi NPP minus adjusted MODIS in the "
             f"{BEFORE} years before the join (LAI).", "",
             "| Join | Fit | Method | All | Jun-Aug | Worst group | Over 0.1 | "
             "Over 0.1, all data | Worst | Over 0.1, all data from normal | Worst |", "|" + "---|" * 11]
    for join in range(2023, 2016, -1):
        for name, years in (("all", range(start, join)), ("recent", range(join - RECENT, join))):
            if name == "recent" and join != 2023:
                continue
            for m, v in measure(modis, ref, biome, join, list(years), start).items():
                r = summary(*v, 2500)
                lines.append(f"| {join} | {years[0]}-{years[-1]} | {m} | {r['all']:+.3f} | {r['jja']:+.3f} | "
                             f"{r['worst']:+.2f} ({r['where']}) | {r['over']} of {r['groups']} | "
                             f"{r['plain_over']} | {r['plain_worst']:+.2f} | "
                             f"{r['anomaly_over']} | {r['anomaly_worst']:+.2f} |")
    (a.data / "join_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
