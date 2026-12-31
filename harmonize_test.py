"""Compare ways of adjusting one satellite's LAI to match another, scored on held-out years.

    python harmonize_test.py --data DIR --biome TILE/biome.npy     # DIR from compare_sensors.py

Everything uses matched pixels and dates. Methods:
  none      no change
  offset    mean difference by biome and season
  range     quantile matching by biome and season
  pixel     mean difference by pixel and season, shrunk towards 'offset' where data is thin
"""
import argparse
from pathlib import Path

import numpy as np

import gapfill as gf

METHODS = ("none", "offset", "range", "pixel")
MISSING, P = gf.MISSING, gf.PERIODS
LEVELS = 101  # valid LAI counts, 0-100
GROUPS = 36   # biome * 4 + season


class Fit:
    """All methods fitted on matched pairs: x to be adjusted, y the reference (counts)."""

    def __init__(self, x, y, biome, season):
        t, k = np.nonzero((x != MISSING) & (y != MISSING))
        a, b = x[t, k], y[t, k]
        g = biome[k] * 4 + season[t]
        d = (b.astype("float32") - a) * gf.SCALE
        n = np.bincount(g, minlength=GROUPS)
        self.offset = np.bincount(g, d, GROUPS) / np.maximum(n, 1)

        self.table = np.tile(np.arange(LEVELS) * gf.SCALE, (GROUPS, 1))
        hx, hy = (np.bincount(g * LEVELS + v, minlength=GROUPS * LEVELS).reshape(GROUPS, -1)
                  for v in (a, b))
        edges = np.arange(LEVELS + 1) - 0.5
        for i in np.nonzero(n >= 500)[0]:
            cx, cy = hx[i].cumsum() / n[i], hy[i].cumsum() / n[i]
            rank = cx - hx[i] / n[i] / 2  # middle of each step
            up = np.r_[0, cy]
            keep = np.r_[True, np.diff(up) > 0]
            self.table[i] = np.clip(np.interp(rank, up[keep], edges[keep]), 0, 100) * gf.SCALE

        cells = biome.size * 4
        c = k * 4 + season[t]
        m = np.bincount(c, minlength=cells)
        mean = np.bincount(c, d, cells) / np.maximum(m, 1)
        cg = np.repeat(biome, 4) * 4 + np.tile(np.arange(4), biome.size)
        within = np.bincount(g, (d - mean[c]) ** 2, GROUPS) / np.maximum(
            n - np.bincount(cg, m > 0, GROUPS), 1)
        has = m > 0
        weight = np.bincount(cg[has], minlength=GROUPS)
        spread = np.bincount(cg[has], (mean[has] - self.offset[cg[has]]) ** 2, GROUPS)
        noise = np.bincount(cg[has], within[cg[has]] / m[has], GROUPS)
        between = np.maximum((spread - noise) / np.maximum(weight, 1), 1e-6)
        share = m / np.maximum(m + within[cg] / between[cg], 1e-6)  # 0 for pixels without data
        self.pixel = (self.offset[cg] + share * np.where(has, mean - self.offset[cg], 0)).astype("float32")

    def apply(self, method, x, k, g, s):
        """Adjusted LAI for counts x at pixels k, groups g and seasons s."""
        lai = x * np.float32(gf.SCALE)
        if method == "offset":
            lai = lai + self.offset[g]
        elif method == "range":
            lai = self.table[g, x]
        elif method == "pixel":
            lai = lai + self.pixel[k * 4 + s]
        return np.clip(lai, 0, 10)


def score(fit, x, y, biome, season, year):
    """Per method: sums (n, error, squared error) by year and group, and 90th percentile gaps."""
    t, k = np.nonzero((x != MISSING) & (y != MISSING))
    a, truth = x[t, k], y[t, k] * np.float32(gf.SCALE)
    g = biome[k] * 4 + season[t]
    years = np.unique(year)
    cell = np.searchsorted(years, year[t]) * GROUPS + g
    out, top = {}, {}
    for m in METHODS:
        v = fit.apply(m, a, k, g, season[t])
        e = (v - truth).astype("float64")
        out[m] = np.stack([np.bincount(cell, w, years.size * GROUPS).reshape(years.size, GROUPS)
                           for w in (np.ones(e.size), e, e * e)])
        top[m] = np.array([np.subtract(*(np.percentile(z[g == i], 90) for z in (v, truth)))
                           if (g == i).sum() >= 5000 else np.nan for i in range(GROUPS)])
    return years, out, top


def run_pair(x, y, biome, folds, first):
    """Fit and score each (fit years, test years) fold."""
    season = np.tile(gf.SEASON, x.shape[0] // P)
    year = first + np.arange(x.shape[0]) // P
    found = []
    for fit_years, test_years in folds:
        f, t = np.isin(year, fit_years), np.isin(year, test_years)
        found.append(score(Fit(x[f], y[f], biome, season[f]), x[t], y[t], biome, season[t], year[t]))
    return found


def trend(years, bias):
    return np.polyfit(years, bias, 1)[0] * 10


def table(title, found, min_pairs=5000):
    lines = [f"\n## {title}", "", "| Test years | Method | Bias | RMSE | Worst biome-season bias | "
             "Over 0.1 | Worst 90th percentile gap | Yearly bias range |", "|" + "---|" * 8]
    for years, out, top in found:
        for m in METHODS:
            n, e, q = out[m].sum(axis=1)
            use = n >= min_pairs
            b = e[use] / n[use]
            worst = np.argmax(np.abs(b))
            i = np.nonzero(use)[0][worst]
            yearly = out[m][1].sum(1) / out[m][0].sum(1)
            lines.append(f"| {years[0]}-{years[-1]} | {m} | {e.sum() / n.sum():+.3f} | "
                         f"{np.sqrt(q.sum() / n.sum()):.3f} | {b[worst]:+.2f} ({gf.BIOMES[i // 4]}, "
                         f"{gf.SEASONS[i % 4]}) | {(np.abs(b) > 0.1).sum()} of {use.sum()} | "
                         f"{np.nanmax(np.abs(top[m])):.2f} | {yearly.min():+.2f} to {yearly.max():+.2f} |")
    return lines


def block_folds(years, size):
    years = list(years)
    blocks = [years[i:i + size] for i in range(0, len(years), size)]
    return [([y for y in years if y not in b], b) for b in blocks]


def trends(title, found, min_pairs=5000):
    """False trend per decade: every year scored by a fit that left out its block of years."""
    lines = [f"\n### False trend, {title} (LAI per decade)", "",
             "| Method | All | Worst biome-season | Over 0.1 |", "|---|---|---|---|"]
    years = np.concatenate([f[0] for f in found])
    for m in METHODS:
        s = np.concatenate([f[1][m] for f in found], axis=1)
        whole = trend(years, s[1].sum(1) / s[0].sum(1))
        slopes = {i: trend(years, s[1, :, i] / s[0, :, i]) for i in range(GROUPS)
                  if s[0, :, i].min() >= min_pairs / 5}
        if not slopes:  # e.g. very cloudy tiles
            lines.append(f"| {m} | {whole:+.3f} | too little data | |")
            continue
        i = max(slopes, key=lambda j: abs(slopes[j]))
        lines.append(f"| {m} | {whole:+.3f} | {slopes[i]:+.2f} ({gf.BIOMES[i // 4]}, {gf.SEASONS[i % 4]}) | "
                     f"{sum(abs(v) > 0.1 for v in slopes.values())} of {len(slopes)} |")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--biome", type=Path, required=True)
    p.add_argument("--pixels", type=int, default=100_000)
    a = p.parse_args(argv)
    from compare_sensors import STEP
    biome = np.load(a.biome)[STEP // 2::STEP].ravel().astype(int)
    land = np.nonzero(np.isin(biome, list(gf.BIOMES)))[0]
    pick = np.sort(np.random.default_rng(0).choice(land, min(a.pixels, land.size), replace=False))
    biome = biome[pick]

    def load(s):
        with np.load(a.data / f"{s}.npz") as z:
            return z["lai"].reshape(z["lai"].shape[0], -1)[:, pick], int(z["years"][0])

    ref, first = load("snpp")
    lines = ["# Harmonization test: adjusting each satellite to Suomi NPP", "",
             f"{pick.size:,} random vegetated pixels."]
    Y = lambda i, j: list(range(i, j + 1))
    plans = {"terra": ([(Y(2012, 2019), Y(2020, 2022)), (Y(2015, 2022), Y(2012, 2014))], Y(2012, 2022)),
             "aqua": ([(Y(2012, 2019), Y(2020, 2022)), (Y(2015, 2022), Y(2012, 2014))], Y(2012, 2022)),
             "noaa20": ([(Y(2018, 2021), Y(2022, 2025)), (Y(2022, 2025), Y(2018, 2021))], Y(2018, 2025))}
    for s, (folds, span) in plans.items():
        x, _ = load(s)
        lines += table(f"{s} to Suomi NPP", run_pair(x, ref, biome, folds, first))
        lines += trends(f"{s} {span[0]}-{span[-1]}", run_pair(x, ref, biome, block_folds(span, 2), first))
    text = "\n".join(lines) + "\n"
    (a.data / "harmonize_test.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
