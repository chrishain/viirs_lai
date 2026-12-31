"""Measure gap-fill accuracy for one tile over its whole record.

Good pixels are hidden using another year's real gaps, then filled five ways. Each year's
normal is built without that year, and weights are fitted on odd years to test even years and
the reverse, so no hidden value is ever used to predict itself.

    python validate_fill.py --run RUN --index 0        # after the process step
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np

import gapfill as gf
import pipeline as pl

METHODS = ("Last value", "Interpolation", "Climatology", "Past only", "Two-sided")
GAP_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 91))
DONOR_SHIFT = 7  # gaps for each year come from the year this many places later (wrapping)
MAX_LEN = 92


def interpolate(before, gap_b, after, gap_a):
    """Straight line between the nearest values on each side."""
    return (before * gap_a + after * gap_b) / np.maximum(gap_b + gap_a, 1)


def setup(lai, years, i, clim_file, max_interp):
    donor = years[(i + DONOR_SHIFT) % len(years)]
    obs, truth = pl.hide_three(lai, years, years[i], donor)
    if clim_file.exists():
        clim = np.load(clim_file)
    else:
        clim = gf.climatology(np.delete(lai, i, axis=0), min_periods=pl.MIN_PERIODS,
                              max_interp=max_interp)
        np.save(clim_file, clim)
    return obs, truth, clim


def fit_chunk(job):
    """Fitting sums for even and odd years, for the past-only and two-sided methods."""
    lai, biome, years, tmp, c, max_interp = job
    one = np.zeros((2, 4, len(gf.LAMBDAS), 9, 4, gf.MAX_GAP + 1))
    two = np.zeros((2, 7, len(gf.LAMBDAS), 9, 4, gf.CLASSES, gf.CLASSES))
    for i, year in enumerate(years):
        obs, truth, clim = setup(lai, years, i, tmp / f"{c}_{i}.npy", max_interp)
        sides = gf.both_sides(obs, clim, gf.LAMBDAS)
        two[year % 2] += gf.two_sided_sums(truth, biome, clim, sides)
        before, gap = sides[:2]
        for p in range(gf.PERIODS):
            k = np.nonzero((truth[p] != gf.MISSING) & (gap[p] > 0) & np.isfinite(clim[p]))[0]
            t = (truth[p, k] * gf.SCALE - clim[p, k]).astype("float64")
            cell = biome[k] * (gf.MAX_GAP + 1) + gap[p, k]
            for j in range(len(gf.LAMBDAS)):
                r = before[p, j, k].astype("float64")
                for q, w in enumerate((np.ones(k.size), t * r, r * r, t * t)):
                    one[year % 2, q, j, :, gf.SEASON[p]] += np.bincount(
                        cell, w, 9 * (gf.MAX_GAP + 1)).reshape(9, -1)
    return one, two


def test_chunk(job):
    lai, biome, years, tmp, c, max_interp, pars = job
    # n, error, squared, absolute; method, year, biome, season, gap length
    out = np.zeros((4, len(METHODS), len(years), 9, 4, MAX_LEN))
    extra = np.zeros(4)  # hidden pixels, tested pixels, sum sigma^2, inside 90% range
    for i, year in enumerate(years):
        obs, truth, clim = setup(lai, years, i, tmp / f"{c}_{i}.npy", max_interp)
        par = pars[1 - year % 2]
        lams = (par["lam"], par["lam2"])
        before, gap_b, v_b, after, gap_a, v_a = gf.both_sides(obs, clim, lams)
        for p in range(gf.PERIODS):
            hidden = truth[p] != gf.MISSING
            # compare all methods on the same pixels: those with data on both sides
            k = np.nonzero(hidden & (gap_b[p] > 0) & (gap_a[p] > 0) & np.isfinite(clim[p]))[0]
            gb, ga, b, s = gap_b[p, k], gap_a[p, k], biome[k], gf.SEASON[p]
            real, normal = truth[p, k] * gf.SCALE, clim[p, k]
            both, sigma = gf.predict_two_sided(normal, before[p, 1, k], gb, after[p, 1, k], ga,
                                               b, s, par)
            guesses = (v_b[p, k], interpolate(v_b[p, k], gb, v_a[p, k], ga), normal,
                       gf.predict(normal, before[p, 0, k], gb, b, s, par)[0], both)
            cell = b * MAX_LEN + np.minimum(gb.astype(int) + ga - 1, MAX_LEN - 1)
            for m, guess in enumerate(guesses):
                e = (guess - real).astype("float64")
                for j, w in enumerate((np.ones(k.size), e, e * e, np.abs(e))):
                    out[j, m, i, :, s] += np.bincount(cell, w, 9 * MAX_LEN).reshape(9, -1)
            extra += (hidden.sum(), k.size, (sigma ** 2).sum(),
                      (np.abs(both - real) <= 1.645 * sigma).sum())
    return out, extra


def report(sums, extra, years, pars):
    def table(title, first, items):
        lines.extend(["", f"## {title}", "",
                      f"| {first} | Hidden pixels | " + " | ".join(METHODS) + " |",
                      "|---" * (len(METHODS) + 2) + "|"])
        for name, index in items:
            n, _, sq, _ = sums[(slice(None), slice(None)) + index].reshape(4, len(METHODS), -1).sum(2)
            if n[0] >= 1000:
                lines.append(f"| {name} | {int(n[0]):,} | "
                             + " | ".join(f"{x:.3f}" for x in np.sqrt(sq / n)) + " |")

    every = slice(None)
    n, e, sq, ab = sums.reshape(4, len(METHODS), -1).sum(axis=2)
    lines = ["| Method | RMSE | Mean abs. error | Bias |", "|---|---|---|---|"]
    lines += [f"| {m} | {np.sqrt(sq[i] / n[i]):.3f} | {ab[i] / n[i]:.3f} | {e[i] / n[i]:+.3f} |"
              for i, m in enumerate(METHODS)]
    rmse = np.sqrt(sq / n)
    table("RMSE by gap length, in 8-day periods", "Gap",
          [(f"{a}" if a == b else (f"{a}+" if b > 50 else f"{a}-{b}"),
            (every, every, every, slice(a, b + 1))) for a, b in GAP_BINS])
    table("RMSE by season", "Season", [(s, (every, every, i, every)) for i, s in enumerate(gf.SEASONS)])
    table("RMSE by biome", "Biome", [(s, (every, b, every, every)) for b, s in gf.BIOMES.items()])
    table("RMSE by year", "Year", [(y, (i, every, every, every)) for i, y in enumerate(years)])
    by_year = np.sqrt(sums[2].sum(axis=(2, 3, 4)) / np.maximum(sums[0].sum(axis=(2, 3, 4)), 1))
    lines += ["", f"Hidden pixels with data on both sides, used here: {extra[1] / extra[0]:.1%}.",
              "Years in which two-sided is best: "
              f"{int((by_year.argmin(axis=0) == len(METHODS) - 1).sum())} of {len(years)}.",
              f"Two-sided predicted error {np.sqrt(extra[2] / extra[1]):.3f}, actual {rmse[-1]:.3f}; "
              f"{extra[3] / extra[1]:.1%} of values inside the 90% range.",
              f"Anomaly memory (lambda), past only / two-sided: "
              + ", ".join(f"{q['lam']} / {q['lam2']}" for q in pars) + " (even, odd years)."]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--pixels", type=int, default=120_000, help="random vegetated pixels to test")
    p.add_argument("--workers", type=int, default=pl.default_workers())
    a = p.parse_args(argv)
    run = pl.Run(a.run)
    tile = run.tiles[a.index]
    folder, years = run.tile_dir(tile), run.clim_years
    if not pl.processed(run, tile):
        raise SystemExit("Run the process step for this tile first")
    biome = np.load(folder / "biome.npy").ravel().astype(int)
    land = np.nonzero(np.isin(biome, list(gf.BIOMES)))[0]
    pick = np.sort(np.random.default_rng(0).choice(land, min(a.pixels, land.size), replace=False))
    lai = np.stack([np.load(folder / f"lai_{y}.npy", mmap_mode="r").reshape(gf.PERIODS, -1)[:, pick]
                    for y in years])
    chunks = np.array_split(np.random.default_rng(1).permutation(pick.size), max(1, pick.size // 10_000))
    with tempfile.TemporaryDirectory(dir=run.dir, prefix="validate_") as tmp:
        def jobs(*more):
            for c, k in enumerate(chunks):
                yield (lai[:, :, k], biome[pick[k]], years, Path(tmp), c, run.cfg["max_interp"], *more)
        one, two = (sum(x) for x in zip(*pl.run_jobs(fit_chunk, jobs(), a.workers)))
        # index 0: fitted on even years, 1: on odd years
        pars = [{**gf.fit(one[i]), **gf.fit_two_sided(two[i])} for i in (0, 1)]
        parts = list(pl.run_jobs(test_chunk, jobs(pars), a.workers))
    sums, extra = sum(x[0] for x in parts), sum(x[1] for x in parts)
    name = "h{:02d}v{:02d}".format(*tile)
    text = (f"# Gap-fill validation, tile {name}\n\nSensors {', '.join(run.cfg['sensors'])}, "
            f"{years[0]}-{years[-1]}, {pick.size:,} random vegetated pixels, "
            f"{int(extra[1]):,} hidden values.\n\n" + report(sums, extra, years, pars) + "\n")
    pl.save(run.dir / f"validation_{name}.md", lambda f: f.write(text.encode()))
    pl.save(run.dir / f"validation_{name}.npz", lambda f: np.savez(f, sums=sums, extra=extra, years=years))
    print(text)


if __name__ == "__main__":
    main()
