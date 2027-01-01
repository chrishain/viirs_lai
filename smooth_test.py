"""Test Savitzky-Golay smoothing against the pipeline's two-sided gap fill.

Good observations are hidden with the real gaps of another year, filled by each method, and
compared with the hidden values. Settings are chosen on FIT years and scored on TEST years.

    python smooth_test.py --name h12v04 --biome RUN/tiles/h12v04/biome.npy --data DIR/snpp.npz
    python smooth_test.py --name h11v05_modis --biome ... --run-tile RUN/tiles/h11v05 \\
        --fit 2004:2006 2007:2010 --test 2005:2003 2009:2008

--data is an extract from compare_sensors.py; --run-tile reads a processed tile instead.
YEAR:DONOR hides in YEAR what was missing in DONOR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import gapfill as gf
import pipeline as pl

P = gf.PERIODS
TOP = 7.0                           # highest LAI the products contain
HALVES, DEGREES = (2, 3, 4, 6, 8, 11), (0, 1, 2, 3)
BINS = ((2, 2), (3, 4), (5, 8), (9, 16), (17, 92))  # periods between the observations around a gap


def local_fit(values, t, pix, half, degree, centre=False):
    """Savitzky-Golay value at (t, pix): a polynomial fitted to the observations in a window.

    values is (time, pixels) with NaN for missing, which are left out rather than interpolated. The
    window doubles until it has enough observations on both sides; NaN if it never does.
    With centre, the observation at t is used too.
    """
    out = np.full(t.size, np.nan, "float32")
    left = np.arange(t.size)
    for h in (half, 2 * half, 4 * half):
        off = np.arange(-h, h + 1)
        if not centre:
            off = off[off != 0]
        x = (off / h)[:, None] ** np.arange(degree + 1)
        retry = []
        for k in np.array_split(left, max(1, left.size * off.size // 4_000_000)):
            at = t[k][:, None] + off
            v = np.where((at >= 0) & (at < len(values)),
                         values[np.clip(at, 0, len(values) - 1), pix[k][:, None]], np.nan)
            ok = np.isfinite(v)
            good = (ok[:, off < 0].any(1) & ok[:, off > 0].any(1) & (ok.sum(1) >= degree + 2))
            w, y = ok[good].astype("float64"), np.nan_to_num(v[good]).astype("float64")
            a = np.einsum("nw,wi,wj->nij", w, x, x, optimize=True) + 1e-9 * np.eye(degree + 1)
            b = np.einsum("nw,wi->ni", y, x, optimize=True)
            out[k[good]] = np.linalg.solve(a, b[..., None])[:, 0, 0]
            retry.append(k[~good])
        left = np.concatenate(retry)
        if not left.size:
            break
    return out


def interpolate(values):
    """Straight lines between observations along time; the ends repeat the nearest one."""
    n = len(values)
    ok, steps = np.isfinite(values), np.arange(n)[:, None]
    before = np.maximum.accumulate(np.where(ok, steps, -1), 0)
    after = np.minimum.accumulate(np.where(ok, steps, n)[::-1], 0)[::-1]
    lo, hi = np.where(before < 0, after, before), np.where(after >= n, before, after)
    empty = ~ok.any(0)
    lo[:, empty] = hi[:, empty] = 0
    a, b = np.take_along_axis(values, lo, 0), np.take_along_axis(values, hi, 0)
    return a + (b - a) * ((steps - lo) / np.maximum(hi - lo, 1)).astype("float32")


def classic(line, t, pix, half, degree):
    """Ordinary Savitzky-Golay on the interpolated series."""
    off = np.arange(-half, half + 1)
    weights = np.linalg.pinv((off / half)[:, None] ** np.arange(degree + 1))[0]
    return sum(w * line[np.clip(t + o, 0, len(line) - 1), pix] for o, w in zip(off, weights)).astype("float32")


class Year:
    """One target year with hidden observations, and the year on either side."""

    def __init__(self, lai, years, biome, year, donor, share=1.0):
        i = years.index(year)
        clim = gf.climatology(np.delete(lai, i, 0), max_interp=4)  # never sees the target year
        three = lai[i - 1:i + 2].reshape(3 * P, -1).copy()
        hide = (lai[i] != gf.MISSING) & (lai[years.index(donor)] == gf.MISSING)
        self.truth = np.where(hide, lai[i], gf.MISSING)
        three[P:2 * P][hide] = gf.MISSING
        self.clim, self.biome = clim, biome
        self.sides = gf.both_sides(three, clim, gf.LAMBDAS)
        gap_b, gap_a = self.sides[1], self.sides[4]
        p, k = np.nonzero(hide & np.isfinite(clim) & (gap_b > 0) & (gap_a > 0))
        if share < 1:
            pick = np.random.default_rng(year).random(p.size) < share
            p, k = p[pick], k[pick]
        self.p, self.k, self.t = p, k, p + P
        self.gb, self.ga, self.b, self.s = gap_b[p, k], gap_a[p, k], biome[k], gf.SEASON[p]
        self.y, self.normal = lai[i][p, k] * np.float32(gf.SCALE), clim[p, k]
        self.obs = np.where(three == gf.MISSING, np.nan, three * np.float32(gf.SCALE)).astype("float32")
        self.anom = self.obs - np.tile(clim, (3, 1))
        self.line, self.aline = interpolate(self.obs), interpolate(self.anom)

    def current(self, par):
        i, (a, _, _, b, _, _) = gf.LAMBDAS.index(par["lam2"]), self.sides
        out = np.empty(self.p.size, "float32")
        for s in range(4):  # predict_two_sided takes one season at a time
            q = self.s == s
            out[q] = gf.predict_two_sided(self.normal[q], a[self.p[q], i, self.k[q]], self.gb[q],
                                          b[self.p[q], i, self.k[q]], self.ga[q], self.b[q], s, par)[0]
        return out

    def straight(self):
        return self.line[self.t, self.k]

    def smooth(self, kind, half, degree):
        """SG estimate of LAI, or of the departure from normal for the 'anomaly' kinds."""
        if kind == "classic":
            return np.clip(classic(self.line, self.t, self.k, half, degree), 0, TOP)
        v, line = (self.anom, self.aline) if kind == "anomaly" else (self.obs, self.line)
        out = local_fit(v, self.t, self.k, half, degree)
        out = np.where(np.isfinite(out), out, line[self.t, self.k])
        return out if kind == "anomaly" else np.clip(out, 0, TOP)

    def cell(self):
        c = gf.GAP_CLASS
        return ((self.b * 4 + self.s) * gf.CLASSES + c[self.gb]) * gf.CLASSES + c[self.ga]


CELLS = 9 * 4 * gf.CLASSES ** 2


def fit_gain(items):
    """Shrinkage per biome, season and gap distances. items: (cell, smoothed anomaly, true anomaly)."""
    n, xy, xx = (sum(np.bincount(c, w, CELLS) for c, w in it) for it in (
        [(c, np.ones(c.size)) for c, x, y in items], [(c, x * y.astype("float64")) for c, x, y in items],
        [(c, x * x.astype("float64")) for c, x, y in items]))
    overall = xy.sum() / xx.sum()
    return np.where(n >= 500, xy / np.maximum(xx, 1e-9), overall)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e, dtype="float64"))))


def run_test(lai, years, biome, fit, test, log=print):
    small = [Year(lai, years, biome, y, d, share=0.15) for y, d in fit]
    chosen = {}
    for kind in ("classic", "gap-aware", "anomaly"):
        table = {}
        for h in HALVES:
            for d in DEGREES:
                if kind == "classic" and 2 * h < d + 1:
                    continue
                err = [(x := q.smooth(kind, h, d)) + (q.normal if kind == "anomaly" else 0) - q.y for q in small]
                if kind == "anomaly":  # judged with its shrinkage, as it would be used
                    g = fit_gain([(q.cell(), e + q.y - q.normal, q.y - q.normal) for q, e in zip(small, err)])
                    err = [q.normal + g[q.cell()] * (e + q.y - q.normal) - q.y for q, e in zip(small, err)]
                table[h, d] = rmse(np.concatenate(err))
        chosen[kind] = min(table, key=table.get)
        log(kind, "best half-window, degree:", chosen[kind], "| fit-year RMSE",
            {f"{2 * h + 1}/{d}": round(v, 3) for (h, d), v in table.items()})
    del small
    sums, gains = 0, []
    for y, d in fit:
        q = Year(lai, years, biome, y, d)
        sums = sums + gf.two_sided_sums(q.truth, biome, q.clim, q.sides)
        gains.append((q.cell(), q.smooth("anomaly", *chosen["anomaly"]), q.y - q.normal))
    par, gain = gf.fit_two_sided(sums), fit_gain(gains)
    del gains
    out = {}
    for y, d in test:
        q = Year(lai, years, biome, y, d)
        now = q.current(par)
        fills = {"Normal only": q.normal, "Straight line": q.straight(),
                 "SG on interpolated series": q.smooth("classic", *chosen["classic"]),
                 "SG on observations only": q.smooth("gap-aware", *chosen["gap-aware"]),
                 "Current two-sided fill": now,
                 "SG on departures from normal": q.normal + gain[q.cell()] * q.smooth("anomaly", *chosen["anomaly"])}
        width = q.gb + q.ga
        for name, f in fills.items():
            e = (f - q.y).astype("float64")
            r = out.setdefault(name, dict(n=0, sse=0, bias=0, gap=np.zeros((2, len(BINS))), season=np.zeros((2, 4)),
                                          biome=np.zeros((2, 9))))
            r["n"] += e.size
            r["sse"] += (e * e).sum()
            r["bias"] += e.sum()
            for i, (lo, hi) in enumerate(BINS):
                m = (width >= lo) & (width <= hi)
                r["gap"][:, i] += m.sum(), (e[m] ** 2).sum()
            r["season"] += np.bincount(q.s, minlength=4), np.bincount(q.s, e * e, 4)
            r["biome"] += np.bincount(q.b, minlength=9), np.bincount(q.b, e * e, 9)
    return chosen, {k: {a: (b.tolist() if isinstance(b, np.ndarray) else float(b)) for a, b in v.items()}
                    for k, v in out.items()}


def observed_test(lai, years, other, other_years, biome, tune, test, log=print):
    """Is a smoothed observation closer to another satellite's than the original is?"""
    def case(year, settings, share):
        i, j = years.index(year), other_years.index(year)
        three = lai[i - 1:i + 2].reshape(3 * P, -1)
        obs = np.where(three == gf.MISSING, np.nan, three * np.float32(gf.SCALE)).astype("float32")
        clim = gf.climatology(np.delete(lai, i, 0), max_interp=4)
        p, k = np.nonzero((lai[i] != gf.MISSING) & (other[j] != gf.MISSING) & np.isfinite(clim))
        pick = np.random.default_rng(year).random(p.size) < share
        p, k = p[pick], k[pick]
        raw, normal = obs[p + P, k], clim[p, k]
        ref, g = other[j][p, k] * np.float32(gf.SCALE), biome[k] * 4 + gf.SEASON[p]
        anom = obs - np.tile(clim, (3, 1))

        def score(x):  # without the average difference between the satellites
            e = (x - ref).astype("float64")
            n = np.maximum(np.bincount(g, minlength=36), 1)
            return rmse(e - (np.bincount(g, e, 36) / n)[g])
        out = {"raw": score(raw)}
        for kind, h, d in settings:
            s = local_fit(anom if kind == "departures" else obs, p + P, k, h, d, centre=True)
            s = s + normal if kind == "departures" else s
            s = np.clip(np.where(np.isfinite(s), s, raw), 0, TOP)
            out[kind, h, d] = score(s)
            out["change", kind, h, d] = [float((s - raw)[gf.SEASON[p] == q].mean()) for q in range(4)]
        return out
    options = [(k, h, d) for k in ("values", "departures") for h in (1, 2, 3, 4, 6, 8) for d in (1, 2, 3) if 2 * h > d]
    table = case(tune, options, 0.1)
    best = [min((o for o in options if o[0] == k), key=table.get) for k in ("values", "departures")]
    final = case(test, best, 1)
    for b in best:
        log("observed values:", b, "raw", round(final["raw"], 3), "smoothed", round(final[b], 3),
            "mean change by season", np.round(final[("change", *b)], 3))
    return dict(raw=final["raw"], **{b[0]: dict(half=b[1], degree=b[2], rmse=final[b],
                                                change=final[("change", *b)]) for b in best})


def load(path, step):
    with np.load(path) as z:
        lai, years = z["lai"][:, :, ::step], [int(y) for y in z["years"]]
    return lai.reshape(len(years), P, -1), years


def main(argv=None):
    from compare_sensors import STEP
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pair = lambda s: tuple(map(int, s.split(":")))
    p.add_argument("--name", required=True)
    p.add_argument("--biome", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--run-tile", type=Path)
    p.add_argument("--other", type=Path, help="second satellite's extract, to test smoothing observed values")
    p.add_argument("--fit", nargs="+", type=pair, default=[(2014, 2015), (2017, 2019)])
    p.add_argument("--test", nargs="+", type=pair, default=[(2016, 2013), (2020, 2021)])
    p.add_argument("--every", type=int, default=6, help="use every Nth column")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.data:
        lai, years = load(a.data, a.every)
    else:
        years = sorted(int(f.stem[4:]) for f in a.run_tile.glob("lai_*.npy"))
        lai = np.stack([np.load(a.run_tile / f"lai_{y}.npy", mmap_mode="r")[:, STEP // 2::STEP, ::a.every]
                        .reshape(P, -1) for y in years])
    biome = np.load(a.biome)[STEP // 2::STEP, ::a.every]  # the rows compare_sensors.py extracts
    biome = biome.ravel()
    keep = np.isin(biome, list(gf.BIOMES)) & (lai != gf.MISSING).any((0, 1))
    lai, biome = lai[..., keep], biome[keep].astype(int)
    print(a.name, lai.shape, flush=True)
    chosen, scores = run_test(lai, years, biome, a.fit, a.test)
    result = dict(chosen=chosen, scores=scores)
    if a.other:
        other, oy = load(a.other, a.every)
        result["observed"] = observed_test(lai, years, other[..., keep], oy, biome, 2019, 2021)
    for k, v in scores.items():
        print(f"{k:30s} RMSE {np.sqrt(v['sse'] / v['n']):.3f} bias {v['bias'] / v['n']:+.3f} n {v['n']:.0f} | by gap "
              + " ".join(f"{np.sqrt(s / max(n, 1)):.3f}" for n, s in zip(*v["gap"])))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
