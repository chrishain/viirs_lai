"""Prototype: fill gaps in 8-day VIIRS LAI for one tile using past data only.

    fill = normal(pixel, period) + alpha * rho**k * recent_anomaly

k is the number of periods since the last good observation. alpha and rho are fitted per
biome and season. Steps, in order:

    python gapfill.py download     # NOAA-20, tile h11v05, 2018-2025
    python gapfill.py stack        # QC-masked LAI for every period in one array
    python gapfill.py evaluate     # fit on 2018-2024, test on hidden 2025 pixels
    python gapfill.py fill --date 2025-07-04
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

import viirs_lai as vl

PRODUCT, TILE = "VJ115A2H", (11, 5)
YEARS = list(range(2018, 2026))
PERIODS, SIZE = 46, 2400
MISSING = 255
QC = dict(scf=(0, 1), cloud=(0, 1))  # same rules as the viirs_lai.py defaults
SCALE = 0.1

# Parameters are fitted on years the fitting climatology has not seen
FIT_CLIM, FIT_YEARS = range(2018, 2023), (2023, 2024)
TEST_CLIM, TEST_YEAR = range(2018, 2025), 2025
FIT_DONORS, TEST_DONORS = (2019, 2021), (2020, 2022)  # years whose real gaps are borrowed

LAMBDAS = (0.3, 0.5, 0.7, 0.85)  # memory of the recent-anomaly average, per period
RHOS = np.round(np.arange(0.50, 1.001, 0.01), 2)
MIN_OBS, MIN_PERIODS = 3, 12     # values per climatology window; periods per pixel
MAX_GAP = PERIODS
BIOMES = {1: "Grass/cereal crops", 2: "Shrubs", 3: "Broadleaf crops", 4: "Savanna",
          5: "Evergreen broadleaf", 6: "Deciduous broadleaf", 7: "Evergreen needleleaf",
          8: "Deciduous needleleaf"}
SEASONS = ("DJF", "MAM", "JJA", "SON")
METHODS = ("last value", "climatology", "clim + anomaly")
GAP_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, MAX_GAP))
ROWS = 120  # tile rows handled by one task


def season_of(period: int) -> int:
    mid = dt.date(2023, 1, 1) + dt.timedelta(days=period * 8 + 3)
    return mid.month % 12 // 3


SEASON = np.array([season_of(p) for p in range(PERIODS)])


# ---------- core method ----------
def circular_fill(a):
    """Linear interpolation over NaN along axis 0, wrapping from December to January."""
    n = a.shape[0]
    idx = np.arange(3 * n)[:, None]
    ok = np.isfinite(np.concatenate([a, a, a]))
    before = np.maximum.accumulate(np.where(ok, idx, -1), axis=0)[n:2 * n]
    after = np.minimum.accumulate(np.where(ok, idx, 3 * n)[::-1], axis=0)[::-1][n:2 * n]
    none = (before < 0) | (after >= 3 * n)
    lo = np.take_along_axis(a, before % n, 0)
    hi = np.take_along_axis(a, np.where(none, 0, after) % n, 0)
    span = np.maximum(after - before, 1)
    out = lo + (hi - lo) * ((idx[n:2 * n] - before) / span)
    return np.where(none, np.nan, out).astype("float32")


def climatology(dn, min_periods=MIN_PERIODS, max_interp=None):
    """Normal LAI per period from stored counts shaped (years, 46, pixels).

    With max_interp, periods further than that from any period with enough data stay empty
    (for example Arctic winter) instead of being interpolated.
    """
    years, periods, n = dn.shape
    out = np.empty((periods, n), "float32")
    for p in range(periods):
        window = dn[:, [(p - 1) % periods, p, (p + 1) % periods]].reshape(-1, n)
        count = (window != MISSING).sum(axis=0)
        s = np.sort(window, axis=0)  # missing (255) sorts last
        lo = np.take_along_axis(s, np.maximum(count - 1, 0)[None] // 2, 0)[0]
        hi = np.take_along_axis(s, np.minimum(count // 2, len(s) - 1)[None], 0)[0]
        out[p] = np.where(count >= MIN_OBS, (lo.astype("float32") + hi) * SCALE / 2, np.nan)
    out[:, np.isfinite(out).sum(axis=0) < min_periods] = np.nan
    supported = np.isfinite(out)
    out = circular_fill(out)
    out = (np.roll(out, 1, 0) + 2 * out + np.roll(out, -1, 0)) / 4
    if max_interp is not None:
        near = supported.copy()
        for step in range(1, max_interp + 1):
            near |= np.roll(supported, step, 0) | np.roll(supported, -step, 0)
        out[~near] = np.nan
    return out


def walk(obs, clim, lambdas):
    """Step through time; at each step yield what was known BEFORE that step's data.

    Yields (t, recent anomaly per lambda, periods since last observation, last value).
    A gap of 0 means there is no earlier observation.
    """
    n = obs.shape[1]
    # float64: over a two-year gap the weights shrink below what float32 can hold
    total = np.zeros((len(lambdas), n), "float64")
    weight = np.zeros_like(total)
    gap = np.zeros(n, "int16")
    last = np.full(n, np.nan, "float32")
    lam = np.array(lambdas, "float64")[:, None]
    for t in range(len(obs)):
        with np.errstate(invalid="ignore", divide="ignore"):
            recent = np.where(gap > 0, total / weight, np.nan).astype("float32")
        yield t, recent, np.minimum(gap, MAX_GAP), last
        normal = clim[t % PERIODS]
        ok = (obs[t] != MISSING) & np.isfinite(normal)
        value = obs[t] * np.float32(SCALE)
        total = lam * total + np.where(ok, value - normal, 0)
        weight = lam * weight + ok
        gap = np.where(ok, 1, np.where(gap > 0, gap + 1, 0)).astype("int16")
        last = np.where(ok, value, last)


def fit_decay(cross, square):
    """Best alpha, rho for target ~ alpha * rho**k * anomaly, from sums over k = 1..MAX_GAP."""
    k = np.arange(1, MAX_GAP + 1)
    decay = RHOS[:, None] ** k
    top, bottom = decay @ cross, (decay ** 2) @ square
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = np.clip(np.nan_to_num(top / bottom), 0, 1)
    gain = 2 * alpha * top - alpha ** 2 * bottom  # reduction in squared error
    best = int(np.argmax(gain))
    return float(alpha[best]), float(RHOS[best]), float(gain[best])


# ---------- two-sided fill, for past dates ----------
# fill = normal + a * anomaly_before + b * anomaly_after, with a and b fitted by least squares
# for each biome, season and pair of distances to the nearest observations on either side.
GAP_CLASS = np.array([0, 1, 2, 3, 4, 5, 5, 6, 6, 6] + [7] * (MAX_GAP - 9))  # 0 = none
CLASSES = 8


def both_sides(obs, clim, lambdas, periods=range(PERIODS)):
    """What is known before and after each period of the middle year of three.

    obs is (3 * 46, pixels). Returns arrays shaped (46, ...) for each side: anomaly per
    lambda (0 where there is none), gap (0 where there is none) and nearest value.
    """
    n = obs.shape[1]
    wanted = set(periods)
    sides = []
    # running the same walk on reversed time gives the view from after the gap
    for data, normal, place in ((obs[:2 * PERIODS], clim, lambda t: t - PERIODS),
                                (obs[PERIODS:][::-1], clim[::-1], lambda t: 2 * PERIODS - 1 - t)):
        anomaly = np.zeros((PERIODS, len(lambdas), n), "float32")
        gaps = np.zeros((PERIODS, n), "int16")
        value = np.full((PERIODS, n), np.nan, "float32")
        for t, recent, gap, last in walk(data, normal, lambdas):
            if t >= PERIODS and place(t) in wanted:
                p = place(t)
                anomaly[p], gaps[p], value[p] = np.nan_to_num(recent), gap, last
        sides += [anomaly, gaps, value]
    return sides


def two_sided_sums(truth, biome, clim, sides):
    """Sums for the fit: n, aa, bb, ab, at, bt, tt per lambda, biome, season, distances."""
    before, gap_b, _, after, gap_a, _ = sides
    lams = before.shape[1]
    out = np.zeros((7, lams, 9, 4, CLASSES, CLASSES))
    size = 9 * CLASSES * CLASSES
    for p in range(PERIODS):
        k = np.nonzero((truth[p] != MISSING) & np.isfinite(clim[p])
                       & ((gap_b[p] > 0) | (gap_a[p] > 0)))[0]
        cell = (biome[k] * CLASSES + GAP_CLASS[gap_b[p, k]]) * CLASSES + GAP_CLASS[gap_a[p, k]]
        t = (truth[p, k] * SCALE - clim[p, k]).astype("float64")
        for i in range(lams):
            a, b = before[p, i, k].astype("float64"), after[p, i, k].astype("float64")
            for j, w in enumerate((np.ones(k.size), a * a, b * b, a * b, a * t, b * t, t * t)):
                out[j, i, :, SEASON[p]] += np.bincount(cell, w, size).reshape(9, CLASSES, CLASSES)
    return out


def _solve(sums):
    n, aa, bb, ab, at, bt, tt = sums
    ridge = 1e-6 * (aa + bb) + 1e-9  # keeps cells with nothing on one side solvable
    det = (aa + ridge) * (bb + ridge) - ab ** 2
    a = ((bb + ridge) * at - ab * bt) / det
    b = ((aa + ridge) * bt - ab * at) / det
    sse = tt - 2 * (a * at + b * bt) + a * a * aa + b * b * bb + 2 * a * b * ab
    return np.stack([a, b]), np.maximum(sse, 0)


def fit_two_sided(sums, lam=None, parent=None, min_count=500):
    """Weights and expected error. Sparse cells use the parent fit, else all biomes together."""
    if lam is None:
        best = int(np.argmin([_solve(sums[:, i])[1].sum() for i in range(sums.shape[1])]))
    else:
        best = LAMBDAS.index(lam)
    s = sums[:, best]
    weights, sse = _solve(s)
    sigma = np.sqrt(sse / np.maximum(s[0], 1))
    if parent is None:
        pooled = s.sum(axis=1, keepdims=True)
        pw, psse = _solve(pooled)
        total = np.sqrt(sse.sum() / max(s[0].sum(), 1))
        thin = pooled[0] < min_count  # nothing to learn from: plain climatology
        pw = np.where(thin, 0, pw)
        ps = np.where(thin, total, np.sqrt(psse / np.maximum(pooled[0], 1)))
    else:
        pw, ps = parent["weights"], parent["sigma2"]
    few = s[0] < min_count
    return dict(lam2=LAMBDAS[best], weights=np.where(few, pw, weights),
                sigma2=np.where(few, ps, sigma))


def predict_two_sided(normal, before, gap_b, after, gap_a, biome, season, par):
    """Filled LAI and its expected error, using observations from either side."""
    cell = (biome, season, GAP_CLASS[gap_b], GAP_CLASS[gap_a])
    a, b = par["weights"][(0, *cell)], par["weights"][(1, *cell)]
    return np.clip(normal + a * before + b * after, 0, 10), par["sigma2"][cell]


# ---------- data ----------
def root(a) -> Path:
    return a.cache / "gapfill"


def file_table(cache):
    table = {}
    for p in cache.glob(f"{PRODUCT}.A*.h{TILE[0]:02d}v{TILE[1]:02d}.*.h5"):
        table[vl.parse_name(p.name)["day"]] = p
    return table


def all_days():
    return [f"{y}{1 + 8 * p:03d}" for y in YEARS for p in range(PERIODS)]


def download(a):
    import earthaccess
    found = earthaccess.search_data(
        short_name=PRODUCT, version=vl.VERSION, temporal=(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31"),
        granule_name=f"{PRODUCT}.A*.h{TILE[0]:02d}v{TILE[1]:02d}.*")
    by_name = {}
    for g in found:
        link = next(u for u in g.data_links(access="external") if u.endswith(".h5"))
        by_name[link.rsplit("/", 1)[-1]] = g
    names = [n for n in vl.newest_per_tile(by_name) if vl.parse_name(n)["day"] in set(all_days())]
    print(f"{len(names)} files")
    vl.fetch({n: by_name[n] for n in names}, a.cache)


def _stack_one(job):
    t, path, out = job
    tile = vl.read_tile(path)
    if abs(tile["scale"] - SCALE) > 1e-6:
        raise ValueError(f"{path}: unexpected scale {tile['scale']}")
    ok = vl.qc_mask(tile["qc"], tile["extra"], **QC) & (tile["lai"] <= vl.LAI_MAX_DN)
    np.load(out, mmap_mode="r+")[t] = np.where(ok, tile["lai"], MISSING)
    return t, float(ok.mean())


def stack(a):
    table, days = file_table(a.cache), all_days()
    absent = [d for d in days if d not in table]
    if absent:
        raise SystemExit(f"Missing files for {absent}; run the download step")
    root(a).mkdir(parents=True, exist_ok=True)
    out = root(a) / "lai.npy"
    np.lib.format.open_memmap(out, "w+", "uint8", (len(days), SIZE, SIZE)).flush()
    with ProcessPoolExecutor(a.workers) as pool:
        valid = dict(pool.map(_stack_one, [(t, table[d], out) for t, d in enumerate(days)]))
    # biome comes from the QC layer; use the last year before the test year
    qc = vl.read_tile(table[f"{TEST_YEAR - 1}185"])["qc"]
    np.save(root(a) / "biome.npy", np.where(qc == vl.QC_NODATA, 0, qc >> 4).astype("uint8"))
    print(f"stacked {len(valid)} periods; mean share of tile with good LAI "
          f"{np.mean(list(valid.values())):.1%}")


def load_rows(folder, row):
    """LAI counts (years, 46, pixels) and biome for vegetated pixels in a strip of rows."""
    biome = np.load(folder / "biome.npy", mmap_mode="r")[row:row + ROWS].ravel()
    keep = np.isin(biome, list(BIOMES))
    lai = np.load(folder / "lai.npy", mmap_mode="r")[:, row:row + ROWS]
    lai = lai.reshape(len(lai), -1)[:, keep]
    return lai.reshape(len(YEARS), PERIODS, -1), biome[keep].astype(int), keep


def hide(lai, target_year, donor, years=YEARS):
    """Lay a donor year's real gaps over the target year and the year before it.

    Returns the usable observations for both years, and the hidden good pixels in the
    target year, which serve as truth.
    """
    y = years.index(target_year)
    gone = lai[years.index(donor)] == MISSING
    used = np.where(gone, MISSING, lai[y - 1:y + 1])
    truth = np.where(gone, lai[y], MISSING)
    return used.reshape(2 * PERIODS, -1), truth


def years_slice(years):
    return slice(YEARS.index(years[0]), YEARS.index(years[-1]) + 1)


# ---------- fit and test ----------
def fit_sums(lai, biome, clim, years, fit_years, donors):
    """Sums needed to fit the anomaly fading, from good pixels hidden in the fit years."""
    shape = (len(LAMBDAS), 9, 4, MAX_GAP + 1)
    out = np.zeros((4,) + shape)  # n, cross, square, target squared
    if not biome.size:
        return out
    for year in fit_years:
        for donor in donors:
            used, truth = hide(lai, year, donor, years)
            for t, recent, gap, _ in walk(used, clim, LAMBDAS):
                if t < PERIODS:
                    continue
                p = t - PERIODS
                k = np.nonzero((truth[p] != MISSING) & (gap > 0) & np.isfinite(clim[p]))[0]
                target = truth[p, k] * SCALE - clim[p, k]
                cell = biome[k] * (MAX_GAP + 1) + gap[k]
                for i in range(len(LAMBDAS)):
                    r = recent[i, k].astype("float64")
                    for j, w in enumerate((np.ones(k.size), target * r, r * r, target ** 2)):
                        out[j, i, :, SEASON[p]] += np.bincount(
                            cell, w, 9 * (MAX_GAP + 1)).reshape(9, -1)
    return out


def _fit_rows(job):
    folder, row = job
    lai, biome, _ = load_rows(folder, row)
    clim = climatology(lai[years_slice(FIT_CLIM)]) if biome.size else None
    return fit_sums(lai, biome, clim, YEARS, FIT_YEARS, FIT_DONORS)


def fit(sums, lam=None):
    """Choose one lambda overall (unless given), then alpha, rho and an error table per biome and season."""
    n, cross, square, target = sums
    fits = [{(b, s): fit_decay(cross[i, b, s, 1:], square[i, b, s, 1:])
             for b in BIOMES for s in range(4)} for i in range(len(LAMBDAS))]
    if lam is None:
        best = int(np.argmax([sum(f[2] for f in per.values()) for per in fits]))
    else:
        best = LAMBDAS.index(lam)
    alpha, rho = np.zeros((9, 4)), np.ones((9, 4))
    for (b, s), (al, rh, _) in fits[best].items():
        alpha[b, s], rho[b, s] = al, rh
    k = np.arange(MAX_GAP + 1)
    factor = alpha[..., None] * rho[..., None] ** k
    sse = target[best] - 2 * factor * cross[best] + factor ** 2 * square[best]
    count = n[best]
    sigma = np.empty_like(sse)
    for b in range(9):
        for s in range(4):
            for g in k:  # widen the group until it holds enough samples
                for c, e in ((count[b, s, g], sse[b, s, g]),
                             (count[b, s, 1:].sum(), sse[b, s, 1:].sum()),
                             (count[..., 1:].sum(), sse[..., 1:].sum())):
                    if c >= 500:
                        break
                sigma[b, s, g] = np.sqrt(e / max(c, 1))
    return dict(lam=LAMBDAS[best], alpha=alpha, rho=rho, sigma=sigma)


def predict(normal, recent, gap, biome, season, par):
    """Filled LAI and its expected error. Without past data this is plain climatology."""
    factor = par["alpha"][biome, season] * par["rho"][biome, season] ** gap
    fill = normal + np.where(gap > 0, factor * np.nan_to_num(recent), 0)
    return np.clip(fill, 0, 10), par["sigma"][biome, season, np.where(gap > 0, gap, MAX_GAP)]


def _test_rows(job):
    folder, row, par = job
    lai, biome, keep = load_rows(folder, row)
    # n, error, squared error, absolute error; per method, biome, period, gap
    out = np.zeros((4, 3, 9, PERIODS, MAX_GAP + 1))
    extra = np.zeros(4)  # hidden pixels, fillable pixels, sum sigma^2, inside 90% range
    clim = climatology(lai[years_slice(TEST_CLIM)]) if biome.size else np.empty((PERIODS, 0), "float32")
    full = np.full((PERIODS, keep.size), np.nan, "float16")
    full[:, keep] = clim
    np.load(folder / "clim.npy", mmap_mode="r+")[:, row:row + ROWS] = full.reshape(PERIODS, -1, SIZE)
    if not biome.size:
        return out, extra
    for donor in TEST_DONORS:
        used, truth = hide(lai, TEST_YEAR, donor)
        for t, recent, gap, last in walk(used, clim, (par["lam"],)):
            if t < PERIODS:
                continue
            p = t - PERIODS
            hidden = truth[p] != MISSING
            k = np.nonzero(hidden & (gap > 0))[0]  # every method can predict here
            real = truth[p, k] * SCALE
            fill, sigma = predict(clim[p, k], recent[0, k], gap[k], biome[k], SEASON[p], par)
            cell = biome[k] * (MAX_GAP + 1) + gap[k]
            for m, guess in enumerate((last[k], clim[p, k], fill)):
                e = (guess - real).astype("float64")
                for j, w in enumerate((np.ones(k.size), e, e * e, np.abs(e))):
                    out[j, m, :, p] += np.bincount(cell, w, 9 * (MAX_GAP + 1)).reshape(9, -1)
            extra += (hidden.sum(), (hidden & np.isfinite(clim[p])).sum(), (sigma ** 2).sum(),
                      (np.abs(fill - real) <= 1.645 * sigma).sum())
    return out, extra


def scores(sums, axis_mask=np.s_[:]):
    n, e, sq, ab = (sums[j][:, axis_mask].reshape(3, -1).sum(axis=1) for j in range(4))
    return dict(n=int(n[0]), rmse=np.sqrt(sq / n), mae=ab / n, bias=e / n)


def evaluate(a):
    folder = root(a)
    rows = range(0, SIZE, ROWS)
    np.lib.format.open_memmap(folder / "clim.npy", "w+", "float16", (PERIODS, SIZE, SIZE)).flush()
    with ProcessPoolExecutor(a.workers) as pool:
        par = fit(sum(pool.map(_fit_rows, [(folder, r) for r in rows])))
        np.savez(folder / "params.npz", **par)
        parts = list(pool.map(_test_rows, [(folder, r, par) for r in rows]))
    sums, extra = sum(p[0] for p in parts), sum(p[1] for p in parts)

    lines, report = [], {}

    def table(title, items):
        lines.extend(["", f"### {title}", "", "| Group | Hidden pixels | " + " | ".join(
            f"{m} RMSE" for m in METHODS) + " |", "|---|---|---|---|---|"])
        for name, mask in items:
            part = sums[(slice(None), slice(None)) + mask]
            n, _, sq, _ = part.reshape(4, 3, -1).sum(axis=2)
            if n[0] < 1000:
                continue
            r = np.sqrt(sq / n)
            report[f"{title}: {name}"] = dict(n=int(n[0]), rmse=r.round(4).tolist())
            lines.append(f"| {name} | {int(n[0]):,} | " + " | ".join(f"{x:.3f}" for x in r) + " |")

    every = slice(None)
    n, e, sq, ab = sums.reshape(4, 3, -1).sum(axis=2)
    lines += ["| Method | RMSE | Mean abs. error | Bias |", "|---|---|---|---|"]
    for i, m in enumerate(METHODS):
        lines.append(f"| {m} | {np.sqrt(sq[i] / n[i]):.3f} | {ab[i] / n[i]:.3f} | {e[i] / n[i]:+.3f} |")
        report[m] = dict(rmse=float(np.sqrt(sq[i] / n[i])), mae=ab[i] / n[i], bias=e[i] / n[i])
    table("By periods since last observation",
          [(f"{lo}" if lo == hi else f"{lo}-{hi}", (every, every, slice(lo, hi + 1)))
           for lo, hi in GAP_BINS])
    table("By biome", [(name, (b, every, every)) for b, name in BIOMES.items()])
    table("By season", [(name, (every, np.nonzero(SEASON == s)[0], every))
                        for s, name in enumerate(SEASONS)])

    per_date = np.sqrt(sums[2].sum(axis=(1, 3)) / np.maximum(sums[0].sum(axis=(1, 3)), 1))
    wins = [int((per_date[2] < per_date[i]).sum()) for i in (0, 1)]
    report["periods won vs last value, climatology"] = wins
    lines += ["", f"Test pixels: {int(n[0]):,}. The method beats last value in {wins[0]} and "
              f"climatology in {wins[1]} of {PERIODS} periods.",
              f"Hidden pixels it could fill: {extra[1] / extra[0]:.2%}.",
              f"Predicted error {np.sqrt(extra[2] / n[0]):.3f} against actual "
              f"{np.sqrt(sq[2] / n[2]):.3f}; {extra[3] / n[0]:.1%} of values inside the 90% range.",
              "", f"Anomaly memory (lambda) {par['lam']}. Fitted alpha / rho:", "",
              "| Biome | " + " | ".join(SEASONS) + " |", "|---|---|---|---|---|"]
    for b, name in BIOMES.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{par['alpha'][b, s]:.2f} / {par['rho'][b, s]:.2f}" for s in range(4)) + " |")
    text = "\n".join(lines)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gapfill_test.md").write_text("# Gap-fill test, 2025, tile h11v05, NOAA-20\n\n"
                                           + text + "\n", encoding="utf-8")
    (a.out / "gapfill_test.json").write_text(json.dumps(report, indent=1))
    np.savez(folder / "test_sums.npz", sums=sums, extra=extra)
    print(text)


# ---------- filled product ----------
def _fill_rows(job):
    folder, row, par, year, period = job
    lai, biome, keep = load_rows(folder, row)
    out = np.full((4, keep.size), np.nan, "float32")  # LAI, method, gap, sigma
    if biome.size:
        clim = np.load(folder / "clim.npy", mmap_mode="r")[:, row:row + ROWS]
        clim = clim.reshape(PERIODS, -1)[:, keep].astype("float32")
        y = YEARS.index(year)
        obs = lai[y - 1:y + 1].reshape(2 * PERIODS, -1)[:PERIODS + period + 1]
        for t, recent, gap, _ in walk(obs, clim, (par["lam"],)):
            pass  # keep the state from just before the requested period
        fill, sigma = predict(clim[period], recent[0], gap, biome, SEASON[period], par)
        seen = obs[-1] != MISSING
        value = np.where(seen, obs[-1] * SCALE, fill)
        method = np.where(seen, 0, np.where(np.isnan(fill), np.nan, np.where(gap > 0, 1, 2)))
        out[:, keep] = (value, method, np.where(seen, 0, gap), np.where(seen, np.nan, sigma))
    return out.reshape(4, -1, SIZE)


def fill(a):
    if a.date.year != TEST_YEAR:
        raise SystemExit(f"The prototype climatology only supports dates in {TEST_YEAR}")
    folder = root(a)
    par = {k: v if v.ndim else float(v) for k, v in np.load(folder / "params.npz").items()}
    start, _ = vl.period_for(a.date)
    period = (start - dt.date(start.year, 1, 1)).days // 8
    with ProcessPoolExecutor(a.workers) as pool:
        data = np.concatenate(list(pool.map(
            _fill_rows, [(folder, r, par, start.year, period) for r in range(0, SIZE, ROWS)])), axis=1)
    a.out.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", height=SIZE, width=SIZE, count=1, crs=vl.SINU, tiled=True,
                   transform=vl.tile_transform(*TILE, SIZE))
    specs = (("lai", "float32", vl.NODATA), ("method", "uint8", 255),
             ("gap", "uint8", 255), ("sigma", "float32", vl.NODATA))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for band, (name, dtype, nodata) in zip(data, specs):
            work = Path(tmp) / f"{name}.tif"
            with rasterio.open(work, "w", dtype=dtype, nodata=nodata, **profile) as dst:
                dst.write(np.where(np.isfinite(band), band, nodata).astype(dtype), 1)
                dst.update_tags(PERIOD_START=str(start), METHOD="0 observed, 1 climatology + "
                                "anomaly, 2 climatology only")
            path = a.out / f"gapfill_{start:%Y%m%d}_h{TILE[0]:02d}v{TILE[1]:02d}_{name}.tif"
            vl.to_cog(work, path, dtype)
            print("wrote", path)
    land = np.isfinite(data[1])
    shares = [float((data[1][land] == m).mean()) for m in range(3)]
    print(f"{start}: observed {shares[0]:.1%}, anomaly fill {shares[1]:.1%}, "
          f"climatology only {shares[2]:.1%}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("download", "stack", "evaluate", "fill"))
    p.add_argument("--date", type=dt.date.fromisoformat)
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 2)))
    a = p.parse_args(argv)
    if a.step == "fill" and a.date is None:
        p.error("fill needs --date")
    dict(download=download, stack=stack, evaluate=evaluate, fill=fill)[a.step](a)


if __name__ == "__main__":
    main()
