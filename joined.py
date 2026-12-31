"""One LAI record from MODIS, Suomi NPP and NOAA-20, on the scale of NOAA-20.

Used by pipeline.py for runs planned with --join. Such a run downloads nothing: it reads three
finished runs (MODIS, Suomi NPP, NOAA-20) that still have the MODIS downloads.

    match     per tile: compare the satellites on the pixels and dates they share
    adjust    all tiles: turn that into adjustments (quantile matching by biome and season)

After that, process stacks the adjusted record and the other steps run as usual.

MODIS is adjusted to Suomi NPP on 2012-2022 and Suomi NPP to NOAA-20 on 2018-2021; the two are
applied one after the other, because MODIS and NOAA-20 share few good years. Each tile has its
own fit, topped up with data from all tiles where it has little. Between tile centres the
adjustments are blended, so tile edges don't show.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

import gapfill as gf
import pipeline as pl
import viirs_lai as vl

RUNS = ("modis", "snpp", "noaa20")
STARTS = {"snpp": 2012, "noaa20": 2018}   # first year of each VIIRS satellite in the record
FIT_YEARS = {"terra": (2012, 2022), "aqua": (2012, 2022), "snpp": (2018, 2021)}
CHECK_YEARS = {"terra": (2012, 2013), "aqua": (2012, 2013), "snpp": (2018, 2019)}
PAIRS = tuple(FIT_YEARS)                  # satellites to adjust
PREFIX = {"MOD15A2H": "terra", "MYD15A2H": "aqua", "VNP15A2H": "snpp", "VJ115A2H": "noaa20"}
CODES = {"terra": 1, "aqua": 2, "snpp": 4, "noaa20": 5}  # terra + aqua = 3
SOURCE_TEXT = ("Satellite of observed values: 0 none (filled), 1 Terra, 2 Aqua, 3 Terra + Aqua, "
               "4 Suomi NPP, 5 NOAA-20")
GROUPS, LEVELS = 36, 101                  # biome * 4 + season; stored counts 0-100
LAI = np.arange(LEVELS) * gf.SCALE
ROW_STEP = 6                              # match on every 6th row
ENOUGH = 500                              # matched values a group needs
TOP_UP = 2000                             # values' worth of all-tile data added to each fit


def satellite(name) -> str:
    return PREFIX[name.split(".")[0]]


def sources(run):
    return {k: pl.Run(run.cfg["join"][k]) for k in RUNS}


def check_sources(runs):
    for k, r in runs.items():
        ok = r.cfg["sensors"] == ["aqua", "terra"] if k == "modis" else r.cfg["sensors"] == [k]
        if r.joined or not ok:
            want = "terra and aqua" if k == "modis" else k
            raise SystemExit(f"{r.dir}: expected a run of {want}, found {', '.join(r.cfg['sensors'])}")


def season_of_day(day) -> int:
    return int(gf.SEASON[(int(day[4:]) - 1) // 8])


def groups_of(folder, day):
    """Biome and season of each pixel as one number; 0-3 (no vegetation) is never adjusted."""
    biome = np.load(folder / "biome.npy")
    return (np.where(np.isin(biome, list(gf.BIOMES)), biome, 0) * 4 + season_of_day(day)).astype("uint8")


# ---------- match ----------
def choose_files(run, files):
    """{day: [file names]}: NOAA-20 where it exists, then Suomi NPP, then MODIS."""
    start, first, last = run.cfg["join"]["starts"], run.clim_years[0], f"{run.last_day:%Y%j}"
    end = FIT_YEARS["terra"][1]  # MODIS drifts after this
    out = {}
    for day in sorted(set().union(*files.values())):
        year = int(day[:4])
        if year < first or day > last:
            continue
        for k in ("noaa20", "snpp"):
            if year >= start[k] and day in files[k]:
                out[day] = files[k][day]
                break
        else:
            if day in files["modis"] and year <= end:
                out[day] = files["modis"][day]
    return out


def stacked_period(folder, day):
    return np.load(folder / f"lai_{day[:4]}.npy", mmap_mode="r")[(int(day[4:]) - 1) // 8]


def read_masked(path, qc):
    """(counts with 255 for missing, merge class) after the quality filters."""
    t = vl.read_tile(path)
    if abs(t["scale"] - gf.SCALE) > 1e-6 or t["lai"].shape != (pl.SIZE, pl.SIZE):
        raise ValueError(f"{path}: unexpected scale or size")
    ok = vl.qc_mask(t["qc"], t["extra"], **qc) & (t["lai"] <= vl.LAI_MAX_DN)
    return (np.where(ok, t["lai"], pl.MISSING).astype("uint8"),
            np.where(ok, vl.merge_rank(t["qc"] & 0b111), pl.MISSING))


def _match_day(job):
    """Histograms of both satellites' values where both have data: {satellite: (2, 36, 101)}."""
    day, folder, paths, qc, snpp, noaa20 = job
    rows = slice(ROW_STEP // 2, None, ROW_STEP)
    group = groups_of(folder, day)[rows].astype(int)
    ref = stacked_period(snpp, day)[rows]
    pairs = {satellite(p.name): (read_masked(p, qc)[0][rows], ref) for p in paths}
    if noaa20 is not None:
        pairs["snpp"] = ref, stacked_period(noaa20, day)[rows]
    out = {}
    for s, (x, y) in pairs.items():
        ok = (x != pl.MISSING) & (y != pl.MISSING) & (group >= 4)
        out[s] = np.stack([np.bincount(group[ok] * LEVELS + v[ok], minlength=GROUPS * LEVELS)
                           .reshape(GROUPS, LEVELS) for v in (x, y)])
    return day, out


def match(run, tile, a):
    runs = sources(run)
    check_sources(runs)
    files = {}
    for k, r in runs.items():
        files[k] = r.files(tile)
        if not files[k] or (k != "modis" and r.to_stack(tile, files[k])):
            raise SystemExit(f"{r.dir} has not finished downloading and processing this tile")
    chosen = choose_files(run, files)
    within = lambda day, s: FIT_YEARS[s][0] <= int(day[:4]) <= FIT_YEARS[s][1]
    modis = {d: n for d, n in files["modis"].items() if within(d, "terra") and d in files["snpp"]}
    pairs = {d: files["noaa20"][d] for d in files["snpp"] if within(d, "snpp") and d in files["noaa20"]}
    needed = {n for names in modis.values() for n in names} | {
        n for names in chosen.values() for n in names if satellite(n) in ("terra", "aqua")}
    absent = [n for n in needed if not (runs["modis"].raw(tile) / n).exists()]
    if absent:
        raise SystemExit(f"{len(absent)} MODIS files are no longer in {runs['modis'].raw(tile)}, e.g. "
                         f"{absent[0]}. Rerun the MODIS run with --keep-raw")

    folder = run.tile_dir(tile)
    biome = np.load(runs["modis"].tile_dir(tile) / "biome.npy")
    pl.save(folder / "biome.npy", lambda f: np.save(f, biome))
    signature = dict(modis=modis, noaa20=pairs, snpp={d: files["snpp"][d] for d in {**modis, **pairs}},
                     keys=[r.stack_key for r in runs.values()], check=CHECK_YEARS,
                     land_cover=pl.load_json(runs["modis"].tile_dir(tile) / "land_cover.json"))
    signature = json.loads(json.dumps(signature, sort_keys=True))
    if pl.load_json(folder / "match.json") != signature:
        jobs = [(d, folder, [runs["modis"].raw(tile) / n for n in modis.get(d, [])],
                 runs["modis"].cfg["qc"], runs["snpp"].tile_dir(tile),
                 runs["noaa20"].tile_dir(tile) if d in pairs else None)
                for d in sorted({**modis, **pairs})]
        both = {k: np.zeros((len(PAIRS), 2, GROUPS, LEVELS), "int64") for k in ("fit", "check")}
        for day, found in pl.run_jobs(_match_day, jobs, a.workers):
            for s, h in found.items():
                both["fit"][PAIRS.index(s)] += h
                if CHECK_YEARS[s][0] <= int(day[:4]) <= CHECK_YEARS[s][1]:
                    both["check"][PAIRS.index(s)] += h
        pl.save(folder / "match.npz", lambda f: np.savez_compressed(f, **both))
        pl.save_json(folder / "match.json", signature)
        print(f"matched {len(jobs)} periods")
    pl.save_json(folder / "files.json", chosen)  # written last: marks the step done
    print(f"{len(chosen)} periods in the joined record")


# ---------- adjust ----------
def match_table(hist):
    """LAI for each stored count, per group, that gives x the distribution of y."""
    table = np.tile(LAI, (GROUPS, 1))
    n = hist[0].sum(axis=1)
    edges = np.arange(LEVELS + 1) - 0.5
    for i in np.nonzero(n >= ENOUGH)[0]:
        cx, cy = (h[i].cumsum() / h[i].sum() for h in hist)
        rank = cx - hist[0][i] / n[i] / 2  # middle of each step
        up = np.r_[0, cy]
        keep = np.r_[True, np.diff(up) > 0]
        table[i] = np.clip(np.interp(rank, up[keep], edges[keep]), 0, LEVELS - 1) * gf.SCALE
    return table


def fit_tables(own, pooled):
    """LAI by (satellite, group, count) for one tile: on the NOAA-20 scale, and from one step only."""
    n = pooled[:, 0].sum(axis=2)[:, None, :, None]
    single = np.stack([match_table(h) for h in own + pooled * (TOP_UP / np.maximum(n, TOP_UP))])
    chained, to_noaa20 = single.copy(), single[PAIRS.index("snpp")]
    for i in (PAIRS.index("terra"), PAIRS.index("aqua")):
        chained[i] = np.stack([np.interp(single[i][g], LAI, to_noaa20[g]) for g in range(GROUPS)])
    return chained, single


def steps_left(hist, table, least=2500):
    """Mean difference by group after adjustment, NaN where there are few matches."""
    n = hist[0].sum(axis=1)
    diff = (hist[1] * LAI).sum(axis=1) - (hist[0] * table).sum(axis=1)
    return np.where(n >= least, diff / np.maximum(n, 1), np.nan)


def adjust(run, a):
    missing = [i for i, t in enumerate(run.tiles) if not (run.tile_dir(t) / "match.npz").exists()]
    if missing:
        raise SystemExit(f"Tiles not matched yet: {pl.compact(missing)}")
    fit, check = [], []
    for t in run.tiles:
        with np.load(run.tile_dir(t) / "match.npz") as z:
            fit.append(z["fit"])
            check.append(z["check"])
    pooled = sum(fit)
    if not (pooled[:, 0].sum(axis=(1, 2)) > 0).all():
        raise SystemExit("A satellite pair has no matched data at all; check the three runs")
    tables, lines = [], [
        "# Steps left between satellites after adjustment", "",
        "LAI difference on matched pixels, by land cover and season, beside each join: MODIS against "
        "Suomi NPP in 2012-2013, Suomi NPP against NOAA-20 in 2018-2019. Uses each tile's own fit, "
        "before blending between tiles.", "",
        "| Tile | Satellite | Mean before | Mean after | Worst group after | Over 0.1 before | after |",
        "|---|---|---|---|---|---|---|"]
    for t, own, seen in zip(run.tiles, fit, check):
        chained, single = fit_tables(own, pooled)
        tables.append(chained)
        for i, s in enumerate(PAIRS):
            before, after = steps_left(seen[i], np.tile(LAI, (GROUPS, 1))), steps_left(seen[i], single[i])
            use = np.isfinite(after)
            if not use.any():
                lines.append(f"| h{t[0]:02d}v{t[1]:02d} | {s} | too little data | | | | |")
                continue
            w = seen[i][0].sum(axis=1) * use
            g = np.nanargmax(np.abs(after))
            lines.append(
                f"| h{t[0]:02d}v{t[1]:02d} | {s} | {np.nansum(before * w) / w.sum():+.3f} | "
                f"{np.nansum(after * w) / w.sum():+.3f} | {after[g]:+.2f} ({gf.BIOMES[g // 4]}, "
                f"{gf.SEASONS[g % 4]}) | {(np.abs(before[use]) > 0.1).sum()} of {use.sum()} | "
                f"{(np.abs(after[use]) > 0.1).sum()} |")
    tables = np.stack(tables).astype("float32")
    pl.save(run.dir / "adjust.npz", lambda f: np.savez_compressed(f, tables=tables, tiles=run.tiles))
    pl.save(run.dir / "adjust_report.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))
    # a new digest makes every tile restack
    pl.save_json(run.dir / "adjust.json", hashlib.sha256(tables.tobytes()).hexdigest()[:16])
    print("\n".join(lines))


# ---------- stack ----------
def stack_key(run) -> str:
    return json.dumps(["joined", 1, pl.load_json(run.dir / "adjust.json"),
                       [r.stack_key for r in sources(run).values()]])


def nearby_tables(run, tile):
    """{(column offset, row offset): tables} for this tile and its neighbours in the run."""
    with np.load(run.dir / "adjust.npz") as z:
        found = {tuple(t): x for t, x in zip(z["tiles"].tolist(), z["tables"])}
    if set(found) != set(run.tiles):
        raise SystemExit("The tile list has changed; run the adjust step again")
    return {(i, j): found[tile[0] + i, tile[1] + j] for i in (-1, 0, 1) for j in (-1, 0, 1)
            if (tile[0] + i, tile[1] + j) in found}


def apply_tables(x, group, tables, s):
    """Adjusted LAI for stored counts, blended linearly between tile centres; NaN if missing."""
    size, half, i = x.shape[0], x.shape[0] // 2, PAIRS.index(s)
    out = np.full(x.shape, np.nan, "float32")
    away = np.abs((np.arange(size) + 0.5) / size - 0.5).astype("float32")  # 0 centre, 0.5 edge
    seen = x != pl.MISSING
    for side_r, r in ((-1, slice(0, half)), (1, slice(half, size))):
        for side_c, c in ((-1, slice(0, half)), (1, slice(half, size))):
            count, g, ok = np.minimum(x[r, c], LEVELS - 1), group[r, c], seen[r, c]
            total = weight = 0
            for dr, wr in ((0, 1 - away[r]), (side_r, away[r])):
                for dc, wc in ((0, 1 - away[c]), (side_c, away[c])):
                    if (dc, dr) in tables:  # the same tiles are found from either side of an edge
                        w = wr[:, None] * wc
                        total, weight = total + w * tables[dc, dr][i][g, count], weight + w
            out[r, c] = np.where(ok, total / weight, np.nan)
    return out


def to_counts(lai, day):
    """Stored counts, rounded up or down at random so that small adjustments survive on average.

    Counts are steps of 0.1 LAI, so plain rounding would drop any adjustment below 0.05.
    The random numbers depend only on the date, so results are repeatable.
    """
    u = np.random.default_rng(int(day)).random(lai.shape, "float32")
    ok = np.isfinite(lai)
    n = np.floor(np.where(ok, lai, 0) / np.float32(gf.SCALE) + u).clip(0, LEVELS - 1)
    return np.where(ok, n, pl.MISSING).astype("uint8")


def _stack_day(job):
    """(day, counts, source codes or None) for one period of the joined record."""
    day, names, folder, tables, folders, raw, qc = job
    kinds = {satellite(n) for n in names}
    if kinds == {"noaa20"}:
        return day, np.array(stacked_period(folders["noaa20"], day)), None
    group = groups_of(folder, day)
    if kinds == {"snpp"}:
        x = np.array(stacked_period(folders["snpp"], day))
        return day, to_counts(apply_tables(x, group, tables, "snpp"), day), None
    shape = (pl.SIZE, pl.SIZE)
    best = np.full(shape, pl.MISSING, "uint8")
    total, count, source = np.zeros(shape, "float32"), np.zeros(shape, "uint8"), np.zeros(shape, "uint8")
    for n in names:  # merged as pipeline._stack_day does, but adjusted first
        x, cls = read_masked(raw / n, qc)
        lai = np.nan_to_num(apply_tables(x, group, tables, satellite(n)))
        better, tie = cls < best, (cls == best) & (x != pl.MISSING)
        total = np.where(better, lai, total + np.where(tie, lai, 0))
        count = np.where(better, 1, count + tie).astype("uint8")
        source = np.where(better, CODES[satellite(n)], source + tie * CODES[satellite(n)]).astype("uint8")
        best = np.minimum(best, cls).astype("uint8")
    mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return day, to_counts(mean, day), source


def stack_jobs(run, tile, todo):
    if not (run.dir / "adjust.npz").exists():
        raise SystemExit("adjust.npz is missing; run the adjust step first")
    runs = sources(run)
    tables, folders = nearby_tables(run, tile), {k: r.tile_dir(tile) for k, r in runs.items()}
    for day, names in todo.items():
        yield (day, names, run.tile_dir(tile), tables, folders, runs["modis"].raw(tile),
               runs["modis"].cfg["qc"])


def source_layer(run, tile, day):
    """Source codes for one period: a number, or an array where MODIS was used."""
    names = run.files(tile).get(day)
    if not names:
        return 0
    s = satellite(names[0])
    if s in ("snpp", "noaa20"):
        return CODES[s]
    return np.load(run.tile_dir(tile) / f"source_{day[:4]}.npy", mmap_mode="r")[(int(day[4:]) - 1) // 8]
