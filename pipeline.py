"""Download, gap-fill and merge every VIIRS or MODIS LAI tile in a bounding box.

Built for clusters: each step is a separate command that works on one tile (or one date), so
a scheduler can run many at once. Steps can be rerun safely; finished work is skipped.

    plan      choose the tiles and save the settings            needs internet
    download  fetch one tile's files                            needs internet + Earthdata login
    process   stack one tile, build its climatology             no internet
    fit       fit the anomaly fading from all tiles together
    fill      fill one tile for every requested date
    merge     mosaic and reproject one date to COGs
    smooth    optional: one more COG per date, smoothed over time
    status    list what is unfinished
    all       run everything in order on one machine

Runs planned with --join combine finished MODIS, Suomi NPP and NOAA-20 runs into one record.
They use match (per tile) and adjust (all tiles) in place of download; see joined.py.

    python pipeline.py plan --run RUN --bbox -180 0 0 90 --sensors noaa20 \\
        --clim-years 2018 2024 --dates 2025-07-04
    python pipeline.py download --run RUN --index 0
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from rasterio.warp import Resampling, reproject

import gapfill as gf
import viirs_lai as vl

LAND_COVER = "MCD12Q1"  # MODIS LAI files carry no biome, unlike VIIRS
SIZE, PERIODS, MISSING = 2400, gf.PERIODS, gf.MISSING
ROWS = 120          # tile rows per task
SMOOTH_REACH = 2    # periods averaged on either side for the smoothed map
SMOOTH_TEXT = ("Gap-filled LAI smoothed over 5 periods without the highest and lowest, as "
               "departures from normal (m2/m2)")
LOOK_AHEAD = 10     # periods of later data that a two-sided fill can use
BANDS = 18          # tile rows (v), each 10 degrees of latitude
MIN_CELL = 5000     # samples a biome/season needs in a latitude band before it is fitted alone
MIN_PERIODS = 6     # periods with data a pixel needs; low enough for short Arctic summers
METHODS = "0 observed, 1 climatology + anomaly, 2 climatology only, 3 vegetated but not filled"
GAP_TEXT = {False: "8-day periods since the last observation",
            True: "8-day periods to the nearest observation, before or after"}


# ---------- small helpers ----------
def default_workers() -> int:
    """CPUs this job may use, not all CPUs on the node."""
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return max(1, (os.cpu_count() or 2) - 2)


def run_jobs(func, jobs, workers):
    if workers == 1:
        yield from map(func, jobs)
        return
    # 'spawn' is safe on every platform; 'fork' can hang once threads have been used
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        yield from pool.map(func, jobs)


def save(path: Path, write):
    """Write to a temporary name first, so a killed job never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    save(path, lambda f: f.write(json.dumps(obj, indent=1).encode()))


def load_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def compact(indices) -> str:
    """[0,1,2,5] -> '0-2,5', the form sbatch --array expects."""
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)


# ---------- run folder ----------
class Run:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.cfg = load_json(self.dir / "config.json")
        if self.cfg is None:
            raise SystemExit(f"No config.json in {folder}; run the plan step first")
        self.tiles = [tuple(t) for t in self.cfg["tiles"]]
        self.dates = [dt.date.fromisoformat(d) for d in self.cfg["dates"]]
        first, last = self.cfg["clim_years"]
        self.clim_years = list(range(first, last + 1))
        self.two_sided = self.cfg.get("two_sided", False)
        self.last_day = max([dt.date(last, 12, 31)] + [vl.period_for(d)[1] for d in self.dates])
        if self.two_sided:  # also fetch what follows the last date; later data adds nothing
            self.last_day = max(self.last_day, max(self.dates) + dt.timedelta(days=8 * LOOK_AHEAD))
        self.years = list(range(first, self.last_day.year + 1))

    @property
    def joined(self):
        return "join" in self.cfg

    @property
    def family(self):
        return "joined" if self.joined else vl.family_of(self.cfg["sensors"])

    def composite_path(self, date, layer):
        return self.dir / "composites" / f"{self.family}_lai_filled_{date:%Y%m%d}_{layer}.tif"

    def raw(self, tile):
        return self.dir / "raw" / "h{:02d}v{:02d}".format(*tile)

    def tile_dir(self, tile):
        return self.dir / "tiles" / "h{:02d}v{:02d}".format(*tile)

    def filled(self, tile, date):
        return self.dir / "filled" / f"{date:%Y%j}" / "h{:02d}v{:02d}.npz".format(*tile)

    @property
    def stack_key(self):
        """Settings that change the stacked data; a different key forces a restack."""
        if self.joined:
            import joined
            return joined.stack_key(self)
        key = [self.cfg["qc"], self.cfg["sensors"]]
        if len(self.cfg["sensors"]) > 1:  # an earlier merging rule read low in dense vegetation
            key.append("main algorithm averaged")
        return json.dumps(key, sort_keys=True)

    def files(self, tile):
        """{day: [file names]} found by the download step, or None."""
        return load_json(self.tile_dir(tile) / "files.json")

    def stacked(self, tile):
        rec = load_json(self.tile_dir(tile) / "stacked.json", {})
        return rec["days"] if rec.get("key") == self.stack_key else {}

    def to_stack(self, tile, files):
        done = self.stacked(tile)
        return {d: n for d, n in files.items() if done.get(d) != n}

    def clim_signature(self, tile, files):
        years = {str(y) for y in self.clim_years}
        # MODIS only, so that existing VIIRS runs keep their finished climatologies
        extra = {"land_cover": load_json(self.tile_dir(tile) / "land_cover.json")} \
            if self.family == "modis" else {}
        if self.two_sided:  # needs its own fitting sums
            extra["two_sided"] = True
        return dict(extra, key=self.stack_key, years=self.cfg["clim_years"],
                    max_interp=self.cfg["max_interp"],
                    files={d: n for d, n in files.items() if d[:4] in years})

    def fit_setup(self):
        """Hold out the last two climatology years to fit on; borrow gaps from earlier ones."""
        y = self.clim_years
        return y[:-2], y[-2:], [y[1], y[min(3, len(y) - 3)]]


def period_index(date) -> int:
    return (date - dt.date(date.year, 1, 1)).days // 8


# ---------- plan ----------
def read_tile_list(path):
    """Tile names such as h11v05, one per line; # starts a comment."""
    names = [line.split("#")[0].strip() for line in path.read_text().splitlines()]
    bad = [n for n in names if n and not re.fullmatch(r"h\d\dv\d\d", n)]
    if bad:
        raise SystemExit(f"{path}: not a tile name: {bad[0]}")
    return {(int(n[1:3]), int(n[4:])) for n in names if n}


def plan(a):
    if not a.join:
        if not (a.bbox and a.clim_years):
            raise SystemExit("--bbox and --clim-years are required")
        qc = vl.qc_from_args(a)  # also rejects mixed sensors
    a.clim_years = a.clim_years or [2000, 2025]
    if a.clim_years[1] - a.clim_years[0] < 4:
        raise SystemExit("--clim-years must span at least 5 years")
    dates = [dt.date.fromisoformat(d) for d in a.dates or []]
    if a.date_range:
        start, end = map(dt.date.fromisoformat, a.date_range)
        while start <= end:
            dates.append(start)
            start += dt.timedelta(days=1)
    dates = sorted({vl.period_for(d)[0] for d in dates})
    if not dates:
        raise SystemExit("Give --dates or --date-range")
    if dates[0].year < a.clim_years[0]:
        raise SystemExit("Dates to fill can't be earlier than the first climatology year")
    if dates[0].year <= a.clim_years[1] and not a.two_sided:
        print("NOTE: some dates fall inside the climatology years, so the normal for those "
              "dates includes later data. Fine for retrospective use, not for testing.")
    if a.join:
        return plan_joined(a, dates)
    grid = vl.make_grid(a.bbox, a.res)
    tiles = set()
    # July has every land tile; tiles in polar darkness are absent in winter
    july = vl.period_for(dt.date(a.clim_years[1], 7, 4))[0]
    for sensor in a.sensors:
        for name in vl.search(vl.SENSORS[sensor], a.bbox, july, grid):
            i = vl.parse_name(name)
            tiles.add((i["h"], i["v"]))
    if not tiles:
        raise SystemExit("No tiles found for that box")
    if a.tiles:
        wanted = read_tile_list(a.tiles)
        absent = ["h{:02d}v{:02d}".format(*t) for t in sorted(wanted - tiles)]
        if absent or not wanted:
            raise SystemExit(f"{a.tiles}: " + (f"no data in the box for {', '.join(absent)}"
                                               if absent else "lists no tiles"))
        tiles = wanted
    save_plan(a, dates, tiles, sensors=sorted(a.sensors), qc=qc)


def plan_joined(a, dates):
    """A run made from three finished ones: no search, and the NOAA-20 run's area by default."""
    import joined
    runs = dict(zip(joined.RUNS, map(Run, a.join)))
    joined.check_sources(runs)
    tiles = set(runs["noaa20"].tiles)
    if a.tiles:
        tiles = read_tile_list(a.tiles)
    for r in runs.values():
        if tiles - set(r.tiles):
            absent = ", ".join("h{:02d}v{:02d}".format(*t) for t in sorted(tiles - set(r.tiles)))
            raise SystemExit(f"{r.dir} does not have {absent}; use --tiles to leave them out")
    a.bbox = a.bbox or runs["noaa20"].cfg["bbox"]
    save_plan(a, dates, tiles, sensors=["terra", "aqua", "snpp", "noaa20"],
              qc={k: r.cfg["qc"] for k, r in runs.items()},
              join=dict({k: str(r.dir.resolve()) for k, r in runs.items()}, starts=joined.STARTS))


def save_plan(a, dates, tiles, **more):
    grid = vl.make_grid(a.bbox, a.res)
    a.run.mkdir(parents=True, exist_ok=True)
    save_json(a.run / "config.json", dict(
        bbox=a.bbox, res=a.res, resampling=a.resampling,
        clim_years=a.clim_years, dates=[str(d) for d in dates],
        max_interp=a.max_interp, tiles=sorted(tiles, key=lambda t: (t[1], t[0])),
        **more, **({"two_sided": True} if a.two_sided else {})))
    # read by slurm/submit.sh
    save(a.run / "counts.txt", lambda f: f.write(f"{len(tiles)} {len(dates)}\n".encode()))
    print(f"{len(tiles)} tiles, {len(dates)} dates; output grid {grid[1]} x {grid[2]}")
    print(f"settings saved in {a.run / 'config.json'}")


# ---------- download ----------
def find_files(run, tile):
    """Search NASA's catalogue for one tile. Returns ({day: [names]}, {name: granule})."""
    import earthaccess
    last = run.last_day
    granules = {}
    for sensor in run.cfg["sensors"]:
        product = vl.SENSORS[sensor]
        for g in earthaccess.search_data(
                short_name=product, version=vl.version_of(product),
                temporal=(f"{run.years[0]}-01-01", last.isoformat()),
                granule_name="{}.A*.h{:02d}v{:02d}.*".format(product, *tile)):
            granules[vl.data_link(g).rsplit("/", 1)[-1]] = g
    days = {}
    for name in vl.newest_per_tile(granules):
        day = vl.parse_name(name)["day"]
        if run.years[0] <= int(day[:4]) and dt.datetime.strptime(day, "%Y%j").date() <= last:
            days.setdefault(day, []).append(name)
    return days, granules


def find_land_cover(run, tile):
    """Newest land-cover map inside the climatology years, so tests see no later data."""
    import earthaccess
    first, last = run.clim_years[0], run.clim_years[-1]
    granules = {vl.data_link(g).rsplit("/", 1)[-1]: g for g in earthaccess.search_data(
        short_name=LAND_COVER, version=vl.MODIS_VERSION,
        temporal=(f"{first}-01-01", f"{last}-12-31"),
        granule_name="{}.A*.h{:02d}v{:02d}.*".format(LAND_COVER, *tile))}
    names = [n for n in vl.newest_per_tile(granules)
             if first <= int(vl.parse_name(n)["day"][:4]) <= last]
    if not names:
        raise SystemExit(f"No {LAND_COVER} land cover for this tile in {first}-{last}")
    name = max(names, key=lambda n: vl.parse_name(n)["day"])
    return name, granules[name]


def read_land_cover(path):
    """LAI biome classes; LC_Type3 uses the same numbers as the VIIRS biome bits."""
    (classes, _), = vl.read_hdf4(path, ("LC_Type3",))
    return np.where(classes == MISSING, 0, classes).astype("uint8")


def is_land_cover(path) -> bool:
    try:
        return read_land_cover(path).shape == (SIZE, SIZE)
    except OSError:
        return False


def get_land_cover(run, tile):
    folder = run.tile_dir(tile)
    name, granule = find_land_cover(run, tile)
    if load_json(folder / "land_cover.json") == name and (folder / "biome.npy").exists():
        return
    path, = vl.fetch({name: granule}, run.raw(tile), is_land_cover)
    biome = read_land_cover(path)
    save(folder / "biome.npy", lambda f: np.save(f, biome))
    save_json(folder / "land_cover.json", name)
    print(f"land cover from {name}")


def download(run, tile, a):
    if run.joined:
        raise SystemExit("A joined run downloads nothing; use the match step")
    if run.family == "modis":
        get_land_cover(run, tile)
    days, granules = find_files(run, tile)
    todo = [n for names in run.to_stack(tile, days).values() for n in names]
    print(f"{sum(map(len, days.values()))} files listed, {len(todo)} still needed")
    for attempt in range(1, 4):
        if not todo:
            break
        try:
            vl.fetch({n: granules[n] for n in todo}, run.raw(tile))
            break
        except (Exception, SystemExit) as err:  # fetch keeps good files, so a retry is cheap
            if attempt == 3:
                raise
            print(f"attempt {attempt} failed ({err}); retrying in {30 * attempt} s")
            time.sleep(30 * attempt)
    save_json(run.tile_dir(tile) / "files.json", days)  # written last: marks the step done


# ---------- process ----------
def _stack_day(job):
    """One period: QC-mask each sensor, then merge them as viirs_lai.combine does."""
    day, paths, qc = job
    best = np.full((SIZE, SIZE), MISSING, "uint8")
    total, count = np.zeros((SIZE, SIZE), "uint16"), np.zeros((SIZE, SIZE), "uint8")
    for path in paths:
        t = vl.read_tile(path)
        if abs(t["scale"] - gf.SCALE) > 1e-6 or t["lai"].shape != best.shape:
            raise ValueError(f"{path}: unexpected scale or size")
        ok = vl.qc_mask(t["qc"], t["extra"], **qc) & (t["lai"] <= vl.LAI_MAX_DN)
        cls = np.where(ok, vl.merge_rank(t["qc"] & 0b111), MISSING)
        better, tie = cls < best, (cls == best) & ok
        total = np.where(better, t["lai"], total + np.where(tie, t["lai"], 0)).astype("uint16")
        count = np.where(better, 1, count + tie).astype("uint8")
        best = np.minimum(best, cls).astype("uint8")
    mean = np.rint(total / np.maximum(count, 1))
    return day, np.where(count > 0, mean, MISSING).astype("uint8")


def load_strip(folder, years, row):
    """(years, 46, pixels) for a strip of rows; years without a file are all missing."""
    out = np.full((len(years), PERIODS, ROWS * SIZE), MISSING, "uint8")
    for i, y in enumerate(years):
        path = folder / f"lai_{y}.npy"
        if path.exists():
            out[i] = np.load(path, mmap_mode="r")[:, row:row + ROWS].reshape(PERIODS, -1)
    return out


def load_biome(folder, row):
    biome = np.load(folder / "biome.npy", mmap_mode="r")[row:row + ROWS].ravel().astype(int)
    return biome, np.isin(biome, list(gf.BIOMES))


def hide_three(lai, years, year, donor):
    """Lay a donor year's real gaps over a year and its neighbours.

    Returns the usable observations for the three years, and the hidden good pixels of the
    middle year, which serve as truth.
    """
    i = years.index(year)
    gone = lai[years.index(donor)] == MISSING
    empty = np.full_like(lai[0], MISSING)
    three = [lai[j] if 0 <= j < len(years) else empty for j in (i - 1, i, i + 1)]
    obs = np.concatenate([np.where(gone, MISSING, x) for x in three])
    return obs, np.where(gone, lai[i], MISSING)


def _climate_strip(job):
    folder, row, clim_years, (early, fit_years, donors), max_interp, two_sided = job
    biome, keep = load_biome(folder, row)
    lai = load_strip(folder, clim_years, row)[:, :, keep]
    full = np.full((PERIODS, keep.size), np.nan, "float16")
    extra = 0
    if not keep.any():
        return row, full, gf.fit_sums(lai, biome[keep], None, clim_years, fit_years, donors), extra
    opts = dict(min_periods=MIN_PERIODS, max_interp=max_interp)
    full[:, keep] = gf.climatology(lai, **opts)
    early_clim = gf.climatology(lai[:len(early)], **opts)
    if two_sided:
        for year in fit_years:
            for donor in donors:
                obs, truth = hide_three(lai, clim_years, year, donor)
                extra = extra + gf.two_sided_sums(
                    truth, biome[keep], early_clim, gf.both_sides(obs, early_clim, gf.LAMBDAS))
    return (row, full, gf.fit_sums(lai, biome[keep], early_clim, clim_years, fit_years, donors),
            extra)


def process(run, tile, a):
    folder, files = run.tile_dir(tile), run.files(tile)
    if files is None:
        raise SystemExit(f"files.json is missing; run the {'match' if run.joined else 'download'} "
                         "step for this tile")
    if not files:
        raise SystemExit("NASA lists no files for this tile")
    todo = run.to_stack(tile, files)
    paths = {} if run.joined else {
        d: [run.raw(tile) / n for n in names] for d, names in todo.items()}
    absent = [p.name for ps in paths.values() for p in ps if not p.exists()]
    if absent:
        raise SystemExit(f"{len(absent)} files not downloaded, e.g. {absent[0]}")

    if run.family in ("modis", "joined"):
        if not (folder / "biome.npy").exists():
            raise SystemExit("Land cover is missing; run the download or match step for this tile")
    elif not (folder / "biome.npy").exists() and todo:
        # land cover from the most recent mid-year file: the most complete coverage
        day = max(todo, key=lambda d: (-abs(int(d[4:]) - 185), d))
        qc = vl.read_tile(paths[day][0])["qc"]
        biome = np.where(qc == vl.QC_NODATA, 0, qc >> 4).astype("uint8")
        save(folder / "biome.npy", lambda f: np.save(f, biome))

    done = run.stacked(tile)
    if not done:  # settings changed, or a first run: don't mix with older stacks
        for old in folder.glob("lai_*.npy"):
            old.unlink()
    for year in sorted({d[:4] for d in todo}):
        path = folder / f"lai_{year}.npy"
        lai = np.load(path) if path.exists() else np.full((PERIODS, SIZE, SIZE), MISSING, "uint8")
        days = [d for d in todo if d[:4] == year]
        if run.joined:
            stack_joined(run, tile, {d: todo[d] for d in days}, lai, a.workers)
        else:
            for day, data in run_jobs(_stack_day, [(d, paths[d], run.cfg["qc"]) for d in days],
                                      a.workers):
                lai[(int(day[4:]) - 1) // 8] = data
        save(path, lambda f: np.save(f, lai))
        done.update({d: todo[d] for d in days})
        save_json(folder / "stacked.json", dict(key=run.stack_key, days=done))
        print(f"stacked {len(days)} periods of {year}", flush=True)

    if not climate_done(run, tile, files):
        clim, sums, sums2 = np.empty((PERIODS, SIZE, SIZE), "float16"), 0, 0
        jobs = [(folder, r, run.clim_years, run.fit_setup(), run.cfg["max_interp"],
                 run.two_sided)
                for r in range(0, SIZE, ROWS)]
        for row, part, s, s2 in run_jobs(_climate_strip, jobs, a.workers):
            clim[:, row:row + ROWS] = part.reshape(PERIODS, -1, SIZE)
            sums, sums2 = sums + s, sums2 + s2
        save(folder / "clim.npy", lambda f: np.save(f, clim))
        save(folder / "sums.npy", lambda f: np.save(f, sums))
        if run.two_sided:
            if np.ndim(sums2) == 0:  # no vegetation anywhere in the tile
                sums2 = np.zeros((7, len(gf.LAMBDAS), 9, 4, gf.CLASSES, gf.CLASSES))
            save(folder / "sums2.npy", lambda f: np.save(f, sums2))
        save_json(folder / "clim.json", run.clim_signature(tile, files))  # written last: marks the step done
        print("climatology done")
    if a.delete_raw:
        shutil.rmtree(run.raw(tile), ignore_errors=True)


def stack_joined(run, tile, days, lai, workers):
    """Fill one year's stack in place, and record which MODIS satellites each pixel used."""
    import joined
    path = run.tile_dir(tile) / f"source_{min(days)[:4]}.npy"
    source = np.load(path) if path.exists() else np.zeros((PERIODS, SIZE, SIZE), "uint8")
    used = False
    for day, data, codes in run_jobs(joined._stack_day, joined.stack_jobs(run, tile, days), workers):
        lai[(int(day[4:]) - 1) // 8] = data
        if codes is not None:
            source[(int(day[4:]) - 1) // 8], used = codes, True
    if used:
        save(path, lambda f: np.save(f, source))


def climate_done(run, tile, files) -> bool:
    folder = run.tile_dir(tile)
    if load_json(folder / "clim.json") != run.clim_signature(tile, files):
        return False
    # an early version could store invalid sums after two-year gaps; redo those tiles
    return bool(np.isfinite(np.load(folder / "sums.npy")).all())


def processed(run, tile) -> bool:
    files = run.files(tile)
    return bool(files) and not run.to_stack(tile, files) and climate_done(run, tile, files)


# ---------- fit ----------
def two_sided_rmse(sums, par):
    n, aa, bb, ab, at, bt, tt = sums[:, gf.LAMBDAS.index(par["lam2"])]
    a, b = par["weights"]
    sse = tt - 2 * (a * at + b * bt) + a * a * aa + b * b * bb + 2 * a * b * ab
    return math.sqrt(sse.sum() / max(n.sum(), 1))


def fit(run, a):
    ready = [t for t in run.tiles if processed(run, t)]
    if len(ready) < len(run.tiles):
        missing = compact(i for i, t in enumerate(run.tiles) if t not in ready)
        if not a.allow_missing or not ready:
            raise SystemExit(f"Tiles not processed yet: {missing}")
        print(f"WARNING: fitting without tiles {missing}")
    bands = {}
    for t in ready:
        bands[t[1]] = bands.get(t[1], 0) + np.load(run.tile_dir(t) / "sums.npy")
    pooled_sums = sum(bands.values())
    pooled = gf.fit(pooled_sums)
    lam, li = pooled["lam"], gf.LAMBDAS.index(pooled["lam"])
    out = {k: np.empty((BANDS,) + pooled[k].shape) for k in ("alpha", "rho", "sigma")}
    fitted = {}
    for v, sums in bands.items():
        par = gf.fit(sums, lam)
        # too little data in this band: use the fit from all latitudes
        few = sums[0][li][..., 1:].sum(axis=-1) < MIN_CELL
        for k in out:
            fitted.setdefault(v, {})[k] = np.where(
                few if k != "sigma" else few[..., None], pooled[k], par[k])
    for v in range(BANDS):  # bands without tiles copy the nearest, for blending at the edges
        near = min(fitted, key=lambda x: abs(x - v))
        for k in out:
            out[k][v] = fitted[near][k]
    bands2 = {}
    if run.two_sided:
        for t in ready:
            bands2[t[1]] = bands2.get(t[1], 0) + np.load(run.tile_dir(t) / "sums2.npy")
        pooled2 = gf.fit_two_sided(sum(bands2.values()))
        lam2 = pooled2["lam2"]
        fitted2 = {v: gf.fit_two_sided(s, lam2, pooled2) for v, s in bands2.items()}
        for k in ("weights", "sigma2"):
            out[k] = np.stack([fitted2[min(fitted2, key=lambda x: abs(x - v))][k]
                               for v in range(BANDS)])
        out["lam2"] = lam2
    save(run.dir / "params.npz", lambda f: np.savez(f, lam=lam, **out))

    lines = ["# Error on good pixels hidden with real cloud gaps", "",
             f"Held-out years {run.fit_setup()[1]}; anomaly memory (lambda) {lam}.", "",
             "| Latitude | Hidden pixels | Climatology RMSE | Climatology + anomaly RMSE |"
             + (" Two-sided RMSE |" if run.two_sided else ""),
             "|---|---|---|---|" + ("---|" if run.two_sided else "")]
    for v in sorted(bands):
        n, cross, square, target = bands[v][:, li]
        k = np.arange(n.shape[-1])
        f = out["alpha"][v][..., None] * out["rho"][v][..., None] ** k
        total = n[..., 1:].sum()
        if total:
            sse = (target - 2 * f * cross + f ** 2 * square)[..., 1:].sum()
            lines.append(f"| {80 - 10 * v} to {90 - 10 * v} | {int(total):,} | "
                         f"{math.sqrt(target[..., 1:].sum() / total):.3f} | "
                         f"{math.sqrt(sse / total):.3f} |"
                         + (f" {two_sided_rmse(bands2[v], fitted2[v]):.3f} |" if bands2 else ""))
    save(run.dir / "fit_report.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))
    print("\n".join(lines))


# ---------- fill ----------
def blend(lat_pos, par, func):
    """Apply func(parameters of one band), blended linearly between latitude-band centres."""
    low = np.floor(lat_pos).astype(int)
    w = lat_pos - low
    fill, sigma = 0, 0
    for band, weight in ((low, 1 - w), (low + 1, w)):
        for b in np.unique(band):
            c = min(max(b, 0), BANDS - 1)
            f, s = func({k: x[c] for k, x in par.items() if np.ndim(x)})
            share = np.where(band == b, weight, 0)
            fill, sigma = fill + share * f, sigma + share * s
    return fill, sigma


def predict(normal, recent, gap, biome, season, par, lat_pos):
    """gapfill.predict, without steps between latitude bands."""
    return blend(lat_pos, par, lambda q: gf.predict(normal, recent, gap, biome, season, q))


def _fill_strip(job):
    folder, v, row, year, periods, par, two_sided = job
    biome, keep = load_biome(folder, row)
    years = [year - 1, year] + ([year + 1] if two_sided else [])
    obs = load_strip(folder, years, row).reshape(len(years) * PERIODS, -1)
    clim = np.load(folder / "clim.npy", mmap_mode="r")[:, row:row + ROWS]
    clim = clim.reshape(PERIODS, -1)[:, keep].astype("float32")
    rows = np.repeat(np.arange(row, row + ROWS), SIZE)[keep]
    lat_pos = v + (rows + 0.5) / SIZE - 0.5  # 0 at the centre of band 0, 1 at band 1, ...
    n, bio = keep.size, biome[keep]

    fills = {}
    if two_sided:
        before, gap_b, _, after, gap_a, _ = gf.both_sides(obs[:, keep], clim, (par["lam2"],), periods)
        for p in periods:
            nearest = np.where((gap_b[p] > 0) & ((gap_b[p] <= gap_a[p]) | (gap_a[p] == 0)),
                               gap_b[p], gap_a[p])
            fills[p] = (*blend(lat_pos, par, lambda q: gf.predict_two_sided(
                clim[p], before[p, 0], gap_b[p], after[p, 0], gap_a[p], bio, gf.SEASON[p], q)),
                nearest) if keep.any() else None
    else:
        for t, recent, gap, _ in gf.walk(obs[:PERIODS + max(periods) + 1, keep], clim, (par["lam"],)):
            p = t - PERIODS
            if p in periods:
                fills[p] = (*predict(clim[p], recent[0], gap, bio, gf.SEASON[p], par, lat_pos),
                            gap) if keep.any() else None
    out = {}
    for p, found in fills.items():
        now = obs[PERIODS + p]
        seen = now != MISSING
        lai, sigma = np.full(n, -1, "int16"), np.full(n, -1, "int16")
        method, gaps = np.full(n, 255, "uint8"), np.full(n, 255, "uint8")
        if found is not None:
            fill, err, gap = found
            ok = np.isfinite(fill)
            lai[keep] = np.where(ok, np.rint(np.nan_to_num(fill) * 100), -1)
            sigma[keep] = np.where(ok, np.rint(err * 100), -1)
            method[keep] = np.where(ok, np.where(gap > 0, 1, 2), 3)
            gaps[keep] = np.where(ok & (gap > 0), gap, 255)
        lai[seen], sigma[seen], method[seen], gaps[seen] = now[seen].astype("int16") * 10, -1, 0, 0
        out[p] = [x.reshape(-1, SIZE) for x in (lai, method, gaps, sigma)]
    return out


def fill(run, tile, a):
    if not (run.dir / "params.npz").exists():
        raise SystemExit("params.npz is missing; run the fit step")
    if not processed(run, tile):
        raise SystemExit("This tile is not fully processed; run download and process again")
    with np.load(run.dir / "params.npz") as z:
        par = {k: z[k] if z[k].ndim else float(z[k]) for k in z.files}
    if run.two_sided and "weights" not in par:
        raise SystemExit("params.npz has no two-sided fit; run the fit step again")
    folder, files = run.tile_dir(tile), run.files(tile)
    for year in sorted({d.year for d in run.dates}):
        dates = {period_index(d): d for d in run.dates if d.year == year}
        for d in dates.values():
            if f"{d:%Y%j}" not in files:
                print(f"NOTE: no file for {d}; the whole tile is filled from other dates")
        jobs = [(folder, tile[1], r, year, sorted(dates), par, run.two_sided) for r in range(0, SIZE, ROWS)]
        parts = list(run_jobs(_fill_strip, jobs, a.workers))
        for p, d in dates.items():
            layers = [np.concatenate([x[p][i] for x in parts]) for i in range(4)]
            more = {}
            if run.joined:
                import joined
                more["source"] = np.where(layers[1] == 0, joined.source_layer(run, tile, f"{d:%Y%j}"),
                                          np.where(layers[1] == 255, 255, 0)).astype("uint8")
            save(run.filled(tile, d), lambda f: np.savez_compressed(
                f, **dict(zip(("lai", "method", "gap", "sigma"), layers)), **more))
            land = layers[1] != 255
            print(f"{d}: " + (f"{(layers[1][land] == 0).mean():.1%} observed, "
                              f"{np.isin(layers[1][land], (1, 2)).mean():.1%} filled"
                              if land.any() else "no vegetation"), flush=True)


# ---------- merge ----------
@lru_cache(maxsize=32)
def _filled_layers(path):
    with np.load(path) as z:
        lai, sigma = (np.where(z[k] >= 0, z[k] / np.float32(100), np.float32(vl.NODATA))
                      .astype("float32") for k in ("lai", "sigma"))
        return (lai, z["method"], z["gap"], *([z["source"]] if "source" in z else []), sigma)


def tiles_for(run, date, a):
    have = [t for t in run.tiles if run.filled(t, date).exists()]
    if len(have) < len(run.tiles):
        missing = compact(i for i, t in enumerate(run.tiles) if t not in have)
        if not a.allow_missing or not have:
            raise SystemExit(f"{date}: tiles not filled yet: {missing}")
        print(f"WARNING: merging without tiles {missing}")
    return have


def merge(run, date, a):
    have = tiles_for(run, date, a)
    how = vl.pick_resampling(run.cfg["res"], run.cfg["resampling"])
    coarse = how != Resampling.nearest
    tiles = [(*t, str(run.filled(t, date))) for t in have]
    specs = [("lai", "float32", vl.NODATA, how, "Gap-filled leaf area index (m2/m2)")]
    if coarse:  # method codes can't be averaged
        specs += [("pctobs", "float32", vl.NODATA, how, "Percent of filled or observed area that was observed"),
                  ("gap", "uint8", 255, Resampling.max, "Longest gap, in 8-day periods")]
    else:
        specs += [("method", "uint8", 255, how, METHODS),
                  ("gap", "uint8", 255, how, GAP_TEXT[run.two_sided])]
    fills = [vl.NODATA, 255, 255, vl.NODATA]
    if run.joined:
        import joined
        specs.append(("source", "uint8", 255, Resampling.mode if coarse else how, joined.SOURCE_TEXT))
        fills.insert(3, 255)
    specs.append(("sigma", "float32", vl.NODATA, how, "Expected error of filled values (LAI)"))

    def prepare(layers):
        m = layers[1]
        if not (m != 255).any():
            return None
        if coarse:
            layers[1] = np.where(m <= 2, np.where(m == 0, 100, 0), vl.NODATA).astype("float32")
        return layers

    write_maps(run, date, have, tiles, specs, fills, _filled_layers, prepare, a.workers)


def write_maps(run, date, have, tiles, specs, fills, read, prepare, workers, **more_tags):
    """Mosaic and reproject tiles to one COG per entry in specs, block by block."""
    grid = vl.make_grid(run.cfg["bbox"], run.cfg["res"])

    def work(item):
        window, sub = item
        found = vl.source_window(tiles, sub, read, fills)
        layers = None if found is None else prepare(found[0])
        if layers is None:
            return window, None
        src_transform = found[1]
        out = []
        for data, (_, dtype, nodata, method, _) in zip(layers, specs):
            dst = np.full((sub[2], sub[1]), nodata, dtype)
            reproject(data, dst, src_transform=src_transform, src_crs=vl.SINU, src_nodata=nodata,
                      dst_transform=sub[0], dst_crs="EPSG:4326", dst_nodata=nodata,
                      resampling=method, tolerance=0)
            out.append(dst)
        return window, out

    folder = run.dir / "composites"
    folder.mkdir(parents=True, exist_ok=True)
    start, end = vl.period_for(date)
    tags = dict(PERIOD_START=str(start), PERIOD_END=str(end), GAP_FILLED="two-sided" if run.two_sided else "past data only",
                SENSORS=",".join(run.cfg["sensors"]), QC_OPTIONS=str(run.cfg["qc"]),
                CLIMATOLOGY_YEARS="{}-{}".format(*run.cfg["clim_years"]), RESAMPLING=specs[0][3].name,
                TILES=",".join("h{:02d}v{:02d}".format(*t) for t in have), **more_tags)
    if run.joined:
        tags["ADJUSTED_TO"] = "noaa20"
    with tempfile.TemporaryDirectory(dir=run.dir, prefix="merge_") as tmp:
        names = [Path(tmp) / f"{s[0]}.tif" for s in specs]
        outs = [vl.open_work_file(n, grid, dtype, nodata, tags, desc)
                for n, (_, dtype, nodata, _, desc) in zip(names, specs)]
        try:
            with ThreadPoolExecutor(workers) as pool:
                for window, data in vl.in_order(pool, work, vl.blocks(grid), 2 * workers):
                    for dst, x in zip(outs, data or []):
                        dst.write(x, 1, window=window)
        finally:
            for dst in outs:
                dst.close()
        for n, (name, dtype, *_) in zip(names, specs):
            path = run.composite_path(start, name)
            cog = Path(tmp) / f"cog_{name}.tif"
            vl.to_cog(n, cog, dtype)
            os.replace(cog, path)
            print("wrote", path)


# ---------- smooth ----------
def smooth_dates(run, date):
    """Dates averaged for one smoothed map. Fewer only at either end of the run's dates."""
    i = run.dates.index(date)
    periods = [vl.period_for(d)[0] for d in run.dates]
    near = range(max(0, i - SMOOTH_REACH), min(len(periods), i + SMOOTH_REACH + 1))
    # the last period of a year is shorter, so a step is 5 to 8 days
    if len(near) < 2 or any((periods[j + 1] - periods[j]).days > 8 for j in near[:-1]):
        raise SystemExit(f"{date}: smoothing needs the 8-day periods on either side; plan the run "
                         "with --date-range")
    return [run.dates[j] for j in near]


@lru_cache(maxsize=32)
def _smooth_tile(job):
    """Normal plus the average departure from normal, over observed and filled values alike.

    The highest and lowest departures are left out first, so the size of a single outlier does not matter.
    """
    clim_path, paths, periods, centre = job
    clim = np.load(clim_path, mmap_mode="r")
    total, n, top = 0, 0, 0
    low, high = np.float32(np.inf), np.float32(-np.inf)
    for path, p in zip(paths, periods):
        with np.load(path) as z:
            lai = np.where(z["lai"] >= 0, z["lai"] / np.float32(100), np.nan).astype("float32")
        gone = lai - clim[p].astype("float32")
        ok = np.isfinite(gone)
        total, n = total + np.where(ok, gone, 0), n + ok
        low, high = np.fmin(low, gone), np.fmax(high, gone)
        top = np.fmax(top, lai)
        if path == paths[centre]:
            now = lai
    with np.errstate(invalid="ignore"):
        mean = np.where(n >= 3, (total - low - high) / np.maximum(n - 2, 1), total / np.maximum(n, 1))
        out = np.clip(clim[periods[centre]].astype("float32") + mean, 0, top)
    out = np.where(np.isfinite(out), out, now)  # no normal here: leave the value as it is
    return (np.where(np.isfinite(now), out, vl.NODATA).astype("float32"),)


def smooth(run, date, a):
    """One more map per date, made from the filled tiles. Changes no other file."""
    dates = smooth_dates(run, date)
    have = [t for t in tiles_for(run, date, a)
            if all(run.filled(t, d).exists() for d in dates)]
    if not have or (len(have) < len(run.tiles) and not a.allow_missing):
        raise SystemExit(f"{date}: tiles not filled yet for the dates around it")
    periods = tuple(period_index(d) for d in dates)
    tiles = [(*t, (str(run.tile_dir(t) / "clim.npy"), tuple(str(run.filled(t, d)) for d in dates),
                   periods, dates.index(date))) for t in have]
    how = vl.pick_resampling(run.cfg["res"], run.cfg["resampling"])
    write_maps(run, date, have, tiles, [("smooth", "float32", vl.NODATA, how, SMOOTH_TEXT)],
               [vl.NODATA], _smooth_tile,
               lambda layers: layers if (layers[0] != vl.NODATA).any() else None, a.workers,
               SMOOTHED_FROM=f"{dates[0]} to {vl.period_for(dates[-1])[1]}")


# ---------- status and command line ----------
def status(run):
    n = len(run.tiles)
    left = {
        "match" if run.joined else "download": [i for i, t in enumerate(run.tiles)
                     if run.files(t) is None],
        "process": [i for i, t in enumerate(run.tiles) if not processed(run, t)],
        "fill": [i for i, t in enumerate(run.tiles)
                 if not all(run.filled(t, d).exists() for d in run.dates)],
        "merge": [i for i, d in enumerate(run.dates) if not run.composite_path(d, "sigma").exists()]}
    rough = [i for i, d in enumerate(run.dates) if not run.composite_path(d, "smooth").exists()]
    if len(rough) < len(run.dates):  # optional, so only shown once started
        left["smooth"] = rough
    for step, items in left.items():
        total = len(run.dates) if step in ("merge", "smooth") else n
        print(f"{step:9s} {total - len(items)}/{total} done"
              + (f"; unfinished: {compact(items)}" if items else ""))
        if step == "match":
            print("adjust    " + ("done" if (run.dir / "adjust.json").exists() else "not done"))
        if step == "process":
            print("fit       " + ("done" if (run.dir / "params.npz").exists() else "not done"))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    for step in ("plan", "download", "match", "adjust", "process", "fit", "fill", "merge", "smooth", "status", "all"):
        s = sub.add_parser(step)
        s.add_argument("--run", type=Path, required=True, help="folder for this run")
        if step == "plan":
            s.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
            s.add_argument("--join", nargs=3, type=Path, metavar=("MODIS", "SNPP", "NOAA20"),
                           help="make one adjusted record from three finished runs; --sensors and "
                                "quality options then come from those runs")
            s.add_argument("--tiles", type=Path, metavar="FILE",
                           help="use only the tiles listed in this file, e.g. tile_lists/conus.txt")
            s.add_argument("--res", type=float, default=0.005)
            s.add_argument("--resampling", choices=["auto", "nearest", "average"], default="auto")
            s.add_argument("--sensors", nargs="+", choices=vl.SENSORS, default=["noaa20"],
                           help="VIIRS (snpp, noaa20, noaa21) or MODIS (terra, aqua); not both")
            s.add_argument("--clim-years", nargs=2, type=int, metavar=("FIRST", "LAST"),
                           help="required, except with --join (then 2000 2025)")
            s.add_argument("--dates", nargs="+", metavar="YYYY-MM-DD")
            s.add_argument("--date-range", nargs=2, metavar=("START", "END"))
            s.add_argument("--two-sided", action="store_true",
                           help="for past dates: also use observations after each gap")
            s.add_argument("--max-interp", type=int, default=4,
                           help="don't fill periods further than this many periods from any "
                                "with enough history (keeps Arctic winter empty)")
            vl.add_qc_args(s)
            continue
        if step in ("download", "match", "process", "fill", "merge", "smooth"):
            s.add_argument("--index", type=int, required=True,
                           help="position in the tile list (merge, smooth: in the date list)")
        s.add_argument("--workers", type=int, default=default_workers())
        s.add_argument("--delete-raw", action="store_true",
                       help="process: delete this tile's downloads once stacked")
        s.add_argument("--allow-missing", action="store_true",
                       help="fit, merge: carry on without unfinished tiles")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.step == "plan":
        return plan(a)
    run = Run(a.run)
    if a.step == "status":
        return status(run)
    if a.step in ("match", "adjust"):
        if not run.joined:
            raise SystemExit(f"{a.step} is only for runs planned with --join")
        import joined
    if a.step == "adjust":
        return joined.adjust(run, a)
    if a.step == "fit":
        return fit(run, a)
    if a.step == "all":
        if run.joined:
            import joined
            for tile in run.tiles:
                joined.match(run, tile, a)
            joined.adjust(run, a)
        for step in (process,) if run.joined else (download, process):
            for tile in run.tiles:
                step(run, tile, a)
        fit(run, a)
        for tile in run.tiles:
            fill(run, tile, a)
        for date in run.dates:
            merge(run, date, a)
        return None
    by_date = a.step in ("merge", "smooth")
    items = run.dates if by_date else run.tiles
    if not 0 <= a.index < len(items):
        raise SystemExit(f"--index must be 0 to {len(items) - 1}")
    item = items[a.index]
    print(f"{a.step} {item if by_date else 'h{:02d}v{:02d}'.format(*item)}", flush=True)
    if a.step == "match":
        return joined.match(run, item, a)
    return dict(download=download, process=process, fill=fill, merge=merge, smooth=smooth)[a.step](run, item, a)


if __name__ == "__main__":
    main()
