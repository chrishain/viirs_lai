"""Average finished LAI maps to a coarser latitude/longitude grid, such as 0.04 degrees.

Reads the smoothed maps in RUN/composites and changes none of them. Each new value is the
area-weighted mean of the pixels that have LAI.

    python aggregate.py --run /scratch/lai_conus_joined --res 0.04 --workers 32

For each date, RUN/composites_0.04deg gets:
    *_smooth.tif            mean LAI
    *_smooth_pctvalid.tif   percentage of the cell's area that had LAI; the rest is water, city or
                            bare ground, or lies outside the maps

Cell edges are multiples of the resolution counted from 180 W, 90 N, so files line up with other
global grids. Finished dates are skipped, unless their source map or --min-valid has changed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

import viirs_lai as vl

TINY = 1e-6  # of a pixel or cell; absorbs rounding such as 0.04 / 0.005 = 8.000000000000002
CHUNK = 512  # source rows read at a time, roughly


def coarse_grid(bounds, res):
    """Cells of the global grid that cover the bounds: (transform, width, height)."""
    col0, col1 = math.floor((bounds.left + 180) / res + TINY), math.ceil((bounds.right + 180) / res - TINY)
    row0, row1 = math.floor((90 - bounds.top) / res + TINY), math.ceil((90 - bounds.bottom) / res - TINY)
    return from_origin(-180 + col0 * res, 90 - row0 * res, res, res), col1 - col0, row1 - row0


def sum_between(x, edges):
    """Sums of x along its first axis between edges, given in pixels; edge pixels count in part."""
    total = np.zeros((len(x) + 1, *x.shape[1:]))
    np.cumsum(x, axis=0, out=total[1:])
    edges = np.clip(edges, 0, len(x))
    i = np.minimum(edges.astype(int), len(x) - 1)
    part = (edges - i).reshape(-1, *[1] * (x.ndim - 1))
    return np.diff(total[i] + part * (total[i + 1] - total[i]), axis=0)


def source_edges(first, step, count):
    """Cell edges in source pixels, with those that fall on a pixel edge made exact."""
    edges = first + step * np.arange(count + 1)
    near = np.round(edges)
    return np.where(np.abs(edges - near) < 1e-4, near, edges)


def aggregate(src, res, min_valid):
    """(mean LAI, percentage of area with LAI, grid) for an open map."""
    t = src.transform
    if src.crs.to_epsg() != 4326 or t.b or t.d or abs(t.a + t.e) > 1e-9:
        raise ValueError(f"{src.name} is not a north-up latitude/longitude map")
    if res < t.a * (1 - TINY):
        raise ValueError(f"--res {res:g} is finer than the maps, which are {t.a:g} degrees")
    grid = transform, width, height = coarse_grid(src.bounds, res)
    cols = source_edges((transform.c - t.c) / t.a, res / t.a, width)
    rows = source_edges((t.f - transform.f) / t.a, res / t.a, height)

    # area of a source row's pixel and of a whole cell, both in units of (source pixel width x sine)
    sines = np.sin(np.radians(t.f - t.a * np.arange(src.height + 1)))
    pixel = -np.diff(sines)
    cell = -np.diff(np.sin(np.radians(transform.f - res * np.arange(height + 1)))) * res / t.a

    lai = np.full((height, width), vl.NODATA, "float32")
    percent = np.zeros((height, width), "uint8")
    step = max(1, int(CHUNK * t.a / res))
    for a in range(0, height, step):
        b = min(a + step, height)
        top, bottom = max(0, math.floor(rows[a])), min(src.height, math.ceil(rows[b]))
        x = src.read(1, window=Window(0, top, src.width, bottom - top))
        ok = np.isfinite(x) & (x != src.nodata)
        area = ok * pixel[top:bottom, None]

        def to_cells(values):
            return sum_between(sum_between(values, rows[a:b + 1] - top).T, cols).T

        covered = to_cells(area)
        total = to_cells(np.where(ok, x, 0) * area)
        share = np.clip(covered / cell[a:b, None], 0, 1)
        keep = (share > TINY) & (share >= min_valid / 100 - TINY)
        lai[a:b][keep] = total[keep] / covered[keep]
        percent[a:b] = np.round(100 * share)
    return lai, percent, grid


def run_settings(res, min_valid):
    return dict(AGGREGATED_TO=f"{res!r} degrees", MIN_PERCENT_VALID=f"{min_valid:g}")


def up_to_date(path, out, settings):
    """The LAI map is written last, so it also stands for its percentage map."""
    if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
        return False
    with rasterio.open(out) as f:
        tags = f.tags()
    return all(tags.get(k) == v for k, v in settings.items())


def convert(path, out, res, min_valid):
    with rasterio.open(path) as src:
        lai, percent, grid = aggregate(src, res, min_valid)
        tags = {k: v for k, v in src.tags().items() if k != "AREA_OR_POINT"}
        tags.update(run_settings(res, min_valid), AGGREGATED_FROM=path.name)
        text = f"{src.descriptions[0] or 'LAI'}; mean of pixels with LAI"
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="aggregate_") as tmp:
        for data, name, nodata, about in (
                (percent, out.with_name(f"{out.stem}_pctvalid.tif"), None, "Percentage of the area with LAI"),
                (lai, out, vl.NODATA, text)):
            plain, cog = Path(tmp) / "plain.tif", Path(tmp) / "cog.tif"
            with vl.open_work_file(plain, grid, data.dtype.name, nodata, tags, about) as f:
                f.write(data, 1)
            vl.to_cog(plain, cog, data.dtype.name)
            os.replace(cog, name)


def find_maps(folder, layer, start, end):
    """Maps of one layer for the 8-day periods that overlap start to end."""
    maps = []
    for p in sorted(folder.glob(f"*_lai_filled_*_{layer}.tif")):
        found = re.search(rf"_lai_filled_(\d{{8}})_{layer}\.tif$", p.name)
        if found:
            first, last = vl.period_for(dt.datetime.strptime(found[1], "%Y%m%d").date())
            if (start is None or last >= start) and (end is None or first <= end):
                maps.append(p)
    return maps


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run folder")
    p.add_argument("--res", type=lambda s: float(Fraction(s)), required=True,
                   help="new cell size in degrees: 0.04, or a fraction such as 1/12")
    p.add_argument("--layer", choices=["smooth", "lai"], default="smooth",
                   help="smoothed maps (default), or the unsmoothed gap-filled ones")
    p.add_argument("--start", type=dt.date.fromisoformat, metavar="YYYY-MM-DD", help="default: first map")
    p.add_argument("--end", type=dt.date.fromisoformat, metavar="YYYY-MM-DD", help="default: last map")
    p.add_argument("--min-valid", type=float, default=50, metavar="PERCENT",
                   help="leave a cell empty if less of its area than this has LAI (default 50; "
                        "0 keeps every cell with any)")
    p.add_argument("--out", type=Path, help="output folder (default RUN/composites_<res>deg)")
    p.add_argument("--workers", type=int, default=4, help="dates made at the same time")
    a = p.parse_args(argv)
    if not 0 < a.res <= 90:
        raise SystemExit("--res must be above 0 and at most 90 degrees")
    if not 0 <= a.min_valid <= 100:
        raise SystemExit("--min-valid must be 0 to 100")
    folder = a.run / "composites"
    maps = find_maps(folder, a.layer, a.start, a.end)
    if not maps:
        hint = "; make them with run_local.py --smooth-only" if a.layer == "smooth" else ""
        raise SystemExit(f"No *_{a.layer}.tif maps for these dates in {folder}{hint}")
    with rasterio.open(maps[0]) as f:
        if a.res < f.transform.a * (1 - TINY):
            raise SystemExit(f"--res {a.res:g} is finer than the maps, which are {f.transform.a:g} degrees")
    out = a.out or a.run / f"composites_{a.res:.6g}deg"
    if out.resolve() == folder.resolve():
        raise SystemExit("--out can't be the folder that holds the source maps")
    out.mkdir(parents=True, exist_ok=True)

    settings = run_settings(a.res, a.min_valid)
    todo = [m for m in maps if not up_to_date(m, out / m.name, settings)]
    print(f"{len(maps)} {a.layer} maps, {len(todo)} to aggregate to {a.res:.6g} degrees", flush=True)
    failed = []
    with ProcessPoolExecutor(max(1, a.workers)) as pool:
        jobs = {pool.submit(convert, m, out / m.name, a.res, a.min_valid): m for m in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed.append(jobs[job].name)
                print(f"FAILED {jobs[job].name}: {job.exception()}", flush=True)
            if n % 50 == 0 or n == len(todo):
                print(f"{n} of {len(todo)}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} maps failed; fix the cause and run the same command again")
    print(f"finished: {out}")


if __name__ == "__main__":
    main()
