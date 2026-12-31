"""Composite VIIRS or MODIS 8-day Leaf Area Index over a bounding box and write COGs.

Example (southeast US, Suomi NPP only):
    python viirs_lai.py --bbox -92 24 -75 37 --date 2024-07-04 --sensors snpp
MODIS Terra and Aqua:
    python viirs_lai.py --bbox -92 24 -75 37 --date 2024-07-04 --sensors terra aqua
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import re
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.shutil import copy as rio_copy
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

VIIRS = {"snpp": "VNP15A2H", "noaa20": "VJ115A2H", "noaa21": "VJ215A2H"}
MODIS = {"terra": "MOD15A2H", "aqua": "MYD15A2H"}
SENSORS = VIIRS | MODIS
VERSION, MODIS_VERSION = "002", "061"
# --cloud codes mean different things: VIIRS 1 is "probably clear", MODIS 1 is "cloudy"
CLEAR = {"viirs": [0, 1], "modis": [0, 3]}

# MODIS/VIIRS land sinusoidal grid
SINU = CRS.from_proj4("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
RADIUS = 6371007.181
TILE_M = 1111950.5196666666
X0, Y0 = -20015109.354, 10007554.677
NATIVE_DEG = 0.0041667  # 15 arc-seconds, about 463 m

LAI_MAX_DN = 100  # larger stored values (249-255) are fill classes
NODATA = -9999.0
QC_NODATA = 255
BLOCK = 2048  # output pixels processed at a time; a multiple of the 512 px file tiles
NAME_RE = re.compile(r"([VM][A-Z0-9]+)\.A(\d{7})\.h(\d\d)v(\d\d)\.(\d{3})\.(\d+)")


# ---------- sensors ----------
def family_of(sensors) -> str:
    """'viirs' or 'modis'. The two are never mixed, as offsets between them aren't corrected."""
    kinds = {"modis" if s in MODIS else "viirs" for s in sensors}
    if len(kinds) != 1:
        raise SystemExit("Choose VIIRS sensors or MODIS sensors, not both in one run")
    return kinds.pop()


def version_of(product) -> str:
    return MODIS_VERSION if product.startswith("M") else VERSION


def data_link(granule) -> str:
    return next(u for u in granule.data_links(access="external") if u.endswith((".h5", ".hdf")))


# ---------- dates, names, grid ----------
def period_for(date: dt.date) -> tuple[dt.date, dt.date]:
    """8-day period containing date. Periods restart every 1 January."""
    jan1 = dt.date(date.year, 1, 1)
    start = jan1 + dt.timedelta(days=(date - jan1).days // 8 * 8)
    end = min(start + dt.timedelta(days=7), dt.date(date.year, 12, 31))
    return start, end


def parse_name(name: str) -> dict:
    m = NAME_RE.search(name)
    if not m:
        raise ValueError(f"Not a VIIRS or MODIS file name: {name}")
    p, day, h, v, ver, made = m.groups()
    return dict(product=p, day=day, h=int(h), v=int(v), version=ver, made=made)


def make_grid(bbox, res) -> tuple[Affine, int, int]:
    """North-up grid anchored at the box's west/north corner, covering the whole box."""
    w, s, e, n = bbox
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("bbox must be W S E N in degrees, with W < E and S < N "
                         "(split boxes that cross the antimeridian)")
    if res <= 0:
        raise ValueError("res must be positive")
    # the small tolerance stops 3400.0000000001 becoming 3401
    width = max(1, math.ceil((e - w) / res - 1e-6))
    height = max(1, math.ceil((n - s) / res - 1e-6))
    return from_origin(w, n, res, res), width, height


def tile_transform(h: int, v: int, size: int) -> Affine:
    px = TILE_M / size
    return from_origin(X0 + h * TILE_M, Y0 - v * TILE_M, px, px)


def sinu_bounds(grid) -> tuple[float, float, float, float]:
    """Sinusoidal extent (left, bottom, right, top) of a lat/lon grid."""
    t, width, height = grid
    w, n = math.radians(t.c), math.radians(t.f)
    e, s = w + math.radians(t.a) * width, n + math.radians(t.e) * height
    # x = R * lon * cos(lat), so its extremes are at the box corners or on the equator
    cosines = [math.cos(s), math.cos(n)] + ([1.0] if s < 0 < n else [])
    xs = [RADIUS * lon * c for lon in (w, e) for c in cosines]
    return min(xs), RADIUS * s, max(xs), RADIUS * n


def tile_overlaps(h, v, bounds) -> bool:
    """True if a tile overlaps the extent by more than a metre (touching edges don't count)."""
    left, bottom, right, top = bounds
    x, y = X0 + h * TILE_M, Y0 - v * TILE_M
    return (x < right - 1 and x + TILE_M > left + 1
            and y - TILE_M < top - 1 and y > bottom + 1)


def blocks(grid):
    """Split a grid into (window, sub-grid) pieces."""
    t, width, height = grid
    for row in range(0, height, BLOCK):
        for col in range(0, width, BLOCK):
            w, h = min(BLOCK, width - col), min(BLOCK, height - row)
            yield Window(col, row, w, h), (t @ Affine.translation(col, row), w, h)


def tile_needed(h, v, grid) -> bool:
    """Checked block by block, because one large box has a much looser sinusoidal extent."""
    return any(tile_overlaps(h, v, sinu_bounds(g)) for _, g in blocks(grid))


# ---------- QC ----------
def qc_mask(lai_qc, extra_qc, scf=(0, 1), cloud=(0, 1), aerosol=(0, 1, 2, 3),
            shadow=True, cirrus=False, snow=False, dead_detector=False,
            internal_cloud=True):
    """True where a pixel passes. The flags mean 'allow pixels with this condition'.

    Bits follow the VIIRS layout; read_modis repacks MODIS flags to match. The internal
    cloud flag (bit 7) exists only for MODIS.
    """
    ok = np.isin(lai_qc & 0b111, scf) & (lai_qc != QC_NODATA) & (extra_qc != QC_NODATA)
    ok &= np.isin(extra_qc & 0b11, cloud)
    ok &= np.isin((extra_qc >> 4) & 0b11, aerosol)
    if not dead_detector:
        ok &= (lai_qc >> 3) & 1 == 0
    if not shadow:
        ok &= (extra_qc >> 2) & 1 == 0
    if not cirrus:
        ok &= (extra_qc >> 3) & 1 == 0
    if not snow:
        ok &= (extra_qc >> 6) & 1 == 0
    if not internal_cloud:
        ok &= (extra_qc >> 7) & 1 == 0
    return ok


# ---------- reading ----------
_hdf4_lock = threading.Lock()  # the HDF4 library is not thread-safe


def read_hdf4(path, names) -> list:
    """Return (array, attributes) for each named layer of an HDF4 file."""
    from pyhdf.error import HDF4Error
    from pyhdf.SD import SD, SDC
    with _hdf4_lock:
        try:
            f = SD(str(path), SDC.READ)
            try:
                layers = [f.select(n) for n in names]
                return [(x.get(), x.attributes()) for x in layers]
            finally:
                f.end()
        except HDF4Error as err:
            raise OSError(f"{path}: {err}") from err


def repack_modis_qc(qc, extra):
    """Rearrange MODIS flags into the VIIRS bit layout. The codes themselves are unchanged.

    MODIS files carry no biome, so those bits stay 0; aerosol is 0 (low) or 1 (average/high).
    """
    new_qc = (qc >> 5) | ((qc >> 2) & 1) << 3
    new_extra = ((qc >> 3) & 0b11 | ((extra >> 6) & 1) << 2 | ((extra >> 4) & 1) << 3
                 | ((extra >> 3) & 1) << 4 | ((extra >> 2) & 1) << 6 | ((extra >> 5) & 1) << 7)
    fill = (qc == QC_NODATA) | (extra == QC_NODATA)
    return (np.where(fill, QC_NODATA, new_qc).astype("uint8"),
            np.where(fill, QC_NODATA, new_extra).astype("uint8"))


def read_modis(path) -> dict:
    (lai, attrs), (qc, _), (extra, _) = read_hdf4(path, ("Lai_500m", "FparLai_QC", "FparExtra_QC"))
    if "scale_factor" not in attrs:
        raise ValueError(f"{path}: Lai_500m has no scale_factor attribute")
    if not (lai.dtype == qc.dtype == extra.dtype == np.uint8):
        raise ValueError(f"{path}: expected uint8 layers")
    if not (lai.shape == qc.shape == extra.shape):
        raise ValueError(f"{path}: layer shapes differ")
    qc, extra = repack_modis_qc(qc, extra)
    return dict(lai=lai, qc=qc, extra=extra, scale=round(float(attrs["scale_factor"]), 6))


def read_tile(path) -> dict:
    """Read the three layers by name and check their encoding rather than assuming it."""
    if str(path).endswith(".hdf"):
        return read_modis(path)
    found = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                key = name.rsplit("/", 1)[-1].lower()
                if key in ("lai", "fparlai_qc", "fparextra_qc"):
                    found[key] = obj
        f.visititems(visit)
        missing = {"lai", "fparlai_qc", "fparextra_qc"} - set(found)
        if missing:
            raise ValueError(f"{path}: missing layers {sorted(missing)}")
        lai = found["lai"]
        if "scale_factor" not in lai.attrs:
            raise ValueError(f"{path}: Lai has no scale_factor attribute")
        scale = float(np.ravel(lai.attrs["scale_factor"])[0])
        out = dict(lai=lai[()], qc=found["fparlai_qc"][()], extra=found["fparextra_qc"][()],
                   scale=scale)
    if not (out["lai"].dtype == out["qc"].dtype == out["extra"].dtype == np.uint8):
        raise ValueError(f"{path}: expected uint8 layers")
    if not (out["lai"].shape == out["qc"].shape == out["extra"].shape):
        raise ValueError(f"{path}: layer shapes differ")
    return out


# ---------- compositing ----------
def pick_resampling(res: float, choice: str) -> Resampling:
    if choice == "auto":
        choice = "average" if res >= 2 * NATIVE_DEG else "nearest"
    return Resampling[choice]


_read_lock = threading.Lock()


@lru_cache(maxsize=48)
def _masked_tile(path, qc_items):
    t = read_tile(path)
    ok = qc_mask(t["qc"], t["extra"], **dict(qc_items)) & (t["lai"] <= LAI_MAX_DN)
    return (np.where(ok, t["lai"], QC_NODATA).astype("uint8"),
            np.where(ok, t["qc"] & 0b111, QC_NODATA).astype("uint8"), t["scale"])


def masked_tile(path, qc_opts):
    """QC-masked LAI counts, SCF class and scale factor. Recent tiles stay in memory."""
    key = tuple((k, tuple(v) if isinstance(v, (list, tuple, range)) else v)
                for k, v in sorted(qc_opts.items()))
    with _read_lock:  # HDF5 reads one file at a time anyway; this also stops double reads
        return _masked_tile(str(path), key)


def source_window(tiles, grid, read, fills):
    """Mosaic the parts of tiles that lie under a lat/lon grid, on the native grid.

    tiles: (h, v, key) items; read(key) returns one full-tile array per entry in fills.
    Returns (arrays, transform), or None where no tile covers the grid.
    """
    left, bottom, right, top = sinu_bounds(grid)
    margin = 8 * TILE_M / 2400  # a few extra source pixels for resampling
    near = (left - margin, bottom - margin, right + margin, top + margin)
    out = None
    for h, v, key in tiles:
        if not tile_overlaps(h, v, near):
            continue
        layers = read(key)
        n = layers[0].shape[0]
        px = TILE_M / n
        if out is None:  # source window, in pixels of the global sinusoidal grid
            pad = max(8, math.ceil(2 * grid[0].a / math.degrees(px / RADIUS)))
            c0, c1 = math.floor((left - X0) / px) - pad, math.ceil((right - X0) / px) + pad
            r0, r1 = math.floor((Y0 - top) / px) - pad, math.ceil((Y0 - bottom) / px) + pad
            out = [np.full((r1 - r0, c1 - c0), fill, a.dtype) for a, fill in zip(layers, fills)]
        tr, tc = v * n, h * n
        ra, rb, ca, cb = max(r0, tr), min(r1, tr + n), max(c0, tc), min(c1, tc + n)
        if ra < rb and ca < cb:
            for a, layer in zip(out, layers):
                a[ra - r0:rb - r0, ca - c0:cb - c0] = layer[ra - tr:rb - tr, ca - tc:cb - tc]
    if out is None:
        return None
    return out, from_origin(X0 + c0 * px, Y0 - r0 * px, px, px)


def sensor_mosaic(paths, grid, qc_opts, resampling):
    """Mask at native resolution, mosaic the tiles under the grid, then reproject once.

    Reprojecting the mosaic (not each tile) avoids seams at tile edges.
    Returns None where no tile covers the grid.
    """
    def read(path):
        dn, cls, scale = masked_tile(path, qc_opts)
        return np.where(dn != QC_NODATA, dn * np.float32(scale), np.float32(NODATA)), cls

    infos = [(parse_name(Path(p).name), p) for p in paths]
    found = source_window([(i["h"], i["v"], p) for i, p in infos], grid, read,
                          (NODATA, QC_NODATA))
    if found is None:
        return None
    (lai, scf), src_transform = found
    if not (scf != QC_NODATA).any():
        return None
    transform, width, height = grid

    # tolerance=0 projects every pixel exactly, so results don't depend on the block layout
    src = dict(src_transform=src_transform, src_crs=SINU,
               dst_transform=transform, dst_crs="EPSG:4326", tolerance=0)
    out_lai = np.full((height, width), NODATA, "float32")
    out_scf = np.full((height, width), QC_NODATA, "uint8")
    reproject(lai, out_lai, src_nodata=NODATA, dst_nodata=NODATA, resampling=resampling, **src)
    # Classes are never averaged. With 'average' LAI, report the worst class that contributed.
    scf_method = Resampling.nearest if resampling == Resampling.nearest else Resampling.max
    reproject(scf, out_scf, src_nodata=QC_NODATA, dst_nodata=QC_NODATA,
              resampling=scf_method, **src)
    bad = (out_lai == NODATA) | (out_scf == QC_NODATA)
    out_lai[bad], out_scf[bad] = NODATA, QC_NODATA
    return out_lai, out_scf


def merge_rank(scf):
    """Rank used when sensors are merged: lowest wins, equal ranks are averaged.

    Main-algorithm classes 0 and 1 (saturated) rank equally. Saturated values are the high
    ones, so preferring class 0 would pull dense vegetation low.
    """
    return np.where(scf == 1, 0, scf).astype("uint8")


def combine(layers):
    """Average the sensors with the best rank in each pixel; report their worst SCF class."""
    best = np.minimum.reduce([merge_rank(s) for _, s in layers])
    total = np.zeros(best.shape, "float32")
    count = np.zeros(best.shape, "uint8")
    used = np.zeros(best.shape, "uint8")
    for lai, scf in layers:
        use = (merge_rank(scf) == best) & (scf != QC_NODATA)
        total[use] += lai[use]
        count += use
        used[use] = np.maximum(used[use], scf[use])
    lai = np.full(best.shape, NODATA, "float32")
    np.divide(total, count, out=lai, where=count > 0)
    return lai, count, np.where(count > 0, used, QC_NODATA).astype("uint8")


# ---------- output ----------
def open_work_file(path, grid, dtype, nodata, tags, description):
    """Plain tiled GeoTIFF filled block by block. Blocks never written read back as nodata."""
    transform, width, height = grid
    dst = rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=1,
                        dtype=dtype, crs="EPSG:4326", transform=transform, nodata=nodata,
                        tiled=True, blockxsize=512, blockysize=512, sparse_ok=True,
                        bigtiff="IF_SAFER")
    dst.set_band_description(1, description)
    dst.update_tags(**tags)
    return dst


def to_cog(src, dst, dtype):
    rio_copy(src, dst, driver="COG", compress="DEFLATE", predictor="YES", blocksize=512,
             overview_resampling="AVERAGE" if dtype == "float32" else "NEAREST",
             num_threads="ALL_CPUS", bigtiff="IF_SAFER")


def in_order(pool, func, items, limit):
    """Like pool.map, but holds at most `limit` results so memory stays bounded."""
    queue = deque()
    for item in items:
        queue.append(pool.submit(func, item))
        if len(queue) >= limit:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def composite(sensor_paths, grid, qc_opts, resampling, files, workers):
    """Fill the open work files (lai, count, scf) and return summary statistics."""
    def work(item):
        window, sub = item
        layers = [sensor_mosaic(p, sub, qc_opts, resampling) for p in sensor_paths]
        layers = [x for x in layers if x is not None]
        return window, combine(layers) if layers else None

    n, total, low, high = 0, 0.0, math.inf, -math.inf
    with ThreadPoolExecutor(workers) as pool:
        for window, result in in_order(pool, work, blocks(grid), 2 * workers):
            if result is None:
                continue
            for dst, data in zip(files, result):
                dst.write(data, 1, window=window)
            v = result[0][result[1] > 0]
            if v.size:
                n, total = n + v.size, total + float(v.sum(dtype="float64"))
                low, high = min(low, float(v.min())), max(high, float(v.max()))
    return n, total, low, high


# ---------- search and download ----------
def newest_per_tile(names):
    """Keep the latest production of each product/day/tile."""
    best = {}
    for n in names:
        i = parse_name(n)
        key = (i["product"], i["day"], i["h"], i["v"])
        if key not in best or i["made"] > parse_name(best[key])["made"]:
            best[key] = n
    return sorted(best.values())


def search(product, bbox, start, grid):
    import earthaccess
    found = earthaccess.search_data(short_name=product, version=version_of(product),
                                    bounding_box=tuple(bbox),
                                    temporal=(start.isoformat(), start.isoformat()))
    by_name = {}
    for g in found:
        name = data_link(g).rsplit("/", 1)[-1]
        # a temporal search can also return a neighbouring period, so match the start day
        i = parse_name(name)
        # and NASA's footprints include tiles that only touch the box
        if i["day"] == start.strftime("%Y%j") and tile_needed(i["h"], i["v"], grid):
            by_name[name] = g
    return {n: by_name[n] for n in newest_per_tile(by_name)}


def is_readable(path) -> bool:
    try:
        read_tile(path)
        return True
    except (OSError, ValueError, KeyError):
        return False


def fetch(granules: dict, cache: Path, check=is_readable) -> list[Path]:
    """Return local paths, downloading only what is missing or damaged."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = [cache / n for n in granules]
    with ThreadPoolExecutor(6) as pool:
        good = list(pool.map(check, paths))
    todo = [p for p, ok in zip(paths, good) if not ok]
    print(f"  {len(paths) - len(todo)} cached, {len(todo)} to download")
    if todo:
        import earthaccess
        # Uses saved credentials only; run `earthaccess.login(persist=True)` once beforehand.
        auth = earthaccess.login(strategy="netrc")
        if not auth.authenticated:
            raise SystemExit("Earthdata login failed; see README.md")
        for p in todo:
            p.unlink(missing_ok=True)
        earthaccess.download([granules[p.name] for p in todo], str(cache), threads=6)
        broken = [p.name for p in todo if not check(p)]
        if broken:
            raise SystemExit(f"Download incomplete or unreadable: {broken}")
    return paths


# ---------- command line ----------
def int_list(allowed):
    def parse(text):
        try:
            vals = sorted({int(x) for x in text.split(",")})
        except ValueError:
            raise argparse.ArgumentTypeError("use comma-separated integers, e.g. 0,1")
        if not set(vals) <= set(allowed):
            raise argparse.ArgumentTypeError(f"allowed values are {list(allowed)}")
        return vals
    return parse


def add_qc_args(p):
    p.add_argument("--scf-qc", type=int_list(range(5)), default=[0, 1],
                   help="0 best, 1 saturated, 2 empirical (geometry), 3 empirical (other)")
    p.add_argument("--cloud", type=int_list(range(4)), default=None,
                   help="VIIRS: 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy "
                        "(default 0,1). MODIS: 0 clear, 1 cloudy, 2 mixed, 3 assumed clear "
                        "(default 0,3)")
    p.add_argument("--aerosol", type=int_list(range(4)), default=[0, 1, 2, 3],
                   help="VIIRS: 0 climatology, 1 low, 2 average, 3 high. "
                        "MODIS: 0 none or low, 1 average or high")
    p.add_argument("--drop-shadow", action="store_true",
                   help="remove cloud-shadow pixels (kept by default)")
    p.add_argument("--drop-internal-cloud", action="store_true",
                   help="MODIS only: remove pixels set in the internal cloud mask")
    for flag in ("cirrus", "snow", "dead-detector"):
        p.add_argument(f"--allow-{flag}", action="store_true")


def qc_from_args(a) -> dict:
    family = family_of(a.sensors)
    qc = dict(scf=a.scf_qc, cloud=a.cloud or CLEAR[family], aerosol=a.aerosol,
              shadow=not a.drop_shadow, cirrus=a.allow_cirrus, snow=a.allow_snow,
              dead_detector=a.allow_dead_detector)
    # Only stored for MODIS: a new key would make existing VIIRS pipeline runs restack
    if family == "modis":
        qc["internal_cloud"] = not a.drop_internal_cloud
    elif a.drop_internal_cloud:
        raise SystemExit("--drop-internal-cloud applies to MODIS only")
    return qc


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    p.add_argument("--date", type=dt.date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument("--res", type=float, default=0.005, help="output pixel size, degrees")
    p.add_argument("--sensors", nargs="+", choices=SENSORS, default=list(VIIRS),
                   help="VIIRS (default: all three) or MODIS terra, aqua; not both")
    p.add_argument("--resampling", choices=["auto", "nearest", "average"], default="auto")
    add_qc_args(p)
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="blocks processed at once")
    p.add_argument("--tag", default="", help="suffix for output names")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    grid = make_grid(a.bbox, a.res)
    start, end = period_for(a.date)
    print(f"{a.date} falls in the 8-day period {start} to {end}; "
          f"grid {grid[1]} x {grid[2]} at {a.res} deg")
    qc_opts = qc_from_args(a)
    resampling = pick_resampling(a.res, a.resampling)

    timings, clock = {}, time.perf_counter()

    def lap(stage):
        nonlocal clock
        now = time.perf_counter()
        timings[stage] = timings.get(stage, 0) + now - clock
        clock = now

    used, sensor_paths, sources = [], [], []  # used: sensors that have tiles for this date
    for sensor in a.sensors:
        granules = search(SENSORS[sensor], a.bbox, start, grid)
        print(f"{sensor}: {len(granules)} tiles")
        lap("search")
        if not granules:
            continue
        paths = fetch(granules, a.cache)
        lap("download and file checks")
        used.append(sensor)
        sensor_paths.append(paths)
        sources += [p.name for p in paths]
    if not sensor_paths:
        raise SystemExit("No tiles found for that box, date and sensor choice")

    a.out.mkdir(parents=True, exist_ok=True)
    tags = dict(PERIOD_START=str(start), PERIOD_END=str(end), REQUESTED_DATE=str(a.date),
                SENSORS=",".join(used), QC_OPTIONS=str(qc_opts),
                RESAMPLING=resampling.name, SOURCE_FILES=",".join(sources))
    stem = f"{family_of(used)}_lai_{start:%Y%m%d}_{'-'.join(used)}{'_' + a.tag if a.tag else ''}"
    outputs = [("lai", "float32", NODATA, "Leaf area index (m2/m2)"),
               ("count", "uint8", None, "Sensors contributing to each pixel"),
               ("scfqc", "uint8", QC_NODATA, "SCF_QC algorithm class of the values used")]
    with tempfile.TemporaryDirectory(prefix="viirs_lai_") as tmp:
        work = [Path(tmp) / f"{name}.tif" for name, *_ in outputs]
        files = [open_work_file(w, grid, dtype, nodata, tags, desc)
                 for w, (_, dtype, nodata, desc) in zip(work, outputs)]
        try:
            n, total, low, high = composite(sensor_paths, grid, qc_opts, resampling,
                                            files, a.workers)
        finally:
            for f in files:
                f.close()
        lap("composite")
        for w, (name, dtype, *_) in zip(work, outputs):
            path = a.out / f"{stem}_{name}.tif"
            to_cog(w, path, dtype)
            print("wrote", path)
        lap("write COGs")
    if n:
        print(f"valid pixels {n / (grid[1] * grid[2]):.1%}; LAI min {low:.2f} "
              f"mean {total / n:.2f} max {high:.2f}")
    else:
        print("WARNING: no pixel passed the QC settings")
    print("timing: " + "; ".join(f"{k} {v:.1f} s" for k, v in timings.items())
          + f"; total {sum(timings.values()):.1f} s")


if __name__ == "__main__":
    main()
