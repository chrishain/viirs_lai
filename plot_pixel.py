"""Plot the gap-filled LAI time series of one pixel, and save its values as a CSV.

Reads the maps in RUN/composites, so it works for VIIRS, MODIS and joined runs.

    python plot_pixel.py --run /scratch/lai_conus_joined --lat 35.05 --lon -83.43 \\
        --start 2000-02-18 --end 2026-12-19
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")  # thousands of maps per folder

import numpy as np
import rasterio
from rasterio.windows import Window

LAYERS = ("method", "pctobs", "gap", "sigma", "source", "smooth")  # a run has method or pctobs, not both
METHODS = {0: "observed", 1: "normal + anomaly", 2: "normal only", 3: "not filled"}
SOURCES = {1: "Terra", 2: "Aqua", 3: "Terra + Aqua", 4: "Suomi NPP", 5: "NOAA-20"}
SENSORS = {"terra": "Terra", "aqua": "Aqua", "snpp": "Suomi NPP", "noaa20": "NOAA-20", "noaa21": "NOAA-21"}
COLORS = {"MODIS": "#257de0", "Suomi NPP": "#f47230", "NOAA-20": "#00b894"}
INK, SOFT, GRID, AXIS, LINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
COLUMNS = ["date", "lai", "status", "satellite", "expected_error", "gap_periods", "percent_observed",
           "smoothed"]


def find_maps(folder, start, end):
    """[(date, path of the LAI map)] for periods that overlap start to end."""
    maps = []
    for p in folder.glob("*_lai_filled_*_lai.tif"):
        day = dt.datetime.strptime(re.search(r"_(\d{8})_lai\.tif$", p.name)[1], "%Y%m%d").date()
        last = min(day + dt.timedelta(days=7), dt.date(day.year, 12, 31))
        if last >= start and day <= end:
            maps.append((day, p))
    maps.sort()
    if len({p.name.split("_lai_filled_")[0] for _, p in maps}) > 1:
        raise SystemExit(f"{folder} holds maps from more than one kind of run")
    return maps


def read_pixel(path, lon, lat):
    """Value at a point, or None for no data or a missing layer."""
    if not path.exists():
        return None
    with rasterio.open(path) as f:
        row, col = f.index(lon, lat)
        if not (0 <= row < f.height and 0 <= col < f.width):
            b = f.bounds
            raise SystemExit(f"{lat}, {lon} is outside the maps, which cover latitude {b.bottom:g} "
                             f"to {b.top:g} and longitude {b.left:g} to {b.right:g}")
        value = f.read(1, window=Window(col, row, 1, 1))[0, 0]
        return None if value == f.nodata else float(value)


def read_date(item, lon, lat, satellite):
    day, path = item
    v = {k: read_pixel(path.with_name(path.name[:-len("lai.tif")] + f"{k}.tif"), lon, lat)
         for k in LAYERS}
    lai = read_pixel(path, lon, lat)
    if v["method"] is not None:
        status = METHODS[int(v["method"])]
    elif v["pctobs"] is not None:  # coarse maps mix observed and filled pixels
        status = "observed" if v["pctobs"] >= 50 else "filled"
    else:
        status = "no data"
    seen = status == "observed" and lai is not None
    if v["source"] is not None:
        satellite = SOURCES.get(int(v["source"]), "")
    return dict(date=day, lai=lai, status=status, satellite=satellite if seen else "",
                expected_error=None if seen else v["sigma"], gap_periods=v["gap"],
                percent_observed=v["pctobs"], smoothed=v["smooth"])


def read_series(folder, lon, lat, start, end, threads=16):
    maps = find_maps(folder, start, end)
    if not maps:
        raise SystemExit(f"No LAI maps for {start} to {end} in {folder}")
    with rasterio.open(maps[0][1]) as f:
        names = f.tags().get("SENSORS", "").split(",")
        row, col = f.index(lon, lat)
        centre = f.xy(row, col)
    read_pixel(maps[0][1], lon, lat)  # stop here if the point is outside the maps
    satellite = " + ".join(SENSORS.get(n, n) for n in names if n)
    with ThreadPoolExecutor(threads) as pool:
        rows = list(pool.map(lambda m: read_date(m, lon, lat, satellite), maps))
    if all(r["lai"] is None for r in rows):
        raise SystemExit(f"No LAI at {lat}, {lon} on any date: water, city or bare ground, or "
                         "outside the processed tiles")
    return rows, centre


def write_csv(rows, path):
    text = lambda k, v: "" if v is None else f"{v:g}" if k == "gap_periods" else (
        f"{v:.2f}" if isinstance(v, float) else v)
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(COLUMNS)
        out.writerows([text(k, r[k]) for k in COLUMNS] for r in rows)


def draw(rows, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    seen = [r for r in rows if r["status"] == "observed" and r["lai"] is not None]
    filled = [r for r in rows if r["status"] != "observed" and r["lai"] is not None]
    size = 5.5 if len(rows) <= 150 else 4 if len(rows) <= 500 else 2.8
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=150)

    days, lai, smoothed = [], [], []  # break the lines where a map is missing
    for r in rows:
        if days and (r["date"] - days[-1]).days > 8:
            days.append(days[-1] + dt.timedelta(days=1))
            lai.append(np.nan)
            smoothed.append(np.nan)
        days.append(r["date"])
        lai.append(np.nan if r["lai"] is None else r["lai"])
        smoothed.append(np.nan if r["smoothed"] is None else r["smoothed"])
    if np.isfinite(smoothed).any():  # replaces the line that joins the dots
        ax.plot(days, smoothed, color=INK, lw=1.8 if len(rows) <= 500 else 1, zorder=5,
                solid_joinstyle="round", label="Smoothed")
    else:
        ax.plot(days, lai, color=LINE if len(rows) <= 500 else AXIS, lw=1.3 if len(rows) <= 500 else 0.8, zorder=2,
                solid_joinstyle="round")
    if filled:
        errors = [r["expected_error"] or 0 for r in filled]
        below = [min(e, r["lai"]) for e, r in zip(errors, filled)]  # LAI can't be negative
        ax.errorbar([r["date"] for r in filled], [r["lai"] for r in filled], yerr=[below, errors],
                    fmt="o", ms=size, mfc="white", mec=SOFT, mew=0.9, ecolor=AXIS, elinewidth=0.8,
                    zorder=3, label="Filled, with expected error")
    groups = {}
    for r in seen:
        name = r["satellite"]
        groups.setdefault("MODIS" if "Terra" in name or "Aqua" in name else name, []).append(r)
    for name in sorted(groups, key=lambda n: (list(COLORS) + [n]).index(n)):
        ax.plot([r["date"] for r in groups[name]], [r["lai"] for r in groups[name]], "o", ms=size,
                color=COLORS.get(name, "#6a4ce2"), mec="white", mew=0.4, zorder=4,
                label=f"Observed, {name or 'satellite unknown'}")

    ax.set_ylim(bottom=0)
    ax.margins(x=0.01)
    ax.set_ylabel("Leaf area index (m²/m²)", color=SOFT)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=14)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(AXIS)
    ax.tick_params(colors=SOFT, length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.008, 1.0), ncols=5, frameon=False,
              labelcolor=SOFT, fontsize=9, handletextpad=0.3, columnspacing=1.5)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run folder, or a folder of its maps")
    p.add_argument("--lat", type=float, required=True, help="degrees north")
    p.add_argument("--lon", type=float, required=True, help="degrees east, so negative in the US")
    p.add_argument("--start", type=dt.date.fromisoformat, required=True, metavar="YYYY-MM-DD")
    p.add_argument("--end", type=dt.date.fromisoformat, required=True, metavar="YYYY-MM-DD")
    p.add_argument("--out", type=Path, help="plot file, .png or .pdf (default: a name made from "
                                            "the point and dates, in the current folder)")
    a = p.parse_args(argv)
    if a.end < a.start:
        raise SystemExit("--end is before --start")
    folder = a.run / "composites" if (a.run / "composites").is_dir() else a.run
    rows, (x, y) = read_series(folder, a.lon, a.lat, a.start, a.end)
    out = a.out or Path(f"lai_{a.lat:g}_{a.lon:g}_{a.start:%Y%m%d}_{a.end:%Y%m%d}.png")
    if out.suffix.lower() not in (".png", ".pdf"):
        raise SystemExit("--out must end in .png or .pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    place = f"{abs(y):.4f}°{'N' if y >= 0 else 'S'}, {abs(x):.4f}°{'E' if x >= 0 else 'W'}"
    write_csv(rows, out.with_suffix(".csv"))
    draw(rows, f"Leaf area index at {place}", out)
    n = sum(r["status"] == "observed" and r["lai"] is not None for r in rows)
    have = sum(r["lai"] is not None for r in rows)
    print(f"{len(rows)} periods from {rows[0]['date']} to {rows[-1]['date']}: {n} observed, "
          f"{have - n} filled, {len(rows) - have} without a value")
    print(f"wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
