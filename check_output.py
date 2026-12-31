"""Check a single-sensor, nearest-neighbour composite against its source tiles; make a map.

    python check_output.py output/viirs_lai_20240703_snpp_lai.tif --cache data
"""
import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform as warp_points
from rio_cogeo.cogeo import cog_validate

import viirs_lai as vl

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("lai_tif", type=Path)
p.add_argument("--cache", type=Path, default=Path("data"))
p.add_argument("--samples", type=int, default=200_000)
a = p.parse_args()

failed = False


def report(name, ok, detail=""):
    global failed
    failed |= not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


for kind in ("lai", "count", "scfqc"):
    f = a.lai_tif.with_name(a.lai_tif.name.replace("_lai.tif", f"_{kind}.tif"))
    ok, errors, warnings = cog_validate(f)
    report(f"COG valid: {f.name}", ok, f"{errors or ''} {warnings or ''}")

rng = np.random.default_rng(0)
with rasterio.open(a.lai_tif) as src:
    transform, tags, bounds, shape = src.transform, src.tags(), src.bounds, src.shape
    print("grid", src.width, "x", src.height, "res", src.res, "bounds", tuple(bounds))
    r, c = rng.integers(0, shape[0], a.samples), rng.integers(0, shape[1], a.samples)
    sampled = np.empty(a.samples, "float32")
    frac = np.empty(shape[0])
    n, total, low, high = 0, 0.0, np.inf, -np.inf
    for top in range(0, shape[0], 512):  # strips keep memory small for large outputs
        strip = src.read(1, window=Window(0, top, shape[1], min(512, shape[0] - top)))
        ok = strip != vl.NODATA
        frac[top:top + len(strip)] = ok.mean(axis=1)
        k = (r >= top) & (r < top + len(strip))
        sampled[k] = strip[r[k] - top, c[k]]
        v = strip[ok]
        if v.size:
            n, total = n + v.size, total + float(v.sum(dtype="float64"))
            low, high = min(low, v.min()), max(high, v.max())
    shrink = max(1, max(shape) / 3400)
    lai = src.read(1, out_shape=(round(shape[0] / shrink), round(shape[1] / shrink)))
if tags["RESAMPLING"] != "nearest" or "," in tags["SENSORS"]:
    raise SystemExit("The source comparison needs one sensor and nearest resampling")
valid = lai != vl.NODATA
report("LAI within 0-10", n > 0 and low >= 0 and high <= 10.001,
       f"min {low:.2f} mean {total / max(n, 1):.2f} max {high:.2f}, valid {frac.mean():.1%}")

# Independent point lookup: output pixel centre -> sinusoidal -> tile -> stored value and QC
qc_opts = ast.literal_eval(tags["QC_OPTIONS"])
lon, lat = transform * (c + 0.5, r + 0.5)
x, y = map(np.array, warp_points("EPSG:4326", vl.SINU, lon, lat))
expected = np.full(a.samples, vl.NODATA)
edge = np.zeros(a.samples, bool)
for name in tags["SOURCE_FILES"].split(","):
    i, t = vl.parse_name(name), vl.read_tile(a.cache / name)
    n = t["lai"].shape[0]
    col, row = ~vl.tile_transform(i["h"], i["v"], n) * (x, y)
    k = np.nonzero((col >= 0) & (col < n) & (row >= 0) & (row < n))[0]
    col, row = col[k], row[k]
    # within 5% of a pixel edge, rounding may legitimately choose either neighbour
    edge[k] = (np.abs(col % 1 - .5) > .45) | (np.abs(row % 1 - .5) > .45)
    col, row = col.astype(int), row.astype(int)
    dn = t["lai"][row, col]
    ok = vl.qc_mask(t["qc"][row, col], t["extra"][row, col], **qc_opts) & (dn <= vl.LAI_MAX_DN)
    expected[k] = np.where(ok, dn * t["scale"], vl.NODATA)
match = np.isclose(sampled, expected, atol=1e-3)
use = ~edge
rate, land = match[use].mean(), use & (expected != vl.NODATA)
report("sampled pixels match source files", rate > 0.999 and land.any(),
       f"{rate:.3%} of {use.sum()} points, {land.sum()} of them with an LAI value")

# Tile seams: compare the invalid fraction just around lat 30 (v05/v06 edge) with nearby rows
if bounds.bottom < 29.5 and bounds.top > 30.5:
    seam = round((bounds.top - 30) / -transform.e)
    near, around = frac[seam - 2:seam + 2], frac[seam - 40:seam + 40]
    report("no gap at the 30N tile edge", near.min() >= around.min() - 0.02,
           f"valid at edge {near.min():.1%}, nearby minimum {around.min():.1%}")

fig, ax = plt.subplots(figsize=(10, 7.5))
ax.set_facecolor("0.85")
im = ax.imshow(np.ma.masked_where(~valid, lai), cmap="YlGn", vmin=0, vmax=7,
               extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
               aspect=1 / np.cos(np.radians((bounds.top + bounds.bottom) / 2)),
               interpolation="nearest")
fig.colorbar(im, label="Leaf area index (m²/m²)", shrink=0.8)
ax.set(xlabel="Longitude", ylabel="Latitude",
       title=f"Leaf area index, {tags['PERIOD_START']} to {tags['PERIOD_END']} ({tags['SENSORS']})\n"
             "Grey: water, non-vegetated or removed by QC")
png = a.lai_tif.with_suffix(".png")
fig.savefig(png, dpi=150, bbox_inches="tight")
print("wrote", png)
raise SystemExit(failed)
