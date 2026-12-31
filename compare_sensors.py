"""Compare LAI from different satellites on the same pixels and dates, for one tile.

    python compare_sensors.py extract --out DIR --source terra=RAWDIR --source snpp=RAWDIR ...
    python compare_sensors.py report  --out DIR

extract keeps every 12th row of each file after the default quality filters. report gives the
mean difference between each pair by year, season and land cover. Rerunning extract skips
sensors that are already done; delete DIR/SENSOR.npz to redo one.
"""
import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np

import gapfill as gf
import pipeline as pl
import viirs_lai as vl

PREFIX = {"terra": "MOD15A2H", "aqua": "MYD15A2H", "snpp": "VNP15A2H",
          "noaa20": "VJ115A2H", "noaa21": "VJ215A2H"}
GROUPS = {"All": range(1, 9), "Crops and grass": (1, 3), "Savanna": (4,), "Broadleaf forest": (5, 6),
          "Needleleaf forest": (7, 8)}
STEP = 12


def default_qc(sensor):
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="+")
    vl.add_qc_args(p)
    return vl.qc_from_args(p.parse_args(["--sensors", sensor]))


def read_rows(job):
    path, i, qc = job
    t = vl.read_tile(path)
    good = vl.qc_mask(t["qc"], t["extra"], **qc) & (t["lai"] <= 100)
    pick = slice(STEP // 2, None, STEP)
    lai = np.where(good, t["lai"], gf.MISSING)[pick].astype("uint8")
    # 0 main algorithm, 1 main algorithm with saturation
    return i, lai, (t["qc"][pick] & 7).astype("uint8")


def extract(a):
    a.out.mkdir(parents=True, exist_ok=True)
    first, last = a.years
    years = range(first, last + 1)
    for source in a.source:
        sensor, folder = source.split("=", 1)
        done = a.out / f"{sensor}.npz"
        if done.exists():
            print(f"{sensor}: already extracted")
            continue
        jobs, qc = [], default_qc(sensor)
        for f in sorted(Path(folder).rglob(f"{PREFIX[sensor]}.A*.h*")):
            y, d = (int(x) for x in re.search(r"\.A(\d{4})(\d{3})\.", f.name).groups())
            if y in years:
                jobs.append((f, (y - first) * gf.PERIODS + (d - 1) // 8, qc))
        if not jobs or len({j[1] for j in jobs}) != len(jobs):
            raise SystemExit(f"{sensor}: no files, or two files for one period, in {folder}")
        lai = np.full((len(years) * gf.PERIODS, pl.SIZE // STEP, pl.SIZE), gf.MISSING, "uint8")
        flag = np.full_like(lai, gf.MISSING)
        for i, x, k in pl.run_jobs(read_rows, iter(jobs), a.workers):
            lai[i], flag[i] = x, k
        pl.save(done, lambda f: np.savez_compressed(f, lai=lai, flag=flag, years=np.array(years)))
        print(f"{sensor}: {len(jobs)} files")


def pair_sums(a, b, biome, keep=None):
    """n, sum of a, sum of b, sum of squared difference; by period and biome."""
    out = np.zeros((4, len(a), 9))
    for t in range(len(a)):
        ok = (a[t] != gf.MISSING) & (b[t] != gf.MISSING) & (biome > 0) & (biome < 9)
        if keep is not None:
            ok &= keep[t]
        x, y, k = a[t][ok] * gf.SCALE, b[t][ok] * gf.SCALE, biome[ok]
        for j, w in enumerate((np.ones(k.size), x, y, (y - x) ** 2)):
            out[j, t] = np.bincount(k, w, 9)
    return out


def report(a):
    names = [s for s in PREFIX if (a.out / f"{s}.npz").exists()]
    data = {s: np.load(a.out / f"{s}.npz") for s in names}
    data = {s: {k: z[k] for k in ("lai", "flag", "years")} for s, z in data.items()}
    years = data[names[0]]["years"]
    biome = np.load(a.biome)[STEP // 2::STEP].astype(int)
    season = np.tile(gf.SEASON, len(years))
    year = np.repeat(years, gf.PERIODS)
    lines = ["# Sensor comparison on matched pixels", "",
             "Mean LAI difference, second sensor minus first."]
    for title, flagged in (("All accepted retrievals", False),
                           ("Main algorithm without saturation, both sensors", True)):
        lines += ["", f"## {title}"]
        for g, ids in GROUPS.items():
            for s, label in enumerate(gf.SEASONS):
                if g == "All" and label != "JJA" or g != "All" and flagged and label != "JJA":
                    continue
                rows = []
                for x, y in combinations(names, 2):
                    key = (x, y, flagged)
                    if key not in CACHE:
                        keep = (data[x]["flag"] == 0) & (data[y]["flag"] == 0) if flagged else None
                        CACHE[key] = pair_sums(data[x]["lai"], data[y]["lai"], biome, keep)
                    q = CACHE[key][:, :, list(ids)].sum(2)
                    cells = []
                    for yr in years:
                        n, sx, sy, _ = q[:, (year == yr) & (season == s)].sum(1)
                        cells.append(f"{(sy - sx) / n:+.2f}" if n >= 1000 else "")
                    rows.append(f"| {y} - {x} | " + " | ".join(cells) + " |")
                lines += ["", f"**{g}, {label}**", "", "| Pair | " + " | ".join(map(str, years)) + " |",
                          "|---" * (len(years) + 1) + "|", *rows]
    text = "\n".join(lines) + "\n"
    pl.save(a.out / "comparison.md", lambda f: f.write(text.encode()))
    print(text)


CACHE = {}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="step", required=True)
    e, r = s.add_parser("extract"), s.add_parser("report")
    for q in (e, r):
        q.add_argument("--out", type=Path, required=True)
    e.add_argument("--source", action="append", required=True, metavar="SENSOR=FOLDER")
    e.add_argument("--years", type=int, nargs=2, default=(2012, 2025))
    e.add_argument("--workers", type=int, default=3)
    r.add_argument("--biome", type=Path, required=True, help="biome.npy of the tile")
    a = p.parse_args(argv)
    {"extract": extract, "report": report}[a.step](a)


if __name__ == "__main__":
    main()
