"""Run the whole gap-fill pipeline on one large machine, without a job scheduler.

    python run_local.py --run /scratch/lai_se --bbox -92 24 -75 37 --sensors noaa20 \\
        --clim-years 2018 2024 --dates 2025-07-04

With --join MODIS SNPP NOAA20 (three finished run folders) it makes one adjusted record instead.

Options not listed below go to the plan step (see: python pipeline.py plan --help). To carry
on with a run that is already planned, give only --run. Finished work is skipped, so the same
command can be repeated after a failure or to add dates.

Several tiles are handled at once, each by its own pipeline.py process with a log file in
RUN/logs. Each tile is processed as soon as its own download finishes.
"""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pipeline as pl

PIPE = Path(__file__).with_name("pipeline.py")
MAX_TILE_WORKERS = pl.SIZE // pl.ROWS  # a tile is split into this many strips
MERGE_WORKERS, MERGE_GB = 8, 8

_children, _lock, _stopping = set(), threading.RLock(), threading.Event()


# ---------- sharing out the machine ----------
def available_gb():
    """Memory free now, or None if it can't be read."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
        s = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return s.free / 2 ** 30
    return None


def tile_gb(workers, years, dates) -> float:
    """Memory one tile needs, given the record length and the most dates filled in one year.

    Measured on h11v05: a worker peaks at 1.27 GB with 7 years and 1.37 GB with 14, one- or
    two-sided. The fill step also holds a whole year of filled dates.
    """
    return 1 + 0.04 * dates + workers * (1.3 + 0.02 * years)


def share(cores, memory, tiles, years, dates):
    """(tiles at once, workers per tile) that fit the cores and memory."""
    jobs = max(1, min(tiles, cores // 4))
    workers = max(1, min(MAX_TILE_WORKERS, cores // jobs))
    while memory is not None and jobs * tile_gb(workers, years, dates) > memory:
        if workers > 4:
            workers -= 1
        elif jobs > 1:
            jobs -= 1
        elif workers > 1:
            workers -= 1
        else:
            break  # one tile, one worker: nothing left to reduce
    return jobs, workers


# ---------- running steps ----------
def stop_children():
    """End running steps and their workers, and keep queued ones from starting."""
    _stopping.set()
    with _lock:
        for p in _children:
            if p.poll() is not None:
                continue
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                try:
                    os.killpg(p.pid, signal.SIGTERM)  # the step and its own workers
                except ProcessLookupError:
                    pass


def on_signal(number, _):
    print("stopping; run the same command again to carry on", flush=True)
    stop_children()  # before the thread pools, which would otherwise wait for every job
    raise SystemExit(128 + number)


def run_step(run, step, name, *options) -> bool:
    """Run one pipeline.py step with its output in a log file. Returns True on success."""
    log = run.dir / "logs" / f"{step}_{name}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               HDF5_USE_FILE_LOCKING="FALSE", PYTHONUNBUFFERED="1")
    start = time.time()
    with open(log, "w") as out:
        with _lock:
            if _stopping.is_set():
                return False
            p = subprocess.Popen(
                [sys.executable, str(PIPE), step, "--run", str(run.dir), *map(str, options)],
                stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=os.name != "nt")
            _children.add(p)
        code = p.wait()
        with _lock:
            _children.discard(p)
    if _stopping.is_set():
        return False
    minutes = (time.time() - start) / 60
    print(f"  {step:8s} {name}  {'done' if code == 0 else 'FAILED'}  {minutes:.1f} min", flush=True)
    if code:
        tail = log.read_text(errors="replace").strip().splitlines()[-3:]
        print("".join(f"      {line}\n" for line in tail) + f"      log: {log}", flush=True)
    return code == 0


def tile_name(tile) -> str:
    return "h{:02d}v{:02d}".format(*tile)


def finish(step, failed):
    if failed:
        raise SystemExit(f"{len(failed)} {step} job(s) failed: {', '.join(sorted(failed))}. "
                         "Fix the cause and run the same command again.")


def run_many(run, step, items, at_once, *options, done=None):
    """items: (index, name) pairs. done(name) is called as each one succeeds."""
    with ThreadPoolExecutor(at_once) as pool:
        jobs = {pool.submit(run_step, run, step, name, "--index", i, *options): name
                for i, name in items}
        failed = []
        for f in as_completed(jobs):
            if not f.result():
                failed.append(jobs[f])
            elif done:
                done(jobs[f])
        finish(step, failed)


def download_and_process(run, a, jobs, workers):
    tiles = [(i, tile_name(t)) for i, t in enumerate(run.tiles)]
    options = ["--workers", workers] + ([] if a.keep_raw else ["--delete-raw"])
    failed = {"download": [], "process": []}
    with ThreadPoolExecutor(a.downloads) as net, ThreadPoolExecutor(jobs) as cpu:
        def start(i, name):
            return cpu.submit(run_step, run, "process", name, "--index", i, *options)

        working = {}
        if a.no_download:
            working = {start(i, n): n for i, n in tiles}
        else:
            fetching = {net.submit(run_step, run, "download", n, "--index", i): (i, n)
                        for i, n in tiles}
            for f in as_completed(fetching):
                i, name = fetching[f]
                if f.result():
                    working[start(i, name)] = name
                else:
                    failed["download"].append(name)
        failed["process"] = [working[f] for f in as_completed(working) if not f.result()]
    finish("download", failed["download"])
    finish("process", failed["process"])


def join_and_process(run, a, jobs, workers):
    """A joined run reads three finished runs: match every tile, fit the adjustments, stack."""
    tiles = [(i, tile_name(t)) for i, t in enumerate(run.tiles)]
    run_many(run, "match", tiles, jobs, "--workers", workers)
    finish("adjust", [] if run_step(run, "adjust", "all") else ["all"])
    run_many(run, "process", tiles, jobs, "--workers", workers)


# ---------- what still needs doing ----------
def modified(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def fit_settings(run):
    return dict(tiles=[list(t) for t in run.tiles], two_sided=run.two_sided)


def merge_settings(run):
    return {k: run.cfg[k] for k in ("bbox", "res", "resampling")} | dict(
        tiles=[list(t) for t in run.tiles])


def needs_fit(run, record) -> bool:
    params = modified(run.dir / "params.npz")
    return record.get("fit") != fit_settings(run) or params == 0 or any(
        modified(run.tile_dir(t) / "clim.json") > params for t in run.tiles)


def needs_fill(run, tile) -> bool:
    folder = run.tile_dir(tile)
    newest = max(modified(p) for p in (run.dir / "params.npz", folder / "clim.json",
                                       folder / "stacked.json"))
    return any(modified(run.filled(tile, d)) < newest or not run.filled(tile, d).exists()
               for d in run.dates)


def needs_merge(run, date, record) -> bool:
    out = modified(run.composite_path(date, "sigma"))  # the last layer written
    return out == 0 or record.get("merge", {}).get(str(date)) != merge_settings(run) or any(
        modified(run.filled(t, date)) > out for t in run.tiles)


def smooth_settings(run):
    return merge_settings(run) | {"method": pl.SMOOTH_TEXT}  # a new method redoes the maps


def needs_smooth(run, date, record, filled) -> bool:
    """filled: when each date was last filled."""
    out = modified(run.composite_path(date, "smooth"))
    return out == 0 or record.get("smooth", {}).get(str(date)) != smooth_settings(run) or any(
        filled[d] > out for d in pl.smooth_dates(run, date))


# ---------- command line ----------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="folder for this run; can grow large")
    p.add_argument("--cores", type=int, default=max(1, pl.default_workers() - 4),
                   help="cores to use (default: all but 4)")
    p.add_argument("--mem-gb", type=float,
                   help="memory to use (default: 80%% of what is free at the start)")
    p.add_argument("--downloads", type=int, default=4, help="tiles to download at once")
    p.add_argument("--no-download", action="store_true",
                   help="use the files already downloaded, without contacting NASA")
    p.add_argument("--keep-raw", action="store_true",
                   help="keep downloaded files after each tile is processed")
    p.add_argument("--smooth", action="store_true",
                   help="also make a smoothed LAI map for every date, *_smooth.tif")
    p.add_argument("--smooth-only", action="store_true",
                   help="make just the smoothed maps of a run that is already filled")
    p.add_argument("--dry-run", action="store_true",
                   help="show how the machine would be shared, then stop")
    return p


def main(argv=None):
    a, plan_args = build_parser().parse_known_args(argv)
    if min(a.cores, a.downloads) < 1:
        raise SystemExit("--cores and --downloads must be at least 1")
    if plan_args:
        pl.main(["plan", "--run", str(a.run), *plan_args])
    run = pl.Run(a.run)
    if a.smooth or a.smooth_only:
        for d in run.dates:  # stop now rather than after hours of filling
            pl.smooth_dates(run, d)
    memory = a.mem_gb
    if memory is None and (free := available_gb()) is not None:
        memory = 0.8 * free
    busiest = max(Counter(d.year for d in run.dates).values())
    size = len(run.clim_years), busiest
    jobs, workers = share(a.cores, memory, len(run.tiles), *size)
    merges = max(1, min(len(run.dates), a.cores // MERGE_WORKERS,
                        int(memory // MERGE_GB) if memory is not None else a.cores))
    print(f"{len(run.tiles)} tiles, {len(run.dates)} dates on {a.cores} cores"
          + (f" and {memory:.0f} GB" if memory is not None else "")
          + f": {jobs} tiles at once with {workers} workers each, "
          f"about {jobs * tile_gb(workers, *size):.0f} GB")
    if a.dry_run:
        return
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, on_signal)
    record_path = run.dir / "local.json"
    record = pl.load_json(record_path, {})
    begin = time.time()
    def map_step(step, settings, needed):
        dates = [(i, str(d)) for i, d in enumerate(run.dates) if needed(d)]
        print(f"{step}: {len(dates)} of {len(run.dates)} dates need it", flush=True)

        def made(date):  # saved one by one, so a crash doesn't lose the finished ones
            record.setdefault(step, {})[date] = settings(run)
            pl.save_json(record_path, record)

        run_many(run, step, dates, merges, "--workers", min(MERGE_WORKERS, a.cores), done=made)

    try:
        if not a.smooth_only:
            print("match, adjust and process" if run.joined else "download and process", flush=True)
            (join_and_process if run.joined else download_and_process)(run, a, jobs, workers)

            if needs_fit(run, record):
                print("fit", flush=True)
                finish("fit", [] if run_step(run, "fit", "all") else ["all"])
                record["fit"] = fit_settings(run)
                pl.save_json(record_path, record)

            todo = [(i, tile_name(t)) for i, t in enumerate(run.tiles) if needs_fill(run, t)]
            print(f"fill: {len(todo)} of {len(run.tiles)} tiles need it", flush=True)
            run_many(run, "fill", todo, jobs, "--workers", workers)
            map_step("merge", merge_settings, lambda d: needs_merge(run, d, record))
        if a.smooth or a.smooth_only:
            filled = {d: max(modified(run.filled(t, d)) for t in run.tiles) for d in run.dates}
            map_step("smooth", smooth_settings, lambda d: needs_smooth(run, d, record, filled))
    finally:
        stop_children()  # nothing may keep running in the background
    print(f"finished in {(time.time() - begin) / 60:.1f} min; "
          f"results in {shlex.quote(str(run.dir / 'composites'))}")


if __name__ == "__main__":
    main()
