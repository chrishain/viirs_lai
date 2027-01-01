"""Offline tests for the single-machine runner. Steps run as real separate processes."""
import os
import subprocess
import sys
import threading
import time

import pytest

import pipeline as pl
import run_local as rl
from test_pipeline import N, TILES, layer, make_run  # noqa: F401 (make_run is a fixture)

# Stands in for pipeline.py: the same code on tiny tiles, without contacting NASA.
# The worker processes import this file again, so they get the tiny size too.
STAND_IN = f"""
import sys
sys.path.insert(0, {os.path.dirname(pl.__file__)!r})
import pipeline as pl
pl.SIZE, pl.ROWS = {N}, {N // 2}
def download(run, tile, a):
    if (run.dir / "break_download").exists() and tile == {TILES[1]}:
        raise SystemExit("no connection")
    print("downloaded")
pl.download = download
if __name__ == "__main__":
    pl.main()
"""


@pytest.fixture
def local(make_run, tmp_path, monkeypatch):  # noqa: F811
    run = make_run()
    pipe = tmp_path / "stand_in.py"
    pipe.write_text(STAND_IN)
    monkeypatch.setattr(rl, "PIPE", pipe)

    def go(*extra, workers=1):
        rl._stopping.clear()
        monkeypatch.setattr(rl, "share", lambda *_: (2, workers))  # both tiles at once
        rl.main(["--run", str(run.dir), "--cores", "4", "--mem-gb", "100", *extra])
    return run, go


def test_full_run_then_only_what_changed(local, capsys):
    run, go = local
    go("--keep-raw", workers=2)
    assert (layer(run, "lai") != pl.vl.NODATA).any()
    assert "finished" in capsys.readouterr().out

    go("--keep-raw")  # nothing changed, so nothing is refitted, filled or merged
    out = capsys.readouterr().out
    assert "fill: 0 of 2" in out and "merge: 0 of 1" in out and "fit      all" not in out

    cfg = pl.load_json(run.dir / "config.json")
    pl.save_json(run.dir / "config.json", {**cfg, "res": 0.1})
    go("--keep-raw")  # a new resolution only needs merging again
    out = capsys.readouterr().out
    assert "fill: 0 of 2" in out and "merge: 1 of 1" in out


def test_failed_download_is_reported_and_can_be_resumed(local, capsys):
    run, go = local
    (run.dir / "break_download").touch()
    with pytest.raises(SystemExit, match="1 download job.*h11v05"):
        go()
    assert "no connection" in capsys.readouterr().out
    assert pl.processed(run, TILES[0]) and not run.raw(TILES[0]).exists()  # the other finished
    assert not (run.dir / "params.npz").exists()
    (run.dir / "break_download").unlink()
    go()
    assert (layer(run, "lai") != pl.vl.NODATA).any()


def test_stopping_ends_running_and_queued_steps(local, tmp_path, monkeypatch):
    run, _ = local
    slow = tmp_path / "slow.py"
    slow.write_text("import time\nprint('started', flush=True)\ntime.sleep(120)\n")
    monkeypatch.setattr(rl, "PIPE", slow)
    rl._stopping.clear()
    results = []
    t = threading.Thread(target=lambda: results.append(rl.run_step(run, "fill", "x")))
    t.start()
    log = run.dir / "logs" / "fill_x.out"
    deadline = time.time() + 60
    while not (log.exists() and "started" in log.read_text()) and time.time() < deadline:
        time.sleep(0.1)
    rl.stop_children()
    t.join(30)
    assert results == [False] and not rl._children
    assert rl.run_step(run, "fill", "y") is False  # queued work doesn't start


@pytest.mark.parametrize("cores,memory,tiles", [
    (60, 400, 74), (60, 100, 74), (60, 400, 6), (60, 20, 6), (4, 1, 74), (1, None, 1)])
def test_share_fits_the_machine(cores, memory, tiles):
    jobs, workers = rl.share(cores, memory, tiles, 7, 1)
    assert jobs >= 1 and workers >= 1 and jobs * workers <= cores and jobs <= tiles
    assert memory in (None, 1) or jobs * rl.tile_gb(workers, 7, 1) <= memory


def test_plan_errors_stop_the_run(tmp_path):
    out = subprocess.run([sys.executable, rl.__file__, "--run", str(tmp_path / "r"), "--bboxx", "1"],
                         capture_output=True, text=True)
    assert out.returncode != 0 and not (tmp_path / "r").exists()


def test_crash_during_merge_keeps_the_finished_dates(local, capsys, monkeypatch):
    run, go = local
    cfg = pl.load_json(run.dir / "config.json")
    pl.save_json(run.dir / "config.json", {**cfg, "dates": ["2025-06-26", "2025-07-04"]})
    real = rl.run_step
    monkeypatch.setattr(rl, "run_step", lambda r, step, name, *o: (
        False if (step, name) == ("merge", "2025-07-04") else real(r, step, name, *o)))
    with pytest.raises(SystemExit, match="1 merge job"):
        go("--keep-raw")
    monkeypatch.setattr(rl, "run_step", real)
    capsys.readouterr()
    go("--keep-raw")
    out = capsys.readouterr().out
    assert "fill: 0 of 2" in out and "merge: 1 of 2" in out


def test_smooth_only_uses_the_finished_run(local, capsys):
    run, go = local
    cfg = pl.load_json(run.dir / "config.json")
    with pytest.raises(SystemExit, match="--date-range"):
        go("--smooth")  # a single date can't be smoothed, and this is said before any work
    pl.save_json(run.dir / "config.json", {**cfg, "dates": ["2025-06-26", "2025-07-04", "2025-07-12"]})
    go("--keep-raw")
    done = {p.name: p.stat().st_mtime_ns for p in (run.dir / "composites").iterdir()}
    capsys.readouterr()
    go("--smooth-only")
    out = capsys.readouterr().out
    assert "smooth: 3 of 3" in out and "fill" not in out and "download" not in out
    now = {p.name: p.stat().st_mtime_ns for p in (run.dir / "composites").iterdir()}
    assert len(now) == len(done) + 3 and all(now[k] == v for k, v in done.items())
    record = pl.load_json(run.dir / "local.json")
    for d in record["smooth"]:
        record["smooth"][d].pop("method")  # maps from before outliers were removed are made again
    pl.save_json(run.dir / "local.json", record)
    go("--smooth-only")
    assert "smooth: 3 of 3" in capsys.readouterr().out
    go("--smooth", "--keep-raw")
    out = capsys.readouterr().out
    assert "fill: 0 of" in out and "merge: 0 of 3" in out and "smooth: 0 of 3" in out
