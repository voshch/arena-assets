import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from arena_assets.utils import workers
from arena_assets.utils.workers import feed

WORKER = """
import os, sys, time
from pathlib import Path
from arena_assets.utils.workers import serve

def work(job):
    seconds, folder = job.split(" ", 1)
    (Path(folder) / f"{os.getpid()}.pid").touch()
    time.sleep(float(seconds))

serve(work)
"""

PARENT = """
import sys
from arena_assets.utils.workers import feed

try:
    feed("slow_worker", [(f"60 {sys.argv[1]}", f"job {index}") for index in range(8)], print, lambda job, reason: reason)
except KeyboardInterrupt:
    raise SystemExit(130)
"""


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "slow_worker.py").write_text(textwrap.dedent(WORKER))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path / "code"), *sys.path]))
    (tmp_path / "pids").mkdir()
    return tmp_path / "pids"


def started(folder: Path) -> list[int]:
    return [int(path.stem) for path in folder.iterdir()]


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def wait_for(condition, seconds: float = 20.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def test_a_long_job_is_finished_after_the_other_workers_ended(folder: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1, 2})
    lines, lost = [], []
    assert feed("slow_worker", [(f"{seconds} {folder}", f"job {seconds}") for seconds in (3, 0, 0.1)], lines.append, lambda job, reason: lost.append(reason) or reason)
    assert [line.split("] ")[1].rsplit(" ", 2)[0] for line in lines][-1] == "job 3"
    assert len(lines) == 3 and not lost
    assert not any(alive(pid) for pid in started(folder))


def test_a_long_job_is_named_while_it_runs(folder: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(workers, "_REMIND_S", 0.5)
    lines: list[str] = []
    assert feed("slow_worker", [(f"3 {folder}", "big.dae")], lines.append, lambda job, reason: reason)
    *running, last = lines
    assert len(running) >= 3 and all(line.startswith("big.dae still running, ") for line in running)
    assert last.startswith("[1/1] big.dae ")


def test_a_stop_ends_the_running_jobs_and_starts_no_new_ones(folder: Path):
    lines: list[str] = []
    stopped_at: list[float] = []

    def stopped() -> bool:
        if started(folder) and not stopped_at:
            stopped_at.append(time.monotonic())
        return bool(stopped_at)

    assert not feed("slow_worker", [(f"60 {folder}", f"job {index}") for index in range(8)], lines.append, lambda job, reason: reason, stopped)
    assert time.monotonic() - stopped_at[0] < 3.0
    assert lines == []
    assert not any(alive(pid) for pid in started(folder))


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL])
def test_no_worker_outlives_its_parent(folder: Path, sig: signal.Signals):
    parent = subprocess.Popen([sys.executable, "-c", PARENT, str(folder)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        assert wait_for(lambda: started(folder))
        os.killpg(parent.pid, sig)
        output, _ = parent.communicate(timeout=10)
    finally:
        if parent.poll() is None:
            parent.kill()
    assert parent.returncode == (130 if sig is signal.SIGINT else -sig)
    assert "Traceback" not in output
    assert wait_for(lambda: not any(alive(pid) for pid in started(folder)), 5.0)
