"""Feed files to worker processes, so that a crash costs one file and nothing else."""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import queue
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Self

logger = logging.getLogger(__name__)

DIED = "the process died"

_WORKER_KB = 1_500_000
_REMIND_S = 30.0
_POLL_S = 0.2
_PR_SET_PDEATHSIG = 1
_PARENT_ENV = "ARENA_WORKER_PARENT"


def worker_count(files: int) -> int:
    """Files worked on at the same time: one per cpu and per 1.5 GB of available memory."""
    meminfo = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    memory = int(meminfo["MemAvailable"].split()[0]) // _WORKER_KB
    return max(1, min(files, len(os.sched_getaffinity(0)), memory))


class _Worker:
    """One process of module, started again after it died."""

    def __init__(self, module: str, threads: int) -> None:
        self._module = module
        self._env = os.environ | {"OMP_NUM_THREADS": str(threads), _PARENT_ENV: str(os.getpid())}
        self._process: subprocess.Popen[str] | None = None

    def work(self, job: str, halted: Callable[[], bool], busy: Callable[[float], object]) -> str:
        """Why job failed, empty when it is done or halted. Calls busy with the seconds so far every 30 s."""
        if self._process is None or self._process.poll() is not None:
            self._process = subprocess.Popen([sys.executable, "-m", self._module], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=self._env, start_new_session=True)
        process = self._process
        assert process.stdin is not None and process.stdout is not None
        try:
            process.stdin.write(f"{job}\n")
            process.stdin.flush()
        except BrokenPipeError:
            return f"{DIED} with {process.wait()}"
        start, reminders = time.monotonic(), 1
        while not select.select([process.stdout], [], [], _POLL_S)[0]:
            if halted():
                return ""
            if (seconds := time.monotonic() - start) >= reminders * _REMIND_S:
                busy(seconds)
                reminders += 1
        answer = process.stdout.readline()
        if not answer:
            return f"{DIED} with {process.wait()}"
        return answer.strip().removeprefix("ok")

    def close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.communicate()

    def kill(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()


def feed(module: str, jobs: Sequence[tuple[str, str]], report: Callable[[str], object], failed: Callable[[str, str], str], stopped: Callable[[], bool] = lambda: False) -> bool:
    """Hand each (job line, name) to processes of module and report one line per job, with what failed(job, reason) says about a failure, and every 30 s that a job is still running. False when stopped or an interrupt ended it early."""
    count = worker_count(len(jobs))
    threads = max(1, len(os.sched_getaffinity(0)) // count)
    todo: queue.SimpleQueue[tuple[str, str]] = queue.SimpleQueue()
    for job in jobs:
        todo.put(job)
    lock, halt, done = threading.Lock(), threading.Event(), 0

    def halted() -> bool:
        return halt.is_set() or stopped()

    def note(line: str) -> None:
        with lock:
            report(line)

    def run() -> None:
        nonlocal done
        worker = _Worker(module, threads)
        while not halted():
            try:
                job, name = todo.get_nowait()
            except queue.Empty:
                worker.close()
                return
            start = time.monotonic()
            reason = worker.work(job, halted, lambda seconds, name=name: note(f"{name} still running, {seconds:.0f} s so far"))
            if halted():
                break
            loss = f", {failed(job, reason)}" if reason else ""
            with lock:
                done += 1
                report(f"[{done}/{len(jobs)}] {name} {time.monotonic() - start:.1f} s{loss}")
        worker.kill()

    running = [threading.Thread(target=run, name=f"worker_{index}", daemon=True) for index in range(count)]
    try:
        for thread in running:
            thread.start()
        for thread in running:
            thread.join()
    except KeyboardInterrupt:
        halt.set()
        for thread in running:
            if thread.is_alive():
                thread.join()
        raise
    return done == len(jobs)


def _die_with_parent() -> None:
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


class Isolated[R]:
    """Calls work in a process of its own and raises error when that process dies, the next call gets a new one."""

    def __init__(self, work: Callable[..., R], error: type[Exception]) -> None:
        self._work = work
        self._error = error
        self._pool = self._new_pool()

    @staticmethod
    def _new_pool() -> ProcessPoolExecutor:
        return ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=_die_with_parent)

    def __call__(self, *args: object) -> R:
        try:
            return self._pool.submit(self._work, *args).result()
        except BrokenProcessPool as exc:
            self._pool.shutdown()
            self._pool = self._new_pool()
            raise self._error(DIED) from exc

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._pool.shutdown()


def serve(work: Callable[[str], object], lines: Iterable[str] = sys.stdin) -> None:
    """Do the jobs named on stdin, one a line, and answer 'ok' or the reason on stdout, until the parent ends."""
    _die_with_parent()
    if os.environ.get(_PARENT_ENV, str(os.getppid())) != str(os.getppid()):
        return
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    for line in lines:
        try:
            work(line.rstrip("\n"))
            answer = "ok"
        except Exception as exc:  # noqa: BLE001 - the reason goes back to the parent
            answer = " ".join(f"{type(exc).__name__}: {exc}".split())
        answers.write(f"{answer}\n")
        answers.flush()
