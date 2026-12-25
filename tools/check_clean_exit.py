#!/usr/bin/env python3
"""Run a ZeroMoE command and fail if the process does not exit cleanly.

A graph runtime that frees CUDA buffers too late can hang after the summary with all its host RAM still held. The run
looks complete in the log, so nothing else notices. This check starts a clock at the engine's shutdown message:

    tools/check_clean_exit.py [--grace 30] [--timeout 600] -- build/zeromoe bench --config X.toml --bench-ngen 8 ...

Fails when the process is still alive GRACE seconds after shutdown began, when the exit code is not 0, when shutdown never
began within TIMEOUT, or when /dev/shm/zeromoe-live-<pid> is left behind. Only the process started here is ever signalled. Standard input is passed through.
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time

MARKER = b"Shutting down background tasks"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grace", type=float, default=30, help="seconds allowed from the shutdown message to exit")
    ap.add_argument("--timeout", type=float, default=600, help="seconds allowed until the shutdown message")
    ap.add_argument("--marker", default=MARKER.decode(), help="output text that starts the shutdown clock")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        ap.error("no command given")

    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    began = queue.Queue()

    def pump():
        for line in proc.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            if a.marker.encode() in line:
                began.put(time.monotonic())

    threading.Thread(target=pump, daemon=True).start()
    start, shutdown, problem = time.monotonic(), None, None
    while proc.poll() is None:
        try:
            shutdown = shutdown or began.get(timeout=0.1)
        except queue.Empty:
            pass
        now = time.monotonic()
        if shutdown and now - shutdown > a.grace:
            problem = f"still running {a.grace:g} s after shutdown began"
        elif not shutdown and now - start > a.timeout:
            problem = f"no shutdown message within {a.timeout:g} s"
        if problem:
            proc.kill()
            proc.wait()
            break
    end = time.monotonic()
    time.sleep(0.2)  # let the reader finish
    if shutdown is None and not began.empty():
        shutdown = began.get()
    channel = f"/dev/shm/zeromoe-live-{proc.pid}"
    if not problem and proc.returncode != 0:
        problem = f"exit code {proc.returncode}"
    if not problem and shutdown is None:
        problem = "exited without the shutdown message"
    if not problem and os.path.exists(channel):
        problem = f"left {channel} behind"
    if problem:
        print(f"[CLEAN-EXIT] FAIL: {problem}", flush=True)
        return 1
    print(f"[CLEAN-EXIT] PASS: exited {end - shutdown:.1f} s after shutdown began", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
