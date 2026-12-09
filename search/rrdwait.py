"""Shared helper: pause while another heavy job runs on the machine. Set YIELD_PATTERN to a pgrep -f pattern that
matches that job's worker processes; 8 or more matches count as busy. Unset: never busy."""
import os, subprocess, time


def rrd_busy():
    r = subprocess.run(["pgrep", "-f", os.environ.get("YIELD_PATTERN") or "^$no-such-process"], capture_output=True, text=True)
    return len(r.stdout.split()) >= 8


def yield_to_rrd(check_every=60):
    while rrd_busy():
        time.sleep(check_every)
