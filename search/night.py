"""Overnight orchestration of the polyhedron search on the Mac Studio (run with the system python3, not the project
venv, so that the watchdog never pauses itself).
- CPU: population search from the 116-face body (one restart per removed face), tip search on the nearly feasible
  115-face body, automatic follow-up of nearly feasible results, automatic polish + exact verification of feasible ones,
  and after a verified body with F faces a new search for F-1.
- GPU: smooth-shape searches (side experiment).
- Watchdog: while the other heavy job runs 8 or more workers, all processes started from this project's venv are
  paused (SIGSTOP) and resumed afterwards (SIGCONT). Only processes whose command line contains this project's venv.
usage: python3 night.py   (log: runs/night/log.txt)"""
import glob
import json
import os
import subprocess
import sys
import time

MM = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("SEARCH_PY", sys.executable)
OUT = os.path.join(MM, "runs/night")
CAP = int(os.environ.get("NIGHT_CAP", "20"))      # CPU workers for jobs started by this driver
RESUME = os.environ.get("NIGHT_RESUME") == "1"    # restart: initial tip jobs and the GPU loop are already running
DEADLINE = "07:30"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a")


def say(*x):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
    LOG.write(msg + "\n"); LOG.flush()


running = []             # (Popen, workers, name, kind, meta)
queue = []               # (workers, name, argv, kind, meta)
done_kinds = set()
verified = {}            # source file -> F
seen_success = set()
followed = set()


def launch(workers, name, argv, kind, meta=None):
    logf = open(os.path.join(OUT, name + ".out"), "w")
    p = subprocess.Popen(["nice", "-n", "10", PY, "-W", "ignore"] + argv, cwd=MM, stdout=logf, stderr=subprocess.STDOUT)
    running.append((p, workers, name, kind, meta or {}))
    say("launch", name, "workers", workers, "pid", p.pid)


def enqueue(workers, name, argv, kind, meta=None):
    queue.append((workers, name, argv, kind, meta or {}))


def capacity():
    return CAP - sum(w for p, w, *_ in running if p.poll() is None)


def rrd_workers():
    r = subprocess.run(["pgrep", "-f", os.environ.get("YIELD_PATTERN") or "^$no-such-process"], capture_output=True, text=True)
    return len([x for x in r.stdout.split() if x.strip()])


def pause(flag):
    subprocess.run(["pkill", "-STOP" if flag else "-CONT", "-f", os.environ.get("SEARCH_PY", sys.executable)])


def best_open_F():
    """smallest verified face count so far (start: 116 is the number to beat)"""
    return min([116] + list(verified.values()))


# ---- initial jobs
POPW = int(os.environ.get("NIGHT_POPW", "14"))
enqueue(POPW, "pop116all", ["popsearch.py", "upstream/planes116_polish.json", "runs/night/pop116all", "--workers", str(POPW),
                          "--all-faces", "--gens", "4000", "--pop", "64", "--sigmas", "1e-4,3e-5"], "pop116all")
if not RESUME:
  enqueue(4, "tip_near115", ["tipsearch.py", "runs/pop116/near115.json", "runs/night/tip_near115", "--workers", "4",
                           "--restarts", "40", "--gens", "6000", "--sigmas", "1e-6,3e-6,1e-5,3e-5"], "tip")
# follow up the best results of the continuation runs started before this script (runs/pop115c)
_c = []
for f in glob.glob(os.path.join(MM, "runs/pop115c/run_seed*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if d.get("b") and d.get("F") and d["F"] < 116 and d["best_violation"] < 1.2e-5:
        _c.append((d["best_violation"], f))
for v, f in (sorted(_c)[:3] if not RESUME else []):
    tag = "pop115c_" + os.path.basename(f)[:-5]
    body = os.path.join(OUT, tag + "_start.json")
    json.dump(json.load(open(f))["b"], open(body, "w"))
    enqueue(2, "tip_" + tag, ["tipsearch.py", body, "runs/night/tip_" + tag, "--workers", "2", "--restarts", "8", "--gens", "5000"], "tip")
    say("follow up (pop115c)", f, "violation %.2e" % v)
gpu = subprocess.Popen(["true"]) if RESUME else subprocess.Popen(["zsh", "-c", "cd %s; for L in 10 12; do for s in prolate 'long 116 L8' 'sloan A0.12 k3 L8' random; do "
                        "n=$(echo $s | tr ' ' _); nice -n 10 %s -W ignore smooth/cma_search.py --L $L --seed \"$s\" --pop 512 --gens 1200 "
                        "--runs 2 --phase feas --out runs/night/gpu_L${L}_$n > runs/night/gpu_L${L}_$n.out 2>&1; done; done" % (MM, PY)])
say("gpu side experiment pid", gpu.pid)
paused = False

while True:
    now = time.strftime("%H:%M")
    # watchdog
    n = rrd_workers()
    if n >= 8 and not paused:
        pause(True); paused = True; say("PAUSE: other heavy job workers", n)
    elif n < 4 and paused:
        pause(False); paused = False; say("RESUME")
    # finished jobs
    for item in list(running):
        p, w, name, kind, meta = item
        if p.poll() is not None:
            running.remove(item); done_kinds.add(name); say("finished", name, "rc", p.returncode)
            if kind in ("pop116all", "cont", "pop_next"):
                # follow up nearly feasible results
                cands = []
                for f in glob.glob(os.path.join(MM, "runs/night", name, "run_seed*.json")):
                    try:
                        d = json.load(open(f))
                    except Exception:
                        continue
                    if d.get("b") and d.get("F") and d["F"] < best_open_F() and d["best_violation"] < 3e-4:
                        cands.append((d["best_violation"], f, d["F"]))
                cands.sort()
                for v, f, F in cands[:6]:
                    if f in followed:
                        continue
                    followed.add(f)
                    tag = "%s_%s" % (name, os.path.basename(f)[:-5])
                    body = os.path.join(OUT, tag + "_start.json")
                    json.dump(json.load(open(f))["b"], open(body, "w"))
                    enqueue(2, "tip_" + tag, ["tipsearch.py", body, "runs/night/tip_" + tag, "--workers", "2", "--restarts", "8",
                                              "--gens", "5000"], "tip")
                    enqueue(4, "cont_" + tag, ["popsearch.py", body, "runs/night/cont_" + tag, "--workers", "4", "--restarts", "8",
                                               "--gens", "4000", "--pop", "64", "--remove", "0", "--sigmas", "3e-6,1e-5,3e-5,1e-4"], "cont")
                    say("follow up", f, "violation %.2e" % v)
    # successes -> verify
    for f in glob.glob(os.path.join(MM, "runs/night/**/F1*.json"), recursive=True) + glob.glob(os.path.join(MM, "runs/pop115c/F1*.json")):
        if f in seen_success or "polished" in f:
            continue
        seen_success.add(f)
        vdir = os.path.join(OUT, "verify_" + os.path.basename(os.path.dirname(f)) + "_" + os.path.basename(f)[:-5])
        r = subprocess.run(["nice", "-n", "5", PY, "-W", "ignore", os.path.join(MM, "verify.py"), f, vdir], cwd=MM, capture_output=True, text=True)
        say("verify", f, "->", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:])
        if r.returncode == 0:
            F = int(r.stdout.strip().splitlines()[-1].split()[-1])
            verified[f] = F
            open(os.path.join(OUT, "VERIFIED.txt"), "a").write("%s F=%d dir=%s\n" % (time.strftime("%H:%M:%S"), F, vdir))
            if F <= best_open_F():
                nxt = "pop_next_F%d" % F
                if nxt not in [q[1] for q in queue] and nxt not in done_kinds:
                    enqueue(10, nxt, ["popsearch.py", os.path.join(vdir, "body_polished.json"), "runs/night/" + nxt, "--workers", "10",
                                      "--all-faces", "--gens", "4000", "--pop", "64", "--sigmas", "1e-4,3e-5"], "pop_next")
    # start queued jobs while there is capacity (no new launches after the deadline)
    if now < DEADLINE or now > "20:00":
        queue.sort(key=lambda q: (0 if q[3] in ("tip", "pop_next") else 1))
        for q in list(queue):
            if q[0] <= capacity():
                queue.remove(q); launch(*q)
    if not running and not queue and gpu.poll() is not None:
        say("nothing left to do"); break
    if now >= "09:00" and now < "20:00" and not running:
        say("morning, stopping"); break
    time.sleep(60)
