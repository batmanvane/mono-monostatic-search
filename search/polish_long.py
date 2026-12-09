"""Long single-core max-min polish. usage: polish_long.py IN.json OUT.json ITERS"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from slp import slp
b = np.array(json.load(open(sys.argv[1])))
t0 = time.time(); total = int(sys.argv[3]); done = 0
while done < total:
    b, hist, ev = slp(b, iters=200, delta=1e-3, delta_max=2e-2, verbose=False)
    done += len(hist) - 1
    json.dump(b.tolist(), open(sys.argv[2], "w"))
    print(time.strftime("%H:%M:%S"), "iters", done, "worst %.4e" % ev["worst"], "S", ev["S"], "U", ev["U"], "%.0fs" % (time.time() - t0), flush=True)
    if len(hist) - 1 < 200 and hist[-1] <= hist[0] * 1.0000001:
        break
