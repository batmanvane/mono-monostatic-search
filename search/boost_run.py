import json, sys, os, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from slp import slp, evaluate
b = np.array(json.load(open(sys.argv[1])), float)
t0 = time.time()
b2, hist, ev = slp(b, iters=int(sys.argv[2]), delta=float(sys.argv[4]) if len(sys.argv) > 4 else 2e-4, delta_max=5e-3, verbose=True)
print("F %d: %.3e -> %.3e in %d its, %.0fs" % (len(b2), hist[0], ev["worst"], len(hist) - 1, time.time() - t0))
json.dump(b2.tolist(), open(sys.argv[3], "w"))
