import json, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
from slp import slp, evaluate
P = np.array(json.load(open(sys.argv[1])), float)
b = P[:, :3] / P[:, 3:4]
ev = evaluate(b)
print("start: F", len(b), "V", len(ev["Vc"]), "S", ev["S"], "U", ev["U"], "worst %.3e" % ev["worst"], "ndup", ev["ndup"])
t0 = time.time()
b2, hist, ev2 = slp(b, iters=int(sys.argv[2]), delta=1e-4)
print("after %d its (%.0fs): worst %.4e S %d U %d" % (len(hist) - 1, time.time() - t0, ev2["worst"], ev2["S"], ev2["U"]))
json.dump(b2.tolist(), open(sys.argv[3], "w"))
