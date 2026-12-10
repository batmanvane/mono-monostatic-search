"""Big linear step (feasible in the linear model) followed by restoration: does the nonlinear problem follow?
usage: socstep.py BODY.json"""
import json, sys, os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from slp import evaluate, slp
from localpca import pairs_of, make_fun, site_groups, lp

path = sys.argv[1]
b = evaluate(np.array(json.load(open(path)), float), acyclic=False)["a"].copy()
ev = evaluate(b, acyclic=False)
P = pairs_of(ev, b); f = make_fun(ev, P); Jf = jax.jit(jax.jacfwd(f)); groups = site_groups(P)
c = np.asarray(f(jnp.asarray(b.ravel()))); J = np.asarray(Jf(jnp.asarray(b.ravel())))
scale = np.abs(b).max()
for delta in (3e-4, 1e-4, 3e-5):
    for frac in (1.0, 0.5, 0.25):
        tau, d, y, r = lp(c, J, groups, delta * scale)
        if tau is None:
            continue
        b1 = (b.ravel() + frac * d).reshape(-1, 3)
        e1 = evaluate(b1, acyclic=False)
        if not e1["ok"]:
            print("delta %.0e frac %.2f: step breaks the combinatorics" % (delta, frac)); continue
        try:
            b2, hist, _ = slp(b1, iters=150, verbose=False, acyclic=False)
        except Exception as ex:
            print("delta %.0e frac %.2f: slp failed %s" % (delta, frac, ex)); continue
        e2 = evaluate(b2, acyclic=False)
        print("delta %.0e frac %.2f: linear tau %+.1e | after step worst %+.2e S%d U%d | after restoration worst %+.2e S%d U%d F%d" % (
            delta, frac, tau, e1["worst"], e1["S"], e1["U"], e2["worst"], e2["S"], e2["U"], len(b2)), flush=True)
        if e2["S"] == 1 and e2["U"] == 1 and e2["worst"] > 0:
            out = path.replace(".json", "_soc.json"); json.dump(np.asarray(b2).tolist(), open(out, "w")); print("VALID ->", out)
