import json, sys, os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np, jax.numpy as jnp
from scipy.optimize import linprog
import slp as S
b = np.array(json.load(open(sys.argv[1])), float)
ev = S.evaluate(b); b = ev["a"].copy(); ev = S.evaluate(b)
comb = ev["comb"]
args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
c = np.asarray(S._margins_jit(jnp.asarray(b.ravel()), *args))
J = np.asarray(S._jac_jit(jnp.asarray(b.ravel()), *args))
n = b.size
nf = len(ev["fi"])
print("worst", ev["worst"], "min c", c.min(), "n constraints", len(c), "active(<2*worst):", int((c < 2 * ev["worst"]).sum()), "faces among them", int((c[:nf] < 2 * ev["worst"]).sum()))
for delta in (1e-5, 5e-5, 2e-4, 1e-3):
    A_ub = np.hstack([-J, np.ones((len(c), 1))]); cost = np.zeros(n + 1); cost[-1] = -1
    res = linprog(cost, A_ub=A_ub, b_ub=c, bounds=[(-delta, delta)] * n + [(None, None)], method="highs")
    d = res.x[:n].reshape(-1, 3)
    ev2 = S.evaluate(b + d)
    # same-pairs margins at the new point, if combinatorics unchanged
    comb2 = ev2["comb"]
    same = comb2["trip"].shape == comb["trip"].shape and (np.sort(np.sort(comb2["trip"], 1), 0) == np.sort(np.sort(comb["trip"], 1), 0)).all()
    cn = np.asarray(S._margins_jit(jnp.asarray((b + d).ravel()), *args))
    print("delta %.0e: LP m %.3e (pred gain %.2e) | fixed-pairs min at new point %.3e | true worst %.3e S %d U %d | same combinatorics %s"
          % (delta, res.x[-1], res.x[-1] - c.min(), cn.min(), ev2["worst"], ev2["S"], ev2["U"], same))
