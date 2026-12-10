"""Idea 2: homotopy in the reference point.
Equilibria are taken with respect to c = G(body) + o, with the offset o confined to a box |o_i| <= r * size.
At large r the point is nearly free (easy: tilts are large, few faces suffice); r = 0 is the real problem.
Planes and offset are optimised together (SLP, exact JAX Jacobian including the centroid term); r is shrunk while
the body stays valid with a margin; on failure the shrink step is halved.  The result is r_min(F): how close to the
centroid a body with F faces can be kept valid along this path.
(A first version used c = (1 - lam) p + lam G with p free: p ran off to infinity and kept (1 - lam) p finite.
 Bounding the offset itself closes that loophole.)
usage: homotopy.py OUTDIR --scratch sphere:F:seed --r0 0.5   or   homotopy.py OUTDIR --body BODY.json"""
import json, os, sys, argparse, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.optimize import linprog
from slp import combinatorics, prune


def geom_off(b, trip, simp, sgn, o):
    A = b[trip]
    V = jnp.linalg.solve(A, jnp.ones((A.shape[0], 3, 1)))[..., 0]
    T = V[simp]
    d = sgn * jnp.linalg.det(T)
    G = (d[:, None] * T.sum(axis=1)).sum(axis=0) / (4.0 * d.sum())
    c = G + o
    a = b / (1.0 - b @ c)[:, None]
    return a, V - c, G, V


geom_jit = jax.jit(geom_off)


def setup(b):
    comb = combinatorics(b)
    if comb is None or "redundant" in comb:
        return None
    sets = [set(int(x) for x in t) for t in comb["trip"]]
    nV = len(sets)
    adj = [[l for l in range(nV) if l != k and len(sets[k] & sets[l]) == 2] for k in range(nV)]
    return comb, adj


def evaluate_off(b, o, st=None):
    st = st or setup(b)
    if st is None:
        return None
    comb, adj = st
    a, Vc, G, V = geom_jit(jnp.asarray(b), comb["trip"], comb["simp"], comb["sgn"], jnp.asarray(o))
    a = np.asarray(a); Vc = np.asarray(Vc)
    M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf)
    s = R.max(1) - 1; fp = R.argmax(1)
    W = Vc @ Vc.T; ww = np.diag(W).copy(); T = W / ww[:, None]
    dup = np.abs(Vc[:, None, :] - Vc[None, :, :]).max(axis=2) < 1e-10 * np.sqrt(ww.max())
    t = np.full(len(Vc), np.inf); vq = np.zeros(len(Vc), int)
    for k in range(len(Vc)):
        nb = [l for l in adj[k] if not dup[k, l]]
        if nb:
            l = max(nb, key=lambda l: T[k, l]); t[k] = T[k, l] - 1; vq[k] = l
    root = int(np.argmax(nn)); apex = int(np.argmax(ww))
    fi = np.array([i for i in range(len(b)) if i != root])
    vk = np.array([k for k in range(len(Vc)) if not dup[apex, k] and np.isfinite(t[k])
                   and not any(dup[k, j] and j < k for j in range(len(Vc)))])
    worst = min(s[fi].min(), t[vk].min())
    return dict(worst=float(worst), S=int((s < 0).sum()), U=int((t[vk] < 0).sum()) + 1, fi=fi, fp=fp[fi], vk=vk,
                vq=vq[vk], comb=comb, size=float(np.abs(np.asarray(V) - np.asarray(G)).max()), G=np.asarray(G))


def margins_off(bflat, o, trip, simp, sgn, fi, fp, vk, vq):
    b = bflat.reshape(-1, 3)
    a, Vc, _, _ = geom_off(b, trip, simp, sgn, o)
    s = (a[fp] * a[fi]).sum(1) / (a[fi] * a[fi]).sum(1) - 1.0
    t = (Vc[vq] * Vc[vk]).sum(1) / (Vc[vk] * Vc[vk]).sum(1) - 1.0
    return jnp.concatenate([s, t])


mo = jax.jit(margins_off)
jb = jax.jit(jax.jacfwd(margins_off, argnums=0))
jo = jax.jit(jax.jacfwd(margins_off, argnums=1))


def slp_off(b, o, r, iters=60, delta=1e-3, target=None):
    """maximise the smallest margin over planes and offset, offset confined to |o_i| <= r * size"""
    e = evaluate_off(b, o)
    if e is None:
        return b, o, None
    R = r * e["size"]                       # fixed for this call; size is measured from G, independent of o
    if np.abs(o).max() > R:
        o = np.clip(o, -R, R); e = evaluate_off(b, o)
    for it in range(iters):
        comb = e["comb"]
        args = (comb["trip"], comb["simp"], comb["sgn"], e["fi"], e["fp"], e["vk"], e["vq"])
        x = jnp.asarray(b.ravel()); oj = jnp.asarray(o)
        c = np.asarray(mo(x, oj, *args)); J = np.hstack([np.asarray(jb(x, oj, *args)), np.asarray(jo(x, oj, *args))])
        n = b.size; sc = np.abs(b).max(); osz = e["size"]
        improved = False
        while delta > 1e-10:
            bnd = [(-delta * sc, delta * sc)] * n
            bnd += [(max(-delta * osz, -R - o[i]), min(delta * osz, R - o[i])) for i in range(3)]
            bnd += [(None, None)]
            res = linprog(np.r_[np.zeros(n + 3), -1.0], A_ub=np.hstack([-J, np.ones((len(c), 1))]), b_ub=c,
                          bounds=bnd, method="highs", options={"time_limit": 5.0})
            if res.status != 0:
                delta /= 3; continue
            b1 = b + res.x[:n].reshape(-1, 3); o1 = np.clip(o + res.x[n:n + 3], -R, R)
            e1 = evaluate_off(b1, o1)
            if e1 is not None and e1["worst"] > e["worst"]:
                b, o, e = b1, o1, e1; delta = min(delta * 1.5, 3e-2); improved = True; break
            delta /= 3
        if not improved or (target is not None and e["worst"] >= target):
            break
    return b, o, e


def limiting_sites(b, o):
    """extra unstable vertices and extra stable faces (indices) of body b w.r.t. c = G + o"""
    st = setup(b)
    if st is None:
        return [], []
    comb, adj = st
    a, Vc, G, V = geom_jit(jnp.asarray(b), comb["trip"], comb["simp"], comb["sgn"], jnp.asarray(o))
    a = np.asarray(a); Vc = np.asarray(Vc)
    M = a @ a.T; nn = np.diag(M).copy(); R = M / nn[:, None]; np.fill_diagonal(R, -np.inf); s = R.max(1) - 1
    W = Vc @ Vc.T; ww = np.diag(W).copy(); T = W / ww[:, None]
    apex = int(np.argmax(ww)); root = int(np.argmax(nn))
    tv = [k for k in range(len(Vc)) if k != apex and adj[k] and max(T[k, l] for l in adj[k]) - 1 < 1e-6]
    fs = [i for i in range(len(b)) if i != root and s[i] < 1e-6]
    return tv, fs


def insert_cut(b, o, k, depth, tilt):
    """new plane cutting vertex k: through c + (1 - depth)(V_k - c), normal tilted from the radial direction towards
    the apex by `tilt`"""
    st = setup(b); comb, adj = st
    a, Vc, G, V = geom_jit(jnp.asarray(b), comb["trip"], comb["simp"], comb["sgn"], jnp.asarray(o))
    Vc = np.asarray(Vc); V = np.asarray(V); c = np.asarray(G) + o
    apex = int(np.argmax((Vc * Vc).sum(1)))
    u = Vc[k] / np.linalg.norm(Vc[k]); ap = Vc[apex] / np.linalg.norm(Vc[apex])
    w = ap - (ap @ u) * u; w /= np.linalg.norm(w) + 1e-30
    n = np.cos(tilt) * u + np.sin(tilt) * w
    q = c + (1 - depth) * Vc[k]
    if n @ q <= 1e-12:
        return None
    return np.vstack([b, (n / (n @ q))[None]])


def start_body(spec, rng):
    kind, F = spec.split(":")[:2]
    n = int(F)
    if kind == "sphere":
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n; rr = np.sqrt(1 - z * z); ph = np.pi * (1 + 5 ** 0.5) * i
        u = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1) + rng.normal(scale=0.03, size=(n, 3))
        return u / np.linalg.norm(u, axis=1, keepdims=True)
    from monostable import cone_body, random_body
    return (cone_body if kind == "cone" else random_body)(n, rng)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out")
    ap.add_argument("--scratch", default=""); ap.add_argument("--body", default="")
    ap.add_argument("--r0", type=float, default=0.5, help="initial offset of the point (towards -z), fraction of size")
    ap.add_argument("--m0", type=float, default=1e-3); ap.add_argument("--ok", type=float, default=1e-6)
    ap.add_argument("--iters", type=int, default=60); ap.add_argument("--hours", type=float, default=2)
    ap.add_argument("--grow", type=int, default=0, help="insert planes when stuck, up to this many faces")
    ap.add_argument("--tries", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")
    say = lambda *x: (log.write(time.strftime("%H:%M:%S ") + " ".join(str(y) for y in x) + "\n"), log.flush())
    if a.scratch:
        rng = np.random.default_rng(int(a.scratch.split(":")[2]))
        b = start_body(a.scratch, rng)
    else:
        d = json.load(open(a.body)); b = np.array(d["b"] if isinstance(d, dict) else d, float)
    pb = prune(b)
    b = pb if pb is not None else b
    e = evaluate_off(b, np.zeros(3))
    o = np.array([0.0, 0.0, -a.r0 * e["size"]]) if a.scratch else np.zeros(3)   # given body: point starts at G, free in the box
    r = a.r0 * 1.0001
    b, o, e = slp_off(b, o, r, iters=400, target=a.m0)
    say("start F%d, offset box r=%.3f: worst %.3e S%d U%d" % (len(b), r, e["worst"], e["S"], e["U"]))
    if not (e["worst"] > a.ok and e["S"] == 1 and e["U"] == 1):
        say("END not valid even with the point off-centre"); return
    f = 0.1; t0 = time.time()
    rng = np.random.default_rng(12345)
    while r > 1e-9 and time.time() - t0 < a.hours * 3600:
        if f < 3e-3:
            if not a.grow or len(b) >= a.grow:
                break
            # stuck: insert a plane near the sites that block the next shrink step
            rt = r * 0.97
            o_t = np.clip(o, -rt * e["size"], rt * e["size"])
            b_try, o_try, e_try = slp_off(b, o_t, rt, iters=a.iters, target=a.m0)
            tv, fs = limiting_sites(b_try, o_try) if e_try is not None else ([], [])
            cand = list(tv)
            if fs:
                comb = setup(b)[0]
                cand += [k for k, t in enumerate(comb["trip"]) if set(int(x) for x in t) & set(fs)]
            if not cand:
                cand = list(range(len(setup(b)[0]["trip"])))
            done = False
            for _ in range(a.tries):
                k = int(rng.choice(cand))
                nb = insert_cut(b, o, k, 10 ** rng.uniform(-4, -1.5), np.radians(rng.uniform(0, 50)))
                if nb is None:
                    continue
                nb = prune(nb)
                if nb is None or len(nb) <= len(b):
                    continue
                b2, o2, e2 = slp_off(nb, o_t, rt, iters=a.iters, target=a.m0)
                if e2 is not None and e2["worst"] > a.ok and e2["S"] == 1 and e2["U"] == 1:
                    b, o, e, r = b2, o2, e2, rt; f = 0.1; done = True
                    say("r %.5f OK after inserting a plane at vertex %d: F%d worst %.3e" % (r, k, len(b), e["worst"]))
                    json.dump(dict(b=b.tolist(), o=o.tolist(), r=r), open(os.path.join(a.out, "state.json"), "w"))
                    break
            if not done:
                say("r %.5f: no insertion helped (F%d)" % (r, len(b))); break
            continue
        rt = r * (1 - f)
        o_t = np.clip(o, -rt * e["size"], rt * e["size"])
        b2, o2, e2 = slp_off(b, o_t, rt, iters=a.iters, target=a.m0)
        if e2 is not None and e2["worst"] > a.ok and e2["S"] == 1 and e2["U"] == 1:
            b, o, e, r = b2, o2, e2, rt; f = min(f * 1.5, 0.5)
            say("r %.5f OK  worst %.3e |o|/size %.4f F%d" % (r, e["worst"], np.linalg.norm(o) / e["size"], len(b)))
            json.dump(dict(b=b.tolist(), o=o.tolist(), r=r), open(os.path.join(a.out, "state.json"), "w"))
        else:
            f /= 2
            say("r %.5f fails (%s), shrink step %.4f" % (rt, "broke" if e2 is None else "worst %.3e S%d U%d" % (e2["worst"], e2["S"], e2["U"]), f))
    say("END r_min %.5f F%d" % (r, len(b)))
    if r <= 1e-9:
        out = os.path.join(a.out, "VALID_F%d.json" % len(b)); json.dump(b.tolist(), open(out, "w")); say("VALID ->", out)


if __name__ == "__main__":
    main()
