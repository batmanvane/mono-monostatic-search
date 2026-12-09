"""Long-running evolutionary search with repair (days). Population of bodies around 112-120 faces; operators remove /
insert / swap planes; every child is repaired by CMA-ES over the planes around the changed site and around all
violated sites; selection prefers valid bodies, then fewer faces, then smaller violation. Every valid body with fewer
faces than TARGET is verified exactly (verify.py) and announced in OUT/FOUND.txt.
usage: evolve.py OUTDIR SEED.json [SEED.json ...] [--workers 20] [--hours 72] [--pop 40] [--target 116]"""
import argparse, json, os, sys, time, warnings, subprocess
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrdwait import yield_to_rrd
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("SEARCH_PY", sys.executable)


def violation(b):
    from popsearch import violation_reg as v
    return v(b)


def adjoint_step(b, ev, rng):
    """one large step along the reverse-mode (adjoint) gradient of the soft violation of all margins, with the
    current witnesses: shows where to move ANY plane (also far away, through the centroid) to raise the worst
    margins"""
    import jax, jax.numpy as jnp
    from slp import _margins
    comb = ev["comb"]
    args = (comb["trip"], comb["simp"], comb["sgn"], ev["fi"], ev["fp"], ev["vk"], ev["vq"])
    def soft(x):
        c = _margins(x, *args)
        return jnp.sum(jax.nn.softplus(-c / 1e-6) * 1e-6)
    g = np.asarray(jax.grad(soft)(jnp.asarray(b.ravel()))).reshape(-1, 3)
    nrm = np.linalg.norm(g)
    if not np.isfinite(nrm) or nrm == 0:
        return b
    step = 10 ** rng.uniform(-7, -4) * np.linalg.norm(b) / nrm
    return b - step * g


def sites(ev, extra_planes=()):
    trip = ev["comb"]["trip"]
    ids = set(int(x) for x in extra_planes)
    V = ev["Vc"]; W = V @ V.T; ww = np.diag(W).copy(); T = W / ww[:, None]; np.fill_diagonal(T, -np.inf)
    tf = T.max(1) - 1; apex = int(np.argmax(ww))
    for k in range(len(V)):
        if (tf[k] < 1e-6 and k != apex) or (k in ev["vk"] and ev["t"][k] < 1e-6):
            ids.update(int(x) for x in trip[k])
    for i in ev["fi"][ev["s"][ev["fi"]] < 1e-6]:
        ids.add(int(i))
    # neighbours of the changed planes
    for k in range(len(trip)):
        if any(int(x) in extra_planes for x in trip[k]):
            ids.update(int(x) for x in trip[k])
    return sorted(ids)


def repair(b, ids, gens, seed, sigma):
    import cma
    base = b.copy()
    if not ids:
        return violation(b)[0], b

    def body(x):
        bb = base.copy(); bb[ids] = np.asarray(x).reshape(-1, 3); return bb

    best = (violation(b)[0], b.copy())
    es = cma.CMAEvolutionStrategy(base[ids].ravel(), sigma, {"popsize": 24, "verbose": -9, "seed": int(seed) % 2**31, "tolfun": 0, "tolx": 1e-15,
                                                           "CMA_diagonal": len(ids) * 3 > 150})
    for g in range(gens):
        X = es.ask(); J = []
        for x in X:
            bb = body(x); v, e, _ = violation(bb); J.append(v)
            if v < best[0] and e is not None:
                best = (v, bb.copy())
        es.tell(X, J)
        if best[0] == 0.0:
            break
    return best


def child(args):
    b0, seed = args
    yield_to_rrd()
    from slp import evaluate, prune
    rng = np.random.default_rng(seed)
    b = np.array(b0, float)
    ev = evaluate(b); b = ev["a"].copy(); ev = evaluate(b)
    op = rng.choice(["remove", "insert_worst", "swap", "insert_random", "jiggle", "adjoint"], p=[0.3, 0.15, 0.15, 0.1, 0.1, 0.2])
    changed = []
    V = ev["Vc"]; ww = np.sum(V * V, 1); apex = int(np.argmax(ww))
    W = V @ V.T; T = W / ww[:, None]; np.fill_diagonal(T, -np.inf); tf = T.max(1) - 1
    extra = [k for k in range(len(V)) if tf[k] < 0 and k != apex]

    def cut(k, depth, tilt):
        u = V[k] / np.linalg.norm(V[k]); ap = V[apex] / np.linalg.norm(V[apex])
        w = ap - (ap @ u) * u; w /= (np.linalg.norm(w) + 1e-30)
        n = np.cos(tilt) * u + np.sin(tilt) * w
        return n / ((V[k] @ n) * (1 - depth))

    nb = b.copy()
    if op in ("remove", "swap"):
        cand = [i for i in range(len(nb)) if i != ev["root"]]
        r = int(rng.choice(cand))
        nb = np.delete(nb, r, axis=0)
    if op in ("insert_worst", "swap") or (op == "insert_random"):
        if op != "insert_random" and extra:
            k = int(rng.choice(extra))
        else:
            k = int(rng.integers(len(V)))
        newp = cut(k, 10 ** rng.uniform(-4, -1.5), np.radians(rng.uniform(0, 50)))
        nb = np.vstack([nb, newp[None]])
        changed = [newp]
    nb = prune(nb)
    if nb is not None and changed:
        un = nb / np.linalg.norm(nb, axis=1, keepdims=True); w = changed[0] / np.linalg.norm(changed[0])
        j = int(np.argmax(un @ w))
        changed = [j] if un[j] @ w > 0.9999 else []
    if nb is None:
        return None
    e1 = evaluate(nb)
    if not e1["ok"]:
        return None
    nb = e1["a"].copy(); e1 = evaluate(nb)
    if op == "adjoint":
        nb = adjoint_step(nb, e1, rng)
        e1 = evaluate(nb)
        if not e1["ok"]:
            return None
    if op == "jiggle":
        nb = nb + rng.normal(0, 10 ** rng.uniform(-6, -4), nb.shape) * np.linalg.norm(nb, axis=1, keepdims=True)
        e1 = evaluate(nb)
        if not e1["ok"]:
            return None
    ids = [i for i in sites(e1, changed) if i < len(nb)]
    v, bb = repair(nb, ids, int(rng.integers(300, 1200)), seed, 10 ** rng.uniform(-6, -3.5))
    bb = prune(bb)
    if bb is None:
        return None
    e2 = evaluate(bb)
    if not e2["ok"]:
        return None
    v, _, _ = violation(bb)
    from popsearch import degeneracy
    dg = degeneracy(e2)
    valid = bool(e2["S"] == 1 and e2["U"] == 1 and e2["worst"] > 0 and v - dg <= 0.0)
    return dict(b=bb.tolist(), F=len(bb), v=float(v - dg), d=float(dg), valid=valid, S=int(e2["S"]), U=int(e2["U"]), worst=float(e2["worst"]), op=str(op))


def key(ind):
    return (0 if ind["valid"] else 1, ind["F"] if ind["valid"] else ind["F"] + 2, ind["v"])


def objectives(ind):
    return (ind["F"], ind["v"], ind.get("d", 0.0))


def nsga_select(pop, n):
    """non-dominated sorting on (faces, violation, degeneracy), then crowding distance within the last front"""
    P = [objectives(q) for q in pop]
    N = len(pop)
    dom = [[] for _ in range(N)]; cnt = [0] * N; fronts = [[]]
    for i in range(N):
        for j in range(N):
            if i == j: continue
            a, b = P[i], P[j]
            if all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b)):
                dom[i].append(j)
            elif all(y <= x for x, y in zip(a, b)) and any(y < x for x, y in zip(a, b)):
                cnt[i] += 1
        if cnt[i] == 0:
            fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in dom[i]:
                cnt[j] -= 1
                if cnt[j] == 0:
                    nxt.append(j)
        k += 1; fronts.append(nxt)
    chosen = []
    for fr in fronts:
        if len(chosen) + len(fr) <= n:
            chosen += fr; continue
        cd = {i: 0.0 for i in fr}
        for m in range(3):
            srt = sorted(fr, key=lambda i: P[i][m])
            lo, hi = P[srt[0]][m], P[srt[-1]][m]
            cd[srt[0]] = cd[srt[-1]] = float("inf")
            for t in range(1, len(srt) - 1):
                if hi > lo:
                    cd[srt[t]] += (P[srt[t + 1]][m] - P[srt[t - 1]][m]) / (hi - lo)
        chosen += sorted(fr, key=lambda i: -cd[i])[:n - len(chosen)]
        break
    return [pop[i] for i in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("seeds", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--hours", type=float, default=72)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--target", type=int, default=116)
    ap.add_argument("--fmin", type=int, default=108, help="children with fewer faces are discarded (keeps the front meaningful)")
    ap.add_argument("--fmax", type=int, default=126)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from slp import evaluate
    pop = []
    for p in a.seeds:
        d = json.load(open(p)); b = np.array(d["b"] if isinstance(d, dict) else d, float)
        ev = evaluate(b); v, _, _ = violation(b)
        pop.append(dict(b=b.tolist(), F=len(b), v=float(v), valid=bool(ev["S"] == 1 and ev["U"] == 1 and ev["worst"] > 0 and v == 0), S=int(ev["S"]), U=int(ev["U"]), worst=float(ev["worst"]), op="seed"))
    pop.sort(key=key); pop = pop[:a.pop]
    log = open(os.path.join(a.out, "log.txt"), "a")
    say = lambda *x: (log.write(time.strftime("%m-%d %H:%M:%S ") + " ".join(str(y) for y in x) + "\n"), log.flush())
    say("start", len(pop), "seeds; best", [(p["F"], p["valid"], "%.1e" % p["v"]) for p in pop[:5]])
    best_valid = {}
    import multiprocessing as mp
    mp.set_start_method("spawn")
    rng = np.random.default_rng(int(time.time()))
    t_end = time.time() + a.hours * 3600
    n = 0
    with mp.Pool(a.workers) as pool:
        pending = []

        def submit():
            # tournament: prefer low key
            i = min(rng.integers(len(pop), size=2), key=lambda j: key(pop[j]))
            pending.append(pool.apply_async(child, ((pop[i]["b"], int(rng.integers(1 << 30))),)))

        for _ in range(a.workers * 2):
            submit()
        last_report = time.time()
        while time.time() < t_end:
            done = [p for p in pending if p.ready()]
            if not done:
                time.sleep(0.5); continue
            for p in done:
                pending.remove(p)
                try:
                    c = p.get()
                except Exception as e:
                    c = None
                n += 1
                if c is not None:
                    if c["valid"] and (c["F"] not in best_valid or c["worst"] > best_valid[c["F"]]["worst"]):
                        best_valid[c["F"]] = c
                        json.dump(c["b"], open(os.path.join(a.out, "valid_F%d.json" % c["F"]), "w"))
                        say("VALID F", c["F"], "worst %.2e" % c["worst"], "op", c["op"])
                        if c["F"] < a.target:
                            vd = os.path.join(a.out, "verify_F%d_%d" % (c["F"], n))
                            src = os.path.join(a.out, "valid_F%d.json" % c["F"])
                            r = subprocess.run([PY, "-W", "ignore", os.path.join(HERE, "verify.py"), src, vd], capture_output=True, text=True)
                            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
                            say("verify F", c["F"], "->", last)
                            if r.returncode == 0:
                                open(os.path.join(a.out, "FOUND.txt"), "a").write("%s F=%d %s\n" % (time.strftime("%m-%d %H:%M:%S"), c["F"], vd))
                    if a.fmin <= c["F"] <= a.fmax and not any(abs(q["v"] - c["v"]) < 1e-15 and q["F"] == c["F"] for q in pop):
                        pop.append(c)
                        if len(pop) > a.pop:
                            pop[:] = nsga_select(pop, a.pop)
                submit()
            if time.time() - last_report > 600:
                pop.sort(key=key)
                say("children", n, "| population best", [(q["F"], "V" if q["valid"] else "%.0e" % q["v"]) for q in pop[:8]],
                    "| valid archive", sorted(best_valid))
                json.dump([dict(F=q["F"], v=q["v"], valid=q["valid"], b=q["b"]) for q in pop], open(os.path.join(a.out, "population.json"), "w"))
                last_report = time.time()


if __name__ == "__main__":
    main()
