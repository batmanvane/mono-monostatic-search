"""Idea 1: go through the degeneracy instead of stopping in front of it.
A collapsed edge k-l (planes p,q shared; k = pqr, l = pqs) means four planes nearly meet in a point. Flip it to the
other combinatorial type (edge r-s with vertices prs, qrs) by moving plane s (or r) inwards just past the old vertex,
so that 1 - b_s . v_pqr = -eps. Screen all collapsed bodies: margins right after the flip, for several eps and both
planes.  usage: edgeflip.py OUTDIR [--workers 20] [--top 12]"""
import json, os, sys, argparse, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

EPS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4)


def edges_of(ev):
    V = ev["Vc"]; trip = [tuple(sorted(int(x) for x in t)) for t in ev["comb"]["trip"]]
    sets = [set(t) for t in trip]
    E = []
    for k in range(len(V)):
        for l in range(k + 1, len(V)):
            if len(sets[k] & sets[l]) == 2:
                E.append((np.linalg.norm(V[k] - V[l]), k, l))
    E.sort()
    return E, sets


def screen(job):
    path, F0 = job
    from slp import evaluate
    d = json.load(open(path)); b = np.array(d["b"] if isinstance(d, dict) else d, float)
    ev = evaluate(b, acyclic=False)
    if not ev["ok"]:
        return []
    b = ev["a"].copy(); ev = evaluate(b, acyclic=False)
    E, sets = edges_of(ev)
    Lm = np.mean([e[0] for e in E])
    out = []
    for L, k, l in E[:3]:                                # the three shortest edges
        p, q = sorted(sets[k] & sets[l]); r = (sets[k] - {p, q}).pop(); s = (sets[l] - {p, q}).pop()
        Vraw = ev["Vc"]  # centred coordinates; b is centred too (b = a), so planes are b.x <= 1 in these coordinates
        for mover, other_vertex in ((s, k), (r, l)):
            v = Vraw[other_vertex]
            for eps in EPS:
                bb = b.copy()
                bb[mover] = bb[mover] * (1 + eps) / (bb[mover] @ v)
                e = evaluate(bb, acyclic=False)
                if not e["ok"]:
                    continue
                E2, _ = edges_of(e)
                out.append(dict(path=path, F=len(bb), edge=[int(k), int(l)], Lrel=float(L / Lm), mover=int(mover), eps=eps,
                                worst=e["worst"], S=e["S"], U=e["U"], minedge=float(E2[0][0] / np.mean([x[0] for x in E2])),
                                worst0=ev["worst"], U0=ev["U"], b=bb.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = json.load(open("runs/collapsed_list.json"))
    jobs = [(f, F) for F, w, f in rows]
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        res = [r for rr in pool.imap_unordered(screen, jobs, chunksize=2) for r in rr]
    print("variants", len(res))
    from collections import Counter
    print("after flip (S,U):", Counter((r["S"], r["U"]) for r in res).most_common(10))
    print("before flip U:", Counter(r["U0"] for r in res).most_common(5))
    good = [r for r in res if r["S"] == 1]
    good.sort(key=lambda r: (r["U"], -r["worst"]))
    for r in good[:20]:
        print("F%d U%d worst %+.2e (before %+.2e, U%d) | flipped edge %.1e of mean, mover %d, eps %.0e, min edge after %.1e | %s" % (
            r["F"], r["U"], r["worst"], r["worst0"], r["U0"], r["Lrel"], r["mover"], r["eps"], r["minedge"], r["path"][-60:]))
    json.dump([{k: v for k, v in r.items()} for r in good[:200]], open(os.path.join(a.out, "flipped_top.json"), "w"))
    sel = []
    for r in good:
        if r["minedge"] > 1e-4 and len(sel) < a.top:
            fn = os.path.join(a.out, "flip_%02d_F%d_U%d.json" % (len(sel), r["F"], r["U"])); json.dump(r["b"], open(fn, "w")); sel.append(fn)
    print("selected for the second-order polish:", len(sel))
    valid = [r for r in res if r["S"] == 1 and r["U"] == 1 and r["worst"] > 0]
    print("VALID right after flip:", len(valid))


if __name__ == "__main__":
    main()
