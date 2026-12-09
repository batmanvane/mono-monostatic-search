"""Measurements for the pilot: rigorous (interval) and ideal (sampled, not rigorous) certifiable box sizes."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot as P


def phi_point(N, mu, w):
    """the certificate value Phi for one body (float), with fixed mu, w_0..6 and w_7 from the identity."""
    D = np.ones(6)
    try:
        V = P.vertices(N, D)
    except np.linalg.LinAlgError:
        return np.inf
    al, be = P.tipping(N, D)
    C = V[P.TETS].mean(axis=2)
    w7 = mu @ al - w[:7].sum(axis=0)
    W = np.vstack([w[:7], w7[None]])
    return float(mu @ be + sum((C[d] @ W[d]).max() for d in range(8)))


def radius_interval(b0, mu, w):
    nb = np.linalg.norm(b0, axis=1, keepdims=True) * np.ones((1, 3))
    lo_e, hi_e = 0.0, 1.0
    if P.check_boxes_b((b0 - 1e-13 * nb)[None], (b0 + 1e-13 * nb)[None], mu[None], w[None])[0][0] != 1:
        return 0.0
    for _ in range(36):
        m = 0.5 * (lo_e + hi_e)
        if P.check_boxes_b((b0 - m * nb)[None], (b0 + m * nb)[None], mu[None], w[None])[0][0] == 1:
            lo_e = m
        else:
            hi_e = m
    return lo_e


def radius_ideal(b0, mu, w, rng, samples=400):
    """largest eps such that Phi < 0 at all sampled points (random vertices of the box and random interior points)."""
    nb = np.linalg.norm(b0, axis=1, keepdims=True) * np.ones((1, 3))
    Z = np.concatenate([rng.choice([-1.0, 1.0], size=(samples // 2, 6, 3)), rng.uniform(-1, 1, size=(samples // 2, 6, 3))])
    lo_e, hi_e = 0.0, 2.0
    for _ in range(30):
        m = 0.5 * (lo_e + hi_e)
        ok = all(phi_point(b0 + m * nb * z, mu, w) < 0 for z in Z)
        if ok:
            lo_e = m
        else:
            hi_e = m
    return lo_e


def recertified_radius(b0, rng, samples=200):
    """ideal radius if the certificate may be re-optimised for the box: largest eps with every sampled body
    infeasible on its own (Phi* < 0 at each sample).  Upper bound for any box method."""
    nb = np.linalg.norm(b0, axis=1, keepdims=True) * np.ones((1, 3))
    Z = rng.uniform(-1, 1, size=(samples, 6, 3))
    lo_e, hi_e = 0.0, 2.0
    for _ in range(18):
        m = 0.5 * (lo_e + hi_e)
        ok = True
        for z in Z:
            N = b0 + m * nb * z
            try:
                V = P.vertices(N, np.ones(6))
            except np.linalg.LinAlgError:
                continue
            if P.valid_slack(N, np.ones(6), V) <= 0:
                continue
            r = P._cert_from(N, np.ones(6), V, None)
            if r is not None and r[0] >= 0:
                ok = False; break
        if ok:
            lo_e = m
        else:
            hi_e = m
    return lo_e
