"""Smooth bodies with a flat base and a sharp tip, for the same GPU evaluator.

Radial function (from the parameter origin, mesh directions w):
  r(w) = min( exp(sum c_lm Y_lm(w)) * (1 + a * max(0, 1 - theta_A(w)/theta0)^2),  d / (w . m)  if w . m > 0 )
- theta_A(w) is the angle between w and the tip direction u_A, which is a fixed mesh vertex, so the tip is a mesh vertex
  and the profile near it is linear in the angle: a cone tip; the square makes the bump end smoothly at theta0 (a
  linear bump would leave a concave kink there);
- the second term is the half-space {x . m <= d}: a flat base with outward normal m.
Parameter vector x = [c_lm for l >= 1 (K-1 values), log a, logit-ish theta0, base polar angle, base azimuth, log d].
"""
import math
import numpy as np
import mlx.core as mx
from shapes import Evaluator

NX = 5   # number of feature parameters after the spherical-harmonic coefficients


class FeatureEvaluator(Evaluator):
    def __init__(self, tip=None, **kw):
        super().__init__(**kw)
        self._X = None
        self.tip = int(np.argmax(self.W_np[:, 2])) if tip is None else int(tip)
        uA = self.W_np[self.tip]
        self.thA = mx.array(np.arccos(np.clip(self.W_np @ uA, -1, 1)).astype(np.float32))
        self.free = [i for i, (l, m) in enumerate(self.lm) if l >= 1]
        self.dim = len(self.free) + NX

    def split(self, X):
        X = np.asarray(X, np.float64)
        c = np.zeros((len(X), self.K))
        c[:, self.free] = X[:, :len(self.free)]
        f = X[:, len(self.free):]
        a = np.exp(f[:, 0])
        th0 = 0.1 + 1.4 / (1 + np.exp(-f[:, 1]))
        mt, mp = f[:, 2], f[:, 3]
        m = np.stack([np.sin(mt) * np.cos(mp), np.sin(mt) * np.sin(mp), np.cos(mt)], axis=1)
        d = np.exp(f[:, 4])
        return c, a, th0, m, d

    def radius_x(self, X):
        c, a, th0, m, d = self.split(X)
        cm = mx.array(c.astype(np.float32))
        r = mx.exp(cm @ self.Yt)
        bump = mx.maximum(0.0, 1.0 - self.thA[None, :] / mx.array(th0.astype(np.float32))[:, None])
        bump = bump * bump
        r = r * (1.0 + mx.array(a.astype(np.float32))[:, None] * bump)
        wm = self.W @ mx.array(m.T.astype(np.float32))            # N x B
        plane = mx.where(wm.T > 1e-6, mx.array(d.astype(np.float32))[:, None] / mx.maximum(wm.T, 1e-6), 1e9)
        return mx.minimum(r, plane)

    def evaluate_x(self, X, full=False):
        self._X = X
        try:
            return self.__call__(np.zeros((len(X), self.K)), full=full)
        finally:
            self._X = None

    def radius(self, c):
        if self._X is None:          # plain smooth body
            return super().radius(c)
        return self.radius_x(self._X)

    def x_from_smooth(self, c_full, a=0.003, th0=0.5, m=(0.0, 0.0, -1.0), d=10.0):
        """parameter vector for a smooth body c_full with (almost) no tip and the base plane out of reach"""
        x = np.zeros(self.dim)
        x[:len(self.free)] = np.asarray(c_full)[self.free]
        mt = math.acos(max(-1, min(1, m[2])))
        mp = math.atan2(m[1], m[0])
        th = (th0 - 0.1) / 1.4
        x[len(self.free):] = [math.log(a), math.log(th / (1 - th)), mt, mp, math.log(d)]
        return x
