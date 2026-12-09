"""Seeds with the features engaged: tip at the highest point (a = 0.25), base plane cutting a small flat face at the
lowest point (d = 0.96 of the distance there). usage (from mm/): python smooth/seed_features2.py"""
import json
import sys
import numpy as np
sys.path.insert(0, "smooth")
from features import FeatureEvaluator

src = ["smooth/runs/o_f_long_116_L8_run0/run0.json", "smooth/runs/o_f_prolate_run0/run0.json",
       "smooth/runs/o_f_sloan_A0.12_k3_L8_run0/run0.json", "smooth/runs/o_f_round_266_L8_run1/run0.json"]
table = json.load(open("smooth/seeds_features.json"))
for f in src:
    c = np.array(json.load(open(f))["c"])
    E0 = FeatureEvaluator(level=5, L=8)
    r = E0(c[None], full=True)
    rho, P = r["rho"][0], r["P"][0]
    tip, low = int(np.argmax(rho)), int(np.argmin(rho))
    E = FeatureEvaluator(level=5, L=8, tip=tip)
    m = P[low] / np.linalg.norm(P[low])
    for frac in (0.96, 0.92):
        x = E.x_from_smooth(c, a=0.25, th0=0.6, m=m, d=frac * float(P[low] @ m))
        key = "eng_%s_%.2f" % (f.split("/")[2], frac)
        table[key] = dict(tip=tip, x=x.tolist())
        rr = E.evaluate_x(np.array([x]))
        print("%-40s proxy %7.1f min %d max %d sad %d conv %.2e pers %.3f ratio %.3f" % (
            key, rr["proxy"][0], rr["nmin"][0], rr["nmax"][0], rr["nsad"][0], rr["conv"][0], rr["pers"][0], rr["hratio"][0]))
json.dump(table, open("smooth/seeds_features.json", "w"))
