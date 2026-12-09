"""Read the plane data of futurum-dev-3/run.py (pull request #222345) WITHOUT executing that file.
usage: python -I extract124.py RUN_PY OUT_JSON   -> dual points b_i = a_i / (b_i - a_i.c) about an interior point c"""
import ast, base64, json, sys, zlib
from fractions import Fraction as Fr

src = open(sys.argv[1]).read()
data = None
for node in ast.walk(ast.parse(src)):
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DATA" for t in node.targets):
        data = ast.literal_eval(node.value)
assert data is not None
if isinstance(data, str):
    data = data.encode()
obj = json.loads(zlib.decompress(base64.b85decode(data)))
planes, verts = obj["planes"], obj["verts"]
print("planes", len(planes), "verts", len(verts), "keys", sorted(obj))

def solve3(rows):
    (a, b, c, p), (d, e, f, q), (g, h, i, r) = [[Fr(x) for x in row] for row in rows]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    x = (p * (e * i - f * h) - b * (q * i - f * r) + c * (q * h - e * r)) / det
    y = (a * (q * i - f * r) - p * (d * i - f * g) + c * (d * r - q * g)) / det
    z = (a * (e * r - q * h) - b * (d * r - q * g) + p * (d * h - e * g)) / det
    return x, y, z

V = [solve3([planes[t] for t in tri]) for tri in verts]
c = [sum(v[k] for v in V) / len(V) for k in range(3)]
out = []
for a1, a2, a3, b in planes:
    den = Fr(b) - (a1 * c[0] + a2 * c[1] + a3 * c[2])
    assert den > 0
    out.append([float(Fr(a1) / den), float(Fr(a2) / den), float(Fr(a3) / den)])
json.dump(out, open(sys.argv[2], "w"))
