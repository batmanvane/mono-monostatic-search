"""Read the ORBITS literal (integer half-spaces) from another submission's run.py WITHOUT executing it."""
import ast, json, sys
src = open(sys.argv[1]).read()
tree = ast.parse(src)
vals = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ("ORBITS", "SYM_MODE"):
            vals[node.targets[0].id] = ast.literal_eval(node.value)
assert vals["SYM_MODE"] == 2 and all(o[0] == 1 for o in vals["ORBITS"])
planes = [list(o[1:]) for o in vals["ORBITS"]]
json.dump(planes, open(sys.argv[2], "w"))
print(len(planes), "planes")
