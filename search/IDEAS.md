# Perspective changes for the hill problem (10 Dec 2026)

Starting point: every search ends at bodies that are valid except for one shallow extra local maximum of the distance
from the centroid (the "hill", depth ~1e-6, at ~0.7 of the largest radius). The near-feasible front is flat in the
face count (90 to 114 all at violation ~4e-6). The active Jacobian is sloppy (singular values 12 down to 5e-6), the
linear model is feasible at steps of 1e-4, but second-order terms of the ~160 near-active constraints cancel the
gain (localpca.py). The second-order solver (sqp.py) converges towards the threshold without crossing it.

1. **Through the degeneracy (MBAM view).** In sloppy-model language the optimum runs to the boundary of the model
   manifold: an edge collapses (four planes meet in a point). There one should switch to the reduced/other model:
   flip the edge (T1 transition) to the other combinatorial type and continue on the far side. All our solvers stop
   in front of it (frozen combinatorics, or margins going to zero). Test on the collapsed bodies of runs/night.
   -> `edgeflip.py`
2. **Homotopy in the reference point.** Mono-monostatic with respect to a free point p is much easier than with
   respect to the centroid. Continue with p_lambda = (1 - lambda) p + lambda G(body) from lambda = 0 to 1, keeping the
   body valid; alternate (body for fixed point, then move the point). Variant: inhomogeneous density made homogeneous
   step by step. Start either from a near-feasible body with the best p, or from scratch with few faces.
   -> `homotopy.py`
3. **Log space and switching parametrisations** (sloppy parameter estimation): planes as unit normal + log distance;
   alternate between plane space (face conditions simple) and vertex space (vertex conditions simple, the hill is a
   vertex defect); Levenberg-Marquardt with geodesic acceleration (Transtrum) for narrow curved valleys. Improves
   conditioning but does not cross the boundary on its own: combine with 1.
4. **Negative form: the polar body.** Polar with respect to G swaps faces and vertices (our dual points a_i are its
   vertices); a stable face of P is an unstable vertex of the polar and vice versa. The task becomes a symmetric pair
   problem; fewer faces of P = fewer vertices of the polar. Literature on mono-unstable bodies (Bozoki et al.) as a
   toolbox for the polar side. Catch: the polar's centroid is not G.
5. **Embedding in 4D.** (a) Lift x -> (x, |x|^2): squared distance becomes a linear height, equilibria become critical
   points of a linear height function on a surface in R^4 (Morse theory, tight embeddings). (b) The body as the
   shadow of a 4D polytope with few facets: few parameters generate many faces in a structured way, against the
   sloppiness (all projected faces still count).
6. **Combinatorics first.** Fix the Morse-Smale complex (tipping tree, ascent paths) first, then search only the
   geometry (Weg 3 / treefix.py was a first step).

## Results (10 Dec afternoon)

- **1, edge flip** (`edgeflip.py`, 254 collapsed bodies, ~7000 variants): flipping the collapsed edge removes one of
  the two hill vertices in ~2350 variants (U3 -> U2), but the remaining extra vertex sits exactly on the threshold
  (-3e-15); the second-order solver could not move any of six such bodies off it. The hill is combinatorially stuck.
- **2, homotopy** (`homotopy.py`, offset of the reference point boxed; an unbounded free point ran to infinity):
  - sphere-like starts with 20-80 faces are valid with the point at ~0.5 of the size off-centre; shrinking the offset
    stalls at 0.15-0.40, where the body falls into the sphere-like degenerate state (dozens of faces on the threshold);
    inserting planes did not help;
  - the near-feasible 90/100/110 bodies do not become valid even with the point free in a box of 0.3 of the size:
    the hill is a feature of the shapes, not of the centroid condition;
  - reverse, from the valid 116 (`homremove.py`, every face removed once): 19 of 115 removals become valid with the
    point ~1.3e-3 of the size off the centroid; shrinking stalls for all at 4.6e-4 to 5.7e-4. At the true centroid
    those bodies are far off (S67 U42, worst -7e-4): the margins of these thin-strip bodies react ~1000 times more
    strongly to the reference point than their size, so even this small offset is a long way.
